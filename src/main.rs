use ash::vk::{self};
use sdl3::event::Event;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::{collections::VecDeque, ffi::c_void, fs::File, time};
use tracing::info;
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt};

mod vulkan;
use vulkan::render::BakaRender;
mod panic_hook;
use panic_hook::{install_panic_hook, set_main_window};

static EVENT_LOOP_RUNNING: AtomicBool = AtomicBool::new(false); //运行之前是false
#[tokio::main]
async fn main() {
    let log_file = File::create("app.log").unwrap();
    let stdout_layer = tracing_subscriber::fmt::layer().with_writer(std::io::stdout);
    let file_layer = tracing_subscriber::fmt::layer().with_writer(log_file);
    tracing_subscriber::registry().with(stdout_layer).with(file_layer).init();
    install_panic_hook();
    let sdl_context = sdl3::init().unwrap();
    let video_subsystem = sdl_context.video().unwrap();
    info!("platform: {}", std::env::consts::OS);
    let window = Arc::new(
        video_subsystem
            .window("baka_render", 800, 600)
            .position_centered()
            .resizable()
            .vulkan()
            .build()
            .unwrap(),
    );
    //窗口创建成功后，panic 钩子才能拿到它作为弹窗的父窗口
    set_main_window(Some(Arc::clone(&window)));
    //禁用屏幕保护程序
    video_subsystem.disable_screen_saver().unwrap();
    let displays = video_subsystem.displays().expect("Failed to get displays");
    info!("Number of displays: {}", displays.len());
    //TODO 多显示器
    let display = displays.first().unwrap();
    let display_name = display.get_name().unwrap_or("Unknown Display".to_string());
    info!("Primary display: {}", display_name);
    let _display_mode = display.get_mode().unwrap(); //获取当前显示模式
    let _display_modes = display.get_fullscreen_modes().unwrap();
    let mut render = BakaRender::new(Arc::clone(&window));
    let mouse = sdl_context.mouse();
    mouse.set_relative_mouse_mode(&window, true);
    {
        let _span = tracing::info_span!("main loop").entered();
        let mut event_pump = sdl_context.event_pump().unwrap();
        let target_frame_interval = time::Duration::from_secs_f64(1.0 / 1000.0); //期望的帧间隔
        let fps_window_duration = time::Duration::from_secs(2); //滑动统计窗口
        let mut frame_samples: VecDeque<(time::Instant, time::Duration)> = VecDeque::new(); //(帧结束时刻, 帧间隔)
        let mut last_fps_report = time::Instant::now();
        let mut last_frame_end = time::Instant::now(); //上一帧结束时刻,第一帧的间隔会偏大
        let mut deadline = time::Instant::now();
        info!("Starting the main loop");
        EVENT_LOOP_RUNNING.store(true, Ordering::Release);
        //TODO 把渲染放到单独线程,主循环线程不应该存在阻塞
        'running: while EVENT_LOOP_RUNNING.load(Ordering::Acquire) {
            if !render.should_render() {
                if let Some(event) = event_pump.wait_event_timeout(time::Duration::from_millis(100))
                    && !handle_event(event, &mut render)
                {
                    EVENT_LOOP_RUNNING.store(false, Ordering::Release);
                    break 'running;
                }
                //这里重置一下统计,避免不渲染的时间也被统计到
                frame_samples.clear();
                last_frame_end = time::Instant::now();
                last_fps_report = last_frame_end;
                deadline = last_frame_end;
                continue;
            }
            //acquire是垂直同步的阻塞点,前置以降低输入延迟
            let acquire_result = render.acquire_next_image();

            for event in event_pump.poll_iter() {
                if !handle_event(event, &mut render) {
                    EVENT_LOOP_RUNNING.store(false, Ordering::Release);
                    break 'running;
                }
            }
            let image_index = match acquire_result {
                Ok(index) => index,

                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) | Err(vk::Result::TIMEOUT) => continue 'running,
                Err(e) => panic!("Failed to acquire the next image: {e:?}"),
            };
            render.draw_frame(image_index);

            let frame_end = time::Instant::now();

            //帧间隔：相邻两次 frame_end 之差（含 sleep），第一帧的间隔会偏大
            let interval = frame_end - last_frame_end;
            last_frame_end = frame_end;

            frame_samples.push_back((frame_end, interval));

            //按时间戳淘汰，窗口之外的样本不进统计
            while let Some(&(sample_time, _)) = frame_samples.front() {
                if frame_end - sample_time >= fps_window_duration {
                    frame_samples.pop_front();
                } else {
                    break;
                }
            }

            if frame_end - last_fps_report >= time::Duration::from_secs(1) {
                let frame_count = frame_samples.len() as u32; //time::Duration不能除以usize
                let total_frame_time: time::Duration = frame_samples.iter().map(|&(_, interval)| interval).sum();
                let max_interval = frame_samples.iter().map(|&(_, interval)| interval).max().unwrap_or_default();

                let (fps, avg_interval) = if frame_count > 0 && total_frame_time > time::Duration::ZERO {
                    (
                        frame_count as f64 / total_frame_time.as_secs_f64(),
                        total_frame_time / frame_count,
                    )
                } else {
                    (0.0, time::Duration::ZERO)
                };

                info!(
                    "FPS: {:.2}, Avg Interval: {:.3} ms, Max Interval: {:.3} ms",
                    fps,
                    avg_interval.as_secs_f64() * 1000.0,
                    max_interval.as_secs_f64() * 1000.0,
                );
                last_fps_report = frame_end;
            }

            deadline += target_frame_interval;

            if deadline < frame_end {
                deadline = frame_end;
            }

            if deadline > frame_end {
                spin_sleep::sleep(deadline - frame_end);
            }
        }
        render.wait_idle();
        drop(render); //这里手动释放确保window更晚释放
        set_main_window(None);
    }
}

fn handle_event(event: Event, render: &mut BakaRender) -> bool {
    match event {
        Event::Window { win_event, .. } => match win_event {
            //Resized 是逻辑尺寸变化，PixelSizeChanged 是物理像素尺寸变化,某些平台二者可能不同
            sdl3::event::WindowEvent::PixelSizeChanged(width, height) => {
                info!("Window resized to {}x{}", width, height);
                render.request_swapchain_recreation();
            }
            sdl3::event::WindowEvent::Moved(_, _) => {
                render.handle_window_move();
            }
            // //TODO: 等https://github.com/vhspace/sdl3-rs/pull/535 合并发版才能用
            // sdl3::event::WindowEvent::DisplayChanged(id) => {
            //     render.request_swapchain_recreation();
            // }
            _ => {}
        },
        Event::KeyDown {
            keycode: Some(keycode),
            keymod,
            repeat,
            ..
        } => {
            handle_key_down_event(render, keycode, keymod, repeat);
        }
        Event::Quit { .. } => return false,
        _ => {}
    }
    true
}

fn handle_key_down_event(render: &mut BakaRender, keycode: sdl3::keyboard::Keycode, keymode: sdl3::keyboard::Mod, repeat: bool) {
    
}

fn run_on_main_thread_sync<F, R>(f: F) -> Result<R, sdl3::Error>
where
    F: FnOnce() -> R + Send + 'static,
    R: Send + 'static,
{
    struct Call<F, R> {
        task: Option<F>,
        result: Option<std::thread::Result<R>>,
    }
    //SDL_RunOnMainThread需要c风格的回调函数，这里包装一下
    unsafe extern "C" fn trampoline<F: FnOnce() -> R, R>(userdata: *mut c_void) {
        let call = unsafe { &mut *userdata.cast::<Call<F, R>>() };
        if let Some(task) = call.task.take() {
            // 不允许 panic 跨越 C ABI 边界。
            call.result = Some(std::panic::catch_unwind(std::panic::AssertUnwindSafe(task)));
        }
    }

    let mut call = Call::<F, R> {
        task: Some(f),
        result: None,
    };
    // wait_complete 必须为 true，保证回调结束前栈上的 call 始终有效。
    let userdata = std::ptr::from_mut(&mut call).cast();
    let ok = unsafe { sdl3::sys::init::SDL_RunOnMainThread(Some(trampoline::<F, R>), userdata, true) };
    if !ok {
        return Err(sdl3::get_error());
    }

    match call.result.expect("SDL returned without running the callback") {
        Ok(value) => Ok(value),
        Err(payload) => std::panic::resume_unwind(payload),
    }
}
