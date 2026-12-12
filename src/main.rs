use ash::vk::{self};
use sdl3::event::Event;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::{collections::VecDeque, fs::File, time};
use tracing::info;
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt};

mod vulkan;
use vulkan::render::BakaRender;
mod panic_hook;
use panic_hook::{install_panic_hook, set_main_window};

pub static SDL_LOOP: AtomicBool = AtomicBool::new(false); //运行之前是false
#[tokio::main]
async fn main() {
    let file = File::create("app.log").unwrap();
    let stdout_layer = tracing_subscriber::fmt::layer().with_writer(std::io::stdout);
    let file_layer = tracing_subscriber::fmt::layer().with_writer(file);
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
    panic!("test");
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

    {
        let _span = tracing::info_span!("main loop").entered();
        let mut event_pump = sdl_context.event_pump().unwrap();
        let expected_frame_time = time::Duration::from_secs_f64(1.0 / 1000.0); //期望的帧间隔
        let fps_sample_window_interval = time::Duration::from_secs(2); //滑动统计窗口
        let mut frames_window: VecDeque<(time::Instant, time::Duration)> = VecDeque::new(); //(帧结束时刻, 帧间隔)
        let mut last_fps_report = time::Instant::now(); //输出周期
        let mut last_frame_end = time::Instant::now(); //上一帧结束时刻,第一帧的间隔会偏大
        let mut deadline = time::Instant::now();
        info!("Starting main loop");
        SDL_LOOP.store(true, Ordering::Release);
        //TODO 把渲染放到单独线程,主循环线程不应该存在阻塞
        'running: while SDL_LOOP.load(Ordering::Acquire) {
            if !render.should_render() {
                if let Some(event) = event_pump.wait_event_timeout(time::Duration::from_millis(100))
                    && !handle_event(event, &mut render)
                {
                    SDL_LOOP.store(false, Ordering::Release);
                    break 'running;
                }
                //这里重置一下统计,避免不渲染的时间也被统计到
                frames_window.clear();
                last_frame_end = time::Instant::now();
                last_fps_report = last_frame_end;
                deadline = last_frame_end;
                continue;
            }
            //acquire是垂直同步的阻塞点,前置以降低输入延迟
            let image_index_result = render.acquire_next_image();

            for event in event_pump.poll_iter() {
                if !handle_event(event, &mut render) {
                    SDL_LOOP.store(false, Ordering::Release);
                    break 'running;
                }
            }
            let image_index = match image_index_result {
                Ok(index) => index,

                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) | Err(vk::Result::TIMEOUT) => continue 'running,
                Err(e) => panic!("Failed to acquire next image: {e:?}"),
            };
            render.draw_frame(image_index);

            let frame_end = time::Instant::now();

            //帧间隔：相邻两次 frame_end 之差（含 sleep），第一帧的间隔会偏大
            let interval = frame_end - last_frame_end;
            last_frame_end = frame_end;

            frames_window.push_back((frame_end, interval));

            //按时间戳淘汰，窗口之外的样本不进统计
            while let Some(&(ts, _)) = frames_window.front() {
                if frame_end - ts >= fps_sample_window_interval {
                    frames_window.pop_front();
                } else {
                    break;
                }
            }

            if frame_end - last_fps_report >= time::Duration::from_secs(1) {
                let frames = frames_window.len() as u32; //time::Duration不能除以usize
                let total: time::Duration = frames_window.iter().map(|&(_, interval)| interval).sum();
                let max_interval = frames_window.iter().map(|&(_, interval)| interval).max().unwrap_or_default();

                let (fps, avg_interval) = if frames > 0 && total > time::Duration::ZERO {
                    (frames as f64 / total.as_secs_f64(), total / frames)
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

            deadline += expected_frame_time;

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
                render.request_swapchain_recreate();
            }
            sdl3::event::WindowEvent::Moved(_, _) => {
                render.window_moved();
            }
            // //TODO: 等https://github.com/vhspace/sdl3-rs/pull/535 合并发版才能用
            // sdl3::event::WindowEvent::DisplayChanged(id) => {
            //     render.request_swapchain_recreate();
            // }
            _ => {}
        },
        Event::Quit { .. } => return false,
        _ => {}
    }
    true
}
