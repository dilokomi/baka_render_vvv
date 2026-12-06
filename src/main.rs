use ash::vk::{self};
use sdl3::{event::Event, messagebox, video::Window};
use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};
use std::{collections::VecDeque, fs::File, time};
use tracing::info;
mod vulkan;
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt};
use vulkan::render::BakaRender;

/// 保存主窗口的地址，供 panic 钩子作为弹窗的父窗口使用。
static WINDOW: AtomicPtr<Window> = AtomicPtr::new(std::ptr::null_mut());
static PANICKED: AtomicBool = AtomicBool::new(false); //标记是否已经发生过 panic,防止多次弹窗
#[tokio::main]
async fn main() {
    let file = File::create("app.log").unwrap();
    let (file_out, _guard) = tracing_appender::non_blocking(file);
    let stdout_layer = tracing_subscriber::fmt::layer().with_writer(std::io::stdout);
    let file_layer = tracing_subscriber::fmt::layer().with_writer(file_out);
    tracing_subscriber::registry().with(stdout_layer).with(file_layer).init();
    std::panic::set_hook(Box::new(|e| {
        let msg = format!("panic at {e}\nbacktrace:\n{}", std::backtrace::Backtrace::force_capture());
        //自定义钩子会顶掉默认的 panic 打印，所以这里要自己把原因写出来
        eprintln!("{msg}");
        //因为后面是std::process::abort(),non_blocking日志会导致可能没来得及写盘
        let _ = std::fs::OpenOptions::new()
            .append(true)
            .open("app.log")
            .and_then(|mut f| std::io::Write::write_all(&mut f, msg.as_bytes()));
        if !PANICKED.swap(true, std::sync::atomic::Ordering::SeqCst) {
            //只在第一次panic时显示弹窗
            let window_ptr = WINDOW.load(Ordering::Acquire);
            let window = if window_ptr.is_null() {
                None
            } else {
                Some(unsafe { &*window_ptr })
            };
            let _ = messagebox::show_simple_message_box(messagebox::MessageBoxFlag::ERROR, "error", &e.to_string(), window);
        }
        std::process::abort(); //线程panic默认不会终止整个进程
    }));
    let sdl_context = sdl3::init().unwrap();
    let video_subsystem = sdl_context.video().unwrap();
    info!("platform: {}", std::env::consts::OS);
    let mut render = BakaRender::new(&video_subsystem);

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
        'running: loop {
            if !render.should_render() {
                if let Some(event) = event_pump.wait_event_timeout(time::Duration::from_millis(100)) {
                    if !handle_event(event, &mut render) {
                        break 'running;
                    }
                }
                continue;
            }
            //acquire是垂直同步的阻塞点,前置以降低输入延迟
            let image_index_result = render.acquire_next_image();

            for event in event_pump.poll_iter() {
                if !handle_event(event, &mut render) {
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
    }
}

fn handle_event(event: Event, render: &mut BakaRender) -> bool {
    match event {
        Event::Window { win_event, .. } => match win_event {
            sdl3::event::WindowEvent::Resized(width, height) => {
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
