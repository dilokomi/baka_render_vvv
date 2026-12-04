use std::{collections::VecDeque, fs::File, sync::OnceLock, time};
use std::sync::atomic::AtomicBool;
use ash::vk::{self};
use sdl3::{event::Event, messagebox, video::Window};
use tracing::info;
mod vulkan;
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt};
use vulkan::render::BakaRender;

/// 保存主窗口的地址，供 panic 钩子作为弹窗的父窗口使用。
static WINDOW: OnceLock<usize> = OnceLock::new();
static PANICKED: AtomicBool = AtomicBool::new(false);//标记是否已经发生过 panic,防止多次弹窗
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
        let _ = std::fs::OpenOptions::new().append(true).open("app.log")
        .and_then(|mut f| std::io::Write::write_all(&mut f, msg.as_bytes()));
        if !PANICKED.swap(true, std::sync::atomic::Ordering::SeqCst) {
            //只在第一次panic时显示弹窗
            //窗口还没创建时是 `None`，此时弹窗退化成没有父窗口。
            let window = WINDOW.get().map(|addr| unsafe { &*(*addr as *const Window) });
            let _ = messagebox::show_simple_message_box(messagebox::MessageBoxFlag::ERROR, "error", &e.to_string(), window);
        }
        std::process::abort();//线程panic默认不会终止整个进程
    }));
    let sdl_context = sdl3::init().unwrap();
    let video_subsystem = sdl_context.video().unwrap();
    info!("platform: {}", std::env::consts::OS);
    let mut render = BakaRender::new(&video_subsystem);

    {
        let _span = tracing::info_span!("main loop").entered();
        let mut event_pump = sdl_context.event_pump().unwrap();
        let expected_frame_time = time::Duration::from_secs_f64(1.0 / 1000.0); //期望的帧间隔
        let fps_sample_window_interval = time::Duration::from_secs(1); //FPS 采样窗口
        let mut frames_time_queue = VecDeque::new(); //滑动窗口
        let mut last_fps_report = time::Instant::now(); // 上次输出时刻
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

                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => continue 'running,
                Err(e) => panic!("Failed to acquire next image: {e:?}"),
            };
            render.draw_frame(image_index);
            let frame_end = time::Instant::now();
            frames_time_queue.push_back(frame_end);
            while let Some(&front) = frames_time_queue.front() {
                if frame_end - front >= fps_sample_window_interval {
                    frames_time_queue.pop_front();
                } else {
                    break;
                }
            }

            if frame_end - last_fps_report >= time::Duration::from_secs(1) {
                let fps = if frames_time_queue.len() >= 2 {
                    let front = frames_time_queue.front().copied().unwrap();

                    (frames_time_queue.len() - 1) //n个采样数据存在n-1个时间间隔
                    as f64
                        / (frame_end - front).as_secs_f64()
                } else {
                    1.0 / (frame_end - last_fps_report).as_secs_f64()
                };
                info!("FPS: {:.2}", fps);
                last_fps_report = frame_end;
            }

            deadline += expected_frame_time;

            //落后超过 0.1s 才重新对齐；小幅超时留给后续帧的 sleep 扣回来
            if frame_end > deadline + time::Duration::from_millis(100) {
                deadline = frame_end;
            }

            if deadline > frame_end {
                spin_sleep::sleep_until(deadline);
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
