use std::{collections::VecDeque, fs::File, sync::OnceLock, thread::sleep, time};

use ash::vk::{self};
use sdl3::{event::Event, messagebox, video::Window};
use tracing::info;
mod r_vulkan;
use r_vulkan::BakaRender;
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt};

/// 保存主窗口的地址，供 panic 钩子作为弹窗的父窗口使用。
static WINDOW: OnceLock<usize> = OnceLock::new();
static PANIC_MESSAGE: OnceLock<String> = OnceLock::new();

fn main() {
    let file = File::create("app.log").unwrap();
    let (file_out, _guard) = tracing_appender::non_blocking(file);
    let stdout_layer = tracing_subscriber::fmt::layer().with_writer(std::io::stdout);
    let file_layer = tracing_subscriber::fmt::layer().with_writer(file_out);
    tracing_subscriber::registry().with(stdout_layer).with(file_layer).init();
    std::panic::set_hook(Box::new(|e| {
        //自定义钩子会顶掉默认的 panic 打印，所以这里要自己把原因写出来
        tracing::error!("panic at {e}");
        if PANIC_MESSAGE.set(e.to_string()).is_ok() {
            //只在第一次panic时显示弹窗
            //窗口还没创建时是 `None`，此时弹窗退化成没有父窗口。
            let window = WINDOW.get().map(|addr| unsafe { &*(*addr as *const Window) });
            let _ = messagebox::show_simple_message_box(messagebox::MessageBoxFlag::ERROR, "error", &e.to_string(), window);
        }
    }));
    let sdl_context;
    let video_subsystem;
    let window: &'static Window;
    {
        let _span = tracing::info_span!("sdl init").entered();
        info!("platform: {}", std::env::consts::OS);
        sdl_context = sdl3::init().unwrap();
        video_subsystem = sdl_context.video().unwrap();
        window = Box::leak(Box::new(
            video_subsystem
                .window("baka_render", 800, 600)
                .position_centered()
                .resizable()
                .vulkan()
                .build()
                .unwrap(),
        ));
        //窗口创建成功后，panic 钩子才能拿到它作为弹窗的父窗口
        WINDOW.set(window as *const Window as usize).unwrap();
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
    }
    let mut render;
    {
        let _span = tracing::info_span!("render init").entered();
        render = BakaRender::new(window);
    }
    {
        let _span = tracing::info_span!("main loop").entered();
        let mut event_pump = sdl_context.event_pump().unwrap();
        let expected_frame_time = time::Duration::from_secs_f64(1.0 / 1000.0); //期望的帧间隔
        let fps_sample_window_interval = time::Duration::from_secs(1); //FPS 采样窗口
        let mut frames_time_queue = VecDeque::new(); //滑动窗口
        let mut frames_time_sum = time::Duration::from_secs(0);
        let mut last_frame_end = time::Instant::now();
        let mut last_fps_report = time::Instant::now(); // 上次输出时刻
        let mut deadline = time::Instant::now();
        info!("Starting main loop");
        'running: loop {
            let frame_start = time::Instant::now();
            let image_index = match render.acquire_next_image() {
                Ok(index) => index,
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => continue 'running,
                Err(e) => panic!("Failed to acquire next image: {e:?}"),
            };
            for event in event_pump.poll_iter() {
                match event {
                    Event::Window { win_event, .. } => match win_event {
                        sdl3::event::WindowEvent::Resized(width, height) => {
                            info!("Window resized to {}x{}", width, height);
                            render.framebuffer_resized = true;
                        }
                        _ => {}
                    },
                    Event::Quit { .. } => break 'running,
                    _ => {}
                }
            }
            render.draw_frame(image_index);
            let frame_end = time::Instant::now();
            let frame_time = frame_end - last_frame_end;
            frames_time_queue.push_back(frame_time);
            frames_time_sum += frame_time;
            while frames_time_queue.len() > 1 && frames_time_sum > fps_sample_window_interval {
                frames_time_sum -= frames_time_queue.pop_front().unwrap();
            }

            if frame_end - last_fps_report >= time::Duration::from_secs(1) {
                let fps = if !frames_time_queue.is_empty() {
                    frames_time_queue.len() as f64 / frames_time_sum.as_secs_f64()
                } else {
                    0.0
                };
                info!("FPS: {:.2}", fps);
                last_fps_report = frame_end;
            }

            deadline += expected_frame_time;

            while deadline < frame_end {
                deadline += expected_frame_time;
            }

            if deadline > frame_end {
                spin_sleep::sleep(deadline - frame_end);
            }
            last_frame_end = frame_end;
        }
        render.wait_idle();
    }
}
