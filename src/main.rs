use std::{fs::File, sync::OnceLock, time};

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
        let display_modes = display.get_fullscreen_modes().unwrap();
        for mode in display_modes {
            info!("{}x{} @ {} Hz", mode.w, mode.h, mode.refresh_rate);
        }
    }
    let mut render;
    {
        let _span = tracing::info_span!("render init").entered();
        render = BakaRender::new(window);
    }
    {
        let _span = tracing::info_span!("main loop").entered();
        let mut event_pump = sdl_context.event_pump().unwrap();
        let expected_frame_time = time::Duration::from_millis(1); //期望的帧间隔
        let mut last_second = time::Instant::now(); //用于计算fps
        let mut frame_start; //这一帧开始的时间
        let mut fps = 0;

        info!("Starting main loop");
        'running: loop {
            frame_start = time::Instant::now();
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

            if frame_start - last_second >= time::Duration::from_secs(1) {
                info!("FPS: {}", fps);
                fps = 0;
                last_second = frame_start
            }
            let sleep_time = frame_start + expected_frame_time;
            let now = time::Instant::now();
            if sleep_time > now {
                spin_sleep::sleep(sleep_time - now);
            }
            fps += 1;
        }
        render.wait_idle();
    }
}
