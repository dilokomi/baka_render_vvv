use sdl3::{
    event::{Event, WindowEvent},
    video::Window,
};
use std::sync::atomic::{AtomicBool, Ordering};
use std::{cell::RefCell, ffi::c_void, fs::File, rc::Rc};
use tokio::sync::watch;
use tracing::info;
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt};

mod camera;
mod frame_pacer;
mod panic_hook;
mod render_control;
mod render_thread;
mod vulkan;
mod window_state;
use panic_hook::install_panic_hook;
use render_control::RenderControl;
use std::sync::Arc;
use window_state::WindowState;

thread_local! {
    static MAIN_WINDOW: RefCell<Option<Rc<Window>>> = const { RefCell::new(None) };
}

fn main_window() -> Option<Rc<Window>> {
    MAIN_WINDOW
        .try_with(|cell| cell.try_borrow().ok().and_then(|window| window.clone()))
        .ok()
        .flatten()
}

fn with_main_window<R>(f: impl FnOnce(&Window) -> R) -> R {
    let window = main_window().expect("The main window is unavailable");
    f(&window)
}

static EVENT_LOOP_RUNNING: AtomicBool = AtomicBool::new(false); //运行之前是false
#[tokio::main]
async fn main() {
    let log_file = File::options().create(true).append(true).open("app.log").unwrap();
    log_file.set_len(0).expect("Failed to clear app.log");
    let stdout_layer = tracing_subscriber::fmt::layer().with_writer(std::io::stdout);
    let file_layer = tracing_subscriber::fmt::layer().with_ansi(false).with_writer(log_file);
    tracing_subscriber::registry().with(stdout_layer).with(file_layer).init();
    install_panic_hook();
    let sdl_context = sdl3::init().unwrap();
    let video_subsystem = sdl_context.video().unwrap();
    info!("platform: {}", std::env::consts::OS);
    let window = Rc::new(
        video_subsystem
            .window("baka_render", 800, 600)
            .position_centered()
            .resizable()
            .vulkan()
            .build()
            .unwrap(),
    );
    //窗口创建成功后，panic 钩子才能拿到它作为弹窗的父窗口
    MAIN_WINDOW.set(Some(Rc::clone(&window)));
    //禁用屏幕保护程序
    video_subsystem.disable_screen_saver().unwrap();
    let displays = video_subsystem.displays().expect("Failed to get displays");
    info!("Number of displays: {}", displays.len());
    //TODO 多显示器
    let display = displays.first().unwrap();
    let display_name = display.get_name().unwrap_or_else(|_| "Unknown Display".into());
    info!("Primary display: {}", display_name);
    let _display_mode = display.get_mode().unwrap(); //获取当前显示模式
    let _display_modes = display.get_fullscreen_modes().unwrap();
    let mouse = sdl_context.mouse();
    mouse.set_relative_mouse_mode(&window, true);
    let mut event_pump = sdl_context.event_pump().unwrap();
    let (window_tx, window_rx) = watch::channel(WindowState::from_window(&window));
    EVENT_LOOP_RUNNING.store(true, Ordering::Release);
    let control = Arc::new(RenderControl::default());
    let render_thread = render_thread::spawn(window_rx, Arc::clone(&control));

    info!("Starting the main loop");
    'events: while EVENT_LOOP_RUNNING.load(Ordering::Acquire) {
        // 等待首个事件，再处理队列中已有的事件。
        let mut first_event = Some(event_pump.wait_event());
        let mut refresh_window = false;
        while let Some(event) = first_event.take().or_else(|| event_pump.poll_event()) {
            match event {
                Event::Quit { .. }
                | Event::Window {
                    win_event: WindowEvent::CloseRequested,
                    ..
                } => {
                    destroy_render_thread(window_tx, render_thread, &mut event_pump);
                    break 'events;
                }
                Event::Window { win_event, .. } => {
                    refresh_window = true;
                    if matches!(win_event, WindowEvent::FocusLost | WindowEvent::Minimized) {
                        control.clear_input();
                    }
                }
                Event::MouseMotion { xrel, yrel, .. } if mouse.relative_mouse_mode(&window) && window.has_input_focus() => {
                    control.add_motion(xrel, yrel);
                }
                //使用rust的now而不是sdl按下按键的时间
                //因为不能保证二者使用同一个时间原点
                //所以必须要保证sdl事件处理迅速无阻塞
                Event::KeyUp { keycode: Some(key), .. } => control.set_key(key, false),
                Event::KeyDown {
                    keycode: Some(key),
                    repeat,
                    ..
                } => control.handle_key_down_event(key, repeat, &mouse, &window),

                _ => {}
            }
        }
        if refresh_window {
            // 合并本轮窗口事件，读取实际像素尺寸而非逻辑尺寸。
            let latest = WindowState::from_window(&window);
            window_tx.send_if_modified(|state| {
                if *state == latest {
                    return false;
                }
                *state = latest;
                true
            });
        }
    }
    EVENT_LOOP_RUNNING.store(false, Ordering::Release);
    MAIN_WINDOW.set(None);
}

fn destroy_render_thread(
    window_tx: watch::Sender<WindowState>,
    render_thread: std::thread::JoinHandle<()>,
    event_pump: &mut sdl3::EventPump,
) {
    window_tx.send_modify(|state| state.shutdown_requested = true);
    // 渲染线程释放 Surface 前仍可能同步调用主线程，此时只泵送 SDL 回调。
    while !render_thread.is_finished() {
        event_pump.pump_events();
    }
    render_thread.join().expect("Render thread panicked");
}

fn run_on_main_thread_sync<F, R>(f: F) -> Result<R, sdl3::Error>
where
    F: FnOnce() -> R + Send,
    R: Send,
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
