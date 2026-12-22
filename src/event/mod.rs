use crate::communication::{InputHandler, RenderControl, WindowProxy, WindowSender, WindowState};
use sdl3::{
    event::{Event, WindowEvent},
    video::Window,
};
use std::sync::atomic::{AtomicBool, Ordering};
use std::{cell::RefCell, rc::Rc};
use tracing::info;

mod input;
mod main_thread;
mod panic_hook;
mod window;
use main_thread::run_on_main_thread_sync;

thread_local! {
    static MAIN_WINDOW: RefCell<Option<Rc<Window>>> = const { RefCell::new(None) };
}

fn main_window() -> Option<Rc<Window>> {
    MAIN_WINDOW
        .try_with(|cell| cell.try_borrow().ok().and_then(|window| window.clone()))
        .ok()
        .flatten()
}

static EVENT_LOOP_RUNNING: AtomicBool = AtomicBool::new(false); //运行之前是false

pub(crate) struct EventLoop {
    pump: sdl3::EventPump,
    window: Rc<Window>,
    mouse: sdl3::mouse::MouseUtil,
    _sdl: sdl3::Sdl,
}

impl EventLoop {
    pub(crate) fn new() -> Self {
        panic_hook::install_panic_hook();
        let sdl_context = sdl3::init().unwrap();
        let video_subsystem = sdl_context.video().unwrap();
        assert!(unsafe { sdl3::sys::init::SDL_IsMainThread() });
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
        //窗口创建成功后,panic 钩子才能拿到它作为弹窗的父窗口
        MAIN_WINDOW.set(Some(Rc::clone(&window)));
        // 禁用屏幕保护程序.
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

        let pump = sdl_context.event_pump().unwrap();
        EVENT_LOOP_RUNNING.store(true, Ordering::Release);
        Self {
            pump,
            window,
            mouse,
            _sdl: sdl_context,
        }
    }

    pub(crate) fn window_proxy(&self) -> WindowProxy {
        window::proxy(&self.window)
    }
    pub(crate) fn window_state(&self) -> WindowState {
        window::snapshot(&self.window)
    }
    pub(crate) fn pump_events(&mut self) {
        self.pump.pump_events();
    }

    pub(crate) fn run(&mut self, windows: &WindowSender, input: &impl InputHandler, control: &RenderControl) {
        info!("Starting the main loop");
        self.reset_mouse(input);
        loop {
            // 等待首个事件,再处理队列中已有的事件.
            let mut first = Some(self.pump.wait_event());
            let mut refresh = false;
            while let Some(event) = first.take().or_else(|| self.pump.poll_event()) {
                match event {
                    Event::Quit { .. }
                    | Event::Window {
                        win_event: WindowEvent::CloseRequested,
                        ..
                    } => return,
                    Event::Window { win_event, .. } => {
                        refresh = true;
                        if matches!(win_event, WindowEvent::FocusLost | WindowEvent::Minimized) {
                            input.clear();
                        }
                    }
                    other => self.handle_input(other, input, control),
                }
            }
            if refresh {
                // 合并本轮窗口事件,读取实际像素尺寸而非逻辑尺寸.
                let latest = self.window_state();
                windows.send_if_modified(|state| {
                    if *state == latest {
                        return false;
                    }
                    *state = latest;
                    true
                });
            }
        }
    }
}

impl Drop for EventLoop {
    fn drop(&mut self) {
        EVENT_LOOP_RUNNING.store(false, Ordering::Release);
        MAIN_WINDOW.set(None);
    }
}
