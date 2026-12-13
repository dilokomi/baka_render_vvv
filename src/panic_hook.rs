use sdl3::{
    messagebox::{self, MessageBoxFlag},
    video::Window,
};
use std::{
    cell::{Cell, RefCell},
    ffi::c_void,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use crate::EVENT_LOOP_RUNNING;
// 仅允许主线程访问
thread_local! {
    static MAIN_WINDOW: RefCell<Option<Arc<Window>>> =
        const { RefCell::new(None) };
}
static PANIC_IN_PROGRESS: AtomicBool = AtomicBool::new(false);
pub(super) fn set_main_window(window: Option<Arc<Window>>) {
    MAIN_WINDOW.with(|cell| {
        *cell.borrow_mut() = window;
    });
}
// 只能在主线程调用：带父窗口弹窗
fn show_message_box_on_main(flag: MessageBoxFlag, title: &str, message: &str) {
    MAIN_WINDOW.with(|cell| {
        let window = MAIN_WINDOW
            .try_with(|cell| cell.try_borrow().ok().and_then(|window| window.clone()))
            .ok()
            .flatten();
        let _ = messagebox::show_simple_message_box(flag, title, message, window.as_deref());
    });
}

fn run_on_main_thread_sync<F>(f: F) -> Result<(), sdl3::Error>
where
    F: FnOnce() + Send + 'static,
{
    //SDL_RunOnMainThread需要c风格的回调函数，这里包装一下
    unsafe extern "C" fn trampoline<F: FnOnce()>(userdata: *mut c_void) {
        let task = unsafe { Box::from_raw(userdata as *mut F) };
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(*task));
    }
    let raw = Box::into_raw(Box::new(f)) as *mut c_void;
    let ok = unsafe { sdl3::sys::init::SDL_RunOnMainThread(Some(trampoline::<F>), raw, true) };
    if ok {
        Ok(())
    } else {
        unsafe { drop(Box::from_raw(raw as *mut F)) };
        Err(sdl3::get_error())
    }
}
pub(super) fn install_panic_hook() {
    std::panic::set_hook(Box::new(|info| {
        let msg = format!("{info}\nbacktrace:\n{}", std::backtrace::Backtrace::force_capture());
        //自定义钩子会顶掉默认的 panic 打印，所以这里要自己把原因写出来
        eprintln!("{msg}");
        //崩溃调试信息来不及写盘，所以这里直接同步写入文件
        let _ = std::fs::OpenOptions::new()
            .append(true)
            .open("app.log")
            .and_then(|mut f| std::io::Write::write_all(&mut f, msg.as_bytes()));
        // 只处理第一次 panic
        if PANIC_IN_PROGRESS.swap(true, Ordering::SeqCst) {
            loop {
                //这里不能直接返回,因为写了panic = "abort"
                std::thread::park();
            }
        }
        let summary = info.to_string();
        let is_main = unsafe { sdl3::sys::init::SDL_IsMainThread() };
        if is_main {
            show_message_box_on_main(MessageBoxFlag::ERROR, "Panic", &summary);
            return;
        }
        if !EVENT_LOOP_RUNNING.load(Ordering::Acquire) {
            //一些平台不允许主线程以外弹出窗口,但是我测试linux没有这个问题
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            {
                let _ = messagebox::show_simple_message_box(MessageBoxFlag::ERROR, "Panic", &summary, None);
            }
            return;
        }

        let _ = run_on_main_thread_sync(move || {
            show_message_box_on_main(MessageBoxFlag::ERROR, "Panic", &summary);
        });
    }));
}
