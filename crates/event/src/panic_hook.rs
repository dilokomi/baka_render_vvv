use super::{EVENT_LOOP_RUNNING, main_window, run_on_main_thread_sync};
use sdl3::messagebox::{self, MessageBoxFlag};
use std::sync::atomic::{AtomicBool, Ordering};

static PANIC_IN_PROGRESS: AtomicBool = AtomicBool::new(false);

fn show_message_box_on_main(flag: MessageBoxFlag, title: &str, message: &str) {
    let window = main_window();
    let _ = messagebox::show_simple_message_box(flag, title, message, window.as_deref());
}

pub(super) fn install_panic_hook() {
    std::panic::set_hook(Box::new(|info| {
        let is_main = unsafe { sdl3::sys::init::SDL_IsMainThread() };
        if PANIC_IN_PROGRESS.swap(true, Ordering::SeqCst) {
            // 首次 panic 可能正在等待主线程弹窗,主线程不能再阻塞.
            if is_main {
                std::process::abort();
            }
            //因为写了panic = "abort"所以这里必须阻塞,否则会直接退出进程.
            loop {
                std::thread::park();
            }
        }
        let msg = format!("{info}\nbacktrace:\n{}", std::backtrace::Backtrace::force_capture());
        //自定义钩子会顶掉默认的 panic 打印,所以这里要自己把原因写出来
        eprintln!("{msg}");
        //崩溃调试信息来不及写盘,所以这里直接同步写入文件
        let _ = std::fs::OpenOptions::new()
            .append(true)
            .open("app.log")
            .and_then(|mut f| std::io::Write::write_all(&mut f, msg.as_bytes()));
        let summary = info.to_string();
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
