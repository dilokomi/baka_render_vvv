use std::ffi::c_void;
/// 在主线程上同步执行闭包
pub(super) fn run_on_main_thread_sync<F, R>(f: F) -> Result<R, sdl3::Error>
where
    F: FnOnce() -> R + Send,
    R: Send,
{
    struct Call<F, R> {
        task: Option<F>,
        result: Option<std::thread::Result<R>>,
    }

    // 将 Rust 闭包包装成 SDL_RunOnMainThread 所需的 C 回调.
    unsafe extern "C" fn trampoline<F: FnOnce() -> R, R>(userdata: *mut c_void) {
        let call = unsafe { &mut *userdata.cast::<Call<F, R>>() };
        if let Some(task) = call.task.take() {
            // 不允许 panic 跨越 C ABI 边界.
            call.result = Some(std::panic::catch_unwind(std::panic::AssertUnwindSafe(task)));
        }
    }

    let mut call = Call::<F, R> {
        task: Some(f),
        result: None,
    };
    // wait_complete 必须为 true,保证回调结束前栈上的 call 始终有效.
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
