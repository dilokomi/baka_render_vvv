use std::sync::atomic::{AtomicBool, Ordering};
#[derive(Default)]
pub(crate) struct RenderControl {
    backend_toggle: AtomicBool,
}
impl RenderControl {
    pub(crate) fn request_backend_toggle(&self) {
        self.backend_toggle.fetch_xor(true, Ordering::Relaxed);
    }

    pub(crate) fn take_backend_toggle(&self) -> bool {
        self.backend_toggle.swap(false, Ordering::Relaxed)
    }
}
