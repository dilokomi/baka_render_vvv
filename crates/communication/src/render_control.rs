use std::sync::atomic::{AtomicBool, Ordering};
#[derive(Default)]
pub struct RenderControl {
    backend_toggle: AtomicBool,
}
impl RenderControl {
    pub fn request_backend_toggle(&self) {
        self.backend_toggle.fetch_xor(true, Ordering::Relaxed);
    }

    pub fn take_backend_toggle(&self) -> bool {
        self.backend_toggle.swap(false, Ordering::Relaxed)
    }
}
