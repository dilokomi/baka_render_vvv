use sdl3::{
    properties::{Getter, names::WINDOW_HDR_ENABLED_BOOLEAN},
    video::{Window, WindowFlags},
};
/// 主线程采集的窗口快照。渲染线程不持有 SDL 窗口。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct WindowState {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) hdr_enabled: bool,
    pub(super) shutdown_requested: bool,
    display_id: Option<u32>,
    minimized: bool,
    occluded: bool,
}

impl WindowState {
    pub(super) fn from_window(window: &Window) -> Self {
        let (width, height) = window.size_in_pixels();
        let flags = WindowFlags::from(window.window_flags());
        let hdr_enabled = window
            .properties()
            .expect("Failed to get window properties")
            .get(WINDOW_HDR_ENABLED_BOOLEAN.value, false)
            .expect("Failed to read the HDR setting");
        Self {
            width,
            height,
            hdr_enabled,
            shutdown_requested: false,
            display_id: window.get_display().ok().map(|display| display.to_ll().0),
            minimized: flags.intersects(WindowFlags::MINIMIZED),
            occluded: flags.intersects(WindowFlags::OCCLUDED),
        }
    }

    pub(super) fn should_render(self) -> bool {
        self.width > 0 && self.height > 0 && !self.minimized && !self.occluded && !self.shutdown_requested
    }

    pub(super) fn requires_recreation(self, previous: Self) -> bool {
        self.width != previous.width
            || self.height != previous.height
            || self.hdr_enabled != previous.hdr_enabled
            || self.display_id != previous.display_id
    }
}
