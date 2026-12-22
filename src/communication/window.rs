use ash::vk;
use tokio::sync::watch;

/// 主线程采集的窗口快照.渲染线程不持有 SDL 窗口.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct WindowState {
    pub width: u32,
    pub height: u32,
    pub hdr_enabled: bool,
    pub display_id: Option<u32>,
    pub minimized: bool,
    pub occluded: bool,
}

impl WindowState {
    pub fn should_render(self) -> bool {
        self.width > 0 && self.height > 0 && !self.minimized && !self.occluded
    }
}

pub(crate) type WindowSender = watch::Sender<WindowState>;
pub(crate) type WindowReceiver = watch::Receiver<WindowState>;

pub(crate) fn window_channel(initial: WindowState) -> (WindowSender, WindowReceiver) {
    watch::channel(initial)
}

/// 窗口只留在主线程。仅平台适配接口涉及 Vulkan 句柄。
pub(crate) struct WindowProxy {
    pub extensions: Vec<String>,
    /// 调用方须保证实例有效且启用了窗口系统所需的扩展。
    pub create_surface: unsafe fn(vk::Instance) -> vk::SurfaceKHR,
    pub dispatch: fn(&mut (dyn FnMut() + Send)),
}

impl WindowProxy {
    pub fn run_sync<R: Send>(&self, task: impl FnOnce() -> R + Send) -> R {
        let mut task = Some(task);
        let mut result = None;
        (self.dispatch)(&mut || result = Some(task.take().expect("Duplicate main thread call")()));
        result.expect("Missing main thread callback")
    }
}
