mod frame_pacer;
mod vulkan;

use crate::communication::{MeshData, MeshHandle, RenderScene, WindowProxy, WindowState};

use frame_pacer::FramePacer;

use vulkan::{
    StageProgress,
    render::{AcquiredFrame, BakaRender},
};

pub(crate) struct Renderer {
    backend: BakaRender,
    pacer: FramePacer,
    loading: bool,
    last_progress: Vec<StageProgress>,
}

impl Renderer {
    pub(crate) fn new(window: &WindowState, proxy: WindowProxy) -> Self {
        Self {
            backend: BakaRender::new(window, proxy),
            pacer: FramePacer::new(),
            loading: true,
            last_progress: Vec::new(),
        }
    }

    pub(crate) fn create_mesh(&mut self, data: MeshData<'_>) -> MeshHandle {
        assert!(!data.vertices.is_empty() && !data.indices.is_empty());
        assert!(data.indices.iter().all(|&index| usize::from(index) < data.vertices.len()));
        self.backend.upload_mesh(data).expect("Failed to upload mesh")
    }

    pub(crate) fn reset_timing(&mut self) {
        self.pacer.reset()
    }

    pub(crate) fn toggle_backend(&mut self) {
        if self.backend.toggle_backend() {
            self.last_progress.clear();
            self.pacer.reset();
        }
    }

    pub(crate) fn begin_frame(&mut self, window: &WindowState) -> Option<Frame<'_>> {
        if !self.backend.initial_compilation_complete() {
            self.loading = true;
            // TODO: 初始编译期间只绘制主界面,分别显示各阶段的 completed / total.
            let progress = self.backend.initial_compilation_progress();
            if self.last_progress != progress {
                tracing::debug!(?progress, "Initial compilation");
                self.last_progress = progress;
            }
            std::thread::sleep(std::time::Duration::from_millis(16));
            self.pacer.reset();
            return None;
        }
        //这里会重建交换链
        if !self.backend.ensure_swapchain_ready(window) {
            return None;
        }
        //垂直同步时在这里阻塞
        let acquired = self.backend.acquire_next_image()?;
        Some(Frame {
            resumed: std::mem::take(&mut self.loading),
            acquired,
            pacer: &mut self.pacer,
        })
    }
}

#[must_use = "Acquired frames must be drawn"]
pub(crate) struct Frame<'a> {
    /// 初始化或着色器编译完成后的第一帧。
    pub(crate) resumed: bool,
    acquired: AcquiredFrame<'a>,
    pacer: &'a mut FramePacer,
}
impl Frame<'_> {
    pub(crate) fn draw(self, scene: &RenderScene) {
        self.acquired.draw(scene);
        self.pacer.finish_frame();
    }
}
