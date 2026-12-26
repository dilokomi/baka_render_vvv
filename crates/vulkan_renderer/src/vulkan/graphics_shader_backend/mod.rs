mod cache;
mod compilation;
mod graphics_state;
mod pipeline;
mod shader_object;
mod spirv;

use super::pipeline_layouts_manager::{PipelineDescriptorSetId, PipelineLayoutsManager};
use crate::vulkan::context::{DeviceContext, RenderFeatures, VulkanContext};
use ash::vk;
use compilation::CompilationDispatcher;
pub(super) use graphics_state::{ColorFormatsId, GraphicsStateKey};
use graphics_state::{FragmentOutputId, VertexInputId};
use pipeline::PipelineStore;
use redb::Database;
use shader_object::ShaderStore;
use std::sync::Arc;

pub(crate) use compilation::StageProgress;

enum Backend {
    Pipeline(Arc<PipelineStore>),
    ShaderObject(Arc<ShaderStore>),
}

impl Backend {
    fn new(
        device: &Arc<DeviceContext>,
        features: RenderFeatures,
        layouts: &Arc<PipelineLayoutsManager>,
        db: &Arc<Database>,
        use_shader_object: bool,
    ) -> Self {
        let device = Arc::clone(device);
        let layouts = Arc::clone(layouts);
        let db = Arc::clone(db);
        if use_shader_object {
            tracing::info!("Initializing Shader Object backend");
            Self::ShaderObject(Arc::new(ShaderStore::new(device, layouts, db)))
        } else {
            tracing::info!("Initializing Pipeline backend");
            Self::Pipeline(Arc::new(PipelineStore::new(device, features, layouts, db)))
        }
    }

    fn start_compilation(&self) -> CompilationDispatcher {
        match self {
            Self::Pipeline(store) => CompilationDispatcher::new(Arc::clone(store)),
            Self::ShaderObject(store) => CompilationDispatcher::new(Arc::clone(store)),
        }
    }
}

pub(super) struct GraphicsShaderBackend {
    // 按声明顺序先等待预热和缓存落盘,再释放后端资源.
    dispatcher: CompilationDispatcher,
    backend: Backend,
    device: Arc<DeviceContext>,
    features: RenderFeatures,
    layouts: Arc<PipelineLayoutsManager>,
    database: Arc<Database>,
}

impl GraphicsShaderBackend {
    pub(super) fn new(context: &VulkanContext) -> Self {
        let device = Arc::clone(&context.vulkan_device);
        let features = context.render_features;
        let layouts = Arc::new(PipelineLayoutsManager::new(Arc::clone(&device)));
        let database = Arc::new(cache::open_cache().expect("Failed to open graphics cache"));
        let use_shader_object = features.contains(RenderFeatures::ShaderObject);
        let backend = Backend::new(&device, features, &layouts, &database, use_shader_object);
        let dispatcher = backend.start_compilation();
        Self {
            dispatcher,
            backend,
            device,
            features,
            layouts,
            database,
        }
    }

    pub(super) fn descriptor_set_layouts(&self, id: PipelineDescriptorSetId) -> &[vk::DescriptorSetLayout] {
        self.layouts.descriptor_set_layouts(id)
    }

    pub(super) fn pipeline_layout(&self, id: PipelineDescriptorSetId) -> vk::PipelineLayout {
        self.layouts.pipeline_layout(id)
    }

    pub(super) fn toggle_backend(&mut self) -> bool {
        if !self.features.contains(RenderFeatures::ShaderObject) {
            tracing::warn!("Shader Object is unavailable, using Pipeline");
            return false;
        }

        let use_shader_object = matches!(self.backend, Backend::Pipeline(_));
        self.request_shutdown();
        unsafe {
            self.device
                .device_wait_idle()
                .expect("Failed to wait for device before switching graphics backend");
        }

        // 旧任务通过 Arc 保持资源有效.新预热可以先启动,替换调度器时由旧调度器的 Drop 等待收尾.
        self.backend = Backend::new(&self.device, self.features, &self.layouts, &self.database, use_shader_object);
        self.dispatcher = self.backend.start_compilation();
        true
    }

    pub(super) fn bind_graphics_state(&self, cmd: vk::CommandBuffer, key: GraphicsStateKey) {
        match &self.backend {
            Backend::Pipeline(store) => store.bind(cmd, key),
            Backend::ShaderObject(store) => store.bind(cmd, key),
        }
    }

    pub(super) fn initial_compilation_complete(&self) -> bool {
        self.dispatcher.initial_compilation_complete()
    }

    pub(super) fn initial_compilation_progress(&self) -> Vec<StageProgress> {
        self.dispatcher.initial_compilation_progress()
    }

    pub(super) fn request_shutdown(&mut self) {
        self.dispatcher.request_shutdown();
    }
}
