mod cache;
mod compilation;
mod pipeline;
mod shader_object;

use super::pipeline_layouts_manager::{PipelineDescriptorSetId, PipelineLayoutsManager};
use crate::vulkan::context::{DeviceContext, RenderFeatures, VulkanContext};
use ash::vk;

use std::sync::Arc;
use strum_macros::{EnumCount, EnumIter, VariantArray};

use compilation::CompilationDispatcher;
use pipeline::PipelineStore;
use redb::Database;
use shader_object::ShaderStore;

/// 内嵌的 SPIR-V shader
const SHADER_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shader.spv"));

use communication::{
    graphics::{FragmentShader, GraphicsState, GraphicsStateId, OutputSrgb, OutputUnorm, VertexShader},
    mesh::VertexLayout,
};

#[derive(Clone, Copy)]
struct VertexInputId(Option<VertexLayout>);
impl VertexInputId {
    const COUNT: usize = <VertexLayout as strum::EnumCount>::COUNT + 1;
    fn iter() -> impl Iterator<Item = Self> {
        use strum::IntoEnumIterator;
        VertexLayout::iter().map(Some).chain(std::iter::once(None)).map(Self)
    }
    fn index(self) -> usize {
        self.0.map_or(Self::COUNT - 1, |layout| layout as usize)
    }
    fn input(self) -> &'static super::vertex_input::VertexInput {
        static EMPTY: std::sync::LazyLock<super::vertex_input::VertexInput> = std::sync::LazyLock::new(Default::default);
        match self.0 {
            Some(layout) => super::vertex_input::VertexInput::for_layout(layout),
            None => &EMPTY,
        }
    }
}

#[repr(usize)]
#[derive(Clone, Copy, EnumCount, EnumIter, VariantArray)]
pub(super) enum ColorFormatsId {
    Rgba16Float,
    Bgra8Srgb,
    Rgba8Srgb,
    Bgra8Unorm,
    Rgba8Unorm,
}
impl ColorFormatsId {
    pub(super) fn from_swapchain_format(format: vk::Format) -> Self {
        match format {
            vk::Format::R16G16B16A16_SFLOAT => Self::Rgba16Float,
            vk::Format::B8G8R8A8_SRGB => Self::Bgra8Srgb,
            vk::Format::R8G8B8A8_SRGB => Self::Rgba8Srgb,
            vk::Format::B8G8R8A8_UNORM => Self::Bgra8Unorm,
            vk::Format::R8G8B8A8_UNORM => Self::Rgba8Unorm,
            _ => unreachable!("Unsupported swapchain format: {format:?}"),
        }
    }

    fn formats(self) -> &'static [vk::Format] {
        match self {
            Self::Rgba16Float => &[vk::Format::R16G16B16A16_SFLOAT],
            Self::Bgra8Srgb => &[vk::Format::B8G8R8A8_SRGB],
            Self::Rgba8Srgb => &[vk::Format::R8G8B8A8_SRGB],
            Self::Bgra8Unorm => &[vk::Format::B8G8R8A8_UNORM],
            Self::Rgba8Unorm => &[vk::Format::R8G8B8A8_UNORM],
        }
    }
}
#[derive(Clone, Copy)]
pub(super) struct GraphicsStateKey {
    state: GraphicsStateId,
    color_formats: ColorFormatsId,
}

impl GraphicsStateKey {
    fn input_id(self) -> VertexInputId {
        VertexInputId(self.state.layout())
    }

    pub(super) fn scene(state: GraphicsStateId) -> Self {
        debug_assert!(state.layout().is_some());
        Self {
            state,
            color_formats: ColorFormatsId::Rgba16Float,
        }
    }

    pub(super) fn output(color_formats: ColorFormatsId) -> Option<Self> {
        let state = match color_formats {
            ColorFormatsId::Rgba16Float => return None,
            ColorFormatsId::Bgra8Srgb | ColorFormatsId::Rgba8Srgb => OutputSrgb::ID,
            ColorFormatsId::Bgra8Unorm | ColorFormatsId::Rgba8Unorm => OutputUnorm::ID,
        };
        debug_assert!(state.layout().is_none() && state.object_type().is_none());
        Some(Self { state, color_formats })
    }
}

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
