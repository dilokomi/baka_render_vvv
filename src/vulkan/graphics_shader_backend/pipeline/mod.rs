mod cache;
mod compilation;
mod creation;
mod state;

use crate::vulkan::context::DeviceContext;
use ash::vk;
use cache::PipelineCache;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use super::compilation::CompilationDispatcher;
use super::{
    ColorFormatsId, FragmentShader, GraphicsShaderBackend, GraphicsStateKey, PipelineDescriptorSetId, PipelineLayoutsManager,
    SHADER_SPV, VertexInputId, VertexShader,
};
use crate::vulkan::context::RenderFeatures;
use creation::PipelineLibraries;

struct PipelineStore {
    vulkan_device: Arc<DeviceContext>,
    pipeline_cache: PipelineCache,
    shader_module: vk::ShaderModule,
    libraries: Option<Box<PipelineLibraries>>,
    pipeline_layouts_manager: Arc<PipelineLayoutsManager>,
    /// 每个槽位只发布一次最终管线，直到 GPU 空闲且预热结束后统一销毁。
    pipelines: [OnceLock<vk::Pipeline>; GraphicsStateKey::COUNT],
    fast_linking: bool,
    /// 已占用的槽位数，包括正在编译的管线。
    occupied_slot_count: AtomicUsize,
}

impl PipelineStore {
    fn new(
        vulkan_device: Arc<DeviceContext>,
        render_features: RenderFeatures,
        pipeline_layouts_manager: Arc<PipelineLayoutsManager>,
    ) -> Self {
        let pipeline_cache = PipelineCache::open(Arc::clone(&vulkan_device));
        let shader_module = unsafe {
            let mut cursor = std::io::Cursor::new(SHADER_SPV);
            let shader_code = ash::util::read_spv(&mut cursor).expect("embedded SPIR-V is invalid");
            vulkan_device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&shader_code), None)
                .expect("Failed to create a shader module")
        };

        let libraries = render_features
            .contains(RenderFeatures::GraphicsPipelineLibrary)
            .then(|| Box::new(PipelineLibraries::new(Arc::clone(&vulkan_device))));
        Self {
            libraries,
            vulkan_device,
            pipeline_cache,
            shader_module,
            pipeline_layouts_manager,
            fast_linking: render_features
                .contains(RenderFeatures::GraphicsPipelineLibrary | RenderFeatures::GraphicsPipelineLibraryFastLinking),
            pipelines: std::array::from_fn(|_| OnceLock::new()),
            occupied_slot_count: AtomicUsize::new(0),
        }
    }

    fn get_or_create_pipeline(&self, key: GraphicsStateKey) -> vk::Pipeline {
        let index = usize::from(key);
        // get_or_init保证只执行一次(其他会阻塞)
        *self.pipelines[index].get_or_init(|| {
            self.occupied_slot_count.fetch_add(1, Ordering::Relaxed);
            if self.libraries.is_none() {
                return self.compile_pipeline(key);
            }

            let flags = if self.fast_linking {
                vk::PipelineCreateFlags::empty()
            } else {
                vk::PipelineCreateFlags::LINK_TIME_OPTIMIZATION_EXT
            };
            self.link_pipeline(key, flags).expect("Failed to link pipeline")
        })
    }
}

impl Drop for PipelineStore {
    fn drop(&mut self) {
        for slot in &mut self.pipelines {
            if let Some(pipeline) = slot.take() {
                unsafe { self.vulkan_device.destroy_pipeline(pipeline, None) };
            }
        }
        drop(self.libraries.take());
        unsafe {
            self.vulkan_device.destroy_shader_module(self.shader_module, None);
        }
    }
}

pub(super) struct PipelineBackend {
    dispatcher: CompilationDispatcher,
    store: Arc<PipelineStore>,
}

impl PipelineBackend {
    pub(super) fn new(
        vulkan_device: Arc<DeviceContext>,
        render_features: RenderFeatures,
        pipeline_layouts_manager: Arc<PipelineLayoutsManager>,
    ) -> Self {
        let store = Arc::new(PipelineStore::new(vulkan_device, render_features, pipeline_layouts_manager));
        let plan = compilation::create_plan(&store);
        let dispatcher = CompilationDispatcher::new(plan);
        Self { dispatcher, store }
    }
}

impl GraphicsShaderBackend for PipelineBackend {
    fn is_shader_object(&self) -> bool {
        false
    }

    fn bind_graphics_state(&mut self, command_buffer: vk::CommandBuffer, key: GraphicsStateKey) {
        let pipeline = self.store.get_or_create_pipeline(key);
        unsafe {
            self.store
                .vulkan_device
                .cmd_bind_pipeline(command_buffer, vk::PipelineBindPoint::GRAPHICS, pipeline);
        }
    }

    fn initial_compilation_complete(&self) -> bool {
        self.dispatcher.initial_compilation_complete()
    }

    fn initial_compilation_progress(&self) -> Vec<super::StageProgress> {
        self.dispatcher.initial_compilation_progress()
    }

    fn request_shutdown(&mut self) {
        self.dispatcher.request_shutdown();
    }
}
