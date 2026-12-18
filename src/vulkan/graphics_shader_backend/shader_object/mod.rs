mod cache;
mod compilation;
mod creation;
mod state;

use super::compilation::CompilationDispatcher;
use super::{
    DeviceContext, FragmentShader, FrameIndex, GraphicsShaderBackend, GraphicsStateKey, PipelineDescriptorSetId,
    PipelineLayoutsManager, SHADER_SPV, StageProgress, VertexShader,
};
use ash::vk;
use compilation::ShaderEntry;
use std::sync::{Arc, OnceLock};
use strum::EnumCount;

struct ShaderStore {
    device: Arc<DeviceContext>,
    loader: ash::ext::shader_object::Device,
    layouts: PipelineLayoutsManager,
    cache: Arc<cache::ShaderObjectCache>,
    spirv: Box<[u32]>,
    vertex_shaders: [[OnceLock<vk::ShaderEXT>; PipelineDescriptorSetId::COUNT]; VertexShader::COUNT],
    fragment_shaders: [[OnceLock<vk::ShaderEXT>; PipelineDescriptorSetId::COUNT]; FragmentShader::COUNT],
}

impl Drop for ShaderStore {
    fn drop(&mut self) {
        // 提前关机时只销毁已经创建的 Shader。
        for shader in self
            .vertex_shaders
            .iter()
            .chain(&self.fragment_shaders)
            .flatten()
            .filter_map(OnceLock::get)
        {
            unsafe { self.loader.destroy_shader(*shader, None) };
        }
    }
}

pub(super) struct ShaderObjectBackend {
    dispatcher: CompilationDispatcher,
    store: Arc<ShaderStore>,
}

impl ShaderObjectBackend {
    pub(super) fn new(device: Arc<DeviceContext>) -> Self {
        let store = Arc::new(ShaderStore {
            loader: ash::ext::shader_object::Device::new(device.instance(), &device),
            layouts: PipelineLayoutsManager::new(Arc::clone(&device)),
            cache: Arc::new(cache::ShaderObjectCache::open().expect("Failed to initialize shader object cache")),
            spirv: ash::util::read_spv(&mut std::io::Cursor::new(SHADER_SPV))
                .expect("Invalid SPIR-V")
                .into_boxed_slice(),
            vertex_shaders: std::array::from_fn(|_| Default::default()),
            fragment_shaders: std::array::from_fn(|_| Default::default()),
            device,
        });
        let dispatcher = CompilationDispatcher::new(compilation::create_plan(&store));
        Self { dispatcher, store }
    }
}

impl GraphicsShaderBackend for ShaderObjectBackend {
    fn pipeline_layout(&self, id: PipelineDescriptorSetId) -> vk::PipelineLayout {
        self.store.layouts.pipeline_layout(id)
    }

    fn descriptor_set_layouts(&self, id: PipelineDescriptorSetId) -> &[vk::DescriptorSetLayout] {
        self.store.layouts.descriptor_set_layouts(id)
    }

    fn bind_graphics_state(&mut self, cmd: vk::CommandBuffer, key: GraphicsStateKey, _frame_index: FrameIndex) {
        let layout = key.descriptor_set_layouts;
        let vertex = self.store.get_or_create_shader(ShaderEntry::Vertex(key.vertex), layout);
        let fragment = self.store.get_or_create_shader(ShaderEntry::Fragment(key.fragment), layout);
        unsafe {
            self.store.loader.cmd_bind_shaders(
                cmd,
                &[vk::ShaderStageFlags::VERTEX, vk::ShaderStageFlags::FRAGMENT],
                &[vertex, fragment],
            );
        }
        self.store.set_dynamic_state(cmd, key.vertex_input, key.color_formats);
    }

    fn initial_compilation_complete(&self) -> bool {
        self.dispatcher.initial_compilation_complete()
    }

    fn initial_compilation_progress(&self) -> Vec<StageProgress> {
        self.dispatcher.initial_compilation_progress()
    }

    fn release_frame(&mut self, _frame_index: FrameIndex) {}

    fn request_shutdown(&mut self) {
        self.dispatcher.request_shutdown();
    }
}
