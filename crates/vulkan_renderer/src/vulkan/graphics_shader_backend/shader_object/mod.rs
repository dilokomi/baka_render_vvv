mod binary;
mod cache;
mod compilation;
mod creation;
mod state;

use super::{
    DeviceContext, FragmentShader, GraphicsStateKey, PipelineDescriptorSetId, PipelineLayoutsManager, SHADER_SPV, VertexShader,
};
use ash::vk;
use compilation::ShaderEntry;
use redb::Database;
use std::sync::{Arc, OnceLock};
use strum::EnumCount;

pub(super) struct ShaderStore {
    device: Arc<DeviceContext>,
    loader: ash::ext::shader_object::Device,
    layouts: Arc<PipelineLayoutsManager>,
    cache: cache::ShaderObjectCache,
    spirv: Box<[u32]>,
    vertex_shaders: [[OnceLock<vk::ShaderEXT>; PipelineDescriptorSetId::COUNT]; VertexShader::COUNT],
    fragment_shaders: [[OnceLock<vk::ShaderEXT>; PipelineDescriptorSetId::COUNT]; FragmentShader::COUNT],
}

impl Drop for ShaderStore {
    fn drop(&mut self) {
        // 提前关机时只销毁已经创建的 Shader.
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

impl ShaderStore {
    pub(super) fn new(device: Arc<DeviceContext>, layouts: Arc<PipelineLayoutsManager>, db: Arc<Database>) -> Self {
        Self {
            loader: ash::ext::shader_object::Device::new(device.instance(), &device),
            layouts,
            cache: cache::ShaderObjectCache::new(db).expect("Failed to initialize shader object cache"),
            spirv: ash::util::read_spv(&mut std::io::Cursor::new(SHADER_SPV))
                .expect("Invalid SPIR-V")
                .into_boxed_slice(),
            vertex_shaders: std::array::from_fn(|_| Default::default()),
            fragment_shaders: std::array::from_fn(|_| Default::default()),
            device,
        }
    }

    pub(super) fn bind(&self, cmd: vk::CommandBuffer, key: GraphicsStateKey) {
        let layout = PipelineDescriptorSetId::Graphics;
        let vertex = self.get_or_create_shader(ShaderEntry::Vertex(key.state.vertex()), layout);
        let fragment = self.get_or_create_shader(ShaderEntry::Fragment(key.state.fragment()), layout);
        unsafe {
            self.loader.cmd_bind_shaders(
                cmd,
                &[vk::ShaderStageFlags::VERTEX, vk::ShaderStageFlags::FRAGMENT],
                &[vertex, fragment],
            );
        }
        self.set_dynamic_state(cmd, key.input_id(), key.color_formats);
    }
}
