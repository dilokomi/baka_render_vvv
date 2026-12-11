use std::sync::Arc;

use ash::vk;

mod pipeline;
use pipeline::PipelineBackend;
use strum::EnumCount;
use strum_macros::{EnumCount, EnumIter, IntoStaticStr};
mod pipeline_layouts_manager;

use super::render::RenderFeatures;
pub use pipeline_layouts_manager::PipelineDescriptorSetId;
pub use pipeline_layouts_manager::PipelineLayoutsManager;
pub use pipeline_layouts_manager::descriptor_pool_requirements;
const PIPELINE_CACHE_PATH: &str = "pipeline.cache";

#[allow(non_camel_case_types)]
#[repr(usize)]
#[derive(Clone, Copy, EnumCount, IntoStaticStr, EnumIter)]
pub enum VertexShader {
    vertMain,
}
#[allow(non_camel_case_types)]
#[repr(usize)]
#[derive(Clone, Copy, EnumCount, IntoStaticStr, EnumIter)]
pub enum FragmentShader {
    fragMain,
    fragMainSdr,
}
#[repr(usize)]
#[derive(Clone, Copy, EnumCount, IntoStaticStr, EnumIter)]
pub enum ColorFormatsId {
    HDRSwapchain,
    SDRSwapchain,
}
impl ColorFormatsId {
    pub fn get_formats(&self) -> &[vk::Format] {
        match self {
            ColorFormatsId::HDRSwapchain => &[vk::Format::R16G16B16A16_SFLOAT],
            ColorFormatsId::SDRSwapchain => &[vk::Format::B8G8R8A8_SRGB],
        }
    }
}
#[derive(Clone, Copy)]
pub struct PipelineKey {
    pub vertex: VertexShader,
    pub fragment: FragmentShader,
    pub descriptor_set_layouts: PipelineDescriptorSetId,
    pub color_formats: ColorFormatsId,
}

impl PipelineKey {
    /// 四个维度拍平后的槽位总数，维度顺序：[vertex][fragment][descriptor_set_layouts][color_formats]
    const COUNT: usize = VertexShader::COUNT * FragmentShader::COUNT * PipelineDescriptorSetId::COUNT * ColorFormatsId::COUNT;
}

impl From<PipelineKey> for usize {
    /// 拍平下标，顺序与 `PipelineKey::COUNT` 一致；这是唯一的下标计算入口，避免手写维度顺序时写错
    fn from(key: PipelineKey) -> usize {
        let index = key.vertex as usize;
        let index = index * FragmentShader::COUNT + key.fragment as usize;
        let index = index * PipelineDescriptorSetId::COUNT + key.descriptor_set_layouts as usize;
        index * ColorFormatsId::COUNT + key.color_formats as usize
    }
}

pub trait GraphicsShaderBackend {
    fn get_pipeline_layout(&self, id: PipelineDescriptorSetId) -> vk::PipelineLayout;
    fn get_descriptor_set_layouts(&self, id: PipelineDescriptorSetId) -> &[vk::DescriptorSetLayout];
    fn bind_shader(&mut self, command_buffer: vk::CommandBuffer, shader_key: PipelineKey, frame_index: usize);

    fn release_frame(&mut self, frame_index: usize);
    fn destroy(&mut self); //drop没办法控制销毁顺序
}

pub fn choose_backend(vulkan_device: Arc<ash::Device>, _render_features: &RenderFeatures) -> Box<dyn GraphicsShaderBackend> {
    Box::new(PipelineBackend::new(vulkan_device))
}
