use std::sync::Arc;

use ash::vk;

mod pipeline;
use pipeline::PipelineBackend;
use strum_macros::{EnumCount, EnumIter, IntoStaticStr};
mod pipeline_layouts_manager;

use super::render::RenderFeatures;
pub use pipeline_layouts_manager::PipelineDescriptorSetId;
pub use pipeline_layouts_manager::PipelineLayoutsManager;
pub use pipeline_layouts_manager::descriptor_pool_requirements;
const PIPELINE_CACHE_PATH: &str = "pipeline.cache";

#[allow(non_camel_case_types)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, EnumCount, IntoStaticStr, EnumIter)]
pub enum VertexShader {
    vertMain,
}
#[allow(non_camel_case_types)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, EnumCount, IntoStaticStr, EnumIter)]
pub enum FragmentShader {
    fragMain,
    fragMainSdr,
}
#[derive(Clone, Copy, PartialEq, Eq, Hash, EnumCount, IntoStaticStr, EnumIter)]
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
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct PipelineKey {
    pub vertex: VertexShader,
    pub fragment: FragmentShader,
    pub descriptor_set_layouts: PipelineDescriptorSetId,
    pub color_formats: ColorFormatsId,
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
