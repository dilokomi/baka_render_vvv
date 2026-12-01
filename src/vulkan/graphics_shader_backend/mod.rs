use ash::vk;

mod pipeline;
use pipeline::PipelineBackend;
use strum_macros::{EnumCount, IntoStaticStr};
mod pipeline_layouts_manager;

use super::render::RenderFeatures;
pub use pipeline::PipelineKey;
pub use pipeline_layouts_manager::PipelineDescriptorSetId;
pub use pipeline_layouts_manager::PipelineLayoutsManager;
const PIPELINE_CACHE_PATH: &str = "pipeline.cache";

#[allow(non_camel_case_types)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, EnumCount, IntoStaticStr)]
pub enum VertexShader {
    vertMain,
}
#[allow(non_camel_case_types)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, EnumCount, IntoStaticStr)]
pub enum FragmentShader {
    fragMain,
    fragMainSdr,
}
pub trait GraphicsShaderBackend {
    fn get_pipeline_layout(&self, id: PipelineDescriptorSetId) -> vk::PipelineLayout;
    fn get_descriptor_set_layouts(&self, id: PipelineDescriptorSetId) -> Box<[vk::DescriptorSetLayout]>;
    fn bind_shader(
        &mut self,
        vulkan_device: &ash::Device,
        command_buffer: vk::CommandBuffer,
        shader_key: Option<pipeline::PipelineKey>,
    );

    ///销毁后端持有的所有Vulkan对象,必须在`destroy_device`之前调用
    fn destroy(&mut self, vulkan_device: &ash::Device);
}

pub fn choose_backend(vulkan_device: &ash::Device, _render_features: &RenderFeatures) -> Box<dyn GraphicsShaderBackend> {
    return Box::new(PipelineBackend::new(vulkan_device));
}
