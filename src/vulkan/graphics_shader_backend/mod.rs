use std::sync::Arc;

use ash::vk;

mod pipeline;
use pipeline::PipelineBackend;
use strum_macros::{EnumCount, EnumIter, IntoStaticStr};
mod pipeline_layouts_manager;

use super::render::RenderFeatures;
pub use pipeline::PipelineKey;
pub use pipeline_layouts_manager::descriptor_pool_requirements;
pub use pipeline_layouts_manager::PipelineDescriptorSetId;
pub use pipeline_layouts_manager::PipelineLayoutsManager;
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
pub trait GraphicsShaderBackend {
    fn get_pipeline_layout(&self, id: PipelineDescriptorSetId) -> vk::PipelineLayout;
    fn get_descriptor_set_layouts(&self, id: PipelineDescriptorSetId) -> Box<[vk::DescriptorSetLayout]>;
    fn bind_shader(&self, command_buffer: vk::CommandBuffer, shader_key: pipeline::PipelineKey, frame_index: usize);

    fn release_frame(&self, frame_index: usize);
    fn destroy(&self); //drop没办法控制销毁顺序
}

pub fn choose_backend(vulkan_device: Arc<ash::Device>, _render_features: &RenderFeatures) -> Box<dyn GraphicsShaderBackend> {
    return Box::new(PipelineBackend::new(vulkan_device));
}
