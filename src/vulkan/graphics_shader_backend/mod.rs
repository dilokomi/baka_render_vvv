use ash::vk;

mod pipeline;
use pipeline::PipelineBackend;
mod pipeline_layouts_manager;

use super::render::RenderFeatures;
pub use pipeline::PipelineKey;
pub use pipeline_layouts_manager::PipelineDescriptorSet;
pub use pipeline_layouts_manager::PipelineLayoutsManager;
const PIPELINE_CACHE_PATH: &str = "pipeline.cache";


pub trait GraphicsShaderBackend {
    fn get_pipeline_layout(&self, id: PipelineDescriptorSet) -> vk::PipelineLayout;
    fn get_descriptor_set_layouts(&self, id: PipelineDescriptorSet) -> Box<[vk::DescriptorSetLayout]>;
    fn bind_shader(&mut self, vulkan_device: &ash::Device, command_buffer: vk::CommandBuffer, shader_key: Option<pipeline::PipelineKey>);
    
    fn draw(&mut self, cmd: vk::CommandBuffer);
}

pub fn choose_backend(vulkan_device: & ash::Device,  render_features: &RenderFeatures) -> Box<dyn GraphicsShaderBackend> {
    return Box::new(PipelineBackend::new(vulkan_device));
}