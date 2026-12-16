use std::ffi::CStr;
use std::sync::Arc;

use ash::vk;

mod pipeline;
mod pipeline_creation;
mod pipeline_state;
use pipeline::PipelineBackend;
use strum::EnumCount;
use strum_macros::{EnumCount, EnumIter};
mod pipeline_layouts_manager;

use super::Vertex;
use super::context::RenderFeatures;
pub(super) use pipeline_layouts_manager::PipelineDescriptorSetId;
use pipeline_layouts_manager::PipelineLayoutsManager;
pub(super) use pipeline_layouts_manager::descriptor_pool_requirements;
const PIPELINE_CACHE_PATH: &str = "pipeline.cache";

#[repr(usize)]
#[derive(Clone, Copy, EnumCount, EnumIter)]
pub(super) enum VertexInputId {
    Mesh,
}

impl VertexInputId {
    fn state(self) -> vk::PipelineVertexInputStateCreateInfo<'static> {
        match self {
            Self::Mesh => vk::PipelineVertexInputStateCreateInfo::default()
                .vertex_binding_descriptions(&Vertex::BINDINGS)
                .vertex_attribute_descriptions(&Vertex::ATTRIBUTES),
        }
    }
}

#[repr(usize)]
#[derive(Clone, Copy, EnumCount, EnumIter)]
pub(super) enum VertexShader {
    VertMain,
}

impl VertexShader {
    const fn entry_point(self) -> &'static CStr {
        match self {
            Self::VertMain => c"vertMain",
        }
    }
}

#[repr(usize)]
#[derive(Clone, Copy, EnumCount, EnumIter)]
pub(super) enum FragmentShader {
    FragMain,
    FragMainSrgb,
    FragMainSrgbUnorm,
}

impl FragmentShader {
    const fn entry_point(self) -> &'static CStr {
        match self {
            Self::FragMain => c"fragMain",
            Self::FragMainSrgb => c"fragMainSRGB",
            Self::FragMainSrgbUnorm => c"fragMainSRGBUnorm",
        }
    }
}

#[repr(usize)]
#[derive(Clone, Copy, EnumCount, EnumIter)]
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
pub(super) struct PipelineKey {
    pub(super) vertex_input: VertexInputId,
    pub(super) vertex: VertexShader,
    pub(super) fragment: FragmentShader,
    pub(super) descriptor_set_layouts: PipelineDescriptorSetId,
    pub(super) color_formats: ColorFormatsId,
}

impl PipelineKey {
    pub(super) fn main(color_formats: ColorFormatsId) -> Self {
        Self {
            vertex_input: VertexInputId::Mesh,
            vertex: VertexShader::VertMain,
            fragment: match color_formats {
                ColorFormatsId::Rgba16Float => FragmentShader::FragMain,
                ColorFormatsId::Bgra8Srgb | ColorFormatsId::Rgba8Srgb => FragmentShader::FragMainSrgb,
                ColorFormatsId::Bgra8Unorm | ColorFormatsId::Rgba8Unorm => FragmentShader::FragMainSrgbUnorm,
            },
            descriptor_set_layouts: PipelineDescriptorSetId::Mesh,
            color_formats,
        }
    }

    /// 五个维度拍平后的槽位总数，维度顺序：[vertex_input][vertex][fragment][descriptor_set_layouts][color_formats]
    const COUNT: usize = VertexInputId::COUNT
        * VertexShader::COUNT
        * FragmentShader::COUNT
        * PipelineDescriptorSetId::COUNT
        * ColorFormatsId::COUNT;
}

impl From<PipelineKey> for usize {
    /// 拍平下标，顺序与 `PipelineKey::COUNT` 一致；这是唯一的下标计算入口，避免手写维度顺序时写错
    fn from(key: PipelineKey) -> usize {
        let index = key.vertex_input as usize * VertexShader::COUNT + key.vertex as usize;
        let index = index * FragmentShader::COUNT + key.fragment as usize;
        let index = index * PipelineDescriptorSetId::COUNT + key.descriptor_set_layouts as usize;
        index * ColorFormatsId::COUNT + key.color_formats as usize
    }
}

pub(super) trait GraphicsShaderBackend {
    fn pipeline_layout(&self, id: PipelineDescriptorSetId) -> vk::PipelineLayout;
    fn descriptor_set_layouts(&self, id: PipelineDescriptorSetId) -> &[vk::DescriptorSetLayout];
    fn bind_pipeline(&mut self, command_buffer: vk::CommandBuffer, pipeline_key: PipelineKey, frame_index: usize);

    fn libraries_ready(&self) -> bool;
    fn release_frame(&mut self, frame_index: usize);
    fn request_shutdown(&self);
}

pub(super) fn choose_backend(vulkan_device: Arc<ash::Device>, render_features: RenderFeatures) -> Box<dyn GraphicsShaderBackend> {
    Box::new(PipelineBackend::new(vulkan_device, render_features))
}
