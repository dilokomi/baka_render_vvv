mod cache;
mod compilation;
mod pipeline;
mod pipeline_layouts_manager;
mod shader_object;

use crate::vulkan::context::{DeviceContext, RenderFeatures};
use crate::vulkan::frame::FrameIndex;
use ash::vk;
use std::ffi::CStr;
use std::sync::Arc;
use strum_macros::{EnumCount, EnumIter, IntoStaticStr, VariantArray};

use pipeline::PipelineBackend;
use pipeline_layouts_manager::PipelineLayoutsManager;
pub(super) use pipeline_layouts_manager::{PipelineDescriptorSetId, descriptor_pool_requirements};

/// 内嵌的 SPIR-V shader
const SHADER_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shader.spv"));

#[repr(usize)]
#[derive(Clone, Copy, EnumCount, EnumIter, VariantArray)]
pub(super) enum VertexInputId {
    Mesh,
}

// 枚举成员与 Slang 入口同名，编译期生成以 NUL 结尾的静态 C 字符串。
macro_rules! shader_entries {
    ($name:ident { $($entry:ident),+ $(,)? }) => {
        #[allow(non_camel_case_types)]
        #[repr(usize)]
        #[derive(Clone, Copy, EnumCount, EnumIter, VariantArray, IntoStaticStr)]
        pub(super) enum $name { $($entry),+ }

        impl $name {
            const fn entry_point(self) -> &'static CStr {
                match self {
                    $(Self::$entry => const {
                        match CStr::from_bytes_with_nul(concat!(stringify!($entry), "\0").as_bytes()) {
                            Ok(name) => name,
                            Err(_) => panic!("Invalid shader entry point"),
                        }
                    }),+
                }
            }
        }
    };
}

shader_entries!(VertexShader { vertMain });
shader_entries!(FragmentShader {
    fragMain,
    fragMainSRGB,
    fragMainSRGBUnorm
});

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
    pub(super) vertex_input: VertexInputId,
    pub(super) vertex: VertexShader,
    pub(super) fragment: FragmentShader,
    pub(super) descriptor_set_layouts: PipelineDescriptorSetId,
    pub(super) color_formats: ColorFormatsId,
}

impl GraphicsStateKey {
    pub(super) fn main(color_formats: ColorFormatsId) -> Self {
        Self {
            vertex_input: VertexInputId::Mesh,
            vertex: VertexShader::vertMain,
            fragment: match color_formats {
                ColorFormatsId::Rgba16Float => FragmentShader::fragMain,
                ColorFormatsId::Bgra8Srgb | ColorFormatsId::Rgba8Srgb => FragmentShader::fragMainSRGB,
                ColorFormatsId::Bgra8Unorm | ColorFormatsId::Rgba8Unorm => FragmentShader::fragMainSRGBUnorm,
            },
            descriptor_set_layouts: PipelineDescriptorSetId::Mesh,
            color_formats,
        }
    }
}

pub(crate) use compilation::StageProgress;

pub(super) trait GraphicsShaderBackend {
    fn pipeline_layout(&self, id: PipelineDescriptorSetId) -> vk::PipelineLayout;
    fn descriptor_set_layouts(&self, id: PipelineDescriptorSetId) -> &[vk::DescriptorSetLayout];
    fn bind_graphics_state(&mut self, command_buffer: vk::CommandBuffer, key: GraphicsStateKey, frame_index: FrameIndex);

    fn initial_compilation_complete(&self) -> bool;
    fn initial_compilation_progress(&self) -> Vec<StageProgress>;
    fn release_frame(&mut self, frame_index: FrameIndex);
    fn request_shutdown(&mut self);
}

pub(super) fn choose_backend(
    vulkan_device: Arc<DeviceContext>,
    render_features: RenderFeatures,
) -> Box<dyn GraphicsShaderBackend> {
    if render_features.contains(RenderFeatures::ShaderObject) {
        Box::new(shader_object::ShaderObjectBackend::new(vulkan_device))
    } else {
        Box::new(PipelineBackend::new(vulkan_device, render_features))
    }
}
