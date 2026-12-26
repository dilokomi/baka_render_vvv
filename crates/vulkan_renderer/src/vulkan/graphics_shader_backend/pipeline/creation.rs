use crate::vulkan::context::DeviceContext;
use ash::vk::{self, GraphicsPipelineLibraryFlagsEXT as Parts};
use std::sync::{Arc, OnceLock};
use strum::{EnumCount, IntoEnumIterator};

use super::{
    FragmentOutputId, FragmentShader, GraphicsStateKey, PipelineDescriptorSetId, PipelineStore, VertexInputId, VertexShader,
    state,
};

impl VertexInputId {
    fn state(self) -> vk::PipelineVertexInputStateCreateInfo<'static> {
        let input = self.input();
        vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&input.bindings)
            .vertex_attribute_descriptions(&input.attributes)
    }
}

#[derive(Clone, Copy)]
pub(super) enum LibraryKey {
    VertexInput(VertexInputId),
    PreRasterization(VertexShader, PipelineDescriptorSetId),
    FragmentShader(FragmentShader, PipelineDescriptorSetId),
    FragmentOutput(FragmentOutputId),
}

impl LibraryKey {
    const COMMON_COUNT: usize = VertexInputId::COUNT + VertexShader::COUNT + FragmentShader::COUNT;
    pub(super) const COUNT: usize = Self::COMMON_COUNT + FragmentOutputId::COUNT;
    pub(super) const COUNT_WITH_UNUSED_ATTACHMENTS: usize = Self::COMMON_COUNT + FragmentOutputId::COUNT_WITH_UNUSED_ATTACHMENTS;

    fn common() -> impl Iterator<Item = Self> {
        VertexInputId::iter()
            .map(Self::VertexInput)
            .chain(VertexShader::iter().map(|shader| Self::PreRasterization(shader, PipelineDescriptorSetId::Graphics)))
            .chain(FragmentShader::iter().map(|shader| Self::FragmentShader(shader, PipelineDescriptorSetId::Graphics)))
    }

    pub(super) fn all() -> impl Iterator<Item = Self> {
        Self::common().chain(FragmentOutputId::all().map(Self::FragmentOutput))
    }

    pub(super) fn all_with_unused_attachments() -> impl Iterator<Item = Self> {
        Self::common().chain(FragmentOutputId::all_with_unused_attachments().map(Self::FragmentOutput))
    }

    fn for_pipeline(key: GraphicsStateKey) -> [Self; 4] {
        [
            Self::VertexInput(key.input_id()),
            Self::PreRasterization(key.vertex(), PipelineDescriptorSetId::Graphics),
            Self::FragmentShader(key.fragment(), PipelineDescriptorSetId::Graphics),
            Self::FragmentOutput(key.fragment_output_id()),
        ]
    }
}

pub(super) struct PipelineLibraries {
    device: Arc<DeviceContext>,
    vertex_input: [OnceLock<vk::Pipeline>; VertexInputId::COUNT],
    pre_rasterization: [[OnceLock<vk::Pipeline>; PipelineDescriptorSetId::COUNT]; VertexShader::COUNT],
    fragment_shader: [[OnceLock<vk::Pipeline>; PipelineDescriptorSetId::COUNT]; FragmentShader::COUNT],
    fragment_output: Box<[OnceLock<vk::Pipeline>]>,
}

impl PipelineLibraries {
    pub(super) fn new(device: Arc<DeviceContext>, unused_attachments: bool) -> Self {
        let count = if unused_attachments {
            FragmentOutputId::COUNT_WITH_UNUSED_ATTACHMENTS
        } else {
            FragmentOutputId::COUNT
        };
        Self {
            device,
            vertex_input: std::array::from_fn(|_| OnceLock::new()),
            pre_rasterization: std::array::from_fn(|_| std::array::from_fn(|_| OnceLock::new())),
            fragment_shader: std::array::from_fn(|_| std::array::from_fn(|_| OnceLock::new())),
            fragment_output: super::create_slots(count),
        }
    }

    fn slot(&self, key: LibraryKey) -> &OnceLock<vk::Pipeline> {
        match key {
            LibraryKey::VertexInput(id) => &self.vertex_input[id.index()],
            LibraryKey::PreRasterization(shader, layout) => &self.pre_rasterization[shader as usize][layout as usize],
            LibraryKey::FragmentShader(shader, layout) => &self.fragment_shader[shader as usize][layout as usize],
            LibraryKey::FragmentOutput(id) => &self.fragment_output[id.index()],
        }
    }

    pub(super) fn get_or_create(&self, store: &PipelineStore, key: LibraryKey) -> vk::Pipeline {
        *self.slot(key).get_or_init(|| match key {
            LibraryKey::VertexInput(id) => store.create_vertex_input(id),
            LibraryKey::PreRasterization(shader, layout) => store.create_pre_rasterization(shader, layout),
            LibraryKey::FragmentShader(shader, layout) => store.create_fragment_shader(shader, layout),
            LibraryKey::FragmentOutput(id) => store.create_fragment_output(id),
        })
    }

    pub(super) fn for_pipeline(&self, store: &PipelineStore, key: GraphicsStateKey) -> [vk::Pipeline; 4] {
        LibraryKey::for_pipeline(key).map(|part| self.get_or_create(store, part))
    }
}

impl Drop for PipelineLibraries {
    fn drop(&mut self) {
        let slots = self
            .vertex_input
            .iter_mut()
            .chain(self.pre_rasterization.iter_mut().flatten())
            .chain(self.fragment_shader.iter_mut().flatten())
            .chain(self.fragment_output.iter_mut());
        for slot in slots {
            if let Some(handle) = slot.take() {
                unsafe { self.device.destroy_pipeline(handle, None) };
            }
        }
    }
}

impl PipelineStore {
    pub(super) fn link_pipeline(
        &self,
        key: GraphicsStateKey,
        flags: vk::PipelineCreateFlags,
    ) -> Result<vk::Pipeline, vk::Result> {
        // 先按需创建四个库,再获取缓存读锁,避免在等待库编译时递归加锁.
        let libraries = self.libraries.as_ref().expect("GPL is disabled").for_pipeline(self, key);
        let mut link = vk::PipelineLibraryCreateInfoKHR::default().libraries(&libraries);
        let info = vk::GraphicsPipelineCreateInfo::default()
            .flags(flags)
            .layout(
                self.pipeline_layouts_manager
                    .pipeline_layout(PipelineDescriptorSetId::Graphics),
            )
            .push_next(&mut link);
        self.create_pipeline(info)
    }

    pub(super) fn compile_pipeline(&self, key: GraphicsStateKey) -> vk::Pipeline {
        let _span = tracing::info_span!("create_pipeline").entered();

        let shader_stages = [
            state::shader_stage(self.shader_module, vk::ShaderStageFlags::VERTEX, key.vertex().entry_point()),
            state::shader_stage(
                self.shader_module,
                vk::ShaderStageFlags::FRAGMENT,
                key.fragment().entry_point(),
            ),
        ];
        let vertex_input_info = key.input_id().state();
        let input_assembly_info = state::input_assembly();
        let viewport_state_info = vk::PipelineViewportStateCreateInfo::default();
        let rasterizer_info = state::rasterization();
        let multisampling_info = state::multisample();
        let fragment_output_id = key.fragment_output_id();
        let color_blend_info = state::color_blend(fragment_output_id);
        let mut locations = fragment_output_id.location_info();
        let attachment_formats = fragment_output_id.formats();
        let mut rendering = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(&attachment_formats[..fragment_output_id.count()]);
        let dynamic_state_info = state::dynamic_states();

        let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&shader_stages)
            .vertex_input_state(&vertex_input_info)
            .input_assembly_state(&input_assembly_info)
            .viewport_state(&viewport_state_info)
            .rasterization_state(&rasterizer_info)
            .multisample_state(&multisampling_info)
            .color_blend_state(&color_blend_info)
            .dynamic_state(&dynamic_state_info)
            .layout(
                self.pipeline_layouts_manager
                    .pipeline_layout(PipelineDescriptorSetId::Graphics),
            )
            .push_next(&mut rendering)
            .push_next(&mut locations);

        self.create_pipeline(pipeline_info)
            .expect("Failed to create a graphics pipeline")
    }

    fn create_pipeline(&self, info: vk::GraphicsPipelineCreateInfo<'_>) -> Result<vk::Pipeline, vk::Result> {
        // 读锁覆盖管线创建,避免与缓存导出并发.
        let cache = self.pipeline_cache.handle.read().unwrap();
        unsafe { self.vulkan_device.create_graphics_pipelines(*cache, &[info], None) }
            .map(|handles| handles[0])
            .map_err(|(_, err)| err)
    }

    fn create_library(&self, part: Parts, info: vk::GraphicsPipelineCreateInfo<'_>) -> vk::Pipeline {
        let mut library = vk::GraphicsPipelineLibraryCreateInfoEXT::default().flags(part);
        let mut flags = vk::PipelineCreateFlags::LIBRARY_KHR;
        if !self.fast_linking {
            flags |= vk::PipelineCreateFlags::RETAIN_LINK_TIME_OPTIMIZATION_INFO_EXT;
        }
        let info = info.flags(flags).push_next(&mut library);
        self.create_pipeline(info)
            .expect("Failed to create a graphics pipeline library")
    }

    fn create_vertex_input(&self, id: VertexInputId) -> vk::Pipeline {
        let input = id.state();
        let assembly = state::input_assembly();
        let dynamic = state::vertex_input_dynamic_states();
        let info = vk::GraphicsPipelineCreateInfo::default()
            .vertex_input_state(&input)
            .input_assembly_state(&assembly)
            .dynamic_state(&dynamic);
        self.create_library(Parts::VERTEX_INPUT_INTERFACE, info)
    }

    fn create_pre_rasterization(&self, shader: VertexShader, layout: PipelineDescriptorSetId) -> vk::Pipeline {
        let stages = [state::shader_stage(
            self.shader_module,
            vk::ShaderStageFlags::VERTEX,
            shader.entry_point(),
        )];
        let viewport = vk::PipelineViewportStateCreateInfo::default();
        let rasterization = state::rasterization();
        let dynamic = state::pre_rasterization_dynamic_states();
        let mut rendering = vk::PipelineRenderingCreateInfo::default();
        let info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .viewport_state(&viewport)
            .rasterization_state(&rasterization)
            .dynamic_state(&dynamic)
            .layout(self.pipeline_layouts_manager.pipeline_layout(layout))
            .push_next(&mut rendering);
        self.create_library(Parts::PRE_RASTERIZATION_SHADERS, info)
    }

    fn create_fragment_shader(&self, shader: FragmentShader, layout: PipelineDescriptorSetId) -> vk::Pipeline {
        let stages = [state::shader_stage(
            self.shader_module,
            vk::ShaderStageFlags::FRAGMENT,
            shader.entry_point(),
        )];
        let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default();
        let multisample = state::multisample();
        let mut rendering = vk::PipelineRenderingCreateInfo::default();
        let info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .depth_stencil_state(&depth_stencil)
            .multisample_state(&multisample)
            .layout(self.pipeline_layouts_manager.pipeline_layout(layout))
            .push_next(&mut rendering);
        self.create_library(Parts::FRAGMENT_SHADER, info)
    }

    fn create_fragment_output(&self, fragment_output_id: FragmentOutputId) -> vk::Pipeline {
        let multisample = state::multisample();
        let blend = state::color_blend(fragment_output_id);
        let mut locations = fragment_output_id.location_info();
        let attachment_formats = fragment_output_id.formats();
        let mut rendering = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(&attachment_formats[..fragment_output_id.count()]);
        let info = vk::GraphicsPipelineCreateInfo::default()
            .multisample_state(&multisample)
            .color_blend_state(&blend)
            .push_next(&mut locations)
            .push_next(&mut rendering);
        self.create_library(Parts::FRAGMENT_OUTPUT_INTERFACE, info)
    }
}
