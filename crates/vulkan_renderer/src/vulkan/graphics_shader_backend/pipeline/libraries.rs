use crate::vulkan::context::DeviceContext;
use ash::vk;
use std::sync::{Arc, OnceLock};
use strum::{EnumCount, IntoEnumIterator};

use super::{
    FragmentOutputId, FragmentShader, GraphicsStateKey, PipelineDescriptorSetId, PipelineStore, VertexInputId, VertexShader,
};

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
