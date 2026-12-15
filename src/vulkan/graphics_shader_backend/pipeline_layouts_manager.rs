use std::sync::Arc;

use ash::vk;
use strum::{EnumCount, IntoEnumIterator};
use strum_macros::{EnumCount, EnumIter};

use crate::vulkan::render::MAX_FRAMES_IN_FLIGHT;

#[repr(usize)]
#[derive(Clone, Copy, EnumCount, EnumIter)]
enum DescriptorSetLayoutId {
    Camera,
}

impl DescriptorSetLayoutId {
    fn bindings(self) -> &'static [vk::DescriptorSetLayoutBinding<'static>] {
        match self {
            //这里不能用::default(),因为trait 方法不能作为编译期常量
            //TODO 等#![feature(const_default)]进正式版用::default()
            Self::Camera => &[vk::DescriptorSetLayoutBinding {
                binding: 0,
                descriptor_type: vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count: 1,
                stage_flags: vk::ShaderStageFlags::VERTEX,
                p_immutable_samplers: std::ptr::null(),
                _marker: std::marker::PhantomData,
            }],
        }
    }
}

#[repr(usize)]
#[derive(Clone, Copy, EnumCount, EnumIter)]
pub(in crate::vulkan) enum PipelineDescriptorSetId {
    Mesh,
}

impl PipelineDescriptorSetId {
    fn layout_ids(self) -> &'static [DescriptorSetLayoutId] {
        match self {
            Self::Mesh => &[DescriptorSetLayoutId::Camera],
        }
    }
}

pub(in crate::vulkan) fn descriptor_pool_requirements() -> (u32, Vec<vk::DescriptorPoolSize>) {
    pool_requirements_for_layouts(PipelineDescriptorSetId::iter().flat_map(|id| id.layout_ids().iter().copied()))
}

fn pool_requirements_for_layouts(layouts: impl IntoIterator<Item = DescriptorSetLayoutId>) -> (u32, Vec<vk::DescriptorPoolSize>) {
    let mut max_sets = 0u32;
    let mut bindings = Vec::new();
    for layout in layouts {
        max_sets += MAX_FRAMES_IN_FLIGHT as u32;
        bindings.extend(layout.bindings());
    }
    let pool_sizes = descriptor_pool_sizes(bindings);
    (max_sets, pool_sizes)
}

fn descriptor_pool_sizes(
    bindings: impl IntoIterator<Item = vk::DescriptorSetLayoutBinding<'static>>,
) -> Vec<vk::DescriptorPoolSize> {
    let mut pool_sizes: Vec<vk::DescriptorPoolSize> = Vec::new();
    for binding in bindings {
        let count = binding.descriptor_count * MAX_FRAMES_IN_FLIGHT as u32;
        if count == 0 {
            continue;
        }
        if let Some(size) = pool_sizes.iter_mut().find(|size| size.ty == binding.descriptor_type) {
            size.descriptor_count += count;
        } else {
            pool_sizes.push(
                vk::DescriptorPoolSize::default()
                    .ty(binding.descriptor_type)
                    .descriptor_count(count),
            );
        }
    }
    pool_sizes
}

pub(super) struct PipelineLayoutsManager {
    vulkan_device: Arc<ash::Device>,
    descriptor_set_layouts: [vk::DescriptorSetLayout; DescriptorSetLayoutId::COUNT],
    descriptor_set_layouts_by_pipeline: [Box<[vk::DescriptorSetLayout]>; PipelineDescriptorSetId::COUNT],
    pipeline_layouts: [vk::PipelineLayout; PipelineDescriptorSetId::COUNT],
}

impl PipelineLayoutsManager {
    pub(super) fn new(vulkan_device: Arc<ash::Device>) -> Self {
        let mut layout_iter = DescriptorSetLayoutId::iter();
        let descriptor_set_layouts: [vk::DescriptorSetLayout; DescriptorSetLayoutId::COUNT] = std::array::from_fn(|_| {
            let bindings = layout_iter.next().unwrap().bindings();
            unsafe {
                vulkan_device
                    .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)
                    .expect("Failed to create a descriptor set layout")
            }
        });

        let mut id_iter = PipelineDescriptorSetId::iter();
        let descriptor_set_layouts_by_pipeline: [Box<[vk::DescriptorSetLayout]>; PipelineDescriptorSetId::COUNT] =
            std::array::from_fn(|_| {
                let id = id_iter.next().unwrap();
                id.layout_ids().iter().map(|i| descriptor_set_layouts[*i as usize]).collect()
            });
        let mut id_iter = PipelineDescriptorSetId::iter();
        let pipeline_layouts: [vk::PipelineLayout; PipelineDescriptorSetId::COUNT] = std::array::from_fn(|_| {
            let id = id_iter.next().unwrap();
            unsafe {
                vulkan_device
                    .create_pipeline_layout(
                        &vk::PipelineLayoutCreateInfo::default().set_layouts(&descriptor_set_layouts_by_pipeline[id as usize]),
                        None,
                    )
                    .expect("Failed to create a pipeline layout")
            }
        });
        PipelineLayoutsManager {
            vulkan_device,
            descriptor_set_layouts,
            descriptor_set_layouts_by_pipeline,
            pipeline_layouts,
        }
    }
    pub(super) fn descriptor_set_layouts(&self, id: PipelineDescriptorSetId) -> &[vk::DescriptorSetLayout] {
        &self.descriptor_set_layouts_by_pipeline[id as usize]
    }
    pub(super) fn pipeline_layout(&self, id: PipelineDescriptorSetId) -> vk::PipelineLayout {
        self.pipeline_layouts[id as usize]
    }
}

impl Drop for PipelineLayoutsManager {
    fn drop(&mut self) {
        unsafe {
            for pipeline_layout in self.pipeline_layouts {
                self.vulkan_device.destroy_pipeline_layout(pipeline_layout, None);
            }
            for descriptor_set_layout in self.descriptor_set_layouts {
                self.vulkan_device.destroy_descriptor_set_layout(descriptor_set_layout, None);
            }
        }
    }
}
