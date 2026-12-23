use super::context::DeviceContext;
use crate::communication::object::ObjectType;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::{Arc, LazyLock};

use ash::vk;
use strum::{EnumCount, IntoEnumIterator, VariantArray};
use strum_macros::{EnumCount, EnumIter, VariantArray};

// Set 2 与 scene.slang、output.slang 中的绑定一致。
pub(super) const PHOTO_BINDING: u32 = 0;
pub(super) const SCENE_COLOR_BINDING: u32 = 1;

#[repr(usize)]
#[derive(Clone, Copy, EnumCount, EnumIter)]
enum DescriptorSetLayoutId {
    Camera,
    Objects,
    Texture,
}

static OBJECT_BINDINGS: LazyLock<[vk::DescriptorSetLayoutBinding<'static>; ObjectType::COUNT]> = LazyLock::new(|| {
    std::array::from_fn(|i| {
        vk::DescriptorSetLayoutBinding::default()
            .binding(ObjectType::VARIANTS[i].binding())
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::VERTEX)
    })
});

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
            Self::Objects => OBJECT_BINDINGS.as_slice(),
            Self::Texture => &[
                vk::DescriptorSetLayoutBinding {
                    binding: PHOTO_BINDING,
                    descriptor_type: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    descriptor_count: 1,
                    stage_flags: vk::ShaderStageFlags::FRAGMENT,
                    p_immutable_samplers: std::ptr::null(),
                    _marker: std::marker::PhantomData,
                },
                vk::DescriptorSetLayoutBinding {
                    binding: SCENE_COLOR_BINDING,
                    descriptor_type: vk::DescriptorType::SAMPLED_IMAGE,
                    descriptor_count: 1,
                    stage_flags: vk::ShaderStageFlags::FRAGMENT,
                    p_immutable_samplers: std::ptr::null(),
                    _marker: std::marker::PhantomData,
                },
            ],
        }
    }
}

#[repr(usize)]
#[derive(Clone, Copy, EnumCount, EnumIter, VariantArray)]
pub(super) enum PipelineDescriptorSetId {
    Graphics,
}

impl PipelineDescriptorSetId {
    pub(super) fn layout_hash(self) -> u64 {
        let mut hasher = DefaultHasher::new();
        for set in self.layout_ids() {
            let bindings = set.bindings();
            bindings.len().hash(&mut hasher);
            for binding in bindings {
                debug_assert!(binding.p_immutable_samplers.is_null());
                binding.binding.hash(&mut hasher);
                binding.descriptor_type.as_raw().hash(&mut hasher);
                binding.descriptor_count.hash(&mut hasher);
                binding.stage_flags.as_raw().hash(&mut hasher);
            }
        }
        hasher.finish()
    }

    fn layout_ids(self) -> &'static [DescriptorSetLayoutId] {
        match self {
            Self::Graphics => &[
                DescriptorSetLayoutId::Camera,
                DescriptorSetLayoutId::Objects,
                DescriptorSetLayoutId::Texture,
            ],
        }
    }
}

pub(super) fn descriptor_pool_requirements(frame_count: u32) -> (u32, Vec<vk::DescriptorPoolSize>) {
    pool_requirements_for_layouts(frame_count, DescriptorSetLayoutId::iter())
}

fn pool_requirements_for_layouts(
    frame_count: u32,
    layouts: impl IntoIterator<Item = DescriptorSetLayoutId>,
) -> (u32, Vec<vk::DescriptorPoolSize>) {
    let mut max_sets = 0u32;
    let bindings = layouts.into_iter().flat_map(|layout| {
        max_sets += frame_count;
        layout.bindings().iter().copied()
    });
    let pool_sizes = descriptor_pool_sizes(frame_count, bindings);
    (max_sets, pool_sizes)
}

fn descriptor_pool_sizes(
    frame_count: u32,
    bindings: impl IntoIterator<Item = vk::DescriptorSetLayoutBinding<'static>>,
) -> Vec<vk::DescriptorPoolSize> {
    let mut pool_sizes: Vec<vk::DescriptorPoolSize> = Vec::new();
    for binding in bindings {
        let count = binding.descriptor_count * frame_count;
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
    vulkan_device: Arc<DeviceContext>,
    descriptor_set_layouts: [vk::DescriptorSetLayout; DescriptorSetLayoutId::COUNT],
    descriptor_set_layouts_by_pipeline: [Box<[vk::DescriptorSetLayout]>; PipelineDescriptorSetId::COUNT],
    pipeline_layouts: [vk::PipelineLayout; PipelineDescriptorSetId::COUNT],
}

impl PipelineLayoutsManager {
    pub(super) fn new(vulkan_device: Arc<DeviceContext>) -> Self {
        let mut layout_iter = DescriptorSetLayoutId::iter();
        let descriptor_set_layouts: [vk::DescriptorSetLayout; DescriptorSetLayoutId::COUNT] = std::array::from_fn(|_| {
            let bindings = layout_iter.next().unwrap().bindings();
            unsafe {
                vulkan_device
                    .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(bindings), None)
                    .expect("Failed to create a descriptor set layout")
            }
        });

        let mut id_iter = PipelineDescriptorSetId::iter();
        let descriptor_set_layouts_by_pipeline: [Box<[vk::DescriptorSetLayout]>; PipelineDescriptorSetId::COUNT] =
            std::array::from_fn(|_| {
                let id = id_iter.next().unwrap();
                id.layout_ids().iter().map(|i| descriptor_set_layouts[*i as usize]).collect()
            });
        let pipeline_layouts = std::array::from_fn(|index| unsafe {
            vulkan_device
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default().set_layouts(&descriptor_set_layouts_by_pipeline[index]),
                    None,
                )
                .expect("Failed to create a pipeline layout")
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
