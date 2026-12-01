use ash::vk;
use strum::{EnumCount, IntoEnumIterator};
use strum_macros::{EnumCount, EnumIter};

#[repr(usize)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, EnumCount)]
pub enum DescriptorSetLayoutId {
    Camera,
}
#[repr(usize)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, EnumCount,EnumIter)]
pub enum PipelineDescriptorSetId {
    Mesh,
}

pub struct PipelineLayoutsManager {
    descriptor_set_layouts: [vk::DescriptorSetLayout;DescriptorSetLayoutId::COUNT],
    pipeline_layouts: [vk::PipelineLayout;PipelineDescriptorSetId::COUNT],
}

impl PipelineLayoutsManager {
    pub fn new(vulkan_device: & ash::Device) -> Self {
        let camera_layout = unsafe {
            vulkan_device
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&[vk::DescriptorSetLayoutBinding::default()
                        .binding(0)
                        .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::VERTEX)]),
                    None,
                )
                .expect("Failed to create descriptor set layout")
        };
        let descriptor_set_layouts = [camera_layout];
        let mut iter = PipelineDescriptorSetId::iter();
        let pipeline_layouts: [vk::PipelineLayout; PipelineDescriptorSetId::COUNT] = std::array::from_fn(|_| {
            let id = iter.next().unwrap();
            unsafe {
                vulkan_device
                    .create_pipeline_layout(
                        &vk::PipelineLayoutCreateInfo::default()
                            .set_layouts(&Self::_get_descriptor_set_layouts(&descriptor_set_layouts, id)),
                        None,
                    )
                    .expect("Failed to create pipeline layout")
            }
        });
        PipelineLayoutsManager {
            descriptor_set_layouts,
            pipeline_layouts,
        }
    }
    fn _get_descriptor_set_layouts(descriptor_set_layouts: &[vk::DescriptorSetLayout], id: PipelineDescriptorSetId) -> Box<[vk::DescriptorSetLayout]> {
        const MESH: &[DescriptorSetLayoutId] = &[DescriptorSetLayoutId::Camera];
        let id_vec = match id {
            PipelineDescriptorSetId::Mesh => MESH,
        };
        id_vec.iter().map(|i| descriptor_set_layouts[*i as usize]).collect()
    }
    pub fn get_descriptor_set_layouts(&self, id: PipelineDescriptorSetId) -> Box<[vk::DescriptorSetLayout]>{
        Self::_get_descriptor_set_layouts(&self.descriptor_set_layouts, id)
    }
    pub fn get_pipeline_layout(&self, id: PipelineDescriptorSetId) -> vk::PipelineLayout {
        self.pipeline_layouts[id as usize]
    }
    pub fn destroy(&self, vulkan_device: &ash::Device) {
        unsafe {
            //pipeline layout引用了descriptor set layout,所以先销毁pipeline layout
            for pipeline_layout in self.pipeline_layouts {
                vulkan_device.destroy_pipeline_layout(pipeline_layout, None);
            }
            for descriptor_set_layout in self.descriptor_set_layouts {
                vulkan_device.destroy_descriptor_set_layout(descriptor_set_layout, None);
            }
        }
    }
}
