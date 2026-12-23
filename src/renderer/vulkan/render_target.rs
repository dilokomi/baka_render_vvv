use super::context::DeviceContext;
use super::pipeline_layouts_manager::SCENE_COLOR_BINDING;
use ash::vk;
use std::sync::Arc;

/// SDR 场景的线性颜色附件。每个在途帧独占，输出 Pass 用 Load 按像素读取。
pub(super) struct RenderTarget {
    device: Arc<DeviceContext>,
    allocation: vk_mem::Allocation,
    pub image: vk::Image,
    pub view: vk::ImageView,
    pub extent: vk::Extent2D,
}

impl RenderTarget {
    pub fn new(device: &Arc<DeviceContext>, extent: vk::Extent2D, set: vk::DescriptorSet) -> Result<Self, vk::Result> {
        let format = vk::Format::R16G16B16A16_SFLOAT;
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width: extent.width,
                height: extent.height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let alloc = vk_mem::AllocationCreateInfo {
            usage: vk_mem::MemoryUsage::AutoPreferDevice,
            ..Default::default()
        };
        let (image, allocation) = unsafe { vk_mem::Alloc::create_image(device.allocator(), &info, &alloc)? };
        let mut target = Self {
            device: Arc::clone(device),
            allocation,
            image,
            view: vk::ImageView::null(),
            extent,
        };
        let view = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .level_count(1)
                    .layer_count(1),
            );
        target.view = unsafe { device.create_image_view(&view, None)? };
        let descriptor = [vk::DescriptorImageInfo::default()
            .image_view(target.view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let write = vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(SCENE_COLOR_BINDING)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .image_info(&descriptor);
        unsafe { device.update_descriptor_sets(&[write], &[]) };
        Ok(target)
    }
}

impl Drop for RenderTarget {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_image_view(self.view, None);
            self.device.allocator().destroy_image(self.image, &mut self.allocation);
        }
    }
}
