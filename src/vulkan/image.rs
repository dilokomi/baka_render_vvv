use super::{
    buffer::{RawBuffer, StagingResource},
    context::DeviceContext,
};
use ash::vk;
use half::{f16, vec::HalfFloatVecExt};
use image::DynamicImage;
use std::{path::Path, sync::Arc};

/// 单层、单 mip 的二维采样纹理.使用结束后才能释放图像和视图.
pub(super) struct GpuImage {
    device: Arc<DeviceContext>,
    handle: vk::Image,
    allocation: vk_mem::Allocation,
    view: vk::ImageView,
    extent: vk::Extent3D,
    format: vk::Format,
    staging: Option<RawBuffer>,
}

impl GpuImage {
    fn image_format(image: &DynamicImage) -> vk::Format {
        match image {
            DynamicImage::ImageRgb16(_)
            | DynamicImage::ImageRgba16(_)
            | DynamicImage::ImageRgb32F(_)
            | DynamicImage::ImageRgba32F(_) => vk::Format::R16G16B16A16_SFLOAT,
            _ => vk::Format::R8G8B8A8_SRGB,
        }
    }

    fn rgba16f(image: DynamicImage) -> Vec<f16> {
        Vec::<f16>::from_f32_slice(image.into_rgba32f().as_raw())
    }

    /// 解码图片并写入纹理.
    pub(super) fn from_file(device: &Arc<DeviceContext>, path: impl AsRef<Path>) -> Result<Self, Box<dyn std::error::Error>> {
        let image = image::open(path)?;
        let extent = vk::Extent3D {
            width: image.width(),
            height: image.height(),
            depth: 1,
        };
        if extent.width == 0 || extent.height == 0 {
            return Err("Empty texture".into());
        }
        let format = Self::image_format(&image);
        let upload_usage = if device.host_image_copy().is_some() {
            vk::ImageUsageFlags::HOST_TRANSFER_EXT
        } else {
            vk::ImageUsageFlags::TRANSFER_DST
        };
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(extent)//这里需要传入三维的extent,二维image depth为1
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(upload_usage | vk::ImageUsageFlags::SAMPLED)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let alloc = vk_mem::AllocationCreateInfo {
            usage: vk_mem::MemoryUsage::AutoPreferDevice,
            flags: vk_mem::AllocationCreateFlags::STRATEGY_MIN_MEMORY,
            ..Default::default()
        };
        let (handle, allocation) = unsafe { vk_mem::Alloc::create_image(device.allocator(), &info, &alloc)? };
        let mut texture = Self {
            device: Arc::clone(device),
            handle,
            allocation,
            view: vk::ImageView::null(),
            extent,
            format,
            staging: None,
        };
        let view_info = vk::ImageViewCreateInfo::default()
            .image(handle)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(Self::range());
        texture.view = unsafe { device.create_image_view(&view_info, None)? };
        texture.write(image)?;
        Ok(texture)
    }

    fn range() -> vk::ImageSubresourceRange {
        vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1)
    }

    pub(super) fn view(&self) -> vk::ImageView {
        self.view
    }

    /// 整张替换.直接上传前须等待 GPU 对图像的访问结束,
    /// 复用 staging 前须等待上一次读取它的复制完成.
    pub(super) fn write(&mut self, image: DynamicImage) -> Result<(), Box<dyn std::error::Error>> {
        if image.width() != self.extent.width || image.height() != self.extent.height {
            return Err("Texture dimensions changed".into());
        }
        match self.format {
            vk::Format::R8G8B8A8_SRGB => self.write_pixels(image.into_rgba8().as_raw())?,
            vk::Format::R16G16B16A16_SFLOAT => self.write_pixels(&Self::rgba16f(image))?,
            _ => return Err("Unsupported texture format".into()),
        }
        Ok(())
    }

    fn write_pixels<T: Copy>(&mut self, pixels: &[T]) -> Result<(), vk::Result> {
        if let Some(host) = self.device.host_image_copy() {
            return self.upload_host(host, pixels);
        }
        if self.staging.is_none() {
            let size = std::mem::size_of_val(pixels) as u64;
            self.staging = Some(RawBuffer::staging(&self.device, size)?);
        }
        self.staging.as_mut().unwrap().write(0, pixels)
    }

    fn layers() -> vk::ImageSubresourceLayers {
        vk::ImageSubresourceLayers::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .layer_count(1)
    }

    fn upload_host<T: Copy>(&self, host: &ash::ext::host_image_copy::Device, pixels: &[T]) -> Result<(), vk::Result> {
        // 每次都覆盖整张纹理,可以丢弃原内容.
        let transition = vk::HostImageLayoutTransitionInfoEXT::default()
            .image(self.handle)
            .subresource_range(Self::range())
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        let regions = [vk::MemoryToImageCopyEXT::default()
            .host_pointer(pixels.as_ptr().cast())
            .image_subresource(Self::layers())
            .image_extent(self.extent)];
        let copy = vk::CopyMemoryToImageInfoEXT::default()
            .dst_image(self.handle)
            .dst_image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .regions(&regions);
        unsafe {
            host.transition_image_layout(&[transition])?;
            host.copy_memory_to_image(&copy)
        }
    }

    /// 在图形队列的 Rendering 之外录制整图上传,调用方负责提交.
    pub(super) fn record_upload(
        &self,
        command_buffer: impl FnOnce() -> Result<vk::CommandBuffer, vk::Result>,
    ) -> Result<(), vk::Result> {
        if self.device.host_image_copy().is_some() {
            return Ok(());
        }
        let staging = self.staging.as_ref().ok_or(vk::Result::ERROR_MEMORY_MAP_FAILED)?;
        staging.flush(0, vk::WHOLE_SIZE)?;
        let cmd = command_buffer()?;
        let barrier = vk::ImageMemoryBarrier2::default()
            .image(self.handle)
            .subresource_range(Self::range())
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED);
        // 整图覆盖允许丢弃旧内容,仍需等待此前的采样或复制结束.
        let before = [barrier
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)];
        let regions = [vk::BufferImageCopy2::default()
            .image_subresource(Self::layers())
            .image_extent(self.extent)];
        let copy = vk::CopyBufferToImageInfo2::default()
            .src_buffer(staging.handle())
            .dst_image(self.handle)
            .dst_image_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .regions(&regions);
        let after = [barrier
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_GRAPHICS)
            .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)];
        unsafe {
            self.device
                .cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&before));
            self.device.cmd_copy_buffer_to_image2(cmd, &copy);
            self.device
                .cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&after));
        }
        Ok(())
    }
}

impl StagingResource for GpuImage {
    fn take_staging(&mut self) -> Option<RawBuffer> {
        self.staging.take()
    }
}

impl Drop for GpuImage {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_image_view(self.view, None);
            self.device.allocator().destroy_image(self.handle, &mut self.allocation);
        }
    }
}
