use super::{
    buffer::{RawBuffer, StagingResource},
    context::DeviceContext,
};
use ash::vk;
use half::{f16, vec::HalfFloatVecExt};
use image::{
    ColorType, DynamicImage, ImageReader,
    metadata::{Cicp, CicpTransferCharacteristics as Transfer},
};
use std::{path::Path, sync::Arc};

type TextureResult<T> = Result<T, Box<dyn std::error::Error>>;

// La8 的 G 通道保存 Alpha，R8G8_SRGB 会错误地对它做 sRGB 解码。
pub(super) const SRGB_FORMATS: [(ColorType, vk::Format); 3] = [
    (ColorType::L8, vk::Format::R8_SRGB),
    (ColorType::Rgb8, vk::Format::R8G8B8_SRGB),
    (ColorType::Rgba8, vk::Format::R8G8B8A8_SRGB),
];

pub(super) const LINEAR_FORMATS: [(ColorType, vk::Format); 10] = [
    (ColorType::L8, vk::Format::R8_UNORM),
    (ColorType::La8, vk::Format::R8G8_UNORM),
    (ColorType::Rgb8, vk::Format::R8G8B8_UNORM),
    (ColorType::Rgba8, vk::Format::R8G8B8A8_UNORM),
    (ColorType::L16, vk::Format::R16_UNORM),
    (ColorType::La16, vk::Format::R16G16_UNORM),
    (ColorType::Rgb16, vk::Format::R16G16B16_UNORM),
    (ColorType::Rgba16, vk::Format::R16G16B16A16_UNORM),
    (ColorType::Rgb32F, vk::Format::R16G16B16_SFLOAT),
    (ColorType::Rgba32F, vk::Format::R16G16B16A16_SFLOAT),
];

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
    fn prepare_image(device: &DeviceContext, mut image: DynamicImage) -> TextureResult<(DynamicImage, vk::Format)> {
        let space = image.color_space();
        if space.transfer == Transfer::Smpte2084 {
            todo!("支持 PQ HDR 到 scRGB 的转换");
        }
        let (width, height) = (image.width(), image.height());
        if width == 0 || height == 0 {
            return Err("Empty texture".into());
        }
        let color = image.color();
        // 8 位 sRGB 保留编码值，由 GPU 在采样时解码。
        if space == Cicp::SRGB {
            for (layout, format) in SRGB_FORMATS {
                if layout == color && device.supports_texture(format, width, height)? {
                    return Ok((image, format));
                }
            }
            if color == ColorType::Rgb8 && device.supports_texture(vk::Format::R8G8B8A8_SRGB, width, height)? {
                return Ok((DynamicImage::ImageRgba8(image.into_rgba8()), vk::Format::R8G8B8A8_SRGB));
            }
        }
        let mut format = LINEAR_FORMATS
            .iter()
            .find(|(c, _)| *c == color)
            .map(|&(_, f)| f)
            .ok_or("Unsupported texture type")?;
        let pad = !device.supports_texture(format, width, height)?;
        if pad {
            let fallback = match color {
                ColorType::Rgb8 => vk::Format::R8G8B8A8_UNORM,
                ColorType::Rgb16 => vk::Format::R16G16B16A16_UNORM,
                ColorType::Rgb32F => vk::Format::R16G16B16A16_SFLOAT,
                _ => return Err(format!("Unsupported texture: {format:?} {width}x{height}").into()),
            };
            if !device.supports_texture(fallback, width, height)? {
                return Err(format!("Unsupported texture: {format:?} or {fallback:?} {width}x{height}").into());
            }
            format = fallback;
        }
        // 16 位 sRGB 和缺少对应 sRGB 格式的纹理在 CPU 上线性化，保留位深。
        image.apply_color_space(Cicp::SRGB_LINEAR, Default::default())?;
        if pad {
            image = match color {
                ColorType::Rgb8 => DynamicImage::ImageRgba8(image.into_rgba8()),
                ColorType::Rgb16 => DynamicImage::ImageRgba16(image.into_rgba16()),
                ColorType::Rgb32F => DynamicImage::ImageRgba32F(image.into_rgba32f()),
                _ => unreachable!(),
            };
        }
        Ok((image, format))
    }

    /// 解码图片并写入纹理.
    pub(super) fn from_file(device: &Arc<DeviceContext>, path: impl AsRef<Path>) -> TextureResult<Self> {
        let image = ImageReader::open(path)?.with_guessed_format()?.decode()?;
        let (image, format) = Self::prepare_image(device, image)?;
        let extent = vk::Extent3D {
            width: image.width(),
            height: image.height(),
            depth: 1,
        };
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(extent)
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(device.texture_usage())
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
        texture.upload(&image)?;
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
    pub(super) fn write(&mut self, image: DynamicImage) -> TextureResult<()> {
        if image.width() != self.extent.width || image.height() != self.extent.height {
            return Err("Texture dimensions changed".into());
        }
        let (image, format) = Self::prepare_image(&self.device, image)?;
        if format != self.format {
            return Err(format!("Texture format changed: {:?} -> {format:?}", self.format).into());
        }
        self.upload(&image)?;
        Ok(())
    }

    fn upload(&mut self, image: &DynamicImage) -> Result<(), vk::Result> {
        match image {
            DynamicImage::ImageRgb32F(rgb) => self.write_pixels(&Vec::<f16>::from_f32_slice(rgb.as_raw())),
            DynamicImage::ImageRgba32F(rgba) => self.write_pixels(&Vec::<f16>::from_f32_slice(rgba.as_raw())),
            _ => self.write_pixels(image.as_bytes()),
        }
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
