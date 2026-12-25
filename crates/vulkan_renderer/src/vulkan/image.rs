use super::{
    buffer::{RawBuffer, StagingResource},
    context::{DeviceContext, UploadMethod},
};
use ash::vk;
use half::{f16, vec::HalfFloatVecExt};
use image::{
    ColorType, DynamicImage, ImageReader,
    metadata::{Cicp, CicpTransferCharacteristics},
};
use std::{path::Path, sync::Arc};

type TextureResult<T> = Result<T, Box<dyn std::error::Error>>;

// 每行按格式优先级排列，同一格式再优先尝试 Host。
#[rustfmt::skip]
const SRGB_FORMATS: &[(ColorType, &[vk::Format])] = &[
    (ColorType::L8, &[vk::Format::R8_SRGB, vk::Format::R8G8B8_SRGB, vk::Format::R8G8B8A8_SRGB]),
    // La8 的 G 通道是 Alpha，不能用 R8G8_SRGB 解码。
    (ColorType::La8, &[vk::Format::R8G8B8A8_SRGB]),
    (ColorType::Rgb8, &[vk::Format::R8G8B8_SRGB, vk::Format::R8G8B8A8_SRGB]),
    (ColorType::Rgba8, &[vk::Format::R8G8B8A8_SRGB]),
];
#[rustfmt::skip]
const LINEAR_FORMATS: &[(ColorType, &[vk::Format])] = &[
    (ColorType::L8, &[vk::Format::R8_UNORM]),
    (ColorType::La8, &[vk::Format::R8G8_UNORM]),
    (ColorType::Rgb8, &[vk::Format::R8G8B8_UNORM, vk::Format::R8G8B8A8_UNORM]),
    (ColorType::Rgba8, &[vk::Format::R8G8B8A8_UNORM]),
    (ColorType::L16, &[vk::Format::R16_UNORM]),
    (ColorType::La16, &[vk::Format::R16G16_UNORM]),
    (ColorType::Rgb16, &[vk::Format::R16G16B16_UNORM, vk::Format::R16G16B16A16_UNORM]),
    (ColorType::Rgba16, &[vk::Format::R16G16B16A16_UNORM]),
    (ColorType::Rgb32F, &[vk::Format::R16G16B16_SFLOAT, vk::Format::R16G16B16A16_SFLOAT]),
    (ColorType::Rgba32F, &[vk::Format::R16G16B16A16_SFLOAT]),
];

// 每行最后一个格式由 Desktop Baseline 2026 保证，之前的格式是可选优化。
pub(super) fn texture_formats() -> impl Iterator<Item = (vk::Format, bool)> {
    SRGB_FORMATS
        .iter()
        .chain(LINEAR_FORMATS)
        .flat_map(|&(_, formats)| formats.iter().rev().enumerate().map(|(i, &format)| (format, i == 0)))
}

fn candidates(image: &DynamicImage) -> TextureResult<&'static [vk::Format]> {
    let space = image.color_space();
    if space.transfer == CicpTransferCharacteristics::Smpte2084 {
        //TODO: 等待上游支持
        return Err("PQ HDR to scRGB conversion is not supported".into());
    }
    let color = image.color();
    let lookup = |&(layout, formats): &(ColorType, &'static [vk::Format])| (layout == color).then_some(formats);
    if space == Cicp::SRGB
        && let Some(formats) = SRGB_FORMATS.iter().find_map(lookup)
    {
        return Ok(formats);
    }
    LINEAR_FORMATS
        .iter()
        .find_map(lookup)
        .ok_or_else(|| "Unsupported texture type".into())
}

#[derive(Debug, Clone, Copy)]
struct TexturePlan {
    format: vk::Format,
    upload: UploadMethod,
}

impl TexturePlan {
    fn select(image: &DynamicImage, mut method: impl FnMut(vk::Format, u32, u32) -> Option<UploadMethod>) -> TextureResult<Self> {
        let (width, height) = (image.width(), image.height());
        if width == 0 || height == 0 {
            return Err("Empty texture".into());
        }
        let formats = candidates(image)?;
        for &format in formats {
            if let Some(upload) = method(format, width, height) {
                return Ok(Self { format, upload });
            }
        }
        Err(format!("Unsupported texture: {formats:?} {width}x{height}").into())
    }

    fn components(self) -> vk::ComponentMapping {
        use vk::ComponentSwizzle as C;
        let gray = vk::ComponentMapping::default().g(C::R).b(C::R);
        match self.format {
            vk::Format::R8_SRGB | vk::Format::R8_UNORM | vk::Format::R16_UNORM => gray.a(C::ONE),
            vk::Format::R8G8_UNORM | vk::Format::R16G16_UNORM => gray.a(C::G),
            _ => vk::ComponentMapping::default(),
        }
    }

    fn prepare(self, mut image: DynamicImage) -> TextureResult<DynamicImage> {
        // 更新时只接受能写入现有格式的输入，避免丢弃 Alpha 或截断 HDR。
        let formats = candidates(&image)?;
        // 已有浮点纹理仍可接收线性整数输入，无需在创建时回退到浮点格式。
        let linear_to_float =
            self.format == vk::Format::R16G16B16A16_SFLOAT && LINEAR_FORMATS.iter().any(|&(_, linear)| linear == formats);
        if !linear_to_float && !formats.contains(&self.format) {
            return Err(format!("Incompatible texture input: {:?} -> {:?}", image.color(), self.format).into());
        }
        match self.format {
            vk::Format::R8_SRGB => (),
            vk::Format::R8G8B8_SRGB => return Ok(DynamicImage::ImageRgb8(image.into_rgb8())),
            vk::Format::R8G8B8A8_SRGB => return Ok(DynamicImage::ImageRgba8(image.into_rgba8())),
            vk::Format::R8G8B8A8_UNORM => image.convert_color_space(Cicp::SRGB_LINEAR, Default::default(), ColorType::Rgba8)?,
            vk::Format::R16G16B16A16_UNORM => {
                image.convert_color_space(Cicp::SRGB_LINEAR, Default::default(), ColorType::Rgba16)?
            }
            vk::Format::R16G16B16A16_SFLOAT => {
                image.convert_color_space(Cicp::SRGB_LINEAR, Default::default(), ColorType::Rgba32F)?
            }
            _ => image.apply_color_space(Cicp::SRGB_LINEAR, Default::default())?,
        }
        Ok(image)
    }
}

/// 单层、单 mip 的二维采样纹理.使用结束后才能释放图像和视图.
pub(super) struct GpuImage {
    device: Arc<DeviceContext>,
    handle: vk::Image,
    allocation: vk_mem::Allocation,
    view: vk::ImageView,
    sampler: vk::Sampler,
    extent: vk::Extent3D,
    plan: TexturePlan,
    staging: Option<RawBuffer>,
}

impl GpuImage {
    /// 解码图片并写入纹理.
    pub(super) fn from_file(device: &Arc<DeviceContext>, path: impl AsRef<Path>) -> TextureResult<Self> {
        let image = ImageReader::open(path)?.with_guessed_format()?.decode()?;
        let plan = TexturePlan::select(&image, |format, w, h| device.texture_upload_method(format, w, h))?;
        let image = plan.prepare(image)?;
        let extent = vk::Extent3D {
            width: image.width(),
            height: image.height(),
            depth: 1,
        };
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(plan.format)
            .extent(extent)
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(plan.upload.usage())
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
            sampler: vk::Sampler::null(),
            extent,
            plan,
            staging: None,
        };
        let view_info = vk::ImageViewCreateInfo::default()
            .image(handle)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(plan.format)
            .components(plan.components())
            .subresource_range(Self::range());
        texture.view = unsafe { device.create_image_view(&view_info, None)? };
        let sampler_info = vk::SamplerCreateInfo::default()
            .min_filter(vk::Filter::LINEAR)
            .mag_filter(vk::Filter::LINEAR)
            .anisotropy_enable(true)
            .max_anisotropy(16.0)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
        texture.sampler = unsafe { device.create_sampler(&sampler_info, None)? };
        texture.upload(&image)?;
        Ok(texture)
    }

    fn range() -> vk::ImageSubresourceRange {
        vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1)
    }

    pub(super) fn descriptor(&self) -> vk::DescriptorImageInfo {
        vk::DescriptorImageInfo::default()
            .sampler(self.sampler)
            .image_view(self.view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
    }

    pub(super) fn aspect(&self) -> f32 {
        self.extent.width as f32 / self.extent.height as f32
    }

    /// 整张替换.直接上传前须等待 GPU 对图像的访问结束,
    /// 复用 staging 前须等待上一次读取它的复制完成.
    pub(super) fn write(&mut self, image: DynamicImage) -> TextureResult<()> {
        if image.width() != self.extent.width || image.height() != self.extent.height {
            return Err("Texture dimensions changed".into());
        }
        let image = self.plan.prepare(image)?;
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
        if self.plan.upload == UploadMethod::Host {
            let host = self.device.host_image_copy().expect("Host upload requires HostImageCopy");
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
        if self.plan.upload == UploadMethod::Host {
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
            self.device.destroy_sampler(self.sampler, None);
            self.device.destroy_image_view(self.view, None);
            self.device.allocator().destroy_image(self.handle, &mut self.allocation);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_rgb_stops_at_rgba_unorm() {
        let mut image = DynamicImage::new_rgb8(1, 1);
        image.set_color_space(Cicp::SRGB_LINEAR).unwrap();
        let mut tried = Vec::new();
        let result = TexturePlan::select(&image, |format, _, _| {
            tried.push(format);
            None
        });
        assert!(result.is_err());
        assert_eq!(tried, [vk::Format::R8G8B8_UNORM, vk::Format::R8G8B8A8_UNORM]);
    }
}
