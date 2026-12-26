use super::image::texture_formats;
use ash::vk;
use bitflags::bitflags;
use communication::WindowProxy;
use std::collections::HashMap;
use std::ffi::{CString, c_char};
use std::ops::Deref;
use std::sync::Arc;
use tracing::info;

const VK_API_VERSION: u32 = vk::API_VERSION_1_3;

bitflags! {
    #[derive(Debug, Clone, Copy)]
    pub(super) struct RenderFeatures: u64 {
        const ColorSpace                            = 1<<0;
        const HDRMetadata                           = 1<<1;
        const GraphicsPipelineLibrary               = 1<<2;
        const ShaderObject                          = 1<<3;
        const GraphicsPipelineLibraryFastLinking    = 1<<4;
        ///一些设备支持但是这种情况下不能ShaderReadOnlyOptimal,此时不启用
        const HostImageCopy                         = 1<<5;
        const DynamicRenderingUnusedAttachments     = 1<<6;
    }
}
//这个结构体只用作raii封装,为了保证析构顺序
struct RawDevice {
    //这个变量必须保活 https://docs.rs/ash/latest/ash/struct.Entry.html#safety
    _entry: ash::Entry,
    //instance也放进来因为ash::Device被arc到处传,要保证销毁顺序
    instance: ash::Instance,
    device: ash::Device,
}

impl Drop for RawDevice {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum UploadMethod {
    Host,
    Staging,
}

impl UploadMethod {
    pub(super) fn usage(self) -> vk::ImageUsageFlags {
        vk::ImageUsageFlags::SAMPLED
            | match self {
                Self::Host => vk::ImageUsageFlags::HOST_TRANSFER_EXT,
                Self::Staging => vk::ImageUsageFlags::TRANSFER_DST,
            }
    }
}

struct TextureLimits {
    host: Option<vk::Extent3D>,
    staging: Option<vk::Extent3D>,
}

impl TextureLimits {
    fn upload_method(&self, width: u32, height: u32) -> Option<UploadMethod> {
        let fits = |max: vk::Extent3D| width <= max.width && height <= max.height;
        if self.host.is_some_and(fits) {
            Some(UploadMethod::Host)
        } else if self.staging.is_some_and(fits) {
            Some(UploadMethod::Staging)
        } else {
            None
        }
    }
}

pub(super) struct DeviceContext {
    // 字段按声明顺序析构
    // vk_mem实现了raii所以不需要放到raw里面
    allocator: vk_mem::Allocator,
    local_read: ash::khr::dynamic_rendering_local_read::Device,
    host_image_copy: Option<ash::ext::host_image_copy::Device>,
    texture_limits: HashMap<vk::Format, TextureLimits>,
    raw: RawDevice,
}

impl DeviceContext {
    fn query_texture_limits(
        instance: &ash::Instance,
        physical: vk::PhysicalDevice,
        host_image_copy: bool,
    ) -> Result<Option<HashMap<vk::Format, TextureLimits>>, vk::Result> {
        let mut limits = HashMap::new();
        for (format, required) in texture_formats() {
            if limits.contains_key(&format) {
                continue;
            }
            // 先检查 optimal tiling 的采样和上传能力，再查询具体用法对应的尺寸限制。
            let mut features = vk::FormatProperties3::default();
            let mut properties = vk::FormatProperties2::default().push_next(&mut features);
            unsafe { instance.get_physical_device_format_properties2(physical, format, &mut properties) };
            let supported = features.optimal_tiling_features;
            let query = |method: UploadMethod| {
                let transfer = match method {
                    UploadMethod::Staging => vk::FormatFeatureFlags2::TRANSFER_DST,
                    UploadMethod::Host => vk::FormatFeatureFlags2::HOST_IMAGE_TRANSFER_EXT,
                };
                let sampling = vk::FormatFeatureFlags2::SAMPLED_IMAGE | vk::FormatFeatureFlags2::SAMPLED_IMAGE_FILTER_LINEAR;
                if !supported.contains(sampling | transfer) {
                    return Ok(None);
                }
                let info = vk::PhysicalDeviceImageFormatInfo2::default()
                    .format(format)
                    .ty(vk::ImageType::TYPE_2D)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(method.usage());
                let mut props = vk::ImageFormatProperties2::default();
                match unsafe { instance.get_physical_device_image_format_properties2(physical, &info, &mut props) } {
                    Ok(()) => Ok(Some(props.image_format_properties.max_extent)),
                    Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED) => Ok(None),
                    Err(err) => Err(err),
                }
            };
            let staging = query(UploadMethod::Staging)?;
            if required && staging.is_none() {
                info!("Skipping GPU {physical:?}: required texture format {format:?} lacks linear sampling or transfer support");
                return Ok(None);
            }
            let host = if host_image_copy { query(UploadMethod::Host)? } else { None };
            limits.insert(format, TextureLimits { host, staging });
        }
        Ok(Some(limits))
    }

    pub(super) fn texture_upload_method(&self, format: vk::Format, width: u32, height: u32) -> Option<UploadMethod> {
        self.texture_limits.get(&format)?.upload_method(width, height)
    }

    pub(super) fn local_read(&self) -> &ash::khr::dynamic_rendering_local_read::Device {
        &self.local_read
    }

    pub(super) fn host_image_copy(&self) -> Option<&ash::ext::host_image_copy::Device> {
        self.host_image_copy.as_ref()
    }

    pub(super) fn allocator(&self) -> &vk_mem::Allocator {
        &self.allocator
    }

    pub(super) fn instance(&self) -> &ash::Instance {
        &self.raw.instance
    }
}

impl Deref for DeviceContext {
    type Target = ash::Device;
    fn deref(&self) -> &Self::Target {
        &self.raw.device
    }
}

struct PhysicalDeviceSelection {
    features: RenderFeatures,
    texture_limits: HashMap<vk::Format, TextureLimits>,
    physical_device: vk::PhysicalDevice,
    queue_family_index: u32,
}

pub(super) struct VulkanContext {
    pub(super) surface_loader: ash::khr::surface::Instance,
    pub(super) proxy: WindowProxy,
    pub(super) vulkan_surface: ash::vk::SurfaceKHR,
    pub(super) vulkan_device: Arc<DeviceContext>,
    pub(super) render_features: RenderFeatures,
    pub(super) vulkan_physical_device: ash::vk::PhysicalDevice,
    pub(super) queue_family_index: u32,
    pub(super) queue: vk::Queue, //可能存在渲染和呈现并不是同一个队列族,但是等遇到了再写适配(
                                 // present_queue: vk::Queue,
}

impl VulkanContext {
    pub(super) fn instance(&self) -> &ash::Instance {
        self.vulkan_device.instance()
    }

    pub(super) fn new(proxy: WindowProxy) -> Self {
        let mut render_features = RenderFeatures::empty();
        let vulkan_entry = unsafe { ash::Entry::load().expect("Failed to load the vulkan entry points") };
        let vulkan_instance = Self::create_vulkan_instance(&vulkan_entry, &mut render_features, &proxy.extensions);
        let surface_loader = ash::khr::surface::Instance::new(&vulkan_entry, &vulkan_instance);
        let vulkan_surface = unsafe { (proxy.create_surface)(vulkan_instance.handle()) };

        let PhysicalDeviceSelection {
            features,
            texture_limits,
            physical_device: vulkan_physical_device,
            queue_family_index,
        } = Self::pick_physical_device(&vulkan_instance, &surface_loader, vulkan_surface);
        render_features.insert(features);

        let device = Self::create_logical_device(&vulkan_instance, vulkan_physical_device, queue_family_index, render_features);
        let raw = RawDevice {
            _entry: vulkan_entry,
            instance: vulkan_instance,
            device,
        };
        let mut allocator_info = vk_mem::AllocatorCreateInfo::new(&raw.instance, &raw.device, vulkan_physical_device);
        allocator_info.vulkan_api_version = VK_API_VERSION;
        let allocator = unsafe { vk_mem::Allocator::new(allocator_info) }.unwrap_or_else(|err| {
            // VulkanContext 尚未接管 surface,须在实例析构前释放.
            unsafe { surface_loader.destroy_surface(vulkan_surface, None) };
            panic!("Failed to create VMA allocator: {err:?}");
        });
        let local_read = ash::khr::dynamic_rendering_local_read::Device::new(&raw.instance, &raw.device);
        let host_image_copy = render_features
            .contains(RenderFeatures::HostImageCopy)
            .then(|| ash::ext::host_image_copy::Device::new(&raw.instance, &raw.device));
        let device_context = DeviceContext {
            allocator,
            local_read,
            host_image_copy,
            texture_limits,
            raw,
        };
        let vulkan_device = Arc::new(device_context);
        let queue = unsafe { vulkan_device.get_device_queue(queue_family_index, 0) };
        // let present_queue = unsafe { vulkan_device.get_device_queue(queue_family_index.present_family, 0) };
        Self {
            proxy,
            surface_loader,
            vulkan_surface,
            vulkan_device,
            render_features,
            vulkan_physical_device,
            queue_family_index,
            queue,
        }
    }

    fn has_extension(extensions: &[vk::ExtensionProperties], name: &std::ffi::CStr) -> bool {
        extensions
            .iter()
            .any(|ext| ext.extension_name_as_c_str().is_ok_and(|ext_name| ext_name == name))
    }
    fn create_vulkan_instance(
        vulkan_entry: &ash::Entry,
        render_features: &mut RenderFeatures,
        sdl_extensions: &[String],
    ) -> ash::Instance {
        let _span = tracing::info_span!("create an instance").entered();
        const VALIDATION_LAYER: &std::ffi::CStr = c"VK_LAYER_KHRONOS_validation";

        let layer_name_ptrs = [VALIDATION_LAYER.as_ptr()];
        let enabled_layers: &[*const c_char] = if cfg!(debug_assertions) { &layer_name_ptrs } else { &[] }; //这里切片一下就允许不同长度的数组了
        if cfg!(debug_assertions) {
            info!("Validation layer enabled");
        }
        let available_extensions = unsafe { vulkan_entry.enumerate_instance_extension_properties(None).unwrap() };

        // 必须启用 SDL 要求的全部实例扩展.
        let mut sdl_extension_names: Vec<CString> = Vec::with_capacity(sdl_extensions.len() + 1); //所有权在这里
        let mut extension_ptrs: Vec<*const c_char> = Vec::with_capacity(sdl_extensions.len() + 1); //这里是ptr,所有权不在这里
        for extension in sdl_extensions {
            let c_extension = CString::new(extension.as_bytes()).unwrap();
            assert!(
                Self::has_extension(&available_extensions, c_extension.as_c_str()),
                "The Vulkan extension {} required by SDL was not found",
                c_extension.to_str().unwrap()
            );
            extension_ptrs.push(c_extension.as_ptr());
            sdl_extension_names.push(c_extension);
        }

        if Self::has_extension(&available_extensions, vk::EXT_SWAPCHAIN_COLORSPACE_NAME) {
            extension_ptrs.push(vk::EXT_SWAPCHAIN_COLORSPACE_NAME.as_ptr());
            render_features.insert(RenderFeatures::ColorSpace);
            info!("VK_EXT_swapchain_colorspace is supported");
        }

        let app_info = vk::ApplicationInfo::default().api_version(VK_API_VERSION);
        let instance_create_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_layer_names(enabled_layers)
            .enabled_extension_names(&extension_ptrs);
        unsafe {
            vulkan_entry
                .create_instance(&instance_create_info, None)
                .expect("failed to create a vulkan instance")
        }
    }
    fn pick_physical_device(
        vulkan_instance: &ash::Instance,
        surface_loader: &ash::khr::surface::Instance,
        surface: vk::SurfaceKHR,
    ) -> PhysicalDeviceSelection {
        let _span = tracing::info_span!("pick a physical device").entered();
        let mut physical_devices = unsafe {
            vulkan_instance
                .enumerate_physical_devices()
                .expect("failed to enumerate physical devices")
        };
        assert!(!physical_devices.is_empty(), "failed to find GPUs with Vulkan support!");
        let mut properties = vk::PhysicalDeviceProperties2::default();
        physical_devices.sort_by_cached_key(|e| {
            unsafe { vulkan_instance.get_physical_device_properties2(*e, &mut properties) };
            std::cmp::Reverse(properties.properties.device_type == vk::PhysicalDeviceType::DISCRETE_GPU)
        }); // 优先选择独立显卡.
        physical_devices
            .iter()
            .find_map(|device| {
                let mut properties = vk::PhysicalDeviceProperties2::default();
                unsafe { vulkan_instance.get_physical_device_properties2(*device, &mut properties) };
                let api_version = properties.properties.api_version;
                if api_version < VK_API_VERSION {
                    info!(
                        "Physical device {} has API version {}.{}.{}, which is too low; Vulkan 1.3 or higher is required",
                        properties.properties.device_name_as_c_str().unwrap().to_string_lossy(),
                        vk::api_version_major(api_version),
                        vk::api_version_minor(api_version),
                        vk::api_version_patch(api_version)
                    );
                    return None;
                }
                if properties.properties.limits.max_sampler_anisotropy < 16.0 {
                    return None;
                }
                let available_extensions = unsafe {
                    vulkan_instance
                        .enumerate_device_extension_properties(*device)
                        .expect("failed to enumerate device extension properties")
                };

                if !Self::has_extension(&available_extensions, vk::KHR_SWAPCHAIN_NAME)
                    || !Self::has_extension(&available_extensions, vk::KHR_DYNAMIC_RENDERING_LOCAL_READ_NAME)
                {
                    return None;
                }

                let queue_family_index = Self::find_queue_family_index(vulkan_instance, *device, surface_loader, surface)?;
                {
                    //支持的扩展
                    let mut supported_features_1_1 = vk::PhysicalDeviceVulkan11Features::default()
                    // .shader_draw_parameters(true)
                    ;
                    let mut supported_features_1_2 = vk::PhysicalDeviceVulkan12Features::default();
                    let mut supported_features_1_3 = vk::PhysicalDeviceVulkan13Features::default();
                    let mut local_read = vk::PhysicalDeviceDynamicRenderingLocalReadFeaturesKHR::default();
                    let mut supported_features = vk::PhysicalDeviceFeatures2::default()
                        .push_next(&mut local_read)
                        .push_next(&mut supported_features_1_1)
                        .push_next(&mut supported_features_1_2)
                        .push_next(&mut supported_features_1_3);
                    unsafe {
                        vulkan_instance.get_physical_device_features2(*device, &mut supported_features);
                    }
                    if supported_features.features.sampler_anisotropy != vk::TRUE
                        || supported_features.features.multi_draw_indirect != vk::TRUE
                        || supported_features.features.draw_indirect_first_instance != vk::TRUE
                    {
                        return None;
                    }
                    // if supported_features_1_1.shader_draw_parameters != vk::TRUE{
                    //     panic!("Shader draw parameters are not supported by the physical device");
                    // }
                    if local_read.dynamic_rendering_local_read != vk::TRUE || supported_features_1_3.dynamic_rendering != vk::TRUE
                    {
                        return None;
                    }
                    if supported_features_1_3.synchronization2 != vk::TRUE {
                        return None;
                    }
                }
                let features = Self::device_features(vulkan_instance, *device, &available_extensions);
                let texture_limits = DeviceContext::query_texture_limits(
                    vulkan_instance,
                    *device,
                    features.contains(RenderFeatures::HostImageCopy),
                )
                .unwrap_or_else(|err| {
                    unsafe { surface_loader.destroy_surface(surface, None) };
                    panic!("Failed to query texture limits: {err:?}");
                })?;
                info!(
                    "Selected physical device API version: {}.{}.{}",
                    vk::api_version_major(api_version),
                    vk::api_version_minor(api_version),
                    vk::api_version_patch(api_version)
                );

                let physical_device_name = properties.properties.device_name_as_c_str().unwrap().to_string_lossy();
                info!("Selected Physical Device: {:?}", physical_device_name);
                Some(PhysicalDeviceSelection {
                    features,
                    physical_device: *device,
                    queue_family_index,
                    texture_limits,
                })
            })
            .expect("Failed to find a suitable GPU: no GPU meets the minimum requirements")
    }

    fn device_features(
        vulkan_instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        available_extensions: &[vk::ExtensionProperties],
    ) -> RenderFeatures {
        let mut features = RenderFeatures::empty();
        // scRGB 不强制要求 HDR 元数据,但部分合成器依赖它确定峰值亮度.
        if Self::has_extension(available_extensions, vk::EXT_HDR_METADATA_NAME) {
            features.insert(RenderFeatures::HDRMetadata);
        }
        let mut supported_dynamic_rendering_unused_attachments =
            vk::PhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT::default();
        let mut supported_host_image_copy = vk::PhysicalDeviceHostImageCopyFeaturesEXT::default();
        let mut supported_shader_object = vk::PhysicalDeviceShaderObjectFeaturesEXT::default();
        let mut supported_graphics_pipeline_library = vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default();
        let mut supported_features = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut supported_dynamic_rendering_unused_attachments)
            .push_next(&mut supported_host_image_copy)
            .push_next(&mut supported_shader_object)
            .push_next(&mut supported_graphics_pipeline_library);
        unsafe {
            vulkan_instance.get_physical_device_features2(physical_device, &mut supported_features);
        }
        // 仅当设备同时支持扩展和对应特性时才启用.
        if Self::has_extension(available_extensions, vk::EXT_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_NAME)
            && supported_dynamic_rendering_unused_attachments.dynamic_rendering_unused_attachments == vk::TRUE
        {
            features.insert(RenderFeatures::DynamicRenderingUnusedAttachments);
        }
        let supports_host_image_copy = Self::has_extension(available_extensions, vk::EXT_HOST_IMAGE_COPY_NAME)
            && supported_host_image_copy.host_image_copy == vk::TRUE;
        if Self::has_extension(available_extensions, vk::EXT_SHADER_OBJECT_NAME)
            && supported_shader_object.shader_object == vk::TRUE
        {
            features.insert(RenderFeatures::ShaderObject);
        }
        if Self::has_extension(available_extensions, vk::EXT_GRAPHICS_PIPELINE_LIBRARY_NAME)
                && Self::has_extension(available_extensions, vk::KHR_PIPELINE_LIBRARY_NAME)//GRAPHICS_PIPELINE_LIBRARY必须要启用PIPELINE_LIBRARY
                && supported_graphics_pipeline_library.graphics_pipeline_library == vk::TRUE
        {
            features.insert(RenderFeatures::GraphicsPipelineLibrary);
        }

        let mut host_copy_properties = vk::PhysicalDeviceHostImageCopyPropertiesEXT::default();
        let mut gpl_properties = vk::PhysicalDeviceGraphicsPipelineLibraryPropertiesEXT::default();
        let mut properties = vk::PhysicalDeviceProperties2::default();
        if supports_host_image_copy {
            properties = properties.push_next(&mut host_copy_properties);
        }
        if features.contains(RenderFeatures::GraphicsPipelineLibrary) {
            properties = properties.push_next(&mut gpl_properties);
        }
        unsafe { vulkan_instance.get_physical_device_properties2(physical_device, &mut properties) };
        if supports_host_image_copy {
            let mut layouts = vec![vk::ImageLayout::UNDEFINED; host_copy_properties.copy_dst_layout_count as usize];
            let mut copy = vk::PhysicalDeviceHostImageCopyPropertiesEXT::default().copy_dst_layouts(&mut layouts);
            let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut copy);
            //第一次查询的时候还不知道列表长度,这一次才知道长度
            unsafe { vulkan_instance.get_physical_device_properties2(physical_device, &mut properties) };
            if layouts.contains(&vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL) {
                features.insert(RenderFeatures::HostImageCopy);
            }
        }
        if gpl_properties.graphics_pipeline_library_fast_linking == vk::TRUE {
            features.insert(RenderFeatures::GraphicsPipelineLibraryFastLinking);
        }
        features
    }

    fn find_queue_family_index(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        surface_loader: &ash::khr::surface::Instance,
        surface: vk::SurfaceKHR,
    ) -> Option<u32> {
        let _span = tracing::info_span!("find queue families").entered();

        //get_physical_device_queue_family_properties2要求明确长度
        let queue_family_count = unsafe { instance.get_physical_device_queue_family_properties2_len(physical_device) };
        let mut queue_families = vec![vk::QueueFamilyProperties2::default(); queue_family_count];
        unsafe {
            instance.get_physical_device_queue_family_properties2(physical_device, &mut queue_families);
        };
        for (i, queue_family) in queue_families.iter().enumerate() {
            let index = i as u32;
            if queue_family
                .queue_family_properties
                .queue_flags
                .contains(vk::QueueFlags::GRAPHICS)
                && unsafe {
                    surface_loader
                        .get_physical_device_surface_support(physical_device, index, surface)
                        .unwrap()
                }
            {
                return Some(index);
            }
        }
        None
    }

    fn create_logical_device(
        vulkan_instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        queue_family_index: u32,
        render_features: RenderFeatures,
    ) -> ash::Device {
        let _span = tracing::info_span!("create a logical device").entered();

        let use_gpl = render_features.contains(RenderFeatures::GraphicsPipelineLibrary);
        let use_host_copy = render_features.contains(RenderFeatures::HostImageCopy);
        let mut extension_ptrs = Vec::new();
        extension_ptrs.push(vk::KHR_DYNAMIC_RENDERING_LOCAL_READ_NAME.as_ptr());
        extension_ptrs.push(vk::KHR_SWAPCHAIN_NAME.as_ptr());
        if use_host_copy {
            extension_ptrs.push(vk::EXT_HOST_IMAGE_COPY_NAME.as_ptr());
        }
        if render_features.contains(RenderFeatures::HDRMetadata) {
            extension_ptrs.push(vk::EXT_HDR_METADATA_NAME.as_ptr());
        }
        if use_gpl {
            extension_ptrs.push(vk::KHR_PIPELINE_LIBRARY_NAME.as_ptr());
            extension_ptrs.push(vk::EXT_GRAPHICS_PIPELINE_LIBRARY_NAME.as_ptr());
        }
        if render_features.contains(RenderFeatures::ShaderObject) {
            extension_ptrs.push(vk::EXT_SHADER_OBJECT_NAME.as_ptr());
        }
        let priorities = [1.0f32];
        let queue_create_infos = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family_index)
            .queue_priorities(&priorities)];

        let mut enabled_features_1_1 = vk::PhysicalDeviceVulkan11Features::default()
        // .shader_draw_parameters(true)//可以让着色器知道当前是第几个顶点
        ;
        let mut enabled_features_1_2 = vk::PhysicalDeviceVulkan12Features::default();
        let mut enabled_features_1_3 = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(true)
            .synchronization2(true);

        let mut enabled_features = vk::PhysicalDeviceFeatures2::default()
            .features(
                vk::PhysicalDeviceFeatures::default()
                    .sampler_anisotropy(true)
                    .multi_draw_indirect(true)
                    .draw_indirect_first_instance(true),
            )
            .push_next(&mut enabled_features_1_1)
            .push_next(&mut enabled_features_1_2)
            .push_next(&mut enabled_features_1_3);
        let mut local_read = vk::PhysicalDeviceDynamicRenderingLocalReadFeaturesKHR::default().dynamic_rendering_local_read(true);
        enabled_features = enabled_features.push_next(&mut local_read);
        //上面是必须的features,下面是可选的
        let mut enabled_dynamic_rendering_unused_attachments =
            vk::PhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT::default().dynamic_rendering_unused_attachments(true);
        if render_features.contains(RenderFeatures::DynamicRenderingUnusedAttachments) {
            extension_ptrs.push(vk::EXT_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_NAME.as_ptr());
            enabled_features = enabled_features.push_next(&mut enabled_dynamic_rendering_unused_attachments);
        }
        let mut enabled_host_copy = vk::PhysicalDeviceHostImageCopyFeaturesEXT::default().host_image_copy(true);
        if use_host_copy {
            enabled_features = enabled_features.push_next(&mut enabled_host_copy);
        }
        let mut enabled_shader_object = vk::PhysicalDeviceShaderObjectFeaturesEXT::default() //
            .shader_object(true);
        let mut enabled_graphics_pipeline_library =
            vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default().graphics_pipeline_library(true);
        if use_gpl {
            enabled_features = enabled_features.push_next(&mut enabled_graphics_pipeline_library);
        }
        if render_features.contains(RenderFeatures::ShaderObject) {
            enabled_features = enabled_features.push_next(&mut enabled_shader_object);
        }

        let device_create_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_create_infos)
            .enabled_extension_names(&extension_ptrs)
            .push_next(&mut enabled_features);
        unsafe {
            vulkan_instance
                .create_device(physical_device, &device_create_info, None)
                .expect("Failed to create a logical device")
        }
    }
}

impl Drop for VulkanContext {
    fn drop(&mut self) {
        unsafe {
            //surface必须在窗口销毁之前销毁
            self.surface_loader.destroy_surface(self.vulkan_surface, None);
        }
    }
}
