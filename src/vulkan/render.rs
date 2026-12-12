//TODO: 拆成多个文件
use ash::vk;
use bitflags::bitflags;
use glam::{Mat4, Vec2, Vec3, camera::rh};
use half::{f16, vec::HalfFloatVecExt};
use image::DynamicImage;
use sdl3::properties::Getter;
use std::ffi::c_char;
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};
use std::{ffi::CString, mem::offset_of, time};

use tracing::info;

use crate::vulkan::graphics_shader_backend::{FragmentShader, VertexShader, choose_backend};

use super::graphics_shader_backend::{
    ColorFormatsId, GraphicsShaderBackend, PipelineDescriptorSetId, PipelineKey, descriptor_pool_requirements,
};
use super::{INDICES, VERTICES};
const VK_API_VERSION: u32 = vk::API_VERSION_1_3;
pub const MAX_FRAMES_IN_FLIGHT: usize = 2;

bitflags! {
    #[derive(Debug)]
    pub struct RenderFeatures: u64 {
        const ColorSpace                = 1<<0;
        const HDRMetadata               = 1<<1;
        const ColorSpaceSCRGB           = 1<<2;
        const GraphicsPipelineLibrary   = 1<<3;
        const ShaderObject              = 1<<4;
    }
}
#[repr(C)]
pub struct Vertex {
    pub pos: Vec2,
    pub color: Vec3,
}
impl Vertex {
    pub fn binding_description() -> vk::VertexInputBindingDescription {
        vk::VertexInputBindingDescription::default()
            .binding(0)
            .stride(std::mem::size_of::<Vertex>() as u32)
            .input_rate(vk::VertexInputRate::VERTEX)
    }
    pub fn attribute_descriptions() -> [vk::VertexInputAttributeDescription; 2] {
        [
            vk::VertexInputAttributeDescription::default()
                .location(0)
                .binding(0)
                .format(vk::Format::R32G32_SFLOAT)
                .offset(offset_of!(Vertex, pos) as u32),
            vk::VertexInputAttributeDescription::default()
                .location(1)
                .binding(0)
                .format(vk::Format::R32G32B32_SFLOAT)
                .offset(offset_of!(Vertex, color) as u32),
        ]
    }
}

#[repr(C)] //rust结构体不保证顺序
struct UniformBufferObject {
    model: Mat4,
    view: Mat4,
    proj: Mat4,
    mvp: Mat4,
}

pub struct BakaRender {
    window: Arc<sdl3::video::Window>,
    render_features: RenderFeatures,
    frame_index: usize, //并行帧的index,不是交换链图像
    swapchain_needs_recreation: bool,
    _vulkan_entry: ash::Entry, // 这个变量必须保活 https://docs.rs/ash/latest/ash/struct.Entry.html#safety 
    vulkan_instance: ash::Instance,
    vulkan_physical_device: ash::vk::PhysicalDevice,
    surface_loader: ash::khr::surface::Instance,
    vulkan_surface: ash::vk::SurfaceKHR,
    // queue_family_index: u32,
    vulkan_device: Arc<ash::Device>,
    hdr_metadata_loader: Option<ash::ext::hdr_metadata::Device>,
    queue: vk::Queue, //可能存在渲染和呈现并不是同一个队列族,但是等遇到了再写适配(
    // present_queue: vk::Queue,
    swapchain_loader: ash::khr::swapchain::Device,
    swapchain_format: vk::SurfaceFormatKHR,
    swapchain_extent: vk::Extent2D,
    swapchain_present_mode: vk::PresentModeKHR,
    swapchain: ash::vk::SwapchainKHR,
    swapchain_images: Vec<vk::Image>,
    swapchain_image_views: Vec<vk::ImageView>,
    shader_backend: Box<dyn GraphicsShaderBackend>,

    command_pool: vk::CommandPool,
    vertex_buffer: vk::Buffer,
    vertex_buffer_memory: vk::DeviceMemory,
    index_buffer: vk::Buffer,
    index_buffer_memory: vk::DeviceMemory,
    uniform_buffers: [vk::Buffer; MAX_FRAMES_IN_FLIGHT],
    uniform_buffer_memory: [vk::DeviceMemory; MAX_FRAMES_IN_FLIGHT],
    mapped_uniform_buffers: [*mut UniformBufferObject; MAX_FRAMES_IN_FLIGHT], //保留mapped不需要每一帧都map
    command_buffers: [vk::CommandBuffer; MAX_FRAMES_IN_FLIGHT],
    descriptor_pool: vk::DescriptorPool,
    descriptor_sets: [Box<[vk::DescriptorSet]>; MAX_FRAMES_IN_FLIGHT],

    image_available_semaphores: [vk::Semaphore; MAX_FRAMES_IN_FLIGHT],
    render_finished_semaphores: Vec<vk::Semaphore>,
    in_flight_fences: [vk::Fence; MAX_FRAMES_IN_FLIGHT],
}
impl BakaRender {
    fn has_extension(extensions: &[vk::ExtensionProperties], name: &std::ffi::CStr) -> bool {
        extensions.iter().any(|ext| {
            let ext_name = unsafe { std::ffi::CStr::from_ptr(ext.extension_name.as_ptr()) };
            ext_name == name
        })
    }

    pub fn new(window: Arc<sdl3::video::Window>) -> Self {
        let _span = tracing::info_span!("render init").entered();

        //

        let mut render_features = RenderFeatures::empty();
        let vulkan_entry = unsafe { ash::Entry::load().expect("Failed to load the vulkan entry points") };
        let vulkan_instance = Self::create_vulkan_instance(&window, &vulkan_entry, &mut render_features);
        let surface_loader = ash::khr::surface::Instance::new(&vulkan_entry, &vulkan_instance);
        let vulkan_surface = Self::create_surface(&window, &vulkan_instance);

        let (vulkan_physical_device, queue_family_index) =
            Self::pick_physical_device(&vulkan_instance, &surface_loader, &vulkan_surface, &mut render_features);

        let vulkan_device = Arc::new(Self::create_logical_device(
            &vulkan_instance,
            vulkan_physical_device,
            queue_family_index,
            &mut render_features,
        ));
        let hdr_metadata_loader = render_features
            .contains(RenderFeatures::HDRMetadata)
            .then(|| ash::ext::hdr_metadata::Device::new(&vulkan_instance, &vulkan_device));
        let queue = unsafe { vulkan_device.get_device_queue(queue_family_index, 0) };
        // let present_queue = unsafe { vulkan_device.get_device_queue(queue_family_index.present_family, 0) };
        let swapchain_loader = ash::khr::swapchain::Device::new(&vulkan_instance, &vulkan_device);

        let swapchain_capabilities = unsafe {
            surface_loader
                .get_physical_device_surface_capabilities(vulkan_physical_device, vulkan_surface)
                .unwrap()
        };

        let swapchain_format = Self::choose_swapchain_format(
            vulkan_physical_device,
            &surface_loader,
            &vulkan_surface,
            &mut render_features,
            &window,
        );
        info!("swapchain format: {swapchain_format:?}");
        let swapchain_extent = Self::get_swapchain_extent(&window, &swapchain_capabilities);
        info!("swapchain extent: {swapchain_extent:?}");
        let swapchain_present_mode =
            Self::choose_swapchain_present_mode(vulkan_physical_device, &surface_loader, &vulkan_surface);
        info!("swapchain present mode: {swapchain_present_mode:?}");
        let swapchain = Self::create_swapchain(
            &vulkan_surface,
            &swapchain_loader,
            &swapchain_capabilities,
            &swapchain_format,
            &swapchain_extent,
            &swapchain_present_mode,
            vk::SwapchainKHR::null(),
        );
        if render_features.contains(RenderFeatures::ColorSpaceSCRGB) {
            Self::set_hdr_metadata(&hdr_metadata_loader, swapchain);
        }
        let swapchain_images = unsafe {
            swapchain_loader
                .get_swapchain_images(swapchain)
                .expect("Failed to get swapchain images")
        };
        let swapchain_image_views = Self::create_swapchain_image_views(&vulkan_device, &swapchain_format, &swapchain_images);
        let shader_backend = choose_backend(Arc::clone(&vulkan_device), &render_features);

        let command_pool = unsafe {
            vulkan_device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(queue_family_index)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), //允许单独重新记录命令缓冲区，如果没有此标志，则必须一起重置所有命令缓冲区
                    None,
                )
                .expect("Failed to create a command pool")
        };
        let (vertex_buffer, vertex_buffer_memory) = Self::create_vertex_buffer(
            &vulkan_instance,
            &vulkan_device,
            vulkan_physical_device,
            &command_pool,
            &queue,
        );
        let (index_buffer, index_buffer_memory) = Self::create_index_buffer(
            &vulkan_instance,
            &vulkan_device,
            vulkan_physical_device,
            &command_pool,
            &queue,
        );
        let (uniform_buffers, uniform_buffer_memory, mapped_uniform_buffers) =
            Self::create_uniform_buffers(&vulkan_instance, &vulkan_device, vulkan_physical_device);
        let descriptor_pool = Self::create_descriptor_pool(&vulkan_device);
        let descriptor_sets = Self::create_descriptor_sets(
            shader_backend.descriptor_set_layouts(PipelineDescriptorSetId::Mesh),
            &descriptor_pool,
            &vulkan_device,
            &uniform_buffers,
        );
        let command_buffers: [vk::CommandBuffer; MAX_FRAMES_IN_FLIGHT] = unsafe {
            vulkan_device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(command_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(MAX_FRAMES_IN_FLIGHT as u32),
            )
        }
        .expect("Failed to allocate Vulkan Command Buffers")
        .try_into()
        .expect("Failed to convert the Vulkan Command Buffers to a fixed-size array");
        let (image_available_semaphores, render_finished_semaphores, in_flight_fences) =
            Self::create_sync_objects(swapchain_images.len(), &vulkan_device);
        info!("Vulkan initialized successfully with features: {:?}", render_features);
        BakaRender {
            window,
            render_features,
            frame_index: 0,
            swapchain_needs_recreation: false,
            _vulkan_entry: vulkan_entry,
            vulkan_instance,
            vulkan_physical_device,
            surface_loader,
            vulkan_surface,
            // queue_family_index,
            vulkan_device,
            hdr_metadata_loader,
            queue,
            // present_queue,
            swapchain_loader,
            swapchain_format,
            swapchain_extent,
            swapchain_present_mode,
            swapchain,
            swapchain_images,
            swapchain_image_views,
            // descriptor_set_layout,
            shader_backend,
            command_pool,
            vertex_buffer,
            vertex_buffer_memory,
            index_buffer,
            index_buffer_memory,
            uniform_buffers,
            uniform_buffer_memory,
            mapped_uniform_buffers,
            descriptor_pool,
            descriptor_sets,
            command_buffers,
            image_available_semaphores,
            render_finished_semaphores,
            in_flight_fences,
        }
    }
    pub fn wait_idle(&self) {
        unsafe {
            self.vulkan_device
                .device_wait_idle()
                .expect("Failed to wait for the device to become idle");
        }
    }
    fn create_vulkan_instance(
        window: &sdl3::video::Window,
        vulkan_entry: &ash::Entry,
        render_features: &mut RenderFeatures,
    ) -> ash::Instance {
        let _span = tracing::info_span!("create an instance").entered();
        const VALIDATION_LAYER: &std::ffi::CStr = c"VK_LAYER_KHRONOS_validation";

        let layer_name_ptrs = [VALIDATION_LAYER.as_ptr()];
        let enabled_layers: &[*const c_char] = if cfg!(debug_assertions) { &layer_name_ptrs } else { &[] }; //这里切片一下就允许不同长度的数组了
        if cfg!(debug_assertions) {
            info!("Validation layer enabled");
        }
        let available_extensions = unsafe { vulkan_entry.enumerate_instance_extension_properties(None).unwrap() };

        //SDL 需要的扩展是硬要求
        let sdl_extensions = window.vulkan_instance_extensions().unwrap();
        let mut sdl_extension_names: Vec<CString> = Vec::with_capacity(sdl_extensions.len() + 1); //所有权在这里
        let mut extension_ptrs: Vec<*const c_char> = Vec::with_capacity(sdl_extensions.len() + 1); //这里是ptr,所有权不在这里
        for extension in sdl_extensions {
            let c_extension = CString::new(extension.into_bytes()).unwrap();
            if !Self::has_extension(&available_extensions, c_extension.as_c_str()) {
                panic!(
                    "The Vulkan extension {} required by SDL was not found",
                    c_extension.to_str().unwrap()
                );
            }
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
        surface: &vk::SurfaceKHR,
        render_features: &mut RenderFeatures,
    ) -> (vk::PhysicalDevice, u32) {
        let _span = tracing::info_span!("pick a physical device").entered();
        let mut physical_devices = unsafe {
            vulkan_instance
                .enumerate_physical_devices()
                .expect("failed to enumerate physical devices")
        };
        if physical_devices.is_empty() {
            panic!("failed to find GPUs with Vulkan support!");
        }
        let mut properties = vk::PhysicalDeviceProperties2::default();
        physical_devices.sort_by_cached_key(|e| {
            unsafe { vulkan_instance.get_physical_device_properties2(*e, &mut properties) };
            std::cmp::Reverse(properties.properties.device_type == vk::PhysicalDeviceType::DISCRETE_GPU)
        }); //优先选择独立显卡
        let (physical_device, queue_family_index) = physical_devices
            .iter()
            .find_map(|device| {
                let mut properties = vk::PhysicalDeviceProperties2::default();
                unsafe { vulkan_instance.get_physical_device_properties2(*device, &mut properties) };
                let api_version = properties.properties.api_version;
                if api_version < VK_API_VERSION {
                    info!(
                        "Physical device {} has API version {}.{}.{}, which is too low; Vulkan 1.3 or higher is required",
                        unsafe {
                            std::ffi::CStr::from_ptr(properties.properties.device_name.as_ptr())
                                .to_str()
                                .unwrap()
                        },
                        vk::api_version_major(api_version),
                        vk::api_version_minor(api_version),
                        vk::api_version_patch(api_version)
                    );
                    return None;
                }
                let available_extensions = unsafe {
                    vulkan_instance
                        .enumerate_device_extension_properties(*device)
                        .expect("failed to enumerate device extension properties")
                };

                if !Self::has_extension(&available_extensions, vk::KHR_SWAPCHAIN_NAME) {
                    return None;
                }

                let queue_family_index =
                    if let Ok(index) = Self::find_queue_family_index(vulkan_instance, *device, surface_loader, surface) {
                        index
                    } else {
                        return None;
                    };
                {
                    //支持的扩展
                    let mut supported_features_1_1 = vk::PhysicalDeviceVulkan11Features::default()
                    // .shader_draw_parameters(true)
                    ;
                    let mut supported_features_1_2 = vk::PhysicalDeviceVulkan12Features::default();
                    let mut supported_features_1_3 = vk::PhysicalDeviceVulkan13Features::default();

                    let mut supported_features = vk::PhysicalDeviceFeatures2::default()
                        .push_next(&mut supported_features_1_1)
                        .push_next(&mut supported_features_1_2)
                        .push_next(&mut supported_features_1_3);
                    unsafe {
                        vulkan_instance.get_physical_device_features2(*device, &mut supported_features);
                    }
                    // if supported_features_1_1.shader_draw_parameters != vk::TRUE{
                    //     panic!("Shader draw parameters are not supported by the physical device");
                    // }
                    if supported_features_1_3.dynamic_rendering != vk::TRUE {
                        return None;
                    }
                    if supported_features_1_3.synchronization2 != vk::TRUE {
                        return None;
                    }
                }
                Some((*device, queue_family_index))
            })
            .expect("failed to find a suitable GPU!");
        {
            let available_extensions = unsafe {
                vulkan_instance
                    .enumerate_device_extension_properties(physical_device)
                    .expect("failed to enumerate device extension properties")
            };
            let mut supported_shader_object = vk::PhysicalDeviceShaderObjectFeaturesEXT::default();
            let mut supported_graphics_pipeline_library = vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default();
            let mut supported_features = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut supported_shader_object)
                .push_next(&mut supported_graphics_pipeline_library);
            unsafe {
                vulkan_instance.get_physical_device_features2(physical_device, &mut supported_features);
            }
            //extension和feature都要支持
            if Self::has_extension(&available_extensions, vk::EXT_SHADER_OBJECT_NAME)
                && supported_shader_object.shader_object == vk::TRUE
            {
                render_features.insert(RenderFeatures::ShaderObject);
            }
            if Self::has_extension(&available_extensions, vk::EXT_GRAPHICS_PIPELINE_LIBRARY_NAME)
                && Self::has_extension(&available_extensions, vk::KHR_PIPELINE_LIBRARY_NAME)//GRAPHICS_PIPELINE_LIBRARY必须要启用PIPELINE_LIBRARY
                && supported_graphics_pipeline_library.graphics_pipeline_library == vk::TRUE
            {
                render_features.insert(RenderFeatures::GraphicsPipelineLibrary);
            }
        }
        {
            let mut properties = vk::PhysicalDeviceProperties2::default();
            let api_version = {
                unsafe { vulkan_instance.get_physical_device_properties2(physical_device, &mut properties) };
                properties.properties.api_version
            };
            info!(
                "Selected physical device API version: {}.{}.{}",
                vk::api_version_major(api_version),
                vk::api_version_minor(api_version),
                vk::api_version_patch(api_version)
            );

            let physical_device_name = unsafe {
                std::ffi::CStr::from_ptr(properties.properties.device_name.as_ptr())
                    .to_string_lossy()
                    .into_owned()
            };

            info!("Selected Physical Device: {:?}", physical_device_name);
        }
        (physical_device, queue_family_index)
    }
    fn create_surface(window: &sdl3::video::Window, instance: &ash::Instance) -> vk::SurfaceKHR {
        let _span = tracing::info_span!("create a surface").entered();
        unsafe {
            window
                .vulkan_create_surface(instance.handle())
                .expect("Failed to create a Vulkan surface")
        }
    }
    fn find_queue_family_index(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        surface_loader: &ash::khr::surface::Instance,
        surface: &vk::SurfaceKHR,
    ) -> Result<u32, &'static str> {
        let _span = tracing::info_span!("find queue families").entered();
        let mut queue_family_index = None;

        //get_physical_device_queue_family_properties2要求明确长度
        let queue_family_count = unsafe { instance.get_physical_device_queue_family_properties2_len(physical_device) };
        let mut queue_families = vec![vk::QueueFamilyProperties2::default(); queue_family_count];
        unsafe {
            instance.get_physical_device_queue_family_properties2(physical_device, &mut queue_families);
        };
        for (i, queue_family) in queue_families.iter().enumerate() {
            if queue_family
                .queue_family_properties
                .queue_flags
                .contains(vk::QueueFlags::GRAPHICS)
                && unsafe {
                    surface_loader
                        .get_physical_device_surface_support(physical_device, i as u32, *surface)
                        .unwrap()
                }
            {
                queue_family_index = Some(i as u32);
            }

            if queue_family_index.is_some() {
                break;
            }
        }
        queue_family_index.ok_or("Failed to find a suitable queue family index")
    }
    fn create_logical_device(
        vulkan_instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        queue_family_index: u32,
        render_features: &mut RenderFeatures,
    ) -> ash::Device {
        let _span = tracing::info_span!("create a logical device").entered();

        let device_extensions = unsafe {
            vulkan_instance
                .enumerate_device_extension_properties(physical_device)
                .unwrap()
        };
        let mut extensions = Vec::new();
        if Self::has_extension(&device_extensions, vk::KHR_SWAPCHAIN_NAME) {
            extensions.push(vk::KHR_SWAPCHAIN_NAME);
        } else {
            panic!("VK_KHR_swapchain is required but is not supported");
        }
        //VK_EXT_hdr_metadata 是设备扩展;scRGB 原则上不需要,但是不给元数据kwin会限制最大亮度到80nits
        if Self::has_extension(&device_extensions, vk::EXT_HDR_METADATA_NAME) {
            extensions.push(vk::EXT_HDR_METADATA_NAME);
            render_features.insert(RenderFeatures::HDRMetadata);
        }
        if render_features.contains(RenderFeatures::GraphicsPipelineLibrary) {
            extensions.push(vk::KHR_PIPELINE_LIBRARY_NAME);
            extensions.push(vk::EXT_GRAPHICS_PIPELINE_LIBRARY_NAME);
        }
        if render_features.contains(RenderFeatures::ShaderObject) {
            extensions.push(vk::EXT_SHADER_OBJECT_NAME);
        }
        let extension_ptrs: Vec<*const c_char> = extensions.iter().map(|s| s.as_ptr()).collect();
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
            .push_next(&mut enabled_features_1_1)
            .push_next(&mut enabled_features_1_2)
            .push_next(&mut enabled_features_1_3);
        //上面是必须的features,下面是可选的
        let mut enabled_shader_object = vk::PhysicalDeviceShaderObjectFeaturesEXT::default() //
            .shader_object(true);
        let mut enabled_graphics_pipeline_library =
            vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default().graphics_pipeline_library(true);
        if render_features.contains(RenderFeatures::GraphicsPipelineLibrary) {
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
    fn choose_swapchain_format(
        physical_device: vk::PhysicalDevice,
        surface_loader: &ash::khr::surface::Instance,
        surface: &vk::SurfaceKHR,
        render_features: &mut RenderFeatures,
        window: &sdl3::video::Window,
    ) -> vk::SurfaceFormatKHR {
        let _span = tracing::info_span!("get swapchain formats").entered();
        /*
        关闭hdr时,仍然可以使用scrgb和hdr10pq,但是windows会截断大于1的亮度.kwin会正常色调映射.

         */
        let window_hdr_enabled = window
            .properties()
            .expect("Failed to get window properties")
            .get(sdl3::properties::names::WINDOW_HDR_ENABLED_BOOLEAN.value, false)
            .expect("Failed to get window properties");

        let formats = unsafe {
            surface_loader
                .get_physical_device_surface_formats(physical_device, *surface)
                .unwrap()
        };
        //EXTENDED_SRGB_LINEAR 依赖 VK_EXT_swapchain_colorspace,未启用时不去查询
        if render_features.contains(RenderFeatures::ColorSpace) && window_hdr_enabled {
            let swapchain_format = formats.iter().find(|f| {
                f.format == vk::Format::R16G16B16A16_SFLOAT && f.color_space == vk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT
            });
            if let Some(f) = swapchain_format {
                render_features.insert(RenderFeatures::ColorSpaceSCRGB);
                return *f;
            }
        }
        render_features.remove(RenderFeatures::ColorSpaceSCRGB);
        let swapchain_format = formats.iter().find(|f| {
            //srgb是非线性的格式,因为人眼对颜色的感知是非线性的.B8G8R8A8_SRGB驱动会自动进行伽马校正,所以需要传入线性数据
            f.format == vk::Format::B8G8R8A8_SRGB && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
        });
        //TODO: 某些平台可能只支持UNORM
        *swapchain_format.expect("The required swapchain format is not supported")
    }
    fn get_swapchain_extent(window: &sdl3::video::Window, swapchain_capabilities: &vk::SurfaceCapabilitiesKHR) -> vk::Extent2D {
        let _span = tracing::info_span!("get the swapchain extent").entered();
        if swapchain_capabilities.current_extent.width != u32::MAX {
            swapchain_capabilities.current_extent
        } else {
            let (width, height) = window.size_in_pixels();
            vk::Extent2D {
                width: width.clamp(
                    swapchain_capabilities.min_image_extent.width,
                    swapchain_capabilities.max_image_extent.width,
                ),
                height: height.clamp(
                    swapchain_capabilities.min_image_extent.height,
                    swapchain_capabilities.max_image_extent.height,
                ),
            }
        }
    }
    fn choose_swapchain_present_mode(
        physical_device: vk::PhysicalDevice,
        surface_loader: &ash::khr::surface::Instance,
        surface: &vk::SurfaceKHR,
    ) -> vk::PresentModeKHR {
        let _span = tracing::info_span!("choose a swapchain present mode").entered();
        let available_present_modes = unsafe {
            surface_loader
                .get_physical_device_surface_present_modes(physical_device, *surface)
                .unwrap()
        };
        if available_present_modes.contains(&vk::PresentModeKHR::MAILBOX) {
            return vk::PresentModeKHR::MAILBOX;
        }
        vk::PresentModeKHR::FIFO
    }
    fn create_swapchain(
        surface: &vk::SurfaceKHR,
        swapchain_loader: &ash::khr::swapchain::Device,
        swapchain_capabilities: &vk::SurfaceCapabilitiesKHR,
        swapchain_format: &vk::SurfaceFormatKHR,
        swapchain_extent: &vk::Extent2D,
        swapchain_present_mode: &vk::PresentModeKHR,
        old_swapchain: vk::SwapchainKHR, //重建时传旧交换链,让驱动复用资源;首次创建传null
    ) -> vk::SwapchainKHR {
        let _span = tracing::info_span!("create a swapchain").entered();

        let preferred_image_count = if swapchain_present_mode == &vk::PresentModeKHR::MAILBOX {
            3
        } else {
            2
        };
        let image_count = if swapchain_capabilities.max_image_count > 0 {
            preferred_image_count.clamp(swapchain_capabilities.min_image_count, swapchain_capabilities.max_image_count)
        } else {
            preferred_image_count.max(swapchain_capabilities.min_image_count)
        };
        let image_sharing_mode = vk::SharingMode::EXCLUSIVE;
        let queue_family_indices = []; //EXCLUSIVE模式这里传入空列表
        let supported_alpha_modes = swapchain_capabilities.supported_composite_alpha;
        //vulkan只保证至少存在其中一个
        //保证着色器输出alpha 1.0这里就没有区别
        //按这个顺序查找
        let composite_alpha = [
            vk::CompositeAlphaFlagsKHR::OPAQUE,          //窗口不透明
            vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,  //应用程序预乘alpha(着色器仍然需要把alpha原始值传出去)
            vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED, //合成器后乘alpha,着色器不要乘
            vk::CompositeAlphaFlagsKHR::INHERIT,         //继承合成器的alpha处理方式,不能保证是否需要预乘
        ]
        .into_iter()
        .find(|&alpha| supported_alpha_modes.contains(alpha))
        .expect("No supported composite alpha mode found");
        let swapchain_create_info = vk::SwapchainCreateInfoKHR::default()
            .surface(*surface)
            .min_image_count(image_count)
            .image_format(swapchain_format.format)
            .image_color_space(swapchain_format.color_space)
            .image_extent(*swapchain_extent)
            .image_array_layers(1) //vr需要2
            .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
            .queue_family_indices(&queue_family_indices) //作为颜色附件,允许绘制像素点.离屏渲染需要把这里改成TransferDst
            .image_sharing_mode(image_sharing_mode) //独占模式,只有一个队列族可以访问.多队列族需要改成CONCURRENT
            .pre_transform(swapchain_capabilities.current_transform) //使用当前的预变换(屏幕旋转)
            .composite_alpha(composite_alpha) //窗口不透明,需要透明改成别的
            .present_mode(*swapchain_present_mode)
            .old_swapchain(old_swapchain)
            .clipped(true); //裁剪掉,不渲染看不见的区域
        unsafe {
            swapchain_loader
                .create_swapchain(&swapchain_create_info, None)
                .expect("Failed to create a swapchain")
        }
    }
    fn set_hdr_metadata(loader: &Option<ash::ext::hdr_metadata::Device>, swapchain: vk::SwapchainKHR) {
        let Some(loader) = loader else {
            return;
        };
        let metadata = vk::HdrMetadataEXT::default()
            // .display_primary_red(vk::XYColorEXT { x: 0.708, y: 0.292 })
            // .display_primary_green(vk::XYColorEXT { x: 0.170, y: 0.797 })
            // .display_primary_blue(vk::XYColorEXT { x: 0.131, y: 0.046 })
            //不设置白点kwin会崩溃.https://bugs.kde.org/show_bug.cgi?id=528428
            .white_point(vk::XYColorEXT { x: 0.3127, y: 0.3290 })
            /*  
                max_luminance 是母版显示器峰值,不是用户显示器峰值;
                MaxCLL > max_luminance 时驱动会丢弃整份 mastering metadata,退回 SDR 范围。
                有MaxCLL的情况下色调映射会使用MaxCLL,否则使用max_luminance

                https://github.com/KDE/kwin/blob/f213b9afd80bfaaca1d7c4cb74250dbf4a0cc714/src/wayland/colormanagement_v1.cpp#L307
                kwin只认为10000以内的亮度是有效的元数据,超过会设置max_luminance1000.

            */
            .max_luminance(10000.0)
            // .min_luminance(0.0001)
            .max_content_light_level(10000.0)//内容峰值亮度,驱动会根据这个值来判断是否需要色调映射
            // .max_frame_average_light_level(400.0)
            ;
        unsafe {
            loader.set_hdr_metadata(&[swapchain], &[metadata]);
        }
    }
    fn create_swapchain_image_views(
        vulkan_device: &ash::Device,
        swapchain_format: &vk::SurfaceFormatKHR,
        swapchain_images: &[vk::Image],
    ) -> Vec<vk::ImageView> {
        let swapchain_image_views: Vec<vk::ImageView> = swapchain_images
            .iter()
            .map(|&image| {
                let swapchain_image_view_create_info = vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(swapchain_format.format)
                    .subresource_range(
                        vk::ImageSubresourceRange::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .base_mip_level(0)
                            .level_count(1)
                            .base_array_layer(0)
                            .layer_count(1),
                    );
                unsafe {
                    vulkan_device
                        .create_image_view(&swapchain_image_view_create_info, None)
                        .expect("Failed to create a swapchain image view")
                }
            })
            .collect();
        swapchain_image_views
    }
    fn transition_image_layout(
        &self,
        image: &vk::Image,
        old_layout: vk::ImageLayout,
        new_layout: vk::ImageLayout,
        src_access_mask: vk::AccessFlags2,
        dst_access_mask: vk::AccessFlags2,
        src_stage_mask: vk::PipelineStageFlags2,
        dst_stage_mask: vk::PipelineStageFlags2,
    ) {
        let barrier = vk::ImageMemoryBarrier2::default()
            .old_layout(old_layout)
            .new_layout(new_layout)
            .src_access_mask(src_access_mask)
            .dst_access_mask(dst_access_mask)
            .src_stage_mask(src_stage_mask)
            .dst_stage_mask(dst_stage_mask)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(*image)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .base_mip_level(0)
                    .level_count(1)
                    .base_array_layer(0)
                    .layer_count(1),
            );
        unsafe {
            self.vulkan_device.cmd_pipeline_barrier2(
                self.command_buffers[self.frame_index],
                &vk::DependencyInfo::default().image_memory_barriers(&[barrier]),
            );
        }
    }
    fn create_sync_objects(
        swapchain_image_count: usize,
        device: &ash::Device,
    ) -> (
        [vk::Semaphore; MAX_FRAMES_IN_FLIGHT],
        Vec<vk::Semaphore>,
        [vk::Fence; MAX_FRAMES_IN_FLIGHT],
    ) {
        let mut image_available_semaphores = [vk::Semaphore::null(); MAX_FRAMES_IN_FLIGHT];
        let mut render_finished_semaphores = Vec::with_capacity(swapchain_image_count);
        let mut in_flight_fences = [vk::Fence::null(); MAX_FRAMES_IN_FLIGHT];

        let semaphore_info = vk::SemaphoreCreateInfo::default();
        let fence_info = vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED); // 初始状态为信号状态
        for i in 0..MAX_FRAMES_IN_FLIGHT {
            let image_available_semaphore = unsafe {
                device
                    .create_semaphore(&semaphore_info, None)
                    .expect("Failed to create an image-available semaphore")
            };

            let in_flight_fence = unsafe {
                device
                    .create_fence(&fence_info, None)
                    .expect("Failed to create an in-flight fence")
            };
            image_available_semaphores[i] = image_available_semaphore;
            in_flight_fences[i] = in_flight_fence;
        }
        for _ in 0..swapchain_image_count {
            let render_finished_semaphore = unsafe {
                device
                    .create_semaphore(&semaphore_info, None)
                    .expect("Failed to create a render-finished semaphore")
            };
            render_finished_semaphores.push(render_finished_semaphore);
        }
        (image_available_semaphores, render_finished_semaphores, in_flight_fences)
    }
    fn find_memory_type_index(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        memory_type_bits: u32,
        properties: vk::MemoryPropertyFlags,
    ) -> u32 {
        let mut memory_properties = vk::PhysicalDeviceMemoryProperties2::default();
        unsafe { instance.get_physical_device_memory_properties2(physical_device, &mut memory_properties) };
        for (i, memory_type) in memory_properties.memory_properties.memory_types.iter().enumerate() {
            if (memory_type_bits & (1 << i)) != 0 && memory_type.property_flags.contains(properties) {
                return i as u32;
            }
        }
        panic!("Failed to find a suitable memory type");
    }
    fn create_buffer_with_memory(
        instance: &ash::Instance,
        vulkan_device: &ash::Device,
        physical_device: vk::PhysicalDevice,
        size: vk::DeviceSize,
        usage: vk::BufferUsageFlags,
        properties: vk::MemoryPropertyFlags,
    ) -> Result<(vk::Buffer, vk::DeviceMemory), vk::Result> {
        let buffer_info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { vulkan_device.create_buffer(&buffer_info, None)? };
        let mem_requirements = unsafe { vulkan_device.get_buffer_memory_requirements(buffer) };
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(mem_requirements.size)
            .memory_type_index(Self::find_memory_type_index(
                instance,
                physical_device,
                mem_requirements.memory_type_bits,
                properties,
            ));
        //这里报错会导致上一步创建的buffer无法释放
        //TODO: 封装成有drop的结构体
        let buffer_memory = unsafe { vulkan_device.allocate_memory(&alloc_info, None)? };
        unsafe { vulkan_device.bind_buffer_memory(buffer, buffer_memory, 0)? };
        Ok((buffer, buffer_memory))
    }
    fn create_buffer(
        &self,
        size: vk::DeviceSize,
        usage: vk::BufferUsageFlags,
        properties: vk::MemoryPropertyFlags,
    ) -> Result<(vk::Buffer, vk::DeviceMemory), vk::Result> {
        Self::create_buffer_with_memory(
            &self.vulkan_instance,
            &self.vulkan_device,
            self.vulkan_physical_device,
            size,
            usage,
            properties,
        )
    }
    fn copy_buffer(
        vulkan_device: &ash::Device,
        command_pool: vk::CommandPool,
        submit_queue: &vk::Queue,
        src_buffer: vk::Buffer,
        dst_buffer: vk::Buffer,
        size: vk::DeviceSize,
    ) {
        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let command_buffer =
            unsafe { vulkan_device.allocate_command_buffers(&alloc_info) }.expect("Failed to allocate command buffers")[0];
        unsafe {
            vulkan_device
                .begin_command_buffer(
                    command_buffer,
                    &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .expect("Failed to begin recording the command buffer");
        }
        let regions = [vk::BufferCopy2::default().src_offset(0).dst_offset(0).size(size)];
        let copy_buffer_info = vk::CopyBufferInfo2::default()
            .src_buffer(src_buffer)
            .dst_buffer(dst_buffer)
            .regions(&regions);
        unsafe {
            vulkan_device.cmd_copy_buffer2(command_buffer, &copy_buffer_info);
            vulkan_device
                .end_command_buffer(command_buffer)
                .expect("Failed to finish recording the command buffer");
        }
        let command_buffer_submit_infos = [vk::CommandBufferSubmitInfo::default().command_buffer(command_buffer)];
        let submit_info = vk::SubmitInfo2::default().command_buffer_infos(&command_buffer_submit_infos);
        unsafe {
            vulkan_device
                .queue_submit2(*submit_queue, &[submit_info], vk::Fence::null())
                .expect("Failed to submit the copy command buffer");
            vulkan_device
                .queue_wait_idle(*submit_queue)
                .expect("Failed to wait for the queue to become idle");
            vulkan_device.free_command_buffers(command_pool, &[command_buffer]);
        }
    }
    fn create_vertex_buffer(
        instance: &ash::Instance,
        vulkan_device: &ash::Device,
        physical_device: vk::PhysicalDevice,
        command_pool: &vk::CommandPool,
        submit_queue: &vk::Queue,
    ) -> (vk::Buffer, vk::DeviceMemory) {
        let buffer_size = (std::mem::size_of::<Vertex>() * VERTICES.len()) as vk::DeviceSize;
        let (staging_buffer, staging_buffer_memory) = Self::create_buffer_with_memory(
            instance,
            vulkan_device,
            physical_device,
            buffer_size,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
        .expect("Failed to create a staging buffer");
        let data = unsafe {
            vulkan_device
                .map_memory(staging_buffer_memory, 0, buffer_size, vk::MemoryMapFlags::empty())
                .expect("Failed to map staging buffer memory")
        } as *mut Vertex;
        unsafe {
            data.copy_from_nonoverlapping(VERTICES.as_ptr(), VERTICES.len());
            vulkan_device.unmap_memory(staging_buffer_memory);
        }
        let (vertex_buffer, vertex_buffer_memory) = Self::create_buffer_with_memory(
            instance,
            vulkan_device,
            physical_device,
            buffer_size,
            vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )
        .expect("Failed to create a vertex buffer");
        Self::copy_buffer(
            vulkan_device,
            *command_pool,
            submit_queue,
            staging_buffer,
            vertex_buffer,
            buffer_size,
        );
        unsafe {
            vulkan_device.destroy_buffer(staging_buffer, None);
            vulkan_device.free_memory(staging_buffer_memory, None);
        }
        (vertex_buffer, vertex_buffer_memory)
    }
    fn create_index_buffer(
        instance: &ash::Instance,
        vulkan_device: &ash::Device,
        physical_device: vk::PhysicalDevice,
        command_pool: &vk::CommandPool,
        submit_queue: &vk::Queue,
    ) -> (vk::Buffer, vk::DeviceMemory) {
        let buffer_size = (std::mem::size_of::<u16>() * INDICES.len()) as vk::DeviceSize;
        let (staging_buffer, staging_buffer_memory) = Self::create_buffer_with_memory(
            instance,
            vulkan_device,
            physical_device,
            buffer_size,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
        .expect("Failed to create a staging buffer");
        let data = unsafe {
            vulkan_device
                .map_memory(staging_buffer_memory, 0, buffer_size, vk::MemoryMapFlags::empty())
                .expect("Failed to map staging buffer memory")
        } as *mut u16;
        unsafe {
            data.copy_from_nonoverlapping(INDICES.as_ptr(), INDICES.len());
            vulkan_device.unmap_memory(staging_buffer_memory);
        }
        let (index_buffer, index_buffer_memory) = Self::create_buffer_with_memory(
            instance,
            vulkan_device,
            physical_device,
            buffer_size,
            vk::BufferUsageFlags::INDEX_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )
        .expect("Failed to create an index buffer");
        Self::copy_buffer(
            vulkan_device,
            *command_pool,
            submit_queue,
            staging_buffer,
            index_buffer,
            buffer_size,
        );
        unsafe {
            vulkan_device.destroy_buffer(staging_buffer, None);
            vulkan_device.free_memory(staging_buffer_memory, None);
        }
        (index_buffer, index_buffer_memory)
    }
    fn create_uniform_buffers(
        instance: &ash::Instance,
        vulkan_device: &ash::Device,
        physical_device: vk::PhysicalDevice,
    ) -> (
        [vk::Buffer; MAX_FRAMES_IN_FLIGHT],
        [vk::DeviceMemory; MAX_FRAMES_IN_FLIGHT],
        [*mut UniformBufferObject; MAX_FRAMES_IN_FLIGHT],
    ) {
        let mut uniform_buffers = [vk::Buffer::null(); MAX_FRAMES_IN_FLIGHT];
        let mut uniform_buffer_memory = [vk::DeviceMemory::null(); MAX_FRAMES_IN_FLIGHT];
        let mut mapped_uniform_buffers = [std::ptr::null_mut(); MAX_FRAMES_IN_FLIGHT];
        for i in 0..MAX_FRAMES_IN_FLIGHT {
            let buffer_size = std::mem::size_of::<UniformBufferObject>() as vk::DeviceSize;
            let (buffer, buffer_memory) = Self::create_buffer_with_memory(
                instance,
                vulkan_device,
                physical_device,
                buffer_size,
                vk::BufferUsageFlags::UNIFORM_BUFFER,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .expect("Failed to create a uniform buffer");
            uniform_buffers[i] = buffer;
            uniform_buffer_memory[i] = buffer_memory;
            mapped_uniform_buffers[i] = unsafe {
                vulkan_device
                    .map_memory(buffer_memory, 0, buffer_size, vk::MemoryMapFlags::empty())
                    .expect("Failed to map uniform buffer memory")
            } as *mut UniformBufferObject;
        }
        (uniform_buffers, uniform_buffer_memory, mapped_uniform_buffers)
    }
    fn create_descriptor_pool(vulkan_device: &ash::Device) -> vk::DescriptorPool {
        let (max_sets, pool_sizes) = descriptor_pool_requirements();
        let descriptor_pool_create_info = vk::DescriptorPoolCreateInfo::default()
            .pool_sizes(&pool_sizes)
            .max_sets(max_sets)
            .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET); //允许单独释放描述符集，如果没有此标志，则必须一起释放所有描述符集
        unsafe {
            vulkan_device
                .create_descriptor_pool(&descriptor_pool_create_info, None)
                .expect("Failed to create a descriptor pool")
        }
    }
    fn create_descriptor_sets(
        descriptor_set_layouts: &[vk::DescriptorSetLayout],
        descriptor_pool: &vk::DescriptorPool,
        vulkan_device: &ash::Device,
        uniform_buffers: &[vk::Buffer; MAX_FRAMES_IN_FLIGHT],
    ) -> [Box<[vk::DescriptorSet]>; MAX_FRAMES_IN_FLIGHT] {
        let alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(*descriptor_pool)
            .set_layouts(descriptor_set_layouts); //根据layouts的数量分配描述符集
        let descriptor_sets: [Box<[vk::DescriptorSet]>; MAX_FRAMES_IN_FLIGHT] = std::array::from_fn(|_| unsafe {
            vulkan_device
                .allocate_descriptor_sets(&alloc_info)
                .expect("Failed to allocate descriptor sets")
                .into_boxed_slice()
        });
        let buffer_infos: [vk::DescriptorBufferInfo; MAX_FRAMES_IN_FLIGHT] = std::array::from_fn(|frame| {
            vk::DescriptorBufferInfo::default()
                .buffer(uniform_buffers[frame])
                .offset(0)
                .range(std::mem::size_of::<UniformBufferObject>() as vk::DeviceSize)
        });

        let descriptor_writes = descriptor_sets
            .iter()
            .zip(buffer_infos.iter())
            .flat_map(|(sets, info)| {
                sets.iter().map(move |&set| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                        .buffer_info(std::slice::from_ref(info))
                })
            })
            .collect::<Vec<_>>();
        unsafe {
            vulkan_device.update_descriptor_sets(&descriptor_writes, &[]);
        }

        descriptor_sets
    }
    fn prepare_texture_staging_buffer(&self, image_path: &str) {
        let image = image::open(image_path).unwrap_or_default();
        //大于f16的格式会被缩限到f16
        let (_image_format, rgba8_pixels, rgba16f_pixels) = match image {
            DynamicImage::ImageRgb16(_)
            | DynamicImage::ImageRgba16(_)
            | DynamicImage::ImageRgb32F(_)
            | DynamicImage::ImageRgba32F(_) => (
                vk::Format::R16G16B16A16_SFLOAT,
                vec![],
                Vec::<f16>::from_f32_slice(&image.to_rgba32f().into_raw()),
            ),
            _ => (vk::Format::R8G8B8A8_SRGB, image.to_rgba8().into_raw(), vec![]),
        };
        let (_staging_buffer, _staging_buffer_memory) = self
            .create_buffer(
                (rgba8_pixels.len() * std::mem::size_of::<u8>() + rgba16f_pixels.len() * std::mem::size_of::<f16>())
                    as vk::DeviceSize,
                vk::BufferUsageFlags::TRANSFER_SRC,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .expect("Failed to create a staging buffer");
    }
    fn record_command_buffer(&mut self, image_index: usize) {
        let _span = tracing::info_span!("vulkan record_command_buffer").entered();
        let image = self.swapchain_images[image_index];
        let device = &self.vulkan_device;
        let command_buffer = self.command_buffers[self.frame_index];
        unsafe {
            device
                .begin_command_buffer(command_buffer, &vk::CommandBufferBeginInfo::default())
                .expect("Failed to begin recording the command buffer");
        }

        self.transition_image_layout(
            &image,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::AccessFlags2::NONE,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, //必须和QueueSubmit 的.wait_dst_stage_mask()有交集
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
        );

        const CLEAR_VALUE: vk::ClearValue = vk::ClearValue {
            color: vk::ClearColorValue {
                float32: [0.0, 0.0, 0.0, 1.0],
            },
        };

        let attachment_infos = [vk::RenderingAttachmentInfo::default()
            .image_view(self.swapchain_image_views[image_index])
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(CLEAR_VALUE)];
        let rendering_info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: self.swapchain_extent,
            })
            .layer_count(1)
            .color_attachments(&attachment_infos);
        unsafe {
            device.cmd_begin_rendering(command_buffer, &rendering_info);

            let fragment = if self.render_features.contains(RenderFeatures::ColorSpaceSCRGB) {
                FragmentShader::fragMain
            } else {
                FragmentShader::fragMainSdr
            };
            let color_formats = if self.swapchain_format.format == vk::Format::R16G16B16A16_SFLOAT {
                ColorFormatsId::HDRSwapchain
            } else {
                ColorFormatsId::SDRSwapchain
            };
            let pipeline_key = PipelineKey {
                vertex: VertexShader::vertMain,
                fragment,
                descriptor_set_layouts: PipelineDescriptorSetId::Mesh,
                color_formats,
            };
            self.shader_backend
                .bind_pipeline(command_buffer, pipeline_key, self.frame_index);
            // self.vulkan_device.cmd_bind_pipeline(
            //     self.command_buffers[self.frame_index],
            //     vk::PipelineBindPoint::GRAPHICS,
            //     self.graphics_pipeline,
            // );
            device.cmd_set_viewport_with_count(
                command_buffer,
                &[vk::Viewport::default()
                    .x(0.0)
                    .y(0.0)
                    .width(self.swapchain_extent.width as f32)
                    .height(self.swapchain_extent.height as f32)
                    .min_depth(0.0)
                    .max_depth(1.0)],
            );
            // device.cmd_set_viewport(
            //     command_buffer,
            //     0,
            //     &[vk::Viewport::default()
            //         .x(0.0)
            //         .y(0.0)
            //         .width(self.swapchain_extent.width as f32)
            //         .height(self.swapchain_extent.height as f32)
            //         .min_depth(0.0)
            //         .max_depth(1.0)],
            // );
            device.cmd_set_scissor_with_count(
                command_buffer,
                &[vk::Rect2D::default()
                    .offset(vk::Offset2D { x: 0, y: 0 })
                    .extent(self.swapchain_extent)],
            );
            device.cmd_set_primitive_topology(command_buffer, vk::PrimitiveTopology::TRIANGLE_LIST); // 每3个顶点组成三角形，不复用
            device.cmd_set_primitive_restart_enable(command_buffer, false); //复用顶点的格式需要这个
            device.cmd_set_rasterizer_discard_enable(command_buffer, false); //如果启用，所有的图元都会被丢弃，光栅化阶段会被跳过.
            device.cmd_set_cull_mode(command_buffer, vk::CullModeFlags::BACK);
            device.cmd_set_front_face(command_buffer, vk::FrontFace::COUNTER_CLOCKWISE); //逆时针为正面
            // device.cmd_set_depth_bias_enable(command_buffer, false);//深度偏移,解决Z-fighting

            device.cmd_bind_vertex_buffers(command_buffer, 0, &[self.vertex_buffer], &[0]);
            device.cmd_bind_index_buffer(command_buffer, self.index_buffer, 0, vk::IndexType::UINT16);
            device.cmd_bind_descriptor_sets(
                command_buffer,
                vk::PipelineBindPoint::GRAPHICS,
                self.shader_backend.pipeline_layout(PipelineDescriptorSetId::Mesh),
                0,
                &self.descriptor_sets[self.frame_index],
                &[],
            );
            device.cmd_draw_indexed(
                command_buffer, //
                INDICES.len() as u32,
                1,
                0,
                0,
                0,
            );
            device.cmd_end_rendering(command_buffer);
        }
        //再把格式换回去用于呈现
        self.transition_image_layout(
            &image,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::ImageLayout::PRESENT_SRC_KHR,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::PipelineStageFlags2::NONE,
        );
        unsafe {
            device
                .end_command_buffer(command_buffer)
                .expect("Failed to end the command buffer")
        };
    }
    fn update_uniform_buffer(&mut self, frame_index: usize) {
        static ANIMATION_START: std::sync::OnceLock<time::Instant> = std::sync::OnceLock::new();
        let start_time = ANIMATION_START.get_or_init(time::Instant::now);
        let current_time = time::Instant::now();
        let elapsed = current_time.duration_since(*start_time);

        let model = glam::Mat4::from_rotation_z(elapsed.as_secs_f32() * 90f32.to_radians());
        let view = rh::view::look_at_mat4(glam::Vec3::new(1.0, 1.0, 1.0), Vec3::ZERO, Vec3::Y);
        let proj = rh::proj::vulkan::perspective(
            //这里要用vulkan的perspective,和opengl的y轴方向相反
            45f32.to_radians(),
            self.swapchain_extent.width as f32 / self.swapchain_extent.height as f32,
            0.1,
            10.0,
        );
        let mvp = proj * view * model;
        let uniform_buffer_object = UniformBufferObject { model, view, proj, mvp };
        unsafe {
            self.mapped_uniform_buffers[frame_index].copy_from_nonoverlapping(&uniform_buffer_object, 1);
        }
    }
    pub fn acquire_next_image(&mut self) -> Result<usize, vk::Result> {
        let _span = tracing::info_span!("vulkan acquire_next_image").entered();

        unsafe {
            self.vulkan_device
                .wait_for_fences(&[self.in_flight_fences[self.frame_index]], true, u64::MAX)
                .expect("Failed to wait for the frame fence");
        };
        self.shader_backend.release_frame(self.frame_index);
        let acquire_result = unsafe {
            self.swapchain_loader.acquire_next_image2(
                &vk::AcquireNextImageInfoKHR::default()
                    .swapchain(self.swapchain)
                    .timeout(time::Duration::from_millis(20).as_nanos() as u64)
                    .semaphore(self.image_available_semaphores[self.frame_index])
                    .device_mask(1),
            )
        };
        let image_index = match acquire_result {
            Ok((index, false)) => index as usize,
            Ok((index, true)) => {
                info!("acquire_next_image: the swapchain is suboptimal. It will be recreated after presentation.");
                self.swapchain_needs_recreation = true; //不要在这里直接重建
                index as usize
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                info!("acquire_next_image: the swapchain is out of date. Recreating it...");
                self.recreate_swapchain();
                return Err(vk::Result::ERROR_OUT_OF_DATE_KHR);
            }
            Err(e) => return Err(e),
        };
        unsafe {
            self.vulkan_device
                .reset_fences(&[self.in_flight_fences[self.frame_index]])
                .expect("Failed to reset fences");
        };
        Ok(image_index)
    }
    pub fn draw_frame(&mut self, image_index: usize) {
        let _span = tracing::info_span!("vulkan draw_frame").entered();
        self.update_uniform_buffer(self.frame_index);
        let command_buffer = self.command_buffers[self.frame_index];
        let render_finished_semaphore = self.render_finished_semaphores[image_index];
        self.record_command_buffer(image_index);

        //提交
        let wait_semaphore_submit_infos = [vk::SemaphoreSubmitInfo::default()
            .semaphore(self.image_available_semaphores[self.frame_index])
            .stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)];
        let signal_semaphore_submit_infos = [vk::SemaphoreSubmitInfo::default()
            .semaphore(render_finished_semaphore)
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
        let command_buffer_submit_infos = [vk::CommandBufferSubmitInfo::default().command_buffer(command_buffer)];
        let submit_info = vk::SubmitInfo2::default()
            .wait_semaphore_infos(&wait_semaphore_submit_infos)
            .signal_semaphore_infos(&signal_semaphore_submit_infos)
            .command_buffer_infos(&command_buffer_submit_infos);
        unsafe {
            self.vulkan_device
                .queue_submit2(self.queue, &[submit_info], self.in_flight_fences[self.frame_index])
                .expect("Failed to submit the draw command buffer");
        }

        //呈现
        let image_indices = [image_index as u32];
        let present_info = vk::PresentInfoKHR::default()
            .wait_semaphores(std::slice::from_ref(&render_finished_semaphore))
            .swapchains(std::slice::from_ref(&self.swapchain))
            .image_indices(&image_indices);
        // let present_result = unsafe { self.swapchain_loader.queue_present(self.present_queue, &present_info) };
        let present_result = unsafe { self.swapchain_loader.queue_present(self.queue, &present_info) };

        match present_result {
            Ok(false) => {}
            Ok(true) | Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                info!("queue_present: the swapchain is out of date or suboptimal. Recreating it...");
                self.recreate_swapchain();
            }
            Err(e) => panic!("Failed to present the swapchain image: {e:?}"),
        }
        self.frame_index = (self.frame_index + 1) % MAX_FRAMES_IN_FLIGHT;

        if self.swapchain_needs_recreation {
            self.recreate_swapchain();
        }
    }
    fn recreate_swapchain(&mut self) {
        let _span = tracing::info_span!("vulkan recreate_swapchain").entered();
        if !self.should_render() {
            self.swapchain_needs_recreation = true;
            return;
        }
        let swapchain_capabilities = unsafe {
            self.surface_loader
                .get_physical_device_surface_capabilities(self.vulkan_physical_device, self.vulkan_surface)
                .unwrap()
        };
        if swapchain_capabilities.current_extent.width == 0 || swapchain_capabilities.current_extent.height == 0 {
            self.swapchain_needs_recreation = true;
            return;
        }
        unsafe { self.vulkan_device.device_wait_idle().unwrap() };

        let swapchain_format = Self::choose_swapchain_format(
            self.vulkan_physical_device,
            &self.surface_loader,
            &self.vulkan_surface,
            &mut self.render_features,
            &self.window,
        );
        if self.swapchain_format != swapchain_format {
            info!("Swapchain format changed to {swapchain_format:?}");
        }
        self.swapchain_format = swapchain_format;

        let swapchain_extent = Self::get_swapchain_extent(&self.window, &swapchain_capabilities);
        if self.swapchain_extent != swapchain_extent {
            info!("Swapchain extent changed to {swapchain_extent:?}");
        }
        self.swapchain_extent = swapchain_extent;

        let swapchain_present_mode =
            Self::choose_swapchain_present_mode(self.vulkan_physical_device, &self.surface_loader, &self.vulkan_surface);
        if self.swapchain_present_mode != swapchain_present_mode {
            info!("Swapchain present mode changed to {swapchain_present_mode:?}");
        }
        self.swapchain_present_mode = swapchain_present_mode;

        //先把新交换链建出来(传入旧链让驱动复用资源),再销毁旧链
        let old_swapchain = self.swapchain;
        let new_swapchain = Self::create_swapchain(
            &self.vulkan_surface,
            &self.swapchain_loader,
            &swapchain_capabilities,
            &self.swapchain_format,
            &self.swapchain_extent,
            &self.swapchain_present_mode,
            old_swapchain,
        );
        //新链创建后旧链已经 retired,此时销毁它的 image view 和句柄是安全的(前面已 wait_idle)
        for image_view in &self.swapchain_image_views {
            //image view需要手动清理,因为是实现了copy的对象
            unsafe { self.vulkan_device.destroy_image_view(*image_view, None) };
        }
        self.swapchain_image_views.clear();
        unsafe { self.swapchain_loader.destroy_swapchain(old_swapchain, None) };
        self.swapchain = new_swapchain;

        Self::set_hdr_metadata(&self.hdr_metadata_loader, self.swapchain);
        self.swapchain_images = unsafe { self.swapchain_loader.get_swapchain_images(self.swapchain).unwrap() };
        self.swapchain_image_views =
            Self::create_swapchain_image_views(&self.vulkan_device, &self.swapchain_format, &self.swapchain_images);
        //render_finished_semaphores是跟交换链图像的数量走的,更改显示器可能会fifo<-> mailbox,交换链图像数量会2<->3
        //present_complete_semaphores和in_flight_fences是跟并行帧的数量走的
        for render_finished_semaphore in &self.render_finished_semaphores {
            unsafe { self.vulkan_device.destroy_semaphore(*render_finished_semaphore, None) };
        }
        self.render_finished_semaphores.clear();
        let semaphore_info = vk::SemaphoreCreateInfo::default();
        for _ in 0..self.swapchain_images.len() {
            let render_finished_semaphore = unsafe {
                self.vulkan_device
                    .create_semaphore(&semaphore_info, None)
                    .expect("Failed to create a render-finished semaphore")
            };
            self.render_finished_semaphores.push(render_finished_semaphore);
        }
        self.swapchain_needs_recreation = false;
    }
    pub fn handle_window_move(&mut self) {
        static LAST_DISPLAY_ID: AtomicI64 = AtomicI64::new(-1); //display_id是u32,所以i32不够
        let display = match self.window.get_display() {
            Ok(display) => display,
            Err(_) => return,
        };
        let display_id = display.to_ll();
        let old_display_id = LAST_DISPLAY_ID.swap(display_id.0 as i64, Ordering::SeqCst);
        if old_display_id != display_id.0 as i64 && old_display_id != -1 {
            info!("Window moved to a new display: {display_id:?}");
            self.swapchain_needs_recreation = true;
        }
    }
    pub fn request_swapchain_recreation(&mut self) {
        self.swapchain_needs_recreation = true;
    }
    pub fn render_features(&self) -> &RenderFeatures {
        &self.render_features
    }
    pub fn should_render(&self) -> bool {
        let flags = sdl3::video::WindowFlags::from(self.window.window_flags());
        if flags.intersects(
            sdl3::video::WindowFlags::MINIMIZED //SDL 的 Wayland 后端注释明确写了不处理 xdg-shell 的 minimize 事件
            | sdl3::video::WindowFlags::OCCLUDED,
        ) {
            return false;
        }
        let (width, height) = self.window.size_in_pixels();
        width > 0 && height > 0
    }
}
impl Drop for BakaRender {
    fn drop(&mut self) {
        let _span = tracing::info_span!("destroy vulkan resources").entered();
        unsafe {
            let _ = self.vulkan_device.device_wait_idle();

            //同步对象
            for fence in &self.in_flight_fences {
                self.vulkan_device.destroy_fence(*fence, None);
            }
            for semaphore in &self.image_available_semaphores {
                self.vulkan_device.destroy_semaphore(*semaphore, None);
            }
            for semaphore in &self.render_finished_semaphores {
                self.vulkan_device.destroy_semaphore(*semaphore, None);
            }

            //descriptor set是从池里分配的,销毁池会一并释放它们,
            //所以必须在销毁descriptor set layout之前
            self.vulkan_device.destroy_descriptor_pool(self.descriptor_pool, None);

            //管线、pipeline layout、descriptor set layout、shader module、管线缓存
            self.shader_backend.destroy();

            //缓冲区:映射过的内存要先解除映射才能释放
            for i in 0..MAX_FRAMES_IN_FLIGHT {
                self.vulkan_device.unmap_memory(self.uniform_buffer_memory[i]);
                self.vulkan_device.destroy_buffer(self.uniform_buffers[i], None);
                self.vulkan_device.free_memory(self.uniform_buffer_memory[i], None);
            }
            self.vulkan_device.destroy_buffer(self.vertex_buffer, None);
            self.vulkan_device.free_memory(self.vertex_buffer_memory, None);
            self.vulkan_device.destroy_buffer(self.index_buffer, None);
            self.vulkan_device.free_memory(self.index_buffer_memory, None);

            //命令池会一并释放从它分配的命令缓冲区
            self.vulkan_device.destroy_command_pool(self.command_pool, None);

            //交换链图像由交换链自身持有,只有image view需要手动销毁
            for image_view in self.swapchain_image_views.drain(..) {
                self.vulkan_device.destroy_image_view(image_view, None);
            }
            self.swapchain_loader.destroy_swapchain(self.swapchain, None);

            //surface必须在窗口销毁之前销毁
            self.surface_loader.destroy_surface(self.vulkan_surface, None);
            self.vulkan_device.destroy_device(None);
            self.vulkan_instance.destroy_instance(None);
        }
    }
}
