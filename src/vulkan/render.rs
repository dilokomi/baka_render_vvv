//TODO: 拆成多个文件
use ash::vk;
use bitflags::bitflags;
use glam::{Mat4, Vec2, Vec3, camera::rh};
use half::{f16, vec::HalfFloatVecExt};
use image::DynamicImage;
use std::ffi::c_char;
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};
use std::{ffi::CString, mem::offset_of, time};

use tracing::info;

use crate::vulkan::graphics_shader_backend::{FragmentShader, VertexShader, choose_backend};

use super::graphics_shader_backend::{
    ColorFormatsId, GraphicsShaderBackend, PipelineDescriptorSetId, PipelineKey, descriptor_pool_requirements,
};
use super::swapchain::Swapchain;
use super::{INDICES, VERTICES};
const VK_API_VERSION: u32 = vk::API_VERSION_1_3;
pub(super) const MAX_FRAMES_IN_FLIGHT: usize = 2;

bitflags! {
    #[derive(Debug)]
    pub(super) struct RenderFeatures: u64 {
        const ColorSpace                = 1<<0;
        const HDRMetadata               = 1<<1;
        const ColorSpaceSCRGB           = 1<<2;
        const GraphicsPipelineLibrary   = 1<<3;
        const ShaderObject              = 1<<4;
    }
}
#[repr(C)]
pub(super) struct Vertex {
    pub(super) pos: Vec2,
    pub(super) color: Vec3,
}
impl Vertex {
    pub(super) fn binding_description() -> vk::VertexInputBindingDescription {
        vk::VertexInputBindingDescription::default()
            .binding(0)
            .stride(std::mem::size_of::<Vertex>() as u32)
            .input_rate(vk::VertexInputRate::VERTEX)
    }
    pub(super) fn attribute_descriptions() -> [vk::VertexInputAttributeDescription; 2] {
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

pub(crate) struct BakaRender {
    window: Arc<sdl3::video::Window>,
    render_features: RenderFeatures,
    frame_index: usize,        //并行帧的index,不是交换链图像
    _vulkan_entry: ash::Entry, // 这个变量必须保活 https://docs.rs/ash/latest/ash/struct.Entry.html#safety
    vulkan_instance: ash::Instance,
    vulkan_physical_device: ash::vk::PhysicalDevice,
    surface_loader: ash::khr::surface::Instance,
    vulkan_surface: ash::vk::SurfaceKHR,
    // queue_family_index: u32,
    vulkan_device: Arc<ash::Device>,
    queue: vk::Queue, //可能存在渲染和呈现并不是同一个队列族,但是等遇到了再写适配(
    // present_queue: vk::Queue,
    swapchain: Swapchain,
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
    in_flight_fences: [vk::Fence; MAX_FRAMES_IN_FLIGHT],
}
impl BakaRender {
    fn has_extension(extensions: &[vk::ExtensionProperties], name: &std::ffi::CStr) -> bool {
        extensions.iter().any(|ext| {
            let ext_name = unsafe { std::ffi::CStr::from_ptr(ext.extension_name.as_ptr()) };
            ext_name == name
        })
    }

    pub(crate) fn new(window: Arc<sdl3::video::Window>) -> Self {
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
        let queue = unsafe { vulkan_device.get_device_queue(queue_family_index, 0) };
        // let present_queue = unsafe { vulkan_device.get_device_queue(queue_family_index.present_family, 0) };
        let swapchain = Swapchain::new(
            &vulkan_instance,
            Arc::clone(&vulkan_device),
            vulkan_physical_device,
            &surface_loader,
            vulkan_surface,
            &window,
            &mut render_features,
        );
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
        let (image_available_semaphores, in_flight_fences) = Self::create_frame_sync_objects(&vulkan_device);
        info!("Vulkan initialized successfully with features: {:?}", render_features);
        BakaRender {
            window,
            render_features,
            frame_index: 0,
            _vulkan_entry: vulkan_entry,
            vulkan_instance,
            vulkan_physical_device,
            surface_loader,
            vulkan_surface,
            // queue_family_index,
            vulkan_device,
            queue,
            // present_queue,
            swapchain,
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
            in_flight_fences,
        }
    }
    pub(crate) fn wait_idle(&self) {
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
    fn create_frame_sync_objects(
        device: &ash::Device,
    ) -> ([vk::Semaphore; MAX_FRAMES_IN_FLIGHT], [vk::Fence; MAX_FRAMES_IN_FLIGHT]) {
        let mut image_available_semaphores = [vk::Semaphore::null(); MAX_FRAMES_IN_FLIGHT];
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
        (image_available_semaphores, in_flight_fences)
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
        let image = self.swapchain.images[image_index];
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
            .image_view(self.swapchain.image_views[image_index])
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(CLEAR_VALUE)];
        let rendering_info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: self.swapchain.extent,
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
            let color_formats = if self.swapchain.format.format == vk::Format::R16G16B16A16_SFLOAT {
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
                    .width(self.swapchain.extent.width as f32)
                    .height(self.swapchain.extent.height as f32)
                    .min_depth(0.0)
                    .max_depth(1.0)],
            );
            // device.cmd_set_viewport(
            //     command_buffer,
            //     0,
            //     &[vk::Viewport::default()
            //         .x(0.0)
            //         .y(0.0)
            //         .width(self.swapchain.extent.width as f32)
            //         .height(self.swapchain.extent.height as f32)
            //         .min_depth(0.0)
            //         .max_depth(1.0)],
            // );
            device.cmd_set_scissor_with_count(
                command_buffer,
                &[vk::Rect2D::default()
                    .offset(vk::Offset2D { x: 0, y: 0 })
                    .extent(self.swapchain.extent)],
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
            self.swapchain.extent.width as f32 / self.swapchain.extent.height as f32,
            0.1,
            10.0,
        );
        let mvp = proj * view * model;
        let uniform_buffer_object = UniformBufferObject { model, view, proj, mvp };
        unsafe {
            self.mapped_uniform_buffers[frame_index].copy_from_nonoverlapping(&uniform_buffer_object, 1);
        }
    }
    pub(crate) fn acquire_next_image(&mut self) -> Result<usize, vk::Result> {
        let _span = tracing::info_span!("vulkan acquire_next_image").entered();

        unsafe {
            self.vulkan_device
                .wait_for_fences(&[self.in_flight_fences[self.frame_index]], true, u64::MAX)
                .expect("Failed to wait for the frame fence");
        };
        self.shader_backend.release_frame(self.frame_index);
        let image_index = match self
            .swapchain
            .acquire_next_image(self.image_available_semaphores[self.frame_index])
        {
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.recreate_swapchain();
                return Err(vk::Result::ERROR_OUT_OF_DATE_KHR);
            }
            result => result?,
        };
        unsafe {
            self.vulkan_device
                .reset_fences(&[self.in_flight_fences[self.frame_index]])
                .expect("Failed to reset fences");
        };
        Ok(image_index)
    }
    pub(crate) fn draw_frame(&mut self, image_index: usize) {
        let _span = tracing::info_span!("vulkan draw_frame").entered();
        self.update_uniform_buffer(self.frame_index);
        let command_buffer = self.command_buffers[self.frame_index];
        let render_finished_semaphore = self.swapchain.render_finished_semaphores[image_index];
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

        self.swapchain.present(self.queue, image_index);
        self.frame_index = (self.frame_index + 1) % MAX_FRAMES_IN_FLIGHT;

        if self.swapchain.needs_recreation {
            self.recreate_swapchain();
        }
    }
    fn recreate_swapchain(&mut self) {
        let _span = tracing::info_span!("vulkan recreate_swapchain").entered();
        if !self.should_render() {
            self.swapchain.needs_recreation = true;
            return;
        }
        self.swapchain.recreate(
            self.vulkan_physical_device,
            &self.surface_loader,
            self.vulkan_surface,
            &self.window,
            &mut self.render_features,
        );
    }
    pub(crate) fn handle_window_move(&mut self) {
        static LAST_DISPLAY_ID: AtomicI64 = AtomicI64::new(-1); //display_id是u32,所以i32不够
        let display = match self.window.get_display() {
            Ok(display) => display,
            Err(_) => return,
        };
        let display_id = display.to_ll();
        let old_display_id = LAST_DISPLAY_ID.swap(display_id.0 as i64, Ordering::SeqCst);
        if old_display_id != display_id.0 as i64 && old_display_id != -1 {
            info!("Window moved to a new display: {display_id:?}");
            self.swapchain.needs_recreation = true;
        }
    }
    pub(crate) fn request_swapchain_recreation(&mut self) {
        self.swapchain.needs_recreation = true;
    }
    pub(super) fn render_features(&self) -> &RenderFeatures {
        &self.render_features
    }
    pub(crate) fn should_render(&self) -> bool {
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

            self.swapchain.destroy();

            //surface必须在窗口销毁之前销毁
            self.surface_loader.destroy_surface(self.vulkan_surface, None);
            self.vulkan_device.destroy_device(None);
            self.vulkan_instance.destroy_instance(None);
        }
    }
}
