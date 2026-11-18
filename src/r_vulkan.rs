use ash::vk;
use bitflags::bitflags;
use glam::{Mat4, Vec2, Vec3, camera::rh};
use half::{f16, vec::HalfFloatVecExt};
use image::DynamicImage;
use sdl3::VideoSubsystem;
use std::{ffi::CString, mem::offset_of, time};
use tracing::info;

const VK_API_VERSION: u32 = vk::API_VERSION_1_3;
const MAX_FRAMES_IN_FLIGHT: usize = 2;
const PIPELINE_CACHE_PATH: &str = "pipeline.cache";
bitflags! {
    #[derive(Debug)]
    pub struct RenderFeatures: u64 {
        const ColorSpace            = 1<<0;
        const HDRMetadata           = 1<<1;
        const ColorSpaceSCRGB       = 1<<2;
    }
}
pub struct Vertex {
    pub pos: Vec2,
    pub color: Vec3,
}
impl Vertex {
    pub fn get_binding_description() -> vk::VertexInputBindingDescription {
        vk::VertexInputBindingDescription::default()
            .binding(0)
            .stride(std::mem::size_of::<Vertex>() as u32)
            .input_rate(vk::VertexInputRate::VERTEX)
    }
    pub fn get_attribute_descriptions() -> [vk::VertexInputAttributeDescription; 2] {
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
const VERTEXS: [Vertex; 4] = [
    Vertex {
        pos: Vec2::new(-0.5, -0.5),
        color: Vec3::new(10.0, 0.0, 0.0),
    },
    Vertex {
        pos: Vec2::new(0.5, -0.5),
        color: Vec3::new(0.0, 10.0, 0.0),
    },
    Vertex {
        pos: Vec2::new(0.5, 0.5),
        color: Vec3::new(0.0, 0.0, 10.0),
    },
    Vertex {
        pos: Vec2::new(-0.5, 0.5),
        color: Vec3::new(10.0, 0.0, 10.0),
    },
];
const INDICES: [u16; 6] = [
    0, 1, 2, //
    2, 3, 0,
];
#[repr(C)] //rust结构体不保证顺序
struct UniformBufferObject {
    _model: Mat4,
    _view: Mat4,
    _proj: Mat4,
    _mvp: Mat4,
}
pub struct BakaRender<'a> {
    window: &'a sdl3::video::Window,
    pub render_features: RenderFeatures,
    frame_index: usize, //并行帧的index,不是交换链图像
    pub framebuffer_resized: bool,
    _vulkan_entry: ash::Entry, //https://docs.rs/ash/latest/ash/struct.Entry.html#safety 这个变量必须保活
    vulkan_instance: ash::Instance,
    vulkan_physical_device: ash::vk::PhysicalDevice,
    surface_loader: ash::khr::surface::Instance,
    vulkan_surface: ash::vk::SurfaceKHR,
    queue_family_index: u32,
    vulkan_device: ash::Device,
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
    // descriptor_set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipeline_cache: vk::PipelineCache,
    graphics_pipeline: vk::Pipeline,
    // command_pool: vk::CommandPool,
    vertex_buffer: vk::Buffer,
    // vertex_buffer_memory: vk::DeviceMemory,
    index_buffer: vk::Buffer,
    // index_buffer_memory: vk::DeviceMemory,
    // uniform_buffers: Vec<vk::Buffer>,
    // uniform_buffers_memory: Vec<vk::DeviceMemory>,
    uniform_buffers_mapped: Vec<*mut UniformBufferObject>, //保留mapped不需要每一帧都map
    command_buffers: Vec<vk::CommandBuffer>,
    // descriptor_pool: vk::DescriptorPool,
    descriptor_sets: Vec<vk::DescriptorSet>,

    present_complete_semaphores: Vec<vk::Semaphore>,
    render_finished_semaphores: Vec<vk::Semaphore>,
    in_flight_fences: Vec<vk::Fence>,
}
impl<'a> BakaRender<'a> {
    fn has_extension(extensions: &[vk::ExtensionProperties], name: &std::ffi::CStr) -> bool {
        extensions.iter().any(|ext| {
            let ext_name = unsafe { std::ffi::CStr::from_ptr(ext.extension_name.as_ptr()) };
            ext_name == name
        })
    }
    pub fn new(video_subsystem: &VideoSubsystem) -> Self {
        let _span = tracing::info_span!("render init").entered();
        let window = Box::leak(Box::new(
            video_subsystem
                .window("baka_render", 800, 600)
                .position_centered()
                .resizable()
                .vulkan()
                .build()
                .unwrap(),
        ));
        //窗口创建成功后，panic 钩子才能拿到它作为弹窗的父窗口
        crate::WINDOW.set(window as *const sdl3::video::Window as usize).unwrap();
        //禁用屏幕保护程序
        video_subsystem.disable_screen_saver().unwrap();
        let displays = video_subsystem.displays().expect("Failed to get displays");
        info!("Number of displays: {}", displays.len());
        //TODO 多显示器
        let display = displays.first().unwrap();
        let display_name = display.get_name().unwrap_or("Unknown Display".to_string());
        info!("Primary display: {}", display_name);
        let _display_mode = display.get_mode().unwrap(); //获取当前显示模式
        let _display_modes = display.get_fullscreen_modes().unwrap();
        //

        let mut render_features = RenderFeatures::empty();
        let _vulkan_entry = unsafe { ash::Entry::load().unwrap() };
        let vulkan_instance = Self::create_vulkan_instance(window, &_vulkan_entry, &mut render_features);
        let surface_loader = ash::khr::surface::Instance::new(&_vulkan_entry, &vulkan_instance);
        let vulkan_surface = Self::create_surface(window, &vulkan_instance);

        let (vulkan_physical_device, queue_family_index) =
            Self::pick_physical_device(&vulkan_instance, &surface_loader, &vulkan_surface);

        let vulkan_device = Self::create_logical_device(
            &vulkan_instance,
            vulkan_physical_device,
            queue_family_index,
            &mut render_features,
        );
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
        let swapchain_format =
            Self::choose_swapchain_formats(vulkan_physical_device, &surface_loader, &vulkan_surface, &mut render_features);
        info!("swapchain format: {swapchain_format:?}");
        let swapchain_extent = Self::get_swapchain_extent(window, &swapchain_capabilities);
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
        );
        Self::set_hdr_metadata(&hdr_metadata_loader, swapchain);
        let swapchain_images = unsafe {
            swapchain_loader
                .get_swapchain_images(swapchain)
                .expect("Failed to get swapchain images")
        };
        let swapchain_image_views = Self::create_swapchain_image_views(&vulkan_device, &swapchain_format, &swapchain_images);
        let descriptor_set_layout = Self::create_descriptor_set_layout(&vulkan_device);
        let pipeline_layout = unsafe {
            vulkan_device
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default().set_layouts(&[descriptor_set_layout]),
                    None,
                )
                .expect("Failed to create pipeline layout")
        };
        let pipeline_cache = unsafe {
            vulkan_device
                .create_pipeline_cache(
                    &vk::PipelineCacheCreateInfo::default().initial_data(&std::fs::read(PIPELINE_CACHE_PATH).unwrap_or_default()),
                    None,
                )
                .expect("Failed to create pipeline cache")
        };

        let graphics_pipeline = Self::create_graphics_pipeline(
            &vulkan_device,
            swapchain_extent,
            &swapchain_format,
            &pipeline_layout,
            &pipeline_cache,
        );
        let command_pool = unsafe {
            vulkan_device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(queue_family_index)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), //允许单独重新记录命令缓冲区，如果没有此标志，则必须一起重置所有命令缓冲区
                    None,
                )
                .expect("Failed to create command pool")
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
        let (uniform_buffers, uniform_buffers_memory, uniform_buffers_mapped) =
            Self::create_uniform_buffers(&vulkan_instance, &vulkan_device, vulkan_physical_device);
        let descriptor_pool = Self::create_descriptor_pool(&vulkan_device);
        let descriptor_sets =
            Self::create_descriptor_sets(&descriptor_set_layout, &descriptor_pool, &vulkan_device, &uniform_buffers);
        let command_buffers = unsafe {
            vulkan_device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(command_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(MAX_FRAMES_IN_FLIGHT as u32),
                )
                .expect("Failed to allocate Vulkan Command Buffer")
        };
        let (present_complete_semaphores, render_finished_semaphores, in_flight_fences) =
            Self::create_sync_objects(swapchain_images.len(), &vulkan_device);

        BakaRender {
            window,
            render_features,
            frame_index: 0,
            framebuffer_resized: false,
            _vulkan_entry,
            vulkan_instance,
            vulkan_physical_device,
            surface_loader,
            vulkan_surface,
            queue_family_index,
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
            pipeline_layout,
            pipeline_cache,
            graphics_pipeline,
            // command_pool,
            vertex_buffer,
            // vertex_buffer_memory,
            index_buffer,
            // index_buffer_memory,
            // uniform_buffers,
            // uniform_buffers_memory,
            uniform_buffers_mapped,
            // descriptor_pool,
            descriptor_sets,
            command_buffers,
            present_complete_semaphores,
            render_finished_semaphores,
            in_flight_fences,
        }
    }
    pub fn wait_idle(&self) {
        unsafe {
            self.vulkan_device.device_wait_idle().expect("Failed to wait device idle");
        }
    }
    fn create_vulkan_instance(
        window: &sdl3::video::Window,
        vulkan_entry: &ash::Entry,
        render_features: &mut RenderFeatures,
    ) -> ash::Instance {
        let _span = tracing::info_span!("instance create").entered();
        let mut layers: Vec<&str> = Vec::new();
        if cfg!(debug_assertions) {
            //只在debug模式下启用验证层
            layers.push("VK_LAYER_KHRONOS_validation");
        }
        //InstanceCreateInfo需要*const *const i8,这里必须创建两个vec保证变量存活
        let c_layers: Vec<CString> = layers.iter().map(|s| CString::new(*s).unwrap()).collect();
        let ptr_layers: Vec<*const i8> = c_layers.iter().map(|s| s.as_ptr()).collect();

        let available_extensions = unsafe { vulkan_entry.enumerate_instance_extension_properties(None).unwrap() };

        //SDL 需要的扩展是硬要求
        let sdl_extensions = window.vulkan_instance_extensions().unwrap();
        let mut c_extensions: Vec<CString> = Vec::with_capacity(sdl_extensions.len() + 1);
        for extension in &sdl_extensions {
            let c_extension = CString::new(extension.clone()).unwrap();
            if !Self::has_extension(&available_extensions, c_extension.as_c_str()) {
                panic!("SDL required Vulkan extension {} not found", c_extension.to_str().unwrap());
            }
            c_extensions.push(c_extension);
        }

        if Self::has_extension(&available_extensions, vk::EXT_SWAPCHAIN_COLORSPACE_NAME) {
            c_extensions.push(vk::EXT_SWAPCHAIN_COLORSPACE_NAME.into());
            render_features.insert(RenderFeatures::ColorSpace);
            info!("VK_EXT_swapchain_colorspace supported");
        }

        let ptr_extensions: Vec<*const i8> = c_extensions.iter().map(|s| s.as_ptr()).collect();
        let app_info = vk::ApplicationInfo::default().api_version(VK_API_VERSION);
        let instance_create_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_layer_names(&ptr_layers)
            .enabled_extension_names(&ptr_extensions);
        info!("layers: {:?}", layers);
        info!("extensions: {:?}", c_extensions);
        unsafe {
            vulkan_entry
                .create_instance(&instance_create_info, None)
                .expect("failed to create vulkan instance")
        }
    }
    fn pick_physical_device(
        vulkan_instance: &ash::Instance,
        surface_loader: &ash::khr::surface::Instance,
        surface: &vk::SurfaceKHR,
    ) -> (vk::PhysicalDevice, u32) {
        let _span = tracing::info_span!("pick physical device").entered();
        let mut physical_devices = unsafe {
            vulkan_instance
                .enumerate_physical_devices()
                .expect("failed to enumerate physical devices")
        };
        if physical_devices.is_empty() {
            panic!("failed to find GPUs with Vulkan support!");
        }
        let mut properties = vk::PhysicalDeviceProperties2::default();
        physical_devices.sort_by_key(|e| {
            unsafe { vulkan_instance.get_physical_device_properties2(*e, &mut properties) };
            std::cmp::Reverse(properties.properties.device_type == vk::PhysicalDeviceType::DISCRETE_GPU)
        }); //优先选择独立显卡
        let (physical_device, queue_family_indices) = physical_devices
            .iter()
            .find_map(|device| {
                let mut properties = vk::PhysicalDeviceProperties2::default();
                unsafe { vulkan_instance.get_physical_device_properties2(*device, &mut properties) };
                let api_version = properties.properties.api_version;
                if api_version < VK_API_VERSION {
                    info!(
                        "Physical device {} API version {}.{}.{} is too low; Vulkan 1.3 or higher is required",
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
                for extension in &[vk::KHR_SWAPCHAIN_NAME] {
                    if !Self::has_extension(&available_extensions, extension) {
                        return None;
                    }
                }
                let queue_family_index =
                    if let Ok(index) = Self::find_queue_family_index(&vulkan_instance, *device, &surface_loader, surface) {
                        index
                    } else {
                        return None;
                    };
                {
                    //支持的扩展
                    let mut supported11 = vk::PhysicalDeviceVulkan11Features::default()
                    // .shader_draw_parameters(true)
                    ;
                    let mut supported12 = vk::PhysicalDeviceVulkan12Features::default();
                    let mut supported13 = vk::PhysicalDeviceVulkan13Features::default()
                        .dynamic_rendering(true)
                        .synchronization2(true);
                    let mut supported_dynamic_state =
                        vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT::default().extended_dynamic_state(true);

                    let mut supported2 = vk::PhysicalDeviceFeatures2::default()
                        .push_next(&mut supported11)
                        .push_next(&mut supported12)
                        .push_next(&mut supported13)
                        .push_next(&mut supported_dynamic_state);
                    unsafe {
                        vulkan_instance.get_physical_device_features2(*device, &mut supported2);
                    }
                    // if supported11.shader_draw_parameters != vk::TRUE{
                    //     panic!("Shader draw parameters not supported by the physical device");
                    // }
                    if supported13.dynamic_rendering != vk::TRUE {
                        return None;
                    }
                    if supported13.synchronization2 != vk::TRUE {
                        return None;
                    }
                    if supported_dynamic_state.extended_dynamic_state != vk::TRUE {
                        return None;
                    }
                }
                Some((*device, queue_family_index))
            })
            .expect("failed to find a suitable GPU!");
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
        (physical_device, queue_family_indices)
    }
    fn create_surface(window: &sdl3::video::Window, instance: &ash::Instance) -> vk::SurfaceKHR {
        let _span = tracing::info_span!("create surface").entered();
        unsafe {
            window
                .vulkan_create_surface(instance.handle())
                .expect("Failed to create Vulkan surface")
        }
    }
    fn find_queue_family_index(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        surface_loader: &ash::khr::surface::Instance,
        surface: &vk::SurfaceKHR,
    ) -> Result<u32, &'static str> {
        let _span = tracing::info_span!("find queue families").entered();
        let mut queue_index = None;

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
                queue_index = Some(i as u32);
            }

            if queue_index.is_some() {
                break;
            }
        }
        queue_index.ok_or("Failed to find a suitable queue family index")
    }
    fn create_logical_device(
        vulkan_instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        queue_family_index: u32,
        render_features: &mut RenderFeatures,
    ) -> ash::Device {
        let _span = tracing::info_span!("create logical device").entered();

        let device_extensions = unsafe {
            vulkan_instance
                .enumerate_device_extension_properties(physical_device)
                .unwrap()
        };
        let mut extensions = Vec::new();
        if Self::has_extension(&device_extensions, vk::KHR_SWAPCHAIN_NAME) {
            extensions.push(vk::KHR_SWAPCHAIN_NAME);
        } else {
            panic!("Required extension VK_KHR_swapchain is not supported");
        }
        //VK_EXT_hdr_metadata 是设备扩展;scRGB 原则上不需要,但是不给元数据合成器会限制最大亮度到80nits
        let hdr_metadata_supported = Self::has_extension(&device_extensions, vk::EXT_HDR_METADATA_NAME);
        if hdr_metadata_supported {
            extensions.push(vk::EXT_HDR_METADATA_NAME);
            render_features.insert(RenderFeatures::HDRMetadata);
        }

        let extension_ptrs: Vec<*const i8> = extensions.iter().map(|s| s.as_ptr()).collect();
        let priorities = [1.0f32];
        let queue_create_infos = vec![
            vk::DeviceQueueCreateInfo::default()
                .queue_family_index(queue_family_index)
                .queue_priorities(&priorities),
        ];

        let mut features11 = vk::PhysicalDeviceVulkan11Features::default()
        // .shader_draw_parameters(true)
        ;
        let mut features12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut features13 = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(true)
            .synchronization2(true);
        let mut features_dynamic_state =
            vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT::default().extended_dynamic_state(true);

        let mut features2 = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut features11)
            .push_next(&mut features12)
            .push_next(&mut features13)
            .push_next(&mut features_dynamic_state);

        let device_create_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_create_infos)
            .enabled_extension_names(&extension_ptrs)
            .push_next(&mut features2);
        unsafe {
            vulkan_instance
                .create_device(physical_device, &device_create_info, None)
                .expect("Failed to create logical device")
        }
    }
    fn choose_swapchain_formats(
        physical_device: vk::PhysicalDevice,
        surface_loader: &ash::khr::surface::Instance,
        surface: &vk::SurfaceKHR,
        render_features: &mut RenderFeatures,
    ) -> vk::SurfaceFormatKHR {
        let _span = tracing::info_span!("get swapchain formats").entered();
        let formats = unsafe {
            surface_loader
                .get_physical_device_surface_formats(physical_device, *surface)
                .unwrap()
        };
        //EXTENDED_SRGB_LINEAR 依赖 VK_EXT_swapchain_colorspace,未启用时不去查询
        if render_features.contains(RenderFeatures::ColorSpace) {
            let swapchain_format = formats.iter().find(|f| {
                f.format == vk::Format::R16G16B16A16_SFLOAT && f.color_space == vk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT
            });
            if swapchain_format.is_some() {
                render_features.insert(RenderFeatures::ColorSpaceSCRGB);
                return *swapchain_format.unwrap();
            }
        }
        let swapchain_format = formats.iter().find(|f| {
            //这是非线性的格式,因为人眼对颜色的感知是非线性的
            f.format == vk::Format::B8G8R8A8_SRGB && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
        });
        if swapchain_format.is_some() {
            return *swapchain_format.unwrap();
        }
        panic!("Required swapchain format is not supported");
    }
    fn get_swapchain_extent(window: &sdl3::video::Window, swapchain_capabilities: &vk::SurfaceCapabilitiesKHR) -> vk::Extent2D {
        let _span = tracing::info_span!("get swapchain extent").entered();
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
        let _span = tracing::info_span!("choose swapchain present mode").entered();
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
    ) -> vk::SwapchainKHR {
        let _span = tracing::info_span!("create swapchain").entered();
        let image_count;
        let prefer_image_count = if swapchain_present_mode == &vk::PresentModeKHR::MAILBOX {
            3
        } else {
            2
        };
        if swapchain_capabilities.max_image_count > 0 {
            image_count =
                prefer_image_count.clamp(swapchain_capabilities.min_image_count, swapchain_capabilities.max_image_count);
        } else {
            image_count = prefer_image_count.max(swapchain_capabilities.min_image_count);
        }
        let image_sharing_mode = vk::SharingMode::EXCLUSIVE;
        let queue_family_indices = vec![]; //EXCLUSIVE模式这里传入空列表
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
            .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE) //窗口不透明,需要透明改成别的
            .present_mode(*swapchain_present_mode)
            .clipped(true); //裁剪掉,不渲染看不见的区域
        unsafe {
            swapchain_loader
                .create_swapchain(&swapchain_create_info, None)
                .expect("Failed to create swapchain")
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
                        .expect("Failed to create swapchain image view")
                }
            })
            .collect();
        swapchain_image_views
    }
    fn create_descriptor_set_layout(vulkan_device: &ash::Device) -> vk::DescriptorSetLayout {
        let ubo_layout_binding = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::VERTEX)]; //绑定在顶点着色器阶段
        let layout_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&ubo_layout_binding);
        unsafe {
            vulkan_device
                .create_descriptor_set_layout(&layout_info, None)
                .expect("Failed to create descriptor set layout")
        }
    }
    fn create_graphics_pipeline(
        vulkan_device: &ash::Device,
        swapchain_extent: vk::Extent2D,
        swapchain_format: &vk::SurfaceFormatKHR,
        pipeline_layout: &vk::PipelineLayout,
        pipeline_cache: &vk::PipelineCache,
    ) -> vk::Pipeline {
        let _span = tracing::info_span!("create_graphics_pipeline").entered();
        let shader_module = unsafe {
            vulkan_device
                .create_shader_module(
                    &vk::ShaderModuleCreateInfo::default().code(bytemuck::cast_slice(
                        &std::fs::read("shaders/shader.spv").expect("Failed to read shader file"),
                    )),
                    None,
                )
                .unwrap()
        };
        let vert_shader_stage_info = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(shader_module)
            .name(c"vertMain");
        let frag_shader_stage_info = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(shader_module)
            .name(c"fragMain");
        let shader_stages = [vert_shader_stage_info, frag_shader_stage_info];

        // 更改视口和裁切不需要重建管线(调整窗口大小)
        let dynamic_state_info = vk::PipelineDynamicStateCreateInfo::default()
            .dynamic_states(&[vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR]);

        let binding_descriptions = [Vertex::get_binding_description()];
        let attribute_descriptions = Vertex::get_attribute_descriptions();
        let vertex_input_info = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&binding_descriptions)
            .vertex_attribute_descriptions(&attribute_descriptions);

        let input_assembly_info = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST) // 每3个顶点组成三角形，不复用
            .primitive_restart_enable(false); //复用顶点的格式需要这个

        let viewport = vk::Viewport::default()
            .x(0.0)
            .y(0.0)
            .width(swapchain_extent.width as f32)
            .height(swapchain_extent.height as f32)
            .min_depth(0.0)
            .max_depth(1.0);
        let scissor = vk::Rect2D::default()
            .offset(vk::Offset2D { x: 0, y: 0 })
            .extent(swapchain_extent);
        let viewports = [viewport];
        let scissors = [scissor];
        let viewport_state_info = vk::PipelineViewportStateCreateInfo::default()
            .viewports(&viewports)
            .scissors(&scissors);

        //光栅化
        let rasterizer_info = vk::PipelineRasterizationStateCreateInfo::default()
            .depth_clamp_enable(false) //如果启用，超出近平面和远平面的部分会被夹紧到近平面和远平面上，而不是被丢弃。
            .rasterizer_discard_enable(false) //如果启用，所有的图元都会被丢弃，光栅化阶段会被跳过。
            .polygon_mode(vk::PolygonMode::FILL) //填充三角形
            .line_width(1.0)
            .cull_mode(vk::CullModeFlags::BACK) //剔除背面
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
            .depth_bias_enable(false); //深度偏移,解决Z-fighting

        //TODO 多重采样
        let multisampling_info = vk::PipelineMultisampleStateCreateInfo::default()
            .sample_shading_enable(false)
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);

        //颜色混合
        let color_blend_attachment = vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(
                vk::ColorComponentFlags::R | vk::ColorComponentFlags::G | vk::ColorComponentFlags::B | vk::ColorComponentFlags::A,
            )
            .blend_enable(false);
        let color_blend_attachments = [color_blend_attachment];
        let color_blend_info = vk::PipelineColorBlendStateCreateInfo::default()
            .logic_op_enable(false) //如果启用，使用逻辑位运算而不是混合
            .attachments(&color_blend_attachments);

        //动态渲染
        let mut pipeline_rendering_create_info =
            vk::PipelineRenderingCreateInfo::default().color_attachment_formats(std::slice::from_ref(&swapchain_format.format));

        let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&shader_stages)
            .vertex_input_state(&vertex_input_info)
            .input_assembly_state(&input_assembly_info)
            .viewport_state(&viewport_state_info)
            .rasterization_state(&rasterizer_info)
            .multisample_state(&multisampling_info)
            .color_blend_state(&color_blend_info)
            .dynamic_state(&dynamic_state_info)
            .layout(*pipeline_layout)
            .push_next(&mut pipeline_rendering_create_info);
        info!("Creating graphics pipeline");
        unsafe {
            vulkan_device
                .create_graphics_pipelines(*pipeline_cache, &[pipeline_info], None)
                .expect("Failed to create graphics pipeline")[0]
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
    fn create_sync_objects(
        swapchain_images_len: usize,
        device: &ash::Device,
    ) -> (Vec<vk::Semaphore>, Vec<vk::Semaphore>, Vec<vk::Fence>) {
        let mut present_complete_semaphores = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        let mut render_finished_semaphores = Vec::with_capacity(swapchain_images_len);
        let mut in_flight_fences = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);

        let semaphore_info = vk::SemaphoreCreateInfo::default();
        let fence_info = vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED); // 初始状态为信号状态
        for _ in 0..MAX_FRAMES_IN_FLIGHT {
            let present_complete_semaphore = unsafe {
                device
                    .create_semaphore(&semaphore_info, None)
                    .expect("Failed to create image-available semaphore")
            };

            let in_flight_fence = unsafe {
                device
                    .create_fence(&fence_info, None)
                    .expect("Failed to create in-flight fence")
            };
            present_complete_semaphores.push(present_complete_semaphore);
            in_flight_fences.push(in_flight_fence);
        }
        for _ in 0..swapchain_images_len {
            let render_finished_semaphore = unsafe {
                device
                    .create_semaphore(&semaphore_info, None)
                    .expect("Failed to create render-finished semaphore")
            };
            render_finished_semaphores.push(render_finished_semaphore);
        }
        (present_complete_semaphores, render_finished_semaphores, in_flight_fences)
    }
    fn find_memory_type(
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
        panic!("Failed to find suitable memory type");
    }
    fn create_buffer(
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
            .memory_type_index(Self::find_memory_type(
                instance,
                physical_device,
                mem_requirements.memory_type_bits,
                properties,
            ));
        let buffer_memory = unsafe { vulkan_device.allocate_memory(&alloc_info, None)? };
        unsafe { vulkan_device.bind_buffer_memory(buffer, buffer_memory, 0)? };
        Ok((buffer, buffer_memory))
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
                .expect("Failed to begin recording command buffer");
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
                .expect("Failed to end recording command buffer");
        }
        let command_buffer_submit_infos = [vk::CommandBufferSubmitInfo::default().command_buffer(command_buffer)];
        let submit_info = vk::SubmitInfo2::default().command_buffer_infos(&command_buffer_submit_infos);
        unsafe {
            vulkan_device
                .queue_submit2(*submit_queue, &[submit_info], vk::Fence::null())
                .expect("Failed to submit copy command buffer");
            vulkan_device
                .queue_wait_idle(*submit_queue)
                .expect("Failed to wait for queue idle");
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
        let buffer_size = (std::mem::size_of::<Vertex>() * VERTEXS.len()) as vk::DeviceSize;
        let (staging_buffer, staging_buffer_memory) = Self::create_buffer(
            instance,
            vulkan_device,
            physical_device,
            buffer_size,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
        .expect("Failed to create staging buffer");
        let data = unsafe {
            vulkan_device
                .map_memory(staging_buffer_memory, 0, buffer_size, vk::MemoryMapFlags::empty())
                .expect("Failed to map staging buffer memory")
        } as *mut Vertex;
        unsafe {
            data.copy_from_nonoverlapping(VERTEXS.as_ptr(), VERTEXS.len());
            vulkan_device.unmap_memory(staging_buffer_memory);
        }
        let (vertex_buffer, vertex_buffer_memory) = Self::create_buffer(
            instance,
            vulkan_device,
            physical_device,
            buffer_size,
            vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )
        .expect("Failed to create vertex buffer");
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
        let (staging_buffer, staging_buffer_memory) = Self::create_buffer(
            instance,
            vulkan_device,
            physical_device,
            buffer_size,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
        .expect("Failed to create staging buffer");
        let data = unsafe {
            vulkan_device
                .map_memory(staging_buffer_memory, 0, buffer_size, vk::MemoryMapFlags::empty())
                .expect("Failed to map staging buffer memory")
        } as *mut u16;
        unsafe {
            data.copy_from_nonoverlapping(INDICES.as_ptr(), INDICES.len());
            vulkan_device.unmap_memory(staging_buffer_memory);
        }
        let (index_buffer, index_buffer_memory) = Self::create_buffer(
            instance,
            vulkan_device,
            physical_device,
            buffer_size,
            vk::BufferUsageFlags::INDEX_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )
        .expect("Failed to create index buffer");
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
    ) -> (Vec<vk::Buffer>, Vec<vk::DeviceMemory>, Vec<*mut UniformBufferObject>) {
        let mut uniform_buffers = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        let mut uniform_buffers_memory = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        let mut uniform_buffers_mapped = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        for _ in 0..MAX_FRAMES_IN_FLIGHT {
            let buffer_size = std::mem::size_of::<UniformBufferObject>() as vk::DeviceSize;
            let (buffer, buffer_memory) = Self::create_buffer(
                instance,
                vulkan_device,
                physical_device,
                buffer_size,
                vk::BufferUsageFlags::UNIFORM_BUFFER,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .expect("Failed to create uniform buffer");
            uniform_buffers.push(buffer);
            uniform_buffers_memory.push(buffer_memory);
            let mapped = unsafe {
                vulkan_device
                    .map_memory(buffer_memory, 0, buffer_size, vk::MemoryMapFlags::empty())
                    .expect("Failed to map uniform buffer memory")
            } as *mut UniformBufferObject;
            uniform_buffers_mapped.push(mapped);
        }
        (uniform_buffers, uniform_buffers_memory, uniform_buffers_mapped)
    }
    fn create_descriptor_pool(vulkan_device: &ash::Device) -> vk::DescriptorPool {
        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::UNIFORM_BUFFER)
            .descriptor_count(MAX_FRAMES_IN_FLIGHT as u32)];
        let descriptor_pool_create_info = vk::DescriptorPoolCreateInfo::default()
            .pool_sizes(&pool_sizes)
            .max_sets(MAX_FRAMES_IN_FLIGHT as u32)
            .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET); //允许单独释放描述符集，如果没有此标志，则必须一起释放所有描述符集
        unsafe {
            vulkan_device
                .create_descriptor_pool(&descriptor_pool_create_info, None)
                .expect("Failed to create descriptor pool")
        }
    }
    fn create_descriptor_sets(
        descriptor_set_layouts: &vk::DescriptorSetLayout,
        descriptor_pool: &vk::DescriptorPool,
        vulkan_device: &ash::Device,
        uniform_buffers: &Vec<vk::Buffer>,
    ) -> Vec<vk::DescriptorSet> {
        let layouts = vec![*descriptor_set_layouts; MAX_FRAMES_IN_FLIGHT];
        let alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(*descriptor_pool)
            .set_layouts(&layouts); //根据layouts的数量分配描述符集
        let descriptor_sets = unsafe {
            vulkan_device
                .allocate_descriptor_sets(&alloc_info)
                .expect("Failed to allocate descriptor sets")
        };
        for i in 0..MAX_FRAMES_IN_FLIGHT {
            let buffer_info = vk::DescriptorBufferInfo::default()
                .buffer(uniform_buffers[i])
                .offset(0)
                .range(std::mem::size_of::<UniformBufferObject>() as vk::DeviceSize);
            let descriptor_write = vk::WriteDescriptorSet::default()
                .dst_set(descriptor_sets[i])
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(std::slice::from_ref(&buffer_info));
            unsafe {
                vulkan_device.update_descriptor_sets(&[descriptor_write], &[]);
            }
        }
        descriptor_sets
    }
    fn create_texture_image(&self, image_path: &str) {
        let image = image::open(image_path).unwrap_or_default();
        //大于f16的格式会被缩限到f16
        let (image_format, u8vec, f16vec) = match image {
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
        let (staging_buffer, staging_buffer_memory) = Self::create_buffer(
            &self.vulkan_instance,
            &self.vulkan_device,
            self.vulkan_physical_device,
            (u8vec.len() * std::mem::size_of::<u8>() + f16vec.len() * std::mem::size_of::<f16>()) as vk::DeviceSize,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
        .expect("Failed to create staging buffer");
    }
    fn record_command_buffer(&self, image_index: usize) {
        let _span = tracing::info_span!("vulkan record_command_buffer").entered();
        let image = self.swapchain_images[image_index];
        unsafe {
            self.vulkan_device
                .begin_command_buffer(self.command_buffers[self.frame_index], &vk::CommandBufferBeginInfo::default())
                .expect("Failed to begin recording command buffer");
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
            self.vulkan_device
                .cmd_begin_rendering(self.command_buffers[self.frame_index], &rendering_info);
            self.vulkan_device.cmd_bind_pipeline(
                self.command_buffers[self.frame_index],
                vk::PipelineBindPoint::GRAPHICS,
                self.graphics_pipeline,
            );
            self.vulkan_device.cmd_set_viewport(
                self.command_buffers[self.frame_index],
                0,
                &[vk::Viewport::default()
                    .x(0.0)
                    .y(0.0)
                    .width(self.swapchain_extent.width as f32)
                    .height(self.swapchain_extent.height as f32)
                    .min_depth(0.0)
                    .max_depth(1.0)],
            );
            self.vulkan_device.cmd_set_scissor(
                self.command_buffers[self.frame_index],
                0,
                &[vk::Rect2D::default()
                    .offset(vk::Offset2D { x: 0, y: 0 })
                    .extent(self.swapchain_extent)],
            );
            self.vulkan_device
                .cmd_bind_vertex_buffers(self.command_buffers[self.frame_index], 0, &[self.vertex_buffer], &[0]);
            self.vulkan_device.cmd_bind_index_buffer(
                self.command_buffers[self.frame_index],
                self.index_buffer,
                0,
                vk::IndexType::UINT16,
            );
            self.vulkan_device.cmd_bind_descriptor_sets(
                self.command_buffers[self.frame_index],
                vk::PipelineBindPoint::GRAPHICS,
                self.pipeline_layout,
                0,
                &[self.descriptor_sets[self.frame_index]],
                &[],
            );
            self.vulkan_device.cmd_draw_indexed(
                self.command_buffers[self.frame_index], //
                INDICES.len() as u32,
                1,
                0,
                0,
                0,
            );
            self.vulkan_device.cmd_end_rendering(self.command_buffers[self.frame_index]);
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
            self.vulkan_device
                .end_command_buffer(self.command_buffers[self.frame_index])
                .expect("Failed to end command buffer")
        };
    }
    fn update_uniform_buffer(&mut self, current_image: usize) {
        static TIME: std::sync::OnceLock<time::Instant> = std::sync::OnceLock::new();
        let start_time = TIME.get_or_init(time::Instant::now);
        let current_time = time::Instant::now();
        let time = current_time.duration_since(*start_time);

        let model = glam::Mat4::from_rotation_z(time.as_secs_f32() * 90f32.to_radians());
        let view = rh::view::look_at_mat4(glam::Vec3::new(1.0, 1.0, 1.0), Vec3::ZERO, Vec3::Y);
        let proj = rh::proj::vulkan::perspective(
            //这里要用vulkan的perspective,和opengl的y轴方向相反
            45f32.to_radians(),
            self.swapchain_extent.width as f32 / self.swapchain_extent.height as f32,
            0.1,
            10.0,
        );
        let mvp = proj * view * model;
        let uniform_buffer_object = UniformBufferObject {
            _model: model,
            _view: view,
            _proj: proj,
            _mvp: mvp,
        };
        unsafe {
            self.uniform_buffers_mapped[current_image].copy_from_nonoverlapping(&uniform_buffer_object, 1);
        }
    }
    pub fn acquire_next_image(&mut self) -> Result<usize, vk::Result> {
        let _span = tracing::info_span!("vulkan acquire_next_image").entered();

        unsafe {
            self.vulkan_device
                .wait_for_fences(&[self.in_flight_fences[self.frame_index]], true, u64::MAX)
                .expect("Failed to wait for draw-frame fence");
        };

        let acquire_next_image = unsafe {
            self.swapchain_loader.acquire_next_image2(
                &vk::AcquireNextImageInfoKHR::default()
                    .swapchain(self.swapchain)
                    .timeout(u64::MAX)
                    .semaphore(self.present_complete_semaphores[self.frame_index])
                    .device_mask(1),
            )
        };
        let image_index = match acquire_next_image {
            Ok((index, false)) => index as usize,
            Ok((index, true)) => {
                info!("acquire_next_image: suboptimal swapchain, recreating...");
                self.framebuffer_resized = true; //不要在这里直接重建
                index as usize
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                info!("acquire_next_image: swapchain out of date, recreating...");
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
            .semaphore(self.present_complete_semaphores[self.frame_index])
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
                .expect("Failed to submit draw command buffer");
        }

        //呈现
        let image_indices = [image_index as u32];
        let present_info = vk::PresentInfoKHR::default()
            .wait_semaphores(std::slice::from_ref(&render_finished_semaphore))
            .swapchains(std::slice::from_ref(&self.swapchain))
            .image_indices(&image_indices);
        // let queue_present = unsafe { self.swapchain_loader.queue_present(self.present_queue, &present_info) };
        let queue_present = unsafe { self.swapchain_loader.queue_present(self.queue, &present_info) };

        match queue_present {
            Ok(false) => {}
            Ok(true) | Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                info!("queue_present: out of date or suboptimal, recreating...");
                self.recreate_swapchain();
            }
            Err(e) => panic!("Failed to present swapchain image: {e:?}"),
        }
        self.frame_index = (self.frame_index + 1) % MAX_FRAMES_IN_FLIGHT;

        if self.framebuffer_resized {
            self.recreate_swapchain();
        }
    }
    pub fn recreate_swapchain(&mut self) {
        let _span = tracing::info_span!("vulkan recreate_swapchain").entered();
        let mut swapchain_capabilities = unsafe {
            self.surface_loader
                .get_physical_device_surface_capabilities(self.vulkan_physical_device, self.vulkan_surface)
                .unwrap()
        };
        //窗口最小化时等待
        while (swapchain_capabilities.current_extent.width == 0) || (swapchain_capabilities.current_extent.height == 0) {
            swapchain_capabilities = unsafe {
                self.surface_loader
                    .get_physical_device_surface_capabilities(self.vulkan_physical_device, self.vulkan_surface)
                    .unwrap()
            };
            unsafe { sdl3::sys::events::SDL_WaitEvent(std::ptr::null_mut()) };
        }
        unsafe { self.vulkan_device.device_wait_idle().unwrap() };
        for image_view in &self.swapchain_image_views {
            //image view需要手动清理,因为是实现了copy的对象
            unsafe { self.vulkan_device.destroy_image_view(*image_view, None) };
        }
        self.swapchain_image_views.clear();
        unsafe { self.swapchain_loader.destroy_swapchain(self.swapchain, None) };

        let swapchain_format = Self::choose_swapchain_formats(
            self.vulkan_physical_device,
            &self.surface_loader,
            &self.vulkan_surface,
            &mut self.render_features,
        );
        if self.swapchain_format != swapchain_format {
            info!("Swapchain format changed to {swapchain_format:?}");
            //TODO 重建管线/或者上VK_EXT_shader_object
        }
        self.swapchain_format = swapchain_format;

        let swapchain_extent = Self::get_swapchain_extent(self.window, &swapchain_capabilities);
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
        self.swapchain = Self::create_swapchain(
            &self.vulkan_surface,
            &self.swapchain_loader,
            &swapchain_capabilities,
            &self.swapchain_format,
            &self.swapchain_extent,
            &self.swapchain_present_mode,
        );
        // Self::set_hdr_metadata(&self.hdr_metadata_loader, self.swapchain);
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
                    .expect("Failed to create render-finished semaphore")
            };
            self.render_finished_semaphores.push(render_finished_semaphore);
        }
        self.framebuffer_resized = false;
    }
}
impl<'a> Drop for BakaRender<'a> {
    fn drop(&mut self) {
        unsafe { self.vulkan_device.device_wait_idle().unwrap() };
        let cache_data = unsafe { self.vulkan_device.get_pipeline_cache_data(self.pipeline_cache).unwrap() };
        std::fs::write(PIPELINE_CACHE_PATH, cache_data).ok();
    }
}
