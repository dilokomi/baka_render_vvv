use ash::vk;
use bitflags::bitflags;
use std::ffi::CString;
use tracing::info;
static VK_API_VERSION: u32 = vk::API_VERSION_1_3;
pub enum VsyncMode {
    Fifo,
    Mailbox, // 三缓冲垂直同步,如果支持gsync会变成低延迟垂直同步,如果不支持会变成双倍帧数垂直同步(?)
    Immediate,
}
bitflags! {
    #[derive(Debug)]
    struct RenderFeatures: u32 {
        const MailboxPresent    = 1<<0;
        const ImmediatePresent  = 1<<1;//移动设备可能不支持
        const Colorspace        = 1<<2;
        const HDRMetadata       = 1<<3;
    }
}
pub struct BakaRender<'a> {
    window: &'a sdl3::video::Window,
    vsync_mode: VsyncMode,
    render_features: RenderFeatures,
    vulkan_entry: ash::Entry,
    vulkan_instance: ash::Instance,
    vulkan_physical_device: ash::vk::PhysicalDevice,
    vulkan_surface: ash::vk::SurfaceKHR,
    vulkan_device: ash::Device,
}
impl<'a> BakaRender<'a> {
    fn is_extension_exists(extensions: &[vk::ExtensionProperties], name: &std::ffi::CStr) -> bool {
        extensions.iter().any(|ext| {
            let ext_name = unsafe { std::ffi::CStr::from_ptr(ext.extension_name.as_ptr()) };
            ext_name == name
        })
    }
    pub fn new(window: &'a sdl3::video::Window, vsync_mode: VsyncMode) -> Self {
        let _span = tracing::info_span!("vulkan init").entered();
        let mut render_features = RenderFeatures::empty();
        let vulkan_entry = unsafe { ash::Entry::load().unwrap() };
        let vulkan_instance = Self::create_vulkan_instance(window, &vulkan_entry);
        let vulkan_physical_device = Self::pick_physical_device(&vulkan_instance);
        let surface_loader = ash::khr::surface::Instance::new(&vulkan_entry, &vulkan_instance);
        let vulkan_surface = Self::create_surface(window, &vulkan_instance);
        let queue_family_indice = Self::find_queue_family_indice(
            &vulkan_instance,
            vulkan_physical_device,
            surface_loader,
            vulkan_surface,
        );
        let vulkan_device = Self::create_logical_device(
            &vulkan_instance,
            vulkan_physical_device,
            queue_family_indice,
            &mut render_features,
        );
        BakaRender {
            window,
            vsync_mode,
            render_features,
            vulkan_entry,
            vulkan_instance,
            vulkan_physical_device,
            vulkan_surface,
            vulkan_device,
        }
    }
    fn create_vulkan_instance(
        window: &'a sdl3::video::Window,
        vulkan_entry: &ash::Entry,
    ) -> ash::Instance {
        let _span = tracing::info_span!("vulkan instance create").entered();
        let mut layers: Vec<&str> = Vec::new();
        if cfg!(debug_assertions) {
            //只在debug模式下启用验证层
            layers.push("VK_LAYER_KHRONOS_validation");
        }
        //InstanceCreateInfo需要*const *const i8,这里必须创建两个vec保证变量存活
        let c_layers: Vec<CString> = layers.iter().map(|s| CString::new(*s).unwrap()).collect();
        let ptr_layers: Vec<*const i8> = c_layers.iter().map(|s| s.as_ptr()).collect();

        let sdl_extensions = window.vulkan_instance_extensions().unwrap(); //sdl需要的扩展
        let mut c_extensions: Vec<CString> = sdl_extensions
            .iter()
            .map(|s| CString::new(s.clone()).unwrap())
            .collect();
        c_extensions.push(vk::EXT_SWAPCHAIN_COLORSPACE_NAME.into());
        let available_extensions = unsafe {
            vulkan_entry
                .enumerate_instance_extension_properties(None)
                .unwrap()
        };
        for i in &c_extensions {
            if !Self::is_extension_exists(&available_extensions, i.as_c_str()) {
                panic!("vulkan extension {} not found", i.to_str().unwrap());
            }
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
    fn pick_physical_device(vulkan_instance: &ash::Instance) -> vk::PhysicalDevice {
        let _span = tracing::info_span!("vulkan pick physical device").entered();
        let mut physical_devices = unsafe {
            vulkan_instance
                .enumerate_physical_devices()
                .expect("failed to enumerate physical devices")
        };
        if physical_devices.is_empty() {
            panic!("failed to find GPUs with Vulkan support!");
        }
        physical_devices.sort_by_key(|e| {
            let properties = unsafe { vulkan_instance.get_physical_device_properties(*e) };
            std::cmp::Reverse(properties.device_type == vk::PhysicalDeviceType::DISCRETE_GPU)
        }); //优先选择独立显卡
        let physical_device = physical_devices.iter().find(|device| {
            let properties = unsafe { vulkan_instance.get_physical_device_properties(**device) };
            let api_version = properties.api_version;
            if api_version < VK_API_VERSION {
                info!(
                    "Physical Device {} API Version: {}.{}.{} is too low, need 1.3 or higher",
                    unsafe {
                        std::ffi::CStr::from_ptr(properties.device_name.as_ptr())
                            .to_str()
                            .unwrap()
                    },
                    vk::api_version_major(api_version),
                    vk::api_version_minor(api_version),
                    vk::api_version_patch(api_version)
                );
                return false;
            }
            let available_extensions = unsafe {
                vulkan_instance
                    .enumerate_device_extension_properties(**device)
                    .expect("failed to enumerate device extension properties")
            };
            for extension in &[vk::KHR_SWAPCHAIN_NAME] {
                if !Self::is_extension_exists(&available_extensions, extension) {
                    return false;
                }
            }
            true
        });
        let physical_device = *physical_device.expect("failed to find a suitable GPU!");
        let api_version = unsafe {
            vulkan_instance
                .get_physical_device_properties(physical_device)
                .api_version
        };
        info!(
            "Selected Physical Device API Version: {}.{}.{}",
            vk::api_version_major(api_version),
            vk::api_version_minor(api_version),
            vk::api_version_patch(api_version)
        );
        let physical_device_name = unsafe {
            std::ffi::CStr::from_ptr(
                vulkan_instance
                    .get_physical_device_properties(physical_device)
                    .device_name
                    .as_ptr(),
            )
            .to_str()
            .unwrap()
        };
        info!("Selected Physical Device: {:?}", physical_device_name);
        physical_device
    }
    fn create_surface(window: &'a sdl3::video::Window, instance: &ash::Instance) -> vk::SurfaceKHR {
        let _span = tracing::info_span!("vulkan create surface").entered();
        let surface = unsafe {
            window
                .vulkan_create_surface(instance.handle())
                .expect("Failed to create Vulkan surface")
        };
        surface
    }
    fn find_queue_family_indice(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        surface_loader: ash::khr::surface::Instance,
        surface: vk::SurfaceKHR,
    ) -> u32 {
        let _span = tracing::info_span!("vulkan find queue families").entered();
        let mut queue_family_indice = None; //不存在渲染和呈现使用不同队列的消费级设备
        let queue_families =
            unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
        for (i, queue_family) in queue_families.iter().enumerate() {
            if queue_family.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                && unsafe {
                    surface_loader
                        .get_physical_device_surface_support(physical_device, i as u32, surface)
                        .unwrap()
                }
            {
                queue_family_indice = Some(i as u32);
                break;
            }
        }
        queue_family_indice.expect("Failed to find a suitable queue family")
    }
    fn create_logical_device(
        vulkan_instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        queue_family_indice: u32,
        render_features: &mut RenderFeatures,
    ) -> ash::Device {
        let _span = tracing::info_span!("vulkan create logical device").entered();

        let device_extensions = unsafe {
            vulkan_instance
                .enumerate_device_extension_properties(physical_device)
                .unwrap()
        };
        let mut extensions = Vec::new();
        if Self::is_extension_exists(&device_extensions, vk::KHR_SWAPCHAIN_NAME) {
            extensions.push(vk::KHR_SWAPCHAIN_NAME);
        } else {
            panic!("Required extension VK_KHR_swapchain not supported");
        }
        if Self::is_extension_exists(&device_extensions, vk::EXT_HDR_METADATA_NAME) {
            info!("HDR_METADATA extension supported");
            extensions.push(vk::EXT_HDR_METADATA_NAME);
            render_features.insert(RenderFeatures::HDRMetadata);
        }
        let extension_ptrs: Vec<*const i8> = extensions.iter().map(|s| s.as_ptr()).collect();
        let priorities = [1.0f32];
        let queue_create_infos = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family_indice)
            .queue_priorities(&priorities)];

        let mut features11 =
            vk::PhysicalDeviceVulkan11Features::default().shader_draw_parameters(true);
        let mut features12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut features13 = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(true)
            .synchronization2(true);
        let mut features_dynamic_state =
            vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT::default()
                .extended_dynamic_state(true);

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
}
