use super::render::RenderFeatures;
use ash::vk;
use sdl3::{properties::Getter, video::Window};
use std::{sync::Arc, time};
use tracing::info;

pub(super) struct Swapchain {
    vulkan_device: Arc<ash::Device>,
    loader: ash::khr::swapchain::Device,
    hdr_metadata_loader: Option<ash::ext::hdr_metadata::Device>,
    handle: vk::SwapchainKHR,
    present_mode: vk::PresentModeKHR,
    pub(super) format: vk::SurfaceFormatKHR,
    pub(super) extent: vk::Extent2D,
    pub(super) needs_recreation: bool,
    pub(super) images: Vec<vk::Image>,
    pub(super) image_views: Vec<vk::ImageView>,
    // 呈现等待的信号量按交换链图像分配，与并行帧数无关。
    pub(super) render_finished_semaphores: Vec<vk::Semaphore>,
}

impl Swapchain {
    pub(super) fn new(
        instance: &ash::Instance,
        vulkan_device: Arc<ash::Device>,
        physical_device: vk::PhysicalDevice,
        surface_loader: &ash::khr::surface::Instance,
        surface: vk::SurfaceKHR,
        window: &Window,
        features: &mut RenderFeatures,
    ) -> Self {
        let loader = ash::khr::swapchain::Device::new(instance, &vulkan_device);
        let hdr_metadata_loader = features
            .contains(RenderFeatures::HDRMetadata)
            .then(|| ash::ext::hdr_metadata::Device::new(instance, &vulkan_device));
        let capabilities = unsafe {
            surface_loader
                .get_physical_device_surface_capabilities(physical_device, surface)
                .unwrap()
        };
        let format = Self::choose_swapchain_format(physical_device, surface_loader, &surface, features, window);
        let extent = Self::get_swapchain_extent(window, &capabilities);
        let present_mode = Self::choose_swapchain_present_mode(physical_device, surface_loader, &surface);
        info!("swapchain format: {format:?}");
        info!("swapchain extent: {extent:?}");
        info!("swapchain present mode: {present_mode:?}");
        let handle = Self::create_swapchain(
            &surface,
            &loader,
            &capabilities,
            &format,
            &extent,
            &present_mode,
            vk::SwapchainKHR::null(),
        );
        let mut swapchain = Self {
            vulkan_device,
            loader,
            hdr_metadata_loader,
            handle,
            present_mode,
            format,
            extent,
            needs_recreation: false,
            images: Vec::new(),
            image_views: Vec::new(),
            render_finished_semaphores: Vec::new(),
        };
        if features.contains(RenderFeatures::ColorSpaceSCRGB) {
            Self::set_hdr_metadata(&swapchain.hdr_metadata_loader, handle);
        }
        swapchain.create_image_resources();
        swapchain
    }

    pub(super) fn recreate(
        &mut self,
        physical_device: vk::PhysicalDevice,
        surface_loader: &ash::khr::surface::Instance,
        surface: vk::SurfaceKHR,
        window: &Window,
        features: &mut RenderFeatures,
    ) {
        let capabilities = unsafe {
            surface_loader
                .get_physical_device_surface_capabilities(physical_device, surface)
                .unwrap()
        };
        if capabilities.current_extent.width == 0 || capabilities.current_extent.height == 0 {
            self.needs_recreation = true;
            return;
        }
        unsafe { self.vulkan_device.device_wait_idle().unwrap() };
        let format = Self::choose_swapchain_format(physical_device, surface_loader, &surface, features, window);
        let extent = Self::get_swapchain_extent(window, &capabilities);
        let present_mode = Self::choose_swapchain_present_mode(physical_device, surface_loader, &surface);
        if format != self.format {
            info!("Swapchain format changed to {format:?}");
        }
        if extent != self.extent {
            info!("Swapchain extent changed to {extent:?}");
        }
        if present_mode != self.present_mode {
            info!("Swapchain present mode changed to {present_mode:?}");
        }

        // 先把旧句柄交给驱动复用资源，新交换链创建成功后再释放旧资源。
        let handle = Self::create_swapchain(
            &surface,
            &self.loader,
            &capabilities,
            &format,
            &extent,
            &present_mode,
            self.handle,
        );
        self.destroy();
        self.handle = handle;
        self.format = format;
        self.extent = extent;
        self.present_mode = present_mode;
        Self::set_hdr_metadata(&self.hdr_metadata_loader, self.handle);
        self.create_image_resources();
        self.needs_recreation = false;
    }

    fn create_image_resources(&mut self) {
        self.images = unsafe {
            self.loader
                .get_swapchain_images(self.handle)
                .expect("Failed to get swapchain images")
        };
        self.image_views = self.create_image_views();
        let semaphore_info = vk::SemaphoreCreateInfo::default();
        self.render_finished_semaphores = self
            .images
            .iter()
            .map(|_| unsafe {
                self.vulkan_device
                    .create_semaphore(&semaphore_info, None)
                    .expect("Failed to create a render-finished semaphore")
            })
            .collect();
    }

    // 调用前等待设备空闲，调用后才能销毁 surface 和 device。
    pub(super) fn destroy(&mut self) {
        unsafe {
            for semaphore in self.render_finished_semaphores.drain(..) {
                self.vulkan_device.destroy_semaphore(semaphore, None);
            }
            for view in self.image_views.drain(..) {
                self.vulkan_device.destroy_image_view(view, None);
            }
            self.loader.destroy_swapchain(self.handle, None);
        }
    }

    pub(super) fn acquire_next_image(&mut self, image_available: vk::Semaphore) -> Result<usize, vk::Result> {
        let acquire_result = unsafe {
            self.loader.acquire_next_image2(
                &vk::AcquireNextImageInfoKHR::default()
                    .swapchain(self.handle)
                    .timeout(time::Duration::from_millis(20).as_nanos() as u64)
                    .semaphore(image_available)
                    .device_mask(1),
            )
        };
        let image_index = match acquire_result {
            Ok((index, false)) => index as usize,
            Ok((index, true)) => {
                info!("acquire_next_image: the swapchain is suboptimal. It will be recreated after presentation.");
                self.needs_recreation = true; //不要在这里直接重建
                index as usize
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                info!("acquire_next_image: the swapchain is out of date. Recreating it...");
                return Err(vk::Result::ERROR_OUT_OF_DATE_KHR);
            }
            Err(e) => return Err(e),
        };
        Ok(image_index)
    }

    pub(super) fn present(&mut self, queue: vk::Queue, image_index: usize) {
        let render_finished_semaphore = self.render_finished_semaphores[image_index];
        let image_indices = [image_index as u32];
        let present_info = vk::PresentInfoKHR::default()
            .wait_semaphores(std::slice::from_ref(&render_finished_semaphore))
            .swapchains(std::slice::from_ref(&self.handle))
            .image_indices(&image_indices);
        let present_result = unsafe { self.loader.queue_present(queue, &present_info) };

        match present_result {
            Ok(false) => {}
            Ok(true) | Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                info!("queue_present: the swapchain is out of date or suboptimal. Recreating it...");
                self.needs_recreation = true;
            }
            Err(e) => panic!("Failed to present the swapchain image: {e:?}"),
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
        Self::choose_sdr_format(&formats).expect("No supported SDR swapchain format was found")
    }

    fn choose_sdr_format(formats: &[vk::SurfaceFormatKHR]) -> Option<vk::SurfaceFormatKHR> {
        // 优先使用硬件 sRGB 编码，只有 UNORM 可用时由片元着色器编码。
        [
            vk::Format::B8G8R8A8_SRGB,
            vk::Format::R8G8B8A8_SRGB,
            vk::Format::B8G8R8A8_UNORM,
            vk::Format::R8G8B8A8_UNORM,
        ]
        .into_iter()
        .find_map(|format| {
            formats
                .iter()
                .copied()
                .find(|f| f.format == format && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR)
        })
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
    fn create_image_views(&self) -> Vec<vk::ImageView> {
        self.images
            .iter()
            .map(|&image| {
                let swapchain_image_view_create_info = vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(self.format.format)
                    .subresource_range(
                        vk::ImageSubresourceRange::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .base_mip_level(0)
                            .level_count(1)
                            .base_array_layer(0)
                            .layer_count(1),
                    );
                unsafe {
                    self.vulkan_device
                        .create_image_view(&swapchain_image_view_create_info, None)
                        .expect("Failed to create a swapchain image view")
                }
            })
            .collect()
    }
}
