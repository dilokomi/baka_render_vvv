use super::context::{DeviceContext, VulkanContext};
use super::image::GpuImage;
use super::mesh::MeshPool;
use super::uploader::Uploader;
use ash::vk;
use communication::graphics::SceneStateId;
use communication::{WindowProxy, WindowState};
use glam::camera::rh;
use strum::{EnumCount, IntoEnumIterator};

use std::sync::Arc;

use tracing::info;

use super::frame::{FrameManager, FrameResources, MAX_FRAMES_IN_FLIGHT};
use super::graphics_shader_backend::{ColorFormatsId, GraphicsShaderBackend, GraphicsStateKey};
use super::pipeline_layouts_manager::{PipelineDescriptorSetId, descriptor_pool_requirements};
use super::swapchain::{ImageIndex, Swapchain};
use communication::{
    RenderScene,
    mesh::{MeshHandle, VertexData, VertexLayout},
};

// 持有渲染器的可变借用,确保在提交前不会再次获取图像或重建交换链.
#[must_use = "Acquired images must be submitted and presented"]
pub(crate) struct AcquiredFrame<'a> {
    renderer: &'a mut BakaRender,
    image: ImageIndex,
}

impl AcquiredFrame<'_> {
    pub(crate) fn draw(self, scene: &RenderScene) {
        self.renderer.draw_frame(self.image, scene);
    }
}

struct CommandPool {
    device: Arc<DeviceContext>,
    handle: vk::CommandPool,
}

impl Drop for CommandPool {
    fn drop(&mut self) {
        unsafe { self.device.destroy_command_pool(self.handle, None) };
    }
}

pub(crate) struct BakaRender {
    max_draw_indirect_count: u32,
    frames: FrameManager,
    shader_backend: GraphicsShaderBackend,
    swapchain: Swapchain,

    // 按声明顺序先回收上传批次,再销毁共享命令池.
    uploader: Uploader,
    photo: GpuImage,
    _command_pool: CommandPool,
    pools: [MeshPool; VertexLayout::COUNT],
    descriptor_pool: vk::DescriptorPool,
    // 按声明顺序先销毁交换链,再由 context 释放 surface.
    context: VulkanContext,
}
const UV_TEXTURE: &str = "textures/IMG20261210124016.png";

impl BakaRender {
    pub(crate) fn texture_aspect(&self) -> f32 {
        self.photo.aspect()
    }

    pub(crate) fn new(window: &WindowState, proxy: WindowProxy) -> Self {
        let _span = tracing::info_span!("render init").entered();

        let context = VulkanContext::new(proxy);
        let vulkan_device = &context.vulkan_device;
        let swapchain = Swapchain::new(&context, window);
        let shader_backend = GraphicsShaderBackend::new(&context);

        let command_pool = CommandPool {
            device: Arc::clone(vulkan_device),
            handle: unsafe {
                vulkan_device
                    .create_command_pool(
                        &vk::CommandPoolCreateInfo::default()
                            .queue_family_index(context.queue_family_index)
                            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), // 允许单独重置命令缓冲区.
                        None,
                    )
                    .expect("Failed to create a command pool")
            },
        };
        let descriptor_pool = Self::create_descriptor_pool(vulkan_device);
        let command_buffers: [vk::CommandBuffer; MAX_FRAMES_IN_FLIGHT] = unsafe {
            vulkan_device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(command_pool.handle)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(MAX_FRAMES_IN_FLIGHT as u32),
            )
        }
        .expect("Failed to allocate Vulkan Command Buffers")
        .try_into()
        .expect("Failed to convert the Vulkan Command Buffers to a fixed-size array");
        let mut uploader = Uploader::new(&context, command_pool.handle).expect("Failed to create mesh staging ring");
        let mut photo =
            GpuImage::from_file(vulkan_device, UV_TEXTURE).unwrap_or_else(|err| panic!("Failed to load {UV_TEXTURE}: {err}"));
        uploader.upload_image(&mut photo).expect("Failed to upload UV texture");
        let layouts = shader_backend.descriptor_set_layouts(PipelineDescriptorSetId::Graphics);
        let frames = FrameManager::new(command_buffers.map(|command_buffer| {
            FrameResources::new(vulkan_device, command_buffer, descriptor_pool, layouts, photo.descriptor())
                .expect("Failed to create frame resources")
        }));

        let mut properties = vk::PhysicalDeviceProperties2::default();
        unsafe {
            context
                .instance()
                .get_physical_device_properties2(context.vulkan_physical_device, &mut properties);
        }
        let pools = std::array::from_fn(|i| {
            let layout = <VertexLayout as strum::VariantArray>::VARIANTS[i];
            MeshPool::new(vulkan_device, layout).expect("Failed to allocate geometry pool")
        });
        info!("Vulkan initialized successfully with features: {:?}", context.render_features);
        BakaRender {
            max_draw_indirect_count: properties.properties.limits.max_draw_indirect_count,
            frames,
            shader_backend,
            swapchain,
            context,
            uploader,
            photo,
            _command_pool: command_pool,
            pools,
            descriptor_pool,
        }
    }
    fn transition_image_layout(
        &self,
        image: vk::Image,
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
            .image(image)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .base_mip_level(0)
                    .level_count(1)
                    .base_array_layer(0)
                    .layer_count(1),
            );
        unsafe {
            self.context.vulkan_device.cmd_pipeline_barrier2(
                self.frames.current().command_buffer,
                &vk::DependencyInfo::default().image_memory_barriers(&[barrier]),
            );
        }
    }
    pub(crate) fn upload_mesh<V: VertexData>(
        &mut self,
        vertices: V,
        indices: &[u16],
    ) -> Result<MeshHandle<V::Layout>, vk::Result> {
        self.pools[V::LAYOUT as usize].upload(&mut self.uploader, vertices, indices)
    }

    fn create_descriptor_pool(vulkan_device: &ash::Device) -> vk::DescriptorPool {
        let (max_sets, pool_sizes) = descriptor_pool_requirements(MAX_FRAMES_IN_FLIGHT as u32);
        let descriptor_pool_create_info = vk::DescriptorPoolCreateInfo::default()
            .pool_sizes(&pool_sizes)
            .max_sets(max_sets)
            .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET); //允许单独释放描述符集,如果没有此标志,则必须一起释放所有描述符集
        unsafe {
            vulkan_device
                .create_descriptor_pool(&descriptor_pool_create_info, None)
                .expect("Failed to create a descriptor pool")
        }
    }
    fn record_command_buffer(&mut self, image_index: ImageIndex, sdr_post_process: Option<GraphicsStateKey>) {
        let target = self.swapchain.image(image_index);
        let image = target.image;
        let device = &self.context.vulkan_device;
        let frame = self.frames.current();
        let command_buffer = frame.command_buffer;
        unsafe {
            device
                .begin_command_buffer(
                    command_buffer,
                    &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .expect("Failed to begin recording the command buffer");
        }

        self.transition_image_layout(
            image,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::AccessFlags2::NONE,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, //必须和QueueSubmit 的.wait_dst_stage_mask()有交集
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
        );

        let local_read = device.local_read();
        let format = ColorFormatsId::from_swapchain_format(self.swapchain.format.format);
        let is_sdr = sdr_post_process.is_some();
        let scene_layout = if is_sdr {
            vk::ImageLayout::RENDERING_LOCAL_READ_KHR
        } else {
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
        };
        // scRGB 的场景附件就是交换链
        let scene_view = if let Some(scene) = &frame.scene_color {
            self.transition_image_layout(
                scene.image,
                vk::ImageLayout::UNDEFINED,
                scene_layout,
                vk::AccessFlags2::NONE,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                vk::PipelineStageFlags2::NONE,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            );
            scene.view
        } else {
            target.view
        };

        const CLEAR_VALUE: vk::ClearValue = vk::ClearValue {
            color: vk::ClearColorValue {
                float32: [0.0, 0.0, 0.0, 1.0],
            },
        };

        let scene_attachment = vk::RenderingAttachmentInfo::default()
            .image_view(scene_view)
            .image_layout(scene_layout)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(if is_sdr {
                vk::AttachmentStoreOp::DONT_CARE
            } else {
                vk::AttachmentStoreOp::STORE
            })
            .clear_value(CLEAR_VALUE);
        let sdr_post_process_attachment = vk::RenderingAttachmentInfo::default()
            .image_view(target.view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::DONT_CARE)
            .store_op(vk::AttachmentStoreOp::STORE);
        let attachment_infos = [scene_attachment, sdr_post_process_attachment];
        let render_area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: self.swapchain.extent,
        };
        let rendering_info = vk::RenderingInfo::default()
            .render_area(render_area)
            .layer_count(1)
            .color_attachments(&attachment_infos[..if is_sdr { 2 } else { 1 }]);
        unsafe {
            device.cmd_begin_rendering(command_buffer, &rendering_info);
            if is_sdr {
                local_read.cmd_set_rendering_attachment_locations(command_buffer, &GraphicsStateKey::scene_location_info(format));
            }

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
            device.cmd_set_scissor_with_count(command_buffer, &[render_area]);
            device.cmd_set_primitive_topology(command_buffer, vk::PrimitiveTopology::TRIANGLE_LIST); // 每3个顶点组成三角形,不复用
            device.cmd_set_primitive_restart_enable(command_buffer, false); //复用顶点的格式需要这个
            device.cmd_set_rasterizer_discard_enable(command_buffer, false); //如果启用,所有的图元都会被丢弃,光栅化阶段会被跳过.
            device.cmd_set_cull_mode(command_buffer, vk::CullModeFlags::BACK);
            device.cmd_set_front_face(command_buffer, vk::FrontFace::COUNTER_CLOCKWISE); //逆时针为正面
            // device.cmd_set_depth_bias_enable(command_buffer, false);//深度偏移,解决Z-fighting

            let layout = self.shader_backend.pipeline_layout(PipelineDescriptorSetId::Graphics);
            device.cmd_bind_descriptor_sets(
                command_buffer,
                vk::PipelineBindPoint::GRAPHICS,
                layout,
                0,
                &[frame.camera_set, frame.objects_set, frame.texture_set],
                &[],
            );
            let stride = size_of::<vk::DrawIndexedIndirectCommand>() as u32;
            let mut bound_layout = None;
            for scene_state in SceneStateId::iter() {
                let group = &frame.scene_ranges[scene_state as usize];
                if group.count == 0 {
                    continue;
                }
                self.shader_backend
                    .bind_graphics_state(command_buffer, GraphicsStateKey::Scene(scene_state, format));
                let layout = scene_state.layout();
                if bound_layout != Some(layout) {
                    self.pools[layout as usize].bind(device, command_buffer);
                    bound_layout = Some(layout);
                }
                let mut first = 0;
                while first < group.count {
                    let count = (group.count - first).min(self.max_draw_indirect_count);
                    device.cmd_draw_indexed_indirect(
                        command_buffer,
                        frame.indirect.handle(),
                        group.offset + u64::from(first) * u64::from(stride),
                        count,
                        stride,
                    );
                    first += count;
                }
            }
        }
        if let Some(post_process_key) = sdr_post_process {
            // 同一像素的颜色写入对下一次 draw 的输入附件读取可见，保持附件布局不变。
            let barriers = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                .dst_access_mask(vk::AccessFlags2::INPUT_ATTACHMENT_READ)];
            let dependency = vk::DependencyInfo::default()
                .dependency_flags(vk::DependencyFlags::BY_REGION)
                .memory_barriers(&barriers);
            unsafe {
                device.cmd_pipeline_barrier2(command_buffer, &dependency);
                local_read.cmd_set_rendering_attachment_locations(command_buffer, &post_process_key.location_info());
                self.shader_backend.bind_graphics_state(command_buffer, post_process_key);
                device.cmd_set_cull_mode(command_buffer, vk::CullModeFlags::NONE);
                // 两个阶段共用 PipelineLayout，Set 2 保持绑定。
                device.cmd_draw(command_buffer, 3, 1, 0, 0);
            }
        }
        unsafe { device.cmd_end_rendering(command_buffer) };
        //再把格式换回去用于呈现
        self.transition_image_layout(
            image,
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
    fn prepare_frame(&mut self, scene: &RenderScene) -> Option<GraphicsStateKey> {
        self.uploader.submit_meshes().expect("Failed to submit geometry");
        let camera = &scene.camera;
        let view = camera.view;
        let extent = self.swapchain.extent;
        //这里要用vulkan的perspective,和opengl的y轴方向相反
        let proj = rh::proj::vulkan::perspective(
            camera.fov_y,
            extent.width as f32 / extent.height as f32,
            camera.near,
            camera.far,
        );
        let format = ColorFormatsId::from_swapchain_format(self.swapchain.format.format);
        let sdr_post_process = GraphicsStateKey::sdr_post_process(format);
        self.frames
            .current_mut()
            .prepare(scene, proj * view, sdr_post_process.map(|_| extent))
            .expect("Failed to prepare frame");
        sdr_post_process
    }

    /// 在获取下一张交换链图像前切换后端,返回是否实际切换.
    pub(crate) fn toggle_backend(&mut self) -> bool {
        self.shader_backend.toggle_backend()
    }

    pub(crate) fn initial_compilation_complete(&self) -> bool {
        self.shader_backend.initial_compilation_complete()
    }

    pub(crate) fn initial_compilation_progress(&self) -> Vec<super::graphics_shader_backend::StageProgress> {
        self.shader_backend.initial_compilation_progress()
    }

    pub(crate) fn ensure_swapchain_ready(&mut self, window: &WindowState) -> bool {
        self.swapchain.ensure_ready(&self.context, window)
    }

    pub(crate) fn acquire_next_image(&mut self) -> Option<AcquiredFrame<'_>> {
        match self.try_acquire() {
            Ok(frame) => Some(frame),
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR | vk::Result::TIMEOUT) => None,
            Err(e) => panic!("Failed to acquire the next image: {e:?}"),
        }
    }

    fn try_acquire(&mut self) -> Result<AcquiredFrame<'_>, vk::Result> {
        self.uploader.collect()?;
        let frame = self.frames.current();
        unsafe {
            self.context
                .vulkan_device
                .wait_for_fences(&[frame.in_flight], true, u64::MAX)
                .expect("Failed to wait for the frame fence");
        }
        for pool in &mut self.pools {
            pool.frame_completed(self.frames.current_slot());
        }
        let image = self.swapchain.acquire_next_image(frame.image_available)?;
        Ok(AcquiredFrame { renderer: self, image })
    }

    fn draw_frame(&mut self, image_index: ImageIndex, scene: &RenderScene) {
        let sdr_post_process = self.prepare_frame(scene);
        self.record_command_buffer(image_index, sdr_post_process);
        let frame = self.frames.current();
        let command_buffer = frame.command_buffer;
        let render_finished_semaphore = self.swapchain.image(image_index).render_finished;

        //提交
        let wait_semaphore_submit_infos = [vk::SemaphoreSubmitInfo::default()
            .semaphore(frame.image_available)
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
            self.context
                .vulkan_device
                .reset_fences(&[frame.in_flight])
                .expect("Failed to reset the frame fence");
            self.context
                .vulkan_device
                .queue_submit2(self.context.queue, &[submit_info], frame.in_flight)
                .expect("Failed to submit the draw command buffer");
        }

        for pool in &mut self.pools {
            pool.frame_submitted(self.frames.current_slot());
        }
        self.swapchain.present(self.context.queue, image_index);
        self.frames.advance();
    }
}
impl Drop for BakaRender {
    fn drop(&mut self) {
        let _span = tracing::info_span!("destroy vulkan resources").entered();
        self.shader_backend.request_shutdown();
        let device = &self.context.vulkan_device;
        unsafe {
            let _ = device.device_wait_idle();

            //descriptor set是从池里分配的,销毁池会一并释放它们,
            //所以必须在销毁descriptor set layout之前
            device.destroy_descriptor_pool(self.descriptor_pool, None);
        }
    }
}
