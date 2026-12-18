use super::buffer::{GpuBuffer, MappedBuffer};
use super::context::VulkanContext;
use crate::window_state::WindowState;
use ash::vk;
use glam::{Mat4, Vec2, Vec3, camera::rh};
use half::{f16, vec::HalfFloatVecExt};
use image::DynamicImage;
use std::sync::Arc;
use std::{mem::offset_of, time};

use tracing::info;

use super::frame::{FrameManager, FrameResources, MAX_FRAMES_IN_FLIGHT};
use super::graphics_shader_backend::{ColorFormatsId, GraphicsShaderBackend, GraphicsStateKey, choose_backend};
use super::pipeline_layouts_manager::{PipelineDescriptorSetId, PipelineLayoutsManager, descriptor_pool_requirements};
use super::swapchain::{ImageIndex, Swapchain};
use super::{INDICES, VERTICES};

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Vertex {
    pub(super) pos: Vec2,
    pub(super) color: Vec3,
}
impl Vertex {
    pub(super) const BINDINGS: [vk::VertexInputBindingDescription; 1] = [vk::VertexInputBindingDescription {
        binding: 0,
        stride: std::mem::size_of::<Vertex>() as u32,
        input_rate: vk::VertexInputRate::VERTEX,
    }];
    pub(super) const ATTRIBUTES: [vk::VertexInputAttributeDescription; 2] = [
        vk::VertexInputAttributeDescription {
            location: 0,
            binding: 0,
            format: vk::Format::R32G32_SFLOAT,
            offset: offset_of!(Vertex, pos) as u32,
        },
        vk::VertexInputAttributeDescription {
            location: 1,
            binding: 0,
            format: vk::Format::R32G32B32_SFLOAT,
            offset: offset_of!(Vertex, color) as u32,
        },
    ];
}

#[repr(C)] //rust结构体不保证顺序
#[derive(Clone, Copy)]
struct UniformBufferObject {
    model: Mat4,
    view: Mat4,
    proj: Mat4,
    mvp: Mat4,
}

// 持有渲染器的可变借用，确保在提交前不会再次获取图像或重建交换链。
#[must_use = "Acquired images must be submitted and presented"]
pub(crate) struct AcquiredFrame<'a> {
    renderer: &'a mut BakaRender,
    image: ImageIndex,
}

impl AcquiredFrame<'_> {
    pub(crate) fn draw(self) {
        self.renderer.draw_frame(self.image);
    }
}

pub(crate) struct BakaRender {
    frames: FrameManager,
    shader_backend: Box<dyn GraphicsShaderBackend>,
    pipeline_layouts_manager: Arc<PipelineLayoutsManager>,
    swapchain: Swapchain,

    command_pool: vk::CommandPool,
    vertex_buffer: GpuBuffer,
    index_buffer: GpuBuffer,
    descriptor_pool: vk::DescriptorPool,
    // 按声明顺序先销毁交换链，再由 context 释放 surface。
    context: VulkanContext,
}
impl BakaRender {
    pub(crate) fn new(window: &WindowState) -> Self {
        let _span = tracing::info_span!("render init").entered();

        let context = VulkanContext::new();
        let vulkan_device = &context.vulkan_device;
        let swapchain = Swapchain::new(&context, window);
        let pipeline_layouts_manager = Arc::new(PipelineLayoutsManager::new(Arc::clone(vulkan_device)));
        let shader_backend = choose_backend(
            Arc::clone(vulkan_device),
            context.render_features,
            Arc::clone(&pipeline_layouts_manager),
            None,
        );

        let command_pool = unsafe {
            vulkan_device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(context.queue_family_index)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), //允许单独重新记录命令缓冲区，如果没有此标志，则必须一起重置所有命令缓冲区
                    None,
                )
                .expect("Failed to create a command pool")
        };
        let vertex_buffer =
            Self::create_device_local_buffer(&context, command_pool, &VERTICES, vk::BufferUsageFlags::VERTEX_BUFFER);
        let index_buffer = Self::create_device_local_buffer(&context, command_pool, &INDICES, vk::BufferUsageFlags::INDEX_BUFFER);
        let descriptor_pool = Self::create_descriptor_pool(vulkan_device);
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
        let layouts = pipeline_layouts_manager.descriptor_set_layouts(PipelineDescriptorSetId::Mesh);
        let frames = FrameManager::new(command_buffers.map(|command_buffer| {
            FrameResources::new(
                vulkan_device,
                command_buffer,
                descriptor_pool,
                layouts,
                std::mem::size_of::<UniformBufferObject>() as u64,
            )
            .expect("Failed to create frame resources")
        }));
        info!("Vulkan initialized successfully with features: {:?}", context.render_features);
        BakaRender {
            frames,
            shader_backend,
            pipeline_layouts_manager,
            swapchain,
            context,
            command_pool,
            vertex_buffer,
            index_buffer,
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
    fn copy_buffer(
        vulkan_device: &ash::Device,
        command_pool: vk::CommandPool,
        submit_queue: vk::Queue,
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
                .queue_submit2(submit_queue, &[submit_info], vk::Fence::null())
                .expect("Failed to submit the copy command buffer");
            vulkan_device
                .queue_wait_idle(submit_queue)
                .expect("Failed to wait for the queue to become idle");
            vulkan_device.free_command_buffers(command_pool, &[command_buffer]);
        }
    }
    fn create_device_local_buffer<T: Copy>(
        context: &VulkanContext,
        command_pool: vk::CommandPool,
        data: &[T],
        usage: vk::BufferUsageFlags,
    ) -> GpuBuffer {
        let device = &context.vulkan_device;
        let size = std::mem::size_of_val(data) as vk::DeviceSize;
        let mut staging =
            MappedBuffer::new(device, size, vk::BufferUsageFlags::TRANSFER_SRC).expect("Failed to create a staging buffer");
        staging.write(data);
        let buffer = GpuBuffer::new(
            device,
            size,
            usage | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )
        .expect("Failed to create a device-local buffer");
        // copy_buffer 等待队列空闲后返回，staging 在函数结束时即可释放。
        Self::copy_buffer(device, command_pool, context.queue, staging.handle(), buffer.handle(), size);
        buffer
    }
    fn create_descriptor_pool(vulkan_device: &ash::Device) -> vk::DescriptorPool {
        let (max_sets, pool_sizes) = descriptor_pool_requirements(MAX_FRAMES_IN_FLIGHT as u32);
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
    fn prepare_texture_staging_buffer(
        &self,
        image_path: &str,
    ) -> Result<(MappedBuffer, vk::Format, vk::Extent2D), Box<dyn std::error::Error>> {
        let image = image::open(image_path)?;
        let extent = vk::Extent2D {
            width: image.width(),
            height: image.height(),
        };
        //大于f16的格式会被缩限到f16
        let (image_format, rgba8_pixels, rgba16f_pixels) = match image {
            DynamicImage::ImageRgb16(_)
            | DynamicImage::ImageRgba16(_)
            | DynamicImage::ImageRgb32F(_)
            | DynamicImage::ImageRgba32F(_) => (
                vk::Format::R16G16B16A16_SFLOAT,
                vec![],
                Vec::<f16>::from_f32_slice(&image.into_rgba32f().into_raw()),
            ),
            _ => (vk::Format::R8G8B8A8_SRGB, image.into_rgba8().into_raw(), vec![]),
        };
        let size = std::mem::size_of_val(rgba8_pixels.as_slice()) + std::mem::size_of_val(rgba16f_pixels.as_slice());
        if size == 0 {
            return Err("Empty texture".into());
        }
        let mut staging = MappedBuffer::new(&self.context.vulkan_device, size as u64, vk::BufferUsageFlags::TRANSFER_SRC)?;
        if rgba8_pixels.is_empty() {
            staging.write(&rgba16f_pixels);
        } else {
            staging.write(&rgba8_pixels);
        }
        Ok((staging, image_format, extent))
    }
    fn record_command_buffer(&mut self, image_index: ImageIndex) {
        let target = self.swapchain.image(image_index);
        let image = target.image;
        let device = &self.context.vulkan_device;
        let command_buffer = self.frames.current().command_buffer;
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

        const CLEAR_VALUE: vk::ClearValue = vk::ClearValue {
            color: vk::ClearColorValue {
                float32: [0.0, 0.0, 0.0, 1.0],
            },
        };

        let attachment_infos = [vk::RenderingAttachmentInfo::default()
            .image_view(target.view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(CLEAR_VALUE)];
        let render_area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: self.swapchain.extent,
        };
        let rendering_info = vk::RenderingInfo::default()
            .render_area(render_area)
            .layer_count(1)
            .color_attachments(&attachment_infos);
        unsafe {
            device.cmd_begin_rendering(command_buffer, &rendering_info);

            let color_formats = ColorFormatsId::from_swapchain_format(self.swapchain.format.format);
            let key = GraphicsStateKey::main(color_formats);
            self.shader_backend
                .bind_graphics_state(command_buffer, key, self.frames.index());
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
            device.cmd_set_scissor_with_count(command_buffer, &[render_area]);
            device.cmd_set_primitive_topology(command_buffer, vk::PrimitiveTopology::TRIANGLE_LIST); // 每3个顶点组成三角形，不复用
            device.cmd_set_primitive_restart_enable(command_buffer, false); //复用顶点的格式需要这个
            device.cmd_set_rasterizer_discard_enable(command_buffer, false); //如果启用，所有的图元都会被丢弃，光栅化阶段会被跳过.
            device.cmd_set_cull_mode(command_buffer, vk::CullModeFlags::BACK);
            device.cmd_set_front_face(command_buffer, vk::FrontFace::COUNTER_CLOCKWISE); //逆时针为正面
            // device.cmd_set_depth_bias_enable(command_buffer, false);//深度偏移,解决Z-fighting

            device.cmd_bind_vertex_buffers(command_buffer, 0, &[self.vertex_buffer.handle()], &[0]);
            device.cmd_bind_index_buffer(command_buffer, self.index_buffer.handle(), 0, vk::IndexType::UINT16);
            device.cmd_bind_descriptor_sets(
                command_buffer,
                vk::PipelineBindPoint::GRAPHICS,
                self.pipeline_layouts_manager.pipeline_layout(PipelineDescriptorSetId::Mesh),
                0,
                &self.frames.current().descriptor_sets,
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
    fn update_uniform_buffer(&mut self) {
        static ANIMATION_START: std::sync::OnceLock<time::Instant> = std::sync::OnceLock::new();
        let elapsed = ANIMATION_START.get_or_init(time::Instant::now).elapsed();
        let model = Mat4::from_rotation_z(elapsed.as_secs_f32() * 90f32.to_radians());
        let view = rh::view::look_at_mat4(Vec3::ONE, Vec3::ZERO, Vec3::Y);
        let proj = rh::proj::vulkan::perspective(
            //这里要用vulkan的perspective,和opengl的y轴方向相反
            45f32.to_radians(),
            self.swapchain.extent.width as f32 / self.swapchain.extent.height as f32,
            0.1,
            10.0,
        );
        let mvp = proj * view * model;
        let uniform_buffer_object = UniformBufferObject { model, view, proj, mvp };
        self.frames
            .current_mut()
            .camera
            .write(std::slice::from_ref(&uniform_buffer_object));
    }

    pub(crate) fn is_shader_object(&self) -> bool {
        self.shader_backend.is_shader_object()
    }

    // 仅在帧边界调用，此时尚未获取下一张交换链图像。
    pub(crate) fn switch_backend(&mut self, use_shader_object: bool) {
        super::graphics_shader_backend::switch_backend(
            &mut self.shader_backend,
            &self.context.vulkan_device,
            self.context.render_features,
            &self.pipeline_layouts_manager,
            use_shader_object,
        );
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

    pub(crate) fn acquire_next_image(&mut self) -> Result<AcquiredFrame<'_>, vk::Result> {
        let frame = self.frames.current();
        unsafe {
            self.context
                .vulkan_device
                .wait_for_fences(&[frame.in_flight], true, u64::MAX)
                .expect("Failed to wait for the frame fence");
        }
        self.shader_backend.release_frame(self.frames.index());
        let image = self.swapchain.acquire_next_image(frame.image_available)?;
        Ok(AcquiredFrame { renderer: self, image })
    }

    fn draw_frame(&mut self, image_index: ImageIndex) {
        self.update_uniform_buffer();
        self.record_command_buffer(image_index);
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

            //命令池会一并释放从它分配的命令缓冲区
            device.destroy_command_pool(self.command_pool, None);
        }
    }
}
