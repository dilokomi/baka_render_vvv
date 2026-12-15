use super::context::VulkanContext;
use crate::window_state::WindowState;
use ash::vk;
use glam::{Mat4, Vec2, Vec3, camera::rh};
use half::{f16, vec::HalfFloatVecExt};
use image::DynamicImage;
use std::sync::Arc;
use std::{mem::offset_of, time};

use tracing::info;

use super::graphics_shader_backend::{
    ColorFormatsId, GraphicsShaderBackend, PipelineDescriptorSetId, PipelineKey, choose_backend, descriptor_pool_requirements,
};
use super::swapchain::Swapchain;
use super::{INDICES, VERTICES};
pub(super) const MAX_FRAMES_IN_FLIGHT: usize = 2;

#[repr(C)]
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
struct UniformBufferObject {
    model: Mat4,
    view: Mat4,
    proj: Mat4,
    mvp: Mat4,
}

pub(crate) struct BakaRender {
    frame_index: usize, //并行帧的index,不是交换链图像
    shader_backend: Box<dyn GraphicsShaderBackend>,
    swapchain: Swapchain,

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
    // Rust 按声明顺序析构字段，设备和实例必须晚于渲染后端和交换链释放。
    context: VulkanContext,
}
impl BakaRender {
    pub(crate) fn new(window: &WindowState) -> Self {
        let _span = tracing::info_span!("render init").entered();

        let context = VulkanContext::new();
        let vulkan_device = &context.vulkan_device;
        let swapchain = Swapchain::new(&context, window);
        let shader_backend = choose_backend(Arc::clone(vulkan_device), &context.render_features);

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
        let (vertex_buffer, vertex_buffer_memory) = Self::create_vertex_buffer(
            &context.vulkan_instance,
            vulkan_device,
            context.vulkan_physical_device,
            &command_pool,
            &context.queue,
        );
        let (index_buffer, index_buffer_memory) = Self::create_index_buffer(
            &context.vulkan_instance,
            vulkan_device,
            context.vulkan_physical_device,
            &command_pool,
            &context.queue,
        );
        let (uniform_buffers, uniform_buffer_memory, mapped_uniform_buffers) =
            Self::create_uniform_buffers(&context.vulkan_instance, vulkan_device, context.vulkan_physical_device);
        let descriptor_pool = Self::create_descriptor_pool(vulkan_device);
        let descriptor_sets = Self::create_descriptor_sets(
            shader_backend.descriptor_set_layouts(PipelineDescriptorSetId::Mesh),
            &descriptor_pool,
            vulkan_device,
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
        let (image_available_semaphores, in_flight_fences) = Self::create_frame_sync_objects(vulkan_device);
        info!("Vulkan initialized successfully with features: {:?}", context.render_features);
        BakaRender {
            frame_index: 0,
            shader_backend,
            swapchain,
            context,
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
            self.context.vulkan_device.cmd_pipeline_barrier2(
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
            &self.context.vulkan_instance,
            &self.context.vulkan_device,
            self.context.vulkan_physical_device,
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
        let image = self.swapchain.images[image_index];
        let device = &self.context.vulkan_device;
        let command_buffer = self.command_buffers[self.frame_index];
        unsafe {
            device
                .begin_command_buffer(
                    command_buffer,
                    &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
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

            let color_formats = ColorFormatsId::from_swapchain_format(self.swapchain.format.format);
            let pipeline_key = PipelineKey::main(color_formats);
            self.shader_backend
                .bind_pipeline(command_buffer, pipeline_key, self.frame_index);
            // self.context.vulkan_device.cmd_bind_pipeline(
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
    pub(crate) fn libraries_ready(&self) -> bool {
        self.shader_backend.libraries_ready()
    }

    pub(crate) fn acquire_next_image(&mut self, window: &WindowState) -> Result<usize, vk::Result> {
        if self.swapchain.needs_recreation {
            self.swapchain.recreate(&self.context, window);
            if self.swapchain.needs_recreation {
                // 平台尚未恢复可用尺寸，避免忙轮询失效的交换链。
                std::thread::sleep(time::Duration::from_millis(16));
                return Err(vk::Result::ERROR_OUT_OF_DATE_KHR);
            }
        }
        unsafe {
            self.context
                .vulkan_device
                .wait_for_fences(&[self.in_flight_fences[self.frame_index]], true, u64::MAX)
                .expect("Failed to wait for the frame fence");
        };
        self.shader_backend.release_frame(self.frame_index);
        self.swapchain
            .acquire_next_image(self.image_available_semaphores[self.frame_index])
    }
    pub(crate) fn draw_frame(&mut self, image_index: usize) {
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
            self.context
                .vulkan_device
                .reset_fences(&[self.in_flight_fences[self.frame_index]])
                .expect("Failed to reset the frame fence");
            self.context
                .vulkan_device
                .queue_submit2(self.context.queue, &[submit_info], self.in_flight_fences[self.frame_index])
                .expect("Failed to submit the draw command buffer");
        }

        self.swapchain.present(self.context.queue, image_index);
        self.frame_index = (self.frame_index + 1) % MAX_FRAMES_IN_FLIGHT;
    }

    pub(crate) fn request_swapchain_recreation(&mut self) {
        self.swapchain.needs_recreation = true;
    }
}
impl Drop for BakaRender {
    fn drop(&mut self) {
        let _span = tracing::info_span!("destroy vulkan resources").entered();
        self.shader_backend.request_shutdown();
        let device = &self.context.vulkan_device;
        unsafe {
            let _ = device.device_wait_idle();

            //同步对象
            for fence in &self.in_flight_fences {
                device.destroy_fence(*fence, None);
            }
            for semaphore in &self.image_available_semaphores {
                device.destroy_semaphore(*semaphore, None);
            }
            //descriptor set是从池里分配的,销毁池会一并释放它们,
            //所以必须在销毁descriptor set layout之前
            device.destroy_descriptor_pool(self.descriptor_pool, None);

            //缓冲区:映射过的内存要先解除映射才能释放
            for i in 0..MAX_FRAMES_IN_FLIGHT {
                device.unmap_memory(self.uniform_buffer_memory[i]);
                device.destroy_buffer(self.uniform_buffers[i], None);
                device.free_memory(self.uniform_buffer_memory[i], None);
            }
            device.destroy_buffer(self.vertex_buffer, None);
            device.free_memory(self.vertex_buffer_memory, None);
            device.destroy_buffer(self.index_buffer, None);
            device.free_memory(self.index_buffer_memory, None);

            //命令池会一并释放从它分配的命令缓冲区
            device.destroy_command_pool(self.command_pool, None);
        }
    }
}
