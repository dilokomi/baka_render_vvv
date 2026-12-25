use super::pipeline_layouts_manager::PHOTO_BINDING;
use super::render_target::RenderTarget;
use communication::{RenderScene, graphics::GraphicsStateId, object::ObjectType};
use glam::Mat4;
use strum::{EnumCount, IntoEnumIterator};

use super::{buffer::GpuBuffer, context::DeviceContext};
use ash::vk;
use std::sync::Arc;

pub(super) const MAX_FRAMES_IN_FLIGHT: usize = 2;

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct FrameIndex(usize);

pub(super) struct FrameManager {
    slots: [FrameResources; MAX_FRAMES_IN_FLIGHT],
    current: FrameIndex,
}

impl FrameManager {
    pub(super) fn new(slots: [FrameResources; MAX_FRAMES_IN_FLIGHT]) -> Self {
        Self {
            slots,
            current: FrameIndex::default(),
        }
    }

    pub(super) fn current_slot(&self) -> usize {
        self.current.0
    }

    pub(super) fn current(&self) -> &FrameResources {
        &self.slots[self.current.0]
    }

    pub(super) fn current_mut(&mut self) -> &mut FrameResources {
        &mut self.slots[self.current.0]
    }

    // 首帧提交前所有帧槽的 fence 均已置位。
    pub(super) fn last_draw_fence(&self) -> vk::Fence {
        self.slots[(self.current.0 + MAX_FRAMES_IN_FLIGHT - 1) % MAX_FRAMES_IN_FLIGHT].in_flight
    }

    pub(super) fn advance(&mut self) {
        self.current.0 = (self.current.0 + 1) % MAX_FRAMES_IN_FLIGHT;
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct DrawRange {
    pub offset: u64,
    pub count: u32,
}
pub(super) struct FrameResources {
    device: Arc<DeviceContext>,
    pub command_buffer: vk::CommandBuffer,
    camera: GpuBuffer,
    pub camera_set: vk::DescriptorSet,
    pub objects_set: vk::DescriptorSet,
    pub scene_color: Option<RenderTarget>,
    objects: Vec<GpuBuffer>,
    pub ranges: [DrawRange; GraphicsStateId::SCENE_COUNT],
    pub texture_set: vk::DescriptorSet,
    pub indirect: GpuBuffer,
    commands: Vec<vk::DrawIndexedIndirectCommand>,
    pub image_available: vk::Semaphore,
    pub in_flight: vk::Fence,
}

fn bind(device: &DeviceContext, buffer: &GpuBuffer, set: vk::DescriptorSet, binding: u32, ty: vk::DescriptorType) {
    let info = [vk::DescriptorBufferInfo::default()
        .buffer(buffer.handle())
        .range(buffer.size())];
    let write = vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(binding)
        .descriptor_type(ty)
        .buffer_info(&info);
    unsafe { device.update_descriptor_sets(&[write], &[]) };
}

impl FrameResources {
    pub fn new(
        device: &Arc<DeviceContext>,
        command_buffer: vk::CommandBuffer,
        pool: vk::DescriptorPool,
        layouts: &[vk::DescriptorSetLayout],
        photo: vk::DescriptorImageInfo,
    ) -> Result<Self, vk::Result> {
        let allocate = |layout| {
            let alloc = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(std::slice::from_ref(&layout));
            unsafe { device.allocate_descriptor_sets(&alloc).map(|sets| sets[0]) }
        };
        let camera = GpuBuffer::new_direct_mapped(device, size_of::<Mat4>() as u64, vk::BufferUsageFlags::UNIFORM_BUFFER)?;
        let camera_set = allocate(layouts[0])?;
        bind(device, &camera, camera_set, 0, vk::DescriptorType::UNIFORM_BUFFER);
        let texture_set = allocate(layouts[2])?;
        let texture_write = vk::WriteDescriptorSet::default()
            .dst_set(texture_set)
            .dst_binding(PHOTO_BINDING)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(std::slice::from_ref(&photo));
        unsafe { device.update_descriptor_sets(&[texture_write], &[]) };
        let objects_set = allocate(layouts[1])?;
        let mut buffers = Vec::with_capacity(ObjectType::COUNT);
        for ty in ObjectType::iter() {
            let objects = GpuBuffer::new_direct_mapped(device, ty.stride() as u64 * 64, vk::BufferUsageFlags::STORAGE_BUFFER)?;
            bind(
                device,
                &objects,
                objects_set,
                ty.binding(),
                vk::DescriptorType::STORAGE_BUFFER,
            );
            buffers.push(objects);
        }
        let mut frame = Self {
            device: Arc::clone(device),
            command_buffer,
            camera,
            camera_set,
            objects_set,
            scene_color: None,
            objects: buffers,
            ranges: [DrawRange::default(); GraphicsStateId::SCENE_COUNT],
            texture_set,
            indirect: GpuBuffer::new_direct_mapped(device, 4096, vk::BufferUsageFlags::INDIRECT_BUFFER)?,
            commands: Vec::new(),
            image_available: unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)? },
            in_flight: vk::Fence::null(),
        };
        let fence = vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED);
        frame.in_flight = unsafe { device.create_fence(&fence, None)? };
        Ok(frame)
    }

    // 已等待当前帧槽的 fence，可以替换附件、更新描述符和覆盖缓冲区。
    pub fn prepare(
        &mut self,
        scene: &RenderScene,
        view_proj: Mat4,
        scene_extent: Option<vk::Extent2D>,
    ) -> Result<(), vk::Result> {
        if self.scene_color.as_ref().map(|target| target.extent) != scene_extent {
            self.scene_color = scene_extent
                .map(|size| RenderTarget::new(&self.device, size, self.texture_set))
                .transpose()?;
        }
        self.camera.write_and_flush(0, &[view_proj])?;
        self.commands.clear();
        for ty in ObjectType::iter() {
            let src = &scene.objects[ty as usize];
            if src.is_empty() {
                continue;
            }
            let buffer = &mut self.objects[ty as usize];
            let bytes = src.len() as u64;
            if bytes > buffer.size() {
                *buffer =
                    GpuBuffer::new_direct_mapped(&self.device, bytes.next_power_of_two(), vk::BufferUsageFlags::STORAGE_BUFFER)?;
                bind(
                    &self.device,
                    buffer,
                    self.objects_set,
                    ty.binding(),
                    vk::DescriptorType::STORAGE_BUFFER,
                );
            }
            buffer.write_and_flush(0, src)?;
        }
        for (i, draws) in scene.draws.iter().enumerate() {
            self.ranges[i] = DrawRange {
                offset: size_of_val(self.commands.as_slice()) as u64,
                count: draws.len().try_into().unwrap(),
            };
            // firstInstance 是对象在对应 SSBO 内的索引，与材质分组和绘制顺序无关。
            self.commands.extend(draws.iter().map(|item| vk::DrawIndexedIndirectCommand {
                index_count: item.mesh.index_count,
                first_index: item.mesh.first_index,
                vertex_offset: item.mesh.vertex_offset,
                instance_count: 1,
                first_instance: item.object_index,
            }));
        }
        if self.commands.is_empty() {
            return Ok(());
        }
        let bytes = size_of_val(self.commands.as_slice()) as u64;
        if bytes > self.indirect.size() {
            self.indirect =
                GpuBuffer::new_direct_mapped(&self.device, bytes.next_power_of_two(), vk::BufferUsageFlags::INDIRECT_BUFFER)?;
        }
        self.indirect.write_and_flush(0, &self.commands)
    }
}
impl Drop for FrameResources {
    fn drop(&mut self) {
        unsafe {
            if self.in_flight != vk::Fence::null() {
                self.device.destroy_fence(self.in_flight, None);
            }
            self.device.destroy_semaphore(self.image_available, None);
        }
    }
}
