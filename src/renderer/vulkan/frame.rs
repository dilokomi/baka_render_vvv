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

    pub(super) fn current(&self) -> &FrameResources {
        &self.slots[self.current.0]
    }

    pub(super) fn current_mut(&mut self) -> &mut FrameResources {
        &mut self.slots[self.current.0]
    }

    pub(super) fn advance(&mut self) {
        self.current.0 = (self.current.0 + 1) % MAX_FRAMES_IN_FLIGHT;
    }
}

// 命令缓冲区和描述符集随共享池释放,帧槽只拥有相机缓冲区和同步对象.
pub(super) struct FrameResources {
    device: Arc<DeviceContext>,
    pub command_buffer: vk::CommandBuffer,
    pub camera: GpuBuffer,
    pub descriptor_sets: Box<[vk::DescriptorSet]>,
    pub image_available: vk::Semaphore,
    pub in_flight: vk::Fence,
}

impl FrameResources {
    fn bind_camera(device: &DeviceContext, camera: &GpuBuffer, set: vk::DescriptorSet, camera_size: u64) {
        // Mesh 的第 0 组是 Camera,其他组不写入相机数据.
        let info = [vk::DescriptorBufferInfo::default().buffer(camera.handle()).range(camera_size)];
        let write = vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
            .buffer_info(&info);
        unsafe { device.update_descriptor_sets(&[write], &[]) };
    }

    // 只在该帧槽的 fence 已完成后扩容,其他在途帧保留各自的描述符和缓冲区.
    pub(super) fn reserve_uniforms(&mut self, bytes: u64, range: u64) {
        if bytes <= self.camera.size() {
            return;
        }
        let buffer = GpuBuffer::new_direct_mapped(&self.device, bytes.next_power_of_two(), vk::BufferUsageFlags::UNIFORM_BUFFER)
            .expect("Failed to grow uniform buffer");
        Self::bind_camera(&self.device, &buffer, self.descriptor_sets[0], range);
        self.camera = buffer;
    }

    pub(super) fn new(
        device: &Arc<DeviceContext>,
        command_buffer: vk::CommandBuffer,
        descriptor_pool: vk::DescriptorPool,
        layouts: &[vk::DescriptorSetLayout],
        camera_size: vk::DeviceSize,
    ) -> Result<Self, vk::Result> {
        let camera = GpuBuffer::new_direct_mapped(device, camera_size, vk::BufferUsageFlags::UNIFORM_BUFFER)?;
        let alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(descriptor_pool)
            .set_layouts(layouts);
        let descriptor_sets = unsafe { device.allocate_descriptor_sets(&alloc)? }.into_boxed_slice();
        Self::bind_camera(device, &camera, descriptor_sets[0], camera_size);
        let mut frame = Self {
            device: Arc::clone(device),
            command_buffer,
            camera,
            descriptor_sets,
            image_available: unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)? },
            in_flight: vk::Fence::null(),
        };
        let fence = vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED);
        frame.in_flight = unsafe { device.create_fence(&fence, None)? };
        Ok(frame)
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
