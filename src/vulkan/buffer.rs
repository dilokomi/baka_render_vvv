use super::context::DeviceContext;
use ash::vk;
use std::{ptr::NonNull, sync::Arc};

fn memory_type_index(types: &[vk::MemoryType], bits: u32, required: vk::MemoryPropertyFlags) -> Option<u32> {
    types
        .iter()
        .enumerate()
        .find_map(|(i, ty)| (bits & (1 << i) != 0 && ty.property_flags.contains(required)).then_some(i as u32))
}

/// 独占一次分配。调用者必须保证释放前 GPU 已完成最后一次使用。
pub(super) struct GpuBuffer {
    device: Arc<DeviceContext>,
    handle: vk::Buffer,
    memory: vk::DeviceMemory,
    size: vk::DeviceSize,
}

impl GpuBuffer {
    pub(super) fn new(
        device: &Arc<DeviceContext>,
        size: vk::DeviceSize,
        usage: vk::BufferUsageFlags,
        properties: vk::MemoryPropertyFlags,
    ) -> Result<Self, vk::Result> {
        assert!(size > 0, "Buffer size must be nonzero");
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // 先接管句柄，后续任一步返回 Err 时，Drop 只释放已经取得的资源。
        let mut buffer = Self {
            device: Arc::clone(device),
            handle: unsafe { device.create_buffer(&info, None)? },
            memory: vk::DeviceMemory::null(),
            size,
        };
        let requirements = unsafe { device.get_buffer_memory_requirements(buffer.handle) };
        let index = memory_type_index(
            device.memory_properties.memory_types_as_slice(),
            requirements.memory_type_bits,
            properties,
        )
        .ok_or(vk::Result::ERROR_FEATURE_NOT_PRESENT)?;
        let allocation = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(index);
        unsafe {
            buffer.memory = device.allocate_memory(&allocation, None)?;
            device.bind_buffer_memory(buffer.handle, buffer.memory, 0)?;
        }
        Ok(buffer)
    }

    pub(super) fn handle(&self) -> vk::Buffer {
        self.handle
    }
}

impl Drop for GpuBuffer {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_buffer(self.handle, None);
            if self.memory != vk::DeviceMemory::null() {
                self.device.free_memory(self.memory, None);
            }
        }
    }
}

/// 仅用于 HOST_COHERENT 内存。映射指针不离开本模块。
pub(super) struct MappedBuffer {
    buffer: GpuBuffer,
    mapped: NonNull<u8>,
}

impl MappedBuffer {
    pub(super) fn new(
        device: &Arc<DeviceContext>,
        size: vk::DeviceSize,
        usage: vk::BufferUsageFlags,
    ) -> Result<Self, vk::Result> {
        let buffer = GpuBuffer::new(
            device,
            size,
            usage,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let mapped = unsafe { device.map_memory(buffer.memory, 0, size, vk::MemoryMapFlags::empty())? };
        Ok(Self {
            buffer,
            mapped: NonNull::new(mapped.cast()).expect("Vulkan returned a null mapping"),
        })
    }

    pub(super) fn handle(&self) -> vk::Buffer {
        self.buffer.handle()
    }

    /// 调用前须等待上次读取此区间的 GPU 操作结束，数据布局由调用方与 shader 约定。
    pub(super) fn write<T: Copy>(&mut self, data: &[T]) {
        let len = std::mem::size_of_val(data);
        assert!(len as u64 <= self.buffer.size, "Write exceeds mapped buffer size");
        // 按字节复制，不要求映射地址按 T 对齐。映射不对外暴露，源和目标不重叠。
        unsafe { self.mapped.as_ptr().copy_from_nonoverlapping(data.as_ptr().cast(), len) };
    }
}

impl Drop for MappedBuffer {
    fn drop(&mut self) {
        unsafe { self.buffer.device.unmap_memory(self.buffer.memory) };
        // 随后自动析构 buffer。
    }
}

