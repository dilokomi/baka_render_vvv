use super::context::DeviceContext;
use ash::vk;
use std::sync::Arc;

pub(super) struct RawBuffer {
    device: Arc<DeviceContext>,
    handle: vk::Buffer,
    allocation: vk_mem::Allocation,
    size: vk::DeviceSize,
}

impl RawBuffer {
    fn new(
        device: &Arc<DeviceContext>,
        size: vk::DeviceSize,
        usage: vk::BufferUsageFlags,
        memory: vk_mem::MemoryUsage,
        extra_flags: vk_mem::AllocationCreateFlags,
        required_flags: vk::MemoryPropertyFlags,
    ) -> Result<Self, vk::Result> {
        assert!(size > 0, "Buffer size must be nonzero");
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let alloc = vk_mem::AllocationCreateInfo {
            usage: memory,
            required_flags,
            flags: vk_mem::AllocationCreateFlags::MAPPED
                | vk_mem::AllocationCreateFlags::HOST_ACCESS_SEQUENTIAL_WRITE
                | vk_mem::AllocationCreateFlags::STRATEGY_MIN_MEMORY//分配时优先考虑最小内存占用
                | extra_flags,
            ..Default::default()
        };

        let (handle, allocation) = unsafe { vk_mem::Alloc::create_buffer(device.allocator(), &info, &alloc)? };
        Ok(Self {
            device: Arc::clone(device),
            handle,
            allocation,
            size,
        })
    }

    /// 图片和网格上传共用一致性内存，写入后无需显式刷新。
    pub(super) fn staging(device: &Arc<DeviceContext>, size: u64) -> Result<Self, vk::Result> {
        let buffer = Self::new(
            device,
            size,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk_mem::MemoryUsage::AutoPreferHost,
            vk_mem::AllocationCreateFlags::empty(),
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        if buffer.mapped_data().is_null() {
            return Err(vk::Result::ERROR_MEMORY_MAP_FAILED);
        }
        Ok(buffer)
    }

    pub(super) fn handle(&self) -> vk::Buffer {
        self.handle
    }

    pub(super) fn write<T: Copy>(&mut self, offset: u64, data: &[T]) -> Result<(), vk::Result> {
        let len = size_of_val(data);
        range_size(self.size, offset, len as u64);
        if len == 0 {
            return Ok(());
        }
        let dst = self.mapped_data();
        if dst.is_null() {
            return Err(vk::Result::ERROR_MEMORY_MAP_FAILED);
        }
        let offset = usize::try_from(offset).expect("Mapped offset exceeds address space");
        unsafe { dst.add(offset).copy_from_nonoverlapping(data.as_ptr().cast(), len) };
        Ok(())
    }

    fn mapped_data(&self) -> *mut u8 {
        self.device
            .allocator()
            .get_allocation_info(&self.allocation)
            .mapped_data
            .cast()
    }

    pub(super) fn flush(&self, offset: u64, size: u64) -> Result<(), vk::Result> {
        self.device.allocator().flush_allocation(&self.allocation, offset, size)
    }
}

impl Drop for RawBuffer {
    fn drop(&mut self) {
        unsafe { self.device.allocator().destroy_buffer(self.handle, &mut self.allocation) };
    }
}
///检查访问范围是否合法，并将 vk::WHOLE_SIZE 转换为实际字节数
fn range_size(capacity: u64, offset: u64, size: u64) -> u64 {
    let remaining = capacity.checked_sub(offset).expect("Buffer offset out of bounds");
    if size == vk::WHOLE_SIZE {
        return remaining;
    }
    assert!(size <= remaining, "Buffer range out of bounds");
    size
}

enum UploadMode {
    Direct,
    Staging,
}

impl UploadMode {
    fn for_mesh(mapped: bool, flags: vk::MemoryPropertyFlags) -> Self {
        // 相邻网格可能共享非一致性内存原子，避免直接刷新 GPU 正在读取的区间。
        if mapped && flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT) {
            Self::Direct
        } else {
            Self::Staging
        }
    }
}

/// 释放或覆盖前须等待 GPU 完成对相应资源的使用.
pub(super) struct GpuBuffer {
    buffer: RawBuffer,
    upload: UploadMode,
}

impl GpuBuffer {
    pub(super) fn new(device: &Arc<DeviceContext>, size: u64, usage: vk::BufferUsageFlags) -> Result<Self, vk::Result> {
        let buffer = RawBuffer::new(
            device,
            size,
            usage | vk::BufferUsageFlags::TRANSFER_DST,
            vk_mem::MemoryUsage::AutoPreferDevice,
            vk_mem::AllocationCreateFlags::HOST_ACCESS_ALLOW_TRANSFER_INSTEAD,
            vk::MemoryPropertyFlags::empty(),
        )?;
        let allocator = device.allocator();
        let info = allocator.get_allocation_info(&buffer.allocation);
        let flags = unsafe { allocator.get_memory_properties() }.memory_types[info.memory_type as usize].property_flags;
        let upload = UploadMode::for_mesh(!info.mapped_data.is_null(), flags);
        Ok(Self { buffer, upload })
    }

    ///创建直接映射的 Buffer,可能是cpu only
    pub(super) fn new_direct_mapped(
        device: &Arc<DeviceContext>,
        size: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<Self, vk::Result> {
        let buffer = RawBuffer::new(
            device,
            size,
            usage,
            vk_mem::MemoryUsage::AutoPreferDevice,
            vk_mem::AllocationCreateFlags::empty(),
            vk::MemoryPropertyFlags::empty(),
        )?;
        Ok(Self {
            buffer,
            upload: UploadMode::Direct,
        })
    }

    pub(super) fn handle(&self) -> vk::Buffer {
        self.buffer.handle()
    }

    pub(super) fn size(&self) -> u64 {
        self.buffer.size
    }

    pub(super) fn needs_staging(&self) -> bool {
        matches!(self.upload, UploadMode::Staging)
    }

    pub(super) fn write_direct(&mut self, offset: u64, bytes: &[u8]) -> Result<(), vk::Result> {
        debug_assert!(!self.needs_staging());
        self.buffer.write(offset, bytes)
    }

    /// 帧槽独占的映射内存可能不一致，写入后仍需刷新。
    pub(super) fn write_and_flush<T: Copy>(&mut self, offset: u64, data: &[T]) -> Result<(), vk::Result> {
        if !matches!(self.upload, UploadMode::Direct) {
            return Err(vk::Result::ERROR_MEMORY_MAP_FAILED);
        }
        self.buffer.write(offset, data)?;
        let size = size_of_val(data) as u64;
        if size == 0 {
            return Ok(());
        }
        self.buffer.flush(offset, size)
    }
}
