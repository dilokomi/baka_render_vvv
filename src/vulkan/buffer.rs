use super::context::DeviceContext;
use ash::vk;
use std::sync::Arc;

pub(super) trait StagingResource {
    fn take_staging(&mut self) -> Option<RawBuffer>;
}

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
    ) -> Result<Self, vk::Result> {
        assert!(size > 0, "Buffer size must be nonzero");
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let alloc = vk_mem::AllocationCreateInfo {
            usage: memory,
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

    pub(super) fn staging(device: &Arc<DeviceContext>, size: vk::DeviceSize) -> Result<Self, vk::Result> {
        Self::new(
            device,
            size,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk_mem::MemoryUsage::AutoPreferHost,
            vk_mem::AllocationCreateFlags::empty(),
        )
    }

    pub(super) fn handle(&self) -> vk::Buffer {
        self.handle
    }

    pub(super) fn write<T: Copy>(&mut self, offset: u64, data: &[T]) -> Result<(), vk::Result> {
        let len = std::mem::size_of_val(data);
        range_size(self.size, offset, len as u64);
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

/// 释放或覆盖前须等待 GPU 完成对相应资源的使用.
pub(super) struct GpuBuffer {
    buffer: RawBuffer,
    staging: Option<RawBuffer>,
}

impl GpuBuffer {
    pub(super) fn new(device: &Arc<DeviceContext>, size: u64, usage: vk::BufferUsageFlags) -> Result<Self, vk::Result> {
        let buffer = RawBuffer::new(
            device,
            size,
            usage | vk::BufferUsageFlags::TRANSFER_DST,
            vk_mem::MemoryUsage::AutoPreferDevice,
            vk_mem::AllocationCreateFlags::HOST_ACCESS_ALLOW_TRANSFER_INSTEAD,
        )?;
        Ok(Self { buffer, staging: None })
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
        )?;
        Ok(Self { buffer, staging: None })
    }

    pub(super) fn handle(&self) -> vk::Buffer {
        self.buffer.handle()
    }

    pub(super) fn size(&self) -> u64 {
        self.buffer.size
    }

    /// 数据布局由调用方与 shader 约定,offset 以字节为单位.
    pub(super) fn write<T: Copy>(&mut self, offset: u64, data: &[T]) -> Result<(), vk::Result> {
        let len = std::mem::size_of_val(data);
        range_size(self.size(), offset, len as u64);
        if len == 0 {
            return Ok(());
        }
        if self.buffer.mapped_data().is_null() {
            if self.staging.is_none() {
                self.staging = Some(RawBuffer::staging(&self.buffer.device, self.size())?);
            }
            // 使用 staging buffer 写入数据
            return self.staging.as_mut().unwrap().write(offset, data);
        }
        self.buffer.write(offset, data)
    }

    /// 仅供直接映射的 Buffer 使用,不需要命令缓冲区.
    pub(super) fn flush_direct(&self, offset: u64, size: u64) -> Result<(), vk::Result> {
        let size = range_size(self.size(), offset, size);
        if size == 0 {
            return Ok(());
        }
        if self.buffer.mapped_data().is_null() {
            return Err(vk::Result::ERROR_MEMORY_MAP_FAILED);
        }
        self.buffer.flush(offset, size)
    }

    /// Staging 路径要求整个复制区间有效
    /// 这里传一个闭包是为了按需创建命令缓冲区
    /// 直接映射的 Buffer 不需要命令缓冲区.
    pub(super) fn record_upload(
        &self,
        command_buffer: impl FnOnce() -> Result<vk::CommandBuffer, vk::Result>,
        offset: u64,
        size: u64,
    ) -> Result<(), vk::Result> {
        let Some(src) = &self.staging else {
            return self.flush_direct(offset, size);
        };
        let size = range_size(self.size(), offset, size);
        if size == 0 {
            return Ok(());
        }
        src.flush(offset, size)?;
        let cmd = command_buffer()?;
        let regions = [vk::BufferCopy2::default().src_offset(offset).dst_offset(offset).size(size)];
        let copy = vk::CopyBufferInfo2::default()
            .src_buffer(src.handle())
            .dst_buffer(self.handle())
            .regions(&regions);
        let barriers = [vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(self.handle())
            .offset(offset)
            .size(size)];
        let dependency = vk::DependencyInfo::default().buffer_memory_barriers(&barriers);
        unsafe {
            self.buffer.device.cmd_copy_buffer2(cmd, &copy);
            self.buffer.device.cmd_pipeline_barrier2(cmd, &dependency);
        }
        Ok(())
    }
}

impl StagingResource for GpuBuffer {
    fn take_staging(&mut self) -> Option<RawBuffer> {
        self.staging.take()
    }
}
