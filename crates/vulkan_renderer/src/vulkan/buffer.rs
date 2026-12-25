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
    // 首次写入时分配，移交给上传批次后恢复为 None。
    Staging(Option<RawBuffer>),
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
        )?;
        let upload = if buffer.mapped_data().is_null() {
            UploadMode::Staging(None)
        } else {
            UploadMode::Direct
        };
        Ok(Self { buffer, upload })
    }

    pub(super) fn non_coherent_direct(&self) -> bool {
        if !matches!(self.upload, UploadMode::Direct) {
            return false;
        }
        let allocator = self.buffer.device.allocator();
        let ty = allocator.get_allocation_info(&self.buffer.allocation).memory_type as usize;
        let flags = unsafe { allocator.get_memory_properties() }.memory_types[ty].property_flags;
        !flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT)
    }

    // 等待迁移 fence 后再失效，避免后续 CPU 写入共享原子时覆盖 GPU 复制的数据。
    pub(super) fn invalidate_after_copy(&self) -> Result<(), vk::Result> {
        if matches!(self.upload, UploadMode::Direct) {
            self.buffer
                .device
                .allocator()
                .invalidate_allocation(&self.buffer.allocation, 0, vk::WHOLE_SIZE)?;
        }
        Ok(())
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

    /// 数据布局由调用方与 shader 约定,offset 以字节为单位.
    pub(super) fn write<T: Copy>(&mut self, offset: u64, data: &[T]) -> Result<(), vk::Result> {
        let dst = match &mut self.upload {
            UploadMode::Direct => &mut self.buffer,
            UploadMode::Staging(Some(src)) => src,
            UploadMode::Staging(slot @ None) => {
                // 首次写入先检查范围，空写入不创建 staging。
                if range_size(self.buffer.size, offset, size_of_val(data) as u64) == 0 {
                    return Ok(());
                }
                slot.insert(RawBuffer::staging(&self.buffer.device, self.buffer.size)?)
            }
        };
        dst.write(offset, data)
    }

    /// 帧数据直接写入映射内存，网格仍由上传批次统一刷新。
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

    /// Staging 路径要求整个复制区间有效
    /// 这里传一个闭包是为了按需创建命令缓冲区
    /// 直接映射的 Buffer 不需要命令缓冲区.
    pub(super) fn record_upload(
        &self,
        command_buffer: impl FnOnce() -> Result<vk::CommandBuffer, vk::Result>,
        offset: u64,
        size: u64,
    ) -> Result<(), vk::Result> {
        let size = range_size(self.size(), offset, size);
        if size == 0 {
            return Ok(());
        }
        let src = match &self.upload {
            UploadMode::Direct => return self.buffer.flush(offset, size),
            UploadMode::Staging(Some(src)) => src,
            UploadMode::Staging(None) => return Err(vk::Result::ERROR_MEMORY_MAP_FAILED),
        };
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
        match &mut self.upload {
            UploadMode::Direct => None,
            UploadMode::Staging(slot) => slot.take(),
        }
    }
}
