use super::{
    buffer::{GpuBuffer, RawBuffer},
    context::{DeviceContext, VulkanContext},
    image::GpuImage,
    mesh::CopyRange,
    staging_ring::{StagingCheckpoint, StagingRing},
    vertex_input::VertexInput,
};
use ash::vk;
use std::{collections::VecDeque, sync::Arc};

struct BufferWrite {
    dst: vk::Buffer,
    src_offset: u64,
    dst_offset: u64,
    size: u64,
}

/// 所有未提交的复制都来自当前 Ring。更换 Buffer 前必须先提交。
pub(super) struct Uploader {
    device: Arc<DeviceContext>,
    queue: vk::Queue,
    pool: vk::CommandPool,
    ring: StagingRing,
    writes: Vec<BufferWrite>,
    regions: Vec<vk::BufferCopy2<'static>>,
    pending: VecDeque<PendingUpload>,
}

struct PendingUpload {
    device: Arc<DeviceContext>,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    checkpoint: Option<StagingCheckpoint>,
    image_staging: Option<RawBuffer>,
    retired_buffers: Vec<GpuBuffer>,
}

impl Uploader {
    pub(super) fn new(context: &VulkanContext, pool: vk::CommandPool) -> Result<Self, vk::Result> {
        Ok(Self {
            device: Arc::clone(&context.vulkan_device),
            queue: context.queue,
            pool,
            ring: StagingRing::new(&context.vulkan_device)?,
            writes: Vec::new(),
            regions: Vec::new(),
            pending: VecDeque::new(),
        })
    }

    fn begin_recording(&self) -> Result<PendingUpload, vk::Result> {
        let info = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd = unsafe { self.device.allocate_command_buffers(&info)?[0] };
        let mut upload = PendingUpload {
            device: Arc::clone(&self.device),
            pool: self.pool,
            cmd,
            fence: vk::Fence::null(),
            image_staging: None,
            checkpoint: None,
            retired_buffers: Vec::new(),
        };
        let begin = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe {
            upload.fence = self.device.create_fence(&vk::FenceCreateInfo::default(), None)?;
            self.device.begin_command_buffer(cmd, &begin)?;
        }
        Ok(upload)
    }

    pub(super) fn upload_image(&mut self, image: &mut GpuImage) -> Result<(), vk::Result> {
        let Some(src) = image.staging_handle() else {
            return Ok(());
        };
        let mut upload = self.begin_recording()?;
        image.record_upload(upload.cmd, src);
        self.submit_recording(&upload)?;
        upload.image_staging = image.take_staging();
        self.pending.push_back(upload);
        Ok(())
    }

    pub(super) fn collect(&mut self) -> Result<(), vk::Result> {
        while let Some(first) = self.pending.front() {
            if !unsafe { self.device.get_fence_status(first.fence)? } {
                break;
            }
            let mut upload = self.pending.pop_front().unwrap();
            if let Some(checkpoint) = upload.checkpoint.take() {
                self.ring.reclaim(checkpoint);
            }
        }
        Ok(())
    }

    fn reserve(&mut self, size: u64) -> Result<u64, vk::Result> {
        if let Some(offset) = self.ring.try_reserve(size) {
            return Ok(offset);
        }
        self.collect()?;
        if let Some(offset) = self.ring.try_reserve(size) {
            return Ok(offset);
        }
        self.submit_meshes()?;
        self.ring.grow(&self.device, size)?;
        self.ring.try_reserve(size).ok_or(vk::Result::ERROR_OUT_OF_HOST_MEMORY)
    }

    // 同一网格一次预留，扩容不会提交只写入一半的网格。
    pub(super) fn write_mesh<'a>(
        &mut self,
        writes: impl Iterator<Item = (&'a mut GpuBuffer, u64, &'a [u8])>,
    ) -> Result<(), vk::Result> {
        // 每个顶点绑定一条记录，另加索引。
        let mut staged = [None; VertexInput::MAX_BINDINGS + 1];
        let mut total = 0u64;
        for (i, (dst, offset, bytes)) in writes.enumerate() {
            if dst.needs_staging() {
                let size = bytes.len() as u64;
                assert!(size > 0 && offset <= dst.size() && size <= dst.size() - offset);
                staged[i] = Some((dst.handle(), offset, bytes, total));
                total = total
                    .checked_add(size)
                    .and_then(|n| n.checked_next_multiple_of(4))
                    .ok_or(vk::Result::ERROR_OUT_OF_HOST_MEMORY)?;
            } else {
                dst.write_direct(offset, bytes)?;
            }
        }
        if total == 0 {
            return Ok(());
        }
        let start = self.reserve(total)?;
        for &(_, _, bytes, relative) in staged.iter().flatten() {
            self.ring.write(start + relative, bytes)?;
        }
        for (dst, dst_offset, bytes, relative) in staged.into_iter().flatten() {
            self.writes.push(BufferWrite {
                dst,
                dst_offset,
                src_offset: start + relative,
                size: bytes.len() as u64,
            });
        }
        Ok(())
    }

    fn barrier(&self, cmd: vk::CommandBuffer) {
        let barriers = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::VERTEX_INPUT | vk::PipelineStageFlags2::COPY)
            .dst_access_mask(
                vk::AccessFlags2::VERTEX_ATTRIBUTE_READ | vk::AccessFlags2::INDEX_READ | vk::AccessFlags2::TRANSFER_READ,
            )];
        let dependency = vk::DependencyInfo::default().memory_barriers(&barriers);
        unsafe { self.device.cmd_pipeline_barrier2(cmd, &dependency) };
    }

    fn record_writes(&mut self, upload: &mut PendingUpload) {
        if self.writes.is_empty() {
            return;
        }
        let src = self.ring.handle();
        self.writes.sort_unstable_by_key(|w| (w.dst, w.dst_offset));
        for group in self.writes.chunk_by(|a, b| a.dst == b.dst) {
            merge_regions(group, &mut self.regions);
            self.copy_regions(upload.cmd, src, group[0].dst);
        }
        self.barrier(upload.cmd);
        upload.checkpoint = Some(self.ring.checkpoint());
    }

    fn copy_regions(&self, cmd: vk::CommandBuffer, src: vk::Buffer, dst: vk::Buffer) {
        let copy = vk::CopyBufferInfo2::default()
            .src_buffer(src)
            .dst_buffer(dst)
            .regions(&self.regions);
        unsafe { self.device.cmd_copy_buffer2(cmd, &copy) };
    }

    pub(super) fn submit_meshes(&mut self) -> Result<(), vk::Result> {
        if !self.writes.is_empty() {
            let mut upload = self.begin_recording()?;
            self.record_writes(&mut upload);
            self.submit_recording(&upload)?;
            self.writes.clear();
            self.pending.push_back(upload);
        }
        Ok(())
    }

    pub(super) fn migrate(
        &mut self,
        buffers: &mut [GpuBuffer],
        mut replacements: Vec<GpuBuffer>,
        strides: &[u64],
        ranges: &[CopyRange],
    ) -> Result<(), vk::Result> {
        assert_eq!(buffers.len(), replacements.len());
        assert_eq!(buffers.len(), strides.len());
        let mut upload = self.begin_recording()?;
        // 先刷新所有池的待上传数据，保证复制源可读且 Ring 按分配顺序提交。
        self.record_writes(&mut upload);
        if !ranges.is_empty() {
            for ((src, dst), &stride) in buffers.iter().zip(&replacements).zip(strides) {
                self.regions.clear();
                self.regions.extend(ranges.iter().map(|r| {
                    vk::BufferCopy2::default()
                        .src_offset(r.src * stride)
                        .dst_offset(r.dst * stride)
                        .size(r.len * stride)
                }));
                self.copy_regions(upload.cmd, src.handle(), dst.handle());
            }
            self.barrier(upload.cmd);
        }
        // 即使没有存活数据，提交的 fence 也覆盖同一队列之前使用旧 Buffer 的绘制。
        self.submit_recording(&upload)?;
        self.writes.clear();
        buffers.swap_with_slice(&mut replacements);
        upload.retired_buffers = replacements;
        self.pending.push_back(upload);
        Ok(())
    }

    fn submit_recording(&mut self, upload: &PendingUpload) -> Result<(), vk::Result> {
        // 提交成功后入队不能再触发内存分配.
        self.pending.reserve(1);
        let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(upload.cmd)];
        let submits = [vk::SubmitInfo2::default().command_buffer_infos(&commands)];
        unsafe {
            self.device.end_command_buffer(upload.cmd)?;
            self.device.queue_submit2(self.queue, &submits, upload.fence)?;
        }
        Ok(())
    }
}

impl Drop for PendingUpload {
    fn drop(&mut self) {
        unsafe {
            self.device.free_command_buffers(self.pool, &[self.cmd]);
            self.device.destroy_fence(self.fence, None);
        }
        // 随后释放批次持有的上传源和旧网格 Buffer。
    }
}

impl Drop for Uploader {
    fn drop(&mut self) {
        unsafe {
            for upload in &self.pending {
                let _ = self.device.wait_for_fences(&[upload.fence], true, u64::MAX);
            }
        }
    }
}

fn merge_regions(writes: &[BufferWrite], regions: &mut Vec<vk::BufferCopy2<'static>>) {
    regions.clear();
    for w in writes {
        if let Some(last) = regions.last_mut()
            && last.src_offset + last.size == w.src_offset
            && last.dst_offset + last.size == w.dst_offset
        {
            last.size += w.size;
        } else {
            regions.push(
                vk::BufferCopy2::default()
                    .src_offset(w.src_offset)
                    .dst_offset(w.dst_offset)
                    .size(w.size),
            );
        }
    }
}
