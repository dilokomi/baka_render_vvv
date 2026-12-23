use super::{
    buffer::{GpuBuffer, RawBuffer, StagingResource},
    context::{DeviceContext, VulkanContext},
    image::GpuImage,
};
use ash::vk;
use std::sync::Arc;

/// 与绘制共用图形队列,上传命令缓冲区的生命周期独立于帧槽.
pub(super) struct Uploader {
    device: Arc<DeviceContext>,
    queue: vk::Queue,
    pool: vk::CommandPool,
    pending: Vec<PendingUpload>,
}

struct PendingUpload {
    device: Arc<DeviceContext>,
    pool: vk::CommandPool, //销毁需要用
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    staging: Vec<RawBuffer>,
}

pub(super) struct UploadBatch<'a> {
    uploader: &'a mut Uploader,
    upload: Option<PendingUpload>,
}

impl Uploader {
    /// 与渲染共用命令池,池的生命周期须覆盖 Uploader.
    pub(super) fn new(context: &VulkanContext, pool: vk::CommandPool) -> Self {
        Self {
            device: Arc::clone(&context.vulkan_device),
            queue: context.queue,
            pool,
            pending: Vec::new(),
        }
    }

    pub(super) fn begin(&mut self) -> UploadBatch<'_> {
        UploadBatch {
            uploader: self,
            upload: None,
        }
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
            staging: Vec::new(),
        };
        let begin = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe {
            upload.fence = self.device.create_fence(&vk::FenceCreateInfo::default(), None)?;
            self.device.begin_command_buffer(cmd, &begin)?;
        }
        Ok(upload)
    }

    /// 只回收已完成的批次.查询失败时保留未确认完成的资源.
    pub(super) fn collect(&mut self) -> Result<(), vk::Result> {
        for i in (0..self.pending.len()).rev() {
            if unsafe { self.device.get_fence_status(self.pending[i].fence)? } {
                self.pending.swap_remove(i);
            }
        }
        Ok(())
    }
}

impl UploadBatch<'_> {
    // 只有资源确实需要录制复制命令时才创建命令缓冲区和 Fence.
    fn command_buffer(&mut self) -> Result<vk::CommandBuffer, vk::Result> {
        if let Some(upload) = &self.upload {
            return Ok(upload.cmd);
        }
        let upload = self.uploader.begin_recording()?;
        let cmd = upload.cmd;
        self.upload = Some(upload);
        Ok(cmd)
    }

    pub(super) fn flush(&mut self, buffer: &GpuBuffer, offset: vk::DeviceSize, size: vk::DeviceSize) -> Result<(), vk::Result> {
        buffer.record_upload(|| self.command_buffer(), offset, size)
    }

    pub(super) fn flush_image(&mut self, image: &GpuImage) -> Result<(), vk::Result> {
        image.record_upload(|| self.command_buffer())
    }

    /// 在最后一次复制录入本批次后接管上传源.未录制任何复制时保留原资源.
    pub(super) fn release_staging(&mut self, resource: &mut impl StagingResource) {
        if let Some(upload) = &mut self.upload
            && let Some(staging) = resource.take_staging()
        {
            upload.staging.push(staging);
        }
    }

    pub(super) fn copy_buffer(
        &mut self,
        src: &GpuBuffer,
        dst: &GpuBuffer,
        regions: &[vk::BufferCopy2<'_>],
    ) -> Result<(), vk::Result> {
        let cmd = self.command_buffer()?;
        let copy = vk::CopyBufferInfo2::default()
            .src_buffer(src.handle())
            .dst_buffer(dst.handle())
            .regions(regions);
        unsafe { self.uploader.device.cmd_copy_buffer2(cmd, &copy) };
        Ok(())
    }

    /// 迁移复用批次自身的 fence，普通上传仍通过 submit 异步回收。
    pub(super) fn submit_and_wait(self) -> Result<(), vk::Result> {
        let Some(upload) = self.upload else { return Ok(()) };
        let cmd = upload.cmd;
        let barriers = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::VERTEX_INPUT | vk::PipelineStageFlags2::COPY | vk::PipelineStageFlags2::HOST)
            .dst_access_mask(
                vk::AccessFlags2::VERTEX_ATTRIBUTE_READ
                    | vk::AccessFlags2::INDEX_READ
                    | vk::AccessFlags2::TRANSFER_READ
                    | vk::AccessFlags2::HOST_READ,
            )];
        let dependency = vk::DependencyInfo::default().memory_barriers(&barriers);
        unsafe { self.uploader.device.cmd_pipeline_barrier2(cmd, &dependency) };
        self.uploader.submit_recording(&upload)?;
        unsafe { self.uploader.device.wait_for_fences(&[upload.fence], true, u64::MAX) }
    }

    /// 提交成功后由 Uploader 持有整个批次.取消录制或提交失败时直接析构.
    pub(super) fn submit(self) -> Result<(), vk::Result> {
        let Some(upload) = self.upload else {
            return Ok(());
        };
        self.uploader.submit_recording(&upload)?;
        self.uploader.pending.push(upload);
        Ok(())
    }
}

impl Uploader {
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
        // 随后自动释放 staging.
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
