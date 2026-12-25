use super::{
    buffer::GpuBuffer,
    context::DeviceContext,
    uploader::{UploadBatch, Uploader},
    vertex_input::VertexInput,
};
use ash::vk;
use communication::mesh::{MeshHandle, VertexData, VertexLayout};
use std::{ops::Range, sync::Arc};
use vk_mem::{VirtualAllocation, VirtualAllocationCreateInfo, VirtualBlock, VirtualBlockCreateInfo};

// 每个块以元素为单位。所有 SoA 属性共享同一个顶点区间。
fn allocate(block: &mut VirtualBlock, count: u64) -> Result<(VirtualAllocation, u64), vk::Result> {
    unsafe {
        block.allocate(VirtualAllocationCreateInfo {
            size: count,
            alignment: 1,
            user_data: 0,
            flags: vk_mem::VirtualAllocationCreateFlags::empty(),
        })
    }
}

// 整块释放也覆盖扩容准备中途失败、临时分配尚未提交的情况。
struct Block {
    inner: VirtualBlock,
    capacity: u64,
}
impl Block {
    fn new(capacity: u64) -> Result<Self, vk::Result> {
        let inner = VirtualBlock::new(VirtualBlockCreateInfo {
            size: capacity,
            ..Default::default()
        })?;
        Ok(Self { inner, capacity })
    }
}
impl Drop for Block {
    fn drop(&mut self) {
        unsafe { self.inner.clear() };
    }
}

#[derive(Clone, Copy, Debug)]
enum Geometry {
    Vertex,
    Index,
}

struct ElementRange {
    start: u64,
    len: u64,
}
impl Geometry {
    fn range(self, mesh: &GpuMesh) -> ElementRange {
        match self {
            Self::Vertex => ElementRange {
                start: mesh.vertex_offset as u64,
                len: mesh.vertex_count,
            },
            Self::Index => ElementRange {
                start: u64::from(mesh.first_index),
                len: u64::from(mesh.index_count),
            },
        }
    }
}

// 只统计最后一个已分配区间结束之前的空洞，排除池尾的连续空闲空间。
fn pool_usage(ranges: impl Iterator<Item = ElementRange>) -> (u64, u64) {
    let (used, end) = ranges.fold((0, 0), |(used, end), range| {
        (used + range.len, end.max(range.start + range.len))
    });
    (used, end - used)
}

fn next_capacity(current: u64, used: u64, requested: u64) -> Result<u64, vk::Result> {
    let required = used.checked_add(requested).ok_or(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
    // 仅在 VirtualBlock 分配失败后调用。计入本次申请后，实际使用率低于 80% 时仅整理碎片。
    if u128::from(required) * 5 < u128::from(current) * 4 {
        return Ok(current);
    }
    let mut capacity = current;
    loop {
        capacity = capacity
            .checked_mul(2)
            .filter(|&n| n > 0 && n <= i32::MAX as u64 + 1)
            .ok_or(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
        if capacity >= required {
            return Ok(capacity);
        }
    }
}

#[derive(Debug, PartialEq)]
struct CopyRange {
    src: u64,
    dst: u64,
    len: u64,
}
fn merge_copy(copies: &mut Vec<CopyRange>, src: u64, dst: u64, len: u64) {
    if let Some(last) = copies.last_mut()
        && last.src + last.len == src
        && last.dst + last.len == dst
    {
        last.len += len;
    } else {
        copies.push(CopyRange { src, dst, len });
    }
}

struct GpuMesh {
    vertices: VirtualAllocation,
    indices: VirtualAllocation,
    vertex_offset: i32,
    vertex_count: u64,
    first_index: u32,
    index_count: u32,
}

// VMA 多次返回的区间不保证连续。仅合并相邻写入，避免复制 staging 中未初始化的间隙。
#[derive(Default)]
struct PendingRanges(Vec<Range<u64>>);
impl PendingRanges {
    fn add(&mut self, start: u64, count: u64) {
        if let Some(last) = self.0.last_mut()
            && last.end == start
        {
            last.end += count;
        } else {
            self.0.push(start..start + count);
        }
    }

    fn record(&self, batch: &mut UploadBatch<'_>, buf: &GpuBuffer, stride: u64) -> Result<(), vk::Result> {
        for range in &self.0 {
            batch.flush(buf, range.start * stride, (range.end - range.start) * stride)?;
        }
        Ok(())
    }

    fn flush(&self, batch: &mut UploadBatch<'_>, buf: &mut GpuBuffer, stride: u64) -> Result<(), vk::Result> {
        self.record(batch, buf, stride)?;
        batch.release_staging(buf);
        Ok(())
    }
}

pub(super) struct MeshPool {
    device: Arc<DeviceContext>,
    layout: VertexLayout,
    pending_vertices: PendingRanges,
    pending_indices: PendingRanges,
    vertices: Block,
    indices: Block,
    buffers: Vec<GpuBuffer>,
    handles: Vec<vk::Buffer>,
    index: GpuBuffer,
    meshes: Vec<GpuMesh>,
}
impl MeshPool {
    pub fn new(device: &Arc<DeviceContext>, layout: VertexLayout) -> Result<Self, vk::Result> {
        const INITIAL_CAPACITY: u64 = 128;

        let buffers = VertexInput::for_layout(layout)
            .bindings
            .iter()
            .map(|b| {
                GpuBuffer::new(
                    device,
                    INITIAL_CAPACITY * u64::from(b.stride),
                    vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            device: Arc::clone(device),
            layout,
            pending_vertices: PendingRanges::default(),
            pending_indices: PendingRanges::default(),
            vertices: Block::new(INITIAL_CAPACITY)?,
            indices: Block::new(INITIAL_CAPACITY)?,
            handles: buffers.iter().map(GpuBuffer::handle).collect(),
            buffers,
            index: GpuBuffer::new(
                device,
                INITIAL_CAPACITY * 2,
                vk::BufferUsageFlags::INDEX_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
            )?,
            meshes: Vec::new(),
        })
    }

    fn grow(&mut self, uploader: &mut Uploader, kind: Geometry, requested: u64) -> Result<(), vk::Result> {
        let started = std::time::Instant::now();
        let (old, buffers, pending, strides, usage) = match kind {
            Geometry::Vertex => (
                &mut self.vertices,
                self.buffers.as_mut_slice(),
                &mut self.pending_vertices,
                VertexInput::for_layout(self.layout)
                    .bindings
                    .iter()
                    .map(|b| u64::from(b.stride))
                    .collect::<Vec<_>>(),
                vk::BufferUsageFlags::VERTEX_BUFFER,
            ),
            Geometry::Index => (
                &mut self.indices,
                std::slice::from_mut(&mut self.index),
                &mut self.pending_indices,
                vec![2],
                vk::BufferUsageFlags::INDEX_BUFFER,
            ),
        };
        let (used, fragmented) = pool_usage(self.meshes.iter().map(|mesh| kind.range(mesh)));
        let capacity = next_capacity(old.capacity, used, requested)?;
        let mut next = Block::new(capacity)?;
        let mut allocations = Vec::with_capacity(self.meshes.len());
        let mut copies = Vec::new();
        for mesh in &self.meshes {
            let range = kind.range(mesh);
            let (allocation, dst) = allocate(&mut next.inner, range.len)?;
            merge_copy(&mut copies, range.start, dst, range.len);
            allocations.push((allocation, dst));
        }

        let mut replacements = strides
            .iter()
            .map(|&stride| GpuBuffer::new(&self.device, capacity * stride, usage | vk::BufferUsageFlags::TRANSFER_SRC))
            .collect::<Result<Vec<_>, _>>()?;
        if !copies.is_empty() {
            let mut batch = uploader.begin();
            for ((src, dst), stride) in buffers.iter().zip(&replacements).zip(strides.iter().copied()) {
                // 不提前取走 staging，提交失败后旧数据仍可重试。
                pending.record(&mut batch, src, stride)?;
                let regions = copies
                    .iter()
                    .map(|r| {
                        vk::BufferCopy2::default()
                            .src_offset(r.src * stride)
                            .dst_offset(r.dst * stride)
                            .size(r.len * stride)
                    })
                    .collect::<Vec<_>>();
                batch.copy_buffer(src, dst, &regions)?;
            }
            batch.submit_and_wait()?;
            for dst in &replacements {
                dst.invalidate_after_copy()?;
            }
        }
        buffers.swap_with_slice(&mut replacements);
        pending.0.clear();
        for (mesh, (allocation, offset)) in self.meshes.iter_mut().zip(allocations) {
            match kind {
                Geometry::Vertex => {
                    mesh.vertices = allocation;
                    mesh.vertex_offset = offset as i32;
                }
                Geometry::Index => {
                    mesh.indices = allocation;
                    mesh.first_index = offset as u32;
                }
            }
        }
        if matches!(kind, Geometry::Vertex) {
            for (handle, buffer) in self.handles.iter_mut().zip(buffers) {
                *handle = buffer.handle();
            }
        }
        let old_capacity = old.capacity;
        *old = next;
        drop(replacements); // 交换后持有旧 Buffer，释放耗时也计入本次搬迁。
        let elapsed_us = started.elapsed().as_micros();
        let fragmentation = 100.0 * fragmented as f64 / (used + fragmented).max(1) as f64;
        tracing::info!(
            layout = ?self.layout,
            ?kind,
            elapsed_us,
            requested,
            old_capacity,
            new_capacity = capacity,
            new_bytes = capacity * strides.iter().sum::<u64>(),
            copied = used,
            fragmented,
            fragmentation = %format_args!("{fragmentation:.2}%"),
            "Mesh pool rebuilt"
        );
        Ok(())
    }

    fn reserve(&mut self, uploader: &mut Uploader, kind: Geometry, count: u64) -> Result<(VirtualAllocation, u64), vk::Result> {
        let block = |pool: &mut Self| match kind {
            Geometry::Vertex => allocate(&mut pool.vertices.inner, count),
            Geometry::Index => allocate(&mut pool.indices.inner, count),
        };
        match block(self) {
            Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY) => {
                self.grow(uploader, kind, count)?;
                block(self)
            }
            result => result,
        }
    }

    pub fn upload<V: VertexData>(
        &mut self,
        uploader: &mut Uploader,
        last_draw: vk::Fence,
        vertices: V,
        indices: &[u16],
    ) -> Result<MeshHandle<V::Layout>, vk::Result> {
        assert_eq!(self.layout, V::LAYOUT);
        let count = vertices.count();
        assert!(count > 0 && !indices.is_empty() && indices.iter().all(|&i| usize::from(i) < count));
        // 首次追加可能与上一帧读取共享非一致性内存原子。所有绘制共用同一队列。
        if !self.meshes.is_empty()
            && self.pending_vertices.0.is_empty()
            && self.buffers.iter().chain([&self.index]).any(GpuBuffer::non_coherent_direct)
        {
            unsafe { self.device.wait_for_fences(&[last_draw], true, u64::MAX)? };
        }
        let (mut v, vertex_offset) = self.reserve(uploader, Geometry::Vertex, count as u64)?;
        let (mut i, first_index) = match self.reserve(uploader, Geometry::Index, indices.len() as u64) {
            Ok(range) => range,
            Err(err) => {
                unsafe {
                    self.vertices.inner.free(&mut v);
                }
                return Err(err);
            }
        };
        let result = (|| {
            let mut streams = vertices.streams();
            for (buf, binding) in self.buffers.iter_mut().zip(&VertexInput::for_layout(V::LAYOUT).bindings) {
                let bytes = streams.next().unwrap();
                assert_eq!(bytes.len(), count * binding.stride as usize);
                let offset = vertex_offset * u64::from(binding.stride);
                buf.write(offset, bytes)?;
            }
            assert!(streams.next().is_none());
            self.index.write(first_index * 2, indices)
        })();
        if let Err(err) = result {
            unsafe {
                self.vertices.inner.free(&mut v);
                self.indices.inner.free(&mut i);
            }
            return Err(err);
        }
        self.pending_vertices.add(vertex_offset, count as u64);
        self.pending_indices.add(first_index, indices.len() as u64);
        let handle = MeshHandle::new(self.meshes.len());
        self.meshes.push(GpuMesh {
            vertices: v,
            indices: i,
            vertex_count: count as u64,
            vertex_offset: vertex_offset.try_into().unwrap(),
            first_index: first_index.try_into().unwrap(),
            index_count: indices.len().try_into().unwrap(),
        });
        Ok(handle)
    }

    pub fn flush(&mut self, batch: &mut UploadBatch<'_>) -> Result<(), vk::Result> {
        for (buf, binding) in self.buffers.iter_mut().zip(&VertexInput::for_layout(self.layout).bindings) {
            self.pending_vertices.flush(batch, buf, u64::from(binding.stride))?;
        }
        self.pending_indices.flush(batch, &mut self.index, 2)?;
        self.pending_vertices.0.clear();
        self.pending_indices.0.clear();
        Ok(())
    }

    pub fn command(&self, index: usize, first_instance: u32) -> vk::DrawIndexedIndirectCommand {
        let mesh = &self.meshes[index];
        vk::DrawIndexedIndirectCommand {
            index_count: mesh.index_count,
            first_index: mesh.first_index,
            vertex_offset: mesh.vertex_offset,
            instance_count: 1,
            first_instance,
        }
    }

    pub fn bind(&self, device: &ash::Device, cmd: vk::CommandBuffer) {
        unsafe {
            device.cmd_bind_vertex_buffers(cmd, 0, &self.handles, &[0; 3][..self.handles.len()]);
            device.cmd_bind_index_buffer(cmd, self.index.handle(), 0, vk::IndexType::UINT16);
        }
    }
}
