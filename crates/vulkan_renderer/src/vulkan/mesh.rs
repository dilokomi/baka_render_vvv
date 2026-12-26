use super::{
    buffer::GpuBuffer, context::DeviceContext, frame::MAX_FRAMES_IN_FLIGHT, uploader::Uploader, vertex_input::VertexInput,
};
use ash::vk;
use communication::mesh::{Mesh, MeshHandle, MeshRange, VertexData, VertexLayout};
use std::{
    cell::{Cell, RefCell},
    rc::{Rc, Weak},
    sync::Arc,
};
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

// 同一帧槽整体回收，只需保留区间总量和最远末端。
#[derive(Default)]
struct RetiredSlot {
    allocations: Vec<VirtualAllocation>,
    count: u64,
    end: u64,
}

// 整块释放也覆盖扩容准备中途失败、临时分配尚未提交的情况。
struct Block {
    inner: VirtualBlock,
    // 分配句柄只对所属的 VirtualBlock 有效。重建时随旧块整体丢弃。
    retired: [RetiredSlot; MAX_FRAMES_IN_FLIGHT],
    capacity: u64,
}
impl Block {
    fn new(capacity: u64) -> Result<Self, vk::Result> {
        let inner = VirtualBlock::new(VirtualBlockCreateInfo {
            size: capacity,
            ..Default::default()
        })?;
        Ok(Self {
            inner,
            capacity,
            retired: Default::default(),
        })
    }

    fn retire(&mut self, mut allocation: VirtualAllocation, range: ElementRange, slot: Option<usize>) {
        if let Some(slot) = slot {
            let retired = &mut self.retired[slot];
            retired.allocations.push(allocation);
            retired.count += range.len;
            retired.end = retired.end.max(range.start + range.len);
        } else {
            unsafe { self.inner.free(&mut allocation) };
        }
    }

    fn collect(&mut self, slot: usize) {
        let retired = &mut self.retired[slot];
        retired.count = 0;
        retired.end = 0;
        for mut allocation in retired.allocations.drain(..) {
            unsafe { self.inner.free(&mut allocation) };
        }
    }

    fn next_capacity(&self, live: u64, retired: u64, requested: u64) -> Result<u64, vk::Result> {
        let required = live
            .checked_add(retired)
            .and_then(|occupied| occupied.checked_add(requested))
            .ok_or(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
        // 仅在分配失败时判断，为在途帧保留空间，但搬迁时只复制存活数据。
        if u128::from(required) * 5 < u128::from(self.capacity) * 4 {
            return Ok(self.capacity);
        }
        let mut capacity = self.capacity;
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
    fn range(self, mesh: &MeshAllocation) -> ElementRange {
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

#[derive(Debug, PartialEq)]
pub(super) struct CopyRange {
    pub src: u64,
    pub dst: u64,
    pub len: u64,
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

struct MeshAllocation {
    vertices: Option<VirtualAllocation>,
    indices: Option<VirtualAllocation>,
    vertex_offset: i32,
    vertex_count: u64,
    first_index: u32,
    index_count: u32,
}

struct GpuMesh {
    registry_index: Cell<usize>,
    allocator: Rc<RefCell<MeshAllocator>>,
    allocation: RefCell<MeshAllocation>,
}

impl Mesh for GpuMesh {
    fn draw_range(&self) -> MeshRange {
        let a = self.allocation.borrow();
        MeshRange {
            vertex_offset: a.vertex_offset,
            first_index: a.first_index,
            index_count: a.index_count,
        }
    }
}

struct MeshAllocator {
    meshes: Vec<Weak<GpuMesh>>,
    vertices: Block,
    indices: Block,
    last_submission: Option<usize>,
}

impl MeshAllocator {
    fn new(capacity: u64) -> Result<Self, vk::Result> {
        Ok(Self {
            meshes: Vec::new(),
            vertices: Block::new(capacity)?,
            indices: Block::new(capacity)?,
            last_submission: None,
        })
    }

    fn collect(&mut self, slot: usize) {
        self.vertices.collect(slot);
        self.indices.collect(slot);
        if self.last_submission == Some(slot) {
            self.last_submission = None;
        }
    }

    fn register(shared: &Rc<RefCell<Self>>, allocation: MeshAllocation) -> Rc<GpuMesh> {
        let mut pool = shared.borrow_mut();
        let mesh = Rc::new(GpuMesh {
            registry_index: Cell::new(pool.meshes.len()),
            allocator: Rc::clone(shared),
            allocation: RefCell::new(allocation),
        });
        pool.meshes.push(Rc::downgrade(&mesh));
        mesh
    }
}

impl Drop for GpuMesh {
    fn drop(&mut self) {
        let mut pool = self.allocator.borrow_mut();
        let a = self.allocation.get_mut();
        let slot = pool.last_submission;
        pool.vertices
            .retire(a.vertices.take().unwrap(), Geometry::Vertex.range(a), slot);
        pool.indices.retire(a.indices.take().unwrap(), Geometry::Index.range(a), slot);
        let index = self.registry_index.get();
        pool.meshes.swap_remove(index);
        if let Some(moved) = pool.meshes.get(index) {
            let moved = moved.upgrade().expect("registered mesh must be live");
            drop(pool);
            moved.registry_index.set(index);
        }
    }
}

pub(super) struct MeshPool {
    device: Arc<DeviceContext>,
    layout: VertexLayout,
    allocator: Rc<RefCell<MeshAllocator>>,
    // 未提交前即使调用方丢弃句柄，也不能复用上传目标。
    upload_targets: Vec<Rc<GpuMesh>>,
    buffers: Vec<GpuBuffer>,
    handles: Vec<vk::Buffer>,
    index: GpuBuffer,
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
            allocator: Rc::new(RefCell::new(MeshAllocator::new(INITIAL_CAPACITY)?)),
            upload_targets: Vec::new(),
            handles: buffers.iter().map(GpuBuffer::handle).collect(),
            buffers,
            index: GpuBuffer::new(
                device,
                INITIAL_CAPACITY * 2,
                vk::BufferUsageFlags::INDEX_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
            )?,
        })
    }

    pub(super) fn frame_submitted(&mut self, slot: usize) {
        self.allocator.borrow_mut().last_submission = Some(slot);
        self.upload_targets.clear();
    }

    pub(super) fn frame_completed(&mut self, slot: usize) {
        self.allocator.borrow_mut().collect(slot);
    }

    fn grow(&mut self, uploader: &mut Uploader, kind: Geometry, requested: u64) -> Result<(), vk::Result> {
        let started = std::time::Instant::now();
        // 先持有所有强引用，确保错误返回时也先结束分配器借用。
        let meshes: Vec<_> = self
            .allocator
            .borrow()
            .meshes
            .iter()
            .map(|m| m.upgrade().expect("registered mesh must be live"))
            .collect();
        let mut pool = self.allocator.borrow_mut();
        let (old, buffers, strides, usage) = match kind {
            Geometry::Vertex => (
                &mut pool.vertices,
                self.buffers.as_mut_slice(),
                VertexInput::for_layout(self.layout)
                    .bindings
                    .iter()
                    .map(|b| u64::from(b.stride))
                    .collect::<Vec<_>>(),
                vk::BufferUsageFlags::VERTEX_BUFFER,
            ),
            Geometry::Index => (
                &mut pool.indices,
                std::slice::from_mut(&mut self.index),
                vec![2],
                vk::BufferUsageFlags::INDEX_BUFFER,
            ),
        };
        let (live, end) = meshes.iter().fold((0, 0), |(live, end), mesh| {
            let range = kind.range(&mesh.allocation.borrow());
            (live + range.len, end.max(range.start + range.len))
        });
        let (retired, end) = old
            .retired
            .iter()
            .fold((0, end), |(count, end), slot| (count + slot.count, end.max(slot.end)));
        // 待释放区间仍被占用，池尾连续空闲也不属于内部碎片。
        let fragmented = end - live - retired;
        let capacity = old.next_capacity(live, retired, requested)?;
        let mut next = Block::new(capacity)?;
        let mut allocations = Vec::with_capacity(meshes.len());
        let mut copies = Vec::new();
        for mesh in &meshes {
            let range = kind.range(&mesh.allocation.borrow());
            let (allocation, dst) = allocate(&mut next.inner, range.len)?;
            merge_copy(&mut copies, range.start, dst, range.len);
            allocations.push((allocation, dst));
        }

        let replacements = strides
            .iter()
            .map(|&stride| GpuBuffer::new(&self.device, capacity * stride, usage | vk::BufferUsageFlags::TRANSFER_SRC))
            .collect::<Result<Vec<_>, _>>()?;
        uploader.migrate(buffers, replacements, &strides, &copies)?;
        for (mesh, (allocation, offset)) in meshes.iter().zip(allocations) {
            let mut mesh = mesh.allocation.borrow_mut();
            match kind {
                Geometry::Vertex => {
                    mesh.vertices = Some(allocation);
                    mesh.vertex_offset = offset as i32;
                }
                Geometry::Index => {
                    mesh.indices = Some(allocation);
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
        drop(pool);
        // 所有存活区间都是异步搬迁的目标，保留到覆盖此次搬迁的绘制提交。
        self.upload_targets = meshes;
        let cpu_us = started.elapsed().as_micros();
        let fragmentation = 100.0 * fragmented as f64 / end.max(1) as f64;
        tracing::info!(
            layout = ?self.layout,
            ?kind,
            cpu_us,
            requested,
            old_capacity,
            new_capacity = capacity,
            new_bytes = capacity * strides.iter().sum::<u64>(),
            copied = live,
            retired,
            fragmented,
            fragmentation = %format_args!("{fragmentation:.2}%"),
            "Mesh pool rebuilt"
        );
        Ok(())
    }

    fn reserve(&mut self, uploader: &mut Uploader, kind: Geometry, count: u64) -> Result<(VirtualAllocation, u64), vk::Result> {
        let block = |pool: &mut MeshAllocator| match kind {
            Geometry::Vertex => allocate(&mut pool.vertices.inner, count),
            Geometry::Index => allocate(&mut pool.indices.inner, count),
        };
        let result = block(&mut self.allocator.borrow_mut());
        match result {
            Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY) => {
                self.grow(uploader, kind, count)?;
                block(&mut self.allocator.borrow_mut())
            }
            result => result,
        }
    }

    pub fn upload<V: VertexData>(
        &mut self,
        uploader: &mut Uploader,
        vertices: V,
        indices: &[u16],
    ) -> Result<MeshHandle<V::Layout>, vk::Result> {
        assert_eq!(self.layout, V::LAYOUT);
        let count = vertices.count();
        assert!(count > 0 && !indices.is_empty() && indices.iter().all(|&i| usize::from(i) < count));
        let (mut v, vertex_offset) = self.reserve(uploader, Geometry::Vertex, count as u64)?;
        let (mut i, first_index) = match self.reserve(uploader, Geometry::Index, indices.len() as u64) {
            Ok(range) => range,
            Err(err) => {
                unsafe {
                    self.allocator.borrow_mut().vertices.inner.free(&mut v);
                }
                return Err(err);
            }
        };
        let bindings = &VertexInput::for_layout(V::LAYOUT).bindings;
        let streams = vertices.streams();
        assert_eq!(streams.len(), bindings.len());
        let writes = self
            .buffers
            .iter_mut()
            .zip(bindings)
            .zip(streams)
            .map(|((buf, binding), bytes)| {
                assert_eq!(bytes.len(), count * binding.stride as usize);
                (buf, vertex_offset * u64::from(binding.stride), bytes)
            });
        let result = uploader.write_mesh(writes.chain(std::iter::once((
            &mut self.index,
            first_index * 2,
            bytemuck::cast_slice(indices),
        ))));
        if let Err(err) = result {
            unsafe {
                self.allocator.borrow_mut().vertices.inner.free(&mut v);
                self.allocator.borrow_mut().indices.inner.free(&mut i);
            }
            return Err(err);
        }
        let mesh = MeshAllocator::register(
            &self.allocator,
            MeshAllocation {
                vertices: Some(v),
                indices: Some(i),
                vertex_count: count as u64,
                vertex_offset: vertex_offset.try_into().unwrap(),
                first_index: first_index.try_into().unwrap(),
                index_count: indices.len().try_into().unwrap(),
            },
        );
        self.upload_targets.push(Rc::clone(&mesh));
        Ok(MeshHandle::new(mesh))
    }

    pub fn bind(&self, device: &ash::Device, cmd: vk::CommandBuffer) {
        unsafe {
            device.cmd_bind_vertex_buffers(cmd, 0, &self.handles, &[0; VertexInput::MAX_BINDINGS][..self.handles.len()]);
            device.cmd_bind_index_buffer(cmd, self.index.handle(), 0, vk::IndexType::UINT16);
        }
    }
}
