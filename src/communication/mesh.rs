use glam::{Vec2, Vec3};
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Vertex {
    pub pos: Vec2,
    pub color: Vec3,
}

pub(crate) struct MeshData<'a> {
    pub vertices: &'a [Vertex],
    pub indices: &'a [u16],
}

#[derive(Clone, Copy)]
pub(crate) struct MeshHandle(pub(crate) usize);
