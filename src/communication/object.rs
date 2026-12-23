pub(crate) use super::graphics::ObjectType;
use glam::{Mat4, Vec4};

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct ColorObject {
    pub model: Mat4,
}
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct UvObject {
    pub model: Mat4,
}
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct ColorUvObject {
    pub model: Mat4,
    pub tint: Vec4,
}

pub(crate) trait ObjectData: bytemuck::Pod {
    const TYPE: ObjectType;
}
