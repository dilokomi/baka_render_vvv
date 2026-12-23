pub use super::graphics::ObjectType;
use glam::{Mat4, Vec4};

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ColorObject {
    pub model: Mat4,
}
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct UvObject {
    pub model: Mat4,
}
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ColorUvObject {
    pub model: Mat4,
    pub tint: Vec4,
}

pub trait ObjectData: crate::sealed::Registered + bytemuck::Pod {
    const TYPE: ObjectType;
}
