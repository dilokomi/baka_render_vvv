pub use super::graphics::layouts::*;
use glam::{Vec2, Vec4};
use std::{marker::PhantomData, rc::Rc};

bitflags::bitflags! {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct VertexFlags: u8 {
        const Color = 1;
        const Uv = 2;
    }
}

// Position 必填。() 不占空间，只有尚未设置的属性才提供对应 builder。
pub struct Vertices<C = (), U = ()> {
    positions: Vec<Vec2>,
    colors: C,
    uvs: U,
}
impl Vertices {
    pub fn new(positions: Vec<Vec2>) -> Self {
        Self {
            positions,
            colors: (),
            uvs: (),
        }
    }
}
impl<U> Vertices<(), U> {
    pub fn with_colors(self, colors: Vec<Vec4>) -> Vertices<Vec<Vec4>, U> {
        assert_eq!(colors.len(), self.positions.len());
        Vertices {
            positions: self.positions,
            colors,
            uvs: self.uvs,
        }
    }
}
impl<C> Vertices<C, ()> {
    pub fn with_uvs(self, uvs: Vec<Vec2>) -> Vertices<C, Vec<Vec2>> {
        assert_eq!(uvs.len(), self.positions.len());
        Vertices {
            positions: self.positions,
            colors: self.colors,
            uvs,
        }
    }
}

impl<C, U> Vertices<C, U> {
    pub(super) fn positions(&self) -> &[Vec2] {
        &self.positions
    }
}
impl<U> Vertices<Vec<Vec4>, U> {
    pub(super) fn colors(&self) -> &[Vec4] {
        &self.colors
    }
}
impl<C> Vertices<C, Vec<Vec2>> {
    pub(super) fn uvs(&self) -> &[Vec2] {
        &self.uvs
    }
}

/// 仅由 vertex_layouts! 为已注册的顶点组合实现。
pub trait VertexData: crate::sealed::Registered {
    type Layout;
    const LAYOUT: VertexLayout;

    fn count(&self) -> usize;
    fn streams(&self) -> impl ExactSizeIterator<Item = &[u8]>;
}

/// 场景提取时读取当前区间，搬迁和分配信息由渲染后端维护。
pub trait Mesh {
    fn draw_range(&self) -> MeshRange;
}

#[derive(Clone, Copy)]
pub struct MeshRange {
    pub vertex_offset: i32,
    pub first_index: u32,
    pub index_count: u32,
}

pub struct MeshHandle<T> {
    pub(crate) inner: Rc<dyn Mesh>,
    marker: PhantomData<fn() -> T>,
}
impl<T> MeshHandle<T> {
    pub fn new(inner: Rc<dyn Mesh>) -> Self {
        Self {
            inner,
            marker: PhantomData,
        }
    }
}
impl<T> Clone for MeshHandle<T> {
    fn clone(&self) -> Self {
        Self::new(Rc::clone(&self.inner))
    }
}
