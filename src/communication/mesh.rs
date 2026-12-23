pub(crate) use super::graphics::layouts::*;
use glam::{Vec2, Vec4};
use std::marker::PhantomData;

bitflags::bitflags! {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct VertexFlags: u8 {
        const Color = 1;
        const Uv = 2;
    }
}

// Position 必填。() 不占空间，只有尚未设置的属性才提供对应 builder。
pub(crate) struct Vertices<C = (), U = ()> {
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
pub(crate) trait VertexData {
    type Layout;
    const LAYOUT: VertexLayout;

    fn count(&self) -> usize;
    fn streams(&self) -> impl ExactSizeIterator<Item = &[u8]>;
}

#[derive(Clone, Copy)]
pub(crate) struct MeshHandle<T> {
    pub index: usize,
    marker: PhantomData<fn() -> T>,
}
impl<T> MeshHandle<T> {
    pub fn new(index: usize) -> Self {
        Self {
            index,
            marker: PhantomData,
        }
    }
}
