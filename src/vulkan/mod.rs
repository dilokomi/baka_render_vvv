pub mod render;
mod graphics_shader_backend;
use render::{Vertex};
use glam::{Vec2, Vec3};
pub const VERTEXS: [Vertex; 4] = [
    Vertex {
        pos: Vec2::new(-0.5, -0.5),
        color: Vec3::new(10.0, 0.0, 0.0),
    },
    Vertex {
        pos: Vec2::new(0.5, -0.5),
        color: Vec3::new(0.0, 10.0, 0.0),
    },
    Vertex {
        pos: Vec2::new(0.5, 0.5),
        color: Vec3::new(0.0, 0.0, 10.0),
    },
    Vertex {
        pos: Vec2::new(-0.5, 0.5),
        color: Vec3::new(10.0, 0.0, 10.0),
    },
];
pub const INDICES: [u16; 6] = [
    0, 1, 2, //
    2, 3, 0,
];