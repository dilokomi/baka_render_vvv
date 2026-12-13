mod graphics_shader_backend;
pub mod render;
mod swapchain;
use glam::{Vec2, Vec3};
use render::Vertex;
pub const VERTICES: [Vertex; 4] = [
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
