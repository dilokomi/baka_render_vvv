mod buffer;
mod context;
mod frame;
mod graphics_shader_backend;
mod image;
mod pipeline_layouts_manager;
pub(crate) use graphics_shader_backend::StageProgress;
pub(super) mod render;
mod swapchain;
mod uploader;
use glam::{Vec2, Vec3};
use render::Vertex;
const VERTICES: [Vertex; 4] = [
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
const INDICES: [u16; 6] = [
    0, 1, 2, //
    2, 3, 0,
];
