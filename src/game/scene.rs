use crate::communication::{MeshData, Vertex};
use glam::{Vec2, Vec3};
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

pub(crate) const QUAD: MeshData<'static> = MeshData {
    vertices: &VERTICES,
    indices: &INDICES,
};

pub(super) fn quad_rotation(elapsed: std::time::Duration) -> glam::Mat4 {
    // 四边形以原点为中心,每 4 秒绕 Z 轴旋转一周.
    let phase = (elapsed.as_secs_f64() % 4.0) as f32;
    glam::Mat4::from_rotation_z(phase * std::f32::consts::FRAC_PI_2)
}
