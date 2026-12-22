use super::MeshHandle;
use glam::Mat4;
#[derive(Default)]
pub(crate) struct RenderCamera {
    pub view: Mat4,
    pub fov_y: f32,
    pub near: f32,
    pub far: f32,
}

pub(crate) struct RenderObject {
    pub mesh: MeshHandle,
    pub transform: Mat4,
}

#[derive(Default)]
pub(crate) struct RenderScene {
    pub camera: RenderCamera,
    pub objects: Vec<RenderObject>,
}
