mod camera;
mod controller;
mod input;
pub(crate) use input::{FrameInput, InputProcessor};
mod scene;

use crate::communication::{MeshHandle, RenderCamera, RenderObject, RenderScene};
use camera::Camera;
use glam::Mat4;
pub(crate) use scene::QUAD;
use std::time::Duration;

pub(crate) struct Game {
    camera: Camera,
    quad: MeshHandle,
    rotation: Mat4,
}

impl Game {
    pub(crate) fn new(quad: MeshHandle) -> Self {
        Self {
            camera: Camera::default(),
            quad,
            rotation: Mat4::IDENTITY,
        }
    }

    pub(crate) fn update(&mut self, input: &FrameInput, elapsed: Duration) {
        controller::update(&mut self.camera, input);
        self.rotation = scene::quad_rotation(elapsed);
    }

    pub(crate) fn extract_render_scene(&self, scene: &mut RenderScene) {
        scene.camera = RenderCamera {
            view: self.camera.view_matrix(),
            fov_y: 45f32.to_radians(),
            near: 0.1,
            far: 10.0,
        };
        scene.objects.clear();
        scene.objects.push(RenderObject {
            mesh: self.quad,
            transform: self.rotation,
        });
    }
}
