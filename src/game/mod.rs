mod camera;
mod controller;
mod input;
pub(crate) use input::{FrameInput, InputProcessor};
mod scene;

use crate::{
    communication::{RenderCamera, RenderScene},
    renderer::Renderer,
};
use camera::Camera;
use std::time::Duration;

pub(crate) struct Game {
    camera: Camera,
    //
    quads: Vec<scene::Quad>,
    elapsed: Duration,
}
impl Game {
    pub(crate) fn new(renderer: &mut Renderer) -> Self {
        Self {
            camera: Camera::default(),
            quads: scene::grid(renderer),
            elapsed: Duration::ZERO,
        }
    }

    pub(crate) fn update(&mut self, input: &FrameInput, elapsed: Duration) {
        controller::update(&mut self.camera, input);
        self.elapsed = elapsed;
    }

    pub(crate) fn extract_render_scene(&self, scene: &mut RenderScene) {
        scene.camera = RenderCamera {
            view: self.camera.view_matrix(),
            fov_y: 45f32.to_radians(),
            near: 0.1,
            far: 100.0,
        };
        scene.clear();
        for (i, quad) in self.quads.iter().enumerate() {
            quad.draw(scene, scene::transform(i, self.elapsed));
        }
    }
}
