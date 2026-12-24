mod camera;
mod controller;
mod input;
pub use input::{FrameInput, InputProcessor, InputSender, input_channel};
mod scene;

use camera::Camera;
use communication::{RenderCamera, RenderScene, Renderer};
use std::time::Duration;

pub struct Game {
    camera: Camera,
    quads: Vec<scene::Quad>,
    elapsed: Duration,
}
impl Game {
    pub fn new<R: Renderer>(renderer: &mut R) -> Self {
        Self {
            camera: Camera::default(),
            quads: scene::grid(renderer),
            elapsed: Duration::ZERO,
        }
    }

    pub fn update(&mut self, input: &FrameInput, elapsed: Duration) {
        controller::update(&mut self.camera, input);
        self.elapsed = elapsed;
    }

    pub fn extract_render_scene(&self, scene: &mut RenderScene) {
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
