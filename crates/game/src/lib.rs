mod camera;
mod controller;
mod input;
pub use input::{FrameInput, InputProcessor, InputSender, input_channel};
mod scene;

use camera::Camera;
use communication::{RenderCamera, RenderScene, Renderer};
use std::time::Duration;

struct Object {
    grid_index: usize,
    quad: scene::Quad,
}

pub struct Game {
    camera: Camera,
    objects: Vec<Object>,
    elapsed: Duration,
}
impl Game {
    pub fn new<R: Renderer>(renderer: &mut R) -> Self {
        Self {
            camera: Camera::default(),
            objects: scene::grid(renderer)
                .into_iter()
                .enumerate()
                .map(|(grid_index, quad)| Object { grid_index, quad })
                .collect(),
            elapsed: Duration::ZERO,
        }
    }

    /// 按当前下标删除对象，末尾对象会移到空出的位置。
    pub fn remove_object(&mut self, index: usize) -> bool {
        if index >= self.objects.len() {
            return false;
        }
        self.objects.swap_remove(index);
        true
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
        for object in &self.objects {
            object.quad.draw(scene, scene::transform(object.grid_index, self.elapsed));
        }
    }
}
