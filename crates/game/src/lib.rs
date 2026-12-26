mod camera;
mod controller;
mod input;
pub use input::{FrameInput, InputProcessor, InputSender, input_channel};
mod scene;

use camera::Camera;
use communication::{RenderCamera, RenderScene, Renderer};
use std::{num::NonZeroUsize, time::Duration};

struct Object {
    grid_index: usize,
    quad: scene::Quad,
    // 待删除列表下标加一，None 表示尚未登记。
    removal_index: Option<NonZeroUsize>,
}

pub struct Game {
    camera: Camera,
    objects: Vec<Object>,
    pending_removals: Vec<usize>,
    elapsed: Duration,
}
impl Game {
    pub fn new<R: Renderer>(renderer: &mut R) -> Self {
        Self {
            camera: Camera::default(),
            objects: scene::grid(renderer)
                .into_iter()
                .enumerate()
                .map(|(grid_index, quad)| Object {
                    grid_index,
                    quad,
                    removal_index: None,
                })
                .collect(),
            pending_removals: Vec::new(),
            elapsed: Duration::ZERO,
        }
    }

    /// 按当前下标登记删除，当前帧仍绘制该对象。
    pub fn remove_object(&mut self, index: usize) -> bool {
        let Some(object) = self.objects.get_mut(index) else {
            return false;
        };
        if object.removal_index.is_none() {
            self.pending_removals.push(index);
            object.removal_index = NonZeroUsize::new(self.pending_removals.len());
        }
        true
    }

    pub fn finish_frame(&mut self) {
        while let Some(index) = self.pending_removals.pop() {
            self.objects.swap_remove(index);
            // 若移入的末尾物体也已登记，修正它在待删除列表中的物体下标。
            if let Some(moved) = self.objects.get(index)
                && let Some(position) = moved.removal_index
            {
                self.pending_removals[position.get() - 1] = index;
            }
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
        for object in &self.objects {
            object.quad.draw(scene, scene::transform(object.grid_index, self.elapsed));
        }
    }
}
