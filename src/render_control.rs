use sdl3::{
    keyboard::{Keycode, Mod},
    mouse::MouseUtil,
    video::Window,
};
use std::sync::{
    Mutex,
    atomic::{AtomicBool, Ordering},
};

// 持续按键状态跨帧保留，相对鼠标位移在读取后清零。
#[derive(Default)]
pub(super) struct InputState {
    pub(super) mouse_delta: (f32, f32),
    keys: Vec<Keycode>,
}

impl InputState {
    pub(super) fn is_pressed(&self, key: Keycode) -> bool {
        self.keys.contains(&key)
    }
}

#[derive(Default)]
pub(super) struct RenderControl {
    input: Mutex<InputState>,
    backend_toggle: AtomicBool,
}

impl RenderControl {
    pub(super) fn handle_key_down_event(&self, key: Keycode, _keymod: Mod, repeat: bool, mouse: &MouseUtil, window: &Window) {
        if repeat {
            return;
        }
        if key == Keycode::F5 {
            let enabled = !mouse.relative_mouse_mode(window);
            mouse.set_relative_mouse_mode(window, enabled);
            self.clear_motion();
            if mouse.relative_mouse_mode(window) != enabled {
                tracing::warn!("Failed to switch relative mouse mode: {}", sdl3::get_error());
            }
            return;
        }
        self.set_key(key, true);
        if key == Keycode::F6 {
            self.request_backend_toggle();
        }
    }

    pub(super) fn request_backend_toggle(&self) {
        // 同一帧内的两次切换相互抵消。
        self.backend_toggle.fetch_xor(true, Ordering::Relaxed);
    }

    pub(super) fn take_backend_toggle(&self) -> bool {
        self.backend_toggle.swap(false, Ordering::Relaxed)
    }

    fn clear_motion(&self) {
        self.input.lock().unwrap().mouse_delta = (0.0, 0.0);
    }

    pub(super) fn add_motion(&self, dx: f32, dy: f32) {
        let mut input = self.input.lock().unwrap();
        input.mouse_delta.0 += dx;
        input.mouse_delta.1 += dy;
    }

    pub(super) fn set_key(&self, key: Keycode, down: bool) {
        let mut input = self.input.lock().unwrap();
        if down {
            if !input.is_pressed(key) {
                input.keys.push(key);
            }
        } else if let Some(index) = input.keys.iter().position(|&pressed| pressed == key) {
            input.keys.swap_remove(index);
        }
    }

    pub(super) fn clear_input(&self) {
        let mut input = self.input.lock().unwrap();
        input.mouse_delta = (0.0, 0.0);
        input.keys.clear();
    }

    pub(super) fn sample_input(&self, snapshot: &mut InputState) {
        let mut input = self.input.lock().unwrap();
        snapshot.keys.clone_from(&input.keys);
        snapshot.mouse_delta = std::mem::take(&mut input.mouse_delta);
    }
}
