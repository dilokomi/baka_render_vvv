use sdl3::keyboard::{Keycode, Mod};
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
    pub(super) fn pressed_keys(&self) -> &[Keycode] {
        &self.keys
    }
}

#[derive(Default)]
pub(super) struct RenderControl {
    input: Mutex<InputState>,
    backend_toggle: AtomicBool,
}

impl RenderControl {
    pub(super) fn handle_key_down_event(&self, key: Keycode, _keymod: Mod, repeat: bool) {
        if repeat {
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

    pub(super) fn add_motion(&self, dx: f32, dy: f32) {
        let mut input = self.input.lock().unwrap();
        input.mouse_delta.0 += dx;
        input.mouse_delta.1 += dy;
    }

    pub(super) fn set_key(&self, key: Keycode, down: bool) {
        let mut input = self.input.lock().unwrap();
        if down {
            if !input.pressed_keys().contains(&key) {
                input.keys.push(key);
            }
        } else if let Some(index) = input.pressed_keys().iter().position(|&pressed| pressed == key) {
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
