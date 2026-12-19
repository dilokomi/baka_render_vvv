use crate::camera::mouse_heading_delta;
use glam::Vec3;
use sdl3::{keyboard::Keycode, mouse::MouseUtil, video::Window};
use std::sync::{
    Mutex,
    atomic::{AtomicBool, Ordering},
};
use std::time::{Duration, Instant};

fn axis(positive: bool, negative: bool) -> f32 {
    (positive as i8 - negative as i8) as f32
}

fn is_movement_key(key: Keycode) -> bool {
    matches!(
        key,
        Keycode::W | Keycode::A | Keycode::S | Keycode::D | Keycode::Space | Keycode::LShift
    )
}

// 持续按键跨帧保留，鼠标和键盘的累计位移在采样后清零。
pub(super) struct InputState {
    pub(super) mouse_delta: (f32, f32),
    /// 考虑到按键时间的移动向量，尚未乘移动速度。
    pub(super) movement_delta: Vec3,
    keys: Vec<Keycode>,
    last_movement_update: Instant,
}

impl Default for InputState {
    fn default() -> Self {
        Self {
            mouse_delta: (0.0, 0.0),
            movement_delta: Vec3::ZERO,
            keys: Vec::new(),
            last_movement_update: Instant::now(),
        }
    }
}

impl InputState {
    pub(super) fn is_pressed(&self, key: Keycode) -> bool {
        self.keys.contains(&key)
    }

    fn movement_direction(&self) -> Vec3 {
        Vec3::NEG_Z * axis(self.is_pressed(Keycode::W), self.is_pressed(Keycode::S))
            + Vec3::X * axis(self.is_pressed(Keycode::D), self.is_pressed(Keycode::A))
            + Vec3::Y * axis(self.is_pressed(Keycode::Space), self.is_pressed(Keycode::LShift))
    }

    fn movement_for(&self, elapsed: Duration) -> Vec3 {
        let movement = self.movement_direction().normalize_or_zero() * elapsed.as_secs_f32();
        if self.mouse_delta.0 == 0.0 || movement == Vec3::ZERO {
            return movement;
        }
        mouse_heading_delta(self.mouse_delta.0) * movement
    }

    fn accumulate_movement(&mut self) {
        let now = Instant::now();
        self.movement_delta += self.movement_for(now - self.last_movement_update);
        self.last_movement_update = now;
    }

    fn set_key(&mut self, key: Keycode, down: bool) {
        let index = self.keys.iter().position(|&pressed| pressed == key);
        if index.is_some() == down {
            return;
        }
        // 按键变化前先结算旧组合，避免把新状态应用到整个帧间隔。
        if is_movement_key(key) {
            self.accumulate_movement();
        }
        if let Some(index) = index {
            self.keys.swap_remove(index);
        } else {
            self.keys.push(key);
        }
    }

    fn reset_movement(&mut self) {
        self.movement_delta = Vec3::ZERO;
        self.last_movement_update = Instant::now();
    }

    fn sample_into(&mut self, snapshot: &mut Self) {
        self.accumulate_movement();
        snapshot.keys.clone_from(&self.keys);
        snapshot.last_movement_update = self.last_movement_update;
        snapshot.mouse_delta = std::mem::take(&mut self.mouse_delta);
        snapshot.movement_delta = std::mem::take(&mut self.movement_delta);
    }
}

#[derive(Default)]
pub(super) struct RenderControl {
    input: Mutex<InputState>,
    backend_toggle: AtomicBool,
}

impl RenderControl {
    pub(super) fn handle_key_down_event(&self, key: Keycode, repeat: bool, mouse: &MouseUtil, window: &Window) {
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
        self.backend_toggle.fetch_xor(true, Ordering::Relaxed);
    }

    pub(super) fn take_backend_toggle(&self) -> bool {
        self.backend_toggle.swap(false, Ordering::Relaxed)
    }

    fn clear_motion(&self) {
        let mut input = self.input.lock().unwrap();
        input.accumulate_movement();
        input.mouse_delta = (0.0, 0.0);
    }

    pub(super) fn add_motion(&self, dx: f32, dy: f32) {
        let mut input = self.input.lock().unwrap();
        if dx != 0.0 {
            input.accumulate_movement();
        }
        input.mouse_delta.0 += dx;
        input.mouse_delta.1 += dy;
    }

    /// 更新按键状态。移动键发生变化时，先按原按键组合累计移动量。
    ///
    /// SDL 事件时间戳与 Rust 的 [`Instant`] 未必共用时间原点。为避免回溯已结算的移动量，
    /// 统一以处理事件时的 [`Instant::now`] 为准。主线程应及时处理 SDL 事件，避免阻塞影响按键时长。
    pub(super) fn set_key(&self, key: Keycode, down: bool) {
        let mut input = self.input.lock().unwrap();
        input.set_key(key, down);
    }

    pub(super) fn clear_input(&self) {
        let mut input = self.input.lock().unwrap();
        input.mouse_delta = (0.0, 0.0);
        input.keys.clear();
        input.reset_movement();
    }

    pub(super) fn reset_movement(&self) {
        let mut input = self.input.lock().unwrap();
        input.reset_movement();
    }

    /// 将本次输入写入 `snapshot`，复用其中的按键缓冲区。
    pub(super) fn sample_input(&self, snapshot: &mut InputState) {
        let mut input = self.input.lock().unwrap();
        input.sample_into(snapshot);
    }
}
