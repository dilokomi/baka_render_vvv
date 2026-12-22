use super::controller::Movement;
use crate::communication::{InputHandler, KeyState, KeyboardData, Keycode, MouseData};
use glam::{Vec2, Vec3};
use std::{
    sync::Mutex,
    time::{Duration, Instant},
};

/// 自上次采样以来累计的输入增量.
#[derive(Default)]
pub(crate) struct FrameInput {
    pub keys: Vec<KeyState>,
    pub mouse: MouseData,
    /// 考虑到按键时间的移动向量,尚未乘移动速度.
    pub movement_delta: Vec3,
}

impl FrameInput {
    pub fn key(&self, key: Keycode) -> Option<&KeyState> {
        self.keys.iter().find(|state| state.key == key)
    }

    pub fn is_pressed(&self, key: Keycode) -> bool {
        self.key(key).is_some_and(|state| state.pressed)
    }

    pub fn duration(&self, key: Keycode) -> Duration {
        self.key(key).map_or(Duration::ZERO, |state| state.duration)
    }

    pub fn press_count(&self, key: Keycode) -> u32 {
        self.key(key).map_or(0, |state| state.press_count)
    }
}

struct InputState {
    keyboard: KeyboardData,
    mouse: MouseData,
    movement: Movement,
}

impl InputState {
    fn new(now: Instant) -> Self {
        Self {
            keyboard: KeyboardData::new(now),
            mouse: MouseData::default(),
            movement: Movement::new(now),
        }
    }

    fn heading_delta(&self) -> f32 {
        if self.mouse.position.is_none() {
            self.mouse.delta.x
        } else {
            0.0
        }
    }

    fn set_key(&mut self, key: Keycode, pressed: bool, now: Instant) {
        if self.keyboard.set(key, pressed, now) {
            self.movement
                .key_changed(key, self.keyboard.pressed_keys(), now, self.heading_delta());
        }
    }

    fn mouse_motion(&mut self, position: Option<Vec2>, delta: Vec2, now: Instant) {
        if position.is_none() && delta.x != 0.0 {
            self.movement.accumulate(now, self.heading_delta());
        }
        self.mouse.position = position;
        self.mouse.delta += delta;
    }

    fn consume(&mut self, output: &mut FrameInput, now: Instant) {
        output.movement_delta = self.movement.consume(now, self.heading_delta());
        self.keyboard.consume(&mut output.keys, now);
        output.mouse = self.mouse;
        self.mouse.delta = Vec2::ZERO;
    }
}

/// SDL 事件与工作线程采样共用一把锁，按获得锁后的时间结算。
pub(crate) struct InputProcessor {
    state: Mutex<InputState>,
}

impl Default for InputProcessor {
    fn default() -> Self {
        Self {
            state: Mutex::new(InputState::new(Instant::now())),
        }
    }
}

impl InputHandler for InputProcessor {
    fn set_key(&self, key: Keycode, pressed: bool) {
        self.state.lock().unwrap().set_key(key, pressed, Instant::now());
    }

    fn mouse_motion(&self, position: Option<Vec2>, delta: Vec2) {
        self.state.lock().unwrap().mouse_motion(position, delta, Instant::now());
    }

    fn reset_mouse(&self, position: Option<Vec2>) {
        let mut state = self.state.lock().unwrap();
        let dx = state.heading_delta();
        state.movement.accumulate(Instant::now(), dx);
        state.mouse = MouseData {
            position,
            delta: Vec2::ZERO,
        };
    }

    fn clear(&self) {
        let mut state = self.state.lock().unwrap();
        let now = Instant::now();
        state.keyboard.clear(now);
        state.movement = Movement::new(now);
        state.mouse.delta = Vec2::ZERO;
    }
}

impl InputProcessor {
    pub fn consume(&self, output: &mut FrameInput) {
        self.state.lock().unwrap().consume(output, Instant::now());
    }

    pub fn is_pressed(&self, key: Keycode) -> bool {
        self.state.lock().unwrap().keyboard.pressed_keys().any(|k| k == key)
    }

    pub fn position(&self) -> Option<Vec2> {
        self.state.lock().unwrap().mouse.position
    }

    pub fn release_all(&self) {
        let mut state = self.state.lock().unwrap();
        let now = Instant::now();
        let dx = state.heading_delta();
        state.movement.release_all(now, dx);
        state.keyboard.release_all(now);
    }

    pub fn reset_statistics(&self) {
        let mut state = self.state.lock().unwrap();
        let now = Instant::now();
        state.keyboard.reset_statistics(now);
        state.mouse.delta = Vec2::ZERO;
        state.movement.reset_statistics(now);
    }
}
