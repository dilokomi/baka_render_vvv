use super::{FrameInput, event::InputEventKind};
use crate::controller::Movement;
use communication::{KeyboardData, MouseData, MouseMode};
use glam::Vec2;
use std::time::Instant;

pub(super) struct InputState {
    keyboard: KeyboardData,
    mouse: MouseData,
    movement: Movement,
}

impl InputState {
    pub(super) fn new(now: Instant) -> Self {
        Self {
            keyboard: KeyboardData::new(now),
            mouse: MouseData::default(),
            movement: Movement::new(now),
        }
    }

    fn heading_delta(&self) -> f32 {
        if self.mouse.is_relative() { self.mouse.delta.x } else { 0.0 }
    }

    pub(super) fn apply(&mut self, kind: InputEventKind, now: Instant) {
        match kind {
            InputEventKind::Key { key, pressed } => {
                if self.keyboard.set(key, pressed, now) {
                    self.movement
                        .key_changed(key, self.keyboard.pressed_keys(), now, self.heading_delta());
                }
            }
            InputEventKind::MouseRelative { delta } => {
                if delta.x != 0.0 {
                    self.movement.accumulate(now, self.heading_delta());
                }
                self.mouse.mode = MouseMode::Relative;
                self.mouse.delta += delta;
            }
            InputEventKind::MouseAbsolute { position, delta } => {
                self.mouse.mode = MouseMode::Absolute(position);
                self.mouse.delta += delta;
            }
            InputEventKind::SetMouseMode(mode) => {
                self.movement.finish_segment(now, self.heading_delta());
                self.mouse = MouseData { mode, delta: Vec2::ZERO };
            }
            InputEventKind::Clear => {
                self.keyboard.clear(now);
                self.movement = Movement::new(now);
                self.mouse.delta = Vec2::ZERO;
            }
        }
    }

    pub(super) fn consume(&mut self, output: &mut FrameInput, now: Instant) {
        output.movement_delta = self.movement.consume(now, self.heading_delta());
        self.keyboard.consume(&mut output.keys, now);
        output.mouse = self.mouse;
        self.mouse.delta = Vec2::ZERO;
    }

    pub(super) fn reset_statistics(&mut self, now: Instant) {
        self.keyboard.reset_statistics(now);
        self.mouse.delta = Vec2::ZERO;
        self.movement.reset_statistics(now);
    }
}
