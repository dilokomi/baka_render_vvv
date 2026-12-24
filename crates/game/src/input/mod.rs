mod event;
mod processor;
mod sender;
mod state;

use communication::{KeyState, Keycode, MouseData};
use glam::Vec3;
pub use processor::InputProcessor;
pub use sender::InputSender;
use std::{sync::mpsc, time::Duration};

pub fn input_channel() -> (InputSender, InputProcessor) {
    let (sender, receiver) = mpsc::channel();
    (InputSender { sender }, InputProcessor::new(receiver))
}

/// 自上次采样以来累计的输入增量.
#[derive(Default)]
pub struct FrameInput {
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
