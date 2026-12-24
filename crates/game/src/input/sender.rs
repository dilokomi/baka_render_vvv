use super::event::{InputEvent, InputEventKind};
use communication::{InputHandler, Keycode, MouseMode};
use glam::Vec2;
use std::{sync::mpsc::Sender, time::Instant};

/// 仅由 SDL 线程持有，保持取时与入队顺序一致。
pub struct InputSender {
    pub(super) sender: Sender<InputEvent>,
}

impl InputSender {
    fn send(&mut self, kind: InputEventKind) {
        // 游戏线程退出后 SDL 仍可能在处理事件。
        let _ = self.sender.send(InputEvent {
            time: Instant::now(),
            kind,
        });
    }
}

impl InputHandler for InputSender {
    fn set_key(&mut self, key: Keycode, pressed: bool) {
        self.send(InputEventKind::Key { key, pressed });
    }
    fn mouse_relative(&mut self, delta: Vec2) {
        self.send(InputEventKind::MouseRelative { delta });
    }
    fn mouse_absolute(&mut self, position: Vec2, delta: Vec2) {
        self.send(InputEventKind::MouseAbsolute { position, delta });
    }
    fn set_mouse_mode(&mut self, mode: MouseMode) {
        self.send(InputEventKind::SetMouseMode(mode));
    }
    fn clear(&mut self) {
        self.send(InputEventKind::Clear);
    }
}
