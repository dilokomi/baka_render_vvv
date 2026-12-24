use communication::{Keycode, MouseMode};
use glam::Vec2;
use std::time::Instant;

#[derive(Clone, Copy, Debug)]
pub(super) struct InputEvent {
    pub time: Instant,
    pub kind: InputEventKind,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum InputEventKind {
    Key { key: Keycode, pressed: bool },
    MouseRelative { delta: Vec2 },
    MouseAbsolute { position: Vec2, delta: Vec2 },
    SetMouseMode(MouseMode),
    Clear,
}
