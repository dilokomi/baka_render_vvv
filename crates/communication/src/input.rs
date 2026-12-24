use super::{Keycode, MouseMode};
use glam::Vec2;

pub trait InputHandler {
    fn set_key(&mut self, key: Keycode, pressed: bool);
    fn mouse_relative(&mut self, delta: Vec2);
    fn mouse_absolute(&mut self, position: Vec2, delta: Vec2);
    fn set_mouse_mode(&mut self, mode: MouseMode);
    fn clear(&mut self);
}
