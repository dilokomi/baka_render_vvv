use super::Keycode;
use glam::Vec2;

pub(crate) trait InputHandler {
    fn set_key(&self, key: Keycode, pressed: bool);
    fn mouse_motion(&self, position: Option<Vec2>, delta: Vec2);
    fn reset_mouse(&self, position: Option<Vec2>);
    fn clear(&self);
}
