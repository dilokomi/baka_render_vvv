use super::EventLoop;
use communication::{InputHandler, Keycode, MouseMode, RenderControl};
use glam::Vec2;
use sdl3::event::Event;

impl EventLoop {
    pub(super) fn sync_mouse_mode(&self, input: &mut impl InputHandler) {
        let mode = if self.mouse.relative_mouse_mode(&self.window) {
            MouseMode::Relative
        } else {
            let state = self.pump.mouse_state();
            MouseMode::Absolute(Vec2::new(state.x(), state.y()))
        };
        input.set_mouse_mode(mode);
    }

    pub(super) fn handle_input(&self, event: Event, input: &mut impl InputHandler, control: &RenderControl) {
        match event {
            Event::MouseMotion { x, y, xrel, yrel, .. } if self.window.has_input_focus() && !self.window.is_minimized() => {
                let delta = Vec2::new(xrel, yrel);
                if self.mouse.relative_mouse_mode(&self.window) {
                    input.mouse_relative(delta);
                } else {
                    input.mouse_absolute(Vec2::new(x, y), delta);
                }
            }
            Event::KeyDown {
                keycode: Some(key),
                repeat: false,
                ..
            } => {
                input.set_key(key, true);
                match key {
                    Keycode::F5 => {
                        let enabled = !self.mouse.relative_mouse_mode(&self.window);
                        self.mouse.set_relative_mouse_mode(&self.window, enabled);
                        self.sync_mouse_mode(input);
                        if self.mouse.relative_mouse_mode(&self.window) != enabled {
                            tracing::warn!("Failed to switch relative mouse mode: {}", sdl3::get_error());
                        }
                    }
                    Keycode::F6 => control.request_backend_toggle(),
                    _ => {}
                }
            }
            Event::KeyUp { keycode: Some(key), .. } => input.set_key(key, false),
            _ => {}
        }
    }
}
