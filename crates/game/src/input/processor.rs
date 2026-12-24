use super::{FrameInput, event::InputEvent, state::InputState};
use std::{sync::mpsc::Receiver, time::Instant};

pub struct InputProcessor {
    receiver: Receiver<InputEvent>,
    state: InputState,
    last_sample: Instant,
}

impl InputProcessor {
    pub(super) fn new(receiver: Receiver<InputEvent>) -> Self {
        let now = Instant::now();
        Self {
            receiver,
            state: InputState::new(now),
            last_sample: now,
        }
    }

    fn process_events(&mut self) {
        while let Ok(event) = self.receiver.try_recv() {
            //避免发送端获取时间戳之后入队之前采样
            self.state.apply(event.kind, event.time.max(self.last_sample));
        }
    }

    pub fn consume(&mut self, output: &mut FrameInput) {
        self.process_events();
        let now = Instant::now();
        self.state.consume(output, now);
        self.last_sample = now;
    }

    pub fn reset_statistics(&mut self) {
        self.process_events();
        let now = Instant::now();
        self.state.reset_statistics(now);
        self.last_sample = now;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::{event::InputEventKind, input_channel};
    use communication::{InputHandler, Keycode, MouseMode};
    use glam::{Vec2, Vec3};
    use std::time::Duration;

    fn key(time: Instant, pressed: bool) -> InputEvent {
        InputEvent {
            time,
            kind: InputEventKind::Key {
                key: Keycode::W,
                pressed,
            },
        }
    }

    #[test]
    fn late_press_and_release_use_previous_sample_boundary() {
        let (tx, mut rx) = input_channel();
        let mut frame = FrameInput::default();
        let old = rx.last_sample;
        rx.consume(&mut frame);
        let start = rx.last_sample;
        tx.sender.send(key(old, true)).unwrap();
        rx.consume(&mut frame);
        assert_eq!(frame.duration(Keycode::W), rx.last_sample - start);
        assert_eq!(frame.press_count(Keycode::W), 1);
        tx.sender.send(key(start, false)).unwrap();
        rx.consume(&mut frame);
        assert!(!frame.is_pressed(Keycode::W));
        assert_eq!(frame.duration(Keycode::W), Duration::ZERO);
        assert_eq!(frame.movement_delta, Vec3::ZERO);
    }

    #[test]
    fn turning_splits_motion_and_equal_timestamps_keep_fifo_order() {
        let t = Instant::now();
        let mut state = InputState::new(t);
        let mut frame = FrameInput::default();
        let mid = t + Duration::from_millis(5);
        let end = mid + Duration::from_millis(5);
        state.apply(key(t, true).kind, t);
        state.apply(
            InputEventKind::MouseRelative {
                delta: Vec2::new(900.0, 0.0),
            },
            mid,
        );
        state.apply(key(end, false).kind, end);
        state.apply(key(end, true).kind, end);
        state.consume(&mut frame, end);
        assert_eq!(frame.duration(Keycode::W), Duration::from_millis(10));
        assert_eq!(frame.press_count(Keycode::W), 2);
        assert!(frame.is_pressed(Keycode::W));
        assert!(frame.movement_delta.abs_diff_eq(Vec3::new(0.005, 0.0, -0.005), 1e-7));
    }

    #[test]
    fn reset_preserves_held_keys_and_clear_discards_motion() {
        let (mut tx, mut rx) = input_channel();
        let mut frame = FrameInput::default();
        tx.set_key(Keycode::W, true);
        tx.mouse_relative(Vec2::ONE);
        rx.reset_statistics();
        let resumed = rx.last_sample;
        rx.consume(&mut frame);
        assert!(frame.is_pressed(Keycode::W));
        assert_eq!(frame.press_count(Keycode::W), 0);
        assert_eq!(frame.duration(Keycode::W), rx.last_sample - resumed);
        assert_eq!(frame.mouse.delta, Vec2::ZERO);
        tx.mouse_relative(Vec2::ONE);
        tx.clear();
        rx.consume(&mut frame);
        assert!(frame.keys.is_empty());
        assert_eq!(frame.movement_delta, Vec3::ZERO);
        assert_eq!(frame.mouse.delta, Vec2::ZERO);
    }

    #[test]
    fn mode_switch_discards_old_delta_and_disconnect_is_safe() {
        let (mut tx, mut rx) = input_channel();
        let mut frame = FrameInput::default();
        tx.mouse_relative(Vec2::ONE);
        tx.set_mouse_mode(MouseMode::Absolute(Vec2::ZERO));
        tx.mouse_absolute(Vec2::ONE, Vec2::X);
        rx.consume(&mut frame);
        assert_eq!(frame.mouse.position(), Some(Vec2::ONE));
        assert_eq!(frame.mouse.delta, Vec2::X);
        drop(rx);
        tx.clear();
    }

    #[test]
    fn burst_from_another_thread_is_consumed_once() {
        let (mut tx, mut rx) = input_channel();
        let handle = std::thread::spawn(move || {
            for _ in 0..8000 {
                tx.mouse_relative(Vec2::X);
            }
        });
        let mut frame = FrameInput::default();
        rx.consume(&mut frame);
        let first = frame.mouse.delta;
        handle.join().unwrap();
        rx.consume(&mut frame);
        assert_eq!(first + frame.mouse.delta, Vec2::X * 8000.0);
        rx.consume(&mut frame);
        assert_eq!(frame.mouse.delta, Vec2::ZERO);
    }
}
