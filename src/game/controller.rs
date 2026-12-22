use super::{FrameInput, camera::Camera};
use crate::communication::Keycode;
use glam::{Quat, Vec3};
use std::time::Instant;

const MOVE_SPEED: f32 = 2.0;
const MOUSE_SENSITIVITY: f32 = 0.1_f32.to_radians();

fn mouse_heading_delta(dx: f32) -> Quat {
    Quat::from_rotation_y(-dx * MOUSE_SENSITIVITY)
}

fn heading(camera: &Camera) -> Quat {
    // 无翻滚时,投影到四元数的 Y,W 分量即可分离水平旋转,直视上下时仍有效.
    let q = camera.view_rotation;
    Quat::from_xyzw(0.0, q.y, 0.0, q.w).normalize()
}

fn rotate_view(camera: &mut Camera, heading: Quat, dx: f32, dy: f32) {
    let local = heading.conjugate() * camera.view_rotation;
    let tilt = Quat::from_xyzw(local.x, 0.0, 0.0, local.w).normalize();

    // 单次俯仰最多跨越 180°,防止大幅输入绕过上下限.
    let delta = (-dy * MOUSE_SENSITIVITY).clamp(-std::f32::consts::PI, std::f32::consts::PI);
    let mut tilt = tilt * Quat::from_rotation_x(delta);
    // x 和 w 分别为半角的正弦和余弦,|x| > w 表示超过 ±90°.
    if tilt.x.abs() > tilt.w {
        tilt = Quat::from_rotation_x(std::f32::consts::FRAC_PI_2.copysign(tilt.x));
    }
    camera.view_rotation = (mouse_heading_delta(dx) * heading * tilt).normalize();
}

fn key_axis(key: Keycode) -> Vec3 {
    match key {
        Keycode::W => Vec3::NEG_Z,
        Keycode::S => Vec3::Z,
        Keycode::A => Vec3::NEG_X,
        Keycode::D => Vec3::X,
        Keycode::Space => Vec3::Y,
        Keycode::LShift => Vec3::NEG_Y,
        _ => Vec3::ZERO,
    }
}

pub(super) struct Movement {
    ///当前按键决定的局部移动方向
    direction: Vec3,
    ///采样期间累计的局部位移,在 consume 时清零
    delta: Vec3,
    last_update: Instant,
}

impl Movement {
    pub fn new(now: Instant) -> Self {
        Self {
            direction: Vec3::ZERO,
            delta: Vec3::ZERO,
            last_update: now,
        }
    }

    pub fn key_changed(&mut self, key: Keycode, pressed: impl Iterator<Item = Keycode>, now: Instant, dx: f32) {
        if key_axis(key) == Vec3::ZERO {
            return;
        }
        // pressed 已经是新按键组合,但从 last_update 到 now 这段时间用的是旧组合.
        // direction 仍是按键变化前的局部方向，先结算再更新缓存。
        self.accumulate(now, dx);
        self.direction = pressed.map(key_axis).sum::<Vec3>().normalize_or_zero();
    }

    pub fn accumulate(&mut self, now: Instant, dx: f32) {
        let elapsed = now - self.last_update;
        self.last_update = now;
        if self.direction == Vec3::ZERO {
            return;
        }
        let movement = self.direction * elapsed.as_secs_f32();
        self.delta += if dx == 0.0 {
            movement
        } else {
            mouse_heading_delta(dx) * movement
        };
    }

    pub fn consume(&mut self, now: Instant, dx: f32) -> Vec3 {
        self.accumulate(now, dx);
        std::mem::take(&mut self.delta)
    }

    pub fn release_all(&mut self, now: Instant, dx: f32) {
        self.accumulate(now, dx);
        self.direction = Vec3::ZERO;
    }

    pub fn reset_statistics(&mut self, now: Instant) {
        self.delta = Vec3::ZERO;
        self.last_update = now;
    }
}

pub(super) fn update(camera: &mut Camera, input: &FrameInput) {
    let heading = heading(camera);
    // 位移已包含采样期间的转向,只应用采样开始时的水平朝向.
    camera.position += heading * input.movement_delta * MOVE_SPEED;
    let delta = input.mouse.delta;
    if input.mouse.position.is_none() && delta != glam::Vec2::ZERO {
        rotate_view(camera, heading, delta.x, delta.y);
    }
}
