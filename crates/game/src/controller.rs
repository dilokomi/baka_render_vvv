use super::{FrameInput, camera::Camera};
use communication::Keycode;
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
    segment_start: Instant,
    last_update: Instant,
    // 同一移动方向内，按时间加权的水平转角正弦和余弦。
    sum_sin: f32,
    sum_cos: f32,
}

impl Movement {
    pub fn new(now: Instant) -> Self {
        Self {
            direction: Vec3::ZERO,
            delta: Vec3::ZERO,
            segment_start: now,
            last_update: now,
            sum_sin: 0.0,
            sum_cos: 0.0,
        }
    }

    pub fn key_changed(&mut self, key: Keycode, pressed: impl Iterator<Item = Keycode>, now: Instant, dx: f32) {
        if key_axis(key) == Vec3::ZERO {
            return;
        }
        // 先用旧方向结算，再切换到新按键组合。
        self.finish_segment(now, dx);
        self.direction = pressed.map(key_axis).sum::<Vec3>().normalize_or_zero();
    }

    pub fn accumulate(&mut self, now: Instant, dx: f32) {
        debug_assert!(now >= self.last_update);
        // 水平转向不影响垂直位移，Y 分量在整段结束时统一计算。
        if self.direction.x == 0.0 && self.direction.z == 0.0 {
            return;
        }
        let dt = (now - self.last_update).as_secs_f32();
        self.last_update = now;
        if dx == 0.0 {
            self.sum_cos = self.sum_cos.algebraic_add(dt);
            return;
        }
        let (sin, cos) = dx.algebraic_mul(-MOUSE_SENSITIVITY).sin_cos();
        self.sum_sin = self.sum_sin.algebraic_add(sin.algebraic_mul(dt));
        self.sum_cos = self.sum_cos.algebraic_add(cos.algebraic_mul(dt));
    }

    pub fn finish_segment(&mut self, now: Instant, dx: f32) {
        self.accumulate(now, dx);
        let dir = self.direction;
        let (s, c) = (self.sum_sin, self.sum_cos);
        // 绕 Y 轴旋转，将固定的方向分量提到时间积分之外。
        self.delta += Vec3::new(
            dir.x.algebraic_mul(c).algebraic_add(dir.z.algebraic_mul(s)),
            dir.y.algebraic_mul((now - self.segment_start).as_secs_f32()),
            dir.z.algebraic_mul(c).algebraic_sub(dir.x.algebraic_mul(s)),
        );
        self.reset_segment(now);
    }

    fn reset_segment(&mut self, now: Instant) {
        self.segment_start = now;
        self.last_update = now;
        self.sum_sin = 0.0;
        self.sum_cos = 0.0;
    }

    pub fn consume(&mut self, now: Instant, dx: f32) -> Vec3 {
        self.finish_segment(now, dx);
        std::mem::take(&mut self.delta)
    }

    pub fn reset_statistics(&mut self, now: Instant) {
        self.delta = Vec3::ZERO;
        self.reset_segment(now);
    }
}

pub(super) fn update(camera: &mut Camera, input: &FrameInput) {
    let heading = heading(camera);
    // 位移已包含采样期间的转向,只应用采样开始时的水平朝向.
    camera.position += heading * input.movement_delta * MOVE_SPEED;
    let delta = input.mouse.delta;
    if input.mouse.is_relative() && delta != glam::Vec2::ZERO {
        rotate_view(camera, heading, delta.x, delta.y);
    }
}
