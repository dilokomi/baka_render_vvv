use crate::render_control::InputState;
use glam::{Mat4, Quat, Vec3};

const MOVE_SPEED: f32 = 2.0;
const MOUSE_SENSITIVITY: f32 = 0.1_f32.to_radians();

pub(super) fn mouse_heading_delta(dx: f32) -> Quat {
    Quat::from_rotation_y(-dx * MOUSE_SENSITIVITY)
}

///分开摄像机物体的角度和摄像机视角的角度
///俯仰180的角度限制取决于摄像头物体角度而不是世界角度
pub(super) struct Camera {
    position: Vec3,
    /// 机身相对于世界坐标系的姿态.
    body_rotation: Quat,
    /// 视角相对于机身的姿态.
    view_rotation: Quat,
}

impl Default for Camera {
    fn default() -> Self {
        // 从 (1, 1, 1) 看向原点.
        Self {
            position: Vec3::ONE,
            body_rotation: Quat::IDENTITY,
            view_rotation: Quat::from_rotation_y(std::f32::consts::FRAC_PI_4)
                * Quat::from_rotation_x((-Vec3::ONE.normalize().y).asin()),
        }
    }
}

impl Camera {
    fn heading(&self) -> Quat {
        // 无翻滚时,投影到四元数的 Y,W 分量即可分离水平旋转,直视上下时仍有效.
        let q = self.view_rotation;
        Quat::from_xyzw(0.0, q.y, 0.0, q.w).normalize()
    }

    fn rotate_view(&mut self, heading: Quat, dx: f32, dy: f32) {
        let local = heading.conjugate() * self.view_rotation;
        let tilt = Quat::from_xyzw(local.x, 0.0, 0.0, local.w).normalize();

        // 单次俯仰最多跨越 180°,防止大幅输入绕过上下限.
        let delta = (-dy * MOUSE_SENSITIVITY).clamp(-std::f32::consts::PI, std::f32::consts::PI);
        let mut tilt = tilt * Quat::from_rotation_x(delta);
        // x 和 w 分别为半角的正弦和余弦,|x| > w 表示超过 ±90°.
        if tilt.x.abs() > tilt.w {
            tilt = Quat::from_rotation_x(std::f32::consts::FRAC_PI_2.copysign(tilt.x));
        }
        self.view_rotation = (mouse_heading_delta(dx) * heading * tilt).normalize();
    }

    pub(super) fn update(&mut self, input: &InputState) {
        // 位移已包含采样期间的转向,只应用采样开始时的水平朝向.
        let heading = self.heading();
        self.position += self.body_rotation * (heading * input.movement_delta) * MOVE_SPEED;

        let (dx, dy) = input.mouse_delta;
        if dx != 0.0 || dy != 0.0 {
            self.rotate_view(heading, dx, dy);
        }
    }

    pub(super) fn view_matrix(&self) -> Mat4 {
        let world_rotation = self.body_rotation * self.view_rotation;
        Mat4::from_quat(world_rotation.conjugate()) * Mat4::from_translation(-self.position)
    }
}
