use glam::{Mat4, Quat, Vec3};
pub(super) struct Camera {
    pub(super) position: Vec3,
    /// 视角相对于世界坐标系的姿态,俯仰范围为 ±90°.
    pub(super) view_rotation: Quat,
}

impl Default for Camera {
    fn default() -> Self {
        // 从 (1, 1, 1) 看向原点.
        Self {
            position: Vec3::ONE,
            view_rotation: Quat::from_rotation_y(std::f32::consts::FRAC_PI_4)
                * Quat::from_rotation_x((-Vec3::ONE.normalize().y).asin()),
        }
    }
}

impl Camera {
    pub(super) fn view_matrix(&self) -> Mat4 {
        Mat4::from_quat(self.view_rotation.conjugate()) * Mat4::from_translation(-self.position)
    }
}
