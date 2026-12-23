use glam::{Mat4, Quat, Vec3};
pub(super) struct Camera {
    pub(super) position: Vec3,
    /// 视角相对于世界坐标系的姿态,俯仰范围为 ±90°.
    pub(super) view_rotation: Quat,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            position: Vec3::Z * 5.0,
            view_rotation: Quat::IDENTITY,
        }
    }
}

impl Camera {
    pub(super) fn view_matrix(&self) -> Mat4 {
        Mat4::from_quat(self.view_rotation.conjugate()) * Mat4::from_translation(-self.position)
    }
}
