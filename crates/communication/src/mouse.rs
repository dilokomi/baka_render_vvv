use glam::Vec2;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum MouseMode {
    #[default]
    Relative,
    /// 窗口内的鼠标坐标。
    Absolute(Vec2),
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MouseData {
    pub mode: MouseMode,
    pub delta: Vec2,
}

impl MouseData {
    pub fn is_relative(&self) -> bool {
        matches!(self.mode, MouseMode::Relative)
    }

    pub fn position(&self) -> Option<Vec2> {
        match self.mode {
            MouseMode::Relative => None,
            MouseMode::Absolute(position) => Some(position),
        }
    }
}
