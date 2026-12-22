use glam::Vec2;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct MouseData {
    /// 窗口坐标，None 表示相对模式。
    pub position: Option<Vec2>,
    pub delta: Vec2,
}
