//! 事件、游戏和渲染器之间的公共数据与同步接口。
pub mod graphics;
mod input;
mod keyboard;
pub mod mesh;
mod mouse;
pub mod object;
mod render_control;
mod renderer;
mod scene;
mod window;

// 仅允许注册表生成的数据布局参与 GPU 上传和绘制。
mod sealed {
    pub trait Registered {}
}

pub use input::InputHandler;
pub use keyboard::{KeyState, KeyboardData, Keycode};
pub use mouse::{MouseData, MouseMode};
pub use render_control::RenderControl;
pub use renderer::Renderer;
pub use scene::{DrawItem, ObjectHandle, RenderCamera, RenderScene};
pub use window::{WindowProxy, WindowState};
