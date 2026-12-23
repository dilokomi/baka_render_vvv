//! 事件、游戏和渲染器之间的公共数据与同步接口。
pub(crate) mod graphics;
mod input;
mod keyboard;
pub(crate) mod mesh;
mod mouse;
pub(crate) mod object;
mod render_control;
mod scene;
mod window;

pub(crate) use input::InputHandler;
pub(crate) use keyboard::{KeyState, KeyboardData, Keycode};
pub(crate) use mouse::MouseData;
pub(crate) use render_control::RenderControl;
pub(crate) use scene::{RenderCamera, RenderScene};
pub(crate) use window::{WindowProxy, WindowReceiver, WindowSender, WindowState, window_channel};
