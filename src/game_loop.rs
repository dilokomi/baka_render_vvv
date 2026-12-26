//! 主线程通过 `watch<WindowState>` 发布窗口状态和退出请求.
//!
//! 访问 SDL 窗口时需通过 [`communication::WindowProxy::run_sync`] 同步调用主线程.
//! 调用前须释放窗口快照的借用

use communication::{RenderControl, RenderScene, WindowProxy, WindowState};
use game::{FrameInput, Game, InputProcessor};
use std::time::Instant;
use tokio::{runtime::Handle, sync::watch};
use vulkan_renderer::VulkanRenderer;

pub(crate) fn run(
    mut windows: watch::Receiver<WindowState>,
    proxy: WindowProxy,
    mut processor: InputProcessor,
    control: &RenderControl,
) {
    let Some((initial, _)) = next_window_state(&mut windows) else {
        return;
    };
    let mut renderer = VulkanRenderer::new(&initial, proxy);
    let mut game = Game::new(&mut renderer);
    let mut scene = RenderScene::default();
    let mut input = FrameInput::default();
    let start = Instant::now();
    while let Some((state, resumed)) = next_window_state(&mut windows) {
        if resumed {
            // 窗口不可渲染时重置帧计时器和移动状态,避免暂停期间的输入被累计.
            renderer.reset_timing();
            processor.reset_statistics();
        }
        if control.take_backend_toggle() {
            renderer.toggle_backend();
        }
        let Some(frame) = renderer.begin_frame(&state) else {
            continue;
        };
        if frame.resumed {
            processor.reset_statistics();
        }
        //前置阻塞以尽可能晚地获取输入,减少输入延迟.
        processor.consume(&mut input);
        game.update(&input, start.elapsed());
        game.extract_render_scene(&mut scene);
        //控制帧数的sleep也发生在这一步
        frame.draw(&scene);
        game.finish_frame();
    }
    // BakaRender 在此线程销毁,直到清理结束主线程仍在泵送 SDL 事件.
}

/// 等待可渲染的窗口快照.收到退出请求或通道关闭时返回 `None`.
fn next_window_state(rx: &mut watch::Receiver<WindowState>) -> Option<(WindowState, bool)> {
    let mut resumed = false;
    loop {
        let state = *rx.borrow_and_update();
        rx.has_changed().ok()?;
        if state.should_render() {
            return Some((state, resumed));
        }
        Handle::current().block_on(rx.changed()).ok()?;
        resumed = true;
    }
}
