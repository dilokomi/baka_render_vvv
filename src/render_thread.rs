//! 主线程通过 `watch<WindowState>` 发布窗口状态和退出请求.
//!
//! 访问 SDL 窗口时需通过 [`crate::run_on_main_thread_sync`] 同步调用主线程.
//! 调用前须释放窗口快照的借用

use crate::render_control::{InputState, RenderControl};
use crate::{
    camera::Camera,
    frame_pacer::FramePacer,
    vulkan::{StageProgress, render::BakaRender},
    window_state::WindowState,
};
use ash::vk;
use std::{sync::Arc, thread};
use tokio::{runtime::Handle, sync::watch};

pub(super) fn spawn(window_rx: watch::Receiver<WindowState>, control: Arc<RenderControl>) -> thread::JoinHandle<()> {
    let runtime = Handle::current();
    thread::Builder::new()
        .name("render".into())
        .spawn(move || {
            // 进入主程序的 Runtime,管线预热仍使用同一组 Tokio 工作线程.
            let _guard = runtime.enter();
            run(window_rx, &control);
        })
        .expect("Failed to start the render thread")
}

/// 等待可渲染的窗口快照.收到退出请求或通道关闭时返回 `None`.
fn next_window_state(
    rx: &mut watch::Receiver<WindowState>,
    pacer: &mut FramePacer,
    control: &RenderControl,
) -> Option<WindowState> {
    loop {
        let state = *rx.borrow_and_update();
        if state.shutdown_requested || rx.has_changed().is_err() {
            return None;
        }
        if state.should_render() {
            return Some(state);
        }
        Handle::current().block_on(rx.changed()).ok()?;
        // 窗口不可渲染时重置帧计时器和移动状态,避免暂停期间的输入被累计.
        pacer.reset();
        control.reset_movement();
    }
}

/// 处理后端切换请求并准备交换链.初始编译未完成或交换链尚未就绪时返回 `false`,跳过本帧.
fn prepare_frame(
    renderer: &mut BakaRender,
    control: &RenderControl,
    window: &WindowState,
    last_progress: &mut Vec<StageProgress>,
    pacer: &mut FramePacer,
) -> bool {
    if control.take_backend_toggle() {
        renderer.switch_backend(!renderer.is_shader_object());
        last_progress.clear();
        pacer.reset();
    }
    if !renderer.initial_compilation_complete() {
        let progress = renderer.initial_compilation_progress();
        // TODO: 初始编译期间只绘制主界面,分别显示各阶段的 completed / total.
        if *last_progress != progress {
            tracing::debug!(?progress, "Initial compilation");
            *last_progress = progress;
        }
        thread::sleep(std::time::Duration::from_millis(16));
        pacer.reset();
        return false;
    }
    //这里会重建交换链
    renderer.ensure_swapchain_ready(window)
}

fn run(mut window_rx: watch::Receiver<WindowState>, control: &RenderControl) {
    let mut pacer = FramePacer::new();
    let Some(initial_window) = next_window_state(&mut window_rx, &mut pacer, control) else {
        return;
    };
    let mut renderer = BakaRender::new(&initial_window);
    pacer.reset();
    control.reset_movement();

    let mut camera = Camera::default();
    let mut frame_input = InputState::default();
    let mut last_progress = Vec::new();
    let _span = tracing::info_span!("render loop").entered();
    while let Some(state) = next_window_state(&mut window_rx, &mut pacer, control) {
        if !prepare_frame(&mut renderer, control, &state, &mut last_progress, &mut pacer) {
            continue;
        }

        //垂直同步时在这里阻塞
        //前置阻塞以尽可能晚地获取输入,减少输入延迟.
        match renderer.acquire_next_image() {
            Ok(frame) => {
                //传入mut而不是自己获取输出,避免重复堆分配
                control.sample_input(&mut frame_input);
                camera.update(&frame_input);
                frame.draw(camera.view_matrix());
                //控制帧数的sleep也发生在这一步
                pacer.finish_frame();
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR | vk::Result::TIMEOUT) => continue,
            Err(e) => panic!("Failed to acquire the next image: {e:?}"),
        }
    }
    // BakaRender 在此线程销毁,直到清理结束主线程仍在泵送 SDL 事件.
}
