//主线程通过 `watch<WindowState>` 发布窗口状态和退出请求。
//渲染线程需要访问 SDL 窗口时使用 `run_on_main_thread_sync`，不能在回调期间持有窗口状态的借用。
//禁止在主线程阻塞等待渲染线程。
use crate::window_state::InputState;
use crate::{frame_pacer::FramePacer, vulkan::render::BakaRender, window_state::WindowState};
use ash::vk;
use std::{sync::Arc, thread};
use tokio::{runtime::Handle, sync::watch};

pub(super) fn spawn(window_rx: watch::Receiver<WindowState>, input: Arc<InputState>) -> thread::JoinHandle<()> {
    let runtime = Handle::current();
    thread::Builder::new()
        .name("render".into())
        .spawn(move || {
            // 进入主程序的 Runtime，管线预热仍使用同一组 Tokio 工作线程。
            let _guard = runtime.enter();
            run(window_rx, &input);
        })
        .expect("Failed to start the render thread")
}

// 复制快照后立即释放 watch 借用，不持锁等待主线程或 GPU。
fn next_window_state(rx: &mut watch::Receiver<WindowState>, pacer: &mut FramePacer) -> Option<WindowState> {
    loop {
        let state = *rx.borrow_and_update();
        if state.shutdown_requested || rx.has_changed().is_err() {
            return None;
        }
        if state.should_render() {
            return Some(state);
        }
        Handle::current().block_on(rx.changed()).ok()?;
        pacer.reset();
    }
}

fn run(mut window_rx: watch::Receiver<WindowState>, input: &InputState) {
    let mut pacer = FramePacer::new();
    let Some(mut previous) = next_window_state(&mut window_rx, &mut pacer) else {
        return;
    };
    let mut renderer = BakaRender::new(&previous);
    pacer.reset();

    let mut last_progress = Vec::new();
    let _span = tracing::info_span!("render loop").entered();
    while let Some(state) = next_window_state(&mut window_rx, &mut pacer) {
        if state.requires_recreation(previous) {
            renderer.request_swapchain_recreation();
        }
        previous = state;
        if !renderer.initial_compilation_complete() {
            let progress = renderer.initial_compilation_progress();
            // TODO: 初始编译期间只绘制主界面，分别显示各阶段的 completed / total。
            if last_progress != progress {
                tracing::debug!(?progress, "Initial compilation");
                last_progress = progress;
            }
            thread::sleep(std::time::Duration::from_millis(16));
            pacer.reset();
            continue;
        }

        //垂直同步时在这里阻塞
        //前置阻塞以尽可能晚地获取输入，减少输入延迟。
        match renderer.acquire_next_image(&state) {
            Ok(frame) => {
                let _frame_input = input.sample();
                frame.draw();
                //控制帧数的sleep也发生在这一步
                pacer.finish_frame();
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR | vk::Result::TIMEOUT) => continue,
            Err(e) => panic!("Failed to acquire the next image: {e:?}"),
        }
    }
    // BakaRender 在此线程销毁，直到清理结束主线程仍在泵送 SDL 事件。
}
