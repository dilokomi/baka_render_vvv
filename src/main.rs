mod game_loop;

use communication::{RenderControl, WindowState};
use event::EventLoop;
use game::input_channel;
use std::{fs::File, thread};
use tokio::{runtime::Handle, sync::watch};
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt};

fn init_logging() {
    let log_file = File::options().create(true).append(true).open("app.log").unwrap();
    log_file.set_len(0).expect("Failed to clear app.log");
    let stdout_layer = tracing_subscriber::fmt::layer().with_writer(std::io::stdout);
    let file_layer = tracing_subscriber::fmt::layer().with_ansi(false).with_writer(log_file);
    tracing_subscriber::registry().with(stdout_layer).with(file_layer).init();
}

fn publish_window(tx: &watch::Sender<WindowState>, latest: WindowState) {
    tx.send_if_modified(|state| {
        if *state == latest {
            return false;
        }
        *state = latest;
        true
    });
}

#[tokio::main]
async fn main() {
    init_logging();
    let runtime = Handle::current();
    let mut events = EventLoop::init();
    let (mut sender, processor) = input_channel();
    let control = RenderControl::default();
    let (window_tx, window_rx) = watch::channel(events.window_state());
    let proxy = events.window_proxy();
    thread::scope(|scope| {
        let worker = thread::Builder::new()
            .name("game".into())
            .spawn_scoped(scope, || {
                // 进入主程序的 Runtime,管线预热仍使用同一组 Tokio 工作线程.
                let _guard = runtime.enter();
                game_loop::run(window_rx, proxy, processor, &control);
            })
            .expect("Failed to start game thread");
        events.run(|state| publish_window(&window_tx, state), &mut sender, &control);
        drop(window_tx);
        // 渲染线程释放 Surface 前仍可能同步调用主线程,此时只泵送 SDL 回调.
        while !worker.is_finished() {
            events.pump_events();
            thread::yield_now();
        }
        worker.join().expect("Game thread panicked");
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_channel_only_notifies_on_change_and_keeps_latest_state() {
        let initial = WindowState::default();
        let (tx, mut rx) = watch::channel(initial);
        publish_window(&tx, initial);
        assert!(!rx.has_changed().unwrap());

        let latest = WindowState {
            width: 800,
            height: 600,
            ..initial
        };
        publish_window(
            &tx,
            WindowState {
                minimized: true,
                ..initial
            },
        );
        publish_window(&tx, latest);
        assert!(rx.has_changed().unwrap());
        assert_eq!(*rx.borrow_and_update(), latest);
        assert!(!rx.has_changed().unwrap());
        drop(tx);
        assert!(rx.has_changed().is_err());
    }
}
