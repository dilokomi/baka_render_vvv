mod communication;
mod event;
mod game;
mod game_loop;
mod renderer;

use communication::{RenderControl, window_channel};
use event::EventLoop;
use game::InputProcessor;
use std::{fs::File, thread};
use tokio::runtime::Handle;
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt};

fn init_logging() {
    let log_file = File::options().create(true).append(true).open("app.log").unwrap();
    log_file.set_len(0).expect("Failed to clear app.log");
    let stdout_layer = tracing_subscriber::fmt::layer().with_writer(std::io::stdout);
    let file_layer = tracing_subscriber::fmt::layer().with_ansi(false).with_writer(log_file);
    tracing_subscriber::registry().with(stdout_layer).with(file_layer).init();
}

#[tokio::main]
async fn main() {
    init_logging();
    let runtime = Handle::current();
    let mut events = EventLoop::new();
    let input = InputProcessor::default();
    let control = RenderControl::default();
    let (window_tx, window_rx) = window_channel(events.window_state());
    let proxy = events.window_proxy();
    thread::scope(|scope| {
        let worker = thread::Builder::new()
            .name("game".into())
            .spawn_scoped(scope, || {
                // 进入主程序的 Runtime,管线预热仍使用同一组 Tokio 工作线程.
                let _guard = runtime.enter();
                game_loop::run(window_rx, proxy, &input, &control);
            })
            .expect("Failed to start game thread");
        events.run(&window_tx, &input, &control);
        drop(window_tx);
        // 渲染线程释放 Surface 前仍可能同步调用主线程,此时只泵送 SDL 回调.
        while !worker.is_finished() {
            events.pump_events();
            thread::yield_now();
        }
        worker.join().expect("Game thread panicked");
    });
}
