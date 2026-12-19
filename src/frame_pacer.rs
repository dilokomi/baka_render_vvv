use std::{
    collections::VecDeque,
    time::{Duration, Instant},
};
use tracing::info;

const TARGET_FRAME_INTERVAL: Duration = Duration::from_millis(1); // 1000 FPS
const FPS_WINDOW_DURATION: Duration = Duration::from_secs(2);

pub(super) struct FramePacer {
    frame_interval_history: VecDeque<(Instant, Duration)>,
    last_fps_report: Instant,
    last_frame_end: Instant,
    // 上一次输入事件的时间戳
    //鼠标得到的是相对位移每帧清空所以不需要这个
    last_input_time: Instant,
    deadline: Instant,
}

impl FramePacer {
    pub(super) fn new() -> Self {
        let now = Instant::now();
        Self {
            frame_interval_history: VecDeque::new(),
            last_fps_report: now,
            last_frame_end: now,
            last_input_time: now,
            deadline: now,
        }
    }

    pub(super) fn reset(&mut self) {
        self.frame_interval_history.clear();
        let now = Instant::now();
        self.last_input_time = now;
        self.last_frame_end = now;
        self.last_fps_report = now;
        self.deadline = now;
    }

    pub(super) fn input_interval(&mut self) -> Duration {
        let now = Instant::now();
        let interval = now - self.last_input_time;
        self.last_input_time = now;
        interval
    }

    pub(super) fn finish_frame(&mut self) {
        let frame_end = Instant::now();

        //帧间隔：相邻两次 frame_end 之差（含 sleep），第一帧的间隔会偏大
        let interval = frame_end - self.last_frame_end;
        self.last_frame_end = frame_end;

        self.frame_interval_history.push_back((frame_end, interval));

        // 样本按时间排序。pop_front_if 仅在队首过期时移除它，遇到首个有效样本或空队列即停止。
        while self
            .frame_interval_history
            .pop_front_if(|(time, _)| frame_end - *time >= FPS_WINDOW_DURATION)
            .is_some()
        {}

        if frame_end - self.last_fps_report >= Duration::from_secs(1) {
            let frame_count = self.frame_interval_history.len() as u32; //Duration不能除以usize
            let mut total_frame_time = Duration::ZERO;
            let mut max_interval = Duration::ZERO;
            for &(_, interval) in &self.frame_interval_history {
                total_frame_time += interval;
                max_interval = max_interval.max(interval);
            }

            let (fps, avg_interval) = if !total_frame_time.is_zero() {
                (
                    frame_count as f64 / total_frame_time.as_secs_f64(),
                    total_frame_time / frame_count,
                )
            } else {
                (0.0, Duration::ZERO)
            };

            info!(
                "FPS: {:.2}, Avg Interval: {:.3} ms, Max Interval: {:.3} ms",
                fps,
                avg_interval.as_secs_f64() * 1000.0,
                max_interval.as_secs_f64() * 1000.0,
            );
            self.last_fps_report = frame_end;
        }

        self.deadline = (self.deadline + TARGET_FRAME_INTERVAL).max(frame_end);

        if self.deadline > frame_end {
            spin_sleep::sleep_until(self.deadline);
        }
    }
}
