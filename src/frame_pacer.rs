use std::{
    collections::VecDeque,
    time::{Duration, Instant},
};
use tracing::info;

const TARGET_FRAME_INTERVAL: Duration = Duration::from_millis(1); // 1000 FPS
const FPS_WINDOW_DURATION: Duration = Duration::from_secs(2);

pub(super) struct FramePacer {
    frame_samples: VecDeque<(Instant, Duration)>,
    last_fps_report: Instant,
    last_frame_end: Instant,
    deadline: Instant,
}

impl FramePacer {
    pub(super) fn new() -> Self {
        let now = Instant::now();
        Self {
            frame_samples: VecDeque::new(),
            last_fps_report: now,
            last_frame_end: now,
            deadline: now,
        }
    }

    pub(super) fn reset(&mut self) {
        self.frame_samples.clear();
        self.last_frame_end = Instant::now();
        self.last_fps_report = self.last_frame_end;
        self.deadline = self.last_frame_end;
    }

    pub(super) fn finish_frame(&mut self) {
        let frame_end = Instant::now();

        //帧间隔：相邻两次 frame_end 之差（含 sleep），第一帧的间隔会偏大
        let interval = frame_end - self.last_frame_end;
        self.last_frame_end = frame_end;

        self.frame_samples.push_back((frame_end, interval));

        //按时间戳淘汰，窗口之外的样本不进统计
        while let Some(&(sample_time, _)) = self.frame_samples.front() {
            if frame_end - sample_time >= FPS_WINDOW_DURATION {
                self.frame_samples.pop_front();
            } else {
                break;
            }
        }

        if frame_end - self.last_fps_report >= Duration::from_secs(1) {
            let frame_count = self.frame_samples.len() as u32; //Duration不能除以usize
            let total_frame_time: Duration = self.frame_samples.iter().map(|&(_, interval)| interval).sum();
            let max_interval = self
                .frame_samples
                .iter()
                .map(|&(_, interval)| interval)
                .max()
                .unwrap_or_default();

            let (fps, avg_interval) = if frame_count > 0 && total_frame_time > Duration::ZERO {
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

        self.deadline += TARGET_FRAME_INTERVAL;

        if self.deadline < frame_end {
            self.deadline = frame_end;
        }

        if self.deadline > frame_end {
            spin_sleep::sleep(self.deadline - frame_end);
        }
    }
}
