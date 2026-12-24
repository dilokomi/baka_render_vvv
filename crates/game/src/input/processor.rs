use super::{FrameInput, event::InputEvent, state::InputState};
use std::{sync::mpsc::Receiver, time::Instant};

pub struct InputProcessor {
    receiver: Receiver<InputEvent>,
    state: InputState,
    last_sample: Instant,
}

impl InputProcessor {
    pub(super) fn new(receiver: Receiver<InputEvent>) -> Self {
        let now = Instant::now();
        Self {
            receiver,
            state: InputState::new(now),
            last_sample: now,
        }
    }

    fn process_events(&mut self) {
        while let Ok(event) = self.receiver.try_recv() {
            //避免发送端获取时间戳之后入队之前采样
            self.state.apply(event.kind, event.time.max(self.last_sample));
        }
    }

    pub fn consume(&mut self, output: &mut FrameInput) {
        self.process_events();
        let now = Instant::now();
        self.state.consume(output, now);
        self.last_sample = now;
    }

    pub fn reset_statistics(&mut self) {
        self.process_events();
        let now = Instant::now();
        self.state.reset_statistics(now);
        self.last_sample = now;
    }
}
