pub use sdl3::keyboard::Keycode;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KeyState {
    pub key: Keycode,
    pub pressed: bool,
    pub duration: Duration,
    pub press_count: u32,
}

pub struct KeyboardData {
    keys: Vec<KeyState>,
    last_update: Instant,
}

impl KeyboardData {
    pub fn new(now: Instant) -> Self {
        Self {
            keys: Vec::new(),
            last_update: now,
        }
    }

    // 先结算旧状态。所有按键共用同一时间基准，由输入消费端保证时间单调。
    fn accumulate(&mut self, now: Instant) {
        debug_assert!(now >= self.last_update);
        let elapsed = now - self.last_update;
        for state in &mut self.keys {
            if state.pressed {
                state.duration += elapsed;
            }
        }
        self.last_update = now;
    }

    /// 更新按键状态.按键变化时,先累计已按下的各键时长.
    ///
    /// SDL 事件时间戳与 Rust 的 [`Instant`] 未必共用时间原点.为避免回溯已结算的移动量,
    /// 统一以处理事件时的 [`Instant::now`] 为准.主线程应及时处理 SDL 事件,避免阻塞影响按键时长.
    pub fn set(&mut self, key: Keycode, pressed: bool, now: Instant) -> bool {
        let index = self.keys.iter().position(|state| state.key == key);
        if index.is_some_and(|i| self.keys[i].pressed) == pressed {
            return false;
        }
        // 按键变化前先结算旧组合,避免把新状态应用到整个帧间隔.
        self.accumulate(now);
        if let Some(i) = index {
            let state = &mut self.keys[i];
            if pressed {
                state.press_count = state.press_count.saturating_add(1);
            }
            state.pressed = pressed;
        } else {
            self.keys.push(KeyState {
                key,
                pressed,
                duration: Duration::ZERO,
                press_count: 1,
            });
        }
        true
    }

    pub fn pressed_keys(&self) -> impl Iterator<Item = Keycode> + '_ {
        self.keys.iter().filter(|key| key.pressed).map(|key| key.key)
    }

    /// 保留本次消费前的统计。
    pub fn release_all(&mut self, now: Instant) {
        self.accumulate(now);
        for state in &mut self.keys {
            state.pressed = false;
        }
    }

    /// 丢弃全部状态，包括仍按下的键。
    pub fn clear(&mut self, now: Instant) {
        self.keys.clear();
        self.last_update = now;
    }

    /// 仅保留仍按下的键，从现在开始重新计时。
    pub fn reset_statistics(&mut self, now: Instant) {
        self.keys.retain_mut(|state| {
            state.duration = Duration::ZERO;
            state.press_count = 0;
            state.pressed
        });
        self.last_update = now;
    }

    /// 取走本帧增量,按键状态和计时起点保留到下一帧.
    pub fn consume(&mut self, output: &mut Vec<KeyState>, now: Instant) {
        self.accumulate(now);
        output.clone_from(&self.keys);
        self.reset_statistics(now);
    }
}
