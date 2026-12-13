use sdl3::{
    keyboard::Keycode,
    properties::{Getter, names::WINDOW_HDR_ENABLED_BOOLEAN},
    video::{Window, WindowFlags},
};

/// 主线程采集的窗口快照。渲染线程不持有 SDL 窗口。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct WindowState {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) hdr_enabled: bool,
    pub(super) shutdown_requested: bool,
    display_id: Option<u32>,
    minimized: bool,
    occluded: bool,
}

impl WindowState {
    pub(super) fn from_window(window: &Window) -> Self {
        let (width, height) = window.size_in_pixels();
        let flags = WindowFlags::from(window.window_flags());
        let hdr_enabled = window
            .properties()
            .expect("Failed to get window properties")
            .get(WINDOW_HDR_ENABLED_BOOLEAN.value, false)
            .expect("Failed to read the HDR setting");
        Self {
            width,
            height,
            hdr_enabled,
            shutdown_requested: false,
            display_id: window.get_display().ok().map(|display| display.to_ll().0),
            minimized: flags.intersects(WindowFlags::MINIMIZED),
            occluded: flags.intersects(WindowFlags::OCCLUDED),
        }
    }

    pub(super) fn should_render(self) -> bool {
        self.width > 0 && self.height > 0 && !self.minimized && !self.occluded && !self.shutdown_requested
    }

    pub(super) fn requires_recreation(self, previous: Self) -> bool {
        self.width != previous.width
            || self.height != previous.height
            || self.hdr_enabled != previous.hdr_enabled
            || self.display_id != previous.display_id
    }
}

// 持续按键状态跨帧保留，相对鼠标位移在每次采样后清零。
#[derive(Clone, Copy)]
pub(super) struct FrameInput {
    pub(super) mouse_delta: (f32, f32),
    //人类只有10个手指,多一点考虑到可能一个手指按下两个按键
    //用栈上数组而不是Vec避免每一帧都堆分配
    keys: [Keycode; 16],
    key_count: usize,
}

impl Default for FrameInput {
    fn default() -> Self {
        Self {
            mouse_delta: (0.0, 0.0),
            keys: [Keycode::Unknown; 16],
            key_count: 0,
        }
    }
}

impl FrameInput {
    pub(super) fn pressed_keys(&self) -> &[Keycode] {
        &self.keys[..self.key_count]
    }
}

#[derive(Default)]
pub(super) struct InputState(std::sync::Mutex<FrameInput>);

impl InputState {
    pub(super) fn add_motion(&self, dx: f32, dy: f32) {
        let mut input = self.0.lock().unwrap();
        input.mouse_delta.0 += dx;
        input.mouse_delta.1 += dy;
    }

    pub(super) fn set_key(&self, key: Keycode, down: bool) {
        let mut input = self.0.lock().unwrap();
        if down {
            if !input.pressed_keys().contains(&key) {
                let count = input.key_count;
                assert!(count < input.keys.len(), "Too many keys pressed simultaneously");
                input.keys[count] = key;
                input.key_count += 1;
            }
        } else if let Some(index) = input.pressed_keys().iter().position(|&pressed| pressed == key) {
            input.key_count -= 1;
            input.keys[index] = input.keys[input.key_count];
        }
    }

    pub(super) fn clear(&self) {
        let mut input = self.0.lock().unwrap();
        input.mouse_delta = (0.0, 0.0);
        input.key_count = 0;
    }

    pub(super) fn sample(&self) -> FrameInput {
        let mut input = self.0.lock().unwrap();
        let frame = *input;
        input.mouse_delta = (0.0, 0.0);
        frame
    }
}
