use super::{main_window, run_on_main_thread_sync};
use crate::communication::{WindowProxy, WindowState};
use sdl3::{
    properties::{Getter, names::WINDOW_HDR_ENABLED_BOOLEAN},
    video::{Window, WindowFlags},
};
pub(super) fn snapshot(window: &Window) -> WindowState {
    let (width, height) = window.size_in_pixels();
    let flags = WindowFlags::from(window.window_flags());
    let hdr_enabled = window
        .properties()
        .expect("Failed to get window properties")
        .get(WINDOW_HDR_ENABLED_BOOLEAN.value, false)
        .expect("Failed to read the HDR setting");
    WindowState {
        width,
        height,
        hdr_enabled,
        display_id: window.get_display().ok().map(|display| display.to_ll().0),
        minimized: flags.intersects(WindowFlags::MINIMIZED),
        occluded: flags.intersects(WindowFlags::OCCLUDED),
    }
}

pub(super) fn proxy(window: &Window) -> WindowProxy {
    WindowProxy {
        extensions: window
            .vulkan_instance_extensions()
            .expect("Failed to query SDL Vulkan extensions"),
        create_surface,
        dispatch: |task| run_on_main_thread_sync(task).expect("Failed to dispatch main thread task"),
    }
}

unsafe fn create_surface(instance: ash::vk::Instance) -> ash::vk::SurfaceKHR {
    run_on_main_thread_sync(move || {
        let window = main_window().expect("The main window is unavailable");
        // 同步调用期间 instance 保持有效,Window 始终留在主线程.
        unsafe { window.vulkan_create_surface(instance) }
    })
    .expect("Failed to dispatch surface creation")
    .expect("Failed to create a Vulkan surface")
}
