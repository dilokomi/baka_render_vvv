use crate::WINDOW;
use crate::r_vulkan::BakaRenderVulkan;
use ash::vk;
use thiserror::Error;
use tracing::info;


#[derive(Error, Debug)]
pub enum BakaRenderError {
    #[error("failed to acquire the next image")]
    AcquireNextImageFailed,
}
#[derive(PartialEq, Eq)]
pub enum GraphicsApi {
    Vulkan,
    //TODO dx12
}
enum BakaRenderBackend {
    Vulkan(BakaRenderVulkan),
}
pub struct BakaRender {
    render: BakaRenderBackend,
}
impl BakaRender {
    pub fn new(video_subsystem: sdl3::VideoSubsystem, backend: GraphicsApi) -> Self {
        let _span = tracing::info_span!("render init").entered();
        let window;
        if backend == GraphicsApi::Vulkan {
            window = video_subsystem
                .window("baka_render", 800, 600)
                .position_centered()
                .resizable()
                .vulkan()
                .build()
                .unwrap();
        } else {
            panic!("Unsupported backend");
        }
        WINDOW.set(window.id() as usize).unwrap();
        //禁用屏幕保护程序
        video_subsystem.disable_screen_saver().unwrap();
        let render = match backend {
            GraphicsApi::Vulkan => BakaRenderBackend::Vulkan(BakaRenderVulkan::new(window)),
        };
        Self {
            render,
        }
    }
    pub fn acquire_next_image(&mut self) -> Result<usize, BakaRenderError> {
        match &mut self.render {
            BakaRenderBackend::Vulkan(vulkan) => match vulkan.acquire_next_image() {
                Ok(index) => Ok(index),
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => Err(BakaRenderError::AcquireNextImageFailed),
                Err(e) => panic!("Failed to acquire next image: {e:?}"),
            },
        }
    }
    ///实际调整大小发生在present之后,这里只是标记
    pub fn framebuffer_resized(&mut self){
        match &mut self.render {
            BakaRenderBackend::Vulkan(vulkan) => vulkan.framebuffer_resized = true,
        }
    }
    pub fn draw_frame(&mut self, image_index: usize) {
        match &mut self.render {
            BakaRenderBackend::Vulkan(vulkan) => vulkan.draw_frame(image_index),
        }
    }
    pub fn wait_idle(&mut self) {
        match &mut self.render {
            BakaRenderBackend::Vulkan(vulkan) => vulkan.wait_idle(),
        }
    }
}
