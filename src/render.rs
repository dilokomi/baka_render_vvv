use crate::WINDOW;
use crate::r_vulkan::BakaRenderVulkan;
use thiserror::Error;
use tracing::info;


#[derive(Error, Debug)]
pub enum BakaRenderError {
    #[error("failed to acquire the next swapchain image because the surface is out of date")]
    AcquireNextImageOutOfDate,
}
#[derive(PartialEq, Eq)]
pub enum GraphicsApi {
    Vulkan,
    //TODO dx12
}

pub trait RenderBackend {
    /// acquire拆开,因为垂直同步的话会在这里阻塞,避免垂直同步造成输入延迟
    fn acquire_next_image(&mut self) -> Result<usize, BakaRenderError>;
    fn recreate_swapchain(&mut self);
    fn draw_frame(&mut self, image_index: usize);
    fn wait_idle(&self);
}
pub struct BakaRender {
    render: Box<dyn RenderBackend>,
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
            GraphicsApi::Vulkan => BakaRenderVulkan::new(window),
        };
        Self {
            render: Box::new(render),
        }
    }
    pub fn acquire_next_image(&mut self) -> Result<usize, BakaRenderError> {
        self.render.acquire_next_image()
    }

    pub fn recreate_swapchain(&mut self) {
        self.render.recreate_swapchain();
    }

    pub fn draw_frame(&mut self, image_index: usize) {
        self.render.draw_frame(image_index);
    }

    pub fn wait_idle(&self) {
        self.render.wait_idle();
    }
    
}
