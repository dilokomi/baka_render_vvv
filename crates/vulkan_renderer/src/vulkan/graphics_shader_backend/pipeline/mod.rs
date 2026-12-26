mod cache;
mod compilation;
mod creation;
mod slots;
mod state;

use crate::vulkan::context::DeviceContext;
use ash::vk;
use cache::PipelineCache;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use super::{
    ColorFormatsId, FragmentOutputId, FragmentShader, GraphicsStateKey, PipelineDescriptorSetId, PipelineLayoutsManager,
    VertexInputId, VertexShader,
};
use crate::vulkan::context::RenderFeatures;
use creation::PipelineLibraries;
use redb::Database;

fn create_slots(count: usize) -> Box<[OnceLock<vk::Pipeline>]> {
    std::iter::repeat_with(OnceLock::new).take(count).collect()
}

pub(super) struct PipelineStore {
    vulkan_device: Arc<DeviceContext>,
    pipeline_cache: PipelineCache,
    shader_module: vk::ShaderModule,
    libraries: Option<Box<PipelineLibraries>>,
    pipeline_layouts_manager: Arc<PipelineLayoutsManager>,
    /// 每个槽位只发布一次最终管线,直到 GPU 空闲且预热结束后统一销毁.
    pipelines: Box<[OnceLock<vk::Pipeline>]>,
    unused_attachments: bool,
    fast_linking: bool,
    /// 已占用的槽位数,包括正在编译的管线.
    occupied_slot_count: AtomicUsize,
}

impl PipelineStore {
    pub(super) fn bind(&self, command_buffer: vk::CommandBuffer, key: GraphicsStateKey) {
        let pipeline = self.get_or_create_pipeline(key);
        unsafe {
            self.vulkan_device
                .cmd_bind_pipeline(command_buffer, vk::PipelineBindPoint::GRAPHICS, pipeline);
        }
    }

    pub(super) fn new(
        vulkan_device: Arc<DeviceContext>,
        render_features: RenderFeatures,
        pipeline_layouts_manager: Arc<PipelineLayoutsManager>,
        db: Arc<Database>,
    ) -> Self {
        let pipeline_cache = PipelineCache::new(Arc::clone(&vulkan_device), db);
        let shader_module = unsafe {
            vulkan_device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(super::spirv::words()), None)
                .expect("Failed to create a shader module")
        };

        let unused_attachments = render_features.contains(RenderFeatures::DynamicRenderingUnusedAttachments);
        let pipeline_count = if unused_attachments {
            GraphicsStateKey::COUNT_WITH_UNUSED_ATTACHMENTS
        } else {
            GraphicsStateKey::COUNT
        };
        let libraries = render_features
            .contains(RenderFeatures::GraphicsPipelineLibrary)
            .then(|| Box::new(PipelineLibraries::new(Arc::clone(&vulkan_device), unused_attachments)));
        Self {
            libraries,
            vulkan_device,
            pipeline_cache,
            shader_module,
            pipeline_layouts_manager,
            fast_linking: render_features
                .contains(RenderFeatures::GraphicsPipelineLibrary | RenderFeatures::GraphicsPipelineLibraryFastLinking),
            pipelines: create_slots(pipeline_count),
            unused_attachments,
            occupied_slot_count: AtomicUsize::new(0),
        }
    }

    fn get_or_create_pipeline(&self, key: GraphicsStateKey) -> vk::Pipeline {
        let index = key.pipeline_index(self.unused_attachments);
        // get_or_init保证只执行一次(其他会阻塞)
        *self.pipelines[index].get_or_init(|| {
            let key = key.creation_key(self.unused_attachments);
            self.occupied_slot_count.fetch_add(1, Ordering::Relaxed);
            if self.libraries.is_none() {
                return self.compile_pipeline(key);
            }

            let flags = if self.fast_linking {
                vk::PipelineCreateFlags::empty()
            } else {
                vk::PipelineCreateFlags::LINK_TIME_OPTIMIZATION_EXT
            };
            self.link_pipeline(key, flags).expect("Failed to link pipeline")
        })
    }
}

impl Drop for PipelineStore {
    fn drop(&mut self) {
        for slot in &mut self.pipelines {
            if let Some(pipeline) = slot.take() {
                unsafe { self.vulkan_device.destroy_pipeline(pipeline, None) };
            }
        }
        drop(self.libraries.take());
        unsafe {
            self.vulkan_device.destroy_shader_module(self.shader_module, None);
        }
    }
}
