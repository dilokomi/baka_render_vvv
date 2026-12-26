mod cache;
mod libraries;
mod state;

use super::compilation::{CompilationBackend, StageRunner};
use super::{FragmentOutputId, GraphicsStateKey, PipelineDescriptorSetId, PipelineLayoutsManager, VertexInputId};
use crate::vulkan::context::{DeviceContext, RenderFeatures};
use ash::vk::{self, GraphicsPipelineLibraryFlagsEXT as Parts};
use cache::PipelineCache;
use communication::graphics::{FragmentShader, VertexShader};
use libraries::{LibraryKey, PipelineLibraries};
use redb::Database;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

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

    fn link_pipeline(&self, key: GraphicsStateKey, flags: vk::PipelineCreateFlags) -> Result<vk::Pipeline, vk::Result> {
        // 先按需创建四个库,再获取缓存读锁,避免在等待库编译时递归加锁.
        let libraries = self.libraries.as_ref().expect("GPL is disabled").for_pipeline(self, key);
        let mut link = vk::PipelineLibraryCreateInfoKHR::default().libraries(&libraries);
        let info = vk::GraphicsPipelineCreateInfo::default()
            .flags(flags)
            .layout(
                self.pipeline_layouts_manager
                    .pipeline_layout(PipelineDescriptorSetId::Graphics),
            )
            .push_next(&mut link);
        self.create_pipeline(info)
    }

    fn compile_pipeline(&self, key: GraphicsStateKey) -> vk::Pipeline {
        let _span = tracing::info_span!("create_pipeline").entered();

        let shader_stages = [
            state::shader_stage(self.shader_module, vk::ShaderStageFlags::VERTEX, key.vertex().entry_point()),
            state::shader_stage(
                self.shader_module,
                vk::ShaderStageFlags::FRAGMENT,
                key.fragment().entry_point(),
            ),
        ];
        let vertex_input_info = key.input_id().state();
        let input_assembly_info = state::input_assembly();
        let viewport_state_info = vk::PipelineViewportStateCreateInfo::default();
        let rasterizer_info = state::rasterization();
        let multisampling_info = state::multisample();
        let fragment_output_id = key.fragment_output_id();
        let color_blend_info = state::color_blend(fragment_output_id);
        let mut locations = fragment_output_id.location_info();
        let attachment_formats = fragment_output_id.formats();
        let mut rendering = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(&attachment_formats[..fragment_output_id.count()]);
        let dynamic_state_info = state::dynamic_states();

        let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&shader_stages)
            .vertex_input_state(&vertex_input_info)
            .input_assembly_state(&input_assembly_info)
            .viewport_state(&viewport_state_info)
            .rasterization_state(&rasterizer_info)
            .multisample_state(&multisampling_info)
            .color_blend_state(&color_blend_info)
            .dynamic_state(&dynamic_state_info)
            .layout(
                self.pipeline_layouts_manager
                    .pipeline_layout(PipelineDescriptorSetId::Graphics),
            )
            .push_next(&mut rendering)
            .push_next(&mut locations);

        self.create_pipeline(pipeline_info)
            .expect("Failed to create a graphics pipeline")
    }

    fn create_pipeline(&self, info: vk::GraphicsPipelineCreateInfo<'_>) -> Result<vk::Pipeline, vk::Result> {
        // 读锁覆盖管线创建,避免与缓存导出并发.
        let cache = self.pipeline_cache.handle.read().unwrap();
        unsafe { self.vulkan_device.create_graphics_pipelines(*cache, &[info], None) }
            .map(|handles| handles[0])
            .map_err(|(_, err)| err)
    }

    fn create_library(&self, part: Parts, info: vk::GraphicsPipelineCreateInfo<'_>) -> vk::Pipeline {
        let mut library = vk::GraphicsPipelineLibraryCreateInfoEXT::default().flags(part);
        let mut flags = vk::PipelineCreateFlags::LIBRARY_KHR;
        if !self.fast_linking {
            flags |= vk::PipelineCreateFlags::RETAIN_LINK_TIME_OPTIMIZATION_INFO_EXT;
        }
        let info = info.flags(flags).push_next(&mut library);
        self.create_pipeline(info)
            .expect("Failed to create a graphics pipeline library")
    }

    fn create_vertex_input(&self, id: VertexInputId) -> vk::Pipeline {
        let input = id.state();
        let assembly = state::input_assembly();
        let dynamic = state::vertex_input_dynamic_states();
        let info = vk::GraphicsPipelineCreateInfo::default()
            .vertex_input_state(&input)
            .input_assembly_state(&assembly)
            .dynamic_state(&dynamic);
        self.create_library(Parts::VERTEX_INPUT_INTERFACE, info)
    }

    fn create_pre_rasterization(&self, shader: VertexShader, layout: PipelineDescriptorSetId) -> vk::Pipeline {
        let stages = [state::shader_stage(
            self.shader_module,
            vk::ShaderStageFlags::VERTEX,
            shader.entry_point(),
        )];
        let viewport = vk::PipelineViewportStateCreateInfo::default();
        let rasterization = state::rasterization();
        let dynamic = state::pre_rasterization_dynamic_states();
        let mut rendering = vk::PipelineRenderingCreateInfo::default();
        let info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .viewport_state(&viewport)
            .rasterization_state(&rasterization)
            .dynamic_state(&dynamic)
            .layout(self.pipeline_layouts_manager.pipeline_layout(layout))
            .push_next(&mut rendering);
        self.create_library(Parts::PRE_RASTERIZATION_SHADERS, info)
    }

    fn create_fragment_shader(&self, shader: FragmentShader, layout: PipelineDescriptorSetId) -> vk::Pipeline {
        let stages = [state::shader_stage(
            self.shader_module,
            vk::ShaderStageFlags::FRAGMENT,
            shader.entry_point(),
        )];
        let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default();
        let multisample = state::multisample();
        let mut rendering = vk::PipelineRenderingCreateInfo::default();
        let info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .depth_stencil_state(&depth_stencil)
            .multisample_state(&multisample)
            .layout(self.pipeline_layouts_manager.pipeline_layout(layout))
            .push_next(&mut rendering);
        self.create_library(Parts::FRAGMENT_SHADER, info)
    }

    fn create_fragment_output(&self, fragment_output_id: FragmentOutputId) -> vk::Pipeline {
        let multisample = state::multisample();
        let blend = state::color_blend(fragment_output_id);
        let mut locations = fragment_output_id.location_info();
        let attachment_formats = fragment_output_id.formats();
        let mut rendering = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(&attachment_formats[..fragment_output_id.count()]);
        let info = vk::GraphicsPipelineCreateInfo::default()
            .multisample_state(&multisample)
            .color_blend_state(&blend)
            .push_next(&mut locations)
            .push_next(&mut rendering);
        self.create_library(Parts::FRAGMENT_OUTPUT_INTERFACE, info)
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

#[derive(Clone, Copy)]
pub(super) enum PipelineStage {
    Libraries { unused_attachments: bool },
    Pipelines { unused_attachments: bool },
}

pub(super) struct FlushPolicy {
    interval: usize,
    last_flush: usize,
}

impl Default for FlushPolicy {
    fn default() -> Self {
        Self {
            interval: std::thread::available_parallelism().map_or(4, usize::from) * 8,
            last_flush: 0,
        }
    }
}

impl CompilationBackend for PipelineStore {
    type Stage = PipelineStage;
    type FlushPolicy = FlushPolicy;

    fn stages(&self) -> impl Iterator<Item = (Self::Stage, usize)> + Clone + Send + 'static {
        let unused_attachments = self.unused_attachments;
        let libraries = self.libraries.as_ref().map(|_| {
            let count = if unused_attachments {
                LibraryKey::COUNT_WITH_UNUSED_ATTACHMENTS
            } else {
                LibraryKey::COUNT
            };
            (PipelineStage::Libraries { unused_attachments }, count)
        });
        let pipelines = (!self.fast_linking).then_some((PipelineStage::Pipelines { unused_attachments }, self.pipelines.len()));
        libraries.into_iter().chain(pipelines)
    }

    async fn run_stage(stage: Self::Stage, runner: &mut StageRunner<Self>) {
        match stage {
            PipelineStage::Libraries { unused_attachments } => {
                let compile = |store: &Self, key| {
                    store.libraries.as_ref().unwrap().get_or_create(store, key);
                };
                if unused_attachments {
                    runner.run(LibraryKey::all_with_unused_attachments(), compile).await;
                } else {
                    runner.run(LibraryKey::all(), compile).await;
                }
            }
            PipelineStage::Pipelines { unused_attachments } => {
                let compile = |store: &Self, key| {
                    store.get_or_create_pipeline(key);
                };
                if unused_attachments {
                    runner.run(GraphicsStateKey::all_with_unused_attachments(), compile).await;
                } else {
                    runner.run(GraphicsStateKey::all(), compile).await;
                }
            }
        }
    }

    fn should_flush(&self, policy: &mut FlushPolicy) -> bool {
        let occupied = self.occupied_slot_count.load(Ordering::Relaxed);
        if occupied - policy.last_flush < policy.interval {
            return false;
        }
        policy.last_flush = occupied;
        true
    }

    fn flush(&self) {
        self.pipeline_cache.flush();
    }
}
