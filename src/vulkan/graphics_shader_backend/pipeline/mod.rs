mod compilation;
mod creation;
mod state;

use crate::vulkan::context::DeviceContext;
use crate::vulkan::frame::FrameIndex;
use ash::vk;
use std::fs;
use std::hash::{DefaultHasher, Hasher};
use std::io::Write;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, RwLock};
use tracing::{error, warn};

use strum::IntoEnumIterator;

use super::compilation::CompilationDispatcher;
use super::{
    ColorFormatsId, FragmentShader, GraphicsShaderBackend, GraphicsStateKey, PipelineDescriptorSetId, PipelineLayoutsManager,
    SHADER_SPV, VertexInputId, VertexShader,
};
use crate::vulkan::context::RenderFeatures;
use creation::PipelineLibraries;

const PIPELINE_CACHE_PATH: &str = "pipeline.cache";

struct FastLink {
    handle: vk::Pipeline,
    last_used_frame_index: FrameIndex,
}

struct PipelineStore {
    vulkan_device: Arc<DeviceContext>,
    pipeline_cache: RwLock<vk::PipelineCache>, //这里使用锁是因为获取管线数据不在vulkan内部锁的范围内
    last_cache_hash: AtomicU64,
    shader_module: vk::ShaderModule,
    libraries: Option<Box<PipelineLibraries>>,
    pipeline_layouts_manager: PipelineLayoutsManager,
    // 每个槽位只发布一次最终管线，直到 GPU 空闲且预热结束后统一销毁。
    pipelines: [OnceLock<vk::Pipeline>; GraphicsStateKey::COUNT],
    render_features: RenderFeatures,
    occupied_slot_count: AtomicUsize, // 已占用的槽位数，包含编译中的管线
}

impl PipelineStore {
    fn new(vulkan_device: Arc<DeviceContext>, render_features: RenderFeatures) -> Self {
        let initial_data = fs::read(PIPELINE_CACHE_PATH).ok();
        let last_cache_hash = AtomicU64::new(initial_data.as_deref().map_or(0, Self::cache_hash));
        let pipeline_cache = unsafe {
            match vulkan_device.create_pipeline_cache(
                &vk::PipelineCacheCreateInfo::default().initial_data(initial_data.as_deref().unwrap_or_default()),
                None,
            ) {
                Ok(cache) => cache,
                Err(e) => {
                    warn!("Failed to create a pipeline cache with initial data: {}", e);
                    vulkan_device
                        .create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)
                        .expect("Failed to create a pipeline cache")
                }
            }
        };
        drop(initial_data);
        let shader_module = unsafe {
            let mut cursor = std::io::Cursor::new(SHADER_SPV);
            let shader_code = ash::util::read_spv(&mut cursor).expect("embedded SPIR-V is invalid");
            vulkan_device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&shader_code), None)
                .expect("Failed to create a shader module")
        };

        let pipeline_layouts_manager = PipelineLayoutsManager::new(Arc::clone(&vulkan_device));
        let libraries = render_features
            .contains(RenderFeatures::GraphicsPipelineLibrary)
            .then(|| Box::new(PipelineLibraries::new(Arc::clone(&vulkan_device))));
        Self {
            libraries,
            vulkan_device,
            pipeline_cache: RwLock::new(pipeline_cache),
            last_cache_hash,
            shader_module,
            pipeline_layouts_manager,
            render_features,
            pipelines: std::array::from_fn(|_| OnceLock::new()),
            occupied_slot_count: AtomicUsize::new(0),
        }
    }

    fn get_or_create_final_pipeline(&self, key: GraphicsStateKey) -> vk::Pipeline {
        let index = usize::from(key);
        // get_or_init保证只执行一次(其他会阻塞)
        *self.pipelines[index].get_or_init(|| {
            self.occupied_slot_count.fetch_add(1, Ordering::Relaxed);
            if !self.render_features.contains(RenderFeatures::GraphicsPipelineLibrary) {
                return self.compile_pipeline(key);
            }

            self.link_pipeline(key, vk::PipelineCreateFlags::LINK_TIME_OPTIMIZATION_EXT)
                .expect("Failed to link an optimized pipeline")
        })
    }

    fn try_optimized_link(&self, key: GraphicsStateKey) -> Option<vk::Pipeline> {
        let flags =
            vk::PipelineCreateFlags::LINK_TIME_OPTIMIZATION_EXT | vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED;
        let handle = match self.link_pipeline(key, flags) {
            Ok(handle) => handle,
            Err(vk::Result::PIPELINE_COMPILE_REQUIRED) => return None,
            Err(err) => panic!("Failed to link an optimized pipeline: {err:?}"),
        };

        // 仅首次绑定时探测缓存，登记 Fast Link 后才会提交此索引的后台任务。
        self.pipelines[usize::from(key)]
            .set(handle)
            .expect("Pipeline already published");
        self.occupied_slot_count.fetch_add(1, Ordering::Relaxed);
        Some(handle)
    }

    fn cache_hash(data: &[u8]) -> u64 {
        let mut hasher = DefaultHasher::new();
        hasher.write(data);
        hasher.finish()
    }

    fn flush_cache(&self) {
        let cache_data = {
            //这里的写锁是为了和创建管线时的读锁互斥,vulkan不保证创建管线和获取缓存数据之间的同步
            #[allow(clippy::readonly_write_lock)]
            let cache = self.pipeline_cache.write().unwrap();
            unsafe { self.vulkan_device.get_pipeline_cache_data(*cache) }.expect("Failed to get pipeline cache data")
        };

        let hash = Self::cache_hash(&cache_data);
        if self.last_cache_hash.load(Ordering::Relaxed) == hash {
            return;
        }
        //使用进程ID作为临时文件名的一部分,避免多个实例同时写入时冲突
        //根本就不应该支持多实例
        let tmp_path = format!("{PIPELINE_CACHE_PATH}.{}.tmp", std::process::id());
        let result: std::io::Result<()> = (|| {
            let mut file = fs::File::create(&tmp_path)?;
            file.write_all(&cache_data)?;
            file.sync_all()?;
            fs::rename(&tmp_path, PIPELINE_CACHE_PATH)?;
            Ok(())
        })();
        if let Err(e) = result {
            let _ = fs::remove_file(&tmp_path); // 不留下半截临时文件
            error!("Failed to flush the pipeline cache: {}", e);
            return;
        }

        self.last_cache_hash.store(hash, Ordering::Relaxed);
    }

    fn all_pipeline_keys() -> impl Iterator<Item = GraphicsStateKey> {
        ColorFormatsId::iter().map(GraphicsStateKey::main)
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
            self.vulkan_device
                .destroy_pipeline_cache(*self.pipeline_cache.get_mut().unwrap(), None);
        }
    }
}

pub(super) struct PipelineBackend {
    dispatcher: CompilationDispatcher,
    store: Arc<PipelineStore>,
    fast_links: Box<[Option<FastLink>]>,
    fast_link_count: usize,
}

impl PipelineBackend {
    pub(super) fn new(vulkan_device: Arc<DeviceContext>, render_features: RenderFeatures) -> Self {
        let store = Arc::new(PipelineStore::new(vulkan_device, render_features));
        let plan = compilation::create_plan(&store);
        let fast_linking = plan.optimize.is_some();
        let fast_links = if fast_linking {
            std::iter::repeat_with(|| None).take(GraphicsStateKey::COUNT).collect()
        } else {
            Box::default()
        };
        let dispatcher = CompilationDispatcher::new(plan);
        Self {
            store,
            dispatcher,
            fast_links,
            fast_link_count: 0,
        }
    }

    fn get_or_create_pipeline(&mut self, key: GraphicsStateKey, frame_index: FrameIndex) -> vk::Pipeline {
        //fast_links初始是充满None的,并不是空的
        if self.fast_links.is_empty() {
            //里面是get_or_init
            return self.store.get_or_create_final_pipeline(key);
        }
        let index = usize::from(key);
        if let Some(&handle) = self.store.pipelines[index].get() {
            return handle;
        }
        if let Some(fast_link) = &mut self.fast_links[index] {
            fast_link.last_used_frame_index = frame_index;
            return fast_link.handle;
        }
        //如果缓存能直接给优化管线那就没必要编译fastlink
        if let Some(handle) = self.store.try_optimized_link(key) {
            return handle;
        }
        let handle = self
            .store
            .link_pipeline(key, vk::PipelineCreateFlags::empty())
            .expect("Failed to create a fast-linked pipeline");
        self.register_fast_link(index, handle, frame_index)
    }

    fn register_fast_link(&mut self, index: usize, handle: vk::Pipeline, frame_index: FrameIndex) -> vk::Pipeline {
        let fast_link_slot = &mut self.fast_links[index];
        assert!(fast_link_slot.is_none(), "Fast Link already registered");
        *fast_link_slot = Some(FastLink {
            handle,
            last_used_frame_index: frame_index,
        });
        self.fast_link_count += 1;
        self.dispatcher.submit(index);
        handle
    }
}

impl GraphicsShaderBackend for PipelineBackend {
    fn descriptor_set_layouts(&self, id: PipelineDescriptorSetId) -> &[vk::DescriptorSetLayout] {
        self.store.pipeline_layouts_manager.descriptor_set_layouts(id)
    }
    fn pipeline_layout(&self, id: PipelineDescriptorSetId) -> vk::PipelineLayout {
        self.store.pipeline_layouts_manager.pipeline_layout(id)
    }
    fn bind_graphics_state(&mut self, command_buffer: vk::CommandBuffer, key: GraphicsStateKey, frame_index: FrameIndex) {
        let pipeline = self.get_or_create_pipeline(key, frame_index);
        unsafe {
            self.store
                .vulkan_device
                .cmd_bind_pipeline(command_buffer, vk::PipelineBindPoint::GRAPHICS, pipeline);
        }
    }

    fn initial_compilation_complete(&self) -> bool {
        self.dispatcher.initial_compilation_complete()
    }

    fn initial_compilation_progress(&self) -> Vec<super::StageProgress> {
        self.dispatcher.initial_compilation_progress()
    }

    fn release_frame(&mut self, frame_index: FrameIndex) {
        if self.fast_links.is_empty() {
            return;
        }
        // 帧槽的 Fence 已完成，只回收已有最终管线且最后一次使用属于该帧槽的 Fast Link。
        if self.fast_link_count != 0 {
            for (link, slot) in self.fast_links.iter_mut().zip(&self.store.pipelines) {
                if let Some(link) = link.take_if(|link| link.last_used_frame_index == frame_index && slot.get().is_some()) {
                    unsafe { self.store.vulkan_device.destroy_pipeline(link.handle, None) };
                    self.fast_link_count -= 1;
                    if self.fast_link_count == 0 {
                        break;
                    }
                }
            }
        }
    }

    fn request_shutdown(&mut self) {
        self.dispatcher.request_shutdown();
    }
}

impl Drop for PipelineBackend {
    fn drop(&mut self) {
        self.request_shutdown();
        for link in std::mem::take(&mut self.fast_links).into_iter().flatten() {
            unsafe { self.store.vulkan_device.destroy_pipeline(link.handle, None) };
        }
    }
}
