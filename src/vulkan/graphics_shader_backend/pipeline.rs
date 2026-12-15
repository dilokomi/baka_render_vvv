use ash::vk;
use std::ffi::CString;
use std::fs;
use std::hash::{DefaultHasher, Hasher};
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, RwLock};
use tracing::{error, warn};

use strum::IntoEnumIterator;
use tokio::sync::{Semaphore, mpsc};
use tokio::task;

use super::super::Vertex;
use super::{
    ColorFormatsId, GraphicsShaderBackend, PIPELINE_CACHE_PATH, PipelineDescriptorSetId, PipelineKey, PipelineLayoutsManager,
    RenderFeatures,
};
/// 内嵌的 SPIR-V shader
const SHADER_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shader.spv"));

struct FastLink {
    handle: vk::Pipeline,
    last_used_frame_index: usize,
}

struct PipelineStore {
    vulkan_device: Arc<ash::Device>,
    pipeline_cache: RwLock<vk::PipelineCache>, //这里使用锁是因为获取管线数据不在vulkan内部锁的范围内
    last_cache_hash: AtomicU64,
    shader_module: vk::ShaderModule,
    pipeline_layouts_manager: PipelineLayoutsManager,
    // 每个槽位只发布一次最终管线，直到 GPU 空闲且预热结束后统一销毁。
    pipelines: [OnceLock<vk::Pipeline>; PipelineKey::COUNT],
    render_features: RenderFeatures,
    occupied_slot_count: AtomicUsize, // 已占用的槽位数，包含编译中的管线

    /// 置位后不再分配新的编译任务
    shutting_down: AtomicBool,
}

impl PipelineStore {
    fn new(vulkan_device: Arc<ash::Device>, render_features: RenderFeatures) -> Self {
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
        Self {
            vulkan_device,
            pipeline_cache: RwLock::new(pipeline_cache),
            last_cache_hash,
            shader_module,
            pipeline_layouts_manager,
            render_features,
            pipelines: [const { OnceLock::new() }; PipelineKey::COUNT],
            occupied_slot_count: AtomicUsize::new(0),
            shutting_down: AtomicBool::new(false),
        }
    }

    fn get_or_create_final_pipeline(&self, key: PipelineKey) -> vk::Pipeline {
        let index = usize::from(key);
        // get_or_init保证只执行一次(其他会阻塞)
        *self.pipelines[index].get_or_init(|| {
            self.occupied_slot_count.fetch_add(1, Ordering::Relaxed);
            if !self.render_features.contains(RenderFeatures::GraphicsPipelineLibrary) {
                self.compile_pipeline(key)
            } else {
                self.link_pipeline(key, vk::PipelineCreateFlags::LINK_TIME_OPTIMIZATION_EXT)
                    .expect("Failed to link an optimized pipeline")
            }
        })
    }

    fn try_optimized_link(&self, key: PipelineKey) -> Option<vk::Pipeline> {
        let flags =
            vk::PipelineCreateFlags::LINK_TIME_OPTIMIZATION_EXT | vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED;
        let handle = match self.link_pipeline(key, flags) {
            Ok(handle) => handle,
            Err(vk::Result::PIPELINE_COMPILE_REQUIRED) => return None,
            Err(err) => panic!("Failed to link an optimized pipeline: {err:?}"),
        };

        // 前后台同时对同一槽位调用 get_or_init() 时，前台会阻塞到后台发布完成。
        // 因为共用缓存且前台已成功链接，预计等待时间应当非常短
        let mut candidate = Some(handle);
        let pipeline = *self.pipelines[usize::from(key)].get_or_init(|| {
            self.occupied_slot_count.fetch_add(1, Ordering::Relaxed);
            candidate.take().unwrap()
        });
        // 前台和后台同时创建了管线,销毁一个
        if let Some(unused) = candidate {
            unsafe { self.vulkan_device.destroy_pipeline(unused, None) };
        }
        Some(pipeline)
    }

    fn link_pipeline(&self, _key: PipelineKey, _flags: vk::PipelineCreateFlags) -> Result<vk::Pipeline, vk::Result> {
        todo!("Graphics pipeline library linking")
    }

    fn compile_pipeline(&self, key: PipelineKey) -> vk::Pipeline {
        let _span = tracing::info_span!("create_pipeline").entered();

        let vertex_entry_point = CString::new(<&'static str>::from(key.vertex)).unwrap();
        let fragment_entry_point = CString::new(<&'static str>::from(key.fragment)).unwrap();
        let vert_shader_stage_info = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(self.shader_module)
            .name(vertex_entry_point.as_c_str());
        let frag_shader_stage_info = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(self.shader_module)
            .name(fragment_entry_point.as_c_str());
        let shader_stages = [vert_shader_stage_info, frag_shader_stage_info];

        let binding_descriptions = [Vertex::binding_description()];
        let attribute_descriptions = Vertex::attribute_descriptions();
        let vertex_input_info = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&binding_descriptions)
            .vertex_attribute_descriptions(&attribute_descriptions);
        let input_assembly_info = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST)//虽然是动态状态但是还是需要指定,因为只允许动态同一种拓扑类别
            ;
        // 不用eds3的话仍然需要传入一个空结构体
        let viewport_state_info = vk::PipelineViewportStateCreateInfo::default();
        let rasterizer_info = vk::PipelineRasterizationStateCreateInfo::default()
            .depth_clamp_enable(false) //如果启用，超出近平面和远平面的部分会被夹紧到近平面和远平面上，而不是被丢弃。
            .polygon_mode(vk::PolygonMode::FILL) //填充三角形,而不是只绘制边框或点
            .line_width(1.0); //其他长度的线宽需要feature
        //TODO 多重采样
        let multisampling_info = vk::PipelineMultisampleStateCreateInfo::default()
            .sample_shading_enable(false)
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);

        //颜色混合
        let color_blend_attachment = vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(
                vk::ColorComponentFlags::R | vk::ColorComponentFlags::G | vk::ColorComponentFlags::B | vk::ColorComponentFlags::A,
            )
            .blend_enable(false);
        let color_blend_attachments = [color_blend_attachment];
        let color_blend_info = vk::PipelineColorBlendStateCreateInfo::default()
            .logic_op_enable(false) //如果启用，使用逻辑位运算而不是混合
            .attachments(&color_blend_attachments);
        let mut pipeline_rendering_create_info =
            vk::PipelineRenderingCreateInfo::default().color_attachment_formats(key.color_formats.formats());

        let dynamic_state_info = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&[
            vk::DynamicState::VIEWPORT_WITH_COUNT,
            vk::DynamicState::SCISSOR_WITH_COUNT,
            vk::DynamicState::PRIMITIVE_TOPOLOGY,
            vk::DynamicState::PRIMITIVE_RESTART_ENABLE,
            vk::DynamicState::RASTERIZER_DISCARD_ENABLE,
            vk::DynamicState::CULL_MODE,
            vk::DynamicState::FRONT_FACE,
        ]);

        let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&shader_stages)
            .vertex_input_state(&vertex_input_info)
            .input_assembly_state(&input_assembly_info)
            .viewport_state(&viewport_state_info)
            .rasterization_state(&rasterizer_info)
            .multisample_state(&multisampling_info)
            .color_blend_state(&color_blend_info)
            .dynamic_state(&dynamic_state_info)
            .layout(self.pipeline_layouts_manager.pipeline_layout(key.descriptor_set_layouts))
            .push_next(&mut pipeline_rendering_create_info);

        // 读锁覆盖管线创建，避免与缓存导出并发。
        let cache = self.pipeline_cache.read().unwrap();
        unsafe {
            self.vulkan_device
                .create_graphics_pipelines(*cache, &[pipeline_info], None)
                .expect("Failed to create a graphics pipeline")[0]
        }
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
        fs::remove_file(&tmp_path).ok(); // 忽略错误,确保临时文件不存在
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

    fn all_pipeline_keys() -> impl Iterator<Item = PipelineKey> {
        ColorFormatsId::iter().map(PipelineKey::main)
    }
}

impl Drop for PipelineStore {
    fn drop(&mut self) {
        for slot in &mut self.pipelines {
            if let Some(pipeline) = slot.take() {
                unsafe { self.vulkan_device.destroy_pipeline(pipeline, None) };
            }
        }
        unsafe {
            self.vulkan_device.destroy_shader_module(self.shader_module, None);
            self.vulkan_device
                .destroy_pipeline_cache(*self.pipeline_cache.get_mut().unwrap(), None);
        }
    }
}

// 因为会遍历所有可能的 pipeline key,所以编译完毕直接结束任务
async fn run_prewarm_dispatcher(store: Arc<PipelineStore>, mut priority_rx: Option<mpsc::UnboundedReceiver<PipelineKey>>) {
    let mut keys = PipelineStore::all_pipeline_keys();

    //cpu 核心数与并发上限只在调度任务启动时算一次
    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let concurrency = cores.max(2) - 1; //给渲染线程留一个核

    //同时在编译的管线数量上限
    let prewarm_permits = Arc::new(Semaphore::new(concurrency));

    //每创建多少条管线落一次盘
    let cache_flush_interval = cores * 8;
    //上次落盘时的表长度,flush_cache()避免device.get_pipeline_cache_data频繁device.get_pipeline_cache_data()
    let mut slot_count_at_last_flush = 0;

    loop {
        if store.shutting_down.load(Ordering::Acquire) {
            break;
        }

        // 先取得许可，等待期间收到的优先任务也可以抢在普通任务前面。
        let Ok(permit) = Arc::clone(&prewarm_permits).acquire_owned().await else {
            break;
        };
        if store.shutting_down.load(Ordering::Acquire) {
            break;
        }
        let Some(key) = priority_rx.as_mut().and_then(|rx| rx.try_recv().ok()).or_else(|| keys.next()) else {
            break;
        };
        let task_store = Arc::clone(&store);
        task::spawn_blocking(move || {
            let _permit = permit;
            task_store.get_or_create_final_pipeline(key);
            // 归还许可前释放引用，确保调度器结束后后端独占 PipelineStore。
            drop(task_store);
        });

        let occupied_slots = store.occupied_slot_count.load(Ordering::Relaxed);
        // 前后台都可能初始化槽位，计数可能一次跨过多个值,所以不要用is_multiple_of
        if occupied_slots - slot_count_at_last_flush >= cache_flush_interval {
            let flush_store = Arc::clone(&store);
            task::spawn_blocking(move || flush_store.flush_cache())
                .await
                .expect("Pipeline cache flush task failed");
            slot_count_at_last_flush = occupied_slots;
        }
    }

    //关停: 等所有阻塞任务结束,再落最后一次
    let _all_permits = prewarm_permits.acquire_many(concurrency as u32).await;
    // occupied_slot_count 在编译开始时增加，无法判断上次保存后是否又有管线编译完成。
    task::spawn_blocking(move || store.flush_cache())
        .await
        .expect("Final pipeline cache flush task failed");
}

pub(super) struct PipelineBackend {
    store: Arc<PipelineStore>,
    dispatcher: task::JoinHandle<()>,
    fast_links: Box<[Option<FastLink>]>,
    fast_link_count: usize,
    priority_tx: Option<mpsc::UnboundedSender<PipelineKey>>,
}

impl PipelineBackend {
    pub(super) fn new(vulkan_device: Arc<ash::Device>, render_features: RenderFeatures) -> Self {
        let fast_linking = render_features.contains(RenderFeatures::GraphicsPipelineLibraryFastLinking);
        let (priority_tx, priority_rx) = fast_linking.then(mpsc::unbounded_channel).unzip();
        let fast_links = if fast_linking {
            std::iter::repeat_with(|| None).take(PipelineKey::COUNT).collect()
        } else {
            Box::default()
        };
        let store = Arc::new(PipelineStore::new(vulkan_device, render_features));
        let dispatcher = tokio::spawn(run_prewarm_dispatcher(Arc::clone(&store), priority_rx));
        Self {
            store,
            dispatcher,
            fast_links,
            fast_link_count: 0,
            priority_tx,
        }
    }

    fn get_or_create_pipeline(&mut self, key: PipelineKey, frame_index: usize) -> vk::Pipeline {
        let index = usize::from(key);
        if let Some(&handle) = self.store.pipelines[index].get() {
            return handle;
        }
        //这里判断的是数组长度,初始全都是None不是空数组
        //销毁时清空
        if !self.fast_links.is_empty() {
            if let Some(fast_link) = self.fast_links[index].as_mut() {
                fast_link.last_used_frame_index = frame_index;
                return fast_link.handle;
            }
            if let Some(handle) = self.store.try_optimized_link(key) {
                return handle;
            }
            let handle = self
                .store
                .link_pipeline(key, vk::PipelineCreateFlags::empty())
                .expect("Failed to create a fast-linked pipeline");
            return self.register_fast_link(key, handle, frame_index);
        }
        self.store.get_or_create_final_pipeline(key)
    }

    fn register_fast_link(&mut self, key: PipelineKey, handle: vk::Pipeline, frame_index: usize) -> vk::Pipeline {
        let index = usize::from(key);
        // 创建期间后台可能已经发布最终管线，此时新句柄还没有绑定过。
        if let Some(&ready) = self.store.pipelines[index].get() {
            unsafe { self.store.vulkan_device.destroy_pipeline(handle, None) };
            return ready;
        }
        let fast_link_slot = &mut self.fast_links[index];
        assert!(fast_link_slot.is_none(), "Fast Link already registered");
        *fast_link_slot = Some(FastLink {
            handle,
            last_used_frame_index: frame_index,
        });
        self.fast_link_count += 1;
        let _ = self
            .priority_tx
            .as_ref()
            .expect("Fast Link requires Graphics pipeline libraries")
            .send(key);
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
    fn bind_pipeline(&mut self, command_buffer: vk::CommandBuffer, pipeline_key: PipelineKey, frame_index: usize) {
        let pipeline = self.get_or_create_pipeline(pipeline_key, frame_index);
        unsafe {
            self.store
                .vulkan_device
                .cmd_bind_pipeline(command_buffer, vk::PipelineBindPoint::GRAPHICS, pipeline);
        }
    }

    fn release_frame(&mut self, frame_index: usize) {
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
        // 并非所有下标组合都是有效管线，只检查全量预热覆盖的 key。
        if self.fast_link_count == 0
            && self.dispatcher.is_finished()
            && PipelineStore::all_pipeline_keys().all(|key| self.store.pipelines[usize::from(key)].get().is_some())
        {
            self.fast_links = Box::default();
            self.priority_tx = None;
        }
    }

    fn request_shutdown(&self) {
        self.store.shutting_down.store(true, Ordering::Release);
    }
}

impl Drop for PipelineBackend {
    fn drop(&mut self) {
        self.request_shutdown();
        // 渲染线程已进入共享的 Runtime，等待在飞编译和缓存落盘完成。
        tokio::runtime::Handle::current()
            .block_on(&mut self.dispatcher)
            .expect("Pipeline prewarming failed");

        for link in std::mem::take(&mut self.fast_links).into_iter().flatten() {
            unsafe { self.store.vulkan_device.destroy_pipeline(link.handle, None) };
        }
    }
}

struct ShaderObjectBackend {}
