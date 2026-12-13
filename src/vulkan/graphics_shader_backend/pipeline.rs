use ash::vk;
use std::ffi::CString;
use std::fs;
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, RwLock};
use tracing::{error, warn};

use strum::IntoEnumIterator;
use tokio::sync::{Semaphore, mpsc};
use tokio::task;

use super::super::Vertex;
use super::super::render::MAX_FRAMES_IN_FLIGHT;
use super::{
    ColorFormatsId, FragmentShader, GraphicsShaderBackend, PIPELINE_CACHE_PATH, PipelineDescriptorSetId, PipelineKey,
    PipelineLayoutsManager, VertexShader,
};
/// 内嵌的 SPIR-V shader
const SHADER_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shader.spv"));

struct Pipeline {
    handle: vk::Pipeline,
    device: Arc<ash::Device>,
}
impl Drop for Pipeline {
    fn drop(&mut self) {
        unsafe { self.device.destroy_pipeline(self.handle, None) };
    }
}
enum PipelineSlot {
    /// 还没创建过任何管线
    None,
    /// None = 后台正在编译，尚无可用管线
    /// Some = 已有fast link管线,优化link正在进行
    Compiling(Option<Arc<Pipeline>>),
    /// fast link 可用，且当前没有优化任务在跑,这个状态的持续时间应当非常短.
    FastLink(Arc<Pipeline>),
    /// 传统管线，或 GPL 的优化链接结果
    OptimizationLink(Arc<Pipeline>),
}

//多个任务需要共享的编译状态
struct PipelineStore {
    vulkan_device: Arc<ash::Device>,
    pipeline_cache: RwLock<vk::PipelineCache>, //这里使用锁是因为获取管线数据不在vulkan内部锁的范围内
    last_cache_size: AtomicUsize,              //这里要用有效数据的长度而不是文件的长度,驱动更新可能会导致缓存失效
    shader_module: vk::ShaderModule,
    pipeline_layouts_manager: PipelineLayoutsManager,
    // 前台编译长期持锁,保证Compiling(None)只会来自后台任务,避免前后台同时发布结果的竞争
    // 后台只有在状态变化的一瞬间持锁
    pipelines: [Mutex<PipelineSlot>; PipelineKey::COUNT],
    // 前台正在等待的索引,只应该有一个前台
    waiting_pipeline_index: Mutex<Option<usize>>,
    // 因为前台全程持锁所以在传统管线下等待后台编译完成需要一个变量
    // fast link的话不需要等待后台编译
    pipeline_ready: Condvar,
    occupied_slot_count: AtomicUsize, // 已占用的槽位数，包含编译中的管线

    /// 置位后不再分配新的编译任务，销毁前由 destroy() 设置
    shutting_down: AtomicBool,
}

impl PipelineStore {
    fn wait_for_pipeline<'a>(&'a self, index: usize, mut slot: MutexGuard<'a, PipelineSlot>) -> Arc<Pipeline> {
        loop {
            Self::wait_for_notification(&self.waiting_pipeline_index, &self.pipeline_ready, index, slot);
            // wait_for_notification 已释放等待锁，重新获取槽位锁确认是否已发布。
            slot = self.pipelines[index].lock().unwrap();
            match &*slot {
                PipelineSlot::OptimizationLink(pipeline) => return Arc::clone(pipeline),
                PipelineSlot::Compiling(None) => continue, // 伪唤醒
                _ => unreachable!("等待后台编译时出现意外的槽位状态"),
            }
        }
    }

    fn wait_for_notification(
        waiting_pipeline_index: &Mutex<Option<usize>>,
        pipeline_ready: &Condvar,
        index: usize,
        slot: MutexGuard<'_, PipelineSlot>,
    ) {
        // 先登记再释放槽位锁，避免后台在登记前发布并错过通知。
        let mut waiting = waiting_pipeline_index.lock().unwrap();
        assert!(waiting.is_none(), "只支持一个前台等待者");
        *waiting = Some(index);

        // 释放槽位锁，让后台可以发布编译结果。此时仍持有 waiting_pipeline_index 锁。
        drop(slot);

        waiting = pipeline_ready.wait(waiting).unwrap();
        *waiting = None;
    }

    fn notify_pipeline_ready(waiting_pipeline_index: &Mutex<Option<usize>>, pipeline_ready: &Condvar, index: usize) {
        let waiting = waiting_pipeline_index.lock().unwrap();
        // 只有当前等待的索引与通知的索引一致时才唤醒等待者。
        if *waiting == Some(index) {
            pipeline_ready.notify_one();
        }
    }

    fn new(vulkan_device: Arc<ash::Device>) -> Self {
        let pipeline_cache = unsafe {
            match vulkan_device.create_pipeline_cache(
                &vk::PipelineCacheCreateInfo::default().initial_data(&fs::read(PIPELINE_CACHE_PATH).unwrap_or_default()),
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
        let last_cache_size = AtomicUsize::new(
            unsafe { vulkan_device.get_pipeline_cache_data(pipeline_cache) }
                .unwrap()
                .len(),
        );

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
            last_cache_size,
            shader_module,
            pipeline_layouts_manager,
            pipelines: std::array::from_fn(|_| Mutex::new(PipelineSlot::None)),
            waiting_pipeline_index: Mutex::new(None),
            pipeline_ready: Condvar::new(),
            occupied_slot_count: AtomicUsize::new(0),
            shutting_down: AtomicBool::new(false),
        }
    }
    /// 后台只处理空槽和等待优化的 Fast Link。
    fn prewarm_pipeline(&self, key: PipelineKey) {
        let index = usize::from(key);
        {
            let mut slot = self.pipelines[index].lock().unwrap();
            match &*slot {
                PipelineSlot::None => {
                    *slot = PipelineSlot::Compiling(None);
                    self.occupied_slot_count.fetch_add(1, Ordering::Relaxed);
                }
                PipelineSlot::FastLink(pipeline) => {
                    // 优化期间前台仍可使用原管线，槽位已计数。
                    *slot = PipelineSlot::Compiling(Some(Arc::clone(pipeline)));
                }
                PipelineSlot::Compiling(_) | PipelineSlot::OptimizationLink(_) => return,
            }
        }
        let pipeline = self.compile_pipeline(key);
        *self.pipelines[index].lock().unwrap() = PipelineSlot::OptimizationLink(pipeline);
        Self::notify_pipeline_ready(&self.waiting_pipeline_index, &self.pipeline_ready, index);
    }

    fn compile_pipeline(&self, key: PipelineKey) -> Arc<Pipeline> {
        Self::create_graphics_pipeline(
            &self.vulkan_device,
            &self.pipeline_cache,
            self.shader_module,
            self.pipeline_layouts_manager.pipeline_layout(key.descriptor_set_layouts),
            &key,
        )
    }

    fn create_graphics_pipeline(
        vulkan_device: &Arc<ash::Device>,
        pipeline_cache: &RwLock<vk::PipelineCache>,
        shader_module: vk::ShaderModule,
        pipeline_layout: vk::PipelineLayout,
        key: &PipelineKey,
    ) -> Arc<Pipeline> {
        let _span = tracing::info_span!("create_pipeline").entered();

        let vertex_entry_point = CString::new(<&'static str>::from(key.vertex)).unwrap();
        let fragment_entry_point = CString::new(<&'static str>::from(key.fragment)).unwrap();
        let vert_shader_stage_info = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(shader_module)
            .name(vertex_entry_point.as_c_str());
        let frag_shader_stage_info = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(shader_module)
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
            .layout(pipeline_layout)
            .push_next(&mut pipeline_rendering_create_info);

        let pipeline = {
            //读守卫跨越整个创建调用;落盘取写锁,与这里互斥
            let cache = pipeline_cache.read().unwrap();
            let created = unsafe {
                vulkan_device
                    .create_graphics_pipelines(*cache, &[pipeline_info], None)
                    .expect("Failed to create a graphics pipeline")
            };
            created[0]
        };
        Arc::new(Pipeline {
            handle: pipeline,
            device: Arc::clone(vulkan_device),
        })
    }

    /// 阻塞等待写锁；调用方必须是阻塞线程
    fn flush_cache(&self) {
        let cache_data = {
            //这里的写锁是为了和创建管线时的读锁互斥,vulkan不保证创建管线和获取缓存数据之间的同步
            #[allow(clippy::readonly_write_lock)]
            let cache = self.pipeline_cache.write().unwrap();
            unsafe { self.vulkan_device.get_pipeline_cache_data(*cache) }.expect("Failed to get pipeline cache data")
        };

        let old_size = self.last_cache_size.load(Ordering::Relaxed);
        //第一次写盘的时候如果旧的缓存失效这里就会是小于
        //驱动可能重新组织缓存数据,导致大小变小,但是考虑兼容这种情况就太麻烦了
        if cache_data.len() <= old_size {
            return; //不需要写盘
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
        };

        self.last_cache_size.store(cache_data.len(), Ordering::Relaxed);
    }

    fn all_pipeline_keys() -> impl Iterator<Item = PipelineKey> {
        //如果用上了其他格式要添加到这里

        VertexShader::iter().flat_map(|vertex| {
            FragmentShader::iter().flat_map(move |fragment| {
                PipelineDescriptorSetId::iter().flat_map(move |layout| {
                    ColorFormatsId::iter().map(move |format| PipelineKey {
                        vertex,
                        fragment,
                        descriptor_set_layouts: layout,
                        color_formats: format,
                    })
                })
            })
        })
    }

    /// 调用前必须：调度任务已退出、所有阻塞编译任务已结束
    fn destroy(&self) {
        for slot in &self.pipelines {
            *slot.lock().unwrap() = PipelineSlot::None;
        }
        self.occupied_slot_count.store(0, Ordering::Relaxed);
        self.pipeline_layouts_manager.destroy();
        unsafe {
            self.vulkan_device.destroy_shader_module(self.shader_module, None);
            #[allow(clippy::readonly_write_lock)]
            let cache = self.pipeline_cache.write().unwrap();
            self.vulkan_device.destroy_pipeline_cache(*cache, None);
        }
    }
}

// 因为会遍历所有可能的 pipeline key,所以编译完毕直接结束任务
async fn run_prewarm_dispatcher(store: Arc<PipelineStore>, mut priority_rx: mpsc::UnboundedReceiver<PipelineKey>) {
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

        //优先队列里有就直接拿，没有就从全量迭代里取
        let key = match priority_rx.try_recv() {
            Ok(key) => Some(key),
            Err(mpsc::error::TryRecvError::Empty) => keys.next(),
            Err(mpsc::error::TryRecvError::Disconnected) => break,
        };

        //keys 消耗完，调度任务结束
        let Some(key) = key else {
            break;
        };

        //并发上限由信号量控制
        let Ok(permit) = Arc::clone(&prewarm_permits).acquire_owned().await else {
            break;
        };

        let task_store = Arc::clone(&store);
        task::spawn_blocking(move || {
            let _permit = permit;
            task_store.prewarm_pipeline(key);
        });

        let occupied_slots = store.occupied_slot_count.load(Ordering::Relaxed);
        // 这里不要用 occupied_slots.is_multiple_of(cache_flush_interval) 判断, 因为get_or_create_pipeline会创建fast link管线,可能会跳过整除
        if occupied_slots - slot_count_at_last_flush >= cache_flush_interval {
            let flush_store = Arc::clone(&store);
            let _ = task::spawn_blocking(move || flush_store.flush_cache()).await;
            slot_count_at_last_flush = occupied_slots;
        }
    }

    //关停: 等所有阻塞任务结束,再落最后一次
    let _all_permits = prewarm_permits.acquire_many(concurrency as u32).await;
    let flush_store = Arc::clone(&store);
    // occupied_slot_count 在编译开始时增加，无法判断上次保存后是否又有管线编译完成。
    let _ = task::spawn_blocking(move || flush_store.flush_cache()).await;

    priority_rx.close();
}

pub(super) struct PipelineBackend {
    store: Arc<PipelineStore>,
    dispatcher: task::JoinHandle<()>,
    /// 高优先级任务队列：GPL 创建完 fast link 后把优化 link 的 key 从这里送进调度任务
    priority_tx: mpsc::UnboundedSender<PipelineKey>,
    retained_pipelines: [Vec<Arc<Pipeline>>; MAX_FRAMES_IN_FLIGHT], //优化链接的管线可以替换掉fast链接的管线,存在这里避免释放
}

impl PipelineBackend {
    //需要传出是否是 fast link
    fn get_or_create_pipeline(&self, key: PipelineKey) -> (Arc<Pipeline>, bool) {
        //TODO 把渲染放到单独线程,这里会阻塞主线程
        let index = usize::from(key);
        let mut slot = self.store.pipelines[index].lock().unwrap();
        match &*slot {
            PipelineSlot::None => {
                // 前台持锁直到发布，无需写入 Compiling(None)。
                self.store.occupied_slot_count.fetch_add(1, Ordering::Relaxed);
                let pipeline = self.store.compile_pipeline(key);
                *slot = PipelineSlot::OptimizationLink(Arc::clone(&pipeline));
                (pipeline, false)
            }
            PipelineSlot::Compiling(None) => {
                // GPL 路径下，前台应持有槽位锁尝试创建 Fast Link。
                // 成功后写入 Compiling(Some(pipeline)) 并立即返回该管线，无需重复调度后台优化。
                // 当前仅支持传统管线，释放槽位锁并等待后台编译完成。
                (self.store.wait_for_pipeline(index, slot), false)
            }
            PipelineSlot::Compiling(Some(pipeline)) | PipelineSlot::FastLink(pipeline) => (Arc::clone(pipeline), true),
            PipelineSlot::OptimizationLink(pipeline) => (Arc::clone(pipeline), false),
        }
    }

    /// GPL：fast link 创建完成后把优化链接的 key 送进调度任务
    fn prioritize_optimization(&self, key: PipelineKey) {
        let _ = self.priority_tx.send(key);
    }

    pub(super) fn new(vulkan_device: Arc<ash::Device>) -> Self {
        let (priority_tx, priority_rx) = mpsc::unbounded_channel();

        let store = Arc::new(PipelineStore::new(vulkan_device));
        let dispatcher = tokio::spawn(run_prewarm_dispatcher(Arc::clone(&store), priority_rx));

        Self {
            store,
            dispatcher,
            priority_tx,
            retained_pipelines: Default::default(),
        }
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
        let (pipeline, fast_link) = self.get_or_create_pipeline(pipeline_key);
        unsafe {
            self.store
                .vulkan_device
                .cmd_bind_pipeline(command_buffer, vk::PipelineBindPoint::GRAPHICS, pipeline.handle)
        };

        if fast_link {
            self.retained_pipelines[frame_index].push(pipeline);
        }
    }

    fn release_frame(&mut self, frame_index: usize) {
        let retained_pipelines = &mut self.retained_pipelines[frame_index];
        retained_pipelines.clear();
    }

    fn destroy(&mut self) {
        //1. 置关闭标志：调度任务下一轮就退出，不再分配新的编译任务
        self.store.shutting_down.store(true, Ordering::Release);

        //2. 阻塞等待调度任务退出(它内部会等所有在飞编译结束)
        if !self.dispatcher.is_finished() {
            tokio::task::block_in_place(|| {
                let _ = tokio::runtime::Handle::current().block_on(&mut self.dispatcher);
            });
        }

        //3. 释放每帧保活的引用
        for retained_pipelines in &mut self.retained_pipelines {
            retained_pipelines.clear();
        }

        //4. 销毁管线 / layout / shader module / cache
        self.store.destroy();
    }
}

struct ShaderObjectBackend {}
