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

pub struct Pipeline {
    pub handle: vk::Pipeline,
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
    /// None = 正在进行第一次编译
    /// Some = 已有fast link管线,优化link正在进行
    Compiling(Option<Arc<Pipeline>>),
    /// fast link 可用，且当前没有优化任务在跑,这个状态的持续时间应当非常短.
    FastLink(Arc<Pipeline>),
    /// 传统管线，或 GPL 的优化链接结果
    OptimizationLink(Arc<Pipeline>),
}

//多个任务需要共享的编译状态
pub struct PipelineStore {
    vulkan_device: Arc<ash::Device>,
    pipeline_cache: RwLock<vk::PipelineCache>, //这里使用锁是因为获取管线数据不在vulkan内部锁的范围内
    old_pipeline_cache_size: AtomicUsize,      //这里要用有效数据的长度而不是文件的长度,驱动更新可能会导致缓存失效
    shader_module: vk::ShaderModule,
    pipeline_layouts_manager: PipelineLayoutsManager,

    pipelines: Mutex<[PipelineSlot; PipelineKey::COUNT]>, //TODO: 改成每个槽位独立的锁
    pipelines_len: AtomicUsize,                           //存在数据的长度而不是编译完成的长度
    compile_cv: Condvar,

    /// 置位后不再分配新的编译任务，销毁前由 destroy() 设置
    shutting_down: AtomicBool,
}

impl PipelineStore {
    fn new(vulkan_device: Arc<ash::Device>) -> Self {
        let pipeline_cache = unsafe {
            match vulkan_device.create_pipeline_cache(
                &vk::PipelineCacheCreateInfo::default().initial_data(&fs::read(PIPELINE_CACHE_PATH).unwrap_or_default()),
                None,
            ) {
                Ok(cache) => cache,
                Err(e) => {
                    warn!("Failed to create pipeline cache with initial data: {}", e);
                    vulkan_device
                        .create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)
                        .expect("Failed to create pipeline cache")
                }
            }
        };
        let old_pipeline_cache_size = AtomicUsize::new(
            unsafe { vulkan_device.get_pipeline_cache_data(pipeline_cache) }
                .unwrap()
                .len(),
        );

        let shader_module = unsafe {
            let mut cursor = std::io::Cursor::new(SHADER_SPV);
            let shader_code = ash::util::read_spv(&mut cursor).expect("embedded SPIR-V is invalid");
            vulkan_device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&shader_code), None)
                .expect("Failed to create shader module")
        };

        let pipeline_layouts_manager = PipelineLayoutsManager::new(Arc::clone(&vulkan_device));
        let pipelines = Mutex::new(std::array::from_fn(|_| PipelineSlot::None));
        Self {
            vulkan_device,
            pipeline_cache: RwLock::new(pipeline_cache),
            old_pipeline_cache_size,
            shader_module,
            pipeline_layouts_manager,
            pipelines,
            pipelines_len: AtomicUsize::new(0),
            compile_cv: Condvar::new(),
            shutting_down: AtomicBool::new(false),
        }
    }
    // 写槽位并维护 len。
    // 槽位一旦创建就不会再写回 None（只有 clear() 批量重置
    // 如果真收到 None，说明状态机写错了，直接 panic。
    //把整张表的可变引用传进来，避免在函数内部再次加锁
    fn set_pipeline(
        &self,
        pipelines: &mut MutexGuard<'_, [PipelineSlot; PipelineKey::COUNT]>,
        key: PipelineKey,
        slot: PipelineSlot,
    ) {
        if matches!(slot, PipelineSlot::None) {
            unreachable!("PipelineSlot::None 只能由 clear() 写回");
        }
        let index = usize::from(key);

        //只有从无到有需要增加计数
        if matches!(pipelines[index], PipelineSlot::None) {
            self.pipelines_len.fetch_add(1, Ordering::Relaxed);
        }
        pipelines[index] = slot;
    }

    /// 调度任务路径：已经在编译或已可用就跳过，不等待
    fn create_blocking(&self, key: PipelineKey) {
        let index = usize::from(key);
        {
            let mut pipelines = self.pipelines.lock().unwrap();
            if !matches!(pipelines[index], PipelineSlot::None) {
                return;
            }
            self.set_pipeline(&mut pipelines, key, PipelineSlot::Compiling(None));
        }

        let pipeline = Self::_create_pipeline(
            &self.vulkan_device,
            &self.pipeline_cache,
            self.shader_module,
            self.pipeline_layouts_manager.get_pipeline_layout(key.descriptor_set_layouts),
            &key,
        );
        self.publish_new(key, pipeline);
    }

    fn publish_new(&self, key: PipelineKey, pipeline: Arc<Pipeline>) -> Arc<Pipeline> {
        {
            let mut pipelines = self.pipelines.lock().unwrap();
            self.set_pipeline(&mut pipelines, key, PipelineSlot::OptimizationLink(Arc::clone(&pipeline)));
        }
        self.compile_cv.notify_all();
        pipeline
    }

    fn _create_pipeline(
        vulkan_device: &Arc<ash::Device>,
        pipeline_cache: &RwLock<vk::PipelineCache>,
        shader_module: vk::ShaderModule,
        pipeline_layout: vk::PipelineLayout,
        key: &PipelineKey,
    ) -> Arc<Pipeline> {
        let _span = tracing::info_span!("create_pipeline").entered();

        let vertex_c_string = CString::new(<&'static str>::from(key.vertex)).unwrap();
        let fragment_c_string = CString::new(<&'static str>::from(key.fragment)).unwrap();
        let vert_shader_stage_info = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(shader_module)
            .name(vertex_c_string.as_c_str());
        let frag_shader_stage_info = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(shader_module)
            .name(fragment_c_string.as_c_str());
        let shader_stages = [vert_shader_stage_info, frag_shader_stage_info];

        let binding_descriptions = [Vertex::get_binding_description()];
        let attribute_descriptions = Vertex::get_attribute_descriptions();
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
            vk::PipelineRenderingCreateInfo::default().color_attachment_formats(key.color_formats.get_formats());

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
                    .expect("Failed to create graphics pipeline")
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

        let old_size = self.old_pipeline_cache_size.load(Ordering::Relaxed);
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
            error!("Failed to flush pipeline cache:{}", e);
            return;
        };

        self.old_pipeline_cache_size.store(cache_data.len(), Ordering::Relaxed);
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
        *self.pipelines.lock().unwrap() = std::array::from_fn(|_| PipelineSlot::None);
        self.pipelines_len.store(0, Ordering::Relaxed);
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
async fn run_dispatcher(store: Arc<PipelineStore>, mut priority_rx: mpsc::UnboundedReceiver<PipelineKey>) {
    let mut keys = PipelineStore::all_pipeline_keys();

    //cpu 核心数与并发上限只在调度任务启动时算一次
    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let concurrency = cores.max(2) - 1; //给渲染线程留一个核

    //同时在编译的管线数量上限
    let prewarm_slots = Arc::new(Semaphore::new(concurrency));

    //每创建多少条管线落一次盘
    let cache_flush_interval = cores * 8;
    //上次落盘时的表长度,flush_cache()避免device.get_pipeline_cache_data频繁device.get_pipeline_cache_data()
    let mut flushed_len = 0;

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
        let Ok(permit) = Arc::clone(&prewarm_slots).acquire_owned().await else {
            break;
        };

        let task_store = Arc::clone(&store);
        task::spawn_blocking(move || {
            let _permit = permit;
            task_store.create_blocking(key);
        });

        let len = store.pipelines_len.load(Ordering::Relaxed);
        // 这里不要用 len.is_multiple_of(cache_flush_interval) 判断, 因为get_or_create_pipeline会创建fast link管线,可能会跳过整除
        if len - flushed_len >= cache_flush_interval {
            let flush_store = Arc::clone(&store);
            let _ = task::spawn_blocking(move || flush_store.flush_cache()).await;
            flushed_len = len;
        }
    }

    //关停: 等所有阻塞任务结束,再落最后一次
    let _all = prewarm_slots.acquire_many(concurrency as u32).await;
    let flush_store = Arc::clone(&store);
    //len是有数据的长度不是编译完毕的长度,开始编译就会增加len,所以在这个位置len可能大于实际编译完成的数量
    //不在这里用len判断
    let _ = task::spawn_blocking(move || flush_store.flush_cache()).await;

    priority_rx.close();
}

pub struct PipelineBackend {
    store: Arc<PipelineStore>,
    dispatcher: task::JoinHandle<()>,
    /// 高优先级任务队列：GPL 创建完 fast link 后把优化 link 的 key 从这里送进调度任务
    priority_tx: mpsc::UnboundedSender<PipelineKey>,
    retained: [Vec<Arc<Pipeline>>; MAX_FRAMES_IN_FLIGHT], //优化链接的管线可以替换掉fast链接的管线,存在这里避免释放
}

impl PipelineBackend {
    /// 帧路径：没有就当场编，别人在编就等
    fn get_or_create_pipeline(&self, key: PipelineKey) -> (Arc<Pipeline>, bool) {
        let index = usize::from(key);
        {
            let mut pipelines = self.store.pipelines.lock().unwrap();
            loop {
                match &pipelines[index] {
                    // 空槽位：由当前线程负责第一次编译
                    PipelineSlot::None => break,
                    PipelineSlot::Compiling(Some(pipeline)) | PipelineSlot::FastLink(pipeline) => {
                        return (Arc::clone(pipeline), true);
                    }
                    PipelineSlot::OptimizationLink(pipeline) => return (Arc::clone(pipeline), false),
                    // 别人正在第一次编译：wait 会释放表锁
                    PipelineSlot::Compiling(None) => {}
                }
                //TODO 把渲染放到单独线程,这里会阻塞主线程
                pipelines = self.store.compile_cv.wait(pipelines).unwrap();
            }
            self.store.set_pipeline(&mut pipelines, key, PipelineSlot::Compiling(None));
        }

        let pipeline = PipelineStore::_create_pipeline(
            &self.store.vulkan_device,
            &self.store.pipeline_cache,
            self.store.shader_module,
            self.store
                .pipeline_layouts_manager
                .get_pipeline_layout(key.descriptor_set_layouts),
            &key,
        );
        //后面换上fastlink要把这里的false改成true
        (self.store.publish_new(key, pipeline), false)
    }

    /// GPL：fast link 创建完成后把优化链接的 key 送进调度任务
    fn enqueue_priority(&self, key: PipelineKey) {
        let _ = self.priority_tx.send(key);
    }

    pub fn new(vulkan_device: Arc<ash::Device>) -> Self {
        let (priority_tx, priority_rx) = mpsc::unbounded_channel();

        let store = Arc::new(PipelineStore::new(vulkan_device));
        let dispatcher = tokio::spawn(run_dispatcher(Arc::clone(&store), priority_rx));

        Self {
            store,
            dispatcher,
            priority_tx,
            retained: Default::default(),
        }
    }
}

impl GraphicsShaderBackend for PipelineBackend {
    fn get_descriptor_set_layouts(&self, id: PipelineDescriptorSetId) -> &[vk::DescriptorSetLayout] {
        self.store.pipeline_layouts_manager.get_descriptor_set_layouts(id)
    }
    fn get_pipeline_layout(&self, id: PipelineDescriptorSetId) -> vk::PipelineLayout {
        self.store.pipeline_layouts_manager.get_pipeline_layout(id)
    }
    fn bind_shader(&mut self, command_buffer: vk::CommandBuffer, shader_key: PipelineKey, frame_index: usize) {
        let (pipeline, fast_link) = self.get_or_create_pipeline(shader_key);
        unsafe {
            self.store
                .vulkan_device
                .cmd_bind_pipeline(command_buffer, vk::PipelineBindPoint::GRAPHICS, pipeline.handle)
        };

        if fast_link {
            self.retained[frame_index].push(pipeline);
        }
    }

    fn release_frame(&mut self, frame_index: usize) {
        let retained = &mut self.retained[frame_index];
        retained.clear();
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
        for retained in &mut self.retained {
            retained.clear();
        }

        //4. 销毁管线 / layout / shader module / cache
        self.store.destroy();
    }
}

struct ShaderObjectBackend {}
