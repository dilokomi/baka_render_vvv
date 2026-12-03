use ash::vk;
use std::collections::hash_map::Entry;
use std::collections::{HashMap, VecDeque};
use std::ffi::CString;
use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc as std_mpsc, Arc, Condvar, Mutex, RwLock};

use strum::IntoEnumIterator;
use tokio::sync::{mpsc, Semaphore};
use tokio_util::sync::CancellationToken;
use tokio::task;

use super::super::render::MAX_FRAMES_IN_FLIGHT;
use super::super::Vertex;
use super::{
    FragmentShader, GraphicsShaderBackend, PipelineDescriptorSetId, PipelineLayoutsManager, VertexShader,
    PIPELINE_CACHE_PATH,
};

pub struct Pipeline {
    pub handle: vk::Pipeline,
    device: Arc<ash::Device>,
}
impl Drop for Pipeline {
    fn drop(&mut self) {
        unsafe { self.device.destroy_pipeline(self.handle, None) };
    }
}

pub enum PipelineMapSlot {
    /// None = 正在进行第一次编译
    /// Some = 已有fast link管线,优化link正在进行
    Compiling(Option<Arc<Pipeline>>),
    /// fast link 可用，且当前没有优化任务在跑
    FastLink(Arc<Pipeline>),
    /// 传统管线，或 GPL 的优化链接结果
    OptimizationLink(Arc<Pipeline>),
}
impl PipelineMapSlot {
    pub fn usable(&self) -> Option<&Arc<Pipeline>> {
        match self {
            PipelineMapSlot::Compiling(pipeline) => pipeline.as_ref(),
            PipelineMapSlot::FastLink(pipeline) | PipelineMapSlot::OptimizationLink(pipeline) => {
                Some(pipeline)
            }
        }
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
pub struct PipelineKey {
    pub vertex: VertexShader,
    pub fragment: FragmentShader,
    pub descriptor_set_layouts: PipelineDescriptorSetId,
    pub color_formats: Box<[vk::Format]>, //运行时长度的数组不能clone,所以要box
}

//多个任务需要共享的编译状态
pub struct PipelineStore {
    vulkan_device: Arc<ash::Device>,
    pipeline_cache: RwLock<vk::PipelineCache>,
    old_pipeline_cache_size: AtomicUsize,
    shader_module: vk::ShaderModule,
    pipeline_layouts_manager: PipelineLayoutsManager,

    pipelines: Mutex<HashMap<PipelineKey, PipelineMapSlot>>,
    compile_cv: Condvar,

    /// 高优先级任务,使用Graphics pipeline libraries时创建完成fast link就把优化link加入队列
    priority_tx: mpsc::Sender<PipelineKey>,

}

impl PipelineStore {
    fn new(vulkan_device: Arc<ash::Device>, priority_tx: mpsc::Sender<PipelineKey>) -> Self {
        let pipeline_cache = unsafe {
            vulkan_device
                .create_pipeline_cache(
                    &vk::PipelineCacheCreateInfo::default()
                        .initial_data(&fs::read(PIPELINE_CACHE_PATH).unwrap_or_default()),
                    None,
                )
                .expect("Failed to create pipeline cache")
        };
        let old_pipeline_cache_size =
            AtomicUsize::new(unsafe { vulkan_device.get_pipeline_cache_data(pipeline_cache) }.unwrap().len());

        let shader_module = unsafe {
            vulkan_device
                .create_shader_module(
                    &vk::ShaderModuleCreateInfo::default().code(bytemuck::cast_slice(
                        &fs::read("shaders/shader.spv").expect("Failed to read shader file"),
                    )),
                    None,
                )
                .unwrap()
        };

        let pipeline_layouts_manager = PipelineLayoutsManager::new(vulkan_device.clone());

        Self {
            vulkan_device,
            pipeline_cache: RwLock::new(pipeline_cache),
            old_pipeline_cache_size,
            shader_module,
            pipeline_layouts_manager,
            pipelines: Mutex::new(HashMap::new()),
            compile_cv: Condvar::new(),
            priority_tx,
        }
    }

    //管线尽量提前编译
    fn get_or_create_pipeline(&self, key: PipelineKey) -> Arc<Pipeline> {
        {
            let mut slots = self.pipelines.lock().unwrap();
            let mut busy = false;//这个变量表示当前位置正在第一次编译
            match slots.entry(key.clone()) {
                Entry::Occupied(e) => match e.get().usable() {
                    Some(pipeline) => return Arc::clone(pipeline),
                    None => busy = true,
                },
                Entry::Vacant(v) => {
                    v.insert(PipelineMapSlot::Compiling(None));
                }
            };

            if busy {
                
                loop {
                    slots = self.compile_cv.wait(slots).unwrap(); //这里会释放锁并等待通知
                    match slots.get(&key) {
                        Some(slot) => {
                            if let Some(pipeline) = slot.usable() {
                                return Arc::clone(pipeline);
                            }
                            //还是 Compiling，继续等
                        }
                        None => unreachable!("PipelineMapSlot不应该被移除"),
                    }
                }
            }
        }

        let pipeline = Self::_create_pipeline(
            &self.vulkan_device,
            &self.pipeline_cache,
            self.shader_module,
            self.pipeline_layouts_manager.get_pipeline_layout(key.descriptor_set_layouts),
            &key,
        );
        self.publish_new(&key, pipeline)
    }

    /// 调度任务路径：已经在编译或已可用就跳过，不等待
    fn create_blocking(&self, key: PipelineKey) {
        {
            let mut slots = self.pipelines.lock().unwrap();
            if slots.contains_key(&key) {
                return;
            }
            slots.insert(key.clone(), PipelineMapSlot::Compiling(None));
        }

        let pipeline = Self::_create_pipeline(
            &self.vulkan_device,
            &self.pipeline_cache,
            self.shader_module,
            self.pipeline_layouts_manager.get_pipeline_layout(key.descriptor_set_layouts),
            &key,
        );
        self.publish_new(&key, pipeline);
    }

    fn publish_new(&self, key: &PipelineKey, pipeline: Arc<Pipeline>) -> Arc<Pipeline> {
        {
            let mut slots = self.pipelines.lock().unwrap();
            slots.insert(key.clone(), PipelineMapSlot::OptimizationLink(Arc::clone(&pipeline)));
            //GPL阶段: 这里插FastLink, 然后self.enqueue_priority(key.clone())
        }
        self.compile_cv.notify_all();
        pipeline
    }

    
    #[allow(dead_code)] //GPL 阶段使用
    fn enqueue_priority(&self, key: PipelineKey) {
        let _ = self.priority_tx.try_send(key);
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
            .depth_clamp_enable(false)//如果启用，超出近平面和远平面的部分会被夹紧到近平面和远平面上，而不是被丢弃。
            .polygon_mode(vk::PolygonMode::FILL)//填充三角形,而不是只绘制边框或点
            .line_width(1.0);//其他长度的线宽需要feature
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
            vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&key.color_formats);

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
            let cache = self.pipeline_cache.write().unwrap();
            unsafe { self.vulkan_device.get_pipeline_cache_data(*cache) }.unwrap()
        };

        let old_size = self.old_pipeline_cache_size.load(Ordering::Relaxed);
        if cache_data.len() == old_size {
            return; //和上次写盘的数据相同,不重复写
        }

        fs::write(PIPELINE_CACHE_PATH, &cache_data).expect("Failed to write pipeline cache");
        self.old_pipeline_cache_size.store(cache_data.len(), Ordering::Relaxed);
    }

    fn all_pipeline_keys() -> impl Iterator<Item = PipelineKey> {
        //如果用上了其他格式要添加到这里
        const COLOR_FORMATS: [vk::Format; 2] = [vk::Format::R16G16B16A16_SFLOAT, vk::Format::B8G8R8A8_SRGB];
        VertexShader::iter().flat_map(|vertex| {
            FragmentShader::iter().flat_map(move |fragment| {
                PipelineDescriptorSetId::iter().flat_map(move |layout| {
                    COLOR_FORMATS.into_iter().map(move |format| PipelineKey {
                        vertex,
                        fragment,
                        descriptor_set_layouts: layout,
                        color_formats: Box::new([format]),
                    })
                })
            })
        })
    }

    /// 调用前必须：调度任务已退出、所有阻塞编译任务已结束
    fn destroy(&self) {
        let slots = {
            let mut guard = self.pipelines.lock().unwrap();
            std::mem::take(&mut *guard)
        };
        drop(slots); //Pipeline::drop在这里执行,不持map锁

        self.pipeline_layouts_manager.destroy();
        unsafe {
            self.vulkan_device.destroy_shader_module(self.shader_module, None);
            let cache = self.pipeline_cache.write().unwrap();
            self.vulkan_device.destroy_pipeline_cache(*cache, None);
        }
    }
}

/// 唯一的调度任务：优先队列 -> 全量 key 迭代；并发由 prewarm_slots 限制。
async fn run_dispatcher(
    store: Arc<PipelineStore>,
    mut priority_rx: mpsc::Receiver<PipelineKey>,
    shutdown: CancellationToken,
    done_tx: std_mpsc::Sender<()>,
) {
    let mut priority: VecDeque<PipelineKey> = VecDeque::new();
    let mut keys = PipelineStore::all_pipeline_keys();

    //cpu 核心数与并发上限只在调度任务启动时算一次
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let concurrency = cores.max(2) - 1; //给渲染线程留一个核

    //同时在编译的管线数量上限
    let prewarm_slots = Arc::new(Semaphore::new(concurrency));

    //每创建多少条管线落一次盘
    let cache_flush_interval = cores * 8;

    loop {
        if shutdown.is_cancelled() {
            break;
        }

        while let Ok(key) = priority_rx.try_recv() {
            priority.push_back(key);
        }

        let key = priority.pop_front().or_else(|| keys.next());

        let Some(key) = key else {
            //排空: 落最后一段
            let flush_store = Arc::clone(&store);
            let _ = task::spawn_blocking(move || flush_store.flush_cache()).await;

            tokio::select! {
                biased;
                _ = shutdown.cancelled() => break,
                msg = priority_rx.recv() => match msg {
                    Some(key) => priority.push_back(key),
                    None => break,
                },
            }
            continue;
        };

        //并发上限仍然由信号量控制
        let Ok(permit) = Arc::clone(&prewarm_slots).acquire_owned().await else {
            break;
        };

        let task_store = Arc::clone(&store);
        task::spawn_blocking(move || {
            let _permit = permit;
            task_store.create_blocking(key);
        });

        //判断放在spawn_blocking之后: 表长度到整除点就落盘
        let len = store.pipelines.lock().unwrap().len();
        if len != 0 && len % cache_flush_interval == 0 {
            let flush_store = Arc::clone(&store);
            let _ = task::spawn_blocking(move || flush_store.flush_cache()).await;
        }
    }

    //关停: 等所有阻塞任务结束,再落最后一次
    let _all = prewarm_slots.acquire_many(concurrency as u32).await;
    let flush_store = Arc::clone(&store);
    let _ = task::spawn_blocking(move || flush_store.flush_cache()).await;

    let _ = done_tx.send(());
}

pub struct PipelineBackend {
    store: Arc<PipelineStore>,
    shutdown: CancellationToken,
    dispatcher_done: Mutex<Option<std_mpsc::Receiver<()>>>,
    retained: [Mutex<Vec<Arc<Pipeline>>>; MAX_FRAMES_IN_FLIGHT], //优化链接的管线可以替换掉fast链接的管线,存在这里避免释放
}

impl PipelineBackend {
    pub fn new(vulkan_device: Arc<ash::Device>) -> Self {
        let (priority_tx, priority_rx) = mpsc::channel(64);
        let (done_tx, done_rx) = std_mpsc::channel();

        let shutdown = CancellationToken::new();

        let store = Arc::new(PipelineStore::new(vulkan_device, priority_tx));
        task::spawn(run_dispatcher(
            Arc::clone(&store),
            priority_rx,
            shutdown.clone(),
            done_tx,
        ));

        Self {
            store,
            shutdown,
            dispatcher_done: Mutex::new(Some(done_rx)),
            retained: Default::default(),
        }
    }
}

impl GraphicsShaderBackend for PipelineBackend {
    fn get_descriptor_set_layouts(&self, id: PipelineDescriptorSetId) -> Box<[vk::DescriptorSetLayout]> {
        self.store.pipeline_layouts_manager.get_descriptor_set_layouts(id)
    }
    fn get_pipeline_layout(&self, id: PipelineDescriptorSetId) -> vk::PipelineLayout {
        self.store.pipeline_layouts_manager.get_pipeline_layout(id)
    }
    fn bind_shader(&self, command_buffer: vk::CommandBuffer, shader_key: PipelineKey, frame_index: usize) {
        let pipeline = self.store.get_or_create_pipeline(shader_key);
        unsafe {
            self.store
                .vulkan_device
                .cmd_bind_pipeline(command_buffer, vk::PipelineBindPoint::GRAPHICS, pipeline.handle)
        };
        self.retained[frame_index].lock().unwrap().push(pipeline);
    }

    fn release_frame(&self, frame_index: usize) {
        let mut retained = self.retained[frame_index].lock().unwrap();
        retained.clear();
    }

    fn destroy(&self) {
        self.shutdown.cancel();

        //2. 阻塞等待调度任务退出(它内部会等所有在飞编译结束)
        if let Some(done) = self.dispatcher_done.lock().unwrap().take() {
            let _ = done.recv();
        }

        //3. 释放每帧保活的引用
        for retained in &self.retained {
            retained.lock().unwrap().clear();
        }

        //4. 销毁管线 / layout / shader module / cache
        self.store.destroy();
    }
}

struct ShaderObjectBackend {}
