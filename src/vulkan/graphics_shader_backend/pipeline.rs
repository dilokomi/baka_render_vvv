use ash::vk;
use std::ffi::CString;
use std::fs;
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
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
    render_features: RenderFeatures,
    vulkan_device: Arc<ash::Device>,
    pipeline_cache: RwLock<vk::PipelineCache>, //这里使用锁是因为获取管线数据不在vulkan内部锁的范围内
    last_cache_size: AtomicUsize,              //有效数据的长度而不是文件的长度,驱动更新可能会导致缓存失效
    shader_module: vk::ShaderModule,
    pipeline_layouts_manager: PipelineLayoutsManager,
    // 每个槽位只发布一次最终管线，直到 GPU 空闲且预热结束后统一销毁。
    pipelines: [OnceLock<vk::Pipeline>; PipelineKey::COUNT],
    fast_links: [Mutex<Option<FastLink>>; PipelineKey::COUNT],
    // 仅渲染线程登记和回收 Fast Link，数量为零时跳过整表扫描。
    fast_link_count: AtomicUsize,
    priority_tx: Option<mpsc::UnboundedSender<PipelineKey>>,
    occupied_slot_count: AtomicUsize, // 已占用的槽位数，包含编译中的管线

    /// 置位后不再分配新的编译任务，销毁前由 destroy() 设置
    shutting_down: AtomicBool,
}

impl PipelineStore {
    fn new(
        vulkan_device: Arc<ash::Device>,
        render_features: RenderFeatures,
        priority_tx: Option<mpsc::UnboundedSender<PipelineKey>>,
    ) -> Self {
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
        let last_cache_size = AtomicUsize::new(Self::cache_size(&vulkan_device, pipeline_cache));
        let shader_module = unsafe {
            let mut cursor = std::io::Cursor::new(SHADER_SPV);
            let shader_code = ash::util::read_spv(&mut cursor).expect("embedded SPIR-V is invalid");
            vulkan_device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&shader_code), None)
                .expect("Failed to create a shader module")
        };

        let pipeline_layouts_manager = PipelineLayoutsManager::new(Arc::clone(&vulkan_device));
        Self {
            render_features,
            vulkan_device,
            pipeline_cache: RwLock::new(pipeline_cache),
            last_cache_size,
            shader_module,
            pipeline_layouts_manager,
            pipelines: [const { OnceLock::new() }; PipelineKey::COUNT],
            fast_links: [const { Mutex::new(None) }; PipelineKey::COUNT],
            fast_link_count: AtomicUsize::new(0),
            priority_tx,
            occupied_slot_count: AtomicUsize::new(0),
            shutting_down: AtomicBool::new(false),
        }
    }

    fn get_or_create_pipeline(&self, key: PipelineKey, frame_index: usize) -> vk::Pipeline {
        let index = usize::from(key);
        if let Some(&handle) = self.pipelines[index].get() {
            return handle;
        }
        if self.render_features.contains(RenderFeatures::GraphicsPipelineLibrary) {
            if let Some(fast_link) = self.fast_links[index].lock().unwrap().as_mut() {
                fast_link.last_used_frame_index = frame_index;
                return fast_link.handle;
            }
            // GPL 接入后在此创建 Fast Link，再调用 register_fast_link。
        }
        self.get_or_create_final_pipeline(key)
    }

    fn register_fast_link(&self, key: PipelineKey, handle: vk::Pipeline, frame_index: usize) -> vk::Pipeline {
        let index = usize::from(key);
        let mut fast_link_slot = self.fast_links[index].lock().unwrap();
        // 创建期间后台可能已经发布最终管线，此时新句柄还没有绑定过。
        if let Some(&ready) = self.pipelines[index].get() {
            drop(fast_link_slot);
            unsafe { self.vulkan_device.destroy_pipeline(handle, None) };
            return ready;
        }
        assert!(fast_link_slot.is_none(), "Fast Link already registered");
        *fast_link_slot = Some(FastLink {
            handle,
            last_used_frame_index: frame_index,
        });
        self.fast_link_count.fetch_add(1, Ordering::Relaxed);
        drop(fast_link_slot);
        let _ = self.priority_tx.as_ref().expect("Fast Link requires GPL").send(key);
        handle
    }
    //释放帧槽的 Fast Link
    fn release_frame(&self, frame_index: usize) {
        if !self.render_features.contains(RenderFeatures::GraphicsPipelineLibrary)
            || self.fast_link_count.load(Ordering::Relaxed) == 0
        {
            return;
        }
        // 帧槽的 Fence 已完成。只回收最终管线已就绪且最后一次使用属于该帧槽的 Fast Link。
        for (slot, fast_link_slot) in self.pipelines.iter().zip(&self.fast_links) {
            if slot.get().is_none() {
                continue;
            }
            let link = fast_link_slot
                .lock()
                .unwrap() //这里解包的是mutexguard不是option
                .take_if(|link| link.last_used_frame_index == frame_index);
            if let Some(link) = link {
                unsafe { self.vulkan_device.destroy_pipeline(link.handle, None) };
                if self.fast_link_count.fetch_sub(1, Ordering::Relaxed) == 1 {
                    break;
                }
            }
        }
    }

    fn get_or_create_final_pipeline(&self, key: PipelineKey) -> vk::Pipeline {
        let index = usize::from(key);
        // get_or_init保证只执行一次(其他会阻塞)
        *self.pipelines[index].get_or_init(|| {
            self.occupied_slot_count.fetch_add(1, Ordering::Relaxed);
            self.compile_pipeline(key)
        })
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

    // ash只能获取数据不能获取大小,vulkan原始api传入null会返回大小少一次堆分配
    fn cache_size(device: &ash::Device, cache: vk::PipelineCache) -> usize {
        let mut size = 0;
        unsafe {
            (device.fp_v1_0().get_pipeline_cache_data)(device.handle(), cache, &mut size, std::ptr::null_mut())
                .result()
                .expect("Failed to query pipeline cache size");
        }
        size
    }

    /// 阻塞等待写锁；调用方必须是阻塞线程
    fn flush_cache(&self) {
        let last_cache_size = self.last_cache_size.load(Ordering::Relaxed);
        let cache_data = {
            //这里的写锁是为了和创建管线时的读锁互斥,vulkan不保证创建管线和获取缓存数据之间的同步
            #[allow(clippy::readonly_write_lock)]
            let cache = self.pipeline_cache.write().unwrap();
            if Self::cache_size(&self.vulkan_device, *cache) <= last_cache_size {
                return;
            }
            unsafe { self.vulkan_device.get_pipeline_cache_data(*cache) }.expect("Failed to get pipeline cache data")
        };

        // 驱动可能重新组织缓存，仍按实际导出的字节数判断是否写盘。
        if cache_data.len() <= last_cache_size {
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

        self.last_cache_size.store(cache_data.len(), Ordering::Relaxed);
    }

    fn all_pipeline_keys() -> impl Iterator<Item = PipelineKey> {
        ColorFormatsId::iter().map(PipelineKey::main)
    }

    /// 调用前必须等待 GPU 空闲和所有编译任务退出。
    fn destroy(&mut self) {
        for (fast_link_slot, slot) in self.fast_links.iter_mut().zip(&mut self.pipelines) {
            if let Some(link) = fast_link_slot.get_mut().unwrap().take() {
                unsafe { self.vulkan_device.destroy_pipeline(link.handle, None) };
            }
            if let Some(pipeline) = slot.take() {
                unsafe { self.vulkan_device.destroy_pipeline(pipeline, None) };
            }
        }
        self.pipeline_layouts_manager.destroy();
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
}

impl PipelineBackend {
    pub(super) fn new(vulkan_device: Arc<ash::Device>, render_features: RenderFeatures) -> Self {
        let (priority_tx, priority_rx) = render_features
            .contains(RenderFeatures::GraphicsPipelineLibrary)
            .then(mpsc::unbounded_channel)
            .unzip();
        let store = Arc::new(PipelineStore::new(vulkan_device, render_features, priority_tx));
        let dispatcher = tokio::spawn(run_prewarm_dispatcher(Arc::clone(&store), priority_rx));
        Self { store, dispatcher }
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
        let pipeline = self.store.get_or_create_pipeline(pipeline_key, frame_index);
        unsafe {
            self.store
                .vulkan_device
                .cmd_bind_pipeline(command_buffer, vk::PipelineBindPoint::GRAPHICS, pipeline);
        }
    }

    fn release_frame(&mut self, frame_index: usize) {
        self.store.release_frame(frame_index);
    }

    fn request_shutdown(&self) {
        self.store.shutting_down.store(true, Ordering::Release);
    }

    fn destroy(&mut self) {
        // 渲染线程已进入共享的 Runtime，等待在飞编译和缓存落盘完成。
        tokio::runtime::Handle::current()
            .block_on(&mut self.dispatcher)
            .expect("Pipeline prewarming failed");

        Arc::get_mut(&mut self.store)
            .expect("Pipeline store is still shared after prewarming")
            .destroy();
    }
}

struct ShaderObjectBackend {}
