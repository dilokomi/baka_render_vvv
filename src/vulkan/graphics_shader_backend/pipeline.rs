use ash::vk;
use std::collections::HashMap;
use std::ffi::CString;
use std::fs;
use tokio::task;

use crate::vulkan::graphics_shader_backend::pipeline;
use crate::vulkan::graphics_shader_backend::pipeline_layouts_manager;

use super::super::Vertex;
use super::FragmentShader;
use super::GraphicsShaderBackend;
use super::PIPELINE_CACHE_PATH;
use super::PipelineDescriptorSetId;
use super::PipelineLayoutsManager;
use super::VertexShader;

#[derive(Clone, PartialEq, Eq, Hash)]

pub struct PipelineKey {
    pub vertex: VertexShader,
    pub fragment: FragmentShader,
    pub descriptor_set_layouts: PipelineDescriptorSetId,
    pub color_formats: Box<[vk::Format]>, //运行时长度的数组不能clone,所以要box
}
pub struct PipelineBackend {
    pipeline_cache: vk::PipelineCache,
    old_pipeline_cache_size: u64, //有效数据大小而不是文件大小,因为管线缓存文件可能会过时
    old_pipelines_size: usize,
    shader_module: vk::ShaderModule,
    pipeline_layouts_manager: PipelineLayoutsManager,
    pipelines: HashMap<PipelineKey, vk::Pipeline>, //这里不要使用多维数组,因为占用内存很大
}

impl PipelineBackend {
    pub fn new(vulkan_device: &ash::Device) -> Self {
        let pipeline_cache = unsafe {
            vulkan_device
                .create_pipeline_cache(
                    &vk::PipelineCacheCreateInfo::default().initial_data(&std::fs::read(PIPELINE_CACHE_PATH).unwrap_or_default()),
                    None,
                )
                .expect("Failed to create pipeline cache")
        };
        let old_pipeline_cache_size = unsafe { vulkan_device.get_pipeline_cache_data(pipeline_cache).unwrap() }.len() as u64;
        let old_pipelines_size = 0;
        let shader_module = unsafe {
            vulkan_device
                .create_shader_module(
                    &vk::ShaderModuleCreateInfo::default().code(bytemuck::cast_slice(
                        &std::fs::read("shaders/shader.spv").expect("Failed to read shader file"),
                    )),
                    None,
                )
                .unwrap()
        };
        let pipeline_layouts_manager = PipelineLayoutsManager::new(vulkan_device);
        PipelineBackend {
            pipeline_cache,
            old_pipeline_cache_size,
            old_pipelines_size,
            shader_module,
            pipeline_layouts_manager,
            pipelines: HashMap::new(),
        }
    }

    //管线尽量提前编译
    pub fn get_or_create_pipeline(&mut self, vulkan_device: &ash::Device, key: PipelineKey) -> vk::Pipeline {
        if let Some(pipeline) = self.pipelines.get(&key) {
            *pipeline
        } else {
            let pipeline = task::block_in_place(|| {
                tokio::runtime::Handle::current().block_on(Self::create_pipeline(
                    vulkan_device,
                    self.pipeline_cache,
                    self.shader_module,
                    self.pipeline_layouts_manager.get_pipeline_layout(key.descriptor_set_layouts),
                    &key,
                ))
            });
            self.pipelines.insert(key, pipeline);
            pipeline
        }
    }
    pub async fn create_pipeline(
        vulkan_device: &ash::Device,
        pipeline_cache: vk::PipelineCache,
        shader_module: vk::ShaderModule,
        pipeline_layout: vk::PipelineLayout,
        key: &PipelineKey,
    ) -> vk::Pipeline {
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
            // .primitive_restart_enable(false)
            ;
        // 不用eds3的话仍然需要传入一个空结构体
        let viewport_state_info = vk::PipelineViewportStateCreateInfo::default()
        // .viewport_count(1)
        // .scissor_count(1)
        ;
        let rasterizer_info = vk::PipelineRasterizationStateCreateInfo::default()
            .depth_clamp_enable(false)//如果启用，超出近平面和远平面的部分会被夹紧到近平面和远平面上，而不是被丢弃。
            .polygon_mode(vk::PolygonMode::FILL)//填充三角形,而不是只绘制边框或点
            .line_width(1.0)//其他长度的线宽需要feature

            ;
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
            // vk::DynamicState::VIEWPORT,
            vk::DynamicState::VIEWPORT_WITH_COUNT,
            // vk::DynamicState::SCISSOR,
            vk::DynamicState::SCISSOR_WITH_COUNT,
            vk::DynamicState::PRIMITIVE_TOPOLOGY,
            vk::DynamicState::PRIMITIVE_RESTART_ENABLE,
            vk::DynamicState::RASTERIZER_DISCARD_ENABLE,
            vk::DynamicState::CULL_MODE,
            vk::DynamicState::FRONT_FACE,
            // vk::DynamicState::DEPTH_BIAS_ENABLE,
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
        let pipeline = unsafe {
            vulkan_device
                .create_graphics_pipelines(pipeline_cache, &[pipeline_info], None)
                .expect("Failed to create graphics pipeline")
        }[0];
        pipeline
    }
    fn try_write_pipeline_cache(&mut self, vulkan_device: &ash::Device) {
        if self.pipelines.len() - self.old_pipelines_size > 16 {
            let cache_data = unsafe { vulkan_device.get_pipeline_cache_data(self.pipeline_cache).unwrap() };
            if (cache_data.len() as u64).abs_diff(self.old_pipeline_cache_size) > 4 * 1024 * 1024 {
                fs::write(PIPELINE_CACHE_PATH, &cache_data).expect("Failed to write pipeline cache");
                self.old_pipeline_cache_size = cache_data.len() as u64;
                self.old_pipelines_size = self.pipelines.len();
            }
        }
    }
}
impl<'a> GraphicsShaderBackend for PipelineBackend {
    fn get_descriptor_set_layouts(&self, id: PipelineDescriptorSetId) -> Box<[vk::DescriptorSetLayout]> {
        self.pipeline_layouts_manager.get_descriptor_set_layouts(id)
    }
    fn get_pipeline_layout(&self, id: PipelineDescriptorSetId) -> vk::PipelineLayout {
        self.pipeline_layouts_manager.get_pipeline_layout(id)
    }
    fn bind_shader(
        &mut self,
        vulkan_device: &ash::Device,
        command_buffer: vk::CommandBuffer,
        shader_key: Option<self::PipelineKey>,
    ) {
        if shader_key.is_none() {
            panic!("Shader key is required");
        }
        let shader_key = shader_key.unwrap();
        unsafe {
            vulkan_device.cmd_bind_pipeline(
                command_buffer,
                vk::PipelineBindPoint::GRAPHICS,
                self.get_or_create_pipeline(vulkan_device, shader_key),
            )
        };
    }
    fn destroy(&mut self, vulkan_device: &ash::Device) {
        unsafe {
            //先销毁管线,再销毁它们引用的pipeline layout
            for (_, pipeline) in self.pipelines.drain() {
                vulkan_device.destroy_pipeline(pipeline, None);
            }
            self.pipeline_layouts_manager.destroy(vulkan_device);
            vulkan_device.destroy_shader_module(self.shader_module, None);
            vulkan_device.destroy_pipeline_cache(self.pipeline_cache, None);
        }
    }
}
struct ShaderObjectBackend {}
