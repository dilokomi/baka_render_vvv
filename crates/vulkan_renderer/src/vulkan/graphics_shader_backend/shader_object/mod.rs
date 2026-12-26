mod binary;
mod cache;

use super::{
    DeviceContext, FragmentOutputId, GraphicsStateKey, PipelineDescriptorSetId, PipelineLayoutsManager, VertexInputId,
    compilation::{CompilationBackend, StageRunner},
    spirv,
};
use ash::vk;
use binary::ShaderBinary;
use communication::graphics::{FragmentShader, VertexShader};
use redb::Database;
use std::ffi::CStr;
use std::sync::{Arc, OnceLock};
use strum::{EnumCount, IntoEnumIterator};

pub(super) struct ShaderStore {
    device: Arc<DeviceContext>,
    loader: ash::ext::shader_object::Device,
    layouts: Arc<PipelineLayoutsManager>,
    cache: cache::ShaderObjectCache,
    vertex_shaders: [[OnceLock<vk::ShaderEXT>; PipelineDescriptorSetId::COUNT]; VertexShader::COUNT],
    fragment_shaders: [[OnceLock<vk::ShaderEXT>; PipelineDescriptorSetId::COUNT]; FragmentShader::COUNT],
}

impl Drop for ShaderStore {
    fn drop(&mut self) {
        // 提前关机时只销毁已经创建的 Shader.
        for shader in self
            .vertex_shaders
            .iter()
            .chain(&self.fragment_shaders)
            .flatten()
            .filter_map(OnceLock::get)
        {
            unsafe { self.loader.destroy_shader(*shader, None) };
        }
    }
}

impl ShaderStore {
    pub(super) fn new(device: Arc<DeviceContext>, layouts: Arc<PipelineLayoutsManager>, db: Arc<Database>) -> Self {
        Self {
            loader: ash::ext::shader_object::Device::new(device.instance(), &device),
            layouts,
            cache: cache::ShaderObjectCache::new(db).expect("Failed to initialize shader object cache"),
            vertex_shaders: std::array::from_fn(|_| Default::default()),
            fragment_shaders: std::array::from_fn(|_| Default::default()),
            device,
        }
    }

    pub(super) fn bind(&self, cmd: vk::CommandBuffer, key: GraphicsStateKey) {
        let layout = PipelineDescriptorSetId::Graphics;
        let vertex = self.get_or_create_shader(ShaderEntry::Vertex(key.vertex()), layout);
        let fragment = self.get_or_create_shader(ShaderEntry::Fragment(key.fragment()), layout);
        unsafe {
            self.loader.cmd_bind_shaders(
                cmd,
                &[vk::ShaderStageFlags::VERTEX, vk::ShaderStageFlags::FRAGMENT],
                &[vertex, fragment],
            );
        }
        self.set_dynamic_state(cmd, key.input_id(), key.fragment_output_id());
    }

    fn get_or_create_shader(&self, shader_entry: ShaderEntry, layout: PipelineDescriptorSetId) -> vk::ShaderEXT {
        let slot = match shader_entry {
            ShaderEntry::Vertex(id) => &self.vertex_shaders[id as usize][layout as usize],
            ShaderEntry::Fragment(id) => &self.fragment_shaders[id as usize][layout as usize],
        };
        *slot.get_or_init(|| {
            let (stage, next) = shader_entry.stages();
            let info = vk::ShaderCreateInfoEXT::default()
                .stage(stage)
                .next_stage(next)
                .name(shader_entry.name())
                .set_layouts(self.layouts.descriptor_set_layouts(layout));
            let key = self.cache.key(shader_entry, layout);
            match self.cache.load(key) {
                Ok(Some(data)) => {
                    let bytes = data.value();
                    let aligned = ShaderBinary::copy_if_unaligned(bytes);
                    let code = aligned.as_ref().map_or(bytes, ShaderBinary::as_slice);
                    let binary = info.code_type(vk::ShaderCodeTypeEXT::BINARY).code(code);
                    match unsafe { self.loader.create_shaders(&[binary], None) } {
                        Ok(shaders) => return shaders[0],
                        Err((_, vk::Result::INCOMPATIBLE_SHADER_BINARY_EXT)) => {}
                        Err((_, err)) => panic!("Failed to create {:?}: {err:?}", shader_entry.name()),
                    }
                }
                Ok(None) => {}
                Err(error) => tracing::warn!(%error, "Failed to read shader object cache"),
            }
            let spirv = info.code_type(vk::ShaderCodeTypeEXT::SPIRV).code(spirv::bytes());
            let shader = unsafe { self.loader.create_shaders(&[spirv], None) }
                .unwrap_or_else(|(_, err)| panic!("Failed to create {:?}: {err:?}", shader_entry.name()))[0];
            match unsafe { ShaderBinary::export(&self.loader, shader) } {
                Ok(binary) => self.cache.queue(key, binary),
                Err(error) => tracing::warn!(?error, "Failed to export shader binary"),
            }
            shader
        })
    }

    /// 设置着色器对象专用的动态状态.viewport,scissor,拓扑,剔除和正面方向由渲染器统一设置.
    fn set_dynamic_state(&self, cmd: vk::CommandBuffer, input: VertexInputId, fragment_output_id: FragmentOutputId) {
        let loader = &self.loader;
        unsafe {
            let input = input.input();
            loader.cmd_set_vertex_input(cmd, &input.dynamic_bindings, &input.dynamic_attributes);
            loader.cmd_set_polygon_mode(cmd, vk::PolygonMode::FILL);
            loader.cmd_set_rasterization_samples(cmd, vk::SampleCountFlags::TYPE_1);
            loader.cmd_set_sample_mask(cmd, vk::SampleCountFlags::TYPE_1, &[u32::MAX]);
            loader.cmd_set_alpha_to_coverage_enable(cmd, false);
            self.device.cmd_set_depth_test_enable(cmd, false);
            self.device.cmd_set_depth_bias_enable(cmd, false);
            self.device.cmd_set_stencil_test_enable(cmd, false);

            let count = fragment_output_id.count();
            loader.cmd_set_color_blend_enable(cmd, 0, &[vk::FALSE; 2][..count]);
            loader.cmd_set_color_write_mask(cmd, 0, &[vk::ColorComponentFlags::RGBA; 2][..count]);
        }
    }
}

#[derive(Clone, Copy)]
enum ShaderEntry {
    Vertex(VertexShader),
    Fragment(FragmentShader),
}

impl ShaderEntry {
    fn stages(self) -> (ash::vk::ShaderStageFlags, ash::vk::ShaderStageFlags) {
        use ash::vk::ShaderStageFlags as Stage;
        match self {
            Self::Vertex(_) => (Stage::VERTEX, Stage::FRAGMENT),
            Self::Fragment(_) => (Stage::FRAGMENT, Stage::empty()),
        }
    }

    fn name(self) -> &'static CStr {
        match self {
            Self::Vertex(v) => v.entry_point(),
            Self::Fragment(f) => f.entry_point(),
        }
    }
}

fn initial_shader_entries() -> impl Iterator<Item = (ShaderEntry, PipelineDescriptorSetId)> {
    VertexShader::iter()
        .map(|v| (ShaderEntry::Vertex(v), PipelineDescriptorSetId::Graphics))
        .chain(FragmentShader::iter().map(|f| (ShaderEntry::Fragment(f), PipelineDescriptorSetId::Graphics)))
}

impl CompilationBackend for ShaderStore {
    type Stage = ();
    type FlushPolicy = ();

    fn stages(&self) -> impl Iterator<Item = ((), usize)> + Clone + Send + 'static {
        let count = initial_shader_entries().count();
        std::iter::once(((), count))
    }

    async fn run_stage(_: (), runner: &mut StageRunner<Self>) {
        runner
            .run(initial_shader_entries(), |store, (entry, layout)| {
                store.get_or_create_shader(entry, layout);
            })
            .await;
    }

    fn should_flush(&self, _: &mut ()) -> bool {
        self.cache.should_flush()
    }

    fn flush(&self) {
        if let Err(error) = self.cache.flush() {
            tracing::warn!(%error, "Failed to flush shader object cache");
        }
    }
}
