use super::{PipelineDescriptorSetId, ShaderStore, compilation::ShaderEntry};
use ash::vk;

impl ShaderStore {
    pub(super) fn get_or_create_shader(&self, shader_entry: ShaderEntry, layout: PipelineDescriptorSetId) -> vk::ShaderEXT {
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
                    // Vulkan 要求 Binary 的地址按 16 字节对齐，codeSize 仍为原始长度。
                    let mut aligned = vec![0u128; bytes.len().div_ceil(16)];
                    let code = &mut bytemuck::cast_slice_mut(&mut aligned)[..bytes.len()];
                    code.copy_from_slice(bytes);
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
            let spirv = info
                .code_type(vk::ShaderCodeTypeEXT::SPIRV)
                .code(bytemuck::cast_slice(&self.spirv));
            let shader = unsafe { self.loader.create_shaders(&[spirv], None) }
                .unwrap_or_else(|(_, err)| panic!("Failed to create {:?}: {err:?}", shader_entry.name()))[0];
            //16 字节对齐约束的是内存起始地址，Binary 长度本身不要求是 16 的倍数, 所以没法按16字节对齐存
            match unsafe { self.loader.get_shader_binary_data(shader) } {
                Ok(bytes) => self.cache.queue(key, bytes),
                Err(error) => tracing::warn!(?error, "Failed to export shader binary"),
            }
            shader
        })
    }
}
