use super::{PipelineDescriptorSetId, ShaderStore, binary::ShaderBinary, compilation::ShaderEntry};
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
            let spirv = info
                .code_type(vk::ShaderCodeTypeEXT::SPIRV)
                .code(bytemuck::cast_slice(&self.spirv));
            let shader = unsafe { self.loader.create_shaders(&[spirv], None) }
                .unwrap_or_else(|(_, err)| panic!("Failed to create {:?}: {err:?}", shader_entry.name()))[0];
            match unsafe { ShaderBinary::export(&self.loader, shader) } {
                Ok(binary) => self.cache.queue(key, binary),
                Err(error) => tracing::warn!(?error, "Failed to export shader binary"),
            }
            shader
        })
    }
}
