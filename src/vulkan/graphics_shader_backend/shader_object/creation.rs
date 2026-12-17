use super::{PipelineDescriptorSetId, ShaderStore, compilation::Entry};
use ash::vk;

impl ShaderStore {
    pub(super) fn get_or_create_shader(&self, entry: Entry, layout: PipelineDescriptorSetId) -> vk::ShaderEXT {
        let slot = match entry {
            Entry::Vertex(id) => &self.vertex_shaders[id as usize][layout as usize],
            Entry::Fragment(id) => &self.fragment_shaders[id as usize][layout as usize],
        };
        *slot.get_or_init(|| {
            let (stage, next) = entry.stages();
            let info = vk::ShaderCreateInfoEXT::default()
                .stage(stage)
                .next_stage(next)
                .name(entry.name())
                .set_layouts(self.layouts.descriptor_set_layouts(layout))
                .code_type(vk::ShaderCodeTypeEXT::SPIRV)
                .code(bytemuck::cast_slice(&self.spirv));
            unsafe { self.loader.create_shaders(&[info], None) }
                .unwrap_or_else(|(_, err)| panic!("Failed to create {:?}: {err:?}", entry.name()))[0]
        })
    }
}
