use super::super::compilation::{CompilationPlan, CompilationStage};
use super::{FragmentShader, PipelineDescriptorSetId, ShaderStore, VertexShader};
use std::{ffi::CStr, sync::Arc};
use strum::IntoEnumIterator;

#[derive(Clone, Copy)]
pub(super) enum ShaderEntry {
    Vertex(VertexShader),
    Fragment(FragmentShader),
}

impl ShaderEntry {
    pub(super) fn stages(self) -> (ash::vk::ShaderStageFlags, ash::vk::ShaderStageFlags) {
        use ash::vk::ShaderStageFlags as Stage;
        match self {
            Self::Vertex(_) => (Stage::VERTEX, Stage::FRAGMENT),
            Self::Fragment(_) => (Stage::FRAGMENT, Stage::empty()),
        }
    }

    pub(super) fn name(self) -> &'static CStr {
        match self {
            Self::Vertex(v) => v.entry_point(),
            Self::Fragment(f) => f.entry_point(),
        }
    }
}

fn initial_shader_entries() -> Box<[(ShaderEntry, PipelineDescriptorSetId)]> {
    VertexShader::iter()
        .map(ShaderEntry::Vertex)
        .chain(FragmentShader::iter().map(ShaderEntry::Fragment))
        .flat_map(|shader_entry| PipelineDescriptorSetId::iter().map(move |layout| (shader_entry, layout)))
        .collect()
}

impl ShaderStore {
    pub fn create_plan(self: &Arc<Self>) -> CompilationPlan {
        let shader_entries = initial_shader_entries();
        let cache = self.cache.callbacks();
        let store = Arc::clone(self);
        CompilationPlan {
            stages: vec![CompilationStage {
                count: shader_entries.len(),
                compile: Arc::new(move |i| {
                    let (shader_entry, layout) = shader_entries[i];
                    store.get_or_create_shader(shader_entry, layout);
                }),
            }],
            cache: Some(cache),
        }
    }
}
