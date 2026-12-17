use super::super::compilation::{CompilationPlan, CompilationStage};
use super::{FragmentShader, PipelineDescriptorSetId, SHADER_SPV, ShaderStore, VertexShader};
use std::{ffi::CStr, sync::Arc};
use strum::IntoEnumIterator;

#[derive(Clone, Copy)]
pub(super) enum Entry {
    Vertex(VertexShader),
    Fragment(FragmentShader),
}

impl Entry {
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

fn initial_entries() -> Box<[(Entry, PipelineDescriptorSetId)]> {
    VertexShader::iter()
        .map(Entry::Vertex)
        .chain(FragmentShader::iter().map(Entry::Fragment))
        .flat_map(|entry| PipelineDescriptorSetId::iter().map(move |layout| (entry, layout)))
        .collect()
}

pub(super) fn create_plan(store: &Arc<ShaderStore>) -> CompilationPlan {
    let entries = initial_entries();
    let store = Arc::clone(store);
    // 对齐后的 SPIR-V 只由初始化任务持有，全部完成后随闭包释放。
    let spirv = ash::util::read_spv(&mut std::io::Cursor::new(SHADER_SPV)).expect("Invalid SPIR-V");
    CompilationPlan {
        initial_stages: vec![CompilationStage {
            count: entries.len(),
            compile: Arc::new(move |i| {
                let (entry, layout) = entries[i];
                store.create_shader(entry, layout, &spirv);
            }),
        }],
        optimize: None,
        cache: None,
    }
}
