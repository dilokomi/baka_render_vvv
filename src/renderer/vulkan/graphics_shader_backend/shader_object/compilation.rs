use super::super::compilation::{CompilationBackend, StageRunner};
use super::{FragmentShader, PipelineDescriptorSetId, ShaderStore, VertexShader};
use std::ffi::CStr;
use strum::{EnumCount, IntoEnumIterator};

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

fn initial_shader_entries() -> impl Iterator<Item = (ShaderEntry, PipelineDescriptorSetId)> {
    VertexShader::iter()
        .map(ShaderEntry::Vertex)
        .chain(FragmentShader::iter().map(ShaderEntry::Fragment))
        .flat_map(|shader_entry| PipelineDescriptorSetId::iter().map(move |layout| (shader_entry, layout)))
}

impl CompilationBackend for ShaderStore {
    type Stage = ();
    type FlushPolicy = ();

    fn stages(&self) -> impl Iterator<Item = ((), usize)> + Clone + Send + 'static {
        let count = (VertexShader::COUNT + FragmentShader::COUNT) * PipelineDescriptorSetId::COUNT;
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
