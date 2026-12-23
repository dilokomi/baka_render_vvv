use super::super::compilation::{CompilationBackend, StageRunner};
use super::creation::LibraryKey;
use super::{ColorFormatsId, GraphicsStateKey, PipelineStore};
use crate::communication::graphics::GraphicsStateId;
use std::sync::atomic::Ordering;
use strum::{EnumCount, VariantArray};

impl GraphicsStateKey {
    // 每种材质只编译 FP16 管线，其后是四种 SDR 附件格式的输出管线。
    pub(super) const COUNT: usize = GraphicsStateId::SCENE_COUNT + ColorFormatsId::COUNT - 1;

    fn from_index(index: usize) -> Self {
        if let Some(&(state, _)) = GraphicsStateId::SCENES.get(index) {
            return Self::scene(state);
        }
        Self::output(ColorFormatsId::VARIANTS[index - GraphicsStateId::SCENE_COUNT + 1]).unwrap()
    }
}

impl From<GraphicsStateKey> for usize {
    fn from(key: GraphicsStateKey) -> usize {
        match key.state.layout() {
            Some(_) => key.state.scene_index(),
            None => GraphicsStateId::SCENE_COUNT + key.color_formats as usize - 1,
        }
    }
}

#[derive(Clone, Copy)]
pub enum PipelineStage {
    Libraries,
    Pipelines,
}

pub struct FlushPolicy {
    interval: usize,
    last_flush: usize,
}

impl Default for FlushPolicy {
    fn default() -> Self {
        Self {
            interval: std::thread::available_parallelism().map_or(4, usize::from) * 8,
            last_flush: 0,
        }
    }
}

impl CompilationBackend for PipelineStore {
    type Stage = PipelineStage;
    type FlushPolicy = FlushPolicy;

    fn stages(&self) -> impl Iterator<Item = (Self::Stage, usize)> + Clone + Send + 'static {
        let libraries = self
            .libraries
            .as_ref()
            .map(|_| (PipelineStage::Libraries, LibraryKey::all().count()));
        // 只有在不支持 fast link 时才需要预热完整的管线.
        let pipelines = (!self.fast_linking).then_some((PipelineStage::Pipelines, GraphicsStateKey::COUNT));
        libraries.into_iter().chain(pipelines)
    }

    async fn run_stage(stage: Self::Stage, runner: &mut StageRunner<Self>) {
        match stage {
            PipelineStage::Libraries => {
                runner
                    .run(LibraryKey::all(), |store, key| {
                        store.libraries.as_ref().unwrap().get_or_create(store, key);
                    })
                    .await;
            }
            PipelineStage::Pipelines => {
                // 每个槽位对应一种完整的状态组合,包括当前渲染路径未使用的组合.
                let keys = (0..GraphicsStateKey::COUNT).map(GraphicsStateKey::from_index);
                runner
                    .run(keys, |store, key| {
                        store.get_or_create_pipeline(key);
                    })
                    .await;
            }
        }
    }

    fn should_flush(&self, policy: &mut FlushPolicy) -> bool {
        let occupied = self.occupied_slot_count.load(Ordering::Relaxed);
        if occupied - policy.last_flush < policy.interval {
            return false;
        }
        policy.last_flush = occupied;
        true
    }

    fn flush(&self) {
        self.pipeline_cache.flush();
    }
}
