use super::super::compilation::{CompilationBackend, StageRunner};
use super::creation::LibraryKey;
use super::{GraphicsStateKey, PipelineStore};
use std::sync::atomic::Ordering;

#[derive(Clone, Copy)]
pub enum PipelineStage {
    Libraries { unused_attachments: bool },
    Pipelines { unused_attachments: bool },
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
        let unused_attachments = self.unused_attachments;
        let libraries = self.libraries.as_ref().map(|_| {
            let count = if unused_attachments {
                LibraryKey::COUNT_WITH_UNUSED_ATTACHMENTS
            } else {
                LibraryKey::COUNT
            };
            (PipelineStage::Libraries { unused_attachments }, count)
        });
        let pipelines = (!self.fast_linking).then_some((PipelineStage::Pipelines { unused_attachments }, self.pipelines.len()));
        libraries.into_iter().chain(pipelines)
    }

    async fn run_stage(stage: Self::Stage, runner: &mut StageRunner<Self>) {
        match stage {
            PipelineStage::Libraries { unused_attachments } => {
                let compile = |store: &Self, key| {
                    store.libraries.as_ref().unwrap().get_or_create(store, key);
                };
                if unused_attachments {
                    runner.run(LibraryKey::all_with_unused_attachments(), compile).await;
                } else {
                    runner.run(LibraryKey::all(), compile).await;
                }
            }
            PipelineStage::Pipelines { unused_attachments } => {
                let compile = |store: &Self, key| {
                    store.get_or_create_pipeline(key);
                };
                if unused_attachments {
                    runner.run(GraphicsStateKey::all_with_unused_attachments(), compile).await;
                } else {
                    runner.run(GraphicsStateKey::all(), compile).await;
                }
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
