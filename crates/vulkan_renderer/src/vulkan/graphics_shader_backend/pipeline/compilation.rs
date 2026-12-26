use super::super::compilation::{CompilationBackend, StageRunner};
use super::creation::LibraryKey;
use super::{ColorFormatsId, FragmentOutputId, GraphicsStateKey, PipelineStore};
use communication::graphics::{PostProcessStateId, SceneStateId};
use std::sync::atomic::Ordering;
use strum::{EnumCount, IntoEnumIterator, VariantArray};

// scRGB 直接绘制，每种 SDR 格式各有场景和输出两组输出映射。
impl FragmentOutputId {
    pub(super) const COUNT: usize = 1 + 2 * (ColorFormatsId::COUNT - 1);

    pub(super) fn all() -> impl Iterator<Item = Self> {
        std::iter::once(Self::HdrScene).chain(
            ColorFormatsId::iter()
                .skip(1)
                .flat_map(|f| [Self::SdrScene(f), Self::SdrPostProcess(f)]),
        )
    }

    pub(super) fn index(self) -> usize {
        match self {
            Self::HdrScene => 0,
            Self::SdrPostProcess(f) => f as usize,
            Self::SdrScene(f) => ColorFormatsId::COUNT - 1 + f as usize,
        }
    }
}

struct PostProcessSlots {
    indices: [[usize; PostProcessStateId::COUNT]; ColorFormatsId::COUNT],
    count: usize,
}

impl GraphicsStateKey {
    const SCENE_PIPELINE_COUNT: usize = SceneStateId::COUNT * ColorFormatsId::COUNT;

    // 场景管线按格式和材质直接索引，后处理仅为支持的格式组合分配槽位。
    const POST_PROCESS_SLOTS: PostProcessSlots = {
        let mut indices = [[usize::MAX; PostProcessStateId::COUNT]; ColorFormatsId::COUNT];
        let mut count = 0;
        let mut format = 0;
        while format < ColorFormatsId::COUNT {
            let mut post_process = 0;
            while post_process < PostProcessStateId::COUNT {
                let key = Self::PostProcess(PostProcessStateId::VARIANTS[post_process], ColorFormatsId::VARIANTS[format]);
                if key.fragment_output().is_some() {
                    indices[format][post_process] = Self::SCENE_PIPELINE_COUNT + count;
                    count += 1;
                }
                post_process += 1;
            }
            format += 1;
        }
        PostProcessSlots { indices, count }
    };

    pub(super) const COUNT: usize = Self::SCENE_PIPELINE_COUNT + Self::POST_PROCESS_SLOTS.count;

    fn all() -> impl Iterator<Item = Self> {
        ColorFormatsId::iter().flat_map(|format| {
            let scenes = SceneStateId::iter().map(move |scene| Self::Scene(scene, format));
            let post_processes = PostProcessStateId::iter()
                .map(move |post_process| Self::PostProcess(post_process, format))
                .filter(|key| key.fragment_output().is_some());
            scenes.chain(post_processes)
        })
    }
}

impl From<GraphicsStateKey> for usize {
    fn from(key: GraphicsStateKey) -> usize {
        match key {
            GraphicsStateKey::Scene(scene, format) => format as usize * SceneStateId::COUNT + scene as usize,
            GraphicsStateKey::PostProcess(post_process, format) => {
                let index = GraphicsStateKey::POST_PROCESS_SLOTS.indices[format as usize][post_process as usize];
                assert_ne!(index, usize::MAX, "Unsupported post-process and color format combination");
                index
            }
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
                let keys = GraphicsStateKey::all();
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
