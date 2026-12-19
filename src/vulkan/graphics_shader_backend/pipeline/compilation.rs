use super::super::compilation::{CompilationBackend, StageRunner};
use super::creation::LibraryKey;
use super::{
    ColorFormatsId, FragmentShader, GraphicsStateKey, PipelineDescriptorSetId, PipelineStore, VertexInputId, VertexShader,
};
use std::sync::atomic::Ordering;
use strum::{EnumCount, VariantArray};

impl GraphicsStateKey {
    /// 五维图形状态展平后的槽位总数.维度从高位到低位依次为
    /// `vertex_input`,`vertex`,`fragment`,`descriptor_set_layouts` 和 `color_formats`.
    pub(super) const COUNT: usize = VertexInputId::COUNT
        * VertexShader::COUNT
        * FragmentShader::COUNT
        * PipelineDescriptorSetId::COUNT
        * ColorFormatsId::COUNT;

    /// 从槽位下标还原图形状态.各枚举的判别值须从 0 开始连续递增.
    fn from_index(mut index: usize) -> Self {
        assert!(index < Self::COUNT);
        let mut take = |count: usize| {
            let value = index % count;
            index /= count;
            value
        };
        let color_formats = ColorFormatsId::VARIANTS[take(ColorFormatsId::COUNT)];
        let descriptor_set_layouts = PipelineDescriptorSetId::VARIANTS[take(PipelineDescriptorSetId::COUNT)];
        let fragment = FragmentShader::VARIANTS[take(FragmentShader::COUNT)];
        let vertex = VertexShader::VARIANTS[take(VertexShader::COUNT)];
        let vertex_input = VertexInputId::VARIANTS[index];
        Self {
            vertex_input,
            vertex,
            fragment,
            descriptor_set_layouts,
            color_formats,
        }
    }
}

impl From<GraphicsStateKey> for usize {
    /// 按 [`GraphicsStateKey::COUNT`] 所列的维度顺序将图形状态转换为槽位下标.
    fn from(key: GraphicsStateKey) -> usize {
        let index = key.vertex_input as usize * VertexShader::COUNT + key.vertex as usize;
        let index = index * FragmentShader::COUNT + key.fragment as usize;
        let index = index * PipelineDescriptorSetId::COUNT + key.descriptor_set_layouts as usize;
        index * ColorFormatsId::COUNT + key.color_formats as usize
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

#[test]
fn pipeline_indices_round_trip() {
    for index in 0..GraphicsStateKey::COUNT {
        assert_eq!(usize::from(GraphicsStateKey::from_index(index)), index);
    }
}
