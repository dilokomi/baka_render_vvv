use super::super::compilation::{CacheCallbacks, CompilationPlan, CompilationStage};
use super::creation::LibraryKey;
use super::{
    ColorFormatsId, FragmentShader, GraphicsStateKey, PipelineDescriptorSetId, PipelineStore, VertexInputId, VertexShader,
};
use std::sync::{Arc, atomic::Ordering};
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

impl PipelineStore {
    pub fn create_plan(self: &Arc<Self>) -> CompilationPlan {
        let mut stages = Vec::new();
        if self.libraries.is_some() {
            stages.push(library_stage(Arc::clone(self)));
        }
        //只有在不支持fast link的时候才需要预热完整的管线
        if !self.fast_linking {
            stages.push(pipeline_stage(Arc::clone(self)));
        }
        CompilationPlan {
            stages,
            cache: Some(cache_callbacks(self)),
        }
    }
}

// 管线库预热使用临时的连续索引,阶段结束时随闭包释放键表.
fn library_stage(store: Arc<PipelineStore>) -> CompilationStage {
    let keys: Box<[_]> = LibraryKey::all().collect();
    CompilationStage {
        count: keys.len(),
        compile: Arc::new(move |i| {
            store.libraries.as_ref().unwrap().get_or_create(&store, keys[i]);
        }),
    }
}

fn pipeline_stage(store: Arc<PipelineStore>) -> CompilationStage {
    // 每个槽位对应一种完整的状态组合,包括当前渲染路径未使用的组合.
    CompilationStage {
        count: GraphicsStateKey::COUNT,
        compile: Arc::new(move |index| {
            store.get_or_create_pipeline(GraphicsStateKey::from_index(index));
        }),
    }
}

fn cache_callbacks(store: &Arc<PipelineStore>) -> CacheCallbacks {
    let interval = std::thread::available_parallelism().map_or(4, usize::from) * 8;
    let mut last_flush = 0;
    let counter = Arc::clone(store);
    let writer = Arc::clone(store);
    CacheCallbacks {
        should_flush: Box::new(move || {
            let occupied = counter.occupied_slot_count.load(Ordering::Relaxed);
            if occupied - last_flush < interval {
                return false;
            }
            last_flush = occupied;
            true
        }),
        flush: Arc::new(move || writer.pipeline_cache.flush()),
    }
}

#[test]
fn pipeline_indices_round_trip() {
    for index in 0..GraphicsStateKey::COUNT {
        assert_eq!(usize::from(GraphicsStateKey::from_index(index)), index);
    }
}
