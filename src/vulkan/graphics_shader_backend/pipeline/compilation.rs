use super::super::compilation::{CacheCallbacks, CompilationPlan, CompilationStage, CompileFn};
use super::creation::LibraryKey;
use super::{
    ColorFormatsId, FragmentShader, GraphicsStateKey, PipelineDescriptorSetId, PipelineStore, RenderFeatures, VertexInputId,
    VertexShader,
};
use std::sync::{Arc, atomic::Ordering};
use strum::{EnumCount, VariantArray};

impl GraphicsStateKey {
    /// 五个维度拍平后的槽位总数，维度顺序：[vertex_input][vertex][fragment][descriptor_set_layouts][color_formats]
    pub(super) const COUNT: usize = VertexInputId::COUNT
        * VertexShader::COUNT
        * FragmentShader::COUNT
        * PipelineDescriptorSetId::COUNT
        * ColorFormatsId::COUNT;

    // 与 From 的拍平顺序相反。各枚举的判别值必须从 0 开始连续递增。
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
    /// 拍平下标，顺序与 `GraphicsStateKey::COUNT` 一致；这是唯一的下标计算入口，避免手写维度顺序时写错
    fn from(key: GraphicsStateKey) -> usize {
        let index = key.vertex_input as usize * VertexShader::COUNT + key.vertex as usize;
        let index = index * FragmentShader::COUNT + key.fragment as usize;
        let index = index * PipelineDescriptorSetId::COUNT + key.descriptor_set_layouts as usize;
        index * ColorFormatsId::COUNT + key.color_formats as usize
    }
}

pub(super) fn create_plan(store: &Arc<PipelineStore>) -> CompilationPlan {
    let mut initial_stages = Vec::new();
    if store.libraries.is_some() {
        initial_stages.push(library_stage(Arc::clone(store)));
    }

    // Fast Linking 只预热库，随后常驻后台按渲染线程提交的槽位执行 LTO。
    let optimize: Option<CompileFn> = if store
        .render_features
        .contains(RenderFeatures::GraphicsPipelineLibraryFastLinking | RenderFeatures::PipelineCreationCacheControl)
    {
        let store = Arc::clone(store);
        Some(Arc::new(move |index| {
            store.get_or_create_final_pipeline(GraphicsStateKey::from_index(index));
        }))
    } else {
        initial_stages.push(pipeline_stage(Arc::clone(store)));
        None
    };
    CompilationPlan {
        initial_stages,
        optimize,
        cache: Some(cache_callbacks(store)),
    }
}

// 管线库预热使用临时的连续索引，阶段结束时随闭包释放键表。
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
    // 每个槽位对应一种完整的状态组合，包括当前渲染路径未使用的组合。
    CompilationStage {
        count: GraphicsStateKey::COUNT,
        compile: Arc::new(move |index| {
            store.get_or_create_final_pipeline(GraphicsStateKey::from_index(index));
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
