use super::super::compilation::CacheCallbacks;
use super::{FragmentShader, PipelineDescriptorSetId, SHADER_SPV, ShaderEntry, VertexShader};
use ash::vk::ShaderStageFlags;
use redb::{Database, ReadableDatabase, ReadableTable, TableDefinition};
use std::{
    collections::{BTreeMap, HashSet},
    hash::{DefaultHasher, Hash, Hasher},
    sync::{Arc, Mutex},
};
use strum::IntoEnumIterator;

//数据库不支持枚举只支持数字,所以要存枚举字符对应的数字,第二个数字是hash
type Mapping = BTreeMap<(&'static str, &'static str), (u32, u64)>;
type Key = (u32, u32, u32);
const MAPPING: TableDefinition<(&str, &str), (u32, u64)> = TableDefinition::new("enum_mapping");
const OBJECTS: TableDefinition<Key, &[u8]> = TableDefinition::new("shader_objects");

impl ShaderEntry {
    pub(super) fn cache_key(self, layout: PipelineDescriptorSetId) -> Key {
        let id = match self {
            Self::Vertex(v) => v as u32,
            Self::Fragment(f) => f as u32,
        };
        (self.stages().0.as_raw(), id, layout as u32)
    }
}
//把枚举对应的数字和hash存入数据库
fn current_mapping() -> Mapping {
    let mut hasher = DefaultHasher::new();
    SHADER_SPV.hash(&mut hasher);
    let spv_hash = hasher.finish();
    let mut mapping = Mapping::new();
    for shader_entry in VertexShader::iter()
        .map(ShaderEntry::Vertex)
        .chain(FragmentShader::iter().map(ShaderEntry::Fragment))
    {
        let (kind, name, id) = match shader_entry {
            ShaderEntry::Vertex(v) => (stringify!(VertexShader), v.into(), v as u32),
            ShaderEntry::Fragment(f) => (stringify!(FragmentShader), f.into(), f as u32),
        };
        mapping.insert((kind, name), (id, spv_hash));
    }
    for layout in PipelineDescriptorSetId::iter() {
        mapping.insert(
            (stringify!(PipelineDescriptorSetId), layout.into()),
            (layout as u32, layout.layout_hash()),
        );
    }
    mapping
}

pub(super) struct ShaderObjectCache {
    db: Database,
    pending: Mutex<BTreeMap<Key, Vec<u8>>>,
}

impl ShaderObjectCache {
    pub(super) fn open() -> Result<Self, redb::Error> {
        Self::new(Database::create("shader_object.cache")?, current_mapping())
    }

    fn new(db: Database, mapping: Mapping) -> Result<Self, redb::Error> {
        let cache = Self {
            db,
            pending: Mutex::default(),
        };
        cache.sync_mapping(mapping)?;
        Ok(cache)
    }

    fn sync_mapping(&self, current: Mapping) -> Result<(), redb::Error> {
        let txn = self.db.begin_write()?;
        {
            let mut mapping = txn.open_table(MAPPING)?;
            let mut objects = txn.open_table(OBJECTS)?;
            let mut invalid_shaders = HashSet::new();
            let mut invalid_layouts = HashSet::new();
            // 先按旧映射收集失效 ID，避免枚举换位时复用其他入口的 Binary。
            mapping.retain(|key, old| {
                if current.get(&key) == Some(&old) {
                    return true;
                }
                match key.0 {
                    stringify!(VertexShader) => {
                        invalid_shaders.insert((ShaderStageFlags::VERTEX.as_raw(), old.0));
                    }
                    stringify!(FragmentShader) => {
                        invalid_shaders.insert((ShaderStageFlags::FRAGMENT.as_raw(), old.0));
                    }
                    stringify!(PipelineDescriptorSetId) => {
                        invalid_layouts.insert(old.0);
                    }
                    _ => {}
                }
                false
            })?;
            //删除失效的 shader 和 layout 对应的 Binary
            if !invalid_shaders.is_empty() || !invalid_layouts.is_empty() {
                objects.retain(|(stage, shader, layout), _| {
                    !invalid_shaders.contains(&(stage, shader)) && !invalid_layouts.contains(&layout)
                })?;
            }
            //插入旧映射中缺失的条目
            for (key, value) in current {
                if mapping.get(key)?.is_none() {
                    mapping.insert(key, value)?;
                }
            }
        }
        txn.commit()?;
        Ok(())
    }

    pub(super) fn load(&self, key: Key) -> Result<Option<redb::AccessGuard<'static, &'static [u8]>>, redb::Error> {
        Ok(self.db.begin_read()?.open_table(OBJECTS)?.get(key)?)
    }

    pub(super) fn queue(&self, key: Key, binary: Vec<u8>) {
        self.pending.lock().unwrap().insert(key, binary);
    }

    pub(super) fn callbacks(self: &Arc<Self>) -> CacheCallbacks {
        let counter = Arc::clone(self);
        let writer = Arc::clone(self);
        CacheCallbacks {
            should_flush: Box::new(move || counter.pending.lock().unwrap().len() >= 32),
            flush: Arc::new(move || {
                if let Err(error) = writer.flush() {
                    tracing::warn!(%error, "Failed to flush shader object cache");
                }
            }),
        }
    }

    fn flush(&self) -> Result<(), redb::Error> {
        //拿走整张表并用空表替换,确保不重复写入
        let pending = std::mem::take(&mut *self.pending.lock().unwrap());
        if pending.is_empty() {
            return Ok(());
        }
        let txn = self.db.begin_write()?;
        {
            let mut table = txn.open_table(OBJECTS)?;
            for (key, binary) in pending {
                table.insert(key, binary.as_slice())?;
            }
        }
        txn.commit()?;
        Ok(())
    }
}
