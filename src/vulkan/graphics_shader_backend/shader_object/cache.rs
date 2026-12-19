use super::super::{cache::open_cache, compilation::CacheCallbacks};
use super::binary::ShaderBinary;
use super::{PipelineDescriptorSetId, SHADER_SPV, ShaderEntry};
use redb::{Database, ReadableDatabase, TableDefinition, TableHandle};
use std::{
    collections::BTreeMap,
    hash::{DefaultHasher, Hash, Hasher},
    sync::{Arc, Mutex},
};
use strum::{EnumCount, VariantArray};

/// 缓存键: Vulkan 着色器类型,入口名,布局定义的 Hash
type Key = (u32, &'static str, u64);

pub(super) struct ShaderObjectCache {
    db: Database,
    table_name: String,
    layout_hashes: [u64; PipelineDescriptorSetId::COUNT],
    pending: Mutex<BTreeMap<Key, ShaderBinary>>,
}

impl ShaderObjectCache {
    pub(super) fn open() -> Result<Self, redb::Error> {
        Self::new(open_cache()?, SHADER_SPV)
    }

    fn new(db: Database, spirv: &[u8]) -> Result<Self, redb::Error> {
        let mut hasher = DefaultHasher::new();
        spirv.hash(&mut hasher);
        let cache = Self {
            db,
            table_name: format!("{:016x}", hasher.finish()),
            layout_hashes: std::array::from_fn(|i| PipelineDescriptorSetId::VARIANTS[i].layout_hash()),
            pending: Mutex::default(),
        };

        // 只清理以 16 位十六进制 Hash 命名的旧 SPIR-V 表。
        let txn = cache.db.begin_write()?;
        let tables: Vec<_> = txn.list_tables()?.collect();
        for table in tables {
            let name = table.name();
            if name != cache.table_name && name.len() == 16 && name.bytes().all(|b| b.is_ascii_hexdigit()) {
                txn.delete_table(table)?;
            }
        }
        txn.open_table(cache.table())?;
        txn.commit()?;
        Ok(cache)
    }

    fn table(&self) -> TableDefinition<'_, Key, &'static [u8]> {
        TableDefinition::new(&self.table_name)
    }

    pub(super) fn key(&self, shader_entry: ShaderEntry, layout: PipelineDescriptorSetId) -> Key {
        let name = match shader_entry {
            ShaderEntry::Vertex(v) => v.into(),
            ShaderEntry::Fragment(f) => f.into(),
        };
        (shader_entry.stages().0.as_raw(), name, self.layout_hashes[layout as usize])
    }

    pub(super) fn load(&self, key: Key) -> Result<Option<redb::AccessGuard<'static, &'static [u8]>>, redb::Error> {
        Ok(self.db.begin_read()?.open_table(self.table())?.get(key)?)
    }

    pub(super) fn queue(&self, key: Key, binary: ShaderBinary) {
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
            let mut table = txn.open_table(self.table())?;
            for (key, binary) in pending {
                table.insert(key, binary.as_slice())?;
            }
        }
        txn.commit()?;
        Ok(())
    }
}
