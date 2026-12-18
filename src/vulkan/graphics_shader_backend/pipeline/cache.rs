use super::super::cache::open_cache;
use super::DeviceContext;
use ash::vk;
use redb::{Database, ReadableDatabase, TableDefinition};
use std::{
    hash::{DefaultHasher, Hasher},
    sync::{
        Arc, RwLock,
        atomic::{AtomicU64, Ordering},
    },
};
use tracing::{error, warn};

const PIPELINE: TableDefinition<u64, &[u8]> = TableDefinition::new("pipeline");

pub(super) struct PipelineCache {
    vulkan_device: Arc<DeviceContext>,
    pub(super) handle: RwLock<vk::PipelineCache>,
    db: Database,
    last_cache_hash: AtomicU64,
}

impl PipelineCache {
    pub(super) fn open(vulkan_device: Arc<DeviceContext>) -> Self {
        let db = open_cache().expect("Failed to open pipeline cache database");
        let binary = load_pipeline(&db).expect("Failed to read pipeline cache");
        let (hash, initial_data) = binary.as_ref().map(|(hash, data)| (*hash, data.value())).unwrap_or_default();
        let last_cache_hash = AtomicU64::new(hash);
        let pipeline_cache = unsafe {
            match vulkan_device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default().initial_data(initial_data), None) {
                Ok(cache) => cache,
                Err(e) => {
                    warn!("Failed to create a pipeline cache with initial data: {}", e);
                    vulkan_device
                        .create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)
                        .expect("Failed to create a pipeline cache")
                }
            }
        };
        drop(binary);
        Self {
            vulkan_device,
            handle: RwLock::new(pipeline_cache),
            db,
            last_cache_hash,
        }
    }

    fn cache_hash(data: &[u8]) -> u64 {
        let mut hasher = DefaultHasher::new();
        hasher.write(data);
        hasher.finish()
    }

    pub(super) fn flush(&self) {
        let cache_data = {
            //这里的写锁是为了和创建管线时的读锁互斥,vulkan不保证创建管线和获取缓存数据之间的同步
            #[allow(clippy::readonly_write_lock)]
            let cache = self.handle.write().unwrap();
            unsafe { self.vulkan_device.get_pipeline_cache_data(*cache) }.expect("Failed to get pipeline cache data")
        };

        let hash = Self::cache_hash(&cache_data);
        if self.last_cache_hash.load(Ordering::Relaxed) == hash {
            return;
        }
        if let Err(e) = save_pipeline(&self.db, hash, &cache_data) {
            error!("Failed to flush the pipeline cache: {}", e);
            return;
        }

        self.last_cache_hash.store(hash, Ordering::Relaxed);
    }
}

impl Drop for PipelineCache {
    fn drop(&mut self) {
        // 预热任务结束后，运行时按需链接仍可能更新缓存。
        self.flush();
        unsafe {
            self.vulkan_device
                .destroy_pipeline_cache(*self.handle.get_mut().unwrap(), None)
        };
    }
}

type CachedBinary = (u64, redb::AccessGuard<'static, &'static [u8]>);

fn load_pipeline(db: &Database) -> Result<Option<CachedBinary>, redb::Error> {
    let txn = db.begin_read()?;
    let table = match txn.open_table(PIPELINE) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(None),
        Err(redb::TableError::TableTypeMismatch { .. }) => {
            drop(txn);
            let write = db.begin_write()?;
            write.delete_table(PIPELINE)?;
            write.commit()?;
            return Ok(None);
        }
        Err(error) => return Err(error.into()),
    };
    // 固定读取 Hash 最小的一条，校验失败时不再尝试后续记录。
    let Some((key, binary)) = table.range::<u64>(..)?.next().transpose()? else {
        return Ok(None);
    };
    let hash = key.value();
    if PipelineCache::cache_hash(binary.value()) != hash {
        warn!("Pipeline cache hash mismatch, starting with an empty cache");
        return Ok(None);
    }
    Ok(Some((hash, binary)))
}

fn save_pipeline(db: &Database, hash: u64, binary: &[u8]) -> Result<(), redb::Error> {
    let txn = db.begin_write()?;
    {
        let mut table = txn.open_table(PIPELINE)?;
        table.insert(hash, binary)?;
        //只保留刚刚插入的记录
        table.retain(|key, _| key == hash)?;
    }
    txn.commit()?;
    Ok(())
}
