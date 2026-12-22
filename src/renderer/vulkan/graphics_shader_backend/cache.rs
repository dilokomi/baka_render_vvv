use redb::Database;
use std::{io::ErrorKind, path::Path};

const CACHE_PATH: &str = "pipeline.cache";

/// 打开两个渲染后端共用的缓存数据库.缓存损坏或版本不兼容时重建数据库.
pub(super) fn open_cache() -> Result<Database, redb::Error> {
    open_cache_at(Path::new(CACHE_PATH))
}

fn open_cache_at(path: &Path) -> Result<Database, redb::Error> {
    let error = match Database::create(path) {
        Ok(db) => return Ok(db),
        Err(error) => redb::Error::from(error),
    };
    // 只重建无效缓存.文件占用,权限或其他 I/O 故障仍交给调用方处理.
    match &error {
        redb::Error::Corrupted(_) | redb::Error::UpgradeRequired(_) => {}
        redb::Error::Io(e) if matches!(e.kind(), ErrorKind::InvalidData | ErrorKind::UnexpectedEof) => {}
        _ => return Err(error),
    }
    tracing::warn!(%error, "Rebuilding invalid graphics cache");
    std::fs::remove_file(path)?;
    Ok(Database::create(path)?)
}
