use super::{buffer::RawBuffer, context::DeviceContext};
use ash::vk;
use std::{cell::RefCell, rc::Rc, sync::Arc};

const INITIAL_BYTES: u64 = 1 << 20;

pub(super) struct StagingRing {
    buffer: Rc<RefCell<RawBuffer>>,
    cursor: RingCursor,
}

// 扩容后，旧 Buffer 由在途批次持有到 Fence 完成。
pub(super) struct StagingCheckpoint {
    buffer: Rc<RefCell<RawBuffer>>,
    end: u64,
}

impl StagingRing {
    pub(super) fn new(device: &Arc<DeviceContext>) -> Result<Self, vk::Result> {
        Ok(Self {
            buffer: Rc::new(RefCell::new(RawBuffer::staging(device, INITIAL_BYTES)?)),
            cursor: RingCursor::new(INITIAL_BYTES),
        })
    }

    pub(super) fn try_reserve(&mut self, size: u64) -> Option<u64> {
        self.cursor.try_reserve(size)
    }

    pub(super) fn grow(&mut self, device: &Arc<DeviceContext>, requested: u64) -> Result<(), vk::Result> {
        let old_bytes = self.cursor.capacity;
        let mut new_bytes = old_bytes;
        loop {
            new_bytes = new_bytes.checked_mul(2).ok_or(vk::Result::ERROR_OUT_OF_HOST_MEMORY)?;
            if new_bytes >= requested {
                break;
            }
        }
        self.buffer = Rc::new(RefCell::new(RawBuffer::staging(device, new_bytes)?));
        self.cursor = RingCursor::new(new_bytes);
        tracing::info!(requested_bytes = requested, old_bytes, new_bytes, "Staging ring expanded");
        Ok(())
    }

    pub(super) fn checkpoint(&self) -> StagingCheckpoint {
        StagingCheckpoint {
            buffer: Rc::clone(&self.buffer),
            end: self.cursor.head,
        }
    }

    pub(super) fn reclaim(&mut self, checkpoint: StagingCheckpoint) {
        if Rc::ptr_eq(&self.buffer, &checkpoint.buffer) {
            self.cursor.reclaim(checkpoint.end);
        }
    }

    pub(super) fn handle(&self) -> vk::Buffer {
        self.buffer.borrow().handle()
    }

    pub(super) fn write(&mut self, offset: u64, bytes: &[u8]) -> Result<(), vk::Result> {
        self.buffer.borrow_mut().write(offset, bytes)
    }
}

struct RingCursor {
    capacity: u64,
    head: u64,
    tail: u64,
}

impl RingCursor {
    fn new(capacity: u64) -> Self {
        Self {
            capacity,
            head: 0,
            tail: 0,
        }
    }

    fn try_reserve(&mut self, size: u64) -> Option<u64> {
        if size == 0 || size > self.capacity {
            return None;
        }
        // 回绕跳过的尾部空间也要等该批次完成后才能复用。
        let remaining = self.capacity - self.head % self.capacity;
        let padding = if size > remaining { remaining } else { 0 };
        let start = self.head.checked_add(padding)?;
        let end = start.checked_add(size)?;
        if end - self.tail > self.capacity {
            return None;
        }
        self.head = end;
        Some(start % self.capacity)
    }

    fn reclaim(&mut self, end: u64) {
        debug_assert!((self.tail..=self.head).contains(&end));
        self.tail = end;
        if self.tail == self.head {
            self.head = 0;
            self.tail = 0;
        }
    }
}
