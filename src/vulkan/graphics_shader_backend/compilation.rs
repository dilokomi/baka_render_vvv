use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};
use tokio::sync::mpsc;
use tokio::task::{self, JoinSet};

pub(super) type CompileFn = Arc<dyn Fn(usize) + Send + Sync>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StageProgress {
    pub completed: usize,
    pub total: usize,
}

/// 阶段内并行执行 0..count，所有任务返回后才能进入下一阶段。
pub(super) struct CompilationStage {
    pub count: usize,
    pub compile: CompileFn,
}

pub(super) struct CacheCallbacks {
    // 只有调度任务调用此判断，允许闭包直接记录上一次保存时的计数。
    pub should_flush: Box<dyn FnMut() -> bool + Send>,
    pub flush: Arc<dyn Fn() + Send + Sync>,
}

pub(super) struct CompilationPlan {
    pub initial_stages: Vec<CompilationStage>,
    pub optimize: Option<CompileFn>,
    pub cache: Option<CacheCallbacks>,
}

struct StageCounter {
    total: usize,
    completed: AtomicUsize,
}

#[derive(Default)]
struct CompilationState {
    stages: Box<[StageCounter]>,
    initial_complete: AtomicBool,
    shutting_down: AtomicBool,
}

impl CompilationState {
    fn new(stages: &[CompilationStage]) -> Self {
        let stages = stages
            .iter()
            .map(|stage| StageCounter {
                total: stage.count,
                completed: AtomicUsize::new(0),
            })
            .collect();
        Self {
            stages,
            ..Self::default()
        }
    }

    fn snapshot(&self) -> Vec<StageProgress> {
        // 逆序读取避免跨阶段时看到前一阶段尚未完成，返回时恢复编译计划顺序。
        let mut progress = Vec::with_capacity(self.stages.len());
        for stage in self.stages.iter().rev() {
            progress.push(StageProgress {
                completed: stage.completed.load(Ordering::Acquire),
                total: stage.total,
            });
        }
        progress.reverse();
        progress
    }

    fn tracked_compile(self: &Arc<Self>, stage: usize, compile: CompileFn) -> CompileFn {
        let state = Arc::clone(self);
        Arc::new(move |index| {
            compile(index);
            // 任务可能乱序返回。只统计完成的初始化任务，排队和运行时优化均不计入。
            state.stages[stage].completed.fetch_add(1, Ordering::Release);
        })
    }
}

pub(super) struct CompilationDispatcher {
    state: Arc<CompilationState>,
    optimization_tx: Option<mpsc::UnboundedSender<usize>>,
    handle: task::JoinHandle<()>,
}

impl CompilationDispatcher {
    pub(super) fn new(plan: CompilationPlan) -> Self {
        let state = Arc::new(CompilationState::new(&plan.initial_stages));
        let (optimization_tx, rx) = plan.optimize.is_some().then(mpsc::unbounded_channel).unzip();
        let handle = tokio::spawn(run_dispatcher(plan, rx, Arc::clone(&state)));
        Self {
            state,
            optimization_tx,
            handle,
        }
    }

    pub(super) fn submit(&self, index: usize) {
        self.optimization_tx
            .as_ref()
            .expect("Optimization is disabled")
            .send(index)
            .expect("Compilation dispatcher stopped");
    }

    pub(super) fn initial_compilation_complete(&self) -> bool {
        self.state.initial_complete.load(Ordering::Acquire)
    }

    pub(super) fn initial_compilation_progress(&self) -> Vec<StageProgress> {
        self.state.snapshot()
    }

    pub(super) fn request_shutdown(&mut self) {
        self.state.shutting_down.store(true, Ordering::Release);
        // 释放唯一发送端，唤醒常驻后台任务的 recv()。
        drop(self.optimization_tx.take());
    }
}

impl Drop for CompilationDispatcher {
    fn drop(&mut self) {
        self.request_shutdown();
        // 渲染线程已进入共享 Runtime，等待在飞编译和缓存落盘完成。
        tokio::runtime::Handle::current()
            .block_on(&mut self.handle)
            .expect("Background compilation failed");
    }
}

async fn run_dispatcher(plan: CompilationPlan, rx: Option<mpsc::UnboundedReceiver<usize>>, state: Arc<CompilationState>) {
    let CompilationPlan {
        initial_stages,
        optimize,
        mut cache,
    } = plan;
    let started = std::time::Instant::now();
    let cores = std::thread::available_parallelism().map_or(4, usize::from);
    let concurrency = cores.max(2) - 1;
    let mut tasks = JoinSet::new();
    // 初始编译阶段
    //不支持快速输出的方式前台需要的会当场阻塞编译,所以这里不需要optimization队列
    'initial: for (stage_index, stage) in initial_stages.into_iter().enumerate() {
        let compile = state.tracked_compile(stage_index, stage.compile);
        for index in 0..stage.count {
            wait_for_slot(&mut tasks, concurrency).await;
            if state.shutting_down.load(Ordering::Acquire) {
                break 'initial;
            }
            schedule(&mut tasks, &compile, index, &mut cache).await;
        }
        finish_tasks(&mut tasks).await;
    }

    if !state.shutting_down.load(Ordering::Acquire) {
        state.initial_complete.store(true, Ordering::Release);
        tracing::info!(elapsed = ?started.elapsed(), "Initial compilation complete");

        // 只有注册了按需优化的后端才常驻后台，关机时发送端关闭，唤醒 recv。
        if let (Some(mut rx), Some(optimize)) = (rx, optimize) {
            while let Some(index) = rx.recv().await {
                wait_for_slot(&mut tasks, concurrency).await;
                if state.shutting_down.load(Ordering::Acquire) {
                    break;
                }
                schedule(&mut tasks, &optimize, index, &mut cache).await;
            }
        }
    }

    finish_tasks(&mut tasks).await;
    if let Some(cache) = cache {
        flush_cache(cache.flush).await;
    }
}

async fn schedule(tasks: &mut JoinSet<()>, compile: &CompileFn, index: usize, cache: &mut Option<CacheCallbacks>) {
    let compile = Arc::clone(compile);
    tasks.spawn_blocking(move || compile(index));
    if let Some(cache) = cache
        && (cache.should_flush)()
    {
        flush_cache(Arc::clone(&cache.flush)).await;
    }
}

async fn flush_cache(flush: Arc<dyn Fn() + Send + Sync>) {
    task::spawn_blocking(move || flush()).await.expect("Cache flush failed");
}

async fn wait_for_slot(tasks: &mut JoinSet<()>, concurrency: usize) {
    if tasks.len() >= concurrency {
        tasks.join_next().await.unwrap().expect("Background compilation failed");
    }
}

async fn finish_tasks(tasks: &mut JoinSet<()>) {
    while let Some(result) = tasks.join_next().await {
        result.expect("Background compilation failed");
    }
}
