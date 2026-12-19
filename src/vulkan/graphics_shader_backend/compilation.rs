use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};
use tokio::task::{self, JoinSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StageProgress {
    pub completed: usize,
    pub total: usize,
}

pub(super) trait CompilationBackend: Send + Sync + Sized + 'static {
    type Stage: Send;
    type FlushPolicy: Default + Send;

    fn stages(&self) -> impl Iterator<Item = (Self::Stage, usize)> + Clone + Send + 'static;
    fn run_stage(stage: Self::Stage, runner: &mut StageRunner<Self>) -> impl Future<Output = ()> + Send;
    fn should_flush(&self, policy: &mut Self::FlushPolicy) -> bool;
    fn flush(&self);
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
    fn new<S>(stages: impl Iterator<Item = (S, usize)>) -> Self {
        let stages = stages
            .map(|(_, total)| StageCounter {
                total,
                completed: AtomicUsize::new(0),
            })
            .collect();
        Self {
            stages,
            ..Self::default()
        }
    }

    fn snapshot(&self) -> Vec<StageProgress> {
        // 逆序读取避免跨阶段时看到前一阶段尚未完成,返回时恢复编译计划顺序.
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
}

pub(super) struct CompilationDispatcher {
    state: Arc<CompilationState>,
    handle: task::JoinHandle<()>,
}

impl CompilationDispatcher {
    pub(super) fn new<B: CompilationBackend>(backend: Arc<B>) -> Self {
        let stages = backend.stages();
        let state = Arc::new(CompilationState::new(stages.clone()));
        let handle = tokio::spawn(run_dispatcher(backend, stages, Arc::clone(&state)));
        Self { state, handle }
    }

    pub(super) fn initial_compilation_complete(&self) -> bool {
        self.state.initial_complete.load(Ordering::Acquire)
    }

    pub(super) fn initial_compilation_progress(&self) -> Vec<StageProgress> {
        self.state.snapshot()
    }

    pub(super) fn request_shutdown(&mut self) {
        self.state.shutting_down.store(true, Ordering::Release);
    }
}

impl Drop for CompilationDispatcher {
    fn drop(&mut self) {
        self.request_shutdown();
        // 渲染线程已进入共享 Runtime,等待在飞编译和缓存落盘完成.
        tokio::runtime::Handle::current()
            .block_on(&mut self.handle)
            .expect("Background compilation failed");
    }
}

async fn run_dispatcher<B: CompilationBackend>(
    backend: Arc<B>,
    stages: impl Iterator<Item = (B::Stage, usize)> + Send,
    state: Arc<CompilationState>,
) {
    let started = std::time::Instant::now();
    let cores = std::thread::available_parallelism().map_or(4, usize::from);
    let mut runner = StageRunner {
        policy: B::FlushPolicy::default(),
        backend,
        state,
        stage_index: 0,
        concurrency: cores.max(2) - 1,
    };
    for (index, (stage, _)) in stages.enumerate() {
        runner.stage_index = index;
        B::run_stage(stage, &mut runner).await;
        if runner.state.shutting_down.load(Ordering::Acquire) {
            break;
        }
    }

    if !runner.state.shutting_down.load(Ordering::Acquire) {
        runner.state.initial_complete.store(true, Ordering::Release);
        tracing::info!(elapsed = ?started.elapsed(), "Initial compilation complete");
    }
    flush_cache(runner.backend).await;
}

pub(super) struct StageRunner<B: CompilationBackend> {
    backend: Arc<B>,
    state: Arc<CompilationState>,
    stage_index: usize,
    concurrency: usize,
    policy: B::FlushPolicy,
}

impl<B: CompilationBackend> StageRunner<B> {
    /// 阶段内并行编译,即使收到关闭请求也要等待已提交的任务完成.
    pub(super) async fn run<I, F>(&mut self, jobs: I, compile: F)
    where
        I: Iterator<Item: Send + 'static> + Send,
        F: Fn(&B, I::Item) + Copy + Send + 'static,
    {
        let mut tasks = JoinSet::new();
        let stage = self.stage_index;
        for job in jobs {
            wait_for_slot(&mut tasks, self.concurrency).await;
            if self.state.shutting_down.load(Ordering::Acquire) {
                break;
            }
            let backend = Arc::clone(&self.backend);
            let state = Arc::clone(&self.state);
            tasks.spawn_blocking(move || {
                compile(&backend, job);
                state.stages[stage].completed.fetch_add(1, Ordering::Release);
            });
            if self.backend.should_flush(&mut self.policy) {
                flush_cache(Arc::clone(&self.backend)).await;
            }
        }
        finish_tasks(&mut tasks).await;
    }
}

async fn flush_cache<B: CompilationBackend>(backend: Arc<B>) {
    task::spawn_blocking(move || backend.flush())
        .await
        .expect("Cache flush failed");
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
