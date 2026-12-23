//! Dedicated single-thread continuous-batching engine driver.
//!
//! Serializes all engine FFI calls on one OS thread (`janght-driver`), coalesces
//! concurrent bursts while idle without hurting C1 latency, isolates slow/disconnected
//! HTTP readers with bounded non-blocking channels, and handles fatal step faults cleanly.

use crate::cli::{parse_driver_burst_cap_us, parse_driver_coalesce_us};
use crate::ffi::{
    DynamicEngine, JanghtCapsC, JanghtImageC, JanghtTelemetryC, JanghtTokenEventC,
    JANGHT_ERR_INTERNAL, JANGHT_STOP_CANCELLED,
};
use crate::vision::PreparedImage;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc as std_mpsc;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use tokio::sync::mpsc as tokio_mpsc;

pub const MAX_PENDING_BATCHES: usize = 256;
const STEP_EVENT_BUF_CAP: usize = 2048;
const METRICS_REFRESH_PERIOD: Duration = Duration::from_millis(250);

/// Compact per-step event batch for one request (inline up to 8 tokens, heap above 8).
#[derive(Clone, Debug)]
pub enum TokenBatch {
    Inline {
        buf: [JanghtTokenEventC; 8],
        len: u8,
    },
    Heap(Vec<JanghtTokenEventC>),
}

impl TokenBatch {
    pub fn from_single(ev: JanghtTokenEventC) -> Self {
        let mut buf = [JanghtTokenEventC::default(); 8];
        buf[0] = ev;
        Self::Inline { buf, len: 1 }
    }

    pub fn push(&mut self, ev: JanghtTokenEventC) {
        match self {
            TokenBatch::Inline { buf, len } => {
                let n = *len as usize;
                if n < 8 {
                    buf[n] = ev;
                    *len = (n + 1) as u8;
                } else {
                    let mut v = Vec::with_capacity(16);
                    v.extend_from_slice(&buf[..8]);
                    v.push(ev);
                    *self = TokenBatch::Heap(v);
                }
            }
            TokenBatch::Heap(v) => v.push(ev),
        }
    }

    pub fn as_slice(&self) -> &[JanghtTokenEventC] {
        match self {
            TokenBatch::Inline { buf, len } => &buf[..(*len as usize)],
            TokenBatch::Heap(v) => v.as_slice(),
        }
    }
}

/// Abstract backend trait so unit tests can inject deterministic mock/faulty engines
/// while production uses `DynamicEngine`.
pub trait EngineBackend: Send + Sync + 'static {
    fn caps(&self) -> JanghtCapsC;
    fn submit(
        &self,
        spec: &crate::ffi::SubmitSpec,
        prompt_tokens: &[i32],
        images: &[JanghtImageC],
    ) -> Result<u32, i32>;
    fn prompt_logprobs(&self, prompt_tokens: &[i32]) -> Result<(Vec<f32>, i32, f32), i32>;
    fn cancel(&self, request_id: u64) -> Result<(), i32>;
    fn abort_all(&self) -> Result<(), i32>;
    fn step(&self, buf: &mut [JanghtTokenEventC]) -> Result<usize, i32>;
    fn read_telemetry(&self) -> Result<JanghtTelemetryC, i32>;
}

impl EngineBackend for DynamicEngine {
    fn caps(&self) -> JanghtCapsC {
        *self.caps()
    }
    fn submit(
        &self,
        spec: &crate::ffi::SubmitSpec,
        prompt_tokens: &[i32],
        images: &[JanghtImageC],
    ) -> Result<u32, i32> {
        DynamicEngine::submit(self, spec, prompt_tokens, images)
    }
    fn prompt_logprobs(&self, prompt_tokens: &[i32]) -> Result<(Vec<f32>, i32, f32), i32> {
        DynamicEngine::prompt_logprobs(self, prompt_tokens)
    }
    fn cancel(&self, request_id: u64) -> Result<(), i32> {
        DynamicEngine::cancel(self, request_id)
    }
    fn abort_all(&self) -> Result<(), i32> {
        DynamicEngine::abort_all(self)
    }
    fn step(&self, buf: &mut [JanghtTokenEventC]) -> Result<usize, i32> {
        DynamicEngine::step(self, buf)
    }
    fn read_telemetry(&self) -> Result<JanghtTelemetryC, i32> {
        DynamicEngine::read_telemetry(self)
    }
}

struct SubmitCommand {
    spec: crate::ffi::SubmitSpec,
    prompt_tokens: Vec<i32>,
    images: Vec<PreparedImage>,
    reply: std_mpsc::SyncSender<Result<SubmitAck, i32>>,
}

struct LogprobsCommand {
    prompt_tokens: Vec<i32>,
    reply: std_mpsc::SyncSender<Result<(Vec<f32>, i32, f32), i32>>,
}

struct QueueState {
    submits: Vec<SubmitCommand>,
    cancels: Vec<u64>,
    logprobs: Vec<LogprobsCommand>,
    metrics_refresh_requested: bool,
    stop: bool,
}

pub struct SubmitAck {
    pub request_id: u64,
    pub cached_tokens: u32,
    pub rx: tokio_mpsc::Receiver<Result<TokenBatch, i32>>,
}

#[derive(Clone, Debug, Default)]
pub struct TelemetrySnapshot {
    pub engine: JanghtTelemetryC,
    pub queue_depth: u64,
}

pub struct EngineDriver {
    caps: JanghtCapsC,
    next_req_id: AtomicU64,
    faulted: Arc<AtomicBool>,
    fault_rc: Arc<Mutex<i32>>,
    shutting_down: Arc<AtomicBool>,
    queue_depth: Arc<AtomicUsize>,
    cached_telemetry: Arc<Mutex<JanghtTelemetryC>>,
    cmd_pair: Arc<(Mutex<QueueState>, Condvar)>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

pub fn compute_max_steps(prompt_len: usize, max_tokens: i32) -> usize {
    (prompt_len / 512) + (max_tokens.max(1) as usize) + 64
}

pub fn compute_wait_step_cap(prompt_len: usize, max_tokens: i32) -> usize {
    (compute_max_steps(prompt_len, max_tokens) * 8).max(512)
}

impl EngineDriver {
    pub fn spawn<B: EngineBackend>(backend: Arc<B>) -> Arc<Self> {
        let caps = backend.caps();
        let coalesce_us = parse_driver_coalesce_us(
            std::env::var("JANGHT_DRIVER_COALESCE_US")
                .ok()
                .or_else(|| std::env::var("DS41_DRIVER_COALESCE_US").ok())
                .as_deref(),
            std::env::var("DS41_BATCH_COALESCE_US").ok().as_deref(),
            caps.max_slots,
        );
        let burst_cap_us = parse_driver_burst_cap_us(
            std::env::var("JANGHT_DRIVER_BURST_CAP_US")
                .ok()
                .or_else(|| std::env::var("DS41_DRIVER_BURST_CAP_US").ok())
                .as_deref(),
        );
        Self::spawn_with_tuning(backend, coalesce_us, burst_cap_us)
    }

    pub fn spawn_with_tuning<B: EngineBackend>(
        backend: Arc<B>,
        coalesce_us: u64,
        burst_cap_us: u64,
    ) -> Arc<Self> {
        let caps = backend.caps();
        let init_tel = backend.read_telemetry().unwrap_or_default();
        let faulted = Arc::new(AtomicBool::new(false));
        let fault_rc = Arc::new(Mutex::new(JANGHT_ERR_INTERNAL));
        let shutting_down = Arc::new(AtomicBool::new(false));
        let queue_depth = Arc::new(AtomicUsize::new(0));
        let cached_telemetry = Arc::new(Mutex::new(init_tel));
        let cmd_pair = Arc::new((
            Mutex::new(QueueState {
                submits: Vec::new(),
                cancels: Vec::new(),
                logprobs: Vec::new(),
                metrics_refresh_requested: false,
                stop: false,
            }),
            Condvar::new(),
        ));

        let t_faulted = Arc::clone(&faulted);
        let t_fault_rc = Arc::clone(&fault_rc);
        let t_qdepth = Arc::clone(&queue_depth);
        let t_tel = Arc::clone(&cached_telemetry);
        let t_pair = Arc::clone(&cmd_pair);

        let handle = thread::Builder::new()
            .name("janght-driver".to_string())
            .spawn(move || {
                driver_loop(
                    backend,
                    t_pair,
                    t_faulted,
                    t_fault_rc,
                    t_qdepth,
                    t_tel,
                    coalesce_us,
                    burst_cap_us,
                );
            })
            .expect("failed to spawn janght-driver thread");

        Arc::new(Self {
            caps,
            next_req_id: AtomicU64::new(1),
            faulted,
            fault_rc,
            shutting_down,
            queue_depth,
            cached_telemetry,
            cmd_pair,
            worker: Mutex::new(Some(handle)),
        })
    }

    pub fn caps(&self) -> &JanghtCapsC {
        &self.caps
    }

    pub fn is_healthy(&self) -> bool {
        !self.faulted.load(Ordering::Acquire) && !self.shutting_down.load(Ordering::Acquire)
    }

    pub fn mark_faulted(&self, rc: i32) {
        if let Ok(mut g) = self.fault_rc.lock() {
            *g = rc;
        }
        self.faulted.store(true, Ordering::Release);
    }

    pub fn alloc_request_id(&self) -> u64 {
        self.next_req_id.fetch_add(1, Ordering::Relaxed)
    }

    pub fn submit(
        &self,
        mut spec: crate::ffi::SubmitSpec,
        prompt_tokens: Vec<i32>,
        images: Vec<PreparedImage>,
    ) -> Result<SubmitAck, i32> {
        if self.shutting_down.load(Ordering::Acquire) {
            return Err(JANGHT_ERR_INTERNAL);
        }
        if self.faulted.load(Ordering::Acquire) {
            let rc = self.fault_rc.lock().map(|g| *g).unwrap_or(JANGHT_ERR_INTERNAL);
            return Err(rc);
        }
        if spec.request_id == 0 {
            spec.request_id = self.alloc_request_id();
        }
        let (reply_tx, reply_rx) = std_mpsc::sync_channel(1);
        {
            let (lock, cv) = &*self.cmd_pair;
            let mut q = lock.lock().unwrap();
            if q.stop {
                return Err(JANGHT_ERR_INTERNAL);
            }
            q.submits.push(SubmitCommand {
                spec,
                prompt_tokens,
                images,
                reply: reply_tx,
            });
            self.queue_depth.fetch_add(1, Ordering::Relaxed);
            cv.notify_one();
        }
        reply_rx.recv().unwrap_or(Err(JANGHT_ERR_INTERNAL))
    }

    pub fn prompt_logprobs(
        &self,
        prompt_tokens: Vec<i32>,
    ) -> Result<(Vec<f32>, i32, f32), i32> {
        if self.shutting_down.load(Ordering::Acquire) || self.faulted.load(Ordering::Acquire) {
            return Err(JANGHT_ERR_INTERNAL);
        }
        let (reply_tx, reply_rx) = std_mpsc::sync_channel(1);
        {
            let (lock, cv) = &*self.cmd_pair;
            let mut q = lock.lock().unwrap();
            if q.stop {
                return Err(JANGHT_ERR_INTERNAL);
            }
            q.logprobs.push(LogprobsCommand {
                prompt_tokens,
                reply: reply_tx,
            });
            cv.notify_one();
        }
        reply_rx.recv().unwrap_or(Err(JANGHT_ERR_INTERNAL))
    }

    pub fn cancel(&self, request_id: u64) {
        let (lock, cv) = &*self.cmd_pair;
        if let Ok(mut q) = lock.lock() {
            if !q.stop {
                q.cancels.push(request_id);
                cv.notify_one();
            }
        }
    }

    pub fn snapshot_telemetry(&self) -> TelemetrySnapshot {
        {
            let (lock, cv) = &*self.cmd_pair;
            if let Ok(mut q) = lock.lock() {
                q.metrics_refresh_requested = true;
                cv.notify_one();
            }
        }
        // Briefly yield if driver is idle so refreshed counters land promptly
        thread::yield_now();
        let engine = self
            .cached_telemetry
            .lock()
            .map(|g| *g)
            .unwrap_or_default();
        TelemetrySnapshot {
            engine,
            queue_depth: self.queue_depth.load(Ordering::Relaxed) as u64,
        }
    }

    pub fn shutdown(&self) {
        self.shutting_down.store(true, Ordering::Release);
        {
            let (lock, cv) = &*self.cmd_pair;
            if let Ok(mut q) = lock.lock() {
                q.stop = true;
                for sub in q.submits.drain(..) {
                    self.queue_depth.fetch_sub(1, Ordering::Relaxed);
                    let _ = sub.reply.send(Err(JANGHT_ERR_INTERNAL));
                }
                for lp in q.logprobs.drain(..) {
                    let _ = lp.reply.send(Err(JANGHT_ERR_INTERNAL));
                }
                cv.notify_all();
            }
        }
        if let Ok(mut w) = self.worker.lock() {
            if let Some(h) = w.take() {
                let _ = h.join();
            }
        }
    }
}

impl Drop for EngineDriver {
    fn drop(&mut self) {
        self.shutdown();
    }
}

struct ActiveStream {
    tx: Option<tokio_mpsc::Sender<Result<TokenBatch, i32>>>,
    draining: bool,
}

#[allow(clippy::too_many_arguments)]
fn driver_loop<B: EngineBackend>(
    backend: Arc<B>,
    cmd_pair: Arc<(Mutex<QueueState>, Condvar)>,
    faulted: Arc<AtomicBool>,
    fault_rc: Arc<Mutex<i32>>,
    queue_depth: Arc<AtomicUsize>,
    cached_telemetry: Arc<Mutex<JanghtTelemetryC>>,
    coalesce_us: u64,
    burst_cap_us: u64,
) {
    let mut active: HashMap<u64, ActiveStream> = HashMap::new();
    let mut step_buf = vec![JanghtTokenEventC::default(); STEP_EVENT_BUF_CAP];
    let mut last_metrics_refresh = Instant::now();
    let profile_step = std::env::var("DS41_PROFILE_STEP")
        .ok()
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(0)
        != 0;

    let refresh_metrics = |backend: &Arc<B>, cached: &Arc<Mutex<JanghtTelemetryC>>| {
        if let Ok(tel) = backend.read_telemetry() {
            if let Ok(mut g) = cached.lock() {
                *g = tel;
            }
        }
    };

    loop {
        let (cancels, logprobs, submits, want_refresh, stop_now) = {
            let (lock, cv) = &*cmd_pair;
            let mut q = lock.lock().unwrap();

            // Wait while completely idle
            while active.is_empty()
                && q.submits.is_empty()
                && q.cancels.is_empty()
                && q.logprobs.is_empty()
                && !q.metrics_refresh_requested
                && !q.stop
            {
                q = cv.wait(q).unwrap();
            }

            // Idle-to-active coalescing with sliding burst window (never delays solo C1 past coalesce_us)
            if active.is_empty() && !q.submits.is_empty() && coalesce_us > 0 && !q.stop {
                let t0 = Instant::now();
                let initial_deadline = t0 + Duration::from_micros(coalesce_us);
                let max_deadline = t0 + Duration::from_micros(coalesce_us.max(burst_cap_us));
                let slide_step = Duration::from_micros(coalesce_us.clamp(300, 1000));
                let mut prev_count = q.submits.len();
                let mut deadline = if prev_count >= 2 && burst_cap_us > 0 {
                    (Instant::now() + slide_step).min(max_deadline)
                } else {
                    initial_deadline
                };
                loop {
                    let now = Instant::now();
                    if now >= deadline || q.stop {
                        break;
                    }
                    let wait_for = deadline.saturating_duration_since(now);
                    let (guard, timeout) = cv.wait_timeout(q, wait_for).unwrap();
                    q = guard;
                    if q.submits.len() > prev_count {
                        prev_count = q.submits.len();
                        if prev_count >= 2 && burst_cap_us > 0 {
                            deadline = (Instant::now() + slide_step).min(max_deadline);
                        }
                    } else if timeout.timed_out() {
                        break;
                    }
                }
            }

            let cancels = std::mem::take(&mut q.cancels);
            let logprobs = std::mem::take(&mut q.logprobs);
            let submits = std::mem::take(&mut q.submits);
            let want_refresh = q.metrics_refresh_requested;
            q.metrics_refresh_requested = false;
            let stop_now = q.stop;
            (cancels, logprobs, submits, want_refresh, stop_now)
        };

        let mut need_metrics_update = want_refresh;

        // 1. Drain all cancels first
        for rid in cancels {
            if let Some(st) = active.get_mut(&rid) {
                st.tx = None;
                st.draining = true;
            }
            let _ = backend.cancel(rid);
            need_metrics_update = true;
        }

        // 2. Drain prompt_logprobs
        for lp in logprobs {
            let res = backend.prompt_logprobs(&lp.prompt_tokens);
            let _ = lp.reply.send(res);
        }

        // 3. Drain submits
        for sub in submits {
            queue_depth.fetch_sub(1, Ordering::Relaxed);
            if stop_now || faulted.load(Ordering::Acquire) {
                let rc = fault_rc.lock().map(|g| *g).unwrap_or(JANGHT_ERR_INTERNAL);
                let _ = sub.reply.send(Err(rc));
                continue;
            }
            let c_imgs: Vec<JanghtImageC> = sub
                .images
                .iter()
                .map(|im| JanghtImageC {
                    patches_f32: im.patches_f32.as_ptr(),
                    vit_h: im.vit_h,
                    vit_w: im.vit_w,
                    llm_h: im.llm_h,
                    llm_w: im.llm_w,
                    span_start: im.span_start,
                    span_len: im.span_len,
                })
                .collect();
            let rid = sub.spec.request_id;
            match backend.submit(&sub.spec, &sub.prompt_tokens, &c_imgs) {
                Ok(cached_tokens) => {
                    let (tx, rx) = tokio_mpsc::channel(MAX_PENDING_BATCHES);
                    active.insert(
                        rid,
                        ActiveStream {
                            tx: Some(tx),
                            draining: false,
                        },
                    );
                    let _ = sub.reply.send(Ok(SubmitAck {
                        request_id: rid,
                        cached_tokens,
                        rx,
                    }));
                    need_metrics_update = true;
                }
                Err(rc) => {
                    let _ = sub.reply.send(Err(rc));
                }
            }
        }

        if stop_now {
            for (rid, mut st) in active.drain() {
                if let Some(tx) = st.tx.take() {
                    let _ = tx.try_send(Err(JANGHT_ERR_INTERNAL));
                }
                let _ = backend.cancel(rid);
            }
            let _ = backend.abort_all();
            refresh_metrics(&backend, &cached_telemetry);
            break;
        }

        // 4. Execute one lockstep engine step if any slot is active
        if !active.is_empty() {
            let t_step = Instant::now();
            match backend.step(&mut step_buf) {
                Ok(count) => {
                    if profile_step {
                        eprintln!(
                            "[janght_prof] step active={} emitted={} elapsed_us={}",
                            active.len(),
                            count,
                            t_step.elapsed().as_micros()
                        );
                    }
                    let mut grouped: Vec<(u64, TokenBatch, bool)> = Vec::new();
                    for ev in &step_buf[..count.min(step_buf.len())] {
                        let fin = ev.finished != 0 || ev.stop_reason == JANGHT_STOP_CANCELLED;
                        if let Some((_, batch, gfin)) =
                            grouped.iter_mut().find(|(id, _, _)| *id == ev.request_id)
                        {
                            batch.push(*ev);
                            if fin {
                                *gfin = true;
                            }
                        } else {
                            grouped.push((ev.request_id, TokenBatch::from_single(*ev), fin));
                        }
                    }

                    for (rid, batch, fin) in grouped {
                        let mut drop_and_cancel = false;
                        if let Some(st) = active.get_mut(&rid) {
                            if let Some(tx) = st.tx.as_ref() {
                                match tx.try_send(Ok(batch)) {
                                    Ok(()) => {}
                                    Err(tokio_mpsc::error::TrySendError::Full(_))
                                    | Err(tokio_mpsc::error::TrySendError::Closed(_)) => {
                                        drop_and_cancel = true;
                                    }
                                }
                            }
                            if drop_and_cancel {
                                st.tx = None;
                                st.draining = true;
                            }
                        }
                        if drop_and_cancel && !fin {
                            let _ = backend.cancel(rid);
                            need_metrics_update = true;
                        }
                        if fin {
                            active.remove(&rid);
                            need_metrics_update = true;
                        }
                    }
                }
                Err(rc) => {
                    if let Ok(mut g) = fault_rc.lock() {
                        *g = rc;
                    }
                    faulted.store(true, Ordering::Release);
                    for (rid, mut st) in active.drain() {
                        if let Some(tx) = st.tx.take() {
                            let _ = tx.try_send(Err(rc));
                        }
                        let _ = backend.cancel(rid);
                    }
                    let _ = backend.abort_all();
                    refresh_metrics(&backend, &cached_telemetry);
                    last_metrics_refresh = Instant::now();
                    continue;
                }
            }
        }

        if need_metrics_update || last_metrics_refresh.elapsed() >= METRICS_REFRESH_PERIOD {
            refresh_metrics(&backend, &cached_telemetry);
            last_metrics_refresh = Instant::now();
        }
    }
}
