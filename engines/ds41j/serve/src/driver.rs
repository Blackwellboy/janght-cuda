//! Dedicated single-thread continuous-batching engine driver.
//!
//! Serializes all engine FFI calls on one OS thread (`janght-driver`), coalesces
//! concurrent bursts while idle without hurting C1 latency, isolates slow/disconnected
//! HTTP readers with bounded non-blocking channels, and handles fatal step faults cleanly.

use crate::cli::{parse_driver_burst_cap_us, parse_driver_coalesce_us};
use crate::ffi::{
    DynamicEngine, JanghtCapsC, JanghtImageC, JanghtLogitMaskCb, JanghtTelemetryC,
    JanghtTokenEventC, JANGHT_ERR_INTERNAL, JANGHT_ERR_MEMORY_FLOOR, JANGHT_STOP_CANCELLED,
};
use crate::json_fsm::ConstrainedMasker;
use crate::vision::PreparedImage;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc as std_mpsc;
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use tokio::sync::mpsc as tokio_mpsc;

/// PR #38 (credit @Blackwellboy): available system RAM in MiB from /proc/meminfo (Linux).
pub fn parse_mem_available_mib(meminfo: &str) -> Option<u64> {
    let line = meminfo.lines().find_map(|l| l.strip_prefix("MemAvailable:"))?;
    line.split_whitespace().next()?.parse::<u64>().ok().map(|kib| kib / 1024)
}

pub fn mem_available_mib() -> Option<u64> {
    parse_mem_available_mib(&std::fs::read_to_string("/proc/meminfo").ok()?)
}

pub fn below_memory_floor(floor_mib: Option<u64>, available_mib: Option<u64>) -> bool {
    matches!((floor_mib, available_mib), (Some(f), Some(a)) if a < f)
}

fn memory_floor_mib() -> Option<u64> {
    static V: OnceLock<Option<u64>> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("JANGHT_MIN_FREE_MIB")
            .ok()
            .or_else(|| std::env::var("DS41_MIN_FREE_MIB").ok())?
            .trim()
            .parse::<u64>()
            .ok()
            .filter(|&m| m > 0)
    })
}

pub fn check_memory_floor() -> Result<(), i32> {
    if let Some(floor) = memory_floor_mib() {
        let available = mem_available_mib();
        if below_memory_floor(Some(floor), available) {
            eprintln!(
                "janght-serve: request refused, {} MiB of memory left, DS41_MIN_FREE_MIB={floor}",
                available.unwrap_or(0)
            );
            return Err(JANGHT_ERR_MEMORY_FLOOR);
        }
    }
    Ok(())
}

/// PR #39 (credit @Blackwellboy): prompt reading counters exposed on /metrics.
#[derive(Default)]
pub struct PromptTotals {
    pub computed: AtomicU64,
    pub cached: AtomicU64,
    pub micros: AtomicU64,
}

pub struct PromptMeter {
    pub totals: Arc<PromptTotals>,
    pub reading: HashMap<u64, (u64, u64)>,
}

impl PromptMeter {
    pub fn submitted(&mut self, req_id: u64, prompt: usize, cached: u32) {
        let prompt = prompt as u64;
        self.reading.insert(req_id, (prompt, u64::from(cached).min(prompt)));
    }

    pub fn step_start(&self) -> Option<Instant> {
        (!self.reading.is_empty()).then(Instant::now)
    }

    pub fn read_whole(&self, prompt: usize, start: Instant) {
        self.totals
            .micros
            .fetch_add(start.elapsed().as_micros() as u64, Ordering::Relaxed);
        self.totals.computed.fetch_add(prompt as u64, Ordering::Relaxed);
    }

    pub fn step_done(&mut self, start: Option<Instant>, events: &[JanghtTokenEventC]) {
        let Some(start) = start else { return };
        self.totals
            .micros
            .fetch_add(start.elapsed().as_micros() as u64, Ordering::Relaxed);
        for ev in events {
            if let Some((prompt, cached)) = self.reading.remove(&ev.request_id) {
                self.totals.computed.fetch_add(prompt - cached, Ordering::Relaxed);
                self.totals.cached.fetch_add(cached, Ordering::Relaxed);
            }
        }
    }
}

pub fn format_prompt_metrics(t: &PromptTotals) -> String {
    format!(
        "# TYPE ds41_prompt_tokens_total counter\n\
         ds41_prompt_tokens_total{{kind=\"computed\"}} {}\n\
         ds41_prompt_tokens_total{{kind=\"cached\"}} {}\n\
         # TYPE ds41_prefill_seconds_total counter\n\
         ds41_prefill_seconds_total {:.6}\n",
        t.computed.load(Ordering::Relaxed),
        t.cached.load(Ordering::Relaxed),
        t.micros.load(Ordering::Relaxed) as f64 / 1e6,
    )
}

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
    fn submit_constrained(
        &self,
        spec: &crate::ffi::SubmitSpec,
        prompt_tokens: &[i32],
        images: &[JanghtImageC],
        _mask_cb: Option<JanghtLogitMaskCb>,
        _mask_ctx: *mut c_void,
    ) -> Result<u32, i32> {
        self.submit(spec, prompt_tokens, images)
    }
    fn prompt_logprobs(&self, prompt_tokens: &[i32]) -> Result<(Vec<f32>, i32, f32), i32>;
    fn cancel(&self, request_id: u64) -> Result<(), i32>;
    fn abort_all(&self) -> Result<(), i32>;
    fn step(&self, buf: &mut [JanghtTokenEventC]) -> Result<usize, i32>;
    fn read_telemetry(&self) -> Result<JanghtTelemetryC, i32>;
    fn saved_chat_bytes(&self) -> u64 {
        0
    }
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
    fn submit_constrained(
        &self,
        spec: &crate::ffi::SubmitSpec,
        prompt_tokens: &[i32],
        images: &[JanghtImageC],
        mask_cb: Option<JanghtLogitMaskCb>,
        mask_ctx: *mut c_void,
    ) -> Result<u32, i32> {
        DynamicEngine::submit_constrained(self, spec, prompt_tokens, images, mask_cb, mask_ctx)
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
    fn saved_chat_bytes(&self) -> u64 {
        DynamicEngine::saved_chat_bytes(self)
    }
}

struct SubmitCommand {
    peer_closed: Option<crate::http::QueuedPeerCheck>,
    spec: crate::ffi::SubmitSpec,
    prompt_tokens: Vec<i32>,
    images: Vec<PreparedImage>,
    masker: Option<Box<ConstrainedMasker>>,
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
    pub saved_chat_bytes: u64,
    pub prompt_metrics: String,
}

pub struct EngineDriver {
    caps: JanghtCapsC,
    next_req_id: AtomicU64,
    faulted: Arc<AtomicBool>,
    fault_rc: Arc<Mutex<i32>>,
    shutting_down: Arc<AtomicBool>,
    queue_depth: Arc<AtomicUsize>,
    active_prefills: Arc<AtomicUsize>,
    cached_telemetry: Arc<Mutex<JanghtTelemetryC>>,
    saved_chat_bytes: Arc<AtomicU64>,
    prompt_totals: Arc<PromptTotals>,
    cmd_pair: Arc<(Mutex<QueueState>, Condvar)>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

/// Tool-call and output item ids are made from the request id and stay in the client's chat history, so a
/// restarted server must not hand out the same ones again: start from the clock.
fn first_request_id() -> u64 {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    (secs << 20) + 1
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
        let active_prefills = Arc::new(AtomicUsize::new(0));
        let cached_telemetry = Arc::new(Mutex::new(init_tel));
        let saved_chat_bytes = Arc::new(AtomicU64::new(backend.saved_chat_bytes()));
        let prompt_totals = Arc::new(PromptTotals::default());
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
        let t_prefills = Arc::clone(&active_prefills);
        let t_tel = Arc::clone(&cached_telemetry);
        let t_saved = Arc::clone(&saved_chat_bytes);
        let t_prompts = Arc::clone(&prompt_totals);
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
                    t_prefills,
                    t_tel,
                    t_saved,
                    t_prompts,
                    coalesce_us,
                    burst_cap_us,
                );
            })
            .expect("failed to spawn janght-driver thread");

        Arc::new(Self {
            caps,
            next_req_id: AtomicU64::new(first_request_id()),
            faulted,
            fault_rc,
            shutting_down,
            queue_depth,
            active_prefills,
            cached_telemetry,
            saved_chat_bytes,
            prompt_totals,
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

    #[inline]
    pub fn active_prefills(&self) -> usize {
        self.active_prefills.load(Ordering::Relaxed)
    }

    pub fn submit(
        &self,
        spec: crate::ffi::SubmitSpec,
        prompt_tokens: Vec<i32>,
        images: Vec<PreparedImage>,
    ) -> Result<SubmitAck, i32> {
        self.submit_with_masker(spec, prompt_tokens, images, None)
    }

    pub fn submit_with_masker(
        &self,
        spec: crate::ffi::SubmitSpec,
        prompt_tokens: Vec<i32>,
        images: Vec<PreparedImage>,
        masker: Option<Box<ConstrainedMasker>>,
    ) -> Result<SubmitAck, i32> {
        self.submit_checked(spec, prompt_tokens, images, masker, None)
    }

    pub(crate) fn submit_checked(
        &self,
        mut spec: crate::ffi::SubmitSpec,
        prompt_tokens: Vec<i32>,
        images: Vec<PreparedImage>,
        masker: Option<Box<ConstrainedMasker>>,
        peer_closed: Option<crate::http::QueuedPeerCheck>,
    ) -> Result<SubmitAck, i32> {
        check_memory_floor()?;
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
                peer_closed,
                spec,
                prompt_tokens,
                images,
                masker,
                reply: reply_tx,
            });
            self.queue_depth.fetch_add(1, Ordering::Relaxed);
            cv.notify_one();
        }
        crate::blocking(|| reply_rx.recv()).unwrap_or(Err(JANGHT_ERR_INTERNAL))
    }

    pub fn prompt_logprobs(
        &self,
        prompt_tokens: Vec<i32>,
    ) -> Result<(Vec<f32>, i32, f32), i32> {
        check_memory_floor()?;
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
        crate::blocking(|| reply_rx.recv()).unwrap_or(Err(JANGHT_ERR_INTERNAL))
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
            saved_chat_bytes: self.saved_chat_bytes.load(Ordering::Relaxed),
            prompt_metrics: format_prompt_metrics(&self.prompt_totals),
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
    _masker: Option<Box<ConstrainedMasker>>,
}

unsafe extern "C" fn logit_mask_trampoline(
    _req_id: u64,
    gen_toks: *const i32,
    gen_len: usize,
    out_bitset: *mut u64,
    vocab_size: usize,
    ctx: *mut c_void,
) -> i32 {
    if ctx.is_null() || out_bitset.is_null() || vocab_size == 0 {
        return 0;
    }
    let masker = &mut *(ctx as *mut ConstrainedMasker);
    let toks = if gen_toks.is_null() || gen_len == 0 {
        &[][..]
    } else {
        std::slice::from_raw_parts(gen_toks, gen_len)
    };
    let words = (vocab_size + 63) / 64;
    let out_slice = std::slice::from_raw_parts_mut(out_bitset, words);
    i32::from(masker.fill_allowed_bitset(toks, vocab_size, out_slice))
}

#[allow(clippy::too_many_arguments)]
fn driver_loop<B: EngineBackend>(
    backend: Arc<B>,
    cmd_pair: Arc<(Mutex<QueueState>, Condvar)>,
    faulted: Arc<AtomicBool>,
    fault_rc: Arc<Mutex<i32>>,
    queue_depth: Arc<AtomicUsize>,
    active_prefills: Arc<AtomicUsize>,
    cached_telemetry: Arc<Mutex<JanghtTelemetryC>>,
    saved_chat_bytes: Arc<AtomicU64>,
    prompt_totals: Arc<PromptTotals>,
    coalesce_us: u64,
    burst_cap_us: u64,
) {
    let mut active: HashMap<u64, ActiveStream> = HashMap::new();
    let mut prompt_meter = PromptMeter {
        totals: prompt_totals,
        reading: HashMap::new(),
    };
    let mut step_buf = vec![JanghtTokenEventC::default(); STEP_EVENT_BUF_CAP];
    let mut last_metrics_refresh = Instant::now();
    let profile_step = std::env::var("DS41_PROFILE_STEP")
        .ok()
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(0)
        != 0;

    let refresh_metrics = |backend: &Arc<B>, cached: &Arc<Mutex<JanghtTelemetryC>>, saved: &Arc<AtomicU64>| {
        if let Ok(tel) = backend.read_telemetry() {
            if let Ok(mut g) = cached.lock() {
                *g = tel;
            }
        }
        saved.store(backend.saved_chat_bytes(), Ordering::Relaxed);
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
            prompt_meter.reading.remove(&rid);
            active_prefills.store(prompt_meter.reading.len(), Ordering::Relaxed);
            if let Some(st) = active.get_mut(&rid) {
                st.tx = None;
                st.draining = true;
            }
            let _ = backend.cancel(rid);
            need_metrics_update = true;
        }

        // 2. Drain prompt_logprobs
        for lp in logprobs {
            let read_start = Instant::now();
            let res = backend.prompt_logprobs(&lp.prompt_tokens);
            if res.is_ok() {
                prompt_meter.read_whole(lp.prompt_tokens.len(), read_start);
            }
            let _ = lp.reply.send(res);
        }

        // 3. Drain submits
        for mut sub in submits {
            queue_depth.fetch_sub(1, Ordering::Relaxed);
            if stop_now || faulted.load(Ordering::Acquire) {
                let rc = fault_rc.lock().map(|g| *g).unwrap_or(JANGHT_ERR_INTERNAL);
                let _ = sub.reply.send(Err(rc));
                continue;
            }
            // The HTTP task cannot poll its socket until submit returns.
            if sub.peer_closed.take().is_some_and(|closed| closed()) {
                let _ = sub.reply.send(Err(JANGHT_ERR_INTERNAL));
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
            let (mask_cb, mask_ctx): (Option<JanghtLogitMaskCb>, *mut c_void) =
                if let Some(m) = sub.masker.as_mut() {
                    (Some(logit_mask_trampoline), (&mut **m) as *mut ConstrainedMasker as *mut c_void)
                } else {
                    (None, std::ptr::null_mut())
                };
            let submit_res = if mask_cb.is_some() {
                backend.submit_constrained(&sub.spec, &sub.prompt_tokens, &c_imgs, mask_cb, mask_ctx)
            } else {
                backend.submit(&sub.spec, &sub.prompt_tokens, &c_imgs)
            };
            match submit_res {
                Ok(cached_tokens) => {
                    prompt_meter.submitted(rid, sub.prompt_tokens.len(), cached_tokens);
                    active_prefills.store(prompt_meter.reading.len(), Ordering::Relaxed);
                    let (tx, rx) = tokio_mpsc::channel(MAX_PENDING_BATCHES);
                    active.insert(
                        rid,
                        ActiveStream {
                            tx: Some(tx),
                            draining: false,
                            _masker: sub.masker,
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
            refresh_metrics(&backend, &cached_telemetry, &saved_chat_bytes);
            break;
        }

        // 4. Execute one lockstep engine step if any slot is active
        if !active.is_empty() {
            let t_step = Instant::now();
            let reading_start = prompt_meter.step_start();
            match backend.step(&mut step_buf) {
                Ok(count) => {
                    let n_ev = count.min(step_buf.len());
                    prompt_meter.step_done(reading_start, &step_buf[..n_ev]);
                    active_prefills.store(prompt_meter.reading.len(), Ordering::Relaxed);
                    if profile_step {
                        eprintln!(
                            "[janght_prof] step active={} emitted={} elapsed_us={}",
                            active.len(),
                            count,
                            t_step.elapsed().as_micros()
                        );
                    }
                    let mut grouped: Vec<(u64, TokenBatch, bool)> = Vec::new();
                    for ev in &step_buf[..n_ev] {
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
                            prompt_meter.reading.remove(&rid);
                            active_prefills.store(prompt_meter.reading.len(), Ordering::Relaxed);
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
                    prompt_meter.reading.clear();
                    active_prefills.store(0, Ordering::Relaxed);
                    for (rid, mut st) in active.drain() {
                        if let Some(tx) = st.tx.take() {
                            let _ = tx.try_send(Err(rc));
                        }
                        let _ = backend.cancel(rid);
                    }
                    let _ = backend.abort_all();
                    refresh_metrics(&backend, &cached_telemetry, &saved_chat_bytes);
                    last_metrics_refresh = Instant::now();
                    continue;
                }
            }
        }

        if need_metrics_update || last_metrics_refresh.elapsed() >= METRICS_REFRESH_PERIOD {
            refresh_metrics(&backend, &cached_telemetry, &saved_chat_bytes);
            last_metrics_refresh = Instant::now();
        }
        // The engine frees a cancelled slot at once and sends no last row for it.
        if active.values().any(|st| st.draining) {
            let live = active.values().filter(|st| !st.draining).count();
            if backend.read_telemetry().map(|t| t.active_slots as usize <= live).unwrap_or(false) {
                active.retain(|_, st| !st.draining);
            }
        }
    }
}
