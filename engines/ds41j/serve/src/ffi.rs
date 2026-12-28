//! Safe Rust FFI bindings for `janght_capi.h` using `libloading`.

use libloading::{Library, Symbol};
use std::ffi::{c_char, c_void, CStr, CString};
use std::path::Path;
use std::ptr;

pub const JANGHT_CAPI_VERSION: u32 = 1;

pub const JANGHT_FEAT_LOSSLESS_0ULP: u64 = 1 << 0;
pub const JANGHT_FEAT_PREFIX_REUSE: u64 = 1 << 1;
pub const JANGHT_FEAT_DSPARK_DRAFT: u64 = 1 << 2;
pub const JANGHT_FEAT_SAM_DRAFT: u64 = 1 << 3;
pub const JANGHT_FEAT_ADAPTIVE_DEPTH: u64 = 1 << 4;
pub const JANGHT_FEAT_ENGRAM_PREFETCH: u64 = 1 << 5;
pub const JANGHT_FEAT_VISION_1214: u64 = 1 << 6;
pub const JANGHT_FEAT_GLP_STEERING: u64 = 1 << 7;
pub const JANGHT_FEAT_EXT_SAMPLING: u64 = 1 << 8;

pub const JANGHT_GLP_NONE: u8 = 0;
pub const JANGHT_GLP_POST_RESIDUAL: u8 = 1;
pub const JANGHT_GLP_PRE_ENGRAM_FOLD: u8 = 2;

pub const JANGHT_STOP_NONE: u8 = 0;
pub const JANGHT_STOP_EOS: u8 = 1;
pub const JANGHT_STOP_LIMIT: u8 = 2;
pub const JANGHT_STOP_CANCELLED: u8 = 3;

pub const JANGHT_OK: i32 = 0;
pub const JANGHT_ERR_BAD_ARG: i32 = -1;
pub const JANGHT_ERR_ABI_VERSION: i32 = -2;
pub const JANGHT_ERR_BUSY: i32 = -3;
pub const JANGHT_ERR_MISSING: i32 = -4;
pub const JANGHT_ERR_MEMORY_FLOOR: i32 = -5;
pub const JANGHT_ERR_INTERNAL: i32 = -6;

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct JanghtConfigC {
    pub abi_version: u32,
    pub struct_size: u32,
    pub rank: u32,
    pub world_size: u32,
    pub max_ctx_len: u32,
    pub kv_pool_tokens: u32,
    pub max_slots: u32,
    pub min_free_ram_mib: u32,
    pub enable_prefix_reuse: u8,
    pub enable_sam_draft: u8,
    pub enable_adaptive_depth: u8,
    pub enable_prefill_repl: u8,
    pub enable_vision: u8,
    pub glp_override_alpha: u8,
    pub reserved_flags: [u8; 2],
    pub glp_alpha: f32,
    pub reserved_pad: u32,
    pub pack_path: *const c_char,
    pub peers: *const c_char,
    pub verbs: *const c_char,
    pub glp_path: *const c_char,
    pub vision_pack_path: *const c_char,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct JanghtCapsC {
    pub abi_version: u32,
    pub struct_size: u32,
    pub max_ctx_len: u32,
    pub kv_pool_tokens: u32,
    pub max_slots: u32,
    pub prefill_replicated: u32,
    pub features: u64,
    pub startup_digest: u64,
    pub cache_namespace_id: u64,
    pub glp_alpha: f32,
    pub glp_steered_layers: u16,
    pub glp_enabled: u8,
    pub glp_active: u8,
    pub glp_hook: u8,
    pub vision_active: u8,
    pub vision_zero_copy: u8,
    pub reserved: u8,
    pub engine_id: [c_char; 64],
}

impl Default for JanghtCapsC {
    fn default() -> Self {
        Self {
            abi_version: 0,
            struct_size: 0,
            max_ctx_len: 0,
            kv_pool_tokens: 0,
            max_slots: 0,
            prefill_replicated: 0,
            features: 0,
            startup_digest: 0,
            cache_namespace_id: 0,
            glp_alpha: 0.0,
            glp_steered_layers: 0,
            glp_enabled: 0,
            glp_active: 0,
            glp_hook: 0,
            vision_active: 0,
            vision_zero_copy: 0,
            reserved: 0,
            engine_id: [0; 64],
        }
    }
}

impl JanghtCapsC {
    pub fn engine_id_str(&self) -> String {
        let bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(self.engine_id.as_ptr() as *const u8, self.engine_id.len())
        };
        let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
        String::from_utf8_lossy(&bytes[..end]).into_owned()
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct JanghtImageC {
    pub patches_f32: *const f32,
    pub vit_h: u32,
    pub vit_w: u32,
    pub llm_h: u32,
    pub llm_w: u32,
    pub span_start: u32,
    pub span_len: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct JanghtRequestC {
    pub request_id: u64,
    pub seed: u64,
    pub cache_salt_hash: u64,
    pub prompt_tokens: *const i32,
    pub prompt_len: usize,
    pub images: *const JanghtImageC,
    pub num_images: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub max_tokens: i32,
    pub reasoning_effort: i32,
    pub cache_breakpoint: u32,
    pub thinking_enabled: u8,
    pub ignore_eos: u8,
    pub bypass_cache: u8,
    pub reserved_flags: [u8; 1],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct JanghtTokenEventC {
    pub request_id: u64,
    pub token_id: i32,
    pub finished: u8,
    pub stop_reason: u8,
    pub from_sam: u8,
    pub reserved: u8,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct JanghtTelemetryC {
    pub steps_total: u64,
    pub draft_tokens_total: u64,
    pub accepted_tokens_total: u64,
    pub sam_accepted_total: u64,
    pub prefix_cache_hits: u64,
    pub prefix_cache_misses: u64,
    pub emitted_tokens_total: u64,
    pub spec_slot_steps_total: u64,
    pub active_slots: u32,
    pub kv_used_tokens: u32,
}

const _: () = {
    assert!(std::mem::size_of::<*const c_void>() == 8);
    assert!(std::mem::size_of::<JanghtConfigC>() == 88);
    assert!(std::mem::align_of::<JanghtConfigC>() == 8);
    assert!(std::mem::size_of::<JanghtCapsC>() == 128);
    assert!(std::mem::align_of::<JanghtCapsC>() == 8);
    assert!(std::mem::size_of::<JanghtImageC>() == 32);
    assert!(std::mem::size_of::<JanghtRequestC>() == 104);
    assert!(std::mem::size_of::<JanghtTokenEventC>() == 16);
    assert!(std::mem::size_of::<JanghtTelemetryC>() == 72);
};

#[derive(Clone, Debug)]
pub struct EngineOpenParams {
    pub lib_path: String,
    pub rank: u32,
    pub world_size: u32,
    pub max_ctx_len: u32,
    pub kv_pool_tokens: u32,
    pub max_slots: u32,
    pub min_free_ram_mib: u32,
    pub enable_prefix_reuse: bool,
    pub enable_sam_draft: bool,
    pub enable_adaptive_depth: bool,
    pub enable_prefill_repl: bool,
    pub enable_vision: bool,
    pub require_vision: bool,
    pub pack_path: Option<String>,
    pub peers: Option<String>,
    pub verbs: Option<String>,
    pub glp_path: Option<String>,
    pub glp_alpha: Option<f32>,
    pub vision_pack_path: Option<String>,
}

#[derive(Clone, Debug)]
pub struct SubmitSpec {
    pub request_id: u64,
    pub seed: u64,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub max_tokens: i32,
    pub reasoning_effort: i32,
    pub thinking_enabled: bool,
    pub cache_salt_hash: u64,
    pub ignore_eos: bool,
    pub bypass_cache: bool,
    pub cache_breakpoint: u32,
}

impl Default for SubmitSpec {
    fn default() -> Self {
        Self {
            request_id: 0,
            seed: 0,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            max_tokens: 1,
            reasoning_effort: 0,
            thinking_enabled: false,
            cache_salt_hash: 0,
            ignore_eos: false,
            bypass_cache: false,
            cache_breakpoint: 0,
        }
    }
}

type FnOpen = unsafe extern "C" fn(*const JanghtConfigC, *mut *mut c_void) -> i32;
type FnClose = unsafe extern "C" fn(*mut c_void);
type FnQueryCaps = unsafe extern "C" fn(*const c_void, *mut JanghtCapsC) -> i32;
type FnSubmit = unsafe extern "C" fn(*mut c_void, *const JanghtRequestC, *mut u32) -> i32;
pub type JanghtLogitMaskCb =
    unsafe extern "C" fn(u64, *const i32, usize, *mut u64, usize, *mut c_void) -> i32;
type FnSubmitConstrained = unsafe extern "C" fn(
    *mut c_void,
    *const JanghtRequestC,
    Option<JanghtLogitMaskCb>,
    *mut c_void,
    *mut u32,
) -> i32;
type FnPromptLogprobs =
    unsafe extern "C" fn(*mut c_void, *const i32, usize, *mut f32, *mut i32, *mut f32) -> i32;
type FnCancel = unsafe extern "C" fn(*mut c_void, u64) -> i32;
type FnAbortAll = unsafe extern "C" fn(*mut c_void) -> i32;
type FnStep = unsafe extern "C" fn(*mut c_void, *mut JanghtTokenEventC, usize, *mut usize) -> i32;
type FnHealthProbe = unsafe extern "C" fn(*mut c_void, u32) -> i32;
type FnReadTelemetry = unsafe extern "C" fn(*const c_void, *mut JanghtTelemetryC) -> i32;
type FnSavedChatBytes = unsafe extern "C" fn(*const c_void) -> u64;

pub struct DynamicEngine {
    // Keep C strings alive for the entire engine lifetime.
    _owned_cstrings: Vec<CString>,
    handle: *mut c_void,
    caps: JanghtCapsC,
    fn_close: FnClose,
    fn_submit: FnSubmit,
    fn_submit_constrained: Option<FnSubmitConstrained>,
    fn_prompt_logprobs: Option<FnPromptLogprobs>,
    fn_cancel: FnCancel,
    fn_abort_all: FnAbortAll,
    fn_step: FnStep,
    fn_health_probe: FnHealthProbe,
    fn_read_telemetry: FnReadTelemetry,
    fn_saved_chat_bytes: Option<FnSavedChatBytes>,
    // Dropped last so `fn_close` runs before the shared library unloads.
    _lib: Library,
}

unsafe impl Send for DynamicEngine {}
unsafe impl Sync for DynamicEngine {}

fn opt_cstr(v: &Option<String>, store: &mut Vec<CString>) -> Result<*const c_char, String> {
    match v {
        Some(s) if !s.is_empty() => {
            let cs = CString::new(s.as_str())
                .map_err(|_| format!("NUL byte in engine string argument '{s}'"))?;
            let ptr = cs.as_ptr();
            store.push(cs);
            Ok(ptr)
        }
        _ => Ok(ptr::null()),
    }
}

pub fn check_live_scaffold_guard(
    engine_id: &str,
    lib_path: &str,
    allow_scaffold: bool,
) -> Result<(), String> {
    if allow_scaffold {
        return Ok(());
    }
    let id_lower = engine_id.trim().to_ascii_lowercase();
    let bad_id = id_lower.is_empty()
        || id_lower.contains("mock")
        || id_lower.contains("bringup")
        || id_lower.contains("scaffold");
    let lib_base = Path::new(lib_path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(lib_path)
        .to_ascii_lowercase();
    let bad_lib = lib_base.contains("mock")
        || lib_base.contains("bringup")
        || lib_base.contains("scaffold");
    if bad_id || bad_lib {
        return Err(format!(
            "refusing to serve mock/scaffold engine (engine_id='{engine_id}', lib='{lib_path}') without --allow-scaffold"
        ));
    }
    Ok(())
}

impl DynamicEngine {
    pub fn open(params: &EngineOpenParams) -> Result<Self, String> {
        if params.vision_pack_path.is_some() && !params.enable_vision {
            return Err("vision_pack_path requires enable_vision".to_string());
        }
        if params.glp_alpha.is_some() && params.glp_path.is_none() {
            return Err("glp_alpha requires glp_path".to_string());
        }
        if let Some(a) = params.glp_alpha {
            if !a.is_finite() || !(0.0..=crate::cli::GLP_ALPHA_MAX).contains(&a) {
                return Err(format!("glp_alpha out of range [0.0, 8.0]: {a}"));
            }
        }

        let lib = unsafe { Library::new(&params.lib_path) }
            .map_err(|e| format!("failed to load '{}': {e}", params.lib_path))?;

        let (
            fn_open,
            fn_close,
            fn_query_caps,
            fn_submit,
            fn_submit_constrained,
            fn_prompt_logprobs,
            fn_cancel,
            fn_abort_all,
            fn_step,
            fn_health_probe,
            fn_read_telemetry,
            fn_saved_chat_bytes,
        ) = unsafe {
            let load_req = |name: &[u8]| -> Result<*const c_void, String> {
                let sym: Symbol<*const c_void> = lib
                    .get(name)
                    .map_err(|e| format!("missing symbol '{}': {e}", CStr::from_bytes_with_nul(name).unwrap().to_string_lossy()))?;
                Ok(*sym)
            };
            let load_opt = |name: &[u8]| -> Option<*const c_void> {
                lib.get::<*const c_void>(name).ok().map(|s| *s)
            };

            let fn_open: FnOpen = std::mem::transmute(load_req(b"janght_engine_open\0")?);
            let fn_close: FnClose = std::mem::transmute(load_req(b"janght_engine_close\0")?);
            let fn_query_caps: FnQueryCaps =
                std::mem::transmute(load_req(b"janght_engine_query_caps\0")?);
            let fn_submit: FnSubmit = std::mem::transmute(load_req(b"janght_engine_submit\0")?);
            let fn_submit_constrained: Option<FnSubmitConstrained> =
                load_opt(b"janght_engine_submit_constrained\0").map(|p| std::mem::transmute(p));
            let fn_prompt_logprobs: Option<FnPromptLogprobs> =
                load_opt(b"janght_engine_prompt_logprobs\0").map(|p| std::mem::transmute(p));
            let fn_cancel: FnCancel = std::mem::transmute(load_req(b"janght_engine_cancel\0")?);
            let fn_abort_all: FnAbortAll =
                std::mem::transmute(load_req(b"janght_engine_abort_all\0")?);
            let fn_step: FnStep = std::mem::transmute(load_req(b"janght_engine_step\0")?);
            let fn_health_probe: FnHealthProbe =
                std::mem::transmute(load_req(b"janght_engine_health_probe\0")?);
            let fn_read_telemetry: FnReadTelemetry =
                std::mem::transmute(load_req(b"janght_engine_read_telemetry\0")?);
            let fn_saved_chat_bytes: Option<FnSavedChatBytes> =
                load_opt(b"janght_engine_saved_chat_bytes\0").map(|p| std::mem::transmute(p));
            (
                fn_open,
                fn_close,
                fn_query_caps,
                fn_submit,
                fn_submit_constrained,
                fn_prompt_logprobs,
                fn_cancel,
                fn_abort_all,
                fn_step,
                fn_health_probe,
                fn_read_telemetry,
                fn_saved_chat_bytes,
            )
        };

        let mut owned = Vec::new();
        let pack_ptr = opt_cstr(&params.pack_path, &mut owned)?;
        let peers_ptr = opt_cstr(&params.peers, &mut owned)?;
        let verbs_ptr = opt_cstr(&params.verbs, &mut owned)?;
        let glp_ptr = opt_cstr(&params.glp_path, &mut owned)?;
        let vpack_ptr = opt_cstr(&params.vision_pack_path, &mut owned)?;

        let cfg = JanghtConfigC {
            abi_version: JANGHT_CAPI_VERSION,
            struct_size: std::mem::size_of::<JanghtConfigC>() as u32,
            rank: params.rank,
            world_size: params.world_size,
            max_ctx_len: params.max_ctx_len,
            kv_pool_tokens: params.kv_pool_tokens,
            max_slots: params.max_slots,
            min_free_ram_mib: params.min_free_ram_mib,
            enable_prefix_reuse: u8::from(params.enable_prefix_reuse),
            enable_sam_draft: u8::from(params.enable_sam_draft),
            enable_adaptive_depth: u8::from(params.enable_adaptive_depth),
            enable_prefill_repl: u8::from(params.enable_prefill_repl),
            enable_vision: u8::from(params.enable_vision),
            glp_override_alpha: u8::from(params.glp_alpha.is_some()),
            reserved_flags: [0, 0],
            glp_alpha: params.glp_alpha.unwrap_or(0.0),
            reserved_pad: 0,
            pack_path: pack_ptr,
            peers: peers_ptr,
            verbs: verbs_ptr,
            glp_path: glp_ptr,
            vision_pack_path: vpack_ptr,
        };

        let mut handle: *mut c_void = ptr::null_mut();
        let rc = unsafe { fn_open(&cfg, &mut handle) };
        if rc != JANGHT_OK || handle.is_null() {
            return Err(format!("janght_engine_open failed (rc={rc})"));
        }

        let mut caps = JanghtCapsC::default();
        let cap_rc = unsafe { fn_query_caps(handle, &mut caps) };
        if cap_rc != JANGHT_OK {
            unsafe { fn_close(handle) };
            return Err(format!("janght_engine_query_caps failed (rc={cap_rc})"));
        }

        let validate = || -> Result<(), String> {
            if caps.abi_version != JANGHT_CAPI_VERSION
                || caps.struct_size != std::mem::size_of::<JanghtCapsC>() as u32
            {
                return Err(format!(
                    "C ABI mismatch: expected v{}/{}B, got v{}/{}B",
                    JANGHT_CAPI_VERSION,
                    std::mem::size_of::<JanghtCapsC>(),
                    caps.abi_version,
                    caps.struct_size
                ));
            }
            if params.glp_path.is_some() {
                if (caps.features & JANGHT_FEAT_GLP_STEERING) == 0
                    || caps.glp_enabled == 0
                    || caps.cache_namespace_id == 0
                {
                    return Err("GLP requested but engine did not confirm isolated GLP namespace".to_string());
                }
            } else if caps.glp_enabled != 0 || caps.glp_active != 0 || caps.cache_namespace_id != 0 {
                return Err("stock mode requested but engine reported unexpected GLP state".to_string());
            }
            if params.enable_vision {
                if params.require_vision
                    && ((caps.features & JANGHT_FEAT_VISION_1214) == 0 || caps.vision_active == 0)
                {
                    return Err("vision requested (--vision) but engine vision tower is inactive".to_string());
                }
            } else if (caps.features & JANGHT_FEAT_VISION_1214) != 0
                || caps.vision_active != 0
                || caps.vision_zero_copy != 0
            {
                return Err("vision disabled but engine reported active vision state".to_string());
            }
            Ok(())
        };

        if let Err(err) = validate() {
            unsafe { fn_close(handle) };
            return Err(err);
        }

        Ok(Self {
            _owned_cstrings: owned,
            handle,
            caps,
            fn_close,
            fn_submit,
            fn_submit_constrained,
            fn_prompt_logprobs,
            fn_cancel,
            fn_abort_all,
            fn_step,
            fn_health_probe,
            fn_read_telemetry,
            fn_saved_chat_bytes,
            _lib: lib,
        })
    }

    pub fn caps(&self) -> &JanghtCapsC {
        &self.caps
    }

    pub fn submit(
        &self,
        spec: &SubmitSpec,
        prompt_tokens: &[i32],
        images: &[JanghtImageC],
    ) -> Result<u32, i32> {
        self.submit_constrained(spec, prompt_tokens, images, None, ptr::null_mut())
    }

    pub fn submit_constrained(
        &self,
        spec: &SubmitSpec,
        prompt_tokens: &[i32],
        images: &[JanghtImageC],
        mask_cb: Option<JanghtLogitMaskCb>,
        mask_ctx: *mut c_void,
    ) -> Result<u32, i32> {
        let req = JanghtRequestC {
            request_id: spec.request_id,
            seed: spec.seed,
            cache_salt_hash: spec.cache_salt_hash,
            prompt_tokens: prompt_tokens.as_ptr(),
            prompt_len: prompt_tokens.len(),
            images: if images.is_empty() {
                ptr::null()
            } else {
                images.as_ptr()
            },
            num_images: images.len(),
            temperature: spec.temperature,
            top_p: spec.top_p,
            top_k: spec.top_k,
            min_p: spec.min_p,
            repetition_penalty: spec.repetition_penalty,
            presence_penalty: spec.presence_penalty,
            frequency_penalty: spec.frequency_penalty,
            max_tokens: spec.max_tokens,
            reasoning_effort: spec.reasoning_effort,
            cache_breakpoint: spec.cache_breakpoint,
            thinking_enabled: u8::from(spec.thinking_enabled),
            ignore_eos: u8::from(spec.ignore_eos),
            bypass_cache: u8::from(spec.bypass_cache),
            reserved_flags: [0],
        };
        let mut cached: u32 = 0;
        let rc = if let (Some(f), Some(_)) = (self.fn_submit_constrained, mask_cb) {
            unsafe { f(self.handle, &req, mask_cb, mask_ctx, &mut cached) }
        } else {
            unsafe { (self.fn_submit)(self.handle, &req, &mut cached) }
        };
        if rc == JANGHT_OK {
            Ok(cached)
        } else {
            Err(rc)
        }
    }

    pub fn prompt_logprobs(
        &self,
        prompt_tokens: &[i32],
    ) -> Result<(Vec<f32>, i32, f32), i32> {
        let Some(f) = self.fn_prompt_logprobs else {
            return Err(JANGHT_ERR_MISSING);
        };
        let mut out_lp = vec![f32::NAN; prompt_tokens.len()];
        let mut next_id: i32 = 0;
        let mut next_lp: f32 = f32::NAN;
        let rc = unsafe {
            f(
                self.handle,
                prompt_tokens.as_ptr(),
                prompt_tokens.len(),
                out_lp.as_mut_ptr(),
                &mut next_id,
                &mut next_lp,
            )
        };
        if rc == JANGHT_OK {
            Ok((out_lp, next_id, next_lp))
        } else {
            Err(rc)
        }
    }

    pub fn cancel(&self, request_id: u64) -> Result<(), i32> {
        let rc = unsafe { (self.fn_cancel)(self.handle, request_id) };
        if rc == JANGHT_OK {
            Ok(())
        } else {
            Err(rc)
        }
    }

    pub fn abort_all(&self) -> Result<(), i32> {
        let rc = unsafe { (self.fn_abort_all)(self.handle) };
        if rc == JANGHT_OK {
            Ok(())
        } else {
            Err(rc)
        }
    }

    pub fn step(&self, buf: &mut [JanghtTokenEventC]) -> Result<usize, i32> {
        let mut count: usize = 0;
        let rc = unsafe { (self.fn_step)(self.handle, buf.as_mut_ptr(), buf.len(), &mut count) };
        if rc == JANGHT_OK {
            Ok(count)
        } else {
            Err(rc)
        }
    }

    pub fn health_probe(&self, timeout_ms: u32) -> Result<(), i32> {
        let rc = unsafe { (self.fn_health_probe)(self.handle, timeout_ms) };
        if rc == JANGHT_OK {
            Ok(())
        } else {
            Err(rc)
        }
    }

    pub fn read_telemetry(&self) -> Result<JanghtTelemetryC, i32> {
        let mut out = JanghtTelemetryC::default();
        let rc = unsafe { (self.fn_read_telemetry)(self.handle, &mut out) };
        if rc == JANGHT_OK {
            Ok(out)
        } else {
            Err(rc)
        }
    }

    pub fn saved_chat_bytes(&self) -> u64 {
        self.fn_saved_chat_bytes
            .map_or(0, |f| unsafe { f(self.handle) })
    }
}

impl Drop for DynamicEngine {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { (self.fn_close)(self.handle) };
            self.handle = ptr::null_mut();
        }
    }
}
