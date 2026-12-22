//! Zero-dependency POSIX `dlopen` FFI bridge to `libds41_fast.{so,dylib}` (`ds41_fast.h` ABI v2).

use std::ffi::{c_char, c_void, CString};

pub const DS41_ABI_VERSION: u32 = 2;
pub const DS41_CAP_VISION_PACK_1214: u64 = 1u64 << 7;
pub const DS41_CAP_WEIGHTLESS_GLP: u64 = 1u64 << 8;
#[allow(dead_code)]
pub const DS41_CAP_SAMPLING_EXT: u64 = 1u64 << 9;
pub const DS41_GLP_ALPHA_MAX: f32 = 8.0;
#[allow(dead_code)]
pub const DS41_GLP_HOOK_NONE: u8 = 0;
#[allow(dead_code)]
pub const DS41_GLP_HOOK_POST_LAYER_RESIDUAL: u8 = 1;
#[allow(dead_code)]
pub const DS41_GLP_HOOK_HC_FOLD_PRE_ENGRAM: u8 = 2;
pub const DS41_OK: i32 = 0;
pub const DS41_ERR_INVALID_ARG: i32 = -1;
pub const DS41_ERR_ADMISSION: i32 = -3;
pub const DS41_ERR_NOT_FOUND: i32 = -4;
pub const DS41_ERR_OOM_FLOOR: i32 = -5;
pub const DS41_ERR_INTERNAL: i32 = -6;

#[repr(C)]
pub struct Ds41InitCfg {
    pub abi_version: u32,
    pub rank: u32,
    pub world_size: u32,
    pub max_model_len: u32,
    pub kv_pool_tokens: u32,
    pub max_slots: u32,
    pub min_free_ram_mib: u32,
    pub reuse_exact: u8,
    pub enable_skeleton_sam: u8,
    pub enable_conf_alloc: u8,
    pub enable_prefill_repl: u8,
    pub pack_path: *const c_char,
    pub peers: *const c_char,
    pub verbs: *const c_char,
    pub glp_path: *const c_char,
    pub vision_pack_path: *const c_char,
    pub glp_alpha: f32,
    pub glp_has_alpha: u8,
    pub enable_vision: u8,
    pub reserved_flags: [u8; 2],
}

#[repr(C)]
pub struct Ds41EngineInfo {
    pub abi_version: u32,
    pub max_model_len: u32,
    pub capabilities: u64,
    pub startup_digest: u64,
    pub cache_namespace_id: u64,
    pub kv_pool_tokens: u32,
    pub max_slots: u32,
    pub prefill_shared_replicated: u32,
    pub glp_alpha: f32,
    pub glp_steered_layers: u16,
    pub glp_enabled: u8,
    pub glp_active: u8,
    pub glp_hook_point: u8,
    pub vision_active: u8,
    pub vision_weights_zero_copy: u8,
    pub info_reserved: u8,
    pub engine_name: [c_char; 64],
}

const _: () = {
    assert!(std::mem::size_of::<Ds41InitCfg>() == 80);
    assert!(std::mem::align_of::<Ds41InitCfg>() == 8);
    assert!(std::mem::offset_of!(Ds41InitCfg, abi_version) == 0);
    assert!(std::mem::offset_of!(Ds41InitCfg, rank) == 4);
    assert!(std::mem::offset_of!(Ds41InitCfg, world_size) == 8);
    assert!(std::mem::offset_of!(Ds41InitCfg, max_model_len) == 12);
    assert!(std::mem::offset_of!(Ds41InitCfg, kv_pool_tokens) == 16);
    assert!(std::mem::offset_of!(Ds41InitCfg, max_slots) == 20);
    assert!(std::mem::offset_of!(Ds41InitCfg, min_free_ram_mib) == 24);
    assert!(std::mem::offset_of!(Ds41InitCfg, reuse_exact) == 28);
    assert!(std::mem::offset_of!(Ds41InitCfg, enable_skeleton_sam) == 29);
    assert!(std::mem::offset_of!(Ds41InitCfg, enable_conf_alloc) == 30);
    assert!(std::mem::offset_of!(Ds41InitCfg, enable_prefill_repl) == 31);
    assert!(std::mem::offset_of!(Ds41InitCfg, pack_path) == 32);
    assert!(std::mem::offset_of!(Ds41InitCfg, peers) == 40);
    assert!(std::mem::offset_of!(Ds41InitCfg, verbs) == 48);
    assert!(std::mem::offset_of!(Ds41InitCfg, glp_path) == 56);
    assert!(std::mem::offset_of!(Ds41InitCfg, vision_pack_path) == 64);
    assert!(std::mem::offset_of!(Ds41InitCfg, glp_alpha) == 72);
    assert!(std::mem::offset_of!(Ds41InitCfg, glp_has_alpha) == 76);
    assert!(std::mem::offset_of!(Ds41InitCfg, enable_vision) == 77);
    assert!(std::mem::offset_of!(Ds41InitCfg, reserved_flags) == 78);

    assert!(std::mem::size_of::<Ds41EngineInfo>() == 120);
    assert!(std::mem::align_of::<Ds41EngineInfo>() == 8);
    assert!(std::mem::offset_of!(Ds41EngineInfo, abi_version) == 0);
    assert!(std::mem::offset_of!(Ds41EngineInfo, max_model_len) == 4);
    assert!(std::mem::offset_of!(Ds41EngineInfo, capabilities) == 8);
    assert!(std::mem::offset_of!(Ds41EngineInfo, startup_digest) == 16);
    assert!(std::mem::offset_of!(Ds41EngineInfo, cache_namespace_id) == 24);
    assert!(std::mem::offset_of!(Ds41EngineInfo, kv_pool_tokens) == 32);
    assert!(std::mem::offset_of!(Ds41EngineInfo, max_slots) == 36);
    assert!(std::mem::offset_of!(Ds41EngineInfo, prefill_shared_replicated) == 40);
    assert!(std::mem::offset_of!(Ds41EngineInfo, glp_alpha) == 44);
    assert!(std::mem::offset_of!(Ds41EngineInfo, glp_steered_layers) == 48);
    assert!(std::mem::offset_of!(Ds41EngineInfo, glp_enabled) == 50);
    assert!(std::mem::offset_of!(Ds41EngineInfo, glp_active) == 51);
    assert!(std::mem::offset_of!(Ds41EngineInfo, glp_hook_point) == 52);
    assert!(std::mem::offset_of!(Ds41EngineInfo, vision_active) == 53);
    assert!(std::mem::offset_of!(Ds41EngineInfo, vision_weights_zero_copy) == 54);
    assert!(std::mem::offset_of!(Ds41EngineInfo, info_reserved) == 55);
    assert!(std::mem::offset_of!(Ds41EngineInfo, engine_name) == 56);
};

#[repr(C)]
#[derive(Debug)]
pub struct Ds41ReqParams {
    pub request_id: u64,
    pub seed: u64,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub max_tokens: i32,
    pub reasoning_effort: i32,
    pub thinking_mode: u8,
}

#[repr(C)]
#[derive(Copy, Clone, Default, Debug)]
pub struct Ds41SubmitOpts {
    pub cache_salt_hash: u64,
    pub ignore_eos: u8,
    pub bypass_cache: u8,
    pub reserved: [u8; 2],
    pub cache_breakpoint: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Ds41SamplingExt {
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
}

impl Default for Ds41SamplingExt {
    fn default() -> Self {
        Self {
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
        }
    }
}

impl Ds41SamplingExt {
    pub fn is_default(&self) -> bool {
        self.min_p == 0.0
            && (self.repetition_penalty == 1.0 || self.repetition_penalty <= 0.0)
            && self.presence_penalty == 0.0
            && self.frequency_penalty == 0.0
    }
}

const _: () = {
    assert!(std::mem::size_of::<Ds41SubmitOpts>() == 16);
    assert!(std::mem::offset_of!(Ds41SubmitOpts, cache_salt_hash) == 0);
    assert!(std::mem::offset_of!(Ds41SubmitOpts, ignore_eos) == 8);
    assert!(std::mem::offset_of!(Ds41SubmitOpts, bypass_cache) == 9);
    assert!(std::mem::offset_of!(Ds41SubmitOpts, cache_breakpoint) == 12);
    assert!(std::mem::size_of::<Ds41SamplingExt>() == 16);
};

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct Ds41ImageInput {
    pub patches_f32: *const f32,
    pub n_vit_h: u32,
    pub n_vit_w: u32,
    pub n_llm_h: u32,
    pub n_llm_w: u32,
    pub span_start: u32,
    pub span_len: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Default, Debug)]
pub struct Ds41StepToken {
    pub request_id: u64,
    pub token_id: i32,
    pub is_finished: u8,
    pub finish_reason: u8,
    pub from_sam: u8,
    pub reserved: u8,
}

#[repr(C)]
#[derive(Copy, Clone, Default, Debug)]
pub struct Ds41Metrics {
    pub steps_total: u64,
    pub draft_tokens_total: u64,
    pub accepted_tokens_total: u64,
    pub sam_accepted_total: u64,
    pub prefix_cache_hits: u64,
    pub prefix_cache_misses: u64,
    pub active_slots: u32,
    pub kv_used_tokens: u32,
    pub emitted_tokens_total: u64,
    pub spec_slot_steps_total: u64,
    /// Not part of the C struct (which keeps its size): filled from the optional ds41_engine_saved_chat_bytes().
    pub saved_chat_bytes: u64,
}

extern "C" {
    fn dlopen(filename: *const c_char, flag: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> i32;
}

const RTLD_NOW: i32 = 2;

type FnCreate = unsafe extern "C" fn(*const Ds41InitCfg, *mut *mut c_void) -> i32;
type FnDestroy = unsafe extern "C" fn(*mut c_void);
type FnInfo = unsafe extern "C" fn(*const c_void, *mut Ds41EngineInfo) -> i32;
type FnSubmit = unsafe extern "C" fn(*mut c_void, *const Ds41ReqParams, *const i32, usize) -> i32;
type FnSubmitEx = unsafe extern "C" fn(
    *mut c_void,
    *const Ds41ReqParams,
    *const i32,
    usize,
    *const Ds41SubmitOpts,
    *mut u32,
) -> i32;
type FnPromptLogprobs = unsafe extern "C" fn(
    *mut c_void,
    *const i32,
    usize,
    *mut f32,
    *mut i32,
    *mut f32,
) -> i32;
type FnSubmitVl = unsafe extern "C" fn(
    *mut c_void,
    *const Ds41ReqParams,
    *const i32,
    usize,
    *const Ds41ImageInput,
    usize,
) -> i32;
type FnSubmitVlEx = unsafe extern "C" fn(
    *mut c_void,
    *const Ds41ReqParams,
    *const i32,
    usize,
    *const Ds41ImageInput,
    usize,
    *const Ds41SubmitOpts,
    *mut u32,
) -> i32;
type FnSubmitExt = unsafe extern "C" fn(
    *mut c_void,
    *const Ds41ReqParams,
    *const i32,
    usize,
    *const Ds41ImageInput,
    usize,
    *const Ds41SubmitOpts,
    *const Ds41SamplingExt,
    *mut u32,
) -> i32;
type FnCancel = unsafe extern "C" fn(*mut c_void, u64) -> i32;
type FnAbortAll = unsafe extern "C" fn(*mut c_void) -> i32;
type FnStep = unsafe extern "C" fn(*mut c_void, *mut Ds41StepToken, usize, *mut usize) -> i32;
type FnHealth = unsafe extern "C" fn(*mut c_void, u32) -> i32;
type FnMetrics = unsafe extern "C" fn(*const c_void, *mut Ds41Metrics) -> i32;
type FnSavedChatBytes = unsafe extern "C" fn(*const c_void) -> u64;

#[derive(Clone, Debug)]
pub struct EngineLoadConfig {
    pub rank: u32,
    pub world_size: u32,
    pub max_model_len: u32,
    pub kv_pool_tokens: u32,
    pub max_slots: u32,
    pub min_free_ram_mib: u32,
    pub reuse_exact: bool,
    pub enable_skeleton_sam: bool,
    pub enable_conf_alloc: bool,
    pub enable_prefill_repl: bool,
    pub pack_path: Option<String>,
    pub peers: Option<String>,
    pub verbs: Option<String>,
    pub glp_path: Option<String>,
    pub glp_alpha: Option<f32>,
    pub enable_vision: bool,
    pub vision_pack_path: Option<String>,
}

impl Default for EngineLoadConfig {
    fn default() -> Self {
        Self {
            rank: 0,
            world_size: 4,
            max_model_len: 1_048_576,
            kv_pool_tokens: 2_097_152,
            max_slots: 64,
            min_free_ram_mib: 8192,
            reuse_exact: true,
            enable_skeleton_sam: true,
            enable_conf_alloc: true,
            enable_prefill_repl: true,
            pack_path: None,
            peers: None,
            verbs: None,
            glp_path: None,
            glp_alpha: None,
            enable_vision: false,
            vision_pack_path: None,
        }
    }
}

pub struct LoadedEngine {
    lib: *mut c_void,
    eng: *mut c_void,
    fn_destroy: FnDestroy,
    fn_info: FnInfo,
    fn_submit: FnSubmit,
    fn_submit_ex: Option<FnSubmitEx>,
    fn_prompt_logprobs: Option<FnPromptLogprobs>,
    fn_submit_vl: FnSubmitVl,
    fn_submit_vl_ex: Option<FnSubmitVlEx>,
    fn_submit_ext: Option<FnSubmitExt>,
    fn_cancel: FnCancel,
    fn_abort_all: FnAbortAll,
    fn_step: FnStep,
    #[allow(dead_code)]
    fn_health: FnHealth,
    fn_metrics: FnMetrics,
    fn_saved_chat_bytes: Option<FnSavedChatBytes>,
    // Keep CString buffers alive across the entire lifetime of `eng` since C/CUDA engines copy Ds41InitCfg by value.
    _pack_path: Option<CString>,
    _peers: Option<CString>,
    _verbs: Option<CString>,
    _glp_path: Option<CString>,
    _vision_pack_path: Option<CString>,
}

unsafe impl Send for LoadedEngine {}
unsafe impl Sync for LoadedEngine {}

impl LoadedEngine {
    #[allow(dead_code)]
    pub fn load(lib_path: &str, max_slots: u32) -> Result<Self, String> {
        let cfg = EngineLoadConfig {
            max_slots,
            ..EngineLoadConfig::default()
        };
        Self::load_with_cfg(lib_path, &cfg)
    }

    pub fn load_with_cfg(lib_path: &str, load_cfg: &EngineLoadConfig) -> Result<Self, String> {
        let cpath = CString::new(lib_path).map_err(|e| format!("invalid --lib path: {e}"))?;
        let c_pack = match &load_cfg.pack_path {
            Some(s) if !s.is_empty() => Some(CString::new(s.as_str()).map_err(|e| format!("invalid --pack path: {e}"))?),
            _ => None,
        };
        let c_peers = match &load_cfg.peers {
            Some(s) if !s.is_empty() => Some(CString::new(s.as_str()).map_err(|e| format!("invalid --peers value: {e}"))?),
            _ => None,
        };
        let c_verbs = match &load_cfg.verbs {
            Some(s) if !s.is_empty() => Some(CString::new(s.as_str()).map_err(|e| format!("invalid --verbs value: {e}"))?),
            _ => None,
        };
        let c_glp = match &load_cfg.glp_path {
            Some(s) if !s.is_empty() => Some(CString::new(s.as_str()).map_err(|e| format!("invalid --glp path: {e}"))?),
            Some(_) => return Err("--glp path must be non-empty".to_string()),
            None => None,
        };
        let (glp_has_alpha, glp_alpha) = match load_cfg.glp_alpha {
            Some(a) => {
                if c_glp.is_none() {
                    return Err("--glp-alpha requires --glp".to_string());
                }
                if !a.is_finite() || !(0.0..=DS41_GLP_ALPHA_MAX).contains(&a) {
                    return Err(format!("invalid --glp-alpha '{a}': expected finite float in 0.0..={DS41_GLP_ALPHA_MAX}"));
                }
                (1u8, if a == 0.0 { 0.0 } else { a })
            }
            None => (0u8, 0.0f32),
        };
        let c_vision_pack = match &load_cfg.vision_pack_path {
            Some(s) if !s.is_empty() => {
                if !load_cfg.enable_vision {
                    return Err("--vision-pack requires --vision".to_string());
                }
                Some(CString::new(s.as_str()).map_err(|e| format!("invalid --vision-pack path: {e}"))?)
            }
            Some(_) => return Err("--vision-pack path must be non-empty".to_string()),
            None => None,
        };

        let lib = unsafe { dlopen(cpath.as_ptr(), RTLD_NOW) };
        if lib.is_null() {
            return Err(format!("dlopen failed for {lib_path}"));
        }
        // RAII guard ensures dlclose() even if any dlsym() fails early
        struct LibGuard(*mut c_void);
        impl Drop for LibGuard {
            fn drop(&mut self) {
                if !self.0.is_null() {
                    unsafe { dlclose(self.0); }
                }
            }
        }
        let mut guard = LibGuard(lib);
        unsafe {
            let sym = |name: &str| -> Result<*mut c_void, String> {
                let cn = CString::new(name).unwrap();
                let p = dlsym(lib, cn.as_ptr());
                if p.is_null() {
                    Err(format!("missing symbol {name}"))
                } else {
                    Ok(p)
                }
            };
            let opt_sym = |name: &str| -> Option<*mut c_void> {
                let cn = CString::new(name).unwrap();
                let p = dlsym(lib, cn.as_ptr());
                if p.is_null() { None } else { Some(p) }
            };
            let fn_create: FnCreate = std::mem::transmute(sym("ds41_engine_create")?);
            let fn_destroy: FnDestroy = std::mem::transmute(sym("ds41_engine_destroy")?);
            let fn_info: FnInfo = std::mem::transmute(sym("ds41_engine_info")?);
            let fn_submit: FnSubmit = std::mem::transmute(sym("ds41_engine_submit")?);
            let fn_submit_ex: Option<FnSubmitEx> =
                opt_sym("ds41_engine_submit_ex").map(|p| std::mem::transmute(p));
            let fn_prompt_logprobs: Option<FnPromptLogprobs> =
                opt_sym("ds41_engine_prompt_logprobs").map(|p| std::mem::transmute(p));
            let fn_submit_vl: FnSubmitVl = std::mem::transmute(sym("ds41_engine_submit_vl")?);
            let fn_submit_vl_ex: Option<FnSubmitVlEx> =
                opt_sym("ds41_engine_submit_vl_ex").map(|p| std::mem::transmute(p));
            let fn_submit_ext: Option<FnSubmitExt> =
                opt_sym("ds41_engine_submit_ext").map(|p| std::mem::transmute(p));
            let fn_cancel: FnCancel = std::mem::transmute(sym("ds41_engine_cancel")?);
            let fn_abort_all: FnAbortAll = std::mem::transmute(sym("ds41_engine_abort_all")?);
            let fn_step: FnStep = std::mem::transmute(sym("ds41_engine_step")?);
            let fn_health: FnHealth = std::mem::transmute(sym("ds41_engine_health_generate")?);
            let fn_metrics: FnMetrics = std::mem::transmute(sym("ds41_engine_metrics")?);
            let fn_saved_chat_bytes: Option<FnSavedChatBytes> =
                opt_sym("ds41_engine_saved_chat_bytes").map(|p| std::mem::transmute(p));

            let cfg = Ds41InitCfg {
                abi_version: DS41_ABI_VERSION,
                rank: load_cfg.rank,
                world_size: load_cfg.world_size,
                max_model_len: load_cfg.max_model_len,
                kv_pool_tokens: load_cfg.kv_pool_tokens,
                max_slots: load_cfg.max_slots,
                min_free_ram_mib: load_cfg.min_free_ram_mib,
                reuse_exact: u8::from(load_cfg.reuse_exact),
                enable_skeleton_sam: u8::from(load_cfg.enable_skeleton_sam),
                enable_conf_alloc: u8::from(load_cfg.enable_conf_alloc),
                enable_prefill_repl: u8::from(load_cfg.enable_prefill_repl),
                pack_path: c_pack.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
                peers: c_peers.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
                verbs: c_verbs.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
                glp_path: c_glp.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
                vision_pack_path: c_vision_pack.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
                glp_alpha,
                glp_has_alpha,
                enable_vision: u8::from(load_cfg.enable_vision),
                reserved_flags: [0u8; 2],
            };
            let mut eng: *mut c_void = std::ptr::null_mut();
            let rc = fn_create(&cfg, &mut eng);
            if rc != DS41_OK || eng.is_null() {
                return Err(format!("ds41_engine_create failed: rc={rc}"));
            }
            // Fail-closed ABI version & GLP activation verification
            let mut info: Ds41EngineInfo = std::mem::zeroed();
            let irc = fn_info(eng, &mut info);
            if irc != DS41_OK || info.abi_version != DS41_ABI_VERSION {
                fn_destroy(eng);
                return Err("ABI version mismatch".to_string());
            }
            if c_glp.is_some() {
                if (info.capabilities & DS41_CAP_WEIGHTLESS_GLP) == 0
                    || info.glp_enabled == 0
                    || info.cache_namespace_id == 0
                {
                    fn_destroy(eng);
                    return Err("engine failed to activate Weightless GLP namespace".to_string());
                }
            } else if info.glp_enabled != 0 || info.glp_active != 0 || info.cache_namespace_id != 0 {
                fn_destroy(eng);
                return Err("engine reported non-stock GLP state while --glp was not requested".to_string());
            }
            if load_cfg.enable_vision {
                if (info.capabilities & DS41_CAP_VISION_PACK_1214) == 0 || info.vision_active == 0 {
                    fn_destroy(eng);
                    return Err("engine failed to activate native 1214 vision".to_string());
                }
            } else if (info.capabilities & DS41_CAP_VISION_PACK_1214) != 0
                || info.vision_active != 0
                || info.vision_weights_zero_copy != 0
            {
                fn_destroy(eng);
                return Err("engine reported active vision state while --vision was not requested".to_string());
            }
            guard.0 = std::ptr::null_mut(); // ownership transferred to LoadedEngine
            Ok(Self {
                lib,
                eng,
                fn_destroy,
                fn_info,
                fn_submit,
                fn_submit_ex,
                fn_prompt_logprobs,
                fn_submit_vl,
                fn_submit_vl_ex,
                fn_submit_ext,
                fn_cancel,
                fn_abort_all,
                fn_step,
                fn_health,
                fn_metrics,
                fn_saved_chat_bytes,
                _pack_path: c_pack,
                _peers: c_peers,
                _verbs: c_verbs,
                _glp_path: c_glp,
                _vision_pack_path: c_vision_pack,
            })
        }
    }

    pub fn info(&self) -> Ds41EngineInfo {
        unsafe {
            let mut info: Ds41EngineInfo = std::mem::zeroed();
            (self.fn_info)(self.eng, &mut info);
            info
        }
    }

    pub fn submit(&self, params: &Ds41ReqParams, prompt: &[i32]) -> i32 {
        unsafe { (self.fn_submit)(self.eng, params, prompt.as_ptr(), prompt.len()) }
    }

    pub fn submit_ex(
        &self,
        params: &Ds41ReqParams,
        prompt: &[i32],
        opts: &Ds41SubmitOpts,
    ) -> Result<u32, i32> {
        if let Some(f) = self.fn_submit_ex {
            let mut cached: u32 = 0;
            let rc = unsafe {
                f(
                    self.eng,
                    params,
                    prompt.as_ptr(),
                    prompt.len(),
                    opts,
                    &mut cached,
                )
            };
            if rc == DS41_OK {
                Ok(cached)
            } else {
                Err(rc)
            }
        } else {
            let rc = self.submit(params, prompt);
            if rc == DS41_OK { Ok(0) } else { Err(rc) }
        }
    }

    pub fn prompt_logprobs(&self, prompt: &[i32]) -> Result<(Vec<f32>, i32, f32), i32> {
        let Some(f) = self.fn_prompt_logprobs else {
            return Err(DS41_ERR_NOT_FOUND);
        };
        if prompt.is_empty() {
            return Err(DS41_ERR_INVALID_ARG);
        }
        let mut lps = vec![f32::NAN; prompt.len()];
        let mut next_tok: i32 = 0;
        let mut next_lp: f32 = f32::NAN;
        let rc = unsafe {
            f(
                self.eng,
                prompt.as_ptr(),
                prompt.len(),
                lps.as_mut_ptr(),
                &mut next_tok,
                &mut next_lp,
            )
        };
        if rc == DS41_OK {
            Ok((lps, next_tok, next_lp))
        } else {
            Err(rc)
        }
    }

    pub fn submit_vl(
        &self,
        params: &Ds41ReqParams,
        prompt: &[i32],
        images: &[Ds41ImageInput],
    ) -> i32 {
        if images.is_empty() {
            return self.submit(params, prompt);
        }
        unsafe {
            (self.fn_submit_vl)(
                self.eng,
                params,
                prompt.as_ptr(),
                prompt.len(),
                images.as_ptr(),
                images.len(),
            )
        }
    }

    #[allow(dead_code)]
    pub fn submit_vl_ex(
        &self,
        params: &Ds41ReqParams,
        prompt: &[i32],
        images: &[Ds41ImageInput],
        opts: &Ds41SubmitOpts,
    ) -> Result<u32, i32> {
        self.submit_ext(params, prompt, images, opts, &Ds41SamplingExt::default())
    }

    pub fn submit_ext(
        &self,
        params: &Ds41ReqParams,
        prompt: &[i32],
        images: &[Ds41ImageInput],
        opts: &Ds41SubmitOpts,
        sampling_ext: &Ds41SamplingExt,
    ) -> Result<u32, i32> {
        if let Some(f) = self.fn_submit_ext {
            let mut cached: u32 = 0;
            let img_ptr = if images.is_empty() { std::ptr::null() } else { images.as_ptr() };
            let rc = unsafe {
                f(
                    self.eng,
                    params,
                    prompt.as_ptr(),
                    prompt.len(),
                    img_ptr,
                    images.len(),
                    opts,
                    sampling_ext,
                    &mut cached,
                )
            };
            if rc == DS41_OK { Ok(cached) } else { Err(rc) }
        } else if images.is_empty() {
            self.submit_ex(params, prompt, opts)
        } else if let Some(f) = self.fn_submit_vl_ex {
            let mut cached: u32 = 0;
            let rc = unsafe {
                f(
                    self.eng,
                    params,
                    prompt.as_ptr(),
                    prompt.len(),
                    images.as_ptr(),
                    images.len(),
                    opts,
                    &mut cached,
                )
            };
            if rc == DS41_OK { Ok(cached) } else { Err(rc) }
        } else {
            let rc = self.submit_vl(params, prompt, images);
            if rc == DS41_OK { Ok(0u32) } else { Err(rc) }
        }
    }

    pub fn cancel(&self, req_id: u64) -> i32 {
        unsafe { (self.fn_cancel)(self.eng, req_id) }
    }

    pub fn abort_all(&self) -> i32 {
        unsafe { (self.fn_abort_all)(self.eng) }
    }

    pub fn step(&self, out: &mut [Ds41StepToken]) -> Result<usize, i32> {
        let mut count: usize = 0;
        let rc = unsafe { (self.fn_step)(self.eng, out.as_mut_ptr(), out.len(), &mut count) };
        if rc == DS41_OK { Ok(count) } else { Err(rc) }
    }

    #[allow(dead_code)]
    pub fn health_generate(&self, timeout_ms: u32) -> i32 {
        unsafe { (self.fn_health)(self.eng, timeout_ms) }
    }

    pub fn metrics(&self) -> Ds41Metrics {
        unsafe {
            let mut m = Ds41Metrics::default();
            (self.fn_metrics)(self.eng, &mut m);
            m.saved_chat_bytes = self.fn_saved_chat_bytes.map_or(0, |f| f(self.eng));
            m
        }
    }
}

impl Drop for LoadedEngine {
    fn drop(&mut self) {
        unsafe {
            (self.fn_destroy)(self.eng);
            dlclose(self.lib);
        }
    }
}
