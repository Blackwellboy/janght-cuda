#ifndef DS41_FAST_H
#define DS41_FAST_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Fail-closed ABI contract between Rust frontend (ds41-serve) and libds41_fast.{so,dylib}
#define DS41_ABI_VERSION 2u

// Capability bits negotiated at startup
#define DS41_CAP_LOSSLESS_0ULP     (1ULL << 0)
#define DS41_CAP_REUSE_EXACT       (1ULL << 1)
#define DS41_CAP_DSPARK_NATIVE     (1ULL << 2)
#define DS41_CAP_SKELETON_SAM      (1ULL << 3)
#define DS41_CAP_CONF_ROW_ALLOC    (1ULL << 4)
#define DS41_CAP_SHORT_PF_INTERLV  (1ULL << 5)
#define DS41_CAP_ENGRAM_DRAFT_PF   (1ULL << 6)
#define DS41_CAP_VISION_PACK_1214  (1ULL << 7)
#define DS41_CAP_WEIGHTLESS_GLP    (1ULL << 8)
#define DS41_CAP_SAMPLING_EXT      (1ULL << 9)

// Weightless GLP hook points reported in ds41_engine_info_t::glp_hook_point
#define DS41_GLP_HOOK_NONE                0u
#define DS41_GLP_HOOK_POST_LAYER_RESIDUAL 1u
#define DS41_GLP_HOOK_HC_FOLD_PRE_ENGRAM  2u

typedef enum ds41_status_t {
    DS41_OK                = 0,
    DS41_ERR_INVALID_ARG   = -1,
    DS41_ERR_ABI_MISMATCH  = -2,
    DS41_ERR_ADMISSION     = -3,
    DS41_ERR_NOT_FOUND     = -4,
    DS41_ERR_OOM_FLOOR     = -5,
    DS41_ERR_INTERNAL      = -6
} ds41_status_t;

typedef struct ds41_engine_t ds41_engine_t;

typedef struct ds41_init_cfg_t {
    uint32_t    abi_version;         // offset  0 (4 B)
    uint32_t    rank;                // offset  4 (4 B)
    uint32_t    world_size;          // offset  8 (4 B) - must be 4 for TP4 (1 allowed in mock/unit mode)
    uint32_t    max_model_len;       // offset 12 (4 B) - up to 1,048,576
    uint32_t    kv_pool_tokens;      // offset 16 (4 B)
    uint32_t    max_slots;           // offset 20 (4 B) - 1..64
    uint32_t    min_free_ram_mib;    // offset 24 (4 B) - hard floor (default 8192 MiB)
    uint8_t     reuse_exact;         // offset 28 (1 B) - default 1 (lossless KV 2:1 boundary replay)
    uint8_t     enable_skeleton_sam; // offset 29 (1 B) - default 1
    uint8_t     enable_conf_alloc;   // offset 30 (1 B) - default 1
    uint8_t     enable_prefill_repl; // offset 31 (1 B) - auto-gated by worst-rank MemAvailable
    const char* pack_path;           // offset 32 (8 B) - rank{r}.ds41 (nullable in mock)
    const char* peers;               // offset 40 (8 B) - comma-separated IPv4:port (nullable in mock)
    const char* verbs;               // offset 48 (8 B) - ConnectX-7 device list (nullable in mock)
    const char* glp_path;            // offset 56 (8 B) - optional Weightless GLP GGUF v3 path (NULL/empty = OFF)
    const char* vision_pack_path;    // offset 64 (8 B) - optional external vision_1214.ds41 override (NULL = zero-copy from rank0.ds41)
    float       glp_alpha;           // offset 72 (4 B) - alpha override when glp_has_alpha != 0 (ignored when 0)
    uint8_t     glp_has_alpha;       // offset 76 (1 B) - 1 = override file alpha with glp_alpha; 0 = use file alpha
    uint8_t     enable_vision;       // offset 77 (1 B) - 1 = opt-in native 1214 vision; 0 = OFF (zero overhead)
    uint8_t     reserved_flags[2];   // offset 78 (2 B) - must be 0
} ds41_init_cfg_t;

typedef struct ds41_engine_info_t {
    uint32_t abi_version;               // offset  0 (4 B)
    uint32_t max_model_len;             // offset  4 (4 B)
    uint64_t capabilities;              // offset  8 (8 B)
    uint64_t startup_digest;            // offset 16 (8 B)
    uint64_t cache_namespace_id;        // offset 24 (8 B) - 0 = stock lossless; non-zero = isolated GLP (sha256, alpha) namespace
    uint32_t kv_pool_tokens;            // offset 32 (4 B)
    uint32_t max_slots;                 // offset 36 (4 B)
    uint32_t prefill_shared_replicated; // offset 40 (4 B)
    float    glp_alpha;                 // offset 44 (4 B) - effective GLP alpha (0.0f when off/no-op)
    uint16_t glp_steered_layers;        // offset 48 (2 B) - number of layers with GLP directions (0..40)
    uint8_t  glp_enabled;               // offset 50 (1 B) - 1 if --glp file loaded (including alpha == 0.0f), 0 if stock
    uint8_t  glp_active;                // offset 51 (1 B) - 1 if GLP active (effective_alpha > 0 && steered_layers > 0)
    uint8_t  glp_hook_point;            // offset 52 (1 B) - DS41_GLP_HOOK_*
    uint8_t  vision_active;             // offset 53 (1 B) - 1 if opt-in native 1214 vision active & ready
    uint8_t  vision_weights_zero_copy;  // offset 54 (1 B) - 1 if rank 0 bound vision weights zero-copy from rank0.ds41
    uint8_t  info_reserved;             // offset 55 (1 B) - 0
    char     engine_name[64];           // offset 56 (64 B)
} ds41_engine_info_t;

#ifdef __cplusplus
static_assert(sizeof(void*) == 8, "ds41_fast.h ABI v2 requires 64-bit pointers");
static_assert(sizeof(ds41_init_cfg_t) == 80, "ds41_init_cfg_t ABI v2 size mismatch");
static_assert(alignof(ds41_init_cfg_t) == 8, "ds41_init_cfg_t ABI v2 alignment mismatch");
static_assert(offsetof(ds41_init_cfg_t, abi_version) == 0, "abi_version offset");
static_assert(offsetof(ds41_init_cfg_t, rank) == 4, "rank offset");
static_assert(offsetof(ds41_init_cfg_t, world_size) == 8, "world_size offset");
static_assert(offsetof(ds41_init_cfg_t, max_model_len) == 12, "max_model_len offset");
static_assert(offsetof(ds41_init_cfg_t, kv_pool_tokens) == 16, "kv_pool_tokens offset");
static_assert(offsetof(ds41_init_cfg_t, max_slots) == 20, "max_slots offset");
static_assert(offsetof(ds41_init_cfg_t, min_free_ram_mib) == 24, "min_free_ram_mib offset");
static_assert(offsetof(ds41_init_cfg_t, reuse_exact) == 28, "reuse_exact offset");
static_assert(offsetof(ds41_init_cfg_t, enable_skeleton_sam) == 29, "enable_skeleton_sam offset");
static_assert(offsetof(ds41_init_cfg_t, enable_conf_alloc) == 30, "enable_conf_alloc offset");
static_assert(offsetof(ds41_init_cfg_t, enable_prefill_repl) == 31, "enable_prefill_repl offset");
static_assert(offsetof(ds41_init_cfg_t, pack_path) == 32, "pack_path offset");
static_assert(offsetof(ds41_init_cfg_t, peers) == 40, "peers offset");
static_assert(offsetof(ds41_init_cfg_t, verbs) == 48, "verbs offset");
static_assert(offsetof(ds41_init_cfg_t, glp_path) == 56, "glp_path offset");
static_assert(offsetof(ds41_init_cfg_t, vision_pack_path) == 64, "vision_pack_path offset");
static_assert(offsetof(ds41_init_cfg_t, glp_alpha) == 72, "glp_alpha offset");
static_assert(offsetof(ds41_init_cfg_t, glp_has_alpha) == 76, "glp_has_alpha offset");
static_assert(offsetof(ds41_init_cfg_t, enable_vision) == 77, "enable_vision offset");
static_assert(offsetof(ds41_init_cfg_t, reserved_flags) == 78, "reserved_flags offset");

static_assert(sizeof(ds41_engine_info_t) == 120, "ds41_engine_info_t ABI v2 size mismatch");
static_assert(alignof(ds41_engine_info_t) == 8, "ds41_engine_info_t ABI v2 alignment mismatch");
static_assert(offsetof(ds41_engine_info_t, abi_version) == 0, "info abi_version offset");
static_assert(offsetof(ds41_engine_info_t, max_model_len) == 4, "info max_model_len offset");
static_assert(offsetof(ds41_engine_info_t, capabilities) == 8, "info capabilities offset");
static_assert(offsetof(ds41_engine_info_t, startup_digest) == 16, "info startup_digest offset");
static_assert(offsetof(ds41_engine_info_t, cache_namespace_id) == 24, "info cache_namespace_id offset");
static_assert(offsetof(ds41_engine_info_t, kv_pool_tokens) == 32, "info kv_pool_tokens offset");
static_assert(offsetof(ds41_engine_info_t, max_slots) == 36, "info max_slots offset");
static_assert(offsetof(ds41_engine_info_t, prefill_shared_replicated) == 40, "info prefill_shared_replicated offset");
static_assert(offsetof(ds41_engine_info_t, glp_alpha) == 44, "info glp_alpha offset");
static_assert(offsetof(ds41_engine_info_t, glp_steered_layers) == 48, "info glp_steered_layers offset");
static_assert(offsetof(ds41_engine_info_t, glp_enabled) == 50, "info glp_enabled offset");
static_assert(offsetof(ds41_engine_info_t, glp_active) == 51, "info glp_active offset");
static_assert(offsetof(ds41_engine_info_t, glp_hook_point) == 52, "info glp_hook_point offset");
static_assert(offsetof(ds41_engine_info_t, vision_active) == 53, "info vision_active offset");
static_assert(offsetof(ds41_engine_info_t, vision_weights_zero_copy) == 54, "info vision_weights_zero_copy offset");
static_assert(offsetof(ds41_engine_info_t, info_reserved) == 55, "info info_reserved offset");
static_assert(offsetof(ds41_engine_info_t, engine_name) == 56, "info engine_name offset");
#endif

typedef struct ds41_req_params_t {
    uint64_t request_id;
    uint64_t seed;
    float    temperature;
    float    top_p;
    int32_t  top_k;
    int32_t  max_tokens;
    int32_t  reasoning_effort;    // 1..100
    uint8_t  thinking_mode;       // 1 = thinking, 0 = chat
} ds41_req_params_t;

typedef struct ds41_step_token_t {
    uint64_t request_id;
    int32_t  token_id;
    uint8_t  is_finished;
    uint8_t  finish_reason;       // 0=none, 1=eos, 2=length, 3=cancelled
    uint8_t  from_sam;            // 1 if drafted by Skeleton SAM
    uint8_t  reserved;
} ds41_step_token_t;

typedef struct ds41_metrics_t {
    uint64_t steps_total;
    uint64_t draft_tokens_total;
    uint64_t accepted_tokens_total;
    uint64_t sam_accepted_total;
    uint64_t prefix_cache_hits;
    uint64_t prefix_cache_misses;
    uint32_t active_slots;
    uint32_t kv_used_tokens;
    uint64_t emitted_tokens_total;
    uint64_t spec_slot_steps_total;
} ds41_metrics_t;

// Engine lifecycle
ds41_status_t ds41_engine_create(const ds41_init_cfg_t* cfg, ds41_engine_t** out_engine);
void          ds41_engine_destroy(ds41_engine_t* engine);
ds41_status_t ds41_engine_info(const ds41_engine_t* engine, ds41_engine_info_t* out_info);

// Vision image input descriptor for ds41_engine_submit_vl() (v0.7 native 1214 VL).
// `patches_f32` holds [n_vit_h * n_vit_w * 588] normalized [-1, 1] RGB patches (3x14x14).
// `span_start`..`span_start + span_len` in `prompt_tokens` must contain `kImageTokenId` (129264),
// with `span_len == n_llm_h * (n_llm_w + 1) + 2` and `n_llm_{h,w} == ceil(n_vit_{h,w} / 3)`.
typedef struct ds41_image_input_t {
    const float* patches_f32;
    uint32_t     n_vit_h;
    uint32_t     n_vit_w;
    uint32_t     n_llm_h;
    uint32_t     n_llm_w;
    uint32_t     span_start;
    uint32_t     span_len;
} ds41_image_input_t;

// Optional extended submission flags for ds41_engine_submit_ex() (zero-initialized = default).
typedef struct ds41_submit_opts_t {
    uint64_t cache_salt_hash;     // 0 = engine default namespace; non-zero = isolated prefix-cache namespace
    uint8_t  ignore_eos;          // 1 = do not stop on kEosTokenId; generate until max_tokens
    uint8_t  bypass_cache;        // 1 = cache_prompt:false (do not lookup or park into prefix cache)
    uint8_t  reserved[2];         // must be 0
    uint32_t cache_breakpoint;    // 0 = none; >0 = capture exact 0-ULP prefix checkpoint at this token offset
} ds41_submit_opts_t;

#ifdef __cplusplus
static_assert(sizeof(ds41_submit_opts_t) == 16, "ds41_submit_opts_t ABI v2 size mismatch");
static_assert(offsetof(ds41_submit_opts_t, cache_salt_hash) == 0, "opts cache_salt_hash offset");
static_assert(offsetof(ds41_submit_opts_t, ignore_eos) == 8, "opts ignore_eos offset");
static_assert(offsetof(ds41_submit_opts_t, bypass_cache) == 9, "opts bypass_cache offset");
static_assert(offsetof(ds41_submit_opts_t, cache_breakpoint) == 12, "opts cache_breakpoint offset");
#endif

// Request admission & execution (rank-invariant lockstep)
ds41_status_t ds41_engine_submit(
    ds41_engine_t* engine,
    const ds41_req_params_t* params,
    const int32_t* prompt_tokens,
    size_t prompt_len
);
// Extended text submission with per-request cache_salt isolation, ignore_eos, and exact cached_tokens readout.
ds41_status_t ds41_engine_submit_ex(
    ds41_engine_t* engine,
    const ds41_req_params_t* params,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    const ds41_submit_opts_t* opts,
    uint32_t* out_cached_tokens
);
// Exact teacher-forced prompt log-probabilities over full vocabulary (FP64 distributed log-softmax).
// `out_logprobs` must have `prompt_len` floats; `out_logprobs[0]` is NaN and
// `out_logprobs[i]` (i >= 1) is log P(prompt_tokens[i] | prompt_tokens[0..i-1]).
// Optional `out_next_token_id` and `out_next_logprob` receive greedy next token & logprob at the final prompt position.
ds41_status_t ds41_engine_prompt_logprobs(
    ds41_engine_t* engine,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    float* out_logprobs,
    int32_t* out_next_token_id,
    float* out_next_logprob
);
// Multimodal VL submission (delegates directly to ds41_engine_submit when num_images == 0).
ds41_status_t ds41_engine_submit_vl(
    ds41_engine_t* engine,
    const ds41_req_params_t* params,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    const ds41_image_input_t* images,
    size_t num_images
);
// Extended Multimodal VL submission with cache-salt / ignore-eos opts and cached-token output.
ds41_status_t ds41_engine_submit_vl_ex(
    ds41_engine_t* engine,
    const ds41_req_params_t* params,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    const ds41_image_input_t* images,
    size_t num_images,
    const ds41_submit_opts_t* opts,
    uint32_t* out_cached_tokens
);
// Optional extended sampling parameters for ds41_engine_submit_ext() (zero-initialized = no-op defaults).
typedef struct ds41_sampling_ext_t {
    float min_p;                  // offset  0 (4 B): [0, 1]; 0 = disabled
    float repetition_penalty;     // offset  4 (4 B): > 0; 0 or 1.0 = disabled (HF/vLLM prompt+gen)
    float presence_penalty;       // offset  8 (4 B): [-2, 2]; 0 = disabled (OpenAI gen)
    float frequency_penalty;      // offset 12 (4 B): [-2, 2]; 0 = disabled (OpenAI gen)
} ds41_sampling_ext_t;

#ifdef __cplusplus
static_assert(sizeof(ds41_sampling_ext_t) == 16, "ds41_sampling_ext_t ABI v2 size mismatch");
#endif

// Extended Multimodal + Sampling submission (superset of submit_ex and submit_vl_ex).
ds41_status_t ds41_engine_submit_ext(
    ds41_engine_t* engine,
    const ds41_req_params_t* params,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    const ds41_image_input_t* images,
    size_t num_images,
    const ds41_submit_opts_t* opts,
    const ds41_sampling_ext_t* sampling_ext,
    uint32_t* out_cached_tokens
);
ds41_status_t ds41_engine_cancel(ds41_engine_t* engine, uint64_t request_id);
// Terminal abort cleanup: quiesces CUDA work, clears pending vision injection descriptors,
// and immediately frees all active request slabs without requiring another distributed forward.
ds41_status_t ds41_engine_abort_all(ds41_engine_t* engine);

// Advances one lockstep engine iteration (may interleave short prefill + multi-slot verify)
ds41_status_t ds41_engine_step(
    ds41_engine_t* engine,
    ds41_step_token_t* out_tokens,
    size_t max_out_tokens,
    size_t* out_count
);

// Liveness & telemetry
ds41_status_t ds41_engine_health_generate(ds41_engine_t* engine, uint32_t timeout_ms);
ds41_status_t ds41_engine_metrics(const ds41_engine_t* engine, ds41_metrics_t* out_metrics);
// Memory held by finished chats' saved checkpoints, in bytes. A separate call so that ds41_metrics_t keeps its size and a
// ds41-serve built against an older header stays safe with a newer library. Optional for the server: look it up with dlsym.
uint64_t      ds41_engine_saved_chat_bytes(const ds41_engine_t* engine);

#ifdef __cplusplus
}
#endif

#endif // DS41_FAST_H
