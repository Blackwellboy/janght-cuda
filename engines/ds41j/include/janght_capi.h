/*
 * janght_capi.h — Clean-room C11/C++17 Engine ABI for janght-cuda (`libds41j.so`).
 *
 * Copyright (c) 2026 Eric / jjang-ai
 * Licensed under the MIT License.
 */
#ifndef JANGHT_CAPI_H
#define JANGHT_CAPI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Monotonic ABI revision negotiated at janght_engine_open() and janght_engine_query_caps(). */
#define JANGHT_CAPI_VERSION 1u

/* Engine capability flags reported in janght_engine_caps_t::features. */
#define JANGHT_FEAT_LOSSLESS_0ULP    (1ULL << 0)
#define JANGHT_FEAT_PREFIX_REUSE     (1ULL << 1)
#define JANGHT_FEAT_DSPARK_DRAFT     (1ULL << 2)
#define JANGHT_FEAT_SAM_DRAFT        (1ULL << 3)
#define JANGHT_FEAT_ADAPTIVE_DEPTH   (1ULL << 4)
#define JANGHT_FEAT_ENGRAM_PREFETCH  (1ULL << 5)
#define JANGHT_FEAT_VISION_1214      (1ULL << 6)
#define JANGHT_FEAT_GLP_STEERING     (1ULL << 7)
#define JANGHT_FEAT_EXT_SAMPLING     (1ULL << 8)

/* Optional GLP steering attachment points (janght_engine_caps_t::glp_hook). */
#define JANGHT_GLP_NONE              0u
#define JANGHT_GLP_POST_RESIDUAL     1u
#define JANGHT_GLP_PRE_ENGRAM_FOLD   2u

/* Per-token terminal stop codes (janght_token_event_t::stop_reason). */
#define JANGHT_STOP_NONE             0u
#define JANGHT_STOP_EOS              1u
#define JANGHT_STOP_LIMIT            2u
#define JANGHT_STOP_CANCELLED        3u

/* Uniform return codes across all C API entry points. */
typedef enum janght_rc_t {
    JANGHT_OK               =  0,
    JANGHT_ERR_BAD_ARG      = -1,
    JANGHT_ERR_ABI_VERSION  = -2,
    JANGHT_ERR_BUSY         = -3,
    JANGHT_ERR_MISSING      = -4,
    JANGHT_ERR_MEMORY_FLOOR = -5,
    JANGHT_ERR_INTERNAL     = -6,
    JANGHT_ERR_ENGRAM       = -7   // word-table read failed: discard the reply, restart the engine
} janght_rc_t;

/* Opaque runtime handle owning CUDA/RDMA/PCIe contexts and optional worker threads. */
typedef struct janght_engine janght_engine_t;

/* Runtime creation parameters passed to janght_engine_open(). */
typedef struct janght_config_t {
    uint32_t    abi_version;           /* must equal JANGHT_CAPI_VERSION */
    uint32_t    struct_size;           /* must equal sizeof(janght_config_t) */
    uint32_t    rank;                  /* 0 <= rank < world_size */
    uint32_t    world_size;            /* 1, 2, or 4 */
    uint32_t    max_ctx_len;           /* maximum context length (up to 1,048,576) */
    uint32_t    kv_pool_tokens;        /* total KV pool capacity in tokens */
    uint32_t    max_slots;             /* concurrent request slots (1..64) */
    uint32_t    min_free_ram_mib;      /* host RAM safety floor in MiB */
    uint8_t     enable_prefix_reuse;   /* 1 = enable exact 0-ULP prefix caching */
    uint8_t     enable_sam_draft;      /* 1 = enable Skeleton SAM copy drafting */
    uint8_t     enable_adaptive_depth; /* 1 = enable confidence-adaptive draft depth */
    uint8_t     enable_prefill_repl;   /* 1 = permit replicated prefill weights */
    uint8_t     enable_vision;         /* 1 = opt-in native 1214 vision encoder */
    uint8_t     glp_override_alpha;    /* 1 = use glp_alpha instead of GGUF default */
    uint8_t     reserved_flags[2];     /* must be 0 */
    float       glp_alpha;             /* optional steering scale in [0.0, 8.0] */
    uint32_t    reserved_pad;          /* must be 0 */
    const char* pack_path;             /* path to rank{r}.ds41j (nullable in mock) */
    const char* peers;                 /* peer endpoints or "pcie:0,1,..." (nullable) */
    const char* verbs;                 /* ConnectX-7 HCA CSV (nullable) */
    const char* glp_path;              /* optional GLP GGUF path (nullable) */
    const char* vision_pack_path;      /* optional external vision pack (nullable) */
} janght_config_t;

/* Engine metadata returned by janght_engine_query_caps(). */
typedef struct janght_engine_caps_t {
    uint32_t abi_version;              /* JANGHT_CAPI_VERSION */
    uint32_t struct_size;              /* sizeof(janght_engine_caps_t) */
    uint32_t max_ctx_len;              /* active context ceiling */
    uint32_t kv_pool_tokens;           /* active KV pool size */
    uint32_t max_slots;                /* active slot count */
    uint32_t prefill_replicated;       /* non-zero if prefill weights replicated */
    uint64_t features;                 /* bitmask of JANGHT_FEAT_* */
    uint64_t startup_digest;           /* 64-bit initialization fingerprint */
    uint64_t cache_namespace_id;       /* 0 = default; non-zero = isolated GLP namespace */
    float    glp_alpha;                /* effective GLP alpha (0.0 when inactive) */
    uint16_t glp_steered_layers;       /* number of layers with GLP directions */
    uint8_t  glp_enabled;              /* 1 if GLP file loaded (even if alpha == 0) */
    uint8_t  glp_active;               /* 1 if alpha > 0 and steered_layers > 0 */
    uint8_t  glp_hook;                 /* JANGHT_GLP_* */
    uint8_t  vision_active;            /* 1 if vision tower is initialized */
    uint8_t  vision_zero_copy;         /* 1 if vision weights bound zero-copy from pack */
    uint8_t  reserved;                 /* 0 */
    char     engine_id[64];            /* NUL-terminated ASCII engine identifier */
} janght_engine_caps_t;

/* Normalized RGB image patch grid for native 1214 VL requests. */
typedef struct janght_image_t {
    const float* patches_f32;          /* [vit_h * vit_w * 588] normalized [-1, 1] CHW 14x14 patches */
    uint32_t     vit_h;                /* patch rows */
    uint32_t     vit_w;                /* patch cols */
    uint32_t     llm_h;                /* aligner token rows = ceil(vit_h / 3) */
    uint32_t     llm_w;                /* aligner token cols = ceil(vit_w / 3) */
    uint32_t     span_start;           /* offset into prompt_tokens where image span begins */
    uint32_t     span_len;             /* llm_h * (llm_w + 1) + 2 */
} janght_image_t;

/* Unified request submission descriptor (text, multimodal, sampling, and prefix-cache controls). */
typedef struct janght_request_t {
    uint64_t              request_id;          /* unique caller-assigned request ID */
    uint64_t              seed;                /* PRNG seed for stochastic sampling */
    uint64_t              cache_salt_hash;     /* 0 = default namespace; non-zero = isolated */
    const int32_t*        prompt_tokens;       /* non-empty prompt token ID sequence */
    size_t                prompt_len;          /* number of tokens in prompt_tokens */
    const janght_image_t* images;              /* optional array of num_images descriptors */
    size_t                num_images;          /* 0 for text-only requests */
    float                 temperature;         /* 0.0 = greedy; > 0.0 = stochastic */
    float                 top_p;               /* (0.0, 1.0] */
    int32_t               top_k;               /* 0 = disabled; > 0 = top-k */
    float                 min_p;               /* [0.0, 1.0]; 0.0 = disabled */
    float                 repetition_penalty;  /* > 0.0; 1.0 = disabled */
    float                 presence_penalty;    /* [-2.0, 2.0]; 0.0 = disabled */
    float                 frequency_penalty;   /* [-2.0, 2.0]; 0.0 = disabled */
    int32_t               max_tokens;          /* maximum tokens to generate (>= 1) */
    int32_t               reasoning_effort;    /* 0 = chat, 1..100 = thinking effort */
    uint32_t              cache_breakpoint;    /* 0 = none; > 0 = explicit checkpoint offset */
    uint8_t               thinking_enabled;    /* 1 = thinking mode, 0 = chat mode */
    uint8_t               ignore_eos;          /* 1 = continue past EOS until max_tokens */
    uint8_t               bypass_cache;        /* 1 = skip prefix-cache lookup and parking */
    uint8_t               reserved_flags[1];   /* must be 0 */
} janght_request_t;

/* Single token emission produced by janght_engine_step(). */
typedef struct janght_token_event_t {
    uint64_t request_id;
    int32_t  token_id;
    uint8_t  finished;     /* 1 if this event terminates the request */
    uint8_t  stop_reason;  /* JANGHT_STOP_* */
    uint8_t  from_sam;     /* 1 if accepted from Skeleton SAM */
    uint8_t  reserved;     /* 0 */
} janght_token_event_t;

/* Cumulative engine counters and live occupancy snapshot. */
typedef struct janght_telemetry_t {
    uint64_t steps_total;
    uint64_t draft_tokens_total;
    uint64_t accepted_tokens_total;
    uint64_t sam_accepted_total;
    uint64_t prefix_cache_hits;
    uint64_t prefix_cache_misses;
    uint64_t emitted_tokens_total;
    uint64_t spec_slot_steps_total;
    uint32_t active_slots;
    uint32_t kv_used_tokens;
} janght_telemetry_t;

#ifdef __cplusplus
static_assert(sizeof(void*) == 8, "janght_capi.h requires a 64-bit platform");
static_assert(sizeof(janght_config_t) == 88, "janght_config_t size mismatch");
static_assert(alignof(janght_config_t) == 8, "janght_config_t alignment mismatch");
static_assert(sizeof(janght_engine_caps_t) == 128, "janght_engine_caps_t size mismatch");
static_assert(alignof(janght_engine_caps_t) == 8, "janght_engine_caps_t alignment mismatch");
static_assert(sizeof(janght_image_t) == 32, "janght_image_t size mismatch");
static_assert(sizeof(janght_request_t) == 104, "janght_request_t size mismatch");
static_assert(sizeof(janght_token_event_t) == 16, "janght_token_event_t size mismatch");
static_assert(sizeof(janght_telemetry_t) == 72, "janght_telemetry_t size mismatch");
#endif

/* Engine lifecycle */
janght_rc_t janght_engine_open(const janght_config_t* cfg, janght_engine_t** out_engine);
void        janght_engine_close(janght_engine_t* engine);
janght_rc_t janght_engine_query_caps(const janght_engine_t* engine, janght_engine_caps_t* out_caps);

/* Optional per-step vocabulary bitmask callback for structured output (JSON Schema FSM).
 * Called on Rank 0 before sampling for a constrained slot.
 * Return non-zero if `out_allowed_bitset` should be applied, 0 for unrestricted passthrough
 * (e.g. while reasoning inside <think>...</think>). */
typedef int (*janght_logit_mask_cb_t)(
    uint64_t       request_id,
    const int32_t* generated_tokens,
    size_t         generated_len,
    uint64_t*      out_allowed_bitset, /* [(vocab_size + 63) / 64] uint64_t words */
    size_t         vocab_size,
    void*          user_ctx
);

/* Request admission, cancellation, and lockstep stepping */
janght_rc_t janght_engine_submit(
    janght_engine_t* engine,
    const janght_request_t* req,
    uint32_t* out_cached_tokens
);
/* Optional constrained submission attaching a per-step vocabulary bitmask callback (ABI-compatible). */
janght_rc_t janght_engine_submit_constrained(
    janght_engine_t* engine,
    const janght_request_t* req,
    janght_logit_mask_cb_t mask_cb,
    void* mask_ctx,
    uint32_t* out_cached_tokens
);
janght_rc_t janght_engine_prompt_logprobs(
    janght_engine_t* engine,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    float* out_logprobs,
    int32_t* out_next_token_id,
    float* out_next_logprob
);
janght_rc_t janght_engine_cancel(janght_engine_t* engine, uint64_t request_id);
janght_rc_t janght_engine_abort_all(janght_engine_t* engine);
janght_rc_t janght_engine_step(
    janght_engine_t* engine,
    janght_token_event_t* out_events,
    size_t max_events,
    size_t* out_count
);

/* Health and telemetry */
janght_rc_t janght_engine_health_probe(janght_engine_t* engine, uint32_t timeout_ms);
janght_rc_t janght_engine_read_telemetry(const janght_engine_t* engine, janght_telemetry_t* out_telemetry);
/* Memory held by finished chats' saved checkpoints, in bytes (optional symbol; PR #38, credit @Blackwellboy). */
uint64_t    janght_engine_saved_chat_bytes(const janght_engine_t* engine);

#ifdef __cplusplus
}
#endif

#endif /* JANGHT_CAPI_H */
