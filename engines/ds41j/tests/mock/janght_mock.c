/*
 * janght_mock.c — Deterministic CPU-only mock implementation of janght_capi.h.
 *
 * Copyright (c) 2026 Eric / jjang-ai
 * Licensed under the MIT License.
 *
 * Produces libjanght_mock.{so,dylib} for running `janght-serve` unit and
 * integration tests without CUDA hardware or model weights.
 */
#define _POSIX_C_SOURCE 200809L
#include "janght_capi.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MOCK_PREFILL_CHUNK 2048u
#define MOCK_TOK_BASE      32
#define MOCK_TOK_RANGE     90 /* printable ASCII 32..121 */
#define MOCK_CACHE_CAP     32u
#define MOCK_SLOT_CAP      64u
#define MOCK_GLP_MAX_ALPHA 8.0f

typedef struct {
    int      in_use;
    int      cancelled;
    uint64_t request_id;
    uint64_t namespace_salt;
    int      bypass_cache;
    int32_t  max_tokens;
    int32_t  generated;
    size_t   prompt_len;
    size_t   prefill_remaining;
    int32_t* prompt_copy;
} mock_slot_t;

typedef struct {
    int      occupied;
    uint64_t namespace_salt;
    size_t   len;
    int32_t* tokens;
} mock_prefix_t;

struct janght_engine {
    pthread_mutex_t      lock;
    janght_engine_caps_t caps;
    uint32_t             max_slots;
    mock_slot_t          slots[MOCK_SLOT_CAP];
    mock_prefix_t        prefixes[MOCK_CACHE_CAP];
    uint32_t             prefix_cursor;
    janght_telemetry_t   stats;
};

static uint64_t fnv1a_update(uint64_t h, const void* ptr, size_t len) {
    const unsigned char* bytes = (const unsigned char*)ptr;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)bytes[i];
        h *= 1099511628211ULL;
    }
    return h;
}

#define FNV1A_OFFSET 14695981039346656037ULL

static int32_t synthetic_token(size_t abs_pos) {
    return MOCK_TOK_BASE + (int32_t)(abs_pos % MOCK_TOK_RANGE);
}

static void release_slot(mock_slot_t* s) {
    free(s->prompt_copy);
    memset(s, 0, sizeof(*s));
}

static mock_slot_t* lookup_slot(janght_engine_t* e, uint64_t rid) {
    for (uint32_t i = 0; i < e->max_slots; ++i) {
        if (e->slots[i].in_use && e->slots[i].request_id == rid) {
            return &e->slots[i];
        }
    }
    return NULL;
}

static size_t match_prefix_cache(const janght_engine_t* e, uint64_t salt, const int32_t* toks, size_t n) {
    size_t best = 0;
    for (uint32_t i = 0; i < MOCK_CACHE_CAP; ++i) {
        const mock_prefix_t* p = &e->prefixes[i];
        if (!p->occupied || p->namespace_salt != salt) continue;
        size_t lim = (p->len < n) ? p->len : n;
        size_t k = 0;
        while (k < lim && p->tokens[k] == toks[k]) ++k;
        if (k > best) best = k;
    }
    return best;
}

static void store_prefix_cache(janght_engine_t* e, uint64_t salt, const int32_t* toks, size_t n) {
    if (n == 0) return;
    for (uint32_t i = 0; i < MOCK_CACHE_CAP; ++i) {
        mock_prefix_t* p = &e->prefixes[i];
        if (p->occupied && p->namespace_salt == salt && p->len == n &&
            memcmp(p->tokens, toks, n * sizeof(int32_t)) == 0) {
            return;
        }
    }
    int32_t* dup = (int32_t*)malloc(n * sizeof(int32_t));
    if (!dup) return;
    memcpy(dup, toks, n * sizeof(int32_t));
    mock_prefix_t* dst = &e->prefixes[e->prefix_cursor];
    e->prefix_cursor = (e->prefix_cursor + 1u) % MOCK_CACHE_CAP;
    free(dst->tokens);
    dst->occupied = 1;
    dst->namespace_salt = salt;
    dst->len = n;
    dst->tokens = dup;
}

/* Minimal GGUF v2/v3 metadata inspector for GLP steering validation tests. */
typedef struct {
    uint8_t  hook;
    float    alpha_default;
    uint16_t steered_layers;
    uint64_t digest;
} mock_glp_t;

static int read_exact(FILE* f, void* dst, size_t n) {
    return fread(dst, 1, n, f) == n;
}

static char* read_gguf_string(FILE* f) {
    uint64_t len = 0;
    if (!read_exact(f, &len, 8) || len > (1u << 20)) return NULL;
    char* s = (char*)malloc((size_t)len + 1u);
    if (!s) return NULL;
    if (len > 0 && !read_exact(f, s, (size_t)len)) {
        free(s);
        return NULL;
    }
    s[len] = '\0';
    return s;
}

static int skip_gguf_value(FILE* f, uint32_t vtype) {
    static const uint8_t fixed_sizes[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (vtype == 8u) {
        char* s = read_gguf_string(f);
        if (!s) return 0;
        free(s);
        return 1;
    }
    if (vtype == 9u) {
        uint32_t elem_type = 0;
        uint64_t count = 0;
        if (!read_exact(f, &elem_type, 4) || !read_exact(f, &count, 8) || count > (1u << 24)) return 0;
        for (uint64_t i = 0; i < count; ++i) {
            if (!skip_gguf_value(f, elem_type)) return 0;
        }
        return 1;
    }
    if (vtype >= sizeof(fixed_sizes) || fixed_sizes[vtype] == 0) return 0;
    return fseek(f, (long)fixed_sizes[vtype], SEEK_CUR) == 0;
}

static int parse_glp_gguf(const char* path, mock_glp_t* out) {
    FILE* f = fopen(path, "rb");
    if (!f) return 0;
    int ok = 0;
    char magic[4];
    uint32_t ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    memset(out, 0, sizeof(*out));
    out->alpha_default = NAN;
    if (!read_exact(f, magic, 4) || memcmp(magic, "GGUF", 4) != 0) goto cleanup;
    if (!read_exact(f, &ver, 4) || ver < 2u || ver > 3u) goto cleanup;
    if (!read_exact(f, &n_tensors, 8) || !read_exact(f, &n_kv, 8) || n_tensors > 4096u || n_kv > 4096u) goto cleanup;
    for (uint64_t i = 0; i < n_kv; ++i) {
        char* key = read_gguf_string(f);
        uint32_t vtype = 0;
        if (!key || !read_exact(f, &vtype, 4)) {
            free(key);
            goto cleanup;
        }
        if (strcmp(key, "glp.hook_point") == 0 && vtype == 8u) {
            char* val = read_gguf_string(f);
            if (!val) { free(key); goto cleanup; }
            if (strcmp(val, "residual_stream_post_layer") == 0) out->hook = JANGHT_GLP_POST_RESIDUAL;
            else if (strcmp(val, "hc_fold_pre_engram") == 0) out->hook = JANGHT_GLP_PRE_ENGRAM_FOLD;
            free(val);
        } else if (strcmp(key, "glp.alpha_default") == 0 && vtype == 6u) {
            if (!read_exact(f, &out->alpha_default, 4)) { free(key); goto cleanup; }
        } else if (!skip_gguf_value(f, vtype)) {
            free(key);
            goto cleanup;
        }
        free(key);
    }
    for (uint64_t i = 0; i < n_tensors; ++i) {
        char* name = read_gguf_string(f);
        uint32_t nd = 0, dtype = 0;
        uint64_t dim = 0, offset = 0;
        if (!name || !read_exact(f, &nd, 4) || nd == 0 || nd > 4u) { free(name); goto cleanup; }
        for (uint32_t d = 0; d < nd; ++d) {
            if (!read_exact(f, &dim, 8)) { free(name); goto cleanup; }
        }
        if (!read_exact(f, &dtype, 4) || !read_exact(f, &offset, 8)) { free(name); goto cleanup; }
        if (strncmp(name, "direction.", 10) == 0) out->steered_layers++;
        free(name);
    }
    if (out->hook == JANGHT_GLP_NONE || isnan(out->alpha_default) || out->steered_layers == 0) goto cleanup;
    if (fseek(f, 0, SEEK_SET) != 0) goto cleanup;
    out->digest = FNV1A_OFFSET;
    unsigned char buf[8192];
    size_t got;
    while ((got = fread(buf, 1, sizeof(buf), f)) > 0) {
        out->digest = fnv1a_update(out->digest, buf, got);
    }
    ok = 1;
cleanup:
    fclose(f);
    return ok;
}

janght_rc_t janght_engine_open(const janght_config_t* cfg, janght_engine_t** out_engine) {
    if (!cfg || !out_engine) return JANGHT_ERR_BAD_ARG;
    *out_engine = NULL;
    if (cfg->abi_version != JANGHT_CAPI_VERSION || cfg->struct_size != sizeof(janght_config_t)) {
        return JANGHT_ERR_ABI_VERSION;
    }
    if (cfg->reserved_flags[0] || cfg->reserved_flags[1] || cfg->reserved_pad != 0u) {
        return JANGHT_ERR_BAD_ARG;
    }
    if (cfg->max_slots == 0u || cfg->max_slots > MOCK_SLOT_CAP) return JANGHT_ERR_BAD_ARG;
    if (cfg->vision_pack_path && !cfg->enable_vision) return JANGHT_ERR_BAD_ARG;
    if (cfg->glp_override_alpha && !cfg->glp_path) return JANGHT_ERR_BAD_ARG;

    mock_glp_t glp;
    memset(&glp, 0, sizeof(glp));
    float eff_alpha = 0.0f;
    if (cfg->glp_path) {
        if (!cfg->glp_path[0] || !parse_glp_gguf(cfg->glp_path, &glp)) return JANGHT_ERR_BAD_ARG;
        eff_alpha = cfg->glp_override_alpha ? cfg->glp_alpha : glp.alpha_default;
        if (!(eff_alpha >= 0.0f && eff_alpha <= MOCK_GLP_MAX_ALPHA)) return JANGHT_ERR_BAD_ARG;
    }

    janght_engine_t* e = (janght_engine_t*)calloc(1, sizeof(*e));
    if (!e) return JANGHT_ERR_INTERNAL;
    pthread_mutex_init(&e->lock, NULL);
    e->max_slots = cfg->max_slots;

    janght_engine_caps_t* c = &e->caps;
    c->abi_version = JANGHT_CAPI_VERSION;
    c->struct_size = sizeof(janght_engine_caps_t);
    c->max_ctx_len = cfg->max_ctx_len ? cfg->max_ctx_len : 1048576u;
    c->kv_pool_tokens = cfg->kv_pool_tokens ? cfg->kv_pool_tokens : c->max_ctx_len;
    c->max_slots = cfg->max_slots;
    c->features = JANGHT_FEAT_LOSSLESS_0ULP | JANGHT_FEAT_EXT_SAMPLING | JANGHT_FEAT_GLP_STEERING;
    if (cfg->enable_prefix_reuse) c->features |= JANGHT_FEAT_PREFIX_REUSE;
    if (cfg->enable_sam_draft) c->features |= JANGHT_FEAT_SAM_DRAFT;
    if (cfg->enable_adaptive_depth) c->features |= JANGHT_FEAT_ADAPTIVE_DEPTH;
    if (cfg->enable_vision) {
        c->features |= JANGHT_FEAT_VISION_1214;
        c->vision_active = 1u;
        c->vision_zero_copy = cfg->vision_pack_path ? 0u : 1u;
    }
    if (cfg->glp_path) {
        c->glp_enabled = 1u;
        c->glp_alpha = eff_alpha;
        c->glp_steered_layers = glp.steered_layers;
        c->glp_active = (eff_alpha > 0.0f && glp.steered_layers > 0u) ? 1u : 0u;
        c->glp_hook = glp.hook;
        uint64_t ns = fnv1a_update(glp.digest, &eff_alpha, sizeof(eff_alpha));
        c->cache_namespace_id = ns ? ns : 1ULL;
    }
    uint64_t h = fnv1a_update(FNV1A_OFFSET, "janght-mock-v1", 14);
    h = fnv1a_update(h, &c->cache_namespace_id, sizeof(c->cache_namespace_id));
    h = fnv1a_update(h, &c->features, sizeof(c->features));
    c->startup_digest = h;
    snprintf(c->engine_id, sizeof(c->engine_id), "%s", "janght-mock-v1");

    *out_engine = e;
    return JANGHT_OK;
}

void janght_engine_close(janght_engine_t* engine) {
    if (!engine) return;
    for (uint32_t i = 0; i < MOCK_SLOT_CAP; ++i) free(engine->slots[i].prompt_copy);
    for (uint32_t i = 0; i < MOCK_CACHE_CAP; ++i) free(engine->prefixes[i].tokens);
    pthread_mutex_destroy(&engine->lock);
    free(engine);
}

janght_rc_t janght_engine_query_caps(const janght_engine_t* engine, janght_engine_caps_t* out_caps) {
    if (!engine || !out_caps) return JANGHT_ERR_BAD_ARG;
    *out_caps = engine->caps;
    return JANGHT_OK;
}

janght_rc_t janght_engine_submit(
    janght_engine_t* engine,
    const janght_request_t* req,
    uint32_t* out_cached_tokens
) {
    if (out_cached_tokens) *out_cached_tokens = 0u;
    if (!engine || !req || !req->prompt_tokens || req->prompt_len == 0) return JANGHT_ERR_BAD_ARG;
    if (req->max_tokens <= 0 || req->reserved_flags[0] != 0u) return JANGHT_ERR_BAD_ARG;
    if (req->num_images > 0 && (!req->images || !engine->caps.vision_active)) return JANGHT_ERR_BAD_ARG;
    if (req->prompt_len > engine->caps.max_ctx_len ||
        (size_t)req->max_tokens > engine->caps.max_ctx_len - req->prompt_len) {
        return JANGHT_ERR_BUSY;
    }

    pthread_mutex_lock(&engine->lock);
    if (lookup_slot(engine, req->request_id) != NULL) {
        pthread_mutex_unlock(&engine->lock);
        return JANGHT_ERR_BAD_ARG;
    }
    mock_slot_t* slot = NULL;
    for (uint32_t i = 0; i < engine->max_slots; ++i) {
        if (!engine->slots[i].in_use) {
            slot = &engine->slots[i];
            break;
        }
    }
    if (!slot) {
        pthread_mutex_unlock(&engine->lock);
        return JANGHT_ERR_BUSY;
    }

    int32_t* copy = (int32_t*)malloc(req->prompt_len * sizeof(int32_t));
    if (!copy) {
        pthread_mutex_unlock(&engine->lock);
        return JANGHT_ERR_INTERNAL;
    }
    memcpy(copy, req->prompt_tokens, req->prompt_len * sizeof(int32_t));

    uint64_t salt = req->cache_salt_hash ^ engine->caps.cache_namespace_id;
    int skip_cache = (req->bypass_cache != 0u) || (req->num_images > 0);
    size_t cached = skip_cache ? 0 : match_prefix_cache(engine, salt, req->prompt_tokens, req->prompt_len);
    if (cached > 0) engine->stats.prefix_cache_hits++;
    else engine->stats.prefix_cache_misses++;

    memset(slot, 0, sizeof(*slot));
    slot->in_use = 1;
    slot->request_id = req->request_id;
    slot->namespace_salt = salt;
    slot->bypass_cache = skip_cache;
    slot->max_tokens = req->max_tokens;
    slot->prompt_len = req->prompt_len;
    slot->prefill_remaining = req->prompt_len - cached;
    slot->prompt_copy = copy;
    if (out_cached_tokens) *out_cached_tokens = (uint32_t)cached;

    pthread_mutex_unlock(&engine->lock);
    return JANGHT_OK;
}

janght_rc_t janght_engine_prompt_logprobs(
    janght_engine_t* engine,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    float* out_logprobs,
    int32_t* out_next_token_id,
    float* out_next_logprob
) {
    if (!engine || !prompt_tokens || prompt_len == 0 || !out_logprobs) return JANGHT_ERR_BAD_ARG;
    const float uniform_lp = -logf((float)MOCK_TOK_RANGE);
    out_logprobs[0] = NAN;
    for (size_t i = 1; i < prompt_len; ++i) out_logprobs[i] = uniform_lp;
    if (out_next_token_id) *out_next_token_id = synthetic_token(prompt_len);
    if (out_next_logprob) *out_next_logprob = uniform_lp;
    return JANGHT_OK;
}

janght_rc_t janght_engine_cancel(janght_engine_t* engine, uint64_t request_id) {
    if (!engine) return JANGHT_ERR_BAD_ARG;
    pthread_mutex_lock(&engine->lock);
    mock_slot_t* s = lookup_slot(engine, request_id);
    if (s) s->cancelled = 1;
    pthread_mutex_unlock(&engine->lock);
    return s ? JANGHT_OK : JANGHT_ERR_MISSING;
}

janght_rc_t janght_engine_abort_all(janght_engine_t* engine) {
    if (!engine) return JANGHT_ERR_BAD_ARG;
    pthread_mutex_lock(&engine->lock);
    for (uint32_t i = 0; i < engine->max_slots; ++i) {
        if (engine->slots[i].in_use) release_slot(&engine->slots[i]);
    }
    pthread_mutex_unlock(&engine->lock);
    return JANGHT_OK;
}

janght_rc_t janght_engine_step(
    janght_engine_t* engine,
    janght_token_event_t* out_events,
    size_t max_events,
    size_t* out_count
) {
    if (!engine || !out_count || (max_events > 0 && !out_events)) return JANGHT_ERR_BAD_ARG;
    size_t emitted = 0;
    pthread_mutex_lock(&engine->lock);
    engine->stats.steps_total++;

    for (uint32_t i = 0; i < engine->max_slots && emitted < max_events; ++i) {
        mock_slot_t* s = &engine->slots[i];
        if (!s->in_use) continue;
        if (s->cancelled) {
            janght_token_event_t ev;
            memset(&ev, 0, sizeof(ev));
            ev.request_id = s->request_id;
            ev.token_id = -1;
            ev.finished = 1u;
            ev.stop_reason = JANGHT_STOP_CANCELLED;
            out_events[emitted++] = ev;
            release_slot(s);
            continue;
        }
        if (s->prefill_remaining > MOCK_PREFILL_CHUNK) {
            s->prefill_remaining -= MOCK_PREFILL_CHUNK;
            continue;
        }
        s->prefill_remaining = 0;
        int32_t tok = synthetic_token(s->prompt_len + (size_t)s->generated);
        s->generated++;
        int done = (s->generated >= s->max_tokens);

        janght_token_event_t ev;
        memset(&ev, 0, sizeof(ev));
        ev.request_id = s->request_id;
        ev.token_id = tok;
        ev.finished = done ? 1u : 0u;
        ev.stop_reason = done ? JANGHT_STOP_LIMIT : JANGHT_STOP_NONE;
        out_events[emitted++] = ev;
        engine->stats.emitted_tokens_total++;

        if (done) {
            if (!s->bypass_cache) {
                store_prefix_cache(engine, s->namespace_salt, s->prompt_copy, s->prompt_len);
            }
            release_slot(s);
        }
    }

    uint32_t active = 0;
    uint32_t kv_used = 0;
    for (uint32_t i = 0; i < engine->max_slots; ++i) {
        if (engine->slots[i].in_use) {
            active++;
            kv_used += (uint32_t)(engine->slots[i].prompt_len + (size_t)engine->slots[i].generated);
        }
    }
    engine->stats.active_slots = active;
    engine->stats.kv_used_tokens = kv_used;
    *out_count = emitted;
    pthread_mutex_unlock(&engine->lock);
    return JANGHT_OK;
}

janght_rc_t janght_engine_health_probe(janght_engine_t* engine, uint32_t timeout_ms) {
    (void)timeout_ms;
    return engine ? JANGHT_OK : JANGHT_ERR_BAD_ARG;
}

janght_rc_t janght_engine_read_telemetry(const janght_engine_t* engine, janght_telemetry_t* out_telemetry) {
    if (!engine || !out_telemetry) return JANGHT_ERR_BAD_ARG;
    pthread_mutex_lock((pthread_mutex_t*)&engine->lock);
    *out_telemetry = engine->stats;
    pthread_mutex_unlock((pthread_mutex_t*)&engine->lock);
    return JANGHT_OK;
}

uint64_t janght_engine_saved_chat_bytes(const janght_engine_t* engine) {
    if (!engine) return 0;
    pthread_mutex_lock((pthread_mutex_t*)&engine->lock);
    uint64_t bytes = 0;
    for (uint32_t i = 0; i < MOCK_CACHE_CAP; ++i) {
        if (engine->prefixes[i].occupied) bytes += (uint64_t)engine->prefixes[i].len * sizeof(int32_t);
    }
    pthread_mutex_unlock((pthread_mutex_t*)&engine->lock);
    return bytes;
}
