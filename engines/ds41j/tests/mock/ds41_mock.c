/*
 * ds41_mock.c - CPU-only mock of the ds41_fast.h C ABI (v2).
 *
 * Builds libds41_mock.{so,dylib}, which the ds41-serve frontend unit tests
 * dlopen from ../build/ (see default_lib_path() in front/src/main.rs).
 * No GPU, CUDA, weights or network needed, so `cargo test` runs on any
 * Linux/macOS box and in CI.
 *
 * Behaviour (deterministic, documented so tests can rely on it):
 *   - engine_name "ds41-fast-mock-v1" (ds41-serve refuses to bind it live
 *     without --allow-scaffold).
 *   - Prefill consumes up to 2048 prompt tokens per slot per step; decode
 *     emits one token per active slot per step.
 *   - Generated token ids are printable ASCII in [32, 121]: the token at
 *     context position p is 32 + (p % 90), independent of seed/sampling,
 *     so concurrent requests can be checked for dropped or swapped tokens. The mock never emits EOS, so requests finish with
 *     finish_reason 2 (length) unless cancelled (3).
 *   - A tiny exact prefix cache (per cache_salt namespace) reports
 *     cached_tokens for replays; bypass_cache skips lookup and parking.
 *   - --glp loads a Weightless GLP GGUF header (glp.hook_point,
 *     glp.alpha_default, direction.<layer> tensors) and fails closed on a
 *     missing/invalid file or an alpha outside [0, 8].
 *
 * Build: cc -O2 -std=c11 -shared -fPIC -I../../include ds41_mock.c -o libds41_mock.so -lpthread -lm
 */
#define _POSIX_C_SOURCE 200809L
#include "ds41_fast.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MOCK_PREFILL_PER_STEP 2048u
#define MOCK_TOKEN_MIN 32
#define MOCK_TOKEN_SPAN 90 /* 32..121 */
#define MOCK_CACHE_ENTRIES 32
#define MOCK_MAX_SLOTS 64u
#define MOCK_GLP_ALPHA_MAX 8.0f /* same bound as DS41_GLP_ALPHA_MAX in front/src/ffi.rs */

typedef struct {
    int      active;
    int      cancelled;
    uint64_t request_id;
    uint64_t salt;
    int      bypass_cache;
    int32_t  max_tokens;
    int32_t  generated;
    size_t   prompt_len;
    size_t   prefill_left;
    int32_t* prompt;
} mock_slot_t;

typedef struct {
    int      used;
    uint64_t salt;
    size_t   len;
    int32_t* tokens;
} mock_cache_entry_t;

struct ds41_engine_t {
    pthread_mutex_t    mu;
    ds41_engine_info_t info;
    uint32_t           max_slots;
    mock_slot_t        slots[MOCK_MAX_SLOTS];
    mock_cache_entry_t cache[MOCK_CACHE_ENTRIES];
    uint32_t           cache_next;
    ds41_metrics_t     m;
};

/* ---------- helpers ---------- */

static uint64_t fnv1a(uint64_t h, const void* data, size_t n) {
    const unsigned char* p = (const unsigned char*)data;
    for (size_t i = 0; i < n; i++) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}
#define FNV_BASIS 14695981039346656037ull

/* Token at absolute context position `pos` (prompt_len + generated so far). */
static int32_t mock_token(size_t pos) {
    return MOCK_TOKEN_MIN + (int32_t)(pos % MOCK_TOKEN_SPAN);
}

static void slot_free(mock_slot_t* s) {
    free(s->prompt);
    memset(s, 0, sizeof(*s));
}

static mock_slot_t* find_slot(ds41_engine_t* e, uint64_t rid) {
    for (uint32_t i = 0; i < e->max_slots; i++)
        if (e->slots[i].active && e->slots[i].request_id == rid) return &e->slots[i];
    return NULL;
}

static uint32_t active_count(const ds41_engine_t* e) {
    uint32_t n = 0;
    for (uint32_t i = 0; i < e->max_slots; i++) n += e->slots[i].active ? 1u : 0u;
    return n;
}

/* Longest parked prefix of `toks` in namespace `salt`. */
static size_t cache_lookup(ds41_engine_t* e, uint64_t salt, const int32_t* toks, size_t n) {
    size_t best = 0;
    for (uint32_t i = 0; i < MOCK_CACHE_ENTRIES; i++) {
        mock_cache_entry_t* c = &e->cache[i];
        if (!c->used || c->salt != salt) continue;
        size_t k = 0, lim = c->len < n ? c->len : n;
        while (k < lim && c->tokens[k] == toks[k]) k++;
        if (k > best) best = k;
    }
    return best;
}

static void cache_park(ds41_engine_t* e, uint64_t salt, const int32_t* toks, size_t n) {
    if (n == 0) return;
    for (uint32_t i = 0; i < MOCK_CACHE_ENTRIES; i++) {
        mock_cache_entry_t* c = &e->cache[i];
        if (c->used && c->salt == salt && c->len == n && memcmp(c->tokens, toks, n * sizeof(int32_t)) == 0)
            return;
    }
    int32_t* copy = (int32_t*)malloc(n * sizeof(int32_t));
    if (!copy) return;
    memcpy(copy, toks, n * sizeof(int32_t));
    mock_cache_entry_t* c = &e->cache[e->cache_next];
    e->cache_next = (e->cache_next + 1) % MOCK_CACHE_ENTRIES;
    free(c->tokens);
    c->used = 1;
    c->salt = salt;
    c->len = n;
    c->tokens = copy;
}

/* ---------- Weightless GLP GGUF header reader ---------- */

typedef struct {
    uint8_t  hook;
    float    alpha;
    uint16_t layers;
    uint64_t file_hash;
} glp_meta_t;

static int rd(FILE* f, void* p, size_t n) { return fread(p, 1, n, f) == n; }

static char* rd_str(FILE* f) {
    uint64_t n;
    if (!rd(f, &n, 8) || n > (1u << 20)) return NULL;
    char* s = (char*)malloc((size_t)n + 1);
    if (!s) return NULL;
    if (n && !rd(f, s, (size_t)n)) { free(s); return NULL; }
    s[n] = 0;
    return s;
}

/* Skips one GGUF value of type `t`; returns 0 on error. */
static int skip_val(FILE* f, uint32_t t) {
    static const uint8_t sz[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (t == 8) { char* s = rd_str(f); if (!s) return 0; free(s); return 1; }
    if (t == 9) {
        uint32_t et; uint64_t cnt;
        if (!rd(f, &et, 4) || !rd(f, &cnt, 8) || cnt > (1u << 24)) return 0;
        for (uint64_t i = 0; i < cnt; i++) if (!skip_val(f, et)) return 0;
        return 1;
    }
    if (t >= sizeof(sz) || sz[t] == 0) return 0;
    return fseek(f, sz[t], SEEK_CUR) == 0;
}

static int load_glp(const char* path, glp_meta_t* out) {
    FILE* f = fopen(path, "rb");
    if (!f) return 0;
    int ok = 0;
    char magic[4];
    uint32_t ver;
    uint64_t n_tensors, n_kv;
    memset(out, 0, sizeof(*out));
    out->alpha = NAN;
    if (!rd(f, magic, 4) || memcmp(magic, "GGUF", 4) != 0) goto done;
    if (!rd(f, &ver, 4) || ver < 2 || ver > 3) goto done;
    if (!rd(f, &n_tensors, 8) || !rd(f, &n_kv, 8) || n_tensors > 4096 || n_kv > 4096) goto done;
    for (uint64_t i = 0; i < n_kv; i++) {
        char* key = rd_str(f);
        uint32_t t;
        if (!key || !rd(f, &t, 4)) { free(key); goto done; }
        if (strcmp(key, "glp.hook_point") == 0 && t == 8) {
            char* v = rd_str(f);
            if (!v) { free(key); goto done; }
            if (strcmp(v, "residual_stream_post_layer") == 0) out->hook = DS41_GLP_HOOK_POST_LAYER_RESIDUAL;
            else if (strcmp(v, "hc_fold_pre_engram") == 0) out->hook = DS41_GLP_HOOK_HC_FOLD_PRE_ENGRAM;
            free(v);
        } else if (strcmp(key, "glp.alpha_default") == 0 && t == 6) {
            if (!rd(f, &out->alpha, 4)) { free(key); goto done; }
        } else if (!skip_val(f, t)) {
            free(key);
            goto done;
        }
        free(key);
    }
    for (uint64_t i = 0; i < n_tensors; i++) {
        char* name = rd_str(f);
        uint32_t nd, type;
        uint64_t dim, off;
        if (!name || !rd(f, &nd, 4) || nd == 0 || nd > 4) { free(name); goto done; }
        for (uint32_t d = 0; d < nd; d++) if (!rd(f, &dim, 8)) { free(name); goto done; }
        if (!rd(f, &type, 4) || !rd(f, &off, 8)) { free(name); goto done; }
        if (strncmp(name, "direction.", 10) == 0) out->layers++;
        free(name);
    }
    if (out->hook == DS41_GLP_HOOK_NONE || isnan(out->alpha) || out->layers == 0) goto done;
    /* Hash the whole file so different GLP files land in different namespaces. */
    if (fseek(f, 0, SEEK_SET) != 0) goto done;
    out->file_hash = FNV_BASIS;
    unsigned char buf[8192];
    size_t got;
    while ((got = fread(buf, 1, sizeof(buf), f)) > 0) out->file_hash = fnv1a(out->file_hash, buf, got);
    ok = 1;
done:
    fclose(f);
    return ok;
}

/* ---------- ABI ---------- */

ds41_status_t ds41_engine_create(const ds41_init_cfg_t* cfg, ds41_engine_t** out_engine) {
    if (!cfg || !out_engine) return DS41_ERR_INVALID_ARG;
    *out_engine = NULL;
    if (cfg->abi_version != DS41_ABI_VERSION) return DS41_ERR_ABI_MISMATCH;
    if (cfg->reserved_flags[0] || cfg->reserved_flags[1]) return DS41_ERR_INVALID_ARG;
    if (cfg->max_slots == 0 || cfg->max_slots > MOCK_MAX_SLOTS) return DS41_ERR_INVALID_ARG;
    if (cfg->vision_pack_path && !cfg->enable_vision) return DS41_ERR_INVALID_ARG;
    if (cfg->glp_has_alpha && !cfg->glp_path) return DS41_ERR_INVALID_ARG;

    glp_meta_t glp;
    memset(&glp, 0, sizeof(glp));
    float alpha = 0.0f;
    if (cfg->glp_path) {
        if (!cfg->glp_path[0] || !load_glp(cfg->glp_path, &glp)) return DS41_ERR_INVALID_ARG;
        alpha = cfg->glp_has_alpha ? cfg->glp_alpha : glp.alpha;
        if (!(alpha >= 0.0f && alpha <= MOCK_GLP_ALPHA_MAX)) return DS41_ERR_INVALID_ARG;
    }

    ds41_engine_t* e = (ds41_engine_t*)calloc(1, sizeof(*e));
    if (!e) return DS41_ERR_INTERNAL;
    pthread_mutex_init(&e->mu, NULL);
    e->max_slots = cfg->max_slots;

    ds41_engine_info_t* in = &e->info;
    in->abi_version = DS41_ABI_VERSION;
    in->max_model_len = cfg->max_model_len ? cfg->max_model_len : 1048576u;
    in->kv_pool_tokens = cfg->kv_pool_tokens ? cfg->kv_pool_tokens : in->max_model_len;
    in->max_slots = cfg->max_slots;
    /* Capabilities advertise what the engine supports; *_active fields say what is on. */
    in->capabilities = DS41_CAP_LOSSLESS_0ULP | DS41_CAP_SAMPLING_EXT | DS41_CAP_WEIGHTLESS_GLP;
    if (cfg->reuse_exact) in->capabilities |= DS41_CAP_REUSE_EXACT;
    if (cfg->enable_skeleton_sam) in->capabilities |= DS41_CAP_SKELETON_SAM;
    if (cfg->enable_conf_alloc) in->capabilities |= DS41_CAP_CONF_ROW_ALLOC;
    if (cfg->enable_vision) {
        in->capabilities |= DS41_CAP_VISION_PACK_1214;
        in->vision_active = 1;
        in->vision_weights_zero_copy = cfg->vision_pack_path ? 0 : 1;
    }
    if (cfg->glp_path) {
        in->glp_enabled = 1;
        in->glp_alpha = alpha;
        in->glp_steered_layers = glp.layers;
        in->glp_active = (alpha > 0.0f && glp.layers > 0) ? 1 : 0;
        in->glp_hook_point = glp.hook;
        uint64_t ns = fnv1a(glp.file_hash, &alpha, sizeof(alpha));
        in->cache_namespace_id = ns ? ns : 1;
    }
    uint64_t d = fnv1a(FNV_BASIS, "ds41-fast-mock-v1", 17);
    d = fnv1a(d, &in->cache_namespace_id, 8);
    d = fnv1a(d, &in->capabilities, 8);
    in->startup_digest = d;
    snprintf(in->engine_name, sizeof(in->engine_name), "%s", "ds41-fast-mock-v1");
    *out_engine = e;
    return DS41_OK;
}

void ds41_engine_destroy(ds41_engine_t* e) {
    if (!e) return;
    for (uint32_t i = 0; i < MOCK_MAX_SLOTS; i++) free(e->slots[i].prompt);
    for (uint32_t i = 0; i < MOCK_CACHE_ENTRIES; i++) free(e->cache[i].tokens);
    pthread_mutex_destroy(&e->mu);
    free(e);
}

ds41_status_t ds41_engine_info(const ds41_engine_t* e, ds41_engine_info_t* out) {
    if (!e || !out) return DS41_ERR_INVALID_ARG;
    *out = e->info;
    return DS41_OK;
}

ds41_status_t ds41_engine_submit_ext(ds41_engine_t* e, const ds41_req_params_t* p,
                                     const int32_t* toks, size_t n,
                                     const ds41_image_input_t* images, size_t num_images,
                                     const ds41_submit_opts_t* opts,
                                     const ds41_sampling_ext_t* sx, uint32_t* out_cached) {
    if (out_cached) *out_cached = 0;
    if (!e || !p || (n > 0 && !toks) || n == 0) return DS41_ERR_INVALID_ARG;
    if (p->max_tokens <= 0) return DS41_ERR_INVALID_ARG;
    if (num_images > 0 && (!images || !e->info.vision_active)) return DS41_ERR_INVALID_ARG;
    if (opts && (opts->reserved[0] || opts->reserved[1])) return DS41_ERR_INVALID_ARG;
    (void)sx;
    if (n > e->info.max_model_len || (size_t)p->max_tokens > e->info.max_model_len - n) return DS41_ERR_ADMISSION;

    pthread_mutex_lock(&e->mu);
    if (find_slot(e, p->request_id)) { pthread_mutex_unlock(&e->mu); return DS41_ERR_INVALID_ARG; }
    mock_slot_t* s = NULL;
    for (uint32_t i = 0; i < e->max_slots; i++) if (!e->slots[i].active) { s = &e->slots[i]; break; }
    if (!s) { pthread_mutex_unlock(&e->mu); return DS41_ERR_ADMISSION; }
    int32_t* copy = (int32_t*)malloc(n * sizeof(int32_t));
    if (!copy) { pthread_mutex_unlock(&e->mu); return DS41_ERR_INTERNAL; }
    memcpy(copy, toks, n * sizeof(int32_t));

    uint64_t salt = (opts ? opts->cache_salt_hash : 0) ^ e->info.cache_namespace_id;
    int bypass = opts ? opts->bypass_cache : 0;
    /* Images make the prompt unique: never serve them from the text cache. */
    size_t cached = (bypass || num_images) ? 0 : cache_lookup(e, salt, toks, n);
    if (cached) e->m.prefix_cache_hits++; else e->m.prefix_cache_misses++;

    memset(s, 0, sizeof(*s));
    s->active = 1;
    s->request_id = p->request_id;
    s->salt = salt;
    s->bypass_cache = bypass || num_images;
    s->max_tokens = p->max_tokens;
    s->prompt = copy;
    s->prompt_len = n;
    s->prefill_left = n - cached;
    if (out_cached) *out_cached = (uint32_t)cached;
    pthread_mutex_unlock(&e->mu);
    return DS41_OK;
}

ds41_status_t ds41_engine_submit(ds41_engine_t* e, const ds41_req_params_t* p,
                                 const int32_t* toks, size_t n) {
    return ds41_engine_submit_ext(e, p, toks, n, NULL, 0, NULL, NULL, NULL);
}

ds41_status_t ds41_engine_submit_ex(ds41_engine_t* e, const ds41_req_params_t* p,
                                    const int32_t* toks, size_t n,
                                    const ds41_submit_opts_t* opts, uint32_t* out_cached) {
    return ds41_engine_submit_ext(e, p, toks, n, NULL, 0, opts, NULL, out_cached);
}

ds41_status_t ds41_engine_submit_vl(ds41_engine_t* e, const ds41_req_params_t* p,
                                    const int32_t* toks, size_t n,
                                    const ds41_image_input_t* images, size_t num_images) {
    return ds41_engine_submit_ext(e, p, toks, n, images, num_images, NULL, NULL, NULL);
}

ds41_status_t ds41_engine_submit_vl_ex(ds41_engine_t* e, const ds41_req_params_t* p,
                                       const int32_t* toks, size_t n,
                                       const ds41_image_input_t* images, size_t num_images,
                                       const ds41_submit_opts_t* opts, uint32_t* out_cached) {
    return ds41_engine_submit_ext(e, p, toks, n, images, num_images, opts, NULL, out_cached);
}

ds41_status_t ds41_engine_prompt_logprobs(ds41_engine_t* e, const int32_t* toks, size_t n,
                                          float* out_lp, int32_t* out_next, float* out_next_lp) {
    if (!e || !toks || n == 0 || !out_lp) return DS41_ERR_INVALID_ARG;
    /* Uniform over the 90 mock tokens: every position costs log(1/90). */
    const float lp = -logf((float)MOCK_TOKEN_SPAN);
    out_lp[0] = NAN;
    for (size_t i = 1; i < n; i++) out_lp[i] = lp;
    if (out_next) *out_next = mock_token(n);
    if (out_next_lp) *out_next_lp = lp;
    return DS41_OK;
}

ds41_status_t ds41_engine_cancel(ds41_engine_t* e, uint64_t rid) {
    if (!e) return DS41_ERR_INVALID_ARG;
    pthread_mutex_lock(&e->mu);
    mock_slot_t* s = find_slot(e, rid);
    if (s) s->cancelled = 1;
    pthread_mutex_unlock(&e->mu);
    return s ? DS41_OK : DS41_ERR_NOT_FOUND;
}

ds41_status_t ds41_engine_abort_all(ds41_engine_t* e) {
    if (!e) return DS41_ERR_INVALID_ARG;
    pthread_mutex_lock(&e->mu);
    for (uint32_t i = 0; i < e->max_slots; i++)
        if (e->slots[i].active) slot_free(&e->slots[i]);
    pthread_mutex_unlock(&e->mu);
    return DS41_OK;
}

ds41_status_t ds41_engine_step(ds41_engine_t* e, ds41_step_token_t* out, size_t max_out, size_t* out_count) {
    if (!e || !out_count || (max_out > 0 && !out)) return DS41_ERR_INVALID_ARG;
    size_t k = 0;
    pthread_mutex_lock(&e->mu);
    e->m.steps_total++;
    for (uint32_t i = 0; i < e->max_slots && k < max_out; i++) {
        mock_slot_t* s = &e->slots[i];
        if (!s->active) continue;
        ds41_step_token_t* t = &out[k];
        memset(t, 0, sizeof(*t));
        t->request_id = s->request_id;
        if (s->cancelled) {
            t->token_id = -1;
            t->is_finished = 1;
            t->finish_reason = 3;
            k++;
            slot_free(s);
            continue;
        }
        if (s->prefill_left > 0) {
            s->prefill_left -= s->prefill_left > MOCK_PREFILL_PER_STEP ? MOCK_PREFILL_PER_STEP : s->prefill_left;
            continue;
        }
        t->token_id = mock_token(s->prompt_len + (size_t)s->generated);
        s->generated++;
        e->m.emitted_tokens_total++;
        if (s->generated >= s->max_tokens) {
            t->is_finished = 1;
            t->finish_reason = 2;
            if (!s->bypass_cache) cache_park(e, s->salt, s->prompt, s->prompt_len);
            slot_free(s);
        }
        k++;
    }
    pthread_mutex_unlock(&e->mu);
    *out_count = k;
    return DS41_OK;
}

ds41_status_t ds41_engine_health_generate(ds41_engine_t* e, uint32_t timeout_ms) {
    (void)timeout_ms;
    return e ? DS41_OK : DS41_ERR_INVALID_ARG;
}

ds41_status_t ds41_engine_metrics(const ds41_engine_t* e, ds41_metrics_t* out) {
    if (!e || !out) return DS41_ERR_INVALID_ARG;
    pthread_mutex_lock((pthread_mutex_t*)&e->mu);
    *out = e->m;
    out->active_slots = active_count(e);
    uint32_t kv = 0;
    for (uint32_t i = 0; i < e->max_slots; i++)
        if (e->slots[i].active) kv += (uint32_t)(e->slots[i].prompt_len - e->slots[i].prefill_left) + (uint32_t)e->slots[i].generated;
    out->kv_used_tokens = kv;
    pthread_mutex_unlock((pthread_mutex_t*)&e->mu);
    return DS41_OK;
}
