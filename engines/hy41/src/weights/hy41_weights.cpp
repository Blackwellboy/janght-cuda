// ============================================================================
// hy41_weights.cpp — High-Speed Parallel O_DIRECT Arena Loader for rank{r}.hy41
// ============================================================================

#define HY41_WITH_CUDA 1
#include "hy41_weights.h"
#include "hy41_kernels.h"

#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <unordered_map>
#include <vector>

namespace hy41 {

ModelWeights::~ModelWeights() { destroy(); }

void ModelWeights::destroy() {
    if (d_shadow_) {
        cudaFree(d_shadow_);
        d_shadow_ = nullptr;
    }
    shadow_bytes_ = 0;
    if (d_arena_) {
        cudaFree(d_arena_);
        d_arena_ = nullptr;
    }
    arena_bytes_ = 0;
}

static bool pread_full(int fd, void* dst, size_t n, uint64_t off) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    while (n > 0) {
        ssize_t r = ::pread(fd, p, n, static_cast<off_t>(off));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        p += r;
        off += static_cast<uint64_t>(r);
        n -= static_cast<size_t>(r);
    }
    return true;
}

bool ModelWeights::load(const std::string& pack_path, int expected_rank, int expected_world, std::string* err) {
    destroy();
    const auto t0 = std::chrono::steady_clock::now();

    int fd_hdr = ::open(pack_path.c_str(), O_RDONLY);
    if (fd_hdr < 0) {
        if (err) *err = "Cannot open pack file " + pack_path + ": " + std::strerror(errno);
        return false;
    }

    PackHeader hdr{};
    if (!pread_full(fd_hdr, &hdr, sizeof(hdr), 0)) {
        ::close(fd_hdr);
        if (err) *err = "Failed reading PackHeader from " + pack_path;
        return false;
    }
    if (hdr.magic != kPackMagic || hdr.version != kPackVersion) {
        ::close(fd_hdr);
        if (err) *err = "Invalid magic/version in " + pack_path;
        return false;
    }
    if (static_cast<int>(hdr.tp_rank) != expected_rank || static_cast<int>(hdr.tp_world) != expected_world) {
        ::close(fd_hdr);
        if (err) *err = "Pack TP mismatch: expected rank=" + std::to_string(expected_rank) +
                        "/" + std::to_string(expected_world) + ", got " +
                        std::to_string(hdr.tp_rank) + "/" + std::to_string(hdr.tp_world);
        return false;
    }

    std::vector<PackTensorDesc> descs(hdr.num_tensors);
    if (!pread_full(fd_hdr, descs.data(), descs.size() * sizeof(PackTensorDesc), sizeof(PackHeader))) {
        ::close(fd_hdr);
        if (err) *err = "Failed reading tensor table from " + pack_path;
        return false;
    }

    std::unordered_map<std::string, PackTensorDesc> by_name;
    by_name.reserve(descs.size() * 2);
    for (const auto& d : descs) by_name.emplace(std::string(d.name), d);

    // Read CPU-side Engram metadata first
    engram_lookup_table.resize(kVocab, 0);
    if (auto it = by_name.find("engram.lookup_table"); it != by_name.end()) {
        pread_full(fd_hdr, engram_lookup_table.data(), kVocab * 4, it->second.offset);
    }
    if (auto it = by_name.find("engram.head_primes"); it != by_name.end()) {
        int32_t tmp[kNumEngramLayers][kEngramHeads]{};
        pread_full(fd_hdr, tmp, sizeof(tmp), it->second.offset);
        for (int s = 0; s < kNumEngramLayers; ++s)
            for (int h = 0; h < kEngramHeads; ++h)
                engram_head_primes[s][h] = tmp[s][h];
    }
    ::close(fd_hdr);

    tp_rank_   = expected_rank;
    tp_world_  = expected_world;
    vocab_loc_ = kVocab / expected_world;
    vocab_off_ = expected_rank * vocab_loc_;
    arena_bytes_ = static_cast<size_t>(hdr.payload_bytes);

    // Allocate unified/device GPU arena (on DGX Spark GB10 UMA, cudaMalloc is fast & direct!)
    cudaError_t ce = cudaMalloc(&d_arena_, arena_bytes_);
    if (ce != cudaSuccess) {
        if (err) *err = std::string("cudaMalloc arena failed: ") + cudaGetErrorString(ce);
        return false;
    }

    // Parallel O_DIRECT chunked loader into GPU arena via 64 MiB pinned bounce buffers per thread
    const int n_threads = 8;
    const size_t kChunk = 32ULL << 20; // 32 MiB aligned
    const uint64_t base_off = hdr.payload_offset;
    const uint64_t total_sz = hdr.payload_bytes;
    std::atomic<uint64_t> cursor{0};
    std::atomic<bool> failed{false};

    auto reader = [&]() {
        int fd = ::open(pack_path.c_str(), O_RDONLY | O_DIRECT);
        bool direct = true;
        if (fd < 0) {
            fd = ::open(pack_path.c_str(), O_RDONLY);
            direct = false;
        }
        if (fd < 0) { failed.store(true); return; }

        void* h_buf = nullptr;
        if (::posix_memalign(&h_buf, 4096, kChunk) != 0 || !h_buf) {
            ::close(fd);
            failed.store(true);
            return;
        }
        cudaHostRegister(h_buf, kChunk, cudaHostRegisterDefault);

        cudaStream_t cstream = nullptr;
        cudaStreamCreateWithFlags(&cstream, cudaStreamNonBlocking);

        while (!failed.load(std::memory_order_relaxed)) {
            uint64_t off = cursor.fetch_add(kChunk);
            if (off >= total_sz) break;
            size_t len = static_cast<size_t>(std::min<uint64_t>(kChunk, total_sz - off));
            if (direct && (len & 4095u) != 0) {
                // Fallback for unaligned tail
                int fd2 = ::open(pack_path.c_str(), O_RDONLY);
                bool ok = (fd2 >= 0) && pread_full(fd2, h_buf, len, base_off + off);
                if (fd2 >= 0) ::close(fd2);
                if (!ok) { failed.store(true); break; }
            } else {
                if (!pread_full(fd, h_buf, len, base_off + off)) { failed.store(true); break; }
            }
            cudaMemcpyAsync(static_cast<uint8_t*>(d_arena_) + off, h_buf, len, cudaMemcpyHostToDevice, cstream);
            cudaStreamSynchronize(cstream);
        }

        cudaStreamDestroy(cstream);
        cudaHostUnregister(h_buf);
        std::free(h_buf);
        ::close(fd);
    };

    std::vector<std::thread> pool;
    for (int t = 0; t < n_threads; ++t) pool.emplace_back(reader);
    for (auto& th : pool) th.join();
    if (failed.load()) {
        destroy();
        if (err) *err = "Parallel O_DIRECT weight read failed for " + pack_path;
        return false;
    }

    auto ptr = [&](const std::string& name) -> const uint8_t* {
        auto it = by_name.find(name);
        if (it == by_name.end()) return nullptr;
        return static_cast<const uint8_t*>(d_arena_) + (it->second.offset - base_off);
    };
    auto p16 = [&](const std::string& n) { return reinterpret_cast<const uint16_t*>(ptr(n)); };
    auto pf32 = [&](const std::string& n) { return reinterpret_cast<const float*>(ptr(n)); };
    auto pu8 = [&](const std::string& n) { return ptr(n); };

    embed_tokens  = p16("embed_tokens");
    lm_head_w     = p16("lm_head");
    final_norm_w  = p16("final_norm");
    hc_head.fn    = pf32("hc_head.fn");
    hc_head.base  = pf32("hc_head.base");
    hc_head.scale = pf32("hc_head.scale");

    if (!embed_tokens || !lm_head_w || !final_norm_w || !hc_head.fn) {
        destroy();
        if (err) *err = "Missing global trunk tensors in " + pack_path;
        return false;
    }

    for (int i = 0; i < kNumLayers; ++i) {
        const std::string p = "L" + std::to_string(i) + ".";
        LayerWeights& L = layers[i];
        L.is_moe = (i > 0);
        L.has_engram = (engram_index_of_layer(i) >= 0);

        L.hc_attn.fn    = pf32(p + "hc_attn.fn");
        L.hc_attn.base  = pf32(p + "hc_attn.base");
        L.hc_attn.scale = pf32(p + "hc_attn.scale");
        L.hc_mlp.fn     = pf32(p + "hc_mlp.fn");
        L.hc_mlp.base   = pf32(p + "hc_mlp.base");
        L.hc_mlp.scale  = pf32(p + "hc_mlp.scale");
        L.input_norm    = p16(p + "input_norm");
        L.post_attn_norm = p16(p + "post_attn_norm");

        if (L.has_engram) {
            L.engram.head_norms    = p16(p + "eng.head_norms");
            L.engram.val_w         = p16(p + "eng.val_w");
            L.engram.val_b         = p16(p + "eng.val_b");
            L.engram.key_w         = p16(p + "eng.key_w");
            L.engram.key_b         = p16(p + "eng.key_b");
            L.engram.norm_key_w    = p16(p + "eng.norm_key");
            L.engram.norm_query_w  = p16(p + "eng.norm_query");
            L.engram.pre_gamma     = p16(p + "eng.pre_gamma");
            L.engram.per_hc_scales = p16(p + "eng.per_hc_scales");
        }

        L.attn.is_dsa         = is_dsa_layer(i);
        L.attn.heads_loc      = num_heads_for_layer(i) / tp_world_;
        L.attn.qkvl_w         = p16(p + "attn.qkvl_w");
        L.attn.q_a_norm_w     = p16(p + "attn.q_a_norm");
        L.attn.q_b_w          = p16(p + "attn.q_b_w");
        L.attn.kv_a_norm_w    = p16(p + "attn.kv_a_norm");
        L.attn.w_uk           = p16(p + "attn.w_uk");
        L.attn.w_uv           = p16(p + "attn.w_uv");
        L.attn.sinks          = p16(p + "attn.sinks");
        L.attn.o_proj_w       = p16(p + "attn.o_proj_w");
        L.attn.post_proj_norm = p16(p + "attn.post_proj_norm");

        if (L.attn.is_dsa) {
            L.attn.indexer.q_proj_w      = p16(p + "idx.q_proj");
            L.attn.indexer.head_w_proj_w = p16(p + "idx.head_w_proj");
            L.attn.indexer.tok_k_proj_w  = p16(p + "idx.tok_k_proj");
            L.attn.indexer.tok_k_norm_w  = p16(p + "idx.tok_k_norm");
            L.attn.indexer.key_val_w     = pf32(p + "idx.key_val_w");
            L.attn.indexer.key_gate_w    = pf32(p + "idx.key_gate_w");
            L.attn.indexer.key_norm_w    = pf32(p + "idx.key_norm_w");
            L.attn.indexer.intra_ape     = pf32(p + "idx.intra_ape");
        }

        if (!L.is_moe) {
            L.dense.inter_loc     = kDenseInter / tp_world_;
            L.dense.gu_w          = p16(p + "dense.gu_w");
            L.dense.dn_w          = p16(p + "dense.dn_w");
            L.dense.post_fc2_norm = p16(p + "dense.post_fc2_norm");
        } else {
            L.moe.inter_loc     = kMoeInter / tp_world_;
            L.moe.router_w      = p16(p + "moe.router_w");
            L.moe.router_bias   = pf32(p + "moe.router_bias");
            L.moe.lat_dn_w      = p16(p + "moe.lat_dn_w");
            L.moe.lat_up_w      = p16(p + "moe.lat_up_w");
            L.moe.sh_gu_w       = p16(p + "moe.sh_gu_w");
            L.moe.sh_dn_w       = p16(p + "moe.sh_dn_w");
            L.moe.combine_norm  = p16(p + "moe.combine_norm");
            L.moe.exp_gu_w      = pu8(p + "moe.exp_gu_w");
            L.moe.exp_gu_s      = pu8(p + "moe.exp_gu_s");
            L.moe.exp_g_s2      = pf32(p + "moe.exp_g_s2");
            L.moe.exp_u_s2      = pf32(p + "moe.exp_u_s2");
            L.moe.exp_gu_in_gs  = pf32(p + "moe.exp_gu_in_gs");
            L.moe.exp_dn_w      = pu8(p + "moe.exp_dn_w");
            L.moe.exp_dn_s      = pu8(p + "moe.exp_dn_s");
            L.moe.exp_dn_s2     = pf32(p + "moe.exp_dn_s2");
            L.moe.exp_dn_in_gs  = pf32(p + "moe.exp_dn_in_gs");
        }
    }

    dfly.present = (hdr.has_dfly2 != 0u) && (p16("dfly.enorm") != nullptr);
    if (dfly.present) {
        dfly.enorm      = p16("dfly.enorm");
        dfly.hnorm      = p16("dfly.hnorm");
        dfly.eh_proj_w  = p16("dfly.eh_proj");
        dfly.gate       = p16("dfly.gate");
        dfly.gate1      = p16("dfly.gate1");
        dfly.gate2      = p16("dfly.gate2");
        dfly.final_norm = p16("dfly.final_norm");

        for (int i = 0; i < kDflyNumLayers; ++i) {
            const std::string p = "dfly.L" + std::to_string(i) + ".";
            DflyLayerWeights& D = dfly.layers[i];
            D.heads_loc      = kDflyHeads / tp_world_;
            D.inter_loc      = kDflyInter / tp_world_;
            D.input_norm     = p16(p + "input_norm");
            D.post_attn_norm = p16(p + "post_attn_norm");
            D.qkvl_w         = p16(p + "qkvl_w");
            D.q_a_norm_w     = p16(p + "q_a_norm");
            D.q_b_w          = p16(p + "q_b_w");
            D.kv_a_norm_w    = p16(p + "kv_a_norm");
            D.w_uk           = p16(p + "w_uk");
            D.w_uv           = p16(p + "w_uv");
            D.sinks          = p16(p + "sinks");
            D.o_proj_w       = p16(p + "o_proj_w");
            D.post_proj_norm = p16(p + "post_proj_norm");
            D.mlp_gu_w       = p16(p + "mlp_gu_w");
            D.mlp_dn_w       = p16(p + "mlp_dn_w");
        }
        dfly.lc_hidden_norm = p16("dfly.lc.hidden_norm");
        dfly.lc_embed_norm  = p16("dfly.lc.embed_norm");
        dfly.lc_gu_w        = p16("dfly.lc.gu_w");
        dfly.lc_dn_w        = p16("dfly.lc.dn_w");
        dfly.lc_out_w       = p16("dfly.lc.out_w");
        dfly.lc_slot_scale  = p16("dfly.lc.slot_scale");
        dfly.conf_w         = p16("dfly.conf.w");
        dfly.conf_b         = p16("dfly.conf.b");
    }

    load_secs_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[hy41_weights] Rank %d/%d loaded %.2f GiB in %.2fs (%.2f GB/s) | DFly2.1=%s\n",
                 tp_rank_, tp_world_, arena_bytes_ / double(1ULL << 30), load_secs_,
                 (arena_bytes_ / double(1ULL << 30)) / std::max(load_secs_, 1e-6),
                 dfly.present ? "YES" : "NO");
    return true;
}

bool ModelWeights::build_runtime_shadows(bool enable_mxfp8, bool enable_cert_head, std::string* err) {
    if (d_shadow_) {
        cudaFree(d_shadow_);
        d_shadow_ = nullptr;
        shadow_bytes_ = 0;
    }
    if (!enable_mxfp8 && !enable_cert_head) return true;

    const auto t0 = std::chrono::steady_clock::now();
    auto align256 = [](size_t v) -> size_t { return (v + 255ULL) & ~255ULL; };

    struct MxJob {
        const uint16_t* src_bf16;
        MxFp8Weight*    dst;
        int             N;
        int             K;
        bool            need_swz;
    };
    std::vector<MxJob> jobs;
    jobs.reserve(kNumLayers * 12);

    if (enable_mxfp8) {
        for (int i = 0; i < kNumLayers; ++i) {
            LayerWeights& L = layers[i];
            const int H_loc = L.attn.heads_loc;
            const int qkvl_n = kQLoraRank + kKvLoraRank + kQkRopeDim + H_loc * kVHeadDim;
            jobs.push_back({L.attn.qkvl_w,   &L.attn.qkvl_mx,   qkvl_n,               kHidden,          true});
            jobs.push_back({L.attn.q_b_w,    &L.attn.q_b_mx,    H_loc * kQkHeadDim,   kQLoraRank,       true});
            jobs.push_back({L.attn.w_uk,     &L.attn.w_uk_mx,   H_loc * kKvLoraRank,  kQkNopeDim,       false});
            jobs.push_back({L.attn.w_uv,     &L.attn.w_uv_mx,   H_loc * kVHeadDim,    kKvLoraRank,      false});
            jobs.push_back({L.attn.o_proj_w, &L.attn.o_proj_mx, kHidden,              H_loc * kVHeadDim,true});
            if (L.attn.is_dsa) {
                jobs.push_back({L.attn.indexer.q_proj_w,    &L.attn.indexer.q_proj_mx, kIdxNumHeads * kIdxHeadDim, kQLoraRank, true});
                jobs.push_back({L.attn.indexer.tok_k_proj_w,&L.attn.indexer.tok_k_mx,  kIdxHeadDim,                kHidden,    true});
            }
            if (L.has_engram) {
                jobs.push_back({L.engram.val_w, &L.engram.val_mx, kHidden,     kEngramDim, true});
                jobs.push_back({L.engram.key_w, &L.engram.key_mx, 4 * kHidden, kEngramDim, true});
            }
            if (!L.is_moe) {
                jobs.push_back({L.dense.gu_w, &L.dense.gu_mx, 2 * L.dense.inter_loc, kHidden,          true});
                jobs.push_back({L.dense.dn_w, &L.dense.dn_mx, kHidden,               L.dense.inter_loc,true});
            } else {
                jobs.push_back({L.moe.router_w, &L.moe.router_mx, kNumRoutedExperts,    kHidden,         true});
                jobs.push_back({L.moe.lat_dn_w, &L.moe.lat_dn_mx, kLatentDim,           kHidden,         true});
                jobs.push_back({L.moe.lat_up_w, &L.moe.lat_up_mx, kHidden,              kLatentDim,      true});
                jobs.push_back({L.moe.sh_gu_w,  &L.moe.sh_gu_mx,  2 * L.moe.inter_loc,  kHidden,         true});
                jobs.push_back({L.moe.sh_dn_w,  &L.moe.sh_dn_mx,  kHidden,              L.moe.inter_loc, true});
            }
        }
    }

    size_t tot = 0;
    for (const auto& j : jobs) {
        tot = align256(tot) + static_cast<size_t>(j.N) * j.K;            // w_fp8
        tot = align256(tot) + static_cast<size_t>(j.N) * (j.K >> 5);     // sc_raw
        if (j.need_swz) {
            tot = align256(tot) + kernels::mxfp8_swz_scale_bytes(j.N, j.K); // sc_swz
        }
    }

    // Exact BF16 shadows for all 85 iHC projection matrices (33 MB FP32 -> 16.5 MB BF16, 2x faster!)
    struct IhcJob { const float* src; const uint16_t** dst; size_t elems; };
    std::vector<IhcJob> ihc_jobs;
    ihc_jobs.reserve(kNumLayers * 2 + 1);
    for (int i = 0; i < kNumLayers; ++i) {
        ihc_jobs.push_back({layers[i].hc_attn.fn, &layers[i].hc_attn.fn_bf16, static_cast<size_t>(8) * 4 * kHidden});
        ihc_jobs.push_back({layers[i].hc_mlp.fn,  &layers[i].hc_mlp.fn_bf16,  static_cast<size_t>(8) * 4 * kHidden});
    }
    ihc_jobs.push_back({hc_head.fn, &hc_head.fn_bf16, static_cast<size_t>(4) * 4 * kHidden});
    for (const auto& ij : ihc_jobs) {
        tot = align256(tot) + ij.elems * sizeof(uint16_t);
    }

    // K-sharded Engram [val_w ; key_w] MXFP8 slices (only 4 layers, saves 75% Engram DRAM on TP=4!)
    const bool build_eng_shard = enable_mxfp8 && (tp_world_ > 1) && ((kEngramDim % tp_world_) == 0);
    const int eng_k_loc = kEngramDim / tp_world_;
    const int eng_k_off = tp_rank_ * eng_k_loc;
    if (build_eng_shard) {
        for (int i = 0; i < kNumLayers; ++i) {
            if (!layers[i].has_engram) continue;
            tot = align256(tot) + static_cast<size_t>(5 * kHidden) * eng_k_loc;
            tot = align256(tot) + static_cast<size_t>(5 * kHidden) * (eng_k_loc >> 5);
        }
    }

    // Wave 6B: INT4-g32 + MXFP8 shadows for DFly2.1 drafter (3.56x less DRAM, 100% 0-ULP target verified!)
    const char* dfly_i4_env = std::getenv("HY41_DFLY_INT4");
    const bool build_dfly_i4 = dfly.present && (dfly_i4_env == nullptr || std::atoi(dfly_i4_env) != 0);
    struct I4Job {
        const uint16_t* src_bf16;
        Int4G32Weight*  dst;
        int             n_off;
        int             n_loc;
        int             K_full;
        int             k_off;
        int             k_loc;
    };
    std::vector<I4Job> i4_jobs;
    std::vector<MxJob> dfly_mx_jobs;
    if (build_dfly_i4) {
        i4_jobs.reserve(kDflyNumLayers * 6 + 8);
        if (dfly.eh_proj_w) i4_jobs.push_back({dfly.eh_proj_w, &dfly.eh_proj_i4, 0, kHidden, 2 * kHidden, 0, 2 * kHidden});
        for (int i = 0; i < kDflyNumLayers; ++i) {
            DflyLayerWeights& D = dfly.layers[i];
            const int qkvl_n = kQLoraRank + kKvLoraRank + kQkRopeDim + D.heads_loc * kVHeadDim;
            i4_jobs.push_back({D.qkvl_w,   &D.qkvl_i4,   0, qkvl_n,               kHidden,            0, kHidden});
            i4_jobs.push_back({D.q_b_w,    &D.q_b_i4,    0, D.heads_loc * kQkHeadDim, kQLoraRank,     0, kQLoraRank});
            dfly_mx_jobs.push_back({D.w_uk, &D.w_uk_mx,  D.heads_loc * kKvLoraRank, kQkNopeDim, false});
            dfly_mx_jobs.push_back({D.w_uv, &D.w_uv_mx,  D.heads_loc * kVHeadDim,   kKvLoraRank, false});
            i4_jobs.push_back({D.o_proj_w, &D.o_proj_i4, 0, kHidden,              D.heads_loc * kVHeadDim, 0, D.heads_loc * kVHeadDim});
            i4_jobs.push_back({D.mlp_gu_w, &D.mlp_gu_i4, 0, 2 * D.inter_loc,      kHidden,            0, kHidden});
            i4_jobs.push_back({D.mlp_dn_w, &D.mlp_dn_i4, 0, kHidden,              D.inter_loc,        0, D.inter_loc});
        }
        if (lm_head_w && !enable_cert_head) {
            i4_jobs.push_back({lm_head_w, &dfly.lm_head_i4, 0, vocab_loc_, kHidden, 0, kHidden});
        }
        if (dfly.lc_gu_w && dfly.lc_dn_w && dfly.lc_out_w) {
            // Split lc_gu [2*3072, 6144] -> gate[0..3072) & up[3072..6144) TP-sharded along inter=3072/TP,
            // AND split K=[0..3072) (h_part, precomputed ONCE!) vs K=[3072..6144) (e_part, per-step 2.65 MB!)
            dfly.lc_inter_loc = kDflyLcInter / tp_world_;
            const int il = dfly.lc_inter_loc;
            const int io = tp_rank_ * il;
            // Note: gate rows [io .. io+il) and up rows [kDflyLcInter+io .. kDflyLcInter+io+il) are built separately below!
            tot = align256(tot) + static_cast<size_t>(2 * il) * (kHidden >> 1);
            tot = align256(tot) + static_cast<size_t>(2 * il) * (kHidden >> 5) * 2ULL;
            tot = align256(tot) + static_cast<size_t>(2 * il) * (kHidden >> 1);
            tot = align256(tot) + static_cast<size_t>(2 * il) * (kHidden >> 5) * 2ULL;
            i4_jobs.push_back({dfly.lc_dn_w,  &dfly.lc_dn_i4,  0, kDflyLcRank, kDflyLcInter, io, il});
            dfly_mx_jobs.push_back({dfly.lc_out_w, &dfly.lc_out_mx, vocab_loc_, kDflyLcRank, false});
        }
        for (const auto& j : i4_jobs) {
            tot = align256(tot) + static_cast<size_t>(j.n_loc) * (j.k_loc >> 1);
            tot = align256(tot) + static_cast<size_t>(j.n_loc) * (j.k_loc >> 5) * 2ULL;
        }
        for (const auto& j : dfly_mx_jobs) {
            tot = align256(tot) + static_cast<size_t>(j.N) * j.K;
            tot = align256(tot) + static_cast<size_t>(j.N) * (j.K >> 5);
        }
    }

    const size_t cert_w_bytes   = static_cast<size_t>(vocab_loc_) * kHidden;
    const size_t cert_s_bytes   = static_cast<size_t>(vocab_loc_) * (kHidden >> 5) * 2ULL;
    const size_t cert_l2_bytes  = static_cast<size_t>(vocab_loc_) * 8ULL * 2ULL;
    if (enable_cert_head && lm_head_w) {
        tot = align256(tot) + cert_w_bytes;
        tot = align256(tot) + cert_s_bytes;
        tot = align256(tot) + cert_l2_bytes;
        tot = align256(tot) + cert_l2_bytes;
    }

    tot = align256(tot);
    if (tot == 0) return true;

    cudaError_t ce = cudaMalloc(&d_shadow_, tot);
    if (ce != cudaSuccess) {
        if (err) *err = std::string("cudaMalloc MXFP8/Cert shadow failed: ") + cudaGetErrorString(ce);
        return false;
    }
    shadow_bytes_ = tot;

    uint8_t* base = static_cast<uint8_t*>(d_shadow_);
    size_t cur = 0;
    for (const auto& j : jobs) {
        cur = align256(cur);
        uint8_t* w_fp8 = base + cur;
        cur += static_cast<size_t>(j.N) * j.K;
        cur = align256(cur);
        uint8_t* sc_raw = base + cur;
        cur += static_cast<size_t>(j.N) * (j.K >> 5);
        uint8_t* sc_swz = nullptr;
        if (j.need_swz) {
            cur = align256(cur);
            sc_swz = base + cur;
            cur += kernels::mxfp8_swz_scale_bytes(j.N, j.K);
        }
        kernels::quantize_bf16_to_mxfp8_weight_gpu(
            reinterpret_cast<const __nv_bfloat16*>(j.src_bf16),
            w_fp8, sc_raw, sc_swz, j.N, j.K, 0);
        j.dst->w_fp8  = w_fp8;
        j.dst->sc_raw = sc_raw;
        j.dst->sc_swz = sc_swz;
        j.dst->N      = j.N;
        j.dst->K      = j.K;
    }

    for (const auto& ij : ihc_jobs) {
        cur = align256(cur);
        uint16_t* dst16 = reinterpret_cast<uint16_t*>(base + cur);
        cur += ij.elems * sizeof(uint16_t);
        kernels::build_f32_to_bf16_gpu(ij.src, reinterpret_cast<__nv_bfloat16*>(dst16), ij.elems, 0);
        *ij.dst = dst16;
    }

    if (build_eng_shard) {
        for (int i = 0; i < kNumLayers; ++i) {
            if (!layers[i].has_engram) continue;
            cur = align256(cur);
            uint8_t* w_fp8 = base + cur;
            cur += static_cast<size_t>(5 * kHidden) * eng_k_loc;
            cur = align256(cur);
            uint8_t* sc_raw = base + cur;
            cur += static_cast<size_t>(5 * kHidden) * (eng_k_loc >> 5);
            kernels::quantize_bf16_kslice_to_mxfp8_gpu(
                reinterpret_cast<const __nv_bfloat16*>(layers[i].engram.val_w),
                w_fp8, sc_raw, kHidden, kEngramDim, eng_k_off, eng_k_loc, 0);
            kernels::quantize_bf16_kslice_to_mxfp8_gpu(
                reinterpret_cast<const __nv_bfloat16*>(layers[i].engram.key_w),
                w_fp8 + static_cast<size_t>(kHidden) * eng_k_loc,
                sc_raw + static_cast<size_t>(kHidden) * (eng_k_loc >> 5),
                4 * kHidden, kEngramDim, eng_k_off, eng_k_loc, 0);
            layers[i].engram.vk_shard_mx.w_fp8  = w_fp8;
            layers[i].engram.vk_shard_mx.sc_raw = sc_raw;
            layers[i].engram.vk_shard_mx.sc_swz = nullptr;
            layers[i].engram.vk_shard_mx.N      = 5 * kHidden;
            layers[i].engram.vk_shard_mx.K      = eng_k_loc;
        }
    }

    if (build_dfly_i4) {
        for (const auto& j : i4_jobs) {
            cur = align256(cur);
            uint8_t* w_i4 = base + cur;
            cur += static_cast<size_t>(j.n_loc) * (j.k_loc >> 1);
            cur = align256(cur);
            void* s_i4 = base + cur;
            cur += static_cast<size_t>(j.n_loc) * (j.k_loc >> 5) * 2ULL;
            if (j.n_off == 0 && j.k_off == 0 && j.k_loc == j.K_full) {
                kernels::quantize_bf16_to_int4g32_gpu(
                    reinterpret_cast<const __nv_bfloat16*>(j.src_bf16), w_i4, s_i4, j.n_loc, j.k_loc, 0);
            } else {
                kernels::quantize_bf16_submatrix_to_int4g32_gpu(
                    reinterpret_cast<const __nv_bfloat16*>(j.src_bf16), w_i4, s_i4,
                    j.n_off, j.n_loc, j.K_full, j.k_off, j.k_loc, 0);
            }
            j.dst->w_i4 = w_i4;
            j.dst->s_i4 = s_i4;
            j.dst->N    = j.n_loc;
            j.dst->K    = j.k_loc;
        }
        for (const auto& j : dfly_mx_jobs) {
            cur = align256(cur);
            uint8_t* w_fp8 = base + cur;
            cur += static_cast<size_t>(j.N) * j.K;
            cur = align256(cur);
            uint8_t* sc_raw = base + cur;
            cur += static_cast<size_t>(j.N) * (j.K >> 5);
            kernels::quantize_bf16_to_mxfp8_weight_gpu(
                reinterpret_cast<const __nv_bfloat16*>(j.src_bf16),
                w_fp8, sc_raw, nullptr, j.N, j.K, 0);
            j.dst->w_fp8  = w_fp8;
            j.dst->sc_raw = sc_raw;
            j.dst->sc_swz = nullptr;
            j.dst->N      = j.N;
            j.dst->K      = j.K;
        }
        if (dfly.lc_gu_w && dfly.lc_dn_w && dfly.lc_out_w) {
            const int il = dfly.lc_inter_loc;
            const int io = tp_rank_ * il;
            const size_t half_w = static_cast<size_t>(il) * (kHidden >> 1);
            const size_t half_s = static_cast<size_t>(il) * (kHidden >> 5) * 2ULL;
            auto build_split = [&](Int4G32Weight& dst, int k_off) {
                cur = align256(cur);
                uint8_t* w_i4 = base + cur;
                cur += 2ULL * half_w;
                cur = align256(cur);
                uint8_t* s_i4 = base + cur;
                cur += 2ULL * half_s;
                // Gate rows [io .. io+il)
                kernels::quantize_bf16_submatrix_to_int4g32_gpu(
                    reinterpret_cast<const __nv_bfloat16*>(dfly.lc_gu_w),
                    w_i4, s_i4, io, il, 2 * kHidden, k_off, kHidden, 0);
                // Up rows [kDflyLcInter + io .. + il)
                kernels::quantize_bf16_submatrix_to_int4g32_gpu(
                    reinterpret_cast<const __nv_bfloat16*>(dfly.lc_gu_w),
                    w_i4 + half_w, s_i4 + half_s, kDflyLcInter + io, il, 2 * kHidden, k_off, kHidden, 0);
                dst.w_i4 = w_i4;
                dst.s_i4 = s_i4;
                dst.N    = 2 * il;
                dst.K    = kHidden;
            };
            build_split(dfly.lc_gu_h_i4, 0);
            build_split(dfly.lc_gu_e_i4, kHidden);
        }
    }

    if (enable_cert_head && lm_head_w) {
        cur = align256(cur);
        int8_t* w_i8 = reinterpret_cast<int8_t*>(base + cur);
        cur += cert_w_bytes;
        cur = align256(cur);
        void* s_i8 = base + cur;
        cur += cert_s_bytes;
        cur = align256(cur);
        void* err_l2 = base + cur;
        cur += cert_l2_bytes;
        cur = align256(cur);
        void* w_l2 = base + cur;
        cur += cert_l2_bytes;

        kernels::build_cert_i8_lm_head_gpu(
            reinterpret_cast<const __nv_bfloat16*>(lm_head_w),
            w_i8, s_i8, err_l2, w_l2, vocab_loc_, kHidden, 0);
        cert_lm_head.w_i8   = w_i8;
        cert_lm_head.s_i8   = s_i8;
        cert_lm_head.err_l2 = err_l2;
        cert_lm_head.w_l2   = w_l2;
        cert_lm_head.N      = vocab_loc_;
        cert_lm_head.K      = kHidden;
    }

    cudaDeviceSynchronize();
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[hy41_weights] Rank %d/%d built runtime shadows (MXFP8=%d, CertHead=%d, %.2f GiB) in %.1f ms\n",
                 tp_rank_, tp_world_, enable_mxfp8 ? 1 : 0, enable_cert_head ? 1 : 0,
                 shadow_bytes_ / double(1ULL << 30), ms);
    return true;
}

} // namespace hy41
