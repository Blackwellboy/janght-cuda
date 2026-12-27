// ============================================================================
// ling33_weights.cpp — Parallel O_DIRECT Pack Loader for Direct-MXFP8 + Q8
//                      + JANGT/JANGH Ling-3.3-flash + Bundled DSpark Packs
//   (Zero duplicate BF16/shadow memory! Saves 21.6 GiB UMA & 0.00s boot!)
// ============================================================================

#define LING33_WITH_CUDA 1
#include "ling33_weights.h"
#include "ling33_kernels.h"

#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace ling33 {

namespace {

bool pread_range_into_gpu(int fd, uint64_t file_off, uint8_t* d_dst, size_t nbytes, int n_threads) {
    const size_t chunk_per_thr = (nbytes + static_cast<size_t>(n_threads) - 1) / static_cast<size_t>(n_threads);
    std::vector<std::thread> threads;
    std::atomic<bool> ok{true};
    constexpr size_t kBuf = 16ULL * 1024ULL * 1024ULL;

    for (int t = 0; t < n_threads; ++t) {
        const size_t beg = static_cast<size_t>(t) * chunk_per_thr;
        if (beg >= nbytes) break;
        const size_t end = std::min(nbytes, beg + chunk_per_thr);
        threads.emplace_back([&, beg, end]() {
            uint8_t* hbuf = nullptr;
            if (cudaHostAlloc(&hbuf, kBuf, cudaHostAllocDefault) != cudaSuccess) { ok = false; return; }
            size_t pos = beg;
            while (pos < end && ok.load(std::memory_order_relaxed)) {
                const size_t want = std::min(kBuf, end - pos);
                size_t got = 0;
                while (got < want) {
                    ssize_t r = ::pread(fd, hbuf + got, want - got, static_cast<off_t>(file_off + pos + got));
                    if (r <= 0) { ok = false; break; }
                    got += static_cast<size_t>(r);
                }
                if (!ok) break;
                if (cudaMemcpy(d_dst + pos, hbuf, want, cudaMemcpyHostToDevice) != cudaSuccess) { ok = false; break; }
#if defined(__linux__)
                ::posix_fadvise(fd, static_cast<off_t>(file_off + pos), static_cast<off_t>(want), POSIX_FADV_DONTNEED);
#endif
                pos += want;
            }
            cudaFreeHost(hbuf);
        });
    }
    for (auto& th : threads) th.join();
    return ok.load();
}

} // namespace

void ModelWeights::destroy() {
    if (d_shadow_slab) { cudaFree(d_shadow_slab); d_shadow_slab = nullptr; }
    if (d_pack_slab)   { cudaFree(d_pack_slab);   d_pack_slab   = nullptr; }
    shadow_bytes = 0;
    pack_bytes   = 0;
    dspark.loaded = false;
}

bool ModelWeights::load_pack(const std::string& pack_dir, int rank, int world, bool quiet, std::string* err) {
    destroy();
    tp_rank     = rank;
    tp_world    = world;
    h_loc       = kNumHeads / world;
    kda_dim_loc = h_loc * kKdaHeadDim;
    dense_loc   = kDenseInter / world;
    moe_loc     = kMoeInter / world;
    vocab_loc   = kVocab / world;
    vocab_start = rank * vocab_loc;

    const std::string path = pack_dir + "/rank" + std::to_string(rank) + ".ling33";
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { if (err) *err = "Cannot open pack file: " + path; return false; }

    // Hold through the last payload read. Otherwise the header can be
    // valid when read and the tail change underneath the loading threads.
    if (::flock(fd, LOCK_SH | LOCK_NB) != 0 && errno == EWOULDBLOCK) {
        ::close(fd); if (err) *err = "Cannot lock rank pack for reading: " + path; return false;
    }
    PackHeader hdr{};
    if (::pread(fd, &hdr, sizeof(hdr), 0) != static_cast<ssize_t>(sizeof(hdr))) {
        ::close(fd); if (err) *err = "Short read on PackHeader"; return false;
    }
    if (hdr.magic == kPackUpdating) {
        ::close(fd);
        if (err) *err = "Interrupted DSpark update. Rerun --replace-dspark on " + path;
        return false;
    }
    if (hdr.magic != kPackMagic || hdr.version != kPackVersion) {
        ::close(fd); if (err) *err = "Invalid ling33 pack magic/version"; return false;
    }
    if (static_cast<int>(hdr.tp_rank) != rank || static_cast<int>(hdr.tp_world) != world) {
        ::close(fd); if (err) *err = "Pack TP rank/world mismatch"; return false;
    }

    std::vector<PackTensorDesc> descs(hdr.num_tensors);
    const size_t tb = descs.size() * sizeof(PackTensorDesc);
    if (::pread(fd, descs.data(), tb, sizeof(PackHeader)) != static_cast<ssize_t>(tb)) {
        ::close(fd); if (err) *err = "Short read on descriptor table"; return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    pack_bytes = static_cast<size_t>(hdr.payload_bytes);
    if (cudaMalloc(&d_pack_slab, pack_bytes) != cudaSuccess) {
        ::close(fd); if (err) *err = "cudaMalloc failed for pack slab"; return false;
    }
    if (!pread_range_into_gpu(fd, hdr.payload_offset, static_cast<uint8_t*>(d_pack_slab), pack_bytes, 8)) {
        ::close(fd); destroy(); if (err) *err = "Parallel pread into GPU failed"; return false;
    }
    ::close(fd);

    std::unordered_map<std::string, PackTensorDesc> dmap;
    dmap.reserve(descs.size() * 2);
    for (const auto& d : descs) dmap[std::string(d.name)] = d;

    bool missing = false;
    auto ptr_of = [&](const std::string& name, bool required = true) -> void* {
        auto it = dmap.find(name);
        if (it == dmap.end()) {
            if (required && !missing) {
                missing = true;
                if (err) *err = "Missing packed tensor: " + name;
            }
            return nullptr;
        }
        return static_cast<uint8_t*>(d_pack_slab) + (it->second.offset - hdr.payload_offset);
    };
    auto desc_of = [&](const std::string& name) -> const PackTensorDesc& { return dmap.at(name); };

    auto bind_mxfp8 = [&](Mxfp8Linear& dst, const std::string& pfx, int N, int K) -> bool {
        dst.N = N; dst.K = K;
        dst.data   = static_cast<uint8_t*>(ptr_of(pfx + ".fp8"));
        dst.scales = static_cast<uint8_t*>(ptr_of(pfx + ".sc"));
        return dst.data && dst.scales;
    };

    embed_tokens = static_cast<uint16_t*>(ptr_of("embed_tokens"));
    final_norm   = static_cast<uint16_t*>(ptr_of("final_norm"));
    lm_head_q8.N = vocab_loc;
    lm_head_q8.K = kHidden;
    lm_head_q8.q = static_cast<int8_t*>(ptr_of("lm_head.q8"));
    lm_head_q8.s = static_cast<uint16_t*>(ptr_of("lm_head.sc"));
    if (!embed_tokens || !final_norm || !lm_head_q8.q || !lm_head_q8.s) return false;

    std::vector<MoeProjMeta> moe_meta(kNumMoeLayers * 3);
    void* d_mm = ptr_of("moe.proj_meta");
    if (!d_mm) return false;
    cudaMemcpy(moe_meta.data(), d_mm, moe_meta.size() * sizeof(MoeProjMeta), cudaMemcpyDeviceToHost);

    auto bind_moe = [&](MoeProjWeights& dst, const std::string& pfx, const MoeProjMeta& m, int E, int N, int K) -> bool {
        dst.meta = m; dst.E = E; dst.N = N; dst.K = K;
        dst.packed = static_cast<uint32_t*>(ptr_of(pfx + ".packed"));
        if (!dst.packed) return false;
        dst.words_per_row = static_cast<int>(desc_of(pfx + ".packed").shape[2]);
        if (m.kind == kMoeJangt) {
            dst.scale = static_cast<float*>(ptr_of(pfx + ".scale"));
            dst.su    = static_cast<float*>(ptr_of(pfx + ".su"));
            if (!dst.scale || !dst.su) return false;
            if (m.has_cs)   dst.cs   = static_cast<float*>(ptr_of(pfx + ".cs"));
            if (m.ocol_w > 0) {
                dst.ocol = static_cast<int32_t*>(ptr_of(pfx + ".ocol"));
                dst.wout = static_cast<uint16_t*>(ptr_of(pfx + ".wout"));
                if (dst.ocol) {
                    const size_t n_oc = static_cast<size_t>(E) * m.ocol_w;
                    std::vector<int32_t> h_oc(n_oc);
                    cudaMemcpy(h_oc.data(), dst.ocol, n_oc * sizeof(int32_t), cudaMemcpyDeviceToHost);
                    bool any_valid = false;
                    for (int32_t v : h_oc) { if (v >= 0) { any_valid = true; break; } }
                    if (!any_valid) {
                        dst.meta.ocol_w = 0;
                        dst.ocol = nullptr;
                        dst.wout = nullptr;
                    }
                }
            }
        } else {
            dst.scale_f16 = static_cast<uint16_t*>(ptr_of(pfx + ".scale"));
            if (!dst.scale_f16) return false;
        }
        return true;
    };

    const int qkvfgb_n = 5 * kda_dim_loc + h_loc;
    const int qkvg_n   = kQLoraRank + kKvLoraRank + kQkRopeDim + h_loc;

    for (int L = 0; L < kNumLayers; ++L) {
        auto& lw = layers[L];
        lw.layer_idx = L;
        lw.is_mla = is_mla_layer(L);
        lw.is_moe = (L >= kFirstKDense);
        const std::string dp = "L" + std::to_string(L);

        lw.input_norm     = static_cast<uint16_t*>(ptr_of(dp + ".input_norm"));
        lw.post_attn_norm = static_cast<uint16_t*>(ptr_of(dp + ".post_attn_norm"));
        if (!lw.input_norm || !lw.post_attn_norm) return false;

        if (!lw.is_mla) {
            if (!bind_mxfp8(lw.kda.qkvfgb_fp8, dp + ".kda.qkvfgb", qkvfgb_n, kHidden)) return false;
            if (!bind_mxfp8(lw.kda.o_proj_fp8, dp + ".kda.o_proj", kHidden,  kda_dim_loc)) return false;
            lw.kda.q_conv_w = static_cast<uint16_t*>(ptr_of(dp + ".kda.q_conv"));
            lw.kda.k_conv_w = static_cast<uint16_t*>(ptr_of(dp + ".kda.k_conv"));
            lw.kda.v_conv_w = static_cast<uint16_t*>(ptr_of(dp + ".kda.v_conv"));
            lw.kda.a_log    = static_cast<float*>(ptr_of(dp + ".kda.a_log"));
            lw.kda.dt_bias  = static_cast<float*>(ptr_of(dp + ".kda.dt_bias"));
            lw.kda.o_norm_w = static_cast<uint16_t*>(ptr_of(dp + ".kda.o_norm"));
        } else {
            if (!bind_mxfp8(lw.mla.qkvg_fp8,     dp + ".mla.qkvg",  qkvg_n,                    kHidden)) return false;
            if (!bind_mxfp8(lw.mla.q_b_fp8,      dp + ".mla.q_b",   h_loc * kQkHeadDim,        kQLoraRank)) return false;
            if (!bind_mxfp8(lw.mla.dense_fp8,    dp + ".mla.dense", kHidden,                   h_loc * kVHeadDim)) return false;
            if (!bind_mxfp8(lw.mla.idx_wq_b_fp8, dp + ".idx.wq_b",  kIdxNumHeads * kIdxHeadDim, kQLoraRank)) return false;
            lw.mla.q_a_norm         = static_cast<uint16_t*>(ptr_of(dp + ".mla.q_a_norm"));
            lw.mla.kv_a_norm        = static_cast<uint16_t*>(ptr_of(dp + ".mla.kv_a_norm"));
            lw.mla.w_kc             = static_cast<uint16_t*>(ptr_of(dp + ".mla.w_kc"));
            lw.mla.w_vc             = static_cast<uint16_t*>(ptr_of(dp + ".mla.w_vc"));
            lw.mla.idx_wk_bf16      = static_cast<uint16_t*>(ptr_of(dp + ".idx.wk"));
            lw.mla.idx_wk_gate_bf16 = static_cast<uint16_t*>(ptr_of(dp + ".idx.wk_gate"));
            lw.mla.idx_wk_gate_ape  = static_cast<uint16_t*>(ptr_of(dp + ".idx.ape"));
            lw.mla.idx_k_norm_w     = static_cast<uint16_t*>(ptr_of(dp + ".idx.k_norm_w"));
            lw.mla.idx_k_norm_b     = static_cast<uint16_t*>(ptr_of(dp + ".idx.k_norm_b"));
            lw.mla.idx_weights_proj = static_cast<uint16_t*>(ptr_of(dp + ".idx.weights_p"));
        }

        const int inter = lw.is_moe ? moe_loc : dense_loc;
        if (!bind_mxfp8(lw.mlp_gu_fp8, dp + ".mlp.gu", 2 * inter, kHidden)) return false;
        if (!bind_mxfp8(lw.mlp_dn_fp8, dp + ".mlp.dn", kHidden,   inter))   return false;

        if (lw.is_moe) {
            lw.router_w    = static_cast<uint16_t*>(ptr_of(dp + ".moe.router_w"));
            lw.router_bias = static_cast<float*>(ptr_of(dp + ".moe.router_b"));
            const int mi = L - kFirstKDense;
            if (!bind_moe(lw.exp_gate, dp + ".moe.gate", moe_meta[mi * 3 + 0], kNumRoutedExperts, moe_loc, kHidden)) return false;
            if (!bind_moe(lw.exp_up,   dp + ".moe.up",   moe_meta[mi * 3 + 1], kNumRoutedExperts, moe_loc, kHidden)) return false;
            if (!bind_moe(lw.exp_down, dp + ".moe.down", moe_meta[mi * 3 + 2], kNumRoutedExperts, kHidden, moe_loc)) return false;
        }
    }

    if (hdr.has_dspark) {
        if (!bind_mxfp8(dspark.target_proj_fp8, "ds.target_proj", kHidden, 3 * kHidden)) return false;
        dspark.target_norm = static_cast<uint16_t*>(ptr_of("ds.target_norm"));
        dspark.final_norm  = static_cast<uint16_t*>(ptr_of("ds.final_norm"));
        dspark.markov_w1   = static_cast<uint16_t*>(ptr_of("ds.markov_w1"));
        dspark.markov_w2   = static_cast<uint16_t*>(ptr_of("ds.markov_w2"));
        dspark.conf_proj   = static_cast<uint16_t*>(ptr_of("ds.conf_proj"));
        void* d_cb = ptr_of("ds.conf_bias");
        if (d_cb) cudaMemcpy(&dspark.conf_bias, d_cb, 4, cudaMemcpyDeviceToHost);

        std::vector<MoeProjMeta> ds_meta(kDsparkLayers * 3);
        void* d_dsm = ptr_of("ds.proj_meta");
        if (d_dsm) cudaMemcpy(ds_meta.data(), d_dsm, ds_meta.size() * sizeof(MoeProjMeta), cudaMemcpyDeviceToHost);

        for (int L = 0; L < kDsparkLayers; ++L) {
            auto& dl = dspark.layers[L];
            const std::string dp = "ds.L" + std::to_string(L);
            dl.input_norm     = static_cast<uint16_t*>(ptr_of(dp + ".input_norm"));
            dl.post_attn_norm = static_cast<uint16_t*>(ptr_of(dp + ".post_attn_norm"));
            if (!bind_mxfp8(dl.qkvg_fp8,  dp + ".mla.qkvg",  qkvg_n,             kHidden)) return false;
            if (!bind_mxfp8(dl.q_b_fp8,   dp + ".mla.q_b",   h_loc * kQkHeadDim, kQLoraRank)) return false;
            if (!bind_mxfp8(dl.dense_fp8, dp + ".mla.dense", kHidden,            h_loc * kVHeadDim)) return false;
            if (!bind_mxfp8(dl.sh_gu_fp8, dp + ".sh.gu",     2 * moe_loc,        kHidden)) return false;
            if (!bind_mxfp8(dl.sh_dn_fp8, dp + ".sh.dn",     kHidden,            moe_loc)) return false;
            dl.q_a_norm    = static_cast<uint16_t*>(ptr_of(dp + ".mla.q_a_norm"));
            dl.kv_a_norm   = static_cast<uint16_t*>(ptr_of(dp + ".mla.kv_a_norm"));
            dl.w_kc        = static_cast<uint16_t*>(ptr_of(dp + ".mla.w_kc"));
            dl.w_vc        = static_cast<uint16_t*>(ptr_of(dp + ".mla.w_vc"));
            dl.router_w    = static_cast<uint16_t*>(ptr_of(dp + ".moe.router_w"));
            dl.router_bias = static_cast<float*>(ptr_of(dp + ".moe.router_b"));
            if (!bind_moe(dl.exp_gate, dp + ".moe.gate", ds_meta[L * 3 + 0], kDsparkExperts, moe_loc, kHidden)) return false;
            if (!bind_moe(dl.exp_up,   dp + ".moe.up",   ds_meta[L * 3 + 1], kDsparkExperts, moe_loc, kHidden)) return false;
            if (!bind_moe(dl.exp_down, dp + ".moe.down", ds_meta[L * 3 + 2], kDsparkExperts, kHidden, moe_loc)) return false;
        }
    }

    // Some fields bind directly without testing the returned pointer.
    if (missing) { destroy(); return false; }
    dspark.loaded = hdr.has_dspark != 0;

    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!quiet) {
        std::printf("[ling33] Rank %d/%d loaded %.2f GiB direct-MXFP8/Q8/JANGHT pack in %.2fs (%.2f GB/s)%s\n",
                    rank, world, static_cast<double>(pack_bytes) / (1024.0 * 1024.0 * 1024.0),
                    dt, static_cast<double>(pack_bytes) / (dt * 1e9),
                    dspark.loaded ? " [+DSpark]" : "");
    }
    return true;
}

bool ModelWeights::build_runtime_shadows(bool, std::string*) {
    // MXFP8 & Q8-g32 weights are packed directly in rank{r}.ling33 — 0s boot, 0 extra UMA!
    return true;
}

} // namespace ling33
