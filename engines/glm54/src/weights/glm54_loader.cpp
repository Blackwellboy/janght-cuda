// ============================================================================
// glm54_loader.cpp — 8-Thread O_DIRECT NVMe -> Single 256B-Aligned GPU Slab
//                    Rank Loader for DGX Spark GB10 UMA (0 OS Page Cache!)
//                    Supports optional streaming on-GPU Per-Row FP8 E4M3FN
//                    quantization of BF16 Attn+Shared+Dense (--fp8-attn ->
//                    saves ~5 GiB/rank, 2x faster decode/verify, 0 re-packing!)
// ============================================================================

#define GLM54_WITH_CUDA 1
#include "glm54_kernels.h"
#include "glm54_pack.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace glm54 {
namespace {

static size_t align256(size_t v) noexcept { return (v + 255ULL) & ~255ULL; }

// Which BF16 linear matrices are eligible for streaming per-row FP8 E4M3FN quantization?
// (Norms, embeddings, router, indexer, and lm_head stay in EXACT BF16!)
static bool fp8_extra_has(const char* token) {
    const char* env = std::getenv("GLM54_FP8_EXTRA");
    if (!env || !*env) return false;
    return std::strstr(env, token) != nullptr || std::strstr(env, "all") != nullptr;
}

static bool fp8_only_allows(const char* name) {
    const char* env = std::getenv("GLM54_FP8_ONLY");
    if (!env || !*env) return true;
    return std::strstr(env, name) != nullptr;
}

static bool is_fp8_linear_candidate(const PackEntry& e, int& out_N, int& out_K,
                                    bool& out_transpose_3d, int& out_H, uint8_t& out_qmode) {
    out_transpose_3d = false;
    out_H = 1;
    out_qmode = 0; // 0=FP8-G64, 1=INT6-G32, 2=NVFP4-G16
    if (e.dtype != kDtypeBF16) return false;
    const char* nm = e.name;
    static const int nvfp4_lvl = []() -> int {
        const char* env = std::getenv("GLM54_NVFP4_LIN");
        // Wave G6b default 3: NVFP4-G16 on o_proj+sh+dense+lm_head + L4..77 (q_b, qkv_a, w_uk, w_uv),
        // FP8-G64 on L0..3 q_b, INT6-G32 on L0..3 qkv_a/w_uk/w_uv, exact BF16 router!
        // Verified 1,024-token NLL = 1.2858 (BETTER than exact BF16 1.2887!) and boosts pure AR!
        return (env && *env) ? std::atoi(env) : 3;
    }();
    static const bool nvfp4_mla = []() -> bool {
        const char* env = std::getenv("GLM54_NVFP4_MLA");
        // Wave G6c.2: L4..77 w_uk+w_uv NVFP4-G16 (keeping L0..3 INT6-G32) verified 1,024-tok NLL = 1.277564
        // (BETTER than INT6 1.2882 and BF16 1.2887!), saves 60 MiB/Spark + ~0.85ms M=1 / ~1.35ms M=8!
        return (env && *env) ? (std::atoi(env) != 0) : true;
    }();
    static const bool force_fp8 = (std::getenv("GLM54_USE_FP8") != nullptr);
    static const bool router_int8 = (std::getenv("GLM54_ROUTER_INT8") != nullptr);
    static const int qb_int6_from = []() -> int {
        const char* env = std::getenv("GLM54_QB_INT6_FROM");
        // Default 4: keeps L0..3 lossless FP8/INT6 -> 1024-tok NLL=1.2813 (better than exact BF16 1.2887!)
        return (env && *env) ? std::atoi(env) : 4;
    }();
    static const int qkva_nvfp4_from = []() -> int {
        const char* env = std::getenv("GLM54_QKVA_NVFP4_FROM");
        return (env && *env) ? std::atoi(env) : 4;
    }();
    if (std::strcmp(nm, "lm_head") == 0) {
        if (fp8_only_allows("lm_head") && e.ndim == 2 && (e.shape[1] & 63u) == 0u) {
            out_N = static_cast<int>(e.shape[0]);
            out_K = static_cast<int>(e.shape[1]);
            out_qmode = force_fp8 ? 0u : ((nvfp4_lvl >= 2) ? 2u : 1u);
            return true;
        }
    }
    // Must be a main layer "L<n>.*" or "mtp.*" linear projection
    const char* dot = std::strchr(nm, '.');
    if (!dot) return false;
    if (nm[0] != 'L' && std::strncmp(nm, "mtp.", 4) != 0) return false;
    const int layer_id = (nm[0] == 'L') ? std::atoi(nm + 1) : -1;
    const char* suf = dot + 1;
    if (!fp8_only_allows(suf)) return false;
    // Router stays EXACT BF16 by default (even INT8-G32 flips top-8 expert selection: NLL 1.2908 -> 1.2964!)
    if (std::strcmp(suf, "router_w") == 0 && router_int8) {
        if (e.ndim == 2 && (e.shape[1] & 63u) == 0u) {
            out_N = static_cast<int>(e.shape[0]);
            out_K = static_cast<int>(e.shape[1]);
            out_qmode = 3u;
            return true;
        }
    }
    if (std::strcmp(suf, "qkv_a_w") == 0 ||
        std::strcmp(suf, "q_b_w") == 0 ||
        std::strcmp(suf, "o_proj_w") == 0 ||
        std::strcmp(suf, "sh_gate_up_w") == 0 ||
        std::strcmp(suf, "sh_down_w") == 0 ||
        std::strcmp(suf, "dense_gate_up_w") == 0 ||
        std::strcmp(suf, "dense_down_w") == 0 ||
        (std::strcmp(suf, "idx_wk") == 0 && fp8_extra_has("idx"))) {
        if (e.ndim == 2 && (e.shape[1] & 63u) == 0u) {
            out_N = static_cast<int>(e.shape[0]);
            out_K = static_cast<int>(e.shape[1]);
            if (force_fp8) {
                out_qmode = 0u;
            } else if (std::strcmp(suf, "q_b_w") == 0) {
                if (nvfp4_lvl >= 3 && layer_id >= qb_int6_from) out_qmode = 2u;
                else out_qmode = (layer_id >= qb_int6_from) ? 1u : 0u;
            } else if (nvfp4_lvl >= 1 && (std::strcmp(suf, "o_proj_w") == 0 ||
                                          std::strcmp(suf, "sh_gate_up_w") == 0 ||
                                          std::strcmp(suf, "sh_down_w") == 0 ||
                                          std::strcmp(suf, "dense_gate_up_w") == 0 ||
                                          std::strcmp(suf, "dense_down_w") == 0)) {
                out_qmode = 2u; // NVFP4-G16 (258 GB/s!)
            } else if (std::strcmp(suf, "qkv_a_w") == 0 && (nvfp4_lvl >= 2 || layer_id >= qkva_nvfp4_from)) {
                out_qmode = 2u;
            } else {
                out_qmode = 1u; // Contiguous Row-Packed INT6-G32 (cos=0.99976!)
            }
            return true;
        }
    }
    if (std::strcmp(suf, "w_uk") == 0) {
        if (e.ndim == 3 && (e.shape[1] & 63u) == 0u) {
            out_transpose_3d = true;
            out_H = static_cast<int>(e.shape[0]);
            out_N = static_cast<int>(e.shape[0] * e.shape[2]);
            out_K = static_cast<int>(e.shape[1]);
            if (force_fp8) out_qmode = 0u;
            else if (nvfp4_lvl >= 3 && nvfp4_mla && layer_id >= qb_int6_from) out_qmode = 2u;
            else out_qmode = 1u;
            return true;
        }
    }
    if (std::strcmp(suf, "w_uv") == 0) {
        if (e.ndim == 3 && (e.shape[2] & 63u) == 0u) {
            out_N = static_cast<int>(e.shape[0] * e.shape[1]);
            out_K = static_cast<int>(e.shape[2]);
            if (force_fp8) out_qmode = 0u;
            else if (nvfp4_lvl >= 3 && nvfp4_mla && layer_id >= qb_int6_from) out_qmode = 2u;
            else out_qmode = 1u;
            return true;
        }
    }
    return false;
}

static bool pread_direct_chunked(
    const std::string& path,
    const std::vector<PackEntry>& entries,
    const std::vector<size_t>& indices,
    const std::vector<size_t>& dst_offsets,
    uint8_t* d_slab,
    std::string* err)
{
    constexpr int kThreads = 8;
    constexpr size_t kChunkBytes = 32ULL << 20;

    struct ReadTask {
        uint64_t file_off;
        size_t   dst_off;
        size_t   nbytes;
    };
    std::vector<ReadTask> tasks;
    tasks.reserve(indices.size() * 2);
    for (size_t k = 0; k < indices.size(); ++k) {
        const auto& e = entries[indices[k]];
        const size_t base_dst = dst_offsets[k];
        size_t rem = static_cast<size_t>(e.nbytes);
        uint64_t foff = e.offset;
        size_t doff = base_dst;
        while (rem > 0) {
            size_t take = std::min(rem, kChunkBytes);
            tasks.push_back({foff, doff, take});
            foff += take;
            doff += take;
            rem  -= take;
        }
    }

    std::atomic<size_t> next_task{0};
    std::atomic<bool> failed{false};

    auto worker = [&]() {
        int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
        bool direct = (fd >= 0);
        if (!direct) fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) { failed.store(true); return; }
        void* bounce = nullptr;
        if (::posix_memalign(&bounce, 4096, kChunkBytes + 4096) != 0 || !bounce) {
            ::close(fd); failed.store(true); return;
        }
        while (!failed.load(std::memory_order_relaxed)) {
            size_t ti = next_task.fetch_add(1);
            if (ti >= tasks.size()) break;
            const auto& t = tasks[ti];
            const size_t read_len = direct ? ((t.nbytes + 4095ULL) & ~4095ULL) : t.nbytes;
            size_t got = 0;
            while (got < read_len) {
                ssize_t r = ::pread(fd, static_cast<uint8_t*>(bounce) + got, read_len - got,
                                    static_cast<off_t>(t.file_off + got));
                if (r <= 0) break;
                got += static_cast<size_t>(r);
            }
            if (got < t.nbytes) { failed.store(true); break; }
            if (cudaMemcpy(d_slab + t.dst_off, bounce, t.nbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                failed.store(true); break;
            }
        }
        std::free(bounce);
        if (!direct) ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        ::close(fd);
    };

    std::vector<std::thread> pool;
    for (int t = 0; t < kThreads; ++t) pool.emplace_back(worker);
    for (auto& th : pool) th.join();
    if (failed.load()) {
        if (err) *err = "O_DIRECT read / cudaMemcpy failed while loading " + path;
        return false;
    }
    return true;
}

// Stream BF16 linear tensors off NVMe -> small GPU staging buffer -> FP8-G64 / INT6-G32 / NVFP4-G16 in d_slab!
struct Fp8LoadTask {
    size_t  entry_idx;
    size_t  dst_w_off;
    size_t  dst_s_off;
    size_t  dst_s2_off; // non-zero only for quant_mode == 2 (NVFP4-G16)
    int     N;
    int     K;
    bool    transpose_3d;
    uint8_t qmode;      // 0 = FP8-G64, 1 = INT6-G32, 2 = NVFP4-G16
    int     H;
};

static bool pread_and_quantize_fp8(
    const std::string& path,
    const std::vector<PackEntry>& entries,
    const std::vector<Fp8LoadTask>& tasks,
    uint8_t* d_slab,
    std::string* err)
{
    if (tasks.empty()) return true;
    size_t max_bf16 = 0;
    for (const auto& t : tasks) max_bf16 = std::max(max_bf16, static_cast<size_t>(entries[t.entry_idx].nbytes));

    // 4 parallel streams + 4 small bounce buffers (<= 76 MiB each -> ~300 MiB transient)
    constexpr int kThreads = 4;
    std::atomic<size_t> next_t{0};
    std::atomic<bool> failed{false};

    auto worker = [&]() {
        int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
        bool direct = (fd >= 0);
        if (!direct) fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) { failed.store(true); return; }

        void* h_buf = nullptr;
        __nv_bfloat16* d_tmp = nullptr;
        cudaStream_t st = nullptr;
        if (::posix_memalign(&h_buf, 4096, max_bf16 + 4096) != 0 || !h_buf ||
            cudaMalloc(&d_tmp, max_bf16) != cudaSuccess ||
            cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) {
            if (st) cudaStreamDestroy(st);
            if (d_tmp) cudaFree(d_tmp);
            if (h_buf) std::free(h_buf);
            ::close(fd);
            failed.store(true);
            return;
        }

        while (!failed.load(std::memory_order_relaxed)) {
            size_t ti = next_t.fetch_add(1);
            if (ti >= tasks.size()) break;
            const auto& t = tasks[ti];
            const auto& e = entries[t.entry_idx];
            const size_t nb = static_cast<size_t>(e.nbytes);
            const size_t read_len = direct ? ((nb + 4095ULL) & ~4095ULL) : nb;
            size_t got = 0;
            while (got < read_len) {
                ssize_t r = ::pread(fd, static_cast<uint8_t*>(h_buf) + got, read_len - got,
                                    static_cast<off_t>(e.offset + got));
                if (r <= 0) break;
                got += static_cast<size_t>(r);
            }
            if (got < nb ||
                cudaMemcpyAsync(d_tmp, h_buf, nb, cudaMemcpyHostToDevice, st) != cudaSuccess) {
                failed.store(true);
                break;
            }
            if (t.qmode == 3u) {
                kernels::quantize_bf16_to_int8_rowwise(
                    d_tmp,
                    d_slab + t.dst_w_off,
                    reinterpret_cast<uint16_t*>(d_slab + t.dst_s_off),
                    t.N, t.K, st);
            } else if (t.qmode == 2u) {
                if (t.transpose_3d) {
                    kernels::quantize_bf16_to_nvfp4_3d_transpose(
                        d_tmp,
                        d_slab + t.dst_w_off,
                        d_slab + t.dst_s_off,
                        reinterpret_cast<float*>(d_slab + t.dst_s2_off),
                        t.H, t.K, t.N / t.H, st);
                } else {
                    kernels::quantize_bf16_to_nvfp4_linear(
                        d_tmp,
                        d_slab + t.dst_w_off,
                        d_slab + t.dst_s_off,
                        reinterpret_cast<float*>(d_slab + t.dst_s2_off),
                        t.N, t.K, st);
                }
            } else if (t.qmode == 1u) {
                if (t.transpose_3d) {
                    kernels::quantize_bf16_to_int6_3d_transpose(
                        d_tmp,
                        d_slab + t.dst_w_off,
                        reinterpret_cast<uint16_t*>(d_slab + t.dst_s_off),
                        t.H, t.K, t.N / t.H, st);
                } else {
                    kernels::quantize_bf16_to_int6_rowwise(
                        d_tmp,
                        d_slab + t.dst_w_off,
                        reinterpret_cast<uint16_t*>(d_slab + t.dst_s_off),
                        t.N, t.K, st);
                }
            } else if (t.transpose_3d) {
                kernels::quantize_bf16_to_fp8_3d_transpose(
                    d_tmp,
                    d_slab + t.dst_w_off,
                    reinterpret_cast<uint16_t*>(d_slab + t.dst_s_off),
                    t.H, t.K, t.N / t.H, st);
            } else {
                kernels::quantize_bf16_to_fp8_rowwise(
                    d_tmp,
                    d_slab + t.dst_w_off,
                    reinterpret_cast<uint16_t*>(d_slab + t.dst_s_off),
                    t.N, t.K, st);
            }
            if (cudaStreamSynchronize(st) != cudaSuccess) {
                failed.store(true);
                break;
            }
        }
        cudaStreamDestroy(st);
        cudaFree(d_tmp);
        std::free(h_buf);
        if (!direct) ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        ::close(fd);
    };

    std::vector<std::thread> pool;
    for (int t = 0; t < kThreads; ++t) pool.emplace_back(worker);
    for (auto& th : pool) th.join();
    if (failed.load()) {
        if (err) *err = "Streaming FP8 quantization load failed on " + path;
        return false;
    }
    return true;
}

} // namespace

LoadedRankWeights::~LoadedRankWeights() { destroy(); }

void LoadedRankWeights::destroy() {
    if (device_id >= 0) cudaSetDevice(device_id);
    if (d_vis_slab) { cudaFree(d_vis_slab); d_vis_slab = nullptr; d_vis_slab_bytes = 0; }
    if (d_slab)     { cudaFree(d_slab);     d_slab = nullptr;     d_slab_bytes = 0; }
    mtp.valid = false;
    vision.valid = false;
}

bool LoadedRankWeights::load_from_pack(
    const std::string& pack_path,
    bool load_vision,
    bool load_mtp,
    std::string* err,
    int dev_id,
    bool fp8_linear)
{
    destroy();
    device_id = dev_id;
    if (cudaSetDevice(device_id) != cudaSuccess) {
        if (err) *err = "cudaSetDevice failed";
        return false;
    }
    auto t0 = std::chrono::steady_clock::now();

    int fd = ::open(pack_path.c_str(), O_RDONLY);
    if (fd < 0) {
        if (err) *err = "Cannot open pack file: " + pack_path;
        return false;
    }
    PackHeader hdr{};
    if (::pread(fd, &hdr, sizeof(hdr), 0) != sizeof(hdr) ||
        std::memcmp(hdr.magic, kPackMagic, 8) != 0 ||
        hdr.version != kPackVersion) {
        ::close(fd);
        if (err) *err = "Invalid .glm54 pack header in " + pack_path;
        return false;
    }

    if (hdr.world_size == 0) {
        ::close(fd);
        if (err) *err = "Invalid world_size 0 in " + pack_path;
        return false;
    }
    tp = TpLayout::make(static_cast<int>(hdr.rank), static_cast<int>(hdr.world_size));
    flags = hdr.flags;
    std::memcpy(model_hash, hdr.model_hash, 32);

    std::vector<PackEntry> entries(hdr.num_entries);
    const size_t tbytes = entries.size() * sizeof(PackEntry);
    if (::pread(fd, entries.data(), tbytes, static_cast<off_t>(hdr.table_offset)) != static_cast<ssize_t>(tbytes)) {
        ::close(fd);
        if (err) *err = "Failed reading PackEntry table in " + pack_path;
        return false;
    }
    ::close(fd);

    const bool has_mtp = (flags & kPackFlagHasMtp) != 0u && load_mtp;
    const bool has_vis = (flags & kPackFlagHasVision) != 0u && load_vision && tp.rank == 0;

    std::vector<size_t> core_idx, vis_idx;
    std::vector<size_t> core_off, vis_off;
    std::vector<Fp8LoadTask> fp8_tasks;
    size_t core_bytes = 0, vis_bytes = 0;

    bool any_nvfp4 = false, any_int6 = false;
    for (size_t i = 0; i < entries.size(); ++i) {
        const char* nm = entries[i].name;
        if (std::strncmp(nm, "vis.", 4) == 0) {
            if (has_vis) {
                vis_idx.push_back(i);
                vis_off.push_back(vis_bytes);
                vis_bytes = align256(vis_bytes + static_cast<size_t>(entries[i].nbytes));
            }
            continue;
        }
        if (std::strncmp(nm, "mtp.", 4) == 0 && !has_mtp) continue;

        int fN = 0, fK = 0, fH = 1;
        bool fT3d = false;
        uint8_t fQm = 0;
        if (fp8_linear && is_fp8_linear_candidate(entries[i], fN, fK, fT3d, fH, fQm)) {
            const size_t n_elems = static_cast<size_t>(fN) * fK;
            size_t w_off = core_bytes, s_off = 0, s2_off = 0;
            if (fQm == 3u) {
                // Exact Signed INT8-G32: [N, K] int8_t + [N, K/32] BF16 scales
                core_bytes = align256(core_bytes + n_elems);
                s_off = core_bytes;
                core_bytes = align256(core_bytes + (n_elems >> 5) * sizeof(uint16_t));
            } else if (fQm == 2u) {
                any_nvfp4 = true;
                // NVFP4-G16: [N, K/2] u8 E2M1 + [N, K/16] u8 UE4M3 + [N] FP32 row scale
                core_bytes = align256(core_bytes + (n_elems >> 1));
                s_off = core_bytes;
                core_bytes = align256(core_bytes + (n_elems >> 4));
                s2_off = core_bytes;
                core_bytes = align256(core_bytes + static_cast<size_t>(fN) * sizeof(float));
            } else if (fQm == 1u) {
                any_int6 = true;
                // Contiguous Row-Packed Group-32 INT6: [N, 3*(K/64)] uint4 + [N, K/32] BF16 scales
                core_bytes = align256(core_bytes + ((n_elems * 3ULL) >> 2));
                s_off = core_bytes;
                core_bytes = align256(core_bytes + (n_elems >> 5) * sizeof(uint16_t));
            } else {
                // Group-64 FP8 E4M3FN: [N, K] u8 + [N, K/64] BF16 scales
                core_bytes = align256(core_bytes + n_elems);
                s_off = core_bytes;
                core_bytes = align256(core_bytes + (n_elems >> 6) * sizeof(uint16_t));
            }
            fp8_tasks.push_back({i, w_off, s_off, s2_off, fN, fK, fT3d, fQm, fH});
            continue;
        }
        core_idx.push_back(i);
        core_off.push_back(core_bytes);
        core_bytes = align256(core_bytes + static_cast<size_t>(entries[i].nbytes));
    }

    if (cudaMalloc(&d_slab, core_bytes) != cudaSuccess) {
        if (err) *err = "cudaMalloc(" + std::to_string(core_bytes >> 20) + " MiB) failed for core slab";
        return false;
    }
    d_slab_bytes = core_bytes;

    if (!pread_direct_chunked(pack_path, entries, core_idx, core_off, static_cast<uint8_t*>(d_slab), err)) {
        destroy();
        return false;
    }
    if (fp8_linear && !pread_and_quantize_fp8(pack_path, entries, fp8_tasks, static_cast<uint8_t*>(d_slab), err)) {
        destroy();
        return false;
    }

    if (has_vis && vis_bytes > 0) {
        if (cudaMalloc(&d_vis_slab, vis_bytes) != cudaSuccess) {
            if (err) *err = "cudaMalloc failed for vision slab";
            destroy();
            return false;
        }
        d_vis_slab_bytes = vis_bytes;
        if (!pread_direct_chunked(pack_path, entries, vis_idx, vis_off, static_cast<uint8_t*>(d_vis_slab), err)) {
            destroy();
            return false;
        }
    }

    std::unordered_map<std::string, const void*> ptrs;
    std::unordered_map<std::string, Fp8Weight> fp8_ptrs;
    ptrs.reserve(entries.size());
    for (size_t k = 0; k < core_idx.size(); ++k) {
        ptrs[entries[core_idx[k]].name] = static_cast<const uint8_t*>(d_slab) + core_off[k];
    }
    for (const auto& t : fp8_tasks) {
        Fp8Weight fw{};
        fw.w          = static_cast<const uint8_t*>(d_slab) + t.dst_w_off;
        fw.s          = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(d_slab) + t.dst_s_off);
        fw.s2         = (t.qmode == 2u) ? reinterpret_cast<const float*>(static_cast<const uint8_t*>(d_slab) + t.dst_s2_off) : nullptr;
        fw.quant_mode = t.qmode;
        fw.transposed = t.transpose_3d;
        fp8_ptrs[entries[t.entry_idx].name] = fw;
    }
    for (size_t k = 0; k < vis_idx.size(); ++k) {
        ptrs[entries[vis_idx[k]].name] = static_cast<const uint8_t*>(d_vis_slab) + vis_off[k];
    }

    auto req = [&](const std::string& name) -> const void* {
        auto it = ptrs.find(name);
        if (it == ptrs.end()) {
            if (err) *err = "Missing required tensor in pack: " + name;
            return nullptr;
        }
        return it->second;
    };
    auto bind_lin = [&](const std::string& name, const void*& bf16_out, Fp8Weight& fp8_out) -> bool {
        auto itf = fp8_ptrs.find(name);
        if (itf != fp8_ptrs.end()) {
            bf16_out = nullptr;
            fp8_out = itf->second;
            return true;
        }
        bf16_out = req(name);
        fp8_out = Fp8Weight{};
        return bf16_out != nullptr;
    };

    embed_w        = req("embed_tokens");
    final_norm     = req("final_norm");
    if (!bind_lin("lm_head", lm_head_w, lm_head_fp8)) { destroy(); return false; }
    loop_gate_w[0] = req("loop_gate.0.w");
    loop_gate_w[1] = req("loop_gate.1.w");
    d_loop_gate_b  = static_cast<const float*>(req("loop_gate.b"));
    if (!embed_w || !final_norm || (!lm_head_w && !lm_head_fp8.valid()) ||
        !loop_gate_w[0] || !loop_gate_w[1] || !d_loop_gate_b) {
        destroy();
        return false;
    }
    cudaMemcpy(loop_gate_b, d_loop_gate_b, sizeof(loop_gate_b), cudaMemcpyDeviceToHost);

    auto bind_layer = [&](LayerWeights& lw, const std::string& pfx, int L, bool is_nvfp4) -> bool {
        lw.in_norm        = req(pfx + ".in_norm");
        lw.post_norm      = req(pfx + ".post_norm");
        lw.attn.q_a_norm  = req(pfx + ".q_a_norm");
        lw.attn.kv_a_norm = req(pfx + ".kv_a_norm");
        if (!lw.in_norm || !lw.post_norm || !lw.attn.q_a_norm || !lw.attn.kv_a_norm) return false;
        if (!bind_lin(pfx + ".qkv_a_w",  lw.attn.qkv_a_w,  lw.attn.qkv_a_fp8) ||
            !bind_lin(pfx + ".q_b_w",    lw.attn.q_b_w,    lw.attn.q_b_fp8) ||
            !bind_lin(pfx + ".w_uk",     lw.attn.w_uk,     lw.attn.w_uk_fp8) ||
            !bind_lin(pfx + ".w_uv",     lw.attn.w_uv,     lw.attn.w_uv_fp8) ||
            !bind_lin(pfx + ".o_proj_w", lw.attn.o_proj_w, lw.attn.o_proj_fp8)) return false;

        lw.attn.has_indexer = is_full_indexer_layer(L);
        if (lw.attn.has_indexer) {
            lw.attn.idx_wq_b  = req(pfx + ".idx_wq_b");
            if (!bind_lin(pfx + ".idx_wk", lw.attn.idx_wk, lw.attn.idx_wk_fp8)) return false;
            lw.attn.idx_kn_w  = static_cast<const float*>(req(pfx + ".idx_kn_w"));
            lw.attn.idx_kn_b  = static_cast<const float*>(req(pfx + ".idx_kn_b"));
            lw.attn.idx_wproj = req(pfx + ".idx_wproj");
            if (!lw.attn.idx_wq_b || (!lw.attn.idx_wk && !lw.attn.idx_wk_fp8.valid()) ||
                !lw.attn.idx_kn_w || !lw.attn.idx_kn_b || !lw.attn.idx_wproj) return false;
        }
        lw.is_dense = is_dense_layer(L);
        if (lw.is_dense) {
            if (!bind_lin(pfx + ".dense_gate_up_w", lw.dense.gate_up_w, lw.dense.gate_up_fp8) ||
                !bind_lin(pfx + ".dense_down_w",    lw.dense.down_w,    lw.dense.down_fp8)) return false;
        } else {
            if (!bind_lin(pfx + ".router_w", lw.moe.router_w, lw.moe.router_fp8)) return false;
            lw.moe.router_bias  = static_cast<const float*>(req(pfx + ".router_bias"));
            if ((!lw.moe.router_w && !lw.moe.router_fp8.valid()) || !lw.moe.router_bias) return false;
            if (!bind_lin(pfx + ".sh_gate_up_w", lw.moe.sh_gate_up_w, lw.moe.sh_gate_up_fp8) ||
                !bind_lin(pfx + ".sh_down_w",    lw.moe.sh_down_w,    lw.moe.sh_down_fp8)) return false;
            lw.moe.routed_is_bf16 = !is_nvfp4;
            if (is_nvfp4) {
                lw.moe.exp_gate_w  = static_cast<const uint8_t*>(req(pfx + ".exp_gate_w"));
                lw.moe.exp_gate_s  = static_cast<const uint8_t*>(req(pfx + ".exp_gate_s"));
                lw.moe.exp_up_w    = static_cast<const uint8_t*>(req(pfx + ".exp_up_w"));
                lw.moe.exp_up_s    = static_cast<const uint8_t*>(req(pfx + ".exp_up_s"));
                lw.moe.exp_dn_w    = static_cast<const uint8_t*>(req(pfx + ".exp_dn_w"));
                lw.moe.exp_dn_s    = static_cast<const uint8_t*>(req(pfx + ".exp_dn_s"));
                lw.moe.exp_scales2 = static_cast<const float*>(req(pfx + ".exp_scales2"));
                if (!lw.moe.exp_gate_w || !lw.moe.exp_gate_s || !lw.moe.exp_up_w || !lw.moe.exp_up_s ||
                    !lw.moe.exp_dn_w || !lw.moe.exp_dn_s || !lw.moe.exp_scales2) return false;
            } else {
                lw.moe.exp_gate_bf16 = req(pfx + ".exp_gate_bf16");
                lw.moe.exp_up_bf16   = req(pfx + ".exp_up_bf16");
                lw.moe.exp_dn_bf16   = req(pfx + ".exp_dn_bf16");
                if (!lw.moe.exp_gate_bf16 || !lw.moe.exp_up_bf16 || !lw.moe.exp_dn_bf16) return false;
            }
        }
        return true;
    };

    for (int L = 0; L < kNumPhysicalLayers; ++L) {
        if (!bind_layer(layers[L], "L" + std::to_string(L), L, true)) {
            destroy();
            return false;
        }
    }

    if (has_mtp) {
        mtp.is_nvfp4    = (flags & kPackFlagMtpNvfp4) != 0u;
        mtp.enorm       = req("mtp.enorm");
        mtp.hnorm       = req("mtp.hnorm");
        mtp.shared_norm = req("mtp.shared_norm");
        mtp.eh_proj_w   = req("mtp.eh_proj_w");
        if (!mtp.enorm || !mtp.hnorm || !mtp.shared_norm || !mtp.eh_proj_w ||
            !bind_layer(mtp.layer, "mtp", kMtpLayerIdx, mtp.is_nvfp4)) {
            destroy();
            return false;
        }
        mtp.valid = true;
    }

    if (has_vis) {
        vision.patch_w   = req("vis.patch_w");
        vision.patch_b   = req("vis.patch_b");
        vision.post_norm = req("vis.post_norm");
        vision.ds_w      = req("vis.ds_w");
        vision.ds_b      = req("vis.ds_b");
        vision.m_proj_w  = req("vis.m_proj_w");
        vision.m_norm_w  = req("vis.m_norm_w");
        vision.m_norm_b  = req("vis.m_norm_b");
        vision.m_norm_has_bias = (vision.m_norm_b != nullptr);
        vision.m_gate_w  = req("vis.m_gate_w");
        vision.m_up_w    = req("vis.m_up_w");
        vision.m_down_w  = req("vis.m_down_w");
        for (int b = 0; b < kVisDepth; ++b) {
            std::string bp = "vis.b" + std::to_string(b);
            auto& vb = vision.blocks[b];
            vb.norm1  = req(bp + ".norm1");
            vb.qkv_w  = req(bp + ".qkv_w");
            vb.qkv_b  = req(bp + ".qkv_b");
            vb.q_norm = req(bp + ".q_norm");
            vb.k_norm = req(bp + ".k_norm");
            vb.proj_w = req(bp + ".proj_w");
            vb.proj_b = req(bp + ".proj_b");
            vb.norm2  = req(bp + ".norm2");
            vb.gate_w = req(bp + ".gate_w");
            vb.gate_b = req(bp + ".gate_b");
            vb.up_w   = req(bp + ".up_w");
            vb.up_b   = req(bp + ".up_b");
            vb.down_w = req(bp + ".down_w");
            vb.down_b = req(bp + ".down_b");
            if (!vb.norm1 || !vb.qkv_w || !vb.proj_w || !vb.gate_w || !vb.down_w) { destroy(); return false; }
        }
        vision.valid = true;
    }

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double gib = (d_slab_bytes + d_vis_slab_bytes) / (1024.0 * 1024.0 * 1024.0);
    std::printf("[glm54] rank %d/%d loaded %.2f GiB in %.2fs (%.2f GB/s) | attn=%s | mtp=%s | vision=%s\n",
                tp.rank, tp.world_size, gib, dt, gib * 1.073741824 / std::max(dt, 1e-6),
                fp8_linear ? (any_nvfp4 ? "nvfp4+int6+fp8" : (any_int6 ? "int6-g32+fp8" : "fp8-g64")) : "bf16",
                mtp.valid ? (mtp.is_nvfp4 ? "nvfp4" : "bf16") : "off",
                vision.valid ? "on" : "off");
    return true;
}

} // namespace glm54
