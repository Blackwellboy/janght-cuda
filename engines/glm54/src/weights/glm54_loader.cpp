// ============================================================================
// glm54_loader.cpp — 8-Thread O_DIRECT NVMe -> Single 256B-Aligned GPU Slab
//                    Rank Loader for DGX Spark GB10 UMA (0 OS Page Cache!)
// ============================================================================

#define GLM54_WITH_CUDA 1
#include "glm54_pack.h"

#include <cuda_runtime.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace glm54 {
namespace {

static size_t align256(size_t v) noexcept { return (v + 255ULL) & ~255ULL; }

static bool pread_direct_chunked(
    const std::string& path,
    const std::vector<PackEntry>& entries,
    const std::vector<size_t>& indices,
    const std::vector<size_t>& dst_offsets,
    uint8_t* d_slab,
    std::string* err)
{
    constexpr int kThreads = 8;
    constexpr size_t kChunkBytes = 32ULL << 20; // 32 MiB O_DIRECT buffer per thread

    // Build contiguous read tasks covering each entry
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
    std::string first_err;

    auto worker = [&]() {
        int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
        bool direct = (fd >= 0);
        if (!direct) fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            failed.store(true);
            return;
        }
        void* bounce = nullptr;
        if (::posix_memalign(&bounce, 4096, kChunkBytes + 4096) != 0 || !bounce) {
            ::close(fd);
            failed.store(true);
            return;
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
            if (got < t.nbytes) {
                failed.store(true);
                break;
            }
            if (cudaMemcpy(d_slab + t.dst_off, bounce, t.nbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                failed.store(true);
                break;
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
    int dev_id)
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
    size_t core_bytes = 0, vis_bytes = 0;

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

    // Bind device pointers by tensor name
    std::unordered_map<std::string, const void*> ptrs;
    ptrs.reserve(entries.size());
    for (size_t k = 0; k < core_idx.size(); ++k) {
        ptrs[entries[core_idx[k]].name] = static_cast<const uint8_t*>(d_slab) + core_off[k];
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

    embed_w        = req("embed_tokens");
    final_norm     = req("final_norm");
    lm_head_w      = req("lm_head");
    loop_gate_w[0] = req("loop_gate.0.w");
    loop_gate_w[1] = req("loop_gate.1.w");
    d_loop_gate_b  = static_cast<const float*>(req("loop_gate.b"));
    if (!embed_w || !final_norm || !lm_head_w || !loop_gate_w[0] || !loop_gate_w[1] || !d_loop_gate_b) {
        destroy();
        return false;
    }
    cudaMemcpy(loop_gate_b, d_loop_gate_b, sizeof(loop_gate_b), cudaMemcpyDeviceToHost);

    auto bind_layer = [&](LayerWeights& lw, const std::string& pfx, int L, bool is_nvfp4) -> bool {
        lw.in_norm        = req(pfx + ".in_norm");
        lw.post_norm      = req(pfx + ".post_norm");
        lw.attn.qkv_a_w   = req(pfx + ".qkv_a_w");
        lw.attn.q_a_norm  = req(pfx + ".q_a_norm");
        lw.attn.kv_a_norm = req(pfx + ".kv_a_norm");
        lw.attn.q_b_w     = req(pfx + ".q_b_w");
        lw.attn.w_uk      = req(pfx + ".w_uk");
        lw.attn.w_uv      = req(pfx + ".w_uv");
        lw.attn.o_proj_w  = req(pfx + ".o_proj_w");
        if (!lw.in_norm || !lw.post_norm || !lw.attn.qkv_a_w || !lw.attn.q_a_norm ||
            !lw.attn.kv_a_norm || !lw.attn.q_b_w || !lw.attn.w_uk || !lw.attn.w_uv || !lw.attn.o_proj_w) return false;
        lw.attn.has_indexer = is_full_indexer_layer(L);
        if (lw.attn.has_indexer) {
            lw.attn.idx_wq_b  = req(pfx + ".idx_wq_b");
            lw.attn.idx_wk    = req(pfx + ".idx_wk");
            lw.attn.idx_kn_w  = static_cast<const float*>(req(pfx + ".idx_kn_w"));
            lw.attn.idx_kn_b  = static_cast<const float*>(req(pfx + ".idx_kn_b"));
            lw.attn.idx_wproj = req(pfx + ".idx_wproj");
            if (!lw.attn.idx_wq_b || !lw.attn.idx_wk || !lw.attn.idx_kn_w ||
                !lw.attn.idx_kn_b || !lw.attn.idx_wproj) return false;
        }
        lw.is_dense = is_dense_layer(L);
        if (lw.is_dense) {
            lw.dense.gate_up_w = req(pfx + ".dense_gate_up_w");
            lw.dense.down_w    = req(pfx + ".dense_down_w");
            if (!lw.dense.gate_up_w || !lw.dense.down_w) return false;
        } else {
            lw.moe.router_w     = req(pfx + ".router_w");
            lw.moe.router_bias  = static_cast<const float*>(req(pfx + ".router_bias"));
            lw.moe.sh_gate_up_w = req(pfx + ".sh_gate_up_w");
            lw.moe.sh_down_w    = req(pfx + ".sh_down_w");
            if (!lw.moe.router_w || !lw.moe.router_bias || !lw.moe.sh_gate_up_w || !lw.moe.sh_down_w) return false;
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
    std::printf("[glm54] rank %d/%d loaded %.2f GiB in %.2fs (%.2f GB/s) | mtp=%s | vision=%s\n",
                tp.rank, tp.world_size, gib, dt, gib * 1.073741824 / std::max(dt, 1e-6),
                mtp.valid ? (mtp.is_nvfp4 ? "nvfp4" : "bf16") : "off",
                vision.valid ? "on" : "off");
    return true;
}

} // namespace glm54
