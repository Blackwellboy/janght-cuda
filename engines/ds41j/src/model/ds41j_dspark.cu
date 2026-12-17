// ============================================================================
// ds41j_dspark.cu — Native 3-Layer DeepSeek-V4.1-Flash-1214 DSpark Drafter,
//                   Adaptive Depth Controller (No Hard Cap), & Skeleton SAM
// ============================================================================

#define DS41J_WITH_CUDA 1
#include "ds41j_dspark.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace ds41j::dspark {

// ============================================================================
// 1. Skeleton SAM (Fast Online N-gram Copy Drafter)
// ============================================================================
uint64_t SkeletonSam::hash4(int32_t a, int32_t b, int32_t c, int32_t d) noexcept {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint32_t v) {
        h ^= static_cast<uint64_t>(v);
        h *= 1099511628211ULL;
    };
    mix(static_cast<uint32_t>(a));
    mix(static_cast<uint32_t>(b));
    mix(static_cast<uint32_t>(c));
    mix(static_cast<uint32_t>(d));
    return h;
}

void SkeletonSam::reset() {
    hist_.clear();
    index4_.clear();
}

void SkeletonSam::feed(const int32_t* tokens, int count) {
    if (!tokens || count <= 0) return;
    hist_.reserve(hist_.size() + static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) feed_one(tokens[i]);
}

void SkeletonSam::feed_one(int32_t tok) {
    int pos = static_cast<int>(hist_.size());
    hist_.push_back(tok);
    if (pos >= 3) {
        uint64_t key = hash4(hist_[pos - 3], hist_[pos - 2], hist_[pos - 1], hist_[pos]);
        auto& e = index4_[key];
        e.pos[e.next_idx & 3u] = pos;
        e.next_idx = static_cast<uint8_t>((e.next_idx + 1u) & 3u);
    }
}

int SkeletonSam::draft(int max_k, int32_t* out_tokens, int min_match_len) const {
    const int n = static_cast<int>(hist_.size());
    if (n < 8 || max_k <= 0 || !out_tokens) return 0;
    const int tail = n - 1;
    uint64_t key = hash4(hist_[tail - 3], hist_[tail - 2], hist_[tail - 1], hist_[tail]);
    auto it = index4_.find(key);
    if (it == index4_.end()) return 0;

    int best_pos = -1;
    int best_len = 0;
    for (int slot = 0; slot < 4; ++slot) {
        int p = it->second.pos[slot];
        if (p < 3 || p >= tail - 1) continue; // must have continuation tokens before tail
        int mlen = 4;
        while (mlen < 64 && (p - mlen) >= 0 && (tail - mlen) >= 0 &&
               hist_[p - mlen] == hist_[tail - mlen]) {
            ++mlen;
        }
        if (mlen > best_len || (mlen == best_len && p > best_pos)) {
            best_len = mlen;
            best_pos = p;
        }
    }
    if (best_pos < 0 || best_len < min_match_len) return 0;
    int avail = std::min(max_k, tail - best_pos);
    if (avail <= 0) return 0;
    for (int j = 0; j < avail; ++j) {
        out_tokens[j] = hist_[best_pos + 1 + j];
    }
    return avail;
}

// ============================================================================
// 2. Adaptive Speculative Depth Controller (No Hard Cap!)
// ============================================================================
int AdaptiveDepthController::choose_k(int max_k, bool sam_hit, int sam_len) noexcept {
    if (max_k <= 0) return 0;
    if (sam_hit && sam_len >= 4) {
        // SAM has 0 ms GPU draft cost -> verify up to full SAM length (up to max_k)!
        return std::min(max_k, sam_len);
    }
    if (skip_remaining > 0) {
        --skip_remaining;
        return 0;
    }
    int k = cur_k;
    if (k < 2) k = 2;
    if (k > max_k) k = max_k;
    return k;
}

void AdaptiveDepthController::observe(int k_sent, int n_acc, float mean_conf) noexcept {
    if (k_sent <= 0) return;
    float rate = static_cast<float>(n_acc) / static_cast<float>(k_sent);
    ema_accept_rate = 0.75f * ema_accept_rate + 0.25f * rate;
    ema_accept_len  = 0.75f * ema_accept_len  + 0.25f * static_cast<float>(n_acc);

    if (n_acc == 0) {
        ++low_streak;
        if (low_streak >= 3 && ema_accept_rate < 0.12f) {
            // Brief cooldown when model is in pure random/creative high-entropy text
            skip_remaining = 1;
            cur_k = 3;
            low_streak = 0;
        } else {
            cur_k = std::max(3, cur_k - 1);
        }
        return;
    }
    low_streak = 0;

    // Freely expand K when acceptance saturates (never hard-capped at 5!)
    if (n_acc == k_sent && (ema_accept_rate > 0.75f || mean_conf > 0.70f)) {
        cur_k = std::min(kMaxVerifyRows - 1, cur_k + 2);
    } else if (rate >= 0.65f && ema_accept_rate >= 0.55f) {
        cur_k = std::min(kMaxVerifyRows - 1, cur_k + 1);
    } else if (rate < 0.25f && cur_k > 3) {
        cur_k = std::max(3, cur_k - 1);
    }
}

// ============================================================================
// 3. DSpark GPU Kernels
// ============================================================================
namespace {

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__global__ void __launch_bounds__(256, 4) k_dspark_commit_win(
    const __nv_bfloat16* __restrict__ kv_in,      // [C, 512]
    __nv_bfloat16* __restrict__ d_win,            // [max_slots, 3, 128, 512]
    int slot, int mtp_idx, int start_pos, int C
) {
    const int n_write = min(C, kSwaWindow);
    const int c_off = C - n_write;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_write * kHeadDim) return;
    const int r = idx / kHeadDim;
    const int d = idx - r * kHeadDim;
    const int c = c_off + r;
    const int ring_slot = (start_pos + c) & (kSwaWindow - 1);
    const size_t dst = ((static_cast<size_t>(slot) * kDsparkLayers + mtp_idx) * kSwaWindow + ring_slot) * kHeadDim + d;
    d_win[dst] = kv_in[static_cast<size_t>(c) * kHeadDim + d];
}

// DSpark Bidirectional Block + Past Target SWA Window Attention with exact `attn_sink`!
// 1 warp (32 lanes x 16 dims/lane = 512) per (query row m in [0..depth-1], head h in [0..heads_local-1]).
__global__ void __launch_bounds__(256, 3) k_dspark_bidir_swa_attn(
    const __nv_bfloat16* __restrict__ q,          // [depth, heads_local, 512]
    const __nv_bfloat16* __restrict__ d_win,      // [max_slots, 3, 128, 512]
    const __nv_bfloat16* __restrict__ kv_own,     // [depth, 512]
    const float* __restrict__ attn_sink,          // [heads_local]
    __nv_bfloat16* __restrict__ out,              // [depth, heads_local, 512]
    int slot, int mtp_idx, int start_pos, int win_valid, int depth, int heads_local
) {
    const int wg = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (wg >= depth * heads_local) return;
    const int m = wg / heads_local;
    const int h = wg - m * heads_local;
    const float sm_scale = 1.0f / sqrtf(static_cast<float>(kHeadDim));

    float qv[16];
    const __nv_bfloat16* qptr = q + (static_cast<size_t>(m) * heads_local + h) * kHeadDim + lane * 16;
    const uint4 q0 = *reinterpret_cast<const uint4*>(qptr + 0);
    const uint4 q1 = *reinterpret_cast<const uint4*>(qptr + 8);
    const uint32_t qu[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        qv[i * 2 + 0] = __uint_as_float(qu[i] << 16);
        qv[i * 2 + 1] = __uint_as_float(qu[i] & 0xffff0000u);
    }

    float max_l = attn_sink[h];
    float sum_e = 1.0f;
    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;

    auto attend_vec = [&](const __nv_bfloat16* kptr) {
        const uint4 k0 = *reinterpret_cast<const uint4*>(kptr + 0);
        const uint4 k1 = *reinterpret_cast<const uint4*>(kptr + 8);
        const uint32_t ku[8] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};
        float kv[16];
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            kv[i * 2 + 0] = __uint_as_float(ku[i] << 16);
            kv[i * 2 + 1] = __uint_as_float(ku[i] & 0xffff0000u);
            dot = fmaf(qv[i * 2 + 0], kv[i * 2 + 0], dot);
            dot = fmaf(qv[i * 2 + 1], kv[i * 2 + 1], dot);
        }
        float score = warp_sum_f32(dot) * sm_scale;
        float nm = fmaxf(max_l, score);
        float al = expf(max_l - nm);
        float w  = expf(score - nm);
        sum_e = sum_e * al + w;
#pragma unroll
        for (int i = 0; i < 16; ++i) acc[i] = fmaf(w, kv[i], acc[i] * al);
        max_l = nm;
    };

    // 1. Past target window: [start_pos - ctx_rows .. start_pos - 1]
    const int ctx_rows = min(win_valid, max(0, kSwaWindow - depth));
    const __nv_bfloat16* ring_base = d_win + (static_cast<size_t>(slot) * kDsparkLayers + mtp_idx) * (kSwaWindow * kHeadDim);
    for (int p = start_pos - ctx_rows; p < start_pos; ++p) {
        if (p < 0) continue;
        attend_vec(ring_base + static_cast<size_t>(p & (kSwaWindow - 1)) * kHeadDim + lane * 16);
    }

    // 2. Own draft block (full bidirectional attention across 0..depth-1!)
    for (int j = 0; j < depth; ++j) {
        attend_vec(kv_own + static_cast<size_t>(j) * kHeadDim + lane * 16);
    }

    const float inv_s = 1.0f / sum_e;
    __nv_bfloat16* optr = out + (static_cast<size_t>(m) * heads_local + h) * kHeadDim + lane * 16;
#pragma unroll
    for (int i = 0; i < 16; ++i) optr[i] = __float2bfloat16(acc[i] * inv_s);
}

// Fused Markov Head Argmax: finds local shard best of `base_logits[v] + dot(markov_head[v], me)`!
// Grid: 256 CTAs, Block: 256 threads (8 warps; each warp scores 1 vocab row at a time -> 256 dims = 8 elems/lane!)
__global__ void __launch_bounds__(256, 4) k_dspark_markov_argmax_p1(
    const float* __restrict__ base_logits,        // [V_local]
    const __nv_bfloat16* __restrict__ markov_head,// [V_local, 256]
    const __nv_bfloat16* __restrict__ me_vec,     // [256]
    float* __restrict__ blk_sc,                   // [256]
    int32_t* __restrict__ blk_id,                 // [256]
    int V_local, int vocab_offset
) {
    __shared__ float s_me[kDsparkMarkovRank];
    const int tid = threadIdx.x;
    if (tid < kDsparkMarkovRank) s_me[tid] = __bfloat162float(me_vec[tid]);
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gwarp = blockIdx.x * 8 + warp;
    const int stride = gridDim.x * 8;

    float best_sc = -1e30f;
    int32_t best_id = vocab_offset;

    for (int v = gwarp; v < V_local; v += stride) {
        const __nv_bfloat16* mh = markov_head + static_cast<size_t>(v) * kDsparkMarkovRank + lane * 8;
        const uint4 raw = *reinterpret_cast<const uint4*>(mh);
        const uint32_t u[4] = {raw.x, raw.y, raw.z, raw.w};
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            dot = fmaf(__uint_as_float(u[i] << 16),         s_me[lane * 8 + i * 2 + 0], dot);
            dot = fmaf(__uint_as_float(u[i] & 0xffff0000u), s_me[lane * 8 + i * 2 + 1], dot);
        }
        dot = warp_sum_f32(dot);
        if (lane == 0) {
            float sc = base_logits[v] + dot;
            int32_t gid = vocab_offset + v;
            if (sc > best_sc || (sc == best_sc && gid < best_id)) {
                best_sc = sc;
                best_id = gid;
            }
        }
    }

    __shared__ float s_wsc[8];
    __shared__ int32_t s_wid[8];
    if (lane == 0) { s_wsc[warp] = best_sc; s_wid[warp] = best_id; }
    __syncthreads();
    if (tid == 0) {
        float bs = -1e30f;
        int32_t bi = vocab_offset;
        for (int w = 0; w < 8; ++w) {
            if (s_wsc[w] > bs || (s_wsc[w] == bs && s_wid[w] < bi)) {
                bs = s_wsc[w];
                bi = s_wid[w];
            }
        }
        blk_sc[blockIdx.x] = bs;
        blk_id[blockIdx.x] = bi;
    }
}

__global__ void k_dspark_markov_argmax_p2(
    const float* __restrict__ blk_sc,
    const int32_t* __restrict__ blk_id,
    float* __restrict__ out_sc,
    int32_t* __restrict__ out_id,
    int n_blks
) {
    if (threadIdx.x != 0) return;
    float bs = -1e30f;
    int32_t bi = 0;
    for (int i = 0; i < n_blks; ++i) {
        if (blk_sc[i] > bs || (blk_sc[i] == bs && blk_id[i] < bi)) {
            bs = blk_sc[i];
            bi = blk_id[i];
        }
    }
    out_sc[0] = bs;
    out_id[0] = bi;
}

__global__ void k_dspark_confidence(
    const __nv_bfloat16* __restrict__ x_pre_row,  // [5120]
    const __nv_bfloat16* __restrict__ me_vec,     // [256]
    const __nv_bfloat16* __restrict__ conf_proj,  // [5376]
    float* __restrict__ out_conf
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float acc = 0.0f;
    for (int d = tid; d < kHiddenSize; d += 256) {
        acc = fmaf(__bfloat162float(x_pre_row[d]), __bfloat162float(conf_proj[d]), acc);
    }
    if (tid < kDsparkMarkovRank) {
        acc = fmaf(__bfloat162float(me_vec[tid]), __bfloat162float(conf_proj[kHiddenSize + tid]), acc);
    }
    acc = warp_sum_f32(acc);
    __shared__ float sw[8];
    if (lane == 0) sw[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += sw[w];
        out_conf[0] = 1.0f / (1.0f + expf(-tot));
    }
}

} // namespace

// ============================================================================
// 4. DsparkDrafter Host Methods
// ============================================================================
DsparkDrafter::~DsparkDrafter() { destroy(); }

bool DsparkDrafter::init(const LoadedRankWeights& weights, int max_slots, int max_draft_k,
                         const float* d_ord_cos, const float* d_ord_sin) {
    destroy();
    if (!weights.dspark.valid) {
        available_ = false;
        return true;
    }
    weights_ = &weights;
    d_ord_cos_ = d_ord_cos;
    d_ord_sin_ = d_ord_sin;
    max_slots_ = max_slots;
    max_k_ = std::max(max_draft_k, 16);
    heads_local_ = kNumHeads / weights.world_size;
    o_groups_local_ = kOGroups / weights.world_size;
    i_rank_ = kMoeInterSize / weights.world_size;
    v_local_ = weights.head.N;
    vocab_offset_ = weights.rank * v_local_;

    auto alloc = [](auto** p, size_t elems) -> bool {
        return cudaMalloc(reinterpret_cast<void**>(p), elems * sizeof(**p)) == cudaSuccess;
    };
    const size_t win_elems = static_cast<size_t>(max_slots_) * kDsparkLayers * kSwaWindow * kHeadDim;
    if (!alloc(&d_win_, win_elems) ||
        !alloc(&d_main_x_, static_cast<size_t>(kSwaWindow) * kHiddenSize) ||
        !alloc(&d_kv_seed_, static_cast<size_t>(kSwaWindow) * kHeadDim) ||
        !alloc(&d_emb_, static_cast<size_t>(max_k_) * kHiddenSize) ||
        !alloc(&d_h4_a_, static_cast<size_t>(max_k_) * kHcMult * kHiddenSize) ||
        !alloc(&d_h4_b_, static_cast<size_t>(max_k_) * kHcMult * kHiddenSize) ||
        !alloc(&d_pre_a_, static_cast<size_t>(max_k_) * kHcMult) ||
        !alloc(&d_pre_b_, static_cast<size_t>(max_k_) * kHcMult) ||
        !alloc(&d_post_, static_cast<size_t>(max_k_) * kHcMult) ||
        !alloc(&d_comb_, static_cast<size_t>(max_k_) * kHcMult * kHcMult) ||
        !alloc(&d_x_norm_, static_cast<size_t>(max_k_) * kHiddenSize) ||
        !alloc(&d_x_pre_, static_cast<size_t>(max_k_) * kHiddenSize) ||
        !alloc(&d_qr_, static_cast<size_t>(max_k_) * kQLoraRank) ||
        !alloc(&d_q_, static_cast<size_t>(max_k_) * heads_local_ * kHeadDim) ||
        !alloc(&d_kv_own_, static_cast<size_t>(max_k_) * kHeadDim) ||
        !alloc(&d_attn_out_, static_cast<size_t>(max_k_) * heads_local_ * kHeadDim) ||
        !alloc(&d_o_mid_, static_cast<size_t>(max_k_) * o_groups_local_ * kOLoraRank) ||
        !alloc(&d_branch_, static_cast<size_t>(max_k_) * kHiddenSize) ||
        !alloc(&d_logits_, static_cast<size_t>(max_k_) * v_local_) ||
        !alloc(&d_ids_, static_cast<size_t>(max_k_)) ||
        !alloc(&d_me_vec_, kDsparkMarkovRank) ||
        !alloc(&d_best_sc_, 1) ||
        !alloc(&d_best_id_, 1) ||
        !alloc(&d_conf_out_, 1) ||
        !alloc(&d_blk_sc_, 256) ||
        !alloc(&d_blk_id_, 256)) {
        destroy();
        return false;
    }
    CUDA_CHECK(cudaMemset(d_win_, 0, win_elems * sizeof(__nv_bfloat16)));
    win_last_pos_.assign(max_slots_, -1);
    win_valid_.assign(max_slots_, 0);
    available_ = true;
    return true;
}

void DsparkDrafter::destroy() {
    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    freep(d_win_); freep(d_main_x_); freep(d_kv_seed_);
    freep(d_emb_); freep(d_h4_a_); freep(d_h4_b_);
    freep(d_pre_a_); freep(d_pre_b_); freep(d_post_); freep(d_comb_);
    freep(d_x_norm_); freep(d_x_pre_); freep(d_qr_); freep(d_q_);
    freep(d_kv_own_); freep(d_attn_out_); freep(d_o_mid_); freep(d_branch_);
    freep(d_logits_); freep(d_ids_); freep(d_me_vec_);
    freep(d_best_sc_); freep(d_best_id_); freep(d_conf_out_);
    freep(d_blk_sc_); freep(d_blk_id_);
    available_ = false;
}

void DsparkDrafter::reset_slot(int slot) {
    if (slot >= 0 && slot < max_slots_) {
        win_last_pos_[slot] = -1;
        win_valid_[slot] = 0;
    }
}

void DsparkDrafter::fork_slot(int src_slot, int dst_slot, int seq_len, cudaStream_t stream) {
    if (!available_ || src_slot == dst_slot) return;
    const size_t slot_elems = static_cast<size_t>(kDsparkLayers) * kSwaWindow * kHeadDim;
    CUDA_CHECK(cudaMemcpyAsync(d_win_ + static_cast<size_t>(dst_slot) * slot_elems,
                               d_win_ + static_cast<size_t>(src_slot) * slot_elems,
                               slot_elems * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToDevice, stream));
    win_last_pos_[dst_slot] = std::min(win_last_pos_[src_slot], seq_len - 1);
    win_valid_[dst_slot]    = std::min(win_valid_[src_slot], seq_len);
}

void DsparkDrafter::rollback_slot(int slot, int new_seq_len) {
    if (slot < 0 || slot >= max_slots_) return;
    if (new_seq_len <= 0) {
        win_last_pos_[slot] = -1;
        win_valid_[slot] = 0;
    } else if (win_last_pos_[slot] >= new_seq_len) {
        int drop = win_last_pos_[slot] - (new_seq_len - 1);
        win_last_pos_[slot] = new_seq_len - 1;
        win_valid_[slot] = std::max(0, win_valid_[slot] - drop);
    }
}

void DsparkDrafter::seed_from_taps(
    int slot,
    const __nv_bfloat16* d_taps,
    int start_pos, int C,
    kernels::MxFp8Workspace& mws,
    cudaStream_t stream
) {
    if (!available_ || C <= 0) return;
    const auto& dsp = weights_->dspark;
    // If C > 128, only the trailing 128 rows survive in the 128-token SWA ring!
    int use_c = std::min(C, kSwaWindow);
    const __nv_bfloat16* taps_ptr = d_taps + static_cast<size_t>(C - use_c) * (3ULL * kHiddenSize);
    int sp = start_pos + (C - use_c);

    // 1. main_x = rms_norm(main_proj(taps [use_c, 15360]), main_norm)
    kernels::mxfp8_linear(mws, taps_ptr, dsp.main_proj, d_main_x_, use_c, stream);
    kernels::rms_norm_bf16(d_main_x_, static_cast<const __nv_bfloat16*>(dsp.main_norm),
                           d_main_x_, use_c, kHiddenSize, kRmsNormEps, stream);

    const float* cos_p = d_ord_cos_ + static_cast<size_t>(sp) * 32;
    const float* sin_p = d_ord_sin_ + static_cast<size_t>(sp) * 32;

    // 2. Project wkv + kv_norm + ordinary RoPE + FP8 qdq -> DSpark SWA ring for all 3 MTP layers!
    for (int m = 0; m < kDsparkLayers; ++m) {
        const auto& dl = dsp.layers[m];
        kernels::mxfp8_linear(mws, d_main_x_, dl.wkv, d_kv_seed_, use_c, stream, /*x_already_quantized=*/(m > 0));
        kernels::rms_norm_bf16(d_kv_seed_, static_cast<const __nv_bfloat16*>(dl.kv_norm),
                               d_kv_seed_, use_c, kHeadDim, kRmsNormEps, stream);
        kernels::rope_apply_inplace(d_kv_seed_, nullptr, cos_p, sin_p, use_c, 1, kHeadDim, stream, false);
        kernels::act_quant_dequant_fp8_inplace(d_kv_seed_, use_c, kHeadDim, stream);
        int tot = use_c * kHeadDim;
        k_dspark_commit_win<<<(tot + 255) / 256, 256, 0, stream>>>(
            d_kv_seed_, d_win_, slot, m, sp, use_c);
    }

    // Update valid window tracking
    int end_pos = sp + use_c - 1;
    if (win_last_pos_[slot] < 0 || sp > win_last_pos_[slot] + 1) {
        win_valid_[slot] = use_c;
    } else {
        int added = std::max(0, end_pos - win_last_pos_[slot]);
        win_valid_[slot] = std::min(kSwaWindow, win_valid_[slot] + added);
    }
    win_last_pos_[slot] = end_pos;
}

int DsparkDrafter::draft_block(
    int slot,
    int32_t anchor_token,
    int start_pos,
    int K,
    kernels::MxFp8Workspace& mws,
    kernels::MoeWorkspace& moe_ws,
    comm::DirectComm& comm,
    int32_t* h_out_tokens,
    float* h_out_conf,
    cudaStream_t stream
) {
    if (!available_ || K <= 0) return 0;
    K = std::min(K, max_k_);
    const auto& dsp = weights_->dspark;

    // 1. Build input ids = [anchor_token, noise, noise, ..., noise]
    int32_t h_ids[kMaxVerifyRows];
    h_ids[0] = anchor_token;
    for (int i = 1; i < K; ++i) h_ids[i] = dsp.noise_token_id;
    CUDA_CHECK(cudaMemcpyAsync(d_ids_, h_ids, static_cast<size_t>(K) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    // 2. Embed + TP=2 AllReduce + mHC expand
    kernels::affine_embed_lookup(weights_->embed, d_ids_, d_emb_, K, vocab_offset_, stream);
    if (comm.is_distributed()) {
        comm.allreduce_bf16_inplace(d_emb_, static_cast<size_t>(K) * kHiddenSize, stream);
    }
    kernels::mhc_expand_embed(d_emb_, d_h4_a_, d_pre_a_, K, stream);

    const float* cos_p = d_ord_cos_ + static_cast<size_t>(start_pos) * 32;
    const float* sin_p = d_ord_sin_ + static_cast<size_t>(start_pos) * 32;
    const int win_v = (win_last_pos_[slot] == start_pos - 1) ? win_valid_[slot] : 0;

    // 3. Run 3 DSpark layers (mtp.0, mtp.1, mtp.2)
    for (int m = 0; m < kDsparkLayers; ++m) {
        const auto& dl = dsp.layers[m];

        // Attention sub-block
        kernels::mhc_pre_and_norm(d_h4_a_, d_pre_a_, dl.hc_attn,
                                  static_cast<const __nv_bfloat16*>(dl.attn_norm),
                                  d_pre_b_, d_post_, d_comb_, d_x_norm_, K, stream);
        kernels::mxfp8_linear(mws, d_x_norm_, dl.wq_a, d_qr_, K, stream);
        kernels::rms_norm_bf16(d_qr_, static_cast<const __nv_bfloat16*>(dl.q_norm), d_qr_, K, kQLoraRank, kRmsNormEps, stream);
        kernels::mxfp8_linear(mws, d_qr_, dl.wq_b, d_q_, K, stream);

        kernels::mxfp8_linear(mws, d_x_norm_, dl.wkv, d_kv_own_, K, stream);
        kernels::rms_norm_bf16(d_kv_own_, static_cast<const __nv_bfloat16*>(dl.kv_norm), d_kv_own_, K, kHeadDim, kRmsNormEps, stream);

        kernels::rope_apply_inplace(d_q_, nullptr, cos_p, sin_p, K, heads_local_, kHeadDim, stream, false);
        kernels::rope_apply_inplace(d_kv_own_, nullptr, cos_p, sin_p, K, 1, kHeadDim, stream, false);
        kernels::act_quant_dequant_fp8_inplace(d_kv_own_, K, kHeadDim, stream);

        int n_warps = K * heads_local_;
        k_dspark_bidir_swa_attn<<<(n_warps + 7) / 8, 256, 0, stream>>>(
            d_q_, d_win_, d_kv_own_, dl.attn_sink, d_attn_out_,
            slot, m, start_pos, win_v, K, heads_local_);
        kernels::rope_apply_inplace(d_attn_out_, nullptr, cos_p, sin_p, K, heads_local_, kHeadDim, stream, /*inverse=*/true);
        kernels::act_quant_dequant_fp8_inplace(d_attn_out_, K, heads_local_ * kHeadDim, stream);

        kernels::mxfp8_grouped_woa(mws, d_attn_out_, dl.wo_a, d_o_mid_, K, o_groups_local_, stream);
        kernels::mxfp8_linear(mws, d_o_mid_, dl.wo_b, d_branch_, K, stream);
        if (comm.is_distributed()) {
            comm.allreduce_bf16_inplace(d_branch_, static_cast<size_t>(K) * kHiddenSize, stream);
        }
        kernels::mhc_post_combine(d_h4_a_, d_branch_, d_post_, d_comb_, d_h4_b_, K, stream);

        // MoE FFN sub-block (128 experts, top-3 + 1 shared expert)
        kernels::mhc_pre_and_norm(d_h4_b_, d_pre_b_, dl.hc_ffn,
                                  static_cast<const __nv_bfloat16*>(dl.ffn_norm),
                                  d_pre_a_, d_post_, d_comb_, d_x_norm_, K, stream);
        kernels::moe_router_1214(d_x_norm_, static_cast<const __nv_bfloat16*>(dl.gate_weight),
                                 dl.gate_bias, nullptr, nullptr,
                                 moe_ws.d_topk_ids, moe_ws.d_topk_wts,
                                 K, kDsparkExperts, kDsparkTopK, kRoutedScale, stream);
        kernels::mxfp8_linear(mws, d_x_norm_, dl.shared_w1, moe_ws.d_sh_g, K, stream);
        kernels::mxfp8_linear(mws, d_x_norm_, dl.shared_w3, moe_ws.d_sh_u, K, stream, /*x_already_quantized=*/true);
        kernels::swiglu_limit_bf16(moe_ws.d_sh_g, moe_ws.d_sh_u, moe_ws.d_sh_g, K, i_rank_, kSwiGluLimit, stream);
        kernels::mxfp8_linear(mws, moe_ws.d_sh_g, dl.shared_w2, d_branch_, K, stream);
        kernels::janght_moe_routed_forward(
            moe_ws, d_x_norm_, moe_ws.d_topk_ids, moe_ws.d_topk_wts,
            dl.exp_gate, dl.exp_up, dl.exp_down,
            d_branch_, K, kDsparkTopK, kSwiGluLimit, /*add_to_y=*/true, stream);
        if (comm.is_distributed()) {
            comm.allreduce_bf16_inplace(d_branch_, static_cast<size_t>(K) * kHiddenSize, stream);
        }
        kernels::mhc_post_combine(d_h4_b_, d_branch_, d_post_, d_comb_, d_h4_a_, K, stream);
    }

    // 4. Final collapse + mtp.2.norm + full-vocab base logits [K, V_local]
    kernels::mhc_collapse_norm(d_h4_a_, d_pre_a_, static_cast<const __nv_bfloat16*>(dsp.final_norm),
                               d_x_norm_, K, stream, d_x_pre_);
    kernels::affine_lm_head(weights_->head, d_x_norm_, d_logits_, K, stream);

    // 5. Autoregressive Markov Chain + Confidence Head across j = 0..K-1!
    int32_t cur_tok = anchor_token;
    int emitted = 0;
    const __nv_bfloat16* me_tab = static_cast<const __nv_bfloat16*>(dsp.markov_embed);
    const __nv_bfloat16* mh_tab = static_cast<const __nv_bfloat16*>(dsp.markov_head);
    const __nv_bfloat16* cf_w   = static_cast<const __nv_bfloat16*>(dsp.conf_proj);

    for (int j = 0; j < K; ++j) {
        // Fetch 256-BF16 markov_embed[cur_tok] (replicated via 512 B exchange on TP=2)
        if (!comm.is_distributed()) {
            int local_t = std::max(0, std::min(v_local_ - 1, cur_tok));
            CUDA_CHECK(cudaMemcpyAsync(d_me_vec_, me_tab + static_cast<size_t>(local_t) * kDsparkMarkovRank,
                                       kDsparkMarkovRank * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
        } else {
            uint16_t h_send[kDsparkMarkovRank]{};
            uint16_t h_recv[kDsparkMarkovRank]{};
            int local_t = cur_tok - vocab_offset_;
            if (local_t >= 0 && local_t < v_local_) {
                CUDA_CHECK(cudaMemcpyAsync(h_send, me_tab + static_cast<size_t>(local_t) * kDsparkMarkovRank,
                                           sizeof(h_send), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            comm.exchange_small(h_send, h_recv, sizeof(h_send));
            const uint16_t* active = (local_t >= 0 && local_t < v_local_) ? h_send : h_recv;
            CUDA_CHECK(cudaMemcpyAsync(d_me_vec_, active, sizeof(h_send), cudaMemcpyHostToDevice, stream));
        }

        // Score `base_logits[j] + markov_head @ me` -> argmax on local shard!
        const float* lrow = d_logits_ + static_cast<size_t>(j) * v_local_;
        k_dspark_markov_argmax_p1<<<256, 256, 0, stream>>>(
            lrow, mh_tab, d_me_vec_, d_blk_sc_, d_blk_id_, v_local_, vocab_offset_);
        k_dspark_markov_argmax_p2<<<1, 32, 0, stream>>>(d_blk_sc_, d_blk_id_, d_best_sc_, d_best_id_, 256);

        // Confidence head on x_pre[j] + me
        if (cf_w) {
            k_dspark_confidence<<<1, 256, 0, stream>>>(
                d_x_pre_ + static_cast<size_t>(j) * kHiddenSize, d_me_vec_, cf_w, d_conf_out_);
        }

        struct Cand { float sc; int32_t id; float conf; };
        Cand local_c{-1e30f, 0, 0.5f};
        CUDA_CHECK(cudaMemcpyAsync(&local_c.sc, d_best_sc_, 4, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(&local_c.id, d_best_id_, 4, cudaMemcpyDeviceToHost, stream));
        if (cf_w) CUDA_CHECK(cudaMemcpyAsync(&local_c.conf, d_conf_out_, 4, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        Cand win = local_c;
        if (comm.is_distributed()) {
            Cand peer_c{};
            comm.exchange_small(&local_c, &peer_c, sizeof(Cand));
            if (peer_c.sc > win.sc || (peer_c.sc == win.sc && peer_c.id < win.id)) {
                win.sc = peer_c.sc;
                win.id = peer_c.id;
            }
        }

        h_out_tokens[j] = win.id;
        if (h_out_conf) h_out_conf[j] = win.conf;
        cur_tok = win.id;
        emitted = j + 1;

        // Early stop if EOS drafted (no need to draft past EOS) or confidence crashes after j>=2!
        if (win.id == kEosTokenId) break;
        if (cf_w && j >= 2 && win.conf < 0.15f) break;
    }

    return emitted;
}

} // namespace ds41j::dspark
