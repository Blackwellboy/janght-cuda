#include "ds41j_kernels.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>

namespace ds41j::kernels {
namespace {

__device__ __forceinline__ uint4 aff_ld_stream_u4(const void* p) {
    uint4 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
#else
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
#endif
    return r;
}

// ============================================================================
// Affine6 / Affine8 (group_size = 64) Embed Lookup
// ============================================================================
template <int BITS>
__global__ void __launch_bounds__(256, 4) k_affine_embed_lookup(
    const uint32_t* __restrict__ w,         // [V_local, K*BITS/32]
    const __nv_bfloat16* __restrict__ sc,   // [V_local, K/64]
    const __nv_bfloat16* __restrict__ bi,   // [V_local, K/64]
    const int32_t* __restrict__ ids,        // [M]
    __nv_bfloat16* __restrict__ out,        // [M, K]
    int M, int K, int V_local, int vocab_offset
) {
    const int m = blockIdx.y;
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || k >= K) return;

    const int tok = ids[m] - vocab_offset;
    if (tok < 0 || tok >= V_local) {
        out[static_cast<size_t>(m) * K + k] = __float2bfloat16(0.0f);
        return;
    }

    const int row_words = (K * BITS) >> 5;
    const int groups = K >> 6;
    const int g = k >> 6;
    const float s = __bfloat162float(__ldg(sc + static_cast<size_t>(tok) * groups + g));
    const float b = __bfloat162float(__ldg(bi + static_cast<size_t>(tok) * groups + g));

    const uint32_t* wr = w + static_cast<size_t>(tok) * row_words;
    uint32_t q = 0u;
    if constexpr (BITS == 8) {
        uint32_t word = __ldg(wr + (k >> 2));
        q = (word >> ((k & 3) * 8)) & 0xFFu;
    } else if constexpr (BITS == 6) {
        const int bit = k * 6;
        const int wi = bit >> 5;
        const int sh = bit & 31;
        uint32_t v = __ldg(wr + wi) >> sh;
        if (sh > 26) v |= __ldg(wr + wi + 1) << (32 - sh);
        q = v & 0x3Fu;
    }
    out[static_cast<size_t>(m) * K + k] = __float2bfloat16(fmaf(static_cast<float>(q), s, b));
}

// ============================================================================
// Affine6 / Affine8 (g64) Full Dequantize -> BF16 (used for Vision ViT / Aligner)
// ============================================================================
template <int BITS>
__global__ void __launch_bounds__(256, 4) k_affine_dequant_bf16(
    const uint32_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ sc,
    const __nv_bfloat16* __restrict__ bi,
    __nv_bfloat16* __restrict__ out,
    int N, int K
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(N) * K;
    if (idx >= tot) return;
    const int n = static_cast<int>(idx / K);
    const int k = static_cast<int>(idx - static_cast<size_t>(n) * K);
    const int row_words = (K * BITS) >> 5;
    const int groups = K >> 6;
    const int g = k >> 6;
    const float s = __bfloat162float(__ldg(sc + static_cast<size_t>(n) * groups + g));
    const float b = __bfloat162float(__ldg(bi + static_cast<size_t>(n) * groups + g));
    const uint32_t* wr = w + static_cast<size_t>(n) * row_words;
    uint32_t q = 0u;
    if constexpr (BITS == 8) {
        q = (__ldg(wr + (k >> 2)) >> ((k & 3) * 8)) & 0xFFu;
    } else if constexpr (BITS == 6) {
        const int bit = k * 6;
        const int wi = bit >> 5;
        const int sh = bit & 31;
        uint32_t v = __ldg(wr + wi) >> sh;
        if (sh > 26) v |= __ldg(wr + wi + 1) << (32 - sh);
        q = v & 0x3Fu;
    }
    out[idx] = __float2bfloat16(fmaf(static_cast<float>(q), s, b));
}

__device__ __forceinline__ uint32_t aff_ld_stream_u32(const void* p) {
    uint32_t r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];\n" : "=r"(r) : "l"(p));
#else
    asm volatile("ld.global.cs.u32 %0, [%1];\n" : "=r"(r) : "l"(p));
#endif
    return r;
}

// ============================================================================
// Wave-2 / Pack C8 Blackwell Roofline Coalesced Multi-Row Affine6 & Affine8 LM Head
// - 8 warps/CTA = 8 vocab rows/CTA; processes K in K_TILE=512 (8 groups of 64)
// - Stages x[0..BM-1, k0..k0+511] in SMEM ONCE per tile (shared by all 8 warps!)
// - BM=1..16 uses 16 KiB SMEM; BM=17..32 processes 2x16 row passes over the
//   EXACT same already-unpacked weights in registers -> reads 165 MB lm_head ONCE!
// ============================================================================
template <int BITS, int MAX_M, int PASSES = 1>
__global__ void __launch_bounds__(256, (PASSES == 1) ? 4 : 2) k_affine_lm_head_mr(
    const uint32_t* __restrict__ w,         // [N, K*BITS/32]
    const __nv_bfloat16* __restrict__ sc,   // [N, K/64]
    const __nv_bfloat16* __restrict__ bi,   // [N, K/64]
    const __nv_bfloat16* __restrict__ x,    // [M, K]
    float* __restrict__ logits,             // [M, N]
    int M, int N, int K
) {
    constexpr int K_TILE = 512;             // 8 groups of 64 weights
    constexpr int TOT_M  = MAX_M * PASSES;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = blockIdx.x * 8 + warp;

    const int groups    = K >> 6;           // 80 for K=5120
    const int row_words = (K * BITS) >> 5;  // 960 (6b) or 1280 (8b)
    const uint32_t* wr = w + static_cast<size_t>(min(row, N - 1)) * row_words;
    const __nv_bfloat16* scr = sc + static_cast<size_t>(min(row, N - 1)) * groups;
    const __nv_bfloat16* bir = bi + static_cast<size_t>(min(row, N - 1)) * groups;

    __shared__ alignas(16) __nv_bfloat16 s_x[TOT_M][K_TILE]; // 16 KiB (PASSES=1) or 32 KiB (PASSES=2)
    __shared__ alignas(16) uint32_t s_w6[8][96];             // 3 KiB (only used for BITS==6)

    float acc[TOT_M];
#pragma unroll
    for (int m = 0; m < TOT_M; ++m) acc[m] = 0.0f;

    const int g_in_tile = lane >> 2;        // 0..7 (which group of 64)
    const int k_lane    = lane << 4;        // 0, 16, ..., 496

    for (int k0 = 0; k0 < K; k0 += K_TILE) {
        // Coalesced CTA-wide load of x[0..M-1, k0..k0+511] into SMEM (64 uint4s per row)
        const int tot_u4 = M * (K_TILE / 8);
        for (int idx = tid; idx < tot_u4; idx += 256) {
            const int m  = idx >> 6;        // idx / 64
            const int c8 = idx & 63;        // 0..63 (each uint4 = 8 BF16s)
            *reinterpret_cast<uint4*>(&s_x[m][c8 * 8]) =
                __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * K + k0 + c8 * 8));
        }
        __syncthreads();

        if (row < N) {
            const int g_abs = (k0 >> 6) + g_in_tile;
            const float s = __bfloat162float(__ldg(scr + g_abs));
            const float b = __bfloat162float(__ldg(bir + g_abs));

            float qv[16];
            if constexpr (BITS == 8) {
                // 32 lanes x 1 uint4 = 512 bytes PERFECTLY COALESCED per warp!
                const uint4* wp4 = reinterpret_cast<const uint4*>(wr + (k0 >> 2));
                const uint4 v = aff_ld_stream_u4(wp4 + lane);
                const uint32_t uu[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    qv[i * 4 + 0] = static_cast<float>( uu[i]        & 0xFFu);
                    qv[i * 4 + 1] = static_cast<float>((uu[i] >>  8) & 0xFFu);
                    qv[i * 4 + 2] = static_cast<float>((uu[i] >> 16) & 0xFFu);
                    qv[i * 4 + 3] = static_cast<float>((uu[i] >> 24) & 0xFFu);
                }
            } else if constexpr (BITS == 6) {
                // 96 u32 words = 3 x 32-lane coalesced 128-byte streaming loads into s_w6[warp]!
                const uint32_t* wtile = wr + (k0 >> 6) * 12;
                s_w6[warp][lane +  0] = aff_ld_stream_u32(wtile + lane +  0);
                s_w6[warp][lane + 32] = aff_ld_stream_u32(wtile + lane + 32);
                s_w6[warp][lane + 64] = aff_ld_stream_u32(wtile + lane + 64);
                __syncwarp();
                const uint32_t w0 = s_w6[warp][lane * 3 + 0];
                const uint32_t w1 = s_w6[warp][lane * 3 + 1];
                const uint32_t w2 = s_w6[warp][lane * 3 + 2];
                qv[ 0] = static_cast<float>( w0        & 63u);
                qv[ 1] = static_cast<float>((w0 >>  6) & 63u);
                qv[ 2] = static_cast<float>((w0 >> 12) & 63u);
                qv[ 3] = static_cast<float>((w0 >> 18) & 63u);
                qv[ 4] = static_cast<float>((w0 >> 24) & 63u);
                qv[ 5] = static_cast<float>(((w0 >> 30) | (w1 << 2)) & 63u);
                qv[ 6] = static_cast<float>((w1 >>  4) & 63u);
                qv[ 7] = static_cast<float>((w1 >> 10) & 63u);
                qv[ 8] = static_cast<float>((w1 >> 16) & 63u);
                qv[ 9] = static_cast<float>((w1 >> 22) & 63u);
                qv[10] = static_cast<float>(((w1 >> 28) | (w2 << 4)) & 63u);
                qv[11] = static_cast<float>((w2 >>  2) & 63u);
                qv[12] = static_cast<float>((w2 >>  8) & 63u);
                qv[13] = static_cast<float>((w2 >> 14) & 63u);
                qv[14] = static_cast<float>((w2 >> 20) & 63u);
                qv[15] = static_cast<float>((w2 >> 26) & 63u);
            }

            // Fuse scale/bias directly into 16 dequantized weights ONCE -> reuse across ALL M rows!
#pragma unroll
            for (int i = 0; i < 16; ++i) qv[i] = fmaf(qv[i], s, b);

#pragma unroll
            for (int m = 0; m < TOT_M; ++m) {
                if (m < M) {
                    const uint4 xa = *reinterpret_cast<const uint4*>(&s_x[m][k_lane + 0]);
                    const uint4 xb = *reinterpret_cast<const uint4*>(&s_x[m][k_lane + 8]);
                    float a = acc[m];
                    a = fmaf(__uint_as_float(xa.x << 16),         qv[ 0], a);
                    a = fmaf(__uint_as_float(xa.x & 0xffff0000u), qv[ 1], a);
                    a = fmaf(__uint_as_float(xa.y << 16),         qv[ 2], a);
                    a = fmaf(__uint_as_float(xa.y & 0xffff0000u), qv[ 3], a);
                    a = fmaf(__uint_as_float(xa.z << 16),         qv[ 4], a);
                    a = fmaf(__uint_as_float(xa.z & 0xffff0000u), qv[ 5], a);
                    a = fmaf(__uint_as_float(xa.w << 16),         qv[ 6], a);
                    a = fmaf(__uint_as_float(xa.w & 0xffff0000u), qv[ 7], a);
                    a = fmaf(__uint_as_float(xb.x << 16),         qv[ 8], a);
                    a = fmaf(__uint_as_float(xb.x & 0xffff0000u), qv[ 9], a);
                    a = fmaf(__uint_as_float(xb.y << 16),         qv[10], a);
                    a = fmaf(__uint_as_float(xb.y & 0xffff0000u), qv[11], a);
                    a = fmaf(__uint_as_float(xb.z << 16),         qv[12], a);
                    a = fmaf(__uint_as_float(xb.z & 0xffff0000u), qv[13], a);
                    a = fmaf(__uint_as_float(xb.w << 16),         qv[14], a);
                    a = fmaf(__uint_as_float(xb.w & 0xffff0000u), qv[15], a);
                    acc[m] = a;
                }
            }
        }
        __syncthreads();
    }

    if (row < N) {
#pragma unroll
        for (int m = 0; m < TOT_M; ++m) {
            if (m < M) {
                float v = acc[m];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    v += __shfl_xor_sync(0xffffffffu, v, off);
                }
                if (lane == 0) {
                    logits[static_cast<size_t>(m) * N + row] = v;
                }
            }
        }
    }
}

// ============================================================================
// Exact FP64 Philox4x32-10 Gumbel-Max / Greedy Local Shard Sampler
// Matches ds41-fast's exact 52-bit clamped u in [2^-53, 1 - 2^-53] contract!
// ============================================================================
__device__ __forceinline__ uint4 philox4x32_10(uint4 ctr, uint2 key) {
    constexpr uint32_t kM0 = 0xD2511F53u;
    constexpr uint32_t kM1 = 0xCD9E8D57u;
    constexpr uint32_t kW0 = 0x9E3779B9u;
    constexpr uint32_t kW1 = 0xBB67AE85u;
#pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint64_t p0 = static_cast<uint64_t>(kM0) * ctr.x;
        uint64_t p1 = static_cast<uint64_t>(kM1) * ctr.z;
        uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        uint32_t lo0 = static_cast<uint32_t>(p0);
        uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        uint32_t lo1 = static_cast<uint32_t>(p1);
        ctr = make_uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
        key.x += kW0;
        key.y += kW1;
    }
    return ctr;
}

__device__ __forceinline__ double philox_gumbel_f64(uint64_t seed, uint64_t step, uint32_t vocab_id) {
    uint4 ctr = make_uint4(vocab_id, static_cast<uint32_t>(step), static_cast<uint32_t>(step >> 32), 0x47554D42u);
    uint2 key = make_uint2(static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32));
    uint4 rnd = philox4x32_10(ctr, key);
    uint64_t u53 = ((static_cast<uint64_t>(rnd.x) << 21) ^ static_cast<uint64_t>(rnd.y)) & ((1ULL << 53) - 1ULL);
    if (u53 == 0ULL) u53 = 1ULL;
    if (u53 >= ((1ULL << 53) - 1ULL)) u53 = (1ULL << 53) - 2ULL;
    double u = static_cast<double>(u53) * (1.0 / 9007199254740992.0); // 2^-53
    return -log(-log(u));
}

// 1 CTA per row m in [0..M-1], 256 threads
__global__ void __launch_bounds__(256, 2) k_sample_local_shard(
    const float* __restrict__ logits,
    int M, int V_local, int vocab_offset,
    const uint64_t* __restrict__ seeds,
    const uint64_t* __restrict__ steps,
    const float* __restrict__ temps,
    ShardSampleCand* __restrict__ out
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const float* row = logits + static_cast<size_t>(m) * V_local;
    const float temp = temps ? temps[m] : 0.0f;
    const uint64_t seed = seeds ? seeds[m] : 0ULL;
    const uint64_t step = steps ? steps[m] : 0ULL;

    double best_sc = -1e300;
    int32_t best_id = vocab_offset;
    float best_raw = -1e30f;

    for (int i = tid; i < V_local; i += blockDim.x) {
        const float lv = row[i];
        if (lv > best_raw) best_raw = lv;
        const int32_t gid = vocab_offset + i;
        double sc = static_cast<double>(lv);
        if (temp > 1e-6f) {
            sc = sc / static_cast<double>(temp) + philox_gumbel_f64(seed, step, static_cast<uint32_t>(gid));
        }
        if (sc > best_sc || (sc == best_sc && gid < best_id)) {
            best_sc = sc;
            best_id = gid;
        }
    }

    __shared__ double sm_sc[256];
    __shared__ int32_t sm_id[256];
    __shared__ float sm_raw[256];
    sm_sc[tid] = best_sc;
    sm_id[tid] = best_id;
    sm_raw[tid] = best_raw;
    __syncthreads();

    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            if (sm_sc[tid + st] > sm_sc[tid] ||
                (sm_sc[tid + st] == sm_sc[tid] && sm_id[tid + st] < sm_id[tid])) {
                sm_sc[tid] = sm_sc[tid + st];
                sm_id[tid] = sm_id[tid + st];
            }
            if (sm_raw[tid + st] > sm_raw[tid]) sm_raw[tid] = sm_raw[tid + st];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out[m].score = sm_sc[0];
        out[m].token_id = sm_id[0];
        out[m].max_logit = sm_raw[0];
    }
}

} // namespace

void affine_embed_lookup(
    const AffineLinear& emb,
    const int32_t* d_token_ids,
    __nv_bfloat16* d_out,
    int M, int vocab_offset,
    cudaStream_t s
) {
    if (M <= 0 || !emb.valid()) return;
    dim3 grid((emb.K + 255) / 256, M, 1);
    if (emb.bits == 6) {
        k_affine_embed_lookup<6><<<grid, 256, 0, s>>>(
            emb.weight, static_cast<const __nv_bfloat16*>(emb.scales),
            static_cast<const __nv_bfloat16*>(emb.biases),
            d_token_ids, d_out, M, emb.K, emb.N, vocab_offset);
    } else if (emb.bits == 8) {
        k_affine_embed_lookup<8><<<grid, 256, 0, s>>>(
            emb.weight, static_cast<const __nv_bfloat16*>(emb.scales),
            static_cast<const __nv_bfloat16*>(emb.biases),
            d_token_ids, d_out, M, emb.K, emb.N, vocab_offset);
    } else {
        die("Unsupported affine embed bits=%d", emb.bits);
    }
}

void affine_dequant_to_bf16(const AffineLinear& w, __nv_bfloat16* out_bf16, cudaStream_t s) {
    if (!w.valid()) return;
    const size_t tot = static_cast<size_t>(w.N) * w.K;
    const int grid = static_cast<int>((tot + 255) / 256);
    if (w.bits == 6) {
        k_affine_dequant_bf16<6><<<grid, 256, 0, s>>>(
            w.weight, static_cast<const __nv_bfloat16*>(w.scales),
            static_cast<const __nv_bfloat16*>(w.biases), out_bf16, w.N, w.K);
    } else if (w.bits == 8) {
        k_affine_dequant_bf16<8><<<grid, 256, 0, s>>>(
            w.weight, static_cast<const __nv_bfloat16*>(w.scales),
            static_cast<const __nv_bfloat16*>(w.biases), out_bf16, w.N, w.K);
    } else {
        die("Unsupported affine dequant bits=%d", w.bits);
    }
}

void affine_lm_head(
    const AffineLinear& head,
    const __nv_bfloat16* x,
    float* out_logits,
    int M,
    cudaStream_t s
) {
    if (M <= 0 || !head.valid()) return;
    const int grid = (head.N + 7) / 8;
    const auto* sc = static_cast<const __nv_bfloat16*>(head.scales);
    const auto* bi = static_cast<const __nv_bfloat16*>(head.biases);
    for (int off = 0; off < M; off += 32) {
        const int cur = std::min(32, M - off);
        const __nv_bfloat16* xm = x + static_cast<size_t>(off) * head.K;
        float* ym = out_logits + static_cast<size_t>(off) * head.N;
        if (head.bits == 6) {
            if (cur == 1)       k_affine_lm_head_mr<6, 1,  1><<<grid, 256, 0, s>>>(head.weight, sc, bi, xm, ym, cur, head.N, head.K);
            else if (cur <= 2)  k_affine_lm_head_mr<6, 2,  1><<<grid, 256, 0, s>>>(head.weight, sc, bi, xm, ym, cur, head.N, head.K);
            else if (cur <= 4)  k_affine_lm_head_mr<6, 4,  1><<<grid, 256, 0, s>>>(head.weight, sc, bi, xm, ym, cur, head.N, head.K);
            else if (cur <= 8)  k_affine_lm_head_mr<6, 8,  1><<<grid, 256, 0, s>>>(head.weight, sc, bi, xm, ym, cur, head.N, head.K);
            else if (cur <= 16) k_affine_lm_head_mr<6, 16, 1><<<grid, 256, 0, s>>>(head.weight, sc, bi, xm, ym, cur, head.N, head.K);
            else                k_affine_lm_head_mr<6, 16, 2><<<grid, 256, 0, s>>>(head.weight, sc, bi, xm, ym, cur, head.N, head.K);
        } else if (head.bits == 8) {
            if (cur == 1)       k_affine_lm_head_mr<8, 1,  1><<<grid, 256, 0, s>>>(head.weight, sc, bi, xm, ym, cur, head.N, head.K);
            else if (cur <= 2)  k_affine_lm_head_mr<8, 2,  1><<<grid, 256, 0, s>>>(head.weight, sc, bi, xm, ym, cur, head.N, head.K);
            else if (cur <= 4)  k_affine_lm_head_mr<8, 4,  1><<<grid, 256, 0, s>>>(head.weight, sc, bi, xm, ym, cur, head.N, head.K);
            else if (cur <= 8)  k_affine_lm_head_mr<8, 8,  1><<<grid, 256, 0, s>>>(head.weight, sc, bi, xm, ym, cur, head.N, head.K);
            else if (cur <= 16) k_affine_lm_head_mr<8, 16, 1><<<grid, 256, 0, s>>>(head.weight, sc, bi, xm, ym, cur, head.N, head.K);
            else                k_affine_lm_head_mr<8, 16, 2><<<grid, 256, 0, s>>>(head.weight, sc, bi, xm, ym, cur, head.N, head.K);
        } else {
            die("Unsupported affine lm_head bits=%d", head.bits);
        }
    }
}

void sample_local_shard(
    const float* d_logits,
    int M, int V_local, int vocab_offset,
    const uint64_t* d_seeds,
    const uint64_t* d_steps,
    const float* d_temps,
    const float* d_top_ps,
    const int32_t* d_top_ks,
    ShardSampleCand* d_out,
    cudaStream_t s
) {
    (void)d_top_ps; (void)d_top_ks;
    if (M <= 0) return;
    k_sample_local_shard<<<M, 256, 0, s>>>(d_logits, M, V_local, vocab_offset, d_seeds, d_steps, d_temps, d_out);
}

} // namespace ds41j::kernels
