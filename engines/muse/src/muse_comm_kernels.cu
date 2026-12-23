// ============================================================================
// muse_comm_kernels.cu — GPU-Initiated ConnectX-7 RoCEv2 Ring Kernels &
//                        Fused 2x Spark AllReduce + Dual-Eps Sandwich Norm
// ============================================================================

#define MUSE_WITH_CUDA 1
#include "muse_comm.h"
#include "muse_config.h"
#include "muse_kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>

namespace muse::comm {
namespace {

static __device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

static __device__ __forceinline__ float block_max_256(float v) {
    __shared__ float sm[8];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    v = warp_max(v);
    if (lane == 0) sm[wid] = v;
    __syncthreads();
    float m = (lane < 8) ? sm[lane] : 0.0f;
    m = warp_max(m);
    __syncthreads();
    return m;
}

static __device__ __forceinline__ uint8_t f32_to_fp8_raw(float v) {
    __nv_fp8_e4m3 f(v);
    return *reinterpret_cast<const uint8_t*>(&f);
}

static __device__ __forceinline__ uint32_t pack4_fp8(float a, float b, float c, float d) {
    return static_cast<uint32_t>(f32_to_fp8_raw(a))
         | (static_cast<uint32_t>(f32_to_fp8_raw(b)) << 8)
         | (static_cast<uint32_t>(f32_to_fp8_raw(c)) << 16)
         | (static_cast<uint32_t>(f32_to_fp8_raw(d)) << 24);
}

static __device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

static __device__ __forceinline__ float block_sum_256(float v) {
    __shared__ float sm[8];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) sm[wid] = v;
    __syncthreads();
    float tot = (lane < 8) ? sm[lane] : 0.0f;
    tot = warp_sum(tot);
    __syncthreads();
    return tot;
}

static __device__ __forceinline__ void st_rel_sys_u64(volatile uint64_t* ptr, uint64_t val) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(ptr), "l"(val) : "memory");
}

static __device__ __forceinline__ uint64_t ld_acq_sys_u64(volatile uint64_t* ptr) {
    uint64_t val;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(val) : "l"(ptr) : "memory");
    return val;
}

static __device__ __forceinline__ uint32_t ld_acq_sys_u32(volatile uint32_t* ptr) {
    uint32_t val;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

__global__ void __launch_bounds__(256, 4) k_copy_u4(void* __restrict__ dst, const void* __restrict__ src, size_t n_u4) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n_u4) {
        reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
    }
}

// Single-warp GPU signal + wait on CommRingCtrl (100% CUDA-Graph safe via device-resident dev_seq!)
__global__ void __launch_bounds__(32, 1) k_comm_ring_xchg(
    CommRingCtrl* __restrict__ ctrl, uint32_t slot, uint32_t nbytes)
{
    if (threadIdx.x == 0) {
        const uint64_t seq = ctrl->dev_seq + 1ULL;
        ctrl->dev_seq    = seq;
        ctrl->gpu_slot   = slot;
        ctrl->gpu_nbytes = nbytes;
        __threadfence_system();
        st_rel_sys_u64(&ctrl->gpu_ready_seq, seq);
        while (ld_acq_sys_u64(&ctrl->cpu_done_seq) < seq) {
            if (ld_acq_sys_u32(&ctrl->fault) != 0u) break;
        }
        __threadfence_system();
    }
}

// Exact rank-ordered BF16 sum: rank0 + rank1 in FP32 -> BF16 (0-ULP identical across both Sparks!)
__global__ void __launch_bounds__(256, 4) k_reduce_bf16_ordered(
    __nv_bfloat16* __restrict__ local_io,
    const __nv_bfloat16* __restrict__ peer_in,
    size_t count, int rank)
{
    size_t i = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < count) {
        const uint2 la = *reinterpret_cast<const uint2*>(local_io + i);
        const uint2 pa = *reinterpret_cast<const uint2*>(peer_in + i);
        const __nv_bfloat162* l2 = reinterpret_cast<const __nv_bfloat162*>(&la);
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&pa);
        __nv_bfloat162 o2[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float a0 = __bfloat162float(rank == 0 ? l2[j].x : p2[j].x);
            float b0 = __bfloat162float(rank == 0 ? p2[j].x : l2[j].x);
            float a1 = __bfloat162float(rank == 0 ? l2[j].y : p2[j].y);
            float b1 = __bfloat162float(rank == 0 ? p2[j].y : l2[j].y);
            o2[j] = __halves2bfloat162(__float2bfloat16(a0 + b0), __float2bfloat16(a1 + b1));
        }
        *reinterpret_cast<uint2*>(local_io + i) = *reinterpret_cast<const uint2*>(o2);
    } else {
        for (size_t k = i; k < count && k < i + 4; ++k) {
            float a = __bfloat162float(rank == 0 ? local_io[k] : peer_in[k]);
            float b = __bfloat162float(rank == 0 ? peer_in[k] : local_io[k]);
            local_io[k] = __float2bfloat16(a + b);
        }
    }
}

// Fused Post-Exchange Reduce + Muse-Glimmer Dual-Eps Sandwich Residual Norm + Next Norm
// + Inline Q8 (gs=64) OR Inline H32+Q8 (JANGH2)!
// Vectorized 128-bit `uint4` loads/stores + 16 KB SMEM row cache -> reads o_local, o_peer, x ONCE!
__global__ void __launch_bounds__(256, 4) k_reduce_sandwich_norm_bf16(
    const __nv_bfloat16* __restrict__ o_local,
    const __nv_bfloat16* __restrict__ o_peer,
    __nv_bfloat16*       __restrict__ x,
    const __nv_bfloat16* __restrict__ post_w,
    const __nv_bfloat16* __restrict__ next_w,
    __nv_bfloat16*       __restrict__ next_out,
    int8_t*              __restrict__ d_xq,    // nullable (inline gs=64 Q8!)
    float*               __restrict__ d_dx,
    float*               __restrict__ d_sx,
    int M, int D, float post_eps, float next_eps, int rank, bool next_h32)
{
    const int row = blockIdx.x;
    if (row >= M) return;
    const __nv_bfloat16* ol = o_local + static_cast<size_t>(row) * D;
    const __nv_bfloat16* op = o_peer  + static_cast<size_t>(row) * D;
    __nv_bfloat16* xr = x + static_cast<size_t>(row) * D;

    __shared__ __align__(16) __nv_bfloat16 s_buf[8192]; // covers D <= 8192 (Muse-Glimmer D=6656!)
    const bool use_smem = (D <= 8192) && ((D & 7) == 0);

    if (use_smem) {
        const int d8 = D >> 3;
        // Pass 1: exact rank-ordered (rank0 + rank1) BF16 sum ONCE into SMEM + sum of squares
        float sq_o = 0.0f;
        for (int i = threadIdx.x; i < d8; i += 256) {
            const uint4 lv = *reinterpret_cast<const uint4*>(ol + i * 8);
            const uint4 pv = *reinterpret_cast<const uint4*>(op + i * 8);
            const __nv_bfloat162* l2 = reinterpret_cast<const __nv_bfloat162*>(&lv);
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&pv);
            uint4 obuf;
            __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&obuf);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float a0 = __bfloat162float(rank == 0 ? l2[j].x : p2[j].x);
                float b0 = __bfloat162float(rank == 0 ? p2[j].x : l2[j].x);
                float a1 = __bfloat162float(rank == 0 ? l2[j].y : p2[j].y);
                float b1 = __bfloat162float(rank == 0 ? p2[j].y : l2[j].y);
                __nv_bfloat162 bf2 = __floats2bfloat162_rn(a0 + b0, a1 + b1);
                o2[j] = bf2;
                float fa = __bfloat162float(bf2.x), fb = __bfloat162float(bf2.y);
                sq_o = fmaf(fa, fa, fmaf(fb, fb, sq_o));
            }
            *reinterpret_cast<uint4*>(&s_buf[i * 8]) = obuf;
        }
        const float inv_o = rsqrtf(block_sum_256(sq_o) / static_cast<float>(D) + post_eps);

        // Pass 2: x_new = x + o * inv_o * post_w -> store to x & s_buf + sum of squares
        float sq_x = 0.0f;
        for (int i = threadIdx.x; i < d8; i += 256) {
            const uint4 ov = *reinterpret_cast<const uint4*>(&s_buf[i * 8]);
            const uint4 xv = *reinterpret_cast<const uint4*>(xr + i * 8);
            const uint4 pw = *reinterpret_cast<const uint4*>(post_w + i * 8);
            const __nv_bfloat162* o2 = reinterpret_cast<const __nv_bfloat162*>(&ov);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&pw);
            uint4 out_u4;
            __nv_bfloat162* r2 = reinterpret_cast<__nv_bfloat162*>(&out_u4);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float xn0 = __bfloat162float(x2[j].x) + __bfloat162float(o2[j].x) * inv_o * __bfloat162float(p2[j].x);
                float xn1 = __bfloat162float(x2[j].y) + __bfloat162float(o2[j].y) * inv_o * __bfloat162float(p2[j].y);
                __nv_bfloat162 bf2 = __floats2bfloat162_rn(xn0, xn1);
                r2[j] = bf2;
                if (next_w) {
                    float fa = __bfloat162float(bf2.x), fb = __bfloat162float(bf2.y);
                    sq_x = fmaf(fa, fa, fmaf(fb, fb, sq_x));
                }
            }
            *reinterpret_cast<uint4*>(xr + i * 8) = out_u4;
            if (next_w) *reinterpret_cast<uint4*>(&s_buf[i * 8]) = out_u4;
        }
        if (!next_w || !next_out) return;

        const float inv_x = rsqrtf(block_sum_256(sq_x) / static_cast<float>(D) + next_eps);
        __nv_bfloat16* nr = next_out + static_cast<size_t>(row) * D;

        if (d_xq && ((D & 63) == 0)) {
            // Pass 3 (Fused Inline Q8 OR Inline H32+Q8 directly from SMEM — ZERO extra launch!)
            const int wid  = threadIdx.x >> 5;
            const int lane = threadIdx.x & 31;
            const int n_grps = D >> 6;
            int8_t* xqr = d_xq + static_cast<size_t>(row) * D;
            float*  dxr = d_dx + static_cast<size_t>(row) * n_grps;
            float*  sxr = d_sx + static_cast<size_t>(row) * n_grps;
            for (int g = wid; g < n_grps; g += 8) {
                const int d0 = (g << 6) + lane;
                const int d1 = d0 + 32;
                __nv_bfloat16 b0 = __float2bfloat16(__bfloat162float(s_buf[d0]) * inv_x * __bfloat162float(__ldg(&next_w[d0])));
                __nv_bfloat16 b1 = __float2bfloat16(__bfloat162float(s_buf[d1]) * inv_x * __bfloat162float(__ldg(&next_w[d1])));
                float f0 = __bfloat162float(b0);
                float f1 = __bfloat162float(b1);
                if (next_h32) {
#pragma unroll
                    for (int mask = 1; mask < 32; mask <<= 1) {
                        const float p0 = __shfl_xor_sync(0xffffffffu, f0, mask);
                        f0 = (lane & mask) ? (p0 - f0) : (f0 + p0);
                        const float p1 = __shfl_xor_sync(0xffffffffu, f1, mask);
                        f1 = (lane & mask) ? (p1 - f1) : (f1 + p1);
                    }
                    f0 *= 0.1767766952966369f;
                    f1 *= 0.1767766952966369f;
                    b0 = __float2bfloat16(f0);
                    b1 = __float2bfloat16(f1);
                }
                nr[d0] = b0;
                nr[d1] = b1;
                float am = fmaxf(fabsf(f0), fabsf(f1));
                float sm = f0 + f1;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
                    sm += __shfl_xor_sync(0xffffffffu, sm, off);
                }
                const float sc = (am > 1e-12f) ? (am * (1.0f / 127.0f)) : 1.0f;
                const float inv_sc = (am > 1e-12f) ? (127.0f / am) : 0.0f;
                xqr[d0] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f0 * inv_sc))));
                xqr[d1] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f1 * inv_sc))));
                if (lane == 0) { dxr[g] = sc; sxr[g] = sm; }
            }
        } else {
            // Vectorized BF16 next_norm output (FP8 prefill path!)
            for (int i = threadIdx.x; i < d8; i += 256) {
                const uint4 xv = *reinterpret_cast<const uint4*>(&s_buf[i * 8]);
                const uint4 nw = *reinterpret_cast<const uint4*>(next_w + i * 8);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                const __nv_bfloat162* n2 = reinterpret_cast<const __nv_bfloat162*>(&nw);
                uint4 out_u4;
                __nv_bfloat162* r2 = reinterpret_cast<__nv_bfloat162*>(&out_u4);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    r2[j] = __floats2bfloat162_rn(
                        __bfloat162float(x2[j].x) * inv_x * __bfloat162float(n2[j].x),
                        __bfloat162float(x2[j].y) * inv_x * __bfloat162float(n2[j].y));
                }
                *reinterpret_cast<uint4*>(nr + i * 8) = out_u4;
            }
        }
        return;
    }

    // Generic fallback for D > 8192
    float sq_o = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float a = __bfloat162float(rank == 0 ? ol[d] : op[d]);
        float b = __bfloat162float(rank == 0 ? op[d] : ol[d]);
        float ov = __bfloat162float(__float2bfloat16(a + b));
        sq_o = fmaf(ov, ov, sq_o);
    }
    const float inv_o = rsqrtf(block_sum_256(sq_o) / static_cast<float>(D) + post_eps);

    float sq_x = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float a = __bfloat162float(rank == 0 ? ol[d] : op[d]);
        float b = __bfloat162float(rank == 0 ? op[d] : ol[d]);
        float ov = __bfloat162float(__float2bfloat16(a + b));
        float z  = ov * inv_o * __bfloat162float(post_w[d]);
        __nv_bfloat16 xbf = __float2bfloat16(__bfloat162float(xr[d]) + z);
        xr[d] = xbf;
        if (next_w) {
            float xv = __bfloat162float(xbf);
            sq_x = fmaf(xv, xv, sq_x);
        }
    }
    if (next_w && next_out) {
        const float inv_x = rsqrtf(block_sum_256(sq_x) / static_cast<float>(D) + next_eps);
        __nv_bfloat16* nr = next_out + static_cast<size_t>(row) * D;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            nr[d] = __float2bfloat16(__bfloat162float(xr[d]) * inv_x * __bfloat162float(next_w[d]));
        }
    }
}

// Fused 2x Spark Post-RoCE Reduce + Dual-Eps Sandwich Residual Norm -> Direct Row-FP8 (+ inline H32!)
// Eliminates d_norm write/read, k_bf16_to_row_fp8_pad, AND hadamard32_bf16 on 2x Spark FP8 prefill!
__global__ void __launch_bounds__(256, 4) k_reduce_sandwich_to_fp8(
    const __nv_bfloat16* __restrict__ o_local,
    const __nv_bfloat16* __restrict__ o_peer,
    __nv_bfloat16*       __restrict__ x,
    const __nv_bfloat16* __restrict__ post_w,
    const __nv_bfloat16* __restrict__ next_w,
    __nv_bfloat16*       __restrict__ next_bf16,
    __nv_fp8_e4m3*       __restrict__ out_x_fp8,
    float*               __restrict__ out_sx,
    int M, int M_pad, int D, float post_eps, float next_eps, int rank,
    bool next_h32, bool write_fp8)
{
    const int row = blockIdx.x;
    if (row >= M_pad) return;
    if (row >= M) {
        if (write_fp8) {
            if (threadIdx.x == 0) out_sx[row] = 1.0f;
            uint8_t* dst = reinterpret_cast<uint8_t*>(out_x_fp8) + static_cast<size_t>(row) * D;
            const int d8 = D >> 3;
            for (int i = threadIdx.x; i < d8; i += 256) {
                *reinterpret_cast<uint2*>(dst + i * 8) = make_uint2(0u, 0u);
            }
        }
        return;
    }

    __shared__ __align__(16) __nv_bfloat16 s_buf[8192];
    const __nv_bfloat16* ol = o_local + static_cast<size_t>(row) * D;
    const __nv_bfloat16* op = o_peer  + static_cast<size_t>(row) * D;
    __nv_bfloat16* xr = x + static_cast<size_t>(row) * D;
    const int d8 = D >> 3;

    // Pass 1: exact rank-ordered (rank0 + rank1) -> s_buf + sq_o
    float sq_o = 0.0f;
    for (int i = threadIdx.x; i < d8; i += 256) {
        const uint4 lv = *reinterpret_cast<const uint4*>(ol + i * 8);
        const uint4 pv = *reinterpret_cast<const uint4*>(op + i * 8);
        const __nv_bfloat162* l2 = reinterpret_cast<const __nv_bfloat162*>(&lv);
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&pv);
        uint4 obuf;
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&obuf);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float a0 = __bfloat162float(rank == 0 ? l2[j].x : p2[j].x);
            float b0 = __bfloat162float(rank == 0 ? p2[j].x : l2[j].x);
            float a1 = __bfloat162float(rank == 0 ? l2[j].y : p2[j].y);
            float b1 = __bfloat162float(rank == 0 ? p2[j].y : l2[j].y);
            __nv_bfloat162 bf2 = __floats2bfloat162_rn(a0 + b0, a1 + b1);
            o2[j] = bf2;
            float fa = __bfloat162float(bf2.x), fb = __bfloat162float(bf2.y);
            sq_o = fmaf(fa, fa, fmaf(fb, fb, sq_o));
        }
        *reinterpret_cast<uint4*>(&s_buf[i * 8]) = obuf;
    }
    const float inv_o = rsqrtf(block_sum_256(sq_o) / static_cast<float>(D) + post_eps);

    // Pass 2: x_new = x + o * inv_o * post_w -> x & s_buf + sq_x
    float sq_x = 0.0f;
    for (int i = threadIdx.x; i < d8; i += 256) {
        const uint4 ov = *reinterpret_cast<const uint4*>(&s_buf[i * 8]);
        const uint4 xv = *reinterpret_cast<const uint4*>(xr + i * 8);
        const uint4 pw = *reinterpret_cast<const uint4*>(post_w + i * 8);
        const __nv_bfloat162* o2 = reinterpret_cast<const __nv_bfloat162*>(&ov);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&pw);
        uint4 out_u4;
        __nv_bfloat162* r2 = reinterpret_cast<__nv_bfloat162*>(&out_u4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float xn0 = __bfloat162float(x2[j].x) + __bfloat162float(o2[j].x) * inv_o * __bfloat162float(p2[j].x);
            float xn1 = __bfloat162float(x2[j].y) + __bfloat162float(o2[j].y) * inv_o * __bfloat162float(p2[j].y);
            __nv_bfloat162 bf2 = __floats2bfloat162_rn(xn0, xn1);
            r2[j] = bf2;
            if (next_w) {
                float fa = __bfloat162float(bf2.x), fb = __bfloat162float(bf2.y);
                sq_x = fmaf(fa, fa, fmaf(fb, fb, sq_x));
            }
        }
        *reinterpret_cast<uint4*>(xr + i * 8) = out_u4;
        if (next_w) *reinterpret_cast<uint4*>(&s_buf[i * 8]) = out_u4;
    }
    if (!next_w) return;

    const float inv_x = rsqrtf(block_sum_256(sq_x) / static_cast<float>(D) + next_eps);
    if (!write_fp8) {
        if (!next_bf16) return;
        __nv_bfloat16* nr = next_bf16 + static_cast<size_t>(row) * D;
        for (int i = threadIdx.x; i < d8; i += 256) {
            const uint4 xv = *reinterpret_cast<const uint4*>(&s_buf[i * 8]);
            const uint4 nw = *reinterpret_cast<const uint4*>(next_w + i * 8);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const __nv_bfloat162* n2 = reinterpret_cast<const __nv_bfloat162*>(&nw);
            uint4 out_u4;
            __nv_bfloat162* r2 = reinterpret_cast<__nv_bfloat162*>(&out_u4);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                r2[j] = __floats2bfloat162_rn(
                    __bfloat162float(x2[j].x) * inv_x * __bfloat162float(n2[j].x),
                    __bfloat162float(x2[j].y) * inv_x * __bfloat162float(n2[j].y));
            }
            *reinterpret_cast<uint4*>(nr + i * 8) = out_u4;
        }
        return;
    }

    // Pass 3: next_norm (+ inline H32 for JANGH2!) into s_buf + row_amax
    float amax = 0.0f;
    if (!next_h32) {
        for (int i = threadIdx.x; i < d8; i += 256) {
            const uint4 xv = *reinterpret_cast<const uint4*>(&s_buf[i * 8]);
            const uint4 nw = *reinterpret_cast<const uint4*>(next_w + i * 8);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const __nv_bfloat162* n2 = reinterpret_cast<const __nv_bfloat162*>(&nw);
            uint4 out_u4;
            __nv_bfloat162* r2 = reinterpret_cast<__nv_bfloat162*>(&out_u4);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                __nv_bfloat162 bf2 = __floats2bfloat162_rn(
                    __bfloat162float(x2[j].x) * inv_x * __bfloat162float(n2[j].x),
                    __bfloat162float(x2[j].y) * inv_x * __bfloat162float(n2[j].y));
                r2[j] = bf2;
                amax = fmaxf(amax, fmaxf(fabsf(__bfloat162float(bf2.x)), fabsf(__bfloat162float(bf2.y))));
            }
            *reinterpret_cast<uint4*>(&s_buf[i * 8]) = out_u4;
        }
    } else {
        const int wid  = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int n_blk = D >> 5;
        for (int b = wid; b < n_blk; b += 8) {
            const int d = (b << 5) + lane;
            float v = __bfloat162float(__float2bfloat16(__bfloat162float(s_buf[d]) * inv_x * __bfloat162float(next_w[d])));
#pragma unroll
            for (int mask = 1; mask < 32; mask <<= 1) {
                const float partner = __shfl_xor_sync(0xffffffffu, v, mask);
                v = (lane & mask) ? (partner - v) : (v + partner);
            }
            v *= 0.1767766952966369f;
            __nv_bfloat16 bf = __float2bfloat16(v);
            s_buf[d] = bf;
            amax = fmaxf(amax, fabsf(__bfloat162float(bf)));
        }
    }

    const float row_amax = block_max_256(amax);
    const float sc    = (row_amax > 1e-12f) ? (row_amax * (1.0f / 448.0f)) : 1.0f;
    const float inv_s = (row_amax > 1e-12f) ? (448.0f / row_amax) : 0.0f;
    if (threadIdx.x == 0) out_sx[row] = sc;

    // Pass 4: SMEM -> coalesced uint2 (8B) FP8 store! (0 DRAM reads!)
    uint8_t* dst = reinterpret_cast<uint8_t*>(out_x_fp8) + static_cast<size_t>(row) * D;
    for (int i = threadIdx.x; i < d8; i += 256) {
        const uint4 sv = *reinterpret_cast<const uint4*>(&s_buf[i * 8]);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
        uint2 out8;
        out8.x = pack4_fp8(
            __bfloat162float(b2[0].x) * inv_s, __bfloat162float(b2[0].y) * inv_s,
            __bfloat162float(b2[1].x) * inv_s, __bfloat162float(b2[1].y) * inv_s);
        out8.y = pack4_fp8(
            __bfloat162float(b2[2].x) * inv_s, __bfloat162float(b2[2].y) * inv_s,
            __bfloat162float(b2[3].x) * inv_s, __bfloat162float(b2[3].y) * inv_s);
        *reinterpret_cast<uint2*>(dst + i * 8) = out8;
    }
}

static inline bool stream_capturing(cudaStream_t s) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(s, &st) == cudaSuccess && st == cudaStreamCaptureStatusActive;
}

} // namespace

bool DirectComm::ring_bulk_ok() const noexcept {
    return world_size_ == 2 && ring_active_ && d_ring_ctrl_ && d_send_[0] && d_recv_[0];
}

void DirectComm::ring_exchange_raw(const void* d_local, void* d_peer, size_t nbytes, cudaStream_t stream) {
    if (world_size_ <= 1 || nbytes == 0) return;
    const size_t cap = buf_bytes_ & ~size_t{255};
    const bool capturing = stream_capturing(stream);
    for (size_t off = 0; off < nbytes; off += cap) {
        const size_t cur = std::min(cap, nbytes - off);
        const int slot = next_slot_ & 1;
        next_slot_ ^= 1;
        if (capturing) ++capture_ring_ops_;
        else           ++ring_expected_seq_;
        const size_t cur_pad = (cur + 15ULL) & ~size_t{15};
        if ((reinterpret_cast<uintptr_t>(d_local) & 15ULL) == 0 && (cur & 15ULL) == 0) {
            const size_t n_u4 = cur >> 4;
            k_copy_u4<<<static_cast<int>((n_u4 + 255) / 256), 256, 0, stream>>>(d_send_[slot], static_cast<const uint8_t*>(d_local) + off, n_u4);
        } else {
            MUSE_CUDA_CHECK(cudaMemcpyAsync(d_send_[slot], static_cast<const uint8_t*>(d_local) + off, cur, cudaMemcpyDeviceToDevice, stream));
        }
        k_comm_ring_xchg<<<1, 32, 0, stream>>>(static_cast<CommRingCtrl*>(d_ring_ctrl_), static_cast<uint32_t>(slot), static_cast<uint32_t>(cur_pad));
        if ((reinterpret_cast<uintptr_t>(d_peer) & 15ULL) == 0 && (cur & 15ULL) == 0) {
            const size_t n_u4 = cur >> 4;
            k_copy_u4<<<static_cast<int>((n_u4 + 255) / 256), 256, 0, stream>>>(static_cast<uint8_t*>(d_peer) + off, d_recv_[slot], n_u4);
        } else {
            MUSE_CUDA_CHECK(cudaMemcpyAsync(static_cast<uint8_t*>(d_peer) + off, d_recv_[slot], cur, cudaMemcpyDeviceToDevice, stream));
        }
    }
}

void DirectComm::allreduce_bf16_inplace(__nv_bfloat16* d_buf, size_t count, cudaStream_t stream) {
    if (world_size_ <= 1 || count == 0) return;
    const size_t nbytes = count * sizeof(__nv_bfloat16);
    const size_t cap = buf_bytes_ & ~size_t{255};
    const bool capturing = stream_capturing(stream);
    for (size_t off = 0; off < nbytes; off += cap) {
        const size_t cur = std::min(cap, nbytes - off);
        const size_t cnt = cur / sizeof(__nv_bfloat16);
        const int slot = next_slot_ & 1;
        next_slot_ ^= 1;
        if (capturing) ++capture_ring_ops_;
        else           ++ring_expected_seq_;
        const size_t n_u4 = cur >> 4;
        if ((cur & 15ULL) == 0 && (reinterpret_cast<uintptr_t>(d_buf) & 15ULL) == 0) {
            k_copy_u4<<<static_cast<int>((n_u4 + 255) / 256), 256, 0, stream>>>(d_send_[slot], reinterpret_cast<const uint8_t*>(d_buf) + off, n_u4);
        } else {
            MUSE_CUDA_CHECK(cudaMemcpyAsync(d_send_[slot], reinterpret_cast<const uint8_t*>(d_buf) + off, cur, cudaMemcpyDeviceToDevice, stream));
        }
        k_comm_ring_xchg<<<1, 32, 0, stream>>>(static_cast<CommRingCtrl*>(d_ring_ctrl_), static_cast<uint32_t>(slot), static_cast<uint32_t>((cur + 15ULL) & ~size_t{15}));
        k_reduce_bf16_ordered<<<static_cast<int>(((cnt + 3) / 4 + 255) / 256), 256, 0, stream>>>(
            d_buf + off / sizeof(__nv_bfloat16), static_cast<const __nv_bfloat16*>(d_recv_[slot]), cnt, rank_);
    }
    stats_.allreduce_calls++;
    stats_.allreduce_bytes += nbytes;
}

bool DirectComm::allreduce_sandwich_norm_to_fp8(
    const __nv_bfloat16* d_o_local,
    __nv_bfloat16* d_x,
    const __nv_bfloat16* d_post_norm_w,
    const __nv_bfloat16* d_next_norm_w,
    __nv_bfloat16* d_next_bf16,
    void* d_out_x_fp8,
    float* d_out_sx,
    int M, int M_pad, int hidden,
    float post_eps, float next_eps,
    bool next_h32, bool write_fp8,
    cudaStream_t stream)
{
    if (world_size_ <= 1 || !ring_bulk_ok() || hidden > 8192 || (hidden & 7) != 0) return false;
    const size_t nbytes = static_cast<size_t>(M) * hidden * sizeof(__nv_bfloat16);
    if (nbytes > buf_bytes_) return false;

    const int slot = next_slot_ & 1;
    next_slot_ ^= 1;
    if (stream_capturing(stream)) ++capture_ring_ops_;
    else                          ++ring_expected_seq_;

    // Zero-copy fast path: if FP8 rescale wrote directly into `d_send_[slot]`, skip k_copy_u4!
    if (d_o_local != static_cast<const __nv_bfloat16*>(d_send_[slot])) {
        const size_t n_u4 = nbytes >> 4;
        k_copy_u4<<<static_cast<int>((n_u4 + 255) / 256), 256, 0, stream>>>(d_send_[slot], d_o_local, n_u4);
    }
    k_comm_ring_xchg<<<1, 32, 0, stream>>>(static_cast<CommRingCtrl*>(d_ring_ctrl_), static_cast<uint32_t>(slot), static_cast<uint32_t>(nbytes));
    const bool do_fp8 = write_fp8 && (d_next_norm_w != nullptr);
    k_reduce_sandwich_to_fp8<<<do_fp8 ? M_pad : M, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(d_send_[slot]),
        static_cast<const __nv_bfloat16*>(d_recv_[slot]),
        d_x, d_post_norm_w, d_next_norm_w,
        do_fp8 ? nullptr : d_next_bf16,
        static_cast<__nv_fp8_e4m3*>(d_out_x_fp8),
        d_out_sx, M, M_pad, hidden, post_eps, next_eps, rank_, next_h32, do_fp8);
    stats_.allreduce_calls++;
    stats_.allreduce_bytes += nbytes;
    return true;
}

void DirectComm::allreduce_sandwich_norm_bf16(
    const __nv_bfloat16* d_o_local,
    __nv_bfloat16* d_x,
    const __nv_bfloat16* d_post_norm_w,
    const __nv_bfloat16* d_next_norm_w,
    __nv_bfloat16* d_next_out,
    int M, int hidden, float post_eps, float next_eps,
    cudaStream_t stream,
    int8_t* d_next_q8, float* d_next_dx, float* d_next_sx, int q8_gs, bool next_h32)
{
    if (M <= 0) return;
    if (world_size_ <= 1) {
        kernels::sandwich_residual_norm_bf16(
            d_o_local, d_x, d_post_norm_w, d_next_norm_w, d_next_out,
            M, hidden, post_eps, next_eps, stream,
            d_next_q8, d_next_dx, d_next_sx, q8_gs, next_h32);
        return;
    }

    const size_t nbytes = static_cast<size_t>(M) * hidden * sizeof(__nv_bfloat16);
    bool inline_q8 = false;
    if (nbytes <= buf_bytes_) {
        const int slot = next_slot_ & 1;
        next_slot_ ^= 1;
        if (stream_capturing(stream)) ++capture_ring_ops_;
        else                          ++ring_expected_seq_;
        const size_t n_u4 = nbytes >> 4;
        k_copy_u4<<<static_cast<int>((n_u4 + 255) / 256), 256, 0, stream>>>(d_send_[slot], d_o_local, n_u4);
        k_comm_ring_xchg<<<1, 32, 0, stream>>>(static_cast<CommRingCtrl*>(d_ring_ctrl_), static_cast<uint32_t>(slot), static_cast<uint32_t>(nbytes));
        inline_q8 = (d_next_norm_w && d_next_out && d_next_q8 && q8_gs == 64 && hidden <= 8192 && ((hidden & 63) == 0));
        k_reduce_sandwich_norm_bf16<<<M, 256, 0, stream>>>(
            d_o_local, static_cast<const __nv_bfloat16*>(d_recv_[slot]),
            d_x, d_post_norm_w, d_next_norm_w, d_next_out,
            inline_q8 ? d_next_q8 : nullptr,
            inline_q8 ? d_next_dx : nullptr,
            inline_q8 ? d_next_sx : nullptr,
            M, hidden, post_eps, next_eps, rank_, next_h32);
        stats_.allreduce_calls++;
        stats_.allreduce_bytes += nbytes;
    } else {
        // Chunked fallback for huge M
        __nv_bfloat16* mut_o = const_cast<__nv_bfloat16*>(d_o_local);
        allreduce_bf16_inplace(mut_o, static_cast<size_t>(M) * hidden, stream);
        kernels::sandwich_residual_norm_bf16(
            mut_o, d_x, d_post_norm_w, d_next_norm_w, d_next_out,
            M, hidden, post_eps, next_eps, stream);
    }

    if (d_next_norm_w && d_next_out && !inline_q8) {
        if (next_h32 && d_next_q8) kernels::hadamard32_to_q8(d_next_out, d_next_q8, d_next_dx, d_next_sx, M, hidden, q8_gs, stream);
        else if (next_h32)         kernels::hadamard32_bf16(d_next_out, d_next_out, M, hidden, stream);
        else if (d_next_q8)        kernels::quantize_bf16_to_q8(d_next_out, d_next_q8, d_next_dx, d_next_sx, M, hidden, q8_gs, stream);
    }
}

} // namespace muse::comm
