// ============================================================================
// muse_comm_kernels.cu — GPU-Direct ConnectX-7 RoCEv2 Ring Kernels (TP=2 & TP=4)
//   - 1-Launch Cooperative-Barrier Fused AR + Sandwich Norm + Inline Q8/H32 (M=1..16)
//   - 1-Launch Cooperative-Barrier Fused In-Place AR (DFlash2 drafter M=1..20)
//   - 4-Chunk Pipelined Full-Range UE8M0 Block-32 MXFP8 Prefill AR -> Direct Row-FP8
//     (1.93x less RoCE wire traffic on TP=2, 3.3x less via RS4+AG4 on TP=4!)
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
#include <cstdlib>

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

static __device__ __forceinline__ uint32_t pack2_fp8_e4m3(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t r;
    asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %2, %1; cvt.u32.u16 %0, t;}" : "=r"(r) : "f"(lo), "f"(hi));
    return r;
#else
    __nv_fp8_e4m3 a(lo), b(hi);
    return static_cast<uint32_t>(*reinterpret_cast<const uint8_t*>(&a))
         | (static_cast<uint32_t>(*reinterpret_cast<const uint8_t*>(&b)) << 8);
#endif
}

static __device__ __forceinline__ uint32_t pack4_fp8(float a, float b, float c, float d) {
    return pack2_fp8_e4m3(a, b) | (pack2_fp8_e4m3(c, d) << 16);
}

static __device__ __forceinline__ float2 unpack2_fp8_e4m3(uint32_t u16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(static_cast<uint16_t>(u16)));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
    __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(u16), __NV_E4M3);
    return __half22float2(__half2(hr));
#endif
}

// Full-range exact UE8M0 ceiling power-of-2 scale (no artificial 1e-4 floor!)
static __device__ __forceinline__ void calc_ue8m0_scale(float amax, uint8_t& sc_u8, float& inv_sc) {
    if (amax == 0.0f) {
        sc_u8  = 0u;
        inv_sc = 0.0f;
        return;
    }
    const float sv = amax * (1.0f / 448.0f);
    const uint32_t bits = __float_as_uint(sv);
    const int exp  = static_cast<int>((bits >> 23) & 0xFFu);
    const int mant = static_cast<int>(bits & 0x7FFFFFu);
    int biased = exp + (mant != 0 ? 1 : 0);
    biased = max(1, min(254, biased));
    sc_u8  = static_cast<uint8_t>(biased);
    inv_sc = __uint_as_float(static_cast<uint32_t>(254 - biased) << 23);
}

static __device__ __forceinline__ float ue8m0_to_float(uint8_t s) {
    return (s == 0u || s == 255u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(s) << 23);
}

static __device__ __forceinline__ void st_wt_u4(uint4* p, uint4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
#else
    *p = v;
#endif
}

static __device__ __forceinline__ uint4 ld_cv_u4(const void* p) {
    uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#else
    v = *reinterpret_cast<const uint4*>(p);
#endif
    return v;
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

static __device__ __forceinline__ void ring_signal_and_wait(
    CommRingCtrl* ctrl, uint32_t slot, uint32_t nbytes, uint32_t op)
{
    const uint64_t seq = ctrl->dev_seq + 1ULL;
    ctrl->dev_seq    = seq;
    ctrl->gpu_slot   = slot;
    ctrl->gpu_nbytes = nbytes;
    ctrl->gpu_op     = op;
    ctrl->gpu_arg    = 0u;
    st_rel_sys_u64(&ctrl->gpu_ready_seq, seq);
    uint32_t spins = 0u;
    while (ld_acq_sys_u64(&ctrl->cpu_done_seq) < seq) {
        if ((spins & 63u) == 0u && ld_acq_sys_u32(&ctrl->fault) != 0u) break;
        if (++spins > 8192u) __nanosleep(32u);
    }
}

static __device__ __forceinline__ void coop_barrier_and_ring(
    int num_ctas, uint32_t* d_bar, CommRingCtrl* ctrl, uint32_t slot, uint32_t nbytes, uint32_t op)
{
    if (num_ctas <= 1) {
        if (threadIdx.x == 0) ring_signal_and_wait(ctrl, slot, nbytes, op);
        __syncthreads();
        return;
    }
    if (threadIdx.x == 0) {
        uint32_t cur_gen = 0u;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(cur_gen) : "l"(d_bar + 1) : "memory");
        const uint32_t target_gen = cur_gen + 1u;
        __threadfence_system();
        const uint32_t prev = atomicAdd(d_bar, 1u);
        if (prev == static_cast<uint32_t>(num_ctas - 1)) {
            d_bar[0] = 0u;
            ring_signal_and_wait(ctrl, slot, nbytes, op);
            asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(d_bar + 1), "r"(target_gen) : "memory");
        } else {
            uint32_t spins = 0u;
            for (;;) {
                uint32_t g = 0u;
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(g) : "l"(d_bar + 1) : "memory");
                if (static_cast<int32_t>(g - target_gen) >= 0) break;
                if (++spins > 8192u) __nanosleep(32u);
            }
        }
    }
    __syncthreads();
}

static __device__ __forceinline__ uint32_t add2_bf16_u32(uint32_t a, uint32_t b) {
    float x = __uint_as_float(a << 16) + __uint_as_float(b << 16);
    float y = __uint_as_float(a & 0xFFFF0000u) + __uint_as_float(b & 0xFFFF0000u);
    __nv_bfloat162 r = __floats2bfloat162_rn(x, y);
    return *reinterpret_cast<const uint32_t*>(&r);
}

static __device__ __forceinline__ uint32_t add4_bf16_u32(uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3) {
    float x = (__uint_as_float(u0 << 16) + __uint_as_float(u1 << 16)) +
              (__uint_as_float(u2 << 16) + __uint_as_float(u3 << 16));
    float y = (__uint_as_float(u0 & 0xFFFF0000u) + __uint_as_float(u1 & 0xFFFF0000u)) +
              (__uint_as_float(u2 & 0xFFFF0000u) + __uint_as_float(u3 & 0xFFFF0000u));
    __nv_bfloat162 r = __floats2bfloat162_rn(x, y);
    return *reinterpret_cast<const uint32_t*>(&r);
}

static __device__ __forceinline__ uint4 reduce4_ordered_u4(
    uint4 loc, uint4 cw, uint4 ccw, uint4 opp, int rank)
{
    uint4 r0, r1, r2, r3;
    if (rank == 0)      { r0 = loc; r1 = cw;  r2 = opp; r3 = ccw; }
    else if (rank == 1) { r0 = ccw; r1 = loc; r2 = cw;  r3 = opp; }
    else if (rank == 2) { r0 = opp; r1 = ccw; r2 = loc; r3 = cw;  }
    else                { r0 = cw;  r1 = opp; r2 = ccw; r3 = loc; }
    return make_uint4(
        add4_bf16_u32(r0.x, r1.x, r2.x, r3.x),
        add4_bf16_u32(r0.y, r1.y, r2.y, r3.y),
        add4_bf16_u32(r0.z, r1.z, r2.z, r3.z),
        add4_bf16_u32(r0.w, r1.w, r2.w, r3.w));
}

static __device__ __forceinline__ uint4 reduce2_ordered_u4(uint4 loc, uint4 peer, int rank) {
    const uint4 a = (rank == 0) ? loc  : peer;
    const uint4 b = (rank == 0) ? peer : loc;
    return make_uint4(
        add2_bf16_u32(a.x, b.x), add2_bf16_u32(a.y, b.y),
        add2_bf16_u32(a.z, b.z), add2_bf16_u32(a.w, b.w));
}

__global__ void __launch_bounds__(256, 4) k_copy_u4(void* __restrict__ dst, const void* __restrict__ src, size_t n_u4) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n_u4) {
        const uint4 v = reinterpret_cast<const uint4*>(src)[i];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                     :: "l"(reinterpret_cast<uint4*>(dst) + i), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
#else
        reinterpret_cast<uint4*>(dst)[i] = v;
#endif
    }
}

__global__ void __launch_bounds__(32, 1) k_comm_ring_xchg(
    CommRingCtrl* __restrict__ ctrl, uint32_t slot, uint32_t nbytes, uint32_t op)
{
    if (threadIdx.x == 0) ring_signal_and_wait(ctrl, slot, nbytes, op);
}

__global__ void __launch_bounds__(32, 1) k_comm_ring_signal(
    CommRingCtrl* __restrict__ ctrl, uint32_t slot, uint32_t nbytes, uint32_t op)
{
    if (threadIdx.x == 0) {
        const uint64_t seq = ctrl->dev_seq + 1ULL;
        ctrl->dev_seq    = seq;
        ctrl->gpu_slot   = slot;
        ctrl->gpu_nbytes = nbytes;
        ctrl->gpu_op     = op;
        ctrl->gpu_arg    = 0u;
        __threadfence_system();
        st_rel_sys_u64(&ctrl->gpu_ready_seq, seq);
    }
}

__global__ void __launch_bounds__(32, 1) k_comm_ring_wait(CommRingCtrl* __restrict__ ctrl) {
    if (threadIdx.x == 0) {
        const uint64_t seq = ctrl->dev_seq;
        uint32_t spins = 0u;
        while (ld_acq_sys_u64(&ctrl->cpu_done_seq) < seq) {
            if ((spins & 63u) == 0u && ld_acq_sys_u32(&ctrl->fault) != 0u) break;
            if (++spins > 8192u) __nanosleep(32u);
        }
        __threadfence_system();
    }
}

// ============================================================================
// 1. 1-Launch Cooperative-Barrier Fused AllReduce + Dual-Eps Sandwich Norm
//    + Next Norm + Inline Q8 / Inline H32+Q8 (M = 1..16, TP=2 & TP=4!)
// ============================================================================
template <int WS>
__global__ void __launch_bounds__(256, 3) k_ring_ar_sandwich_norm_bf16_mcta(
    void*                __restrict__ d_send_dst,
    const __nv_bfloat16* __restrict__ o_local,
    const void*          __restrict__ d_recv_cw,
    const void*          __restrict__ d_recv_ccw,
    const void*          __restrict__ d_recv_opp,
    __nv_bfloat16*       __restrict__ x,
    const __nv_bfloat16* __restrict__ post_w,
    const __nv_bfloat16* __restrict__ next_w,
    __nv_bfloat16*       __restrict__ next_out,
    int8_t*              __restrict__ d_xq,
    float*               __restrict__ d_dx,
    float*               __restrict__ d_sx,
    int M, int D, float post_eps, float next_eps, int rank, bool next_h32,
    CommRingCtrl*        __restrict__ ctrl,
    uint32_t*            __restrict__ d_bar,
    uint32_t slot)
{
    const int row = blockIdx.x;
    if (row >= M) return;
    const int d8 = D >> 3;
    const size_t row_off8 = static_cast<size_t>(row) * d8;

    __shared__ __align__(16) __nv_bfloat16 s_buf[8192]; // D <= 8192 (Muse D=6656!)

    // Stage local row ONCE into both d_send_[slot] (write-through!) and s_buf!
    const uint4* ol4 = reinterpret_cast<const uint4*>(o_local) + row_off8;
    uint4* sd4       = reinterpret_cast<uint4*>(d_send_dst)    + row_off8;
    for (int i = threadIdx.x; i < d8; i += 256) {
        const uint4 v = ol4[i];
        st_wt_u4(sd4 + i, v);
        *reinterpret_cast<uint4*>(&s_buf[i * 8]) = v;
    }
    __syncthreads();

    coop_barrier_and_ring(M, d_bar, ctrl, slot, static_cast<uint32_t>(static_cast<size_t>(M) * D * sizeof(__nv_bfloat16)), kRingOpXchg);

    // Pass 1: exact rank-ordered FP32 sum -> s_buf + sq_o
    const uint4* rcw4  = reinterpret_cast<const uint4*>(d_recv_cw)  + row_off8;
    const uint4* rccw4 = (WS == 4) ? (reinterpret_cast<const uint4*>(d_recv_ccw) + row_off8) : nullptr;
    const uint4* ropp4 = (WS == 4) ? (reinterpret_cast<const uint4*>(d_recv_opp) + row_off8) : nullptr;
    float sq_o = 0.0f;
    for (int i = threadIdx.x; i < d8; i += 256) {
        const uint4 lv = *reinterpret_cast<const uint4*>(&s_buf[i * 8]);
        uint4 obuf;
        if constexpr (WS == 4) {
            obuf = reduce4_ordered_u4(lv, ld_cv_u4(rcw4 + i), ld_cv_u4(rccw4 + i), ld_cv_u4(ropp4 + i), rank);
        } else {
            obuf = reduce2_ordered_u4(lv, ld_cv_u4(rcw4 + i), rank);
        }
        const __nv_bfloat162* o2 = reinterpret_cast<const __nv_bfloat162*>(&obuf);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float fa = __bfloat162float(o2[j].x), fb = __bfloat162float(o2[j].y);
            sq_o = fmaf(fa, fa, fmaf(fb, fb, sq_o));
        }
        *reinterpret_cast<uint4*>(&s_buf[i * 8]) = obuf;
    }
    const float inv_o = rsqrtf(block_sum_256(sq_o) / static_cast<float>(D) + post_eps);

    // Pass 2: x_new = x + o * inv_o * post_w -> DRAM & s_buf + sq_x
    __nv_bfloat16* xr = x + static_cast<size_t>(row) * D;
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
            nr[d0] = b0; nr[d1] = b1;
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
}

// ============================================================================
// 2. 1-Launch Cooperative-Barrier In-Place AllReduce (M <= 24, DFlash2!)
// ============================================================================
template <int WS>
__global__ void __launch_bounds__(256, 4) k_ring_ar_inplace_mcta(
    void*          __restrict__ d_send_dst,
    __nv_bfloat16* __restrict__ d_buf,
    const void*    __restrict__ d_recv_cw,
    const void*    __restrict__ d_recv_ccw,
    const void*    __restrict__ d_recv_opp,
    size_t total_u4, int num_ctas, int rank,
    CommRingCtrl*  __restrict__ ctrl,
    uint32_t*      __restrict__ d_bar,
    uint32_t slot, uint32_t nbytes)
{
    uint4* sd4       = reinterpret_cast<uint4*>(d_send_dst);
    uint4* b4        = reinterpret_cast<uint4*>(d_buf);
    const size_t stride = static_cast<size_t>(num_ctas) * 256ULL;
    const size_t base   = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
    for (size_t i = base; i < total_u4; i += stride) {
        st_wt_u4(sd4 + i, b4[i]);
    }
    __syncthreads();
    coop_barrier_and_ring(num_ctas, d_bar, ctrl, slot, nbytes, kRingOpXchg);

    const uint4* rcw4  = reinterpret_cast<const uint4*>(d_recv_cw);
    const uint4* rccw4 = (WS == 4) ? reinterpret_cast<const uint4*>(d_recv_ccw) : nullptr;
    const uint4* ropp4 = (WS == 4) ? reinterpret_cast<const uint4*>(d_recv_opp) : nullptr;
    for (size_t i = base; i < total_u4; i += stride) {
        const uint4 lv = b4[i];
        if constexpr (WS == 4) b4[i] = reduce4_ordered_u4(lv, ld_cv_u4(rcw4 + i), ld_cv_u4(rccw4 + i), ld_cv_u4(ropp4 + i), rank);
        else                   b4[i] = reduce2_ordered_u4(lv, ld_cv_u4(rcw4 + i), rank);
    }
}

template <int WS>
__global__ void __launch_bounds__(256, 4) k_reduce_bf16_ordered(
    __nv_bfloat16* __restrict__ local_io,
    const void*    __restrict__ recv_cw,
    const void*    __restrict__ recv_ccw,
    const void*    __restrict__ recv_opp,
    size_t count, int rank)
{
    const size_t i8 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t idx = i8 * 8;
    if (idx + 7 < count) {
        uint4* l4 = reinterpret_cast<uint4*>(local_io) + i8;
        const uint4 lv = *l4;
        if constexpr (WS == 4) {
            *l4 = reduce4_ordered_u4(
                lv,
                ld_cv_u4(reinterpret_cast<const uint4*>(recv_cw)  + i8),
                ld_cv_u4(reinterpret_cast<const uint4*>(recv_ccw) + i8),
                ld_cv_u4(reinterpret_cast<const uint4*>(recv_opp) + i8), rank);
        } else {
            *l4 = reduce2_ordered_u4(lv, ld_cv_u4(reinterpret_cast<const uint4*>(recv_cw) + i8), rank);
        }
    } else {
        const __nv_bfloat16* cw  = static_cast<const __nv_bfloat16*>(recv_cw);
        const __nv_bfloat16* ccw = static_cast<const __nv_bfloat16*>(recv_ccw);
        const __nv_bfloat16* opp = static_cast<const __nv_bfloat16*>(recv_opp);
        for (size_t k = idx; k < count && k < idx + 8; ++k) {
            float l = __bfloat162float(local_io[k]);
            float c = __bfloat162float(cw[k]);
            if constexpr (WS == 4) {
                float w = __bfloat162float(ccw[k]), o = __bfloat162float(opp[k]);
                float r0, r1, r2, r3;
                if (rank == 0)      { r0=l; r1=c; r2=o; r3=w; }
                else if (rank == 1) { r0=w; r1=l; r2=c; r3=o; }
                else if (rank == 2) { r0=o; r1=w; r2=l; r3=c; }
                else                { r0=c; r1=o; r2=w; r3=l; }
                local_io[k] = __float2bfloat16((r0 + r1) + (r2 + r3));
            } else {
                local_io[k] = __float2bfloat16((rank == 0 ? l : c) + (rank == 0 ? c : l));
            }
        }
    }
}

// 1-Launch CUDA-Graph-Safe Small Byte AllGather (for DFlash2 top16 merge <= 8 KiB!)
template <int WS>
__global__ void __launch_bounds__(256, 1) k_ring_allgather_small(
    void*       __restrict__ d_send_dst,
    const void* __restrict__ d_local,
    const void* __restrict__ d_recv_cw,
    const void* __restrict__ d_recv_ccw,
    const void* __restrict__ d_recv_opp,
    void*       __restrict__ d_out_all,
    size_t n_u4, int rank,
    CommRingCtrl* __restrict__ ctrl, uint32_t slot, uint32_t nbytes)
{
    uint4* sd4 = reinterpret_cast<uint4*>(d_send_dst);
    const uint4* src4 = reinterpret_cast<const uint4*>(d_local);
    uint4* out4 = reinterpret_cast<uint4*>(d_out_all);
    for (size_t i = threadIdx.x; i < n_u4; i += 256) {
        const uint4 v = src4[i];
        st_wt_u4(sd4 + i, v);
        out4[static_cast<size_t>(rank) * n_u4 + i] = v;
    }
    __syncthreads();
    if (threadIdx.x == 0) ring_signal_and_wait(ctrl, slot, nbytes, kRingOpXchg);
    __syncthreads();
    const uint4* cw4 = reinterpret_cast<const uint4*>(d_recv_cw);
    if constexpr (WS == 2) {
        const size_t peer_off = static_cast<size_t>(rank ^ 1) * n_u4;
        for (size_t i = threadIdx.x; i < n_u4; i += 256) out4[peer_off + i] = ld_cv_u4(cw4 + i);
    } else {
        const uint4* ccw4 = reinterpret_cast<const uint4*>(d_recv_ccw);
        const uint4* opp4 = reinterpret_cast<const uint4*>(d_recv_opp);
        const size_t off_cw  = static_cast<size_t>((rank + 1) & 3) * n_u4;
        const size_t off_ccw = static_cast<size_t>((rank + 3) & 3) * n_u4;
        const size_t off_opp = static_cast<size_t>((rank + 2) & 3) * n_u4;
        for (size_t i = threadIdx.x; i < n_u4; i += 256) {
            out4[off_cw  + i] = ld_cv_u4(cw4  + i);
            out4[off_ccw + i] = ld_cv_u4(ccw4 + i);
            out4[off_opp + i] = ld_cv_u4(opp4 + i);
        }
    }
}

// ============================================================================
// 3. Full-Range UE8M0 Block-32 MXFP8 Wire-Compressed Prefill AllReduce Kernels
//    Row stride = D + ((D/32 + 63) & ~63) bytes -> 64B-aligned per row!
//    For Muse D=6656: 208 scales padded to 256B -> 6912 B/row (1.93x < 13312 B!)
// ============================================================================
static __host__ __device__ __forceinline__ size_t mxfp8_row_bytes(int D) {
    const size_t ng_pad = (static_cast<size_t>(D >> 5) + 63ULL) & ~63ULL;
    return static_cast<size_t>(D) + ng_pad;
}

// 100% 128B-Coalesced SMEM-Buffered Pack: BF16 (or raw FP8 c0 * sx * sw!) -> Block-32 UE8M0 MXFP8
// Packs in SMEM (warp-per-block, 0 bank conflicts!), then flushes to host-mapped NIC RAM via
// contiguous 16B `st.global.wt.v4.u32` (512B/warp!) — ZERO 1B/4B or strided mapped stores!
__device__ __forceinline__ void pack_row_to_mxfp8_smem_u4(
    const __nv_bfloat16* __restrict__ src_row,
    float                             row_sx,
    const float*         __restrict__ c_sw,
    uint8_t*             __restrict__ s_row, // >= mxfp8_row_bytes(D), 16B aligned!
    int D)
{
    const int wid   = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int n_blk = D >> 5;
    const size_t rb = mxfp8_row_bytes(D);

    // Zero scale padding tail [D + n_blk .. rb) cleanly
    for (int i = D + n_blk + threadIdx.x; i < static_cast<int>(rb); i += 256) s_row[i] = 0u;

    for (int b = wid; b < n_blk; b += 8) {
        const int d = (b << 5) + lane;
        float v = __bfloat162float(src_row[d]);
        if (c_sw) v *= row_sx * __ldg(&c_sw[d]);
        const float amax = warp_max(fabsf(v));
        uint8_t sc_u8; float inv_sc;
        calc_ue8m0_scale(amax, sc_u8, inv_sc);
        if (lane == 0) s_row[D + b] = sc_u8;
        const float fv      = v * inv_sc;
        const float fv_next = __shfl_down_sync(0xffffffffu, fv, 1);
        const uint32_t p2    = pack2_fp8_e4m3(fv, fv_next);
        const uint32_t p2_hi = __shfl_down_sync(0xffffffffu, p2, 2);
        if ((lane & 3) == 0) {
            *reinterpret_cast<uint32_t*>(s_row + (b << 5) + lane) = p2 | (p2_hi << 16);
        }
    }
    __syncthreads();
}

__global__ void __launch_bounds__(256, 4) k_stage_tp2_mxfp8_rows(
    const __nv_bfloat16* __restrict__ src,
    const float*         __restrict__ c_sx,
    const float*         __restrict__ c_sw,
    uint8_t*             __restrict__ dst_send,
    int M, int D)
{
    const int row = blockIdx.x;
    if (row >= M) return;
    __shared__ __align__(16) uint8_t s_row[8448]; // fits D <= 8192 + 256 scales!
    const float sx = c_sx ? c_sx[row] : 1.0f;
    pack_row_to_mxfp8_smem_u4(src + static_cast<size_t>(row) * D, sx, c_sw, s_row, D);
    const size_t rb  = mxfp8_row_bytes(D);
    const size_t rb4 = rb >> 4;
    uint4* dst4 = reinterpret_cast<uint4*>(dst_send + static_cast<size_t>(row) * rb);
    const uint4* s4 = reinterpret_cast<const uint4*>(s_row);
    for (size_t i = threadIdx.x; i < rb4; i += 256) st_wt_u4(dst4 + i, s4[i]);
}

// Stage 3 peer slices of `src [4 * sub_m, D]` into TP=4 RS4 buffers via 100% coalesced 16B `st_wt_u4`!
__global__ void __launch_bounds__(256, 4) k_stage_rs4_mxfp8_rows(
    const __nv_bfloat16* __restrict__ src,
    const float*         __restrict__ c_sx,
    const float*         __restrict__ c_sw,
    uint8_t*             __restrict__ dst_cw,
    uint8_t*             __restrict__ dst_ccw,
    int sub_m, int D, int rank)
{
    const size_t rb  = mxfp8_row_bytes(D);
    const size_t rb4 = rb >> 4;
    const size_t S   = static_cast<size_t>(sub_m) * rb;
    const size_t s0  = (S >= 128ULL) ? ((S / 2ULL) & ~63ULL) : S;
    const int idx = blockIdx.x;
    const int peer_idx = idx / sub_m; // 0=cw, 1=ccw, 2=opp
    const int r_loc    = idx - peer_idx * sub_m;
    if (peer_idx >= 3) return;

    __shared__ __align__(16) uint8_t s_row[8448];
    const int target_rank = (peer_idx == 0) ? ((rank + 1) & 3)
                          : ((peer_idx == 1) ? ((rank + 3) & 3) : ((rank + 2) & 3));
    const int src_row_i = target_rank * sub_m + r_loc;
    const float sx = c_sx ? c_sx[src_row_i] : 1.0f;
    pack_row_to_mxfp8_smem_u4(src + static_cast<size_t>(src_row_i) * D, sx, c_sw, s_row, D);

    const size_t rel_off = static_cast<size_t>(r_loc) * rb;
    const uint4* s4 = reinterpret_cast<const uint4*>(s_row);
    if (peer_idx == 0) {
        uint4* dst4 = reinterpret_cast<uint4*>(dst_cw + rel_off);
        for (size_t i = threadIdx.x; i < rb4; i += 256) st_wt_u4(dst4 + i, s4[i]);
    } else if (peer_idx == 1) {
        uint4* dst4 = reinterpret_cast<uint4*>(dst_ccw + rel_off);
        for (size_t i = threadIdx.x; i < rb4; i += 256) st_wt_u4(dst4 + i, s4[i]);
    } else if (rel_off + rb <= s0) {
        uint4* dst4 = reinterpret_cast<uint4*>(dst_cw + S + rel_off);
        for (size_t i = threadIdx.x; i < rb4; i += 256) st_wt_u4(dst4 + i, s4[i]);
    } else if (rel_off >= s0) {
        uint4* dst4 = reinterpret_cast<uint4*>(dst_ccw + S + (rel_off - s0));
        for (size_t i = threadIdx.x; i < rb4; i += 256) st_wt_u4(dst4 + i, s4[i]);
    } else {
        for (size_t i = threadIdx.x; i < rb4; i += 256) {
            const size_t goff = rel_off + (i << 4);
            if (goff < s0) st_wt_u4(reinterpret_cast<uint4*>(dst_cw + S + goff), s4[i]);
            else           st_wt_u4(reinterpret_cast<uint4*>(dst_ccw + S + (goff - s0)), s4[i]);
        }
    }
}

// 100% 128B-Coalesced SMEM-Buffered RS4 Reduce + Repack MXFP8 (`ld_cv_u4` in, `st_wt_u4` out!)
__global__ void __launch_bounds__(256, 3) k_reduce_rs4_repack_mxfp8(
    const __nv_bfloat16* __restrict__ src_my_slice, // [sub_m, D]
    const float*         __restrict__ c_sx_my,      // nullable [sub_m]
    const float*         __restrict__ c_sw,         // nullable [D]
    const uint8_t*       __restrict__ recv_cw,      // [sub_m, rb]
    const uint8_t*       __restrict__ recv_ccw,     // [sub_m, rb]
    const uint8_t*       __restrict__ recv_opp,     // [sub_m, rb]
    uint8_t*             __restrict__ dst_ag_send,  // [sub_m, rb]
    int sub_m, int D, int rank)
{
    const int row = blockIdx.x;
    if (row >= sub_m) return;
    const size_t rb  = mxfp8_row_bytes(D);
    const size_t rb4 = rb >> 4;
    const __nv_bfloat16* sloc = src_my_slice + static_cast<size_t>(row) * D;
    const uint4* rcw4  = reinterpret_cast<const uint4*>(recv_cw  + static_cast<size_t>(row) * rb);
    const uint4* rccw4 = reinterpret_cast<const uint4*>(recv_ccw + static_cast<size_t>(row) * rb);
    const uint4* ropp4 = reinterpret_cast<const uint4*>(recv_opp + static_cast<size_t>(row) * rb);

    __shared__ __align__(16) uint8_t s_cw[8448], s_ccw[8448], s_opp[8448];
    uint4* scw4  = reinterpret_cast<uint4*>(s_cw);
    uint4* sccw4 = reinterpret_cast<uint4*>(s_ccw);
    uint4* sopp4 = reinterpret_cast<uint4*>(s_opp);
    for (size_t i = threadIdx.x; i < rb4; i += 256) {
        scw4[i]  = ld_cv_u4(rcw4  + i);
        sccw4[i] = ld_cv_u4(rccw4 + i);
        sopp4[i] = ld_cv_u4(ropp4 + i);
    }
    __syncthreads();

    const int wid   = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int n_blk = D >> 5;
    const uint32_t sh16 = (lane & 2) * 8;
    const float row_sx  = c_sx_my ? c_sx_my[row] : 1.0f;

    for (int b = wid; b < n_blk; b += 8) {
        const int d = (b << 5) + lane;
        const float sc_cw  = ue8m0_to_float(s_cw[D + b]);
        const float sc_ccw = ue8m0_to_float(s_ccw[D + b]);
        const float sc_opp = ue8m0_to_float(s_opp[D + b]);
        const uint32_t w_cw  = *reinterpret_cast<const uint32_t*>(s_cw  + (b << 5) + (lane & ~3));
        const uint32_t w_ccw = *reinterpret_cast<const uint32_t*>(s_ccw + (b << 5) + (lane & ~3));
        const uint32_t w_opp = *reinterpret_cast<const uint32_t*>(s_opp + (b << 5) + (lane & ~3));
        const float2 fcw  = unpack2_fp8_e4m3((w_cw  >> sh16) & 0xFFFFu);
        const float2 fccw = unpack2_fp8_e4m3((w_ccw >> sh16) & 0xFFFFu);
        const float2 fopp = unpack2_fp8_e4m3((w_opp >> sh16) & 0xFFFFu);
        const float vw = ((lane & 1) ? fcw.y  : fcw.x)  * sc_cw;
        const float vc = ((lane & 1) ? fccw.y : fccw.x) * sc_ccw;
        const float vo = ((lane & 1) ? fopp.y : fopp.x) * sc_opp;
        float vl = __bfloat162float(sloc[d]);
        if (c_sw) vl *= row_sx * __ldg(&c_sw[d]);

        float r0, r1, r2, r3;
        if (rank == 0)      { r0 = vl; r1 = vw; r2 = vo; r3 = vc; }
        else if (rank == 1) { r0 = vc; r1 = vl; r2 = vw; r3 = vo; }
        else if (rank == 2) { r0 = vo; r1 = vc; r2 = vl; r3 = vw; }
        else                { r0 = vw; r1 = vo; r2 = vc; r3 = vl; }
        const float sum  = (r0 + r1) + (r2 + r3);
        const float amax = warp_max(fabsf(sum));
        uint8_t sc_u8; float inv_sc;
        calc_ue8m0_scale(amax, sc_u8, inv_sc);
        const float fv      = sum * inv_sc;
        const float fv_next = __shfl_down_sync(0xffffffffu, fv, 1);
        const uint32_t p2    = pack2_fp8_e4m3(fv, fv_next);
        const uint32_t p2_hi = __shfl_down_sync(0xffffffffu, p2, 2);
        __syncwarp();
        if ((lane & 3) == 0) *reinterpret_cast<uint32_t*>(s_cw + (b << 5) + lane) = p2 | (p2_hi << 16);
        if (lane == 0) s_cw[D + b] = sc_u8;
    }
    __syncthreads();
    uint4* dst4 = reinterpret_cast<uint4*>(dst_ag_send + static_cast<size_t>(row) * rb);
    for (size_t i = threadIdx.x; i < rb4; i += 256) st_wt_u4(dst4 + i, scw4[i]);
}

// Vectorized c0 * sx * sw -> BF16 staging into RoCE send buffer (for MUSE_PREFILL_AR_BF16=1 fallback!)
__global__ void __launch_bounds__(256, 4) k_stage_bf16_from_c0(
    const __nv_bfloat16* __restrict__ c0,
    const float*         __restrict__ c_sx,
    const float*         __restrict__ c_sw,
    __nv_bfloat16*       __restrict__ dst_send,
    int M, int D)
{
    const int row = blockIdx.x;
    if (row >= M) return;
    const float sx = c_sx[row];
    const int d8 = D >> 3;
    const __nv_bfloat16* sr = c0 + static_cast<size_t>(row) * D;
    uint4* dst4 = reinterpret_cast<uint4*>(dst_send + static_cast<size_t>(row) * D);
    for (int i = threadIdx.x; i < d8; i += 256) {
        const uint4 raw = *reinterpret_cast<const uint4*>(sr + i * 8);
        const float4 sw0 = *reinterpret_cast<const float4*>(c_sw + i * 8);
        const float4 sw1 = *reinterpret_cast<const float4*>(c_sw + i * 8 + 4);
        const __nv_bfloat162* c2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float sw[8] = {sw0.x, sw0.y, sw0.z, sw0.w, sw1.x, sw1.y, sw1.z, sw1.w};
        uint4 out_u4;
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out_u4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            o2[j] = __floats2bfloat162_rn(
                __bfloat162float(c2[j].x) * sx * sw[2 * j],
                __bfloat162float(c2[j].y) * sx * sw[2 * j + 1]);
        }
        st_wt_u4(dst4 + i, out_u4);
    }
}

// Shared epilogue: given `s_buf[D]` holding the reduced `o` row (BF16) and `sq_o`,
// perform Dual-Eps Sandwich Residual Norm (`x += rms(o)*post_w`) + Next Norm (+ H32!) -> Row-FP8 (or BF16)!
static __device__ __forceinline__ void sandwich_from_smem_to_fp8(
    __nv_bfloat16*       __restrict__ s_buf,
    float                             sq_o,
    __nv_bfloat16*       __restrict__ xr,
    const __nv_bfloat16* __restrict__ post_w,
    const __nv_bfloat16* __restrict__ next_w,
    __nv_bfloat16*       __restrict__ next_bf16_row,
    uint8_t*             __restrict__ out_fp8_row,
    float*               __restrict__ out_sx_ptr,
    int D, float post_eps, float next_eps, bool next_h32, bool write_fp8)
{
    const int d8 = D >> 3;
    const float inv_o = rsqrtf(block_sum_256(sq_o) / static_cast<float>(D) + post_eps);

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
        if (!next_bf16_row) return;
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
            *reinterpret_cast<uint4*>(next_bf16_row + i * 8) = out_u4;
        }
        return;
    }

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
    if (threadIdx.x == 0) *out_sx_ptr = sc;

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
        *reinterpret_cast<uint2*>(out_fp8_row + i * 8) = out8;
    }
}

// 100% 128B-Coalesced SMEM-Buffered Symmetric TP=2 MXFP8 Unpack + Reduce + Sandwich -> Direct Row-FP8!
// Both ranks read their own already-staged MXFP8 bytes (o_self = d_send_[slot]) and peer's MXFP8 bytes
// (o_peer = d_recv_[slot]), guaranteeing bit-for-bit identical residual streams d_x across Rank 0 & Rank 1!
__global__ void __launch_bounds__(256, 3) k_reduce_tp2_mxfp8_sandwich_to_fp8(
    const uint8_t*       __restrict__ o_self,
    const uint8_t*       __restrict__ o_peer,
    __nv_bfloat16*       __restrict__ x,
    const __nv_bfloat16* __restrict__ post_w,
    const __nv_bfloat16* __restrict__ next_w,
    __nv_bfloat16*       __restrict__ next_bf16,
    __nv_fp8_e4m3*       __restrict__ out_x_fp8,
    float*               __restrict__ out_sx,
    int cur_m, int D, float post_eps, float next_eps, int rank,
    bool next_h32, bool write_fp8)
{
    const int row = blockIdx.x;
    if (row >= cur_m) return;
    __shared__ __align__(16) __nv_bfloat16 s_buf[8192];
    __shared__ __align__(16) uint8_t s_peer[8448];
    const size_t rb  = mxfp8_row_bytes(D);
    const size_t rb4 = rb >> 4;
    const uint8_t* os = o_self + static_cast<size_t>(row) * rb;
    const uint4* op4 = reinterpret_cast<const uint4*>(o_peer + static_cast<size_t>(row) * rb);
    uint4* sp4 = reinterpret_cast<uint4*>(s_peer);
    for (size_t i = threadIdx.x; i < rb4; i += 256) sp4[i] = ld_cv_u4(op4 + i);
    __syncthreads();

    const int wid   = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int n_blk = D >> 5;
    const uint32_t sh16 = (lane & 2) * 8;
    float sq_o = 0.0f;

    for (int b = wid; b < n_blk; b += 8) {
        const int d = (b << 5) + lane;
        const float sc_p = ue8m0_to_float(s_peer[D + b]);
        const uint32_t wp = *reinterpret_cast<const uint32_t*>(s_peer + (b << 5) + (lane & ~3));
        const float2 fp = unpack2_fp8_e4m3((wp >> sh16) & 0xFFFFu);
        const float pv  = ((lane & 1) ? fp.y : fp.x) * sc_p;
        const float sc_s = ue8m0_to_float(os[D + b]);
        const uint32_t ws = *reinterpret_cast<const uint32_t*>(os + (b << 5) + (lane & ~3));
        const float2 fs = unpack2_fp8_e4m3((ws >> sh16) & 0xFFFFu);
        const float lv  = ((lane & 1) ? fs.y : fs.x) * sc_s;
        const float a = (rank == 0) ? lv : pv;
        const float c = (rank == 0) ? pv : lv;
        const __nv_bfloat16 bf = __float2bfloat16(a + c);
        s_buf[d] = bf;
        const float fb = __bfloat162float(bf);
        sq_o = fmaf(fb, fb, sq_o);
    }
    __syncthreads();
    sandwich_from_smem_to_fp8(
        s_buf, sq_o, x + static_cast<size_t>(row) * D, post_w, next_w,
        next_bf16 ? (next_bf16 + static_cast<size_t>(row) * D) : nullptr,
        reinterpret_cast<uint8_t*>(out_x_fp8) + static_cast<size_t>(row) * D,
        out_sx + row, D, post_eps, next_eps, next_h32, write_fp8);
}

// 100% 128B-Coalesced SMEM-Buffered TP=4 Post-AG4 MXFP8 Unpack + Sandwich -> Direct Row-FP8!
__global__ void __launch_bounds__(256, 3) k_unpack_ag4_mxfp8_sandwich_to_fp8(
    const uint8_t*       __restrict__ ag_loc,
    const uint8_t*       __restrict__ ag_cw,
    const uint8_t*       __restrict__ ag_ccw,
    const uint8_t*       __restrict__ ag_opp,
    __nv_bfloat16*       __restrict__ x,
    const __nv_bfloat16* __restrict__ post_w,
    const __nv_bfloat16* __restrict__ next_w,
    __nv_bfloat16*       __restrict__ next_bf16,
    __nv_fp8_e4m3*       __restrict__ out_x_fp8,
    float*               __restrict__ out_sx,
    int sub_m, int D, float post_eps, float next_eps, int rank,
    bool next_h32, bool write_fp8)
{
    const int row = blockIdx.x;
    if (row >= 4 * sub_m) return;
    const int src_rank = row / sub_m;
    const int r_loc    = row - src_rank * sub_m;
    const int d_rk     = (src_rank - rank + 4) & 3;
    const uint8_t* base_ptr = (d_rk == 0) ? ag_loc : ((d_rk == 1) ? ag_cw : ((d_rk == 3) ? ag_ccw : ag_opp));
    const size_t rb  = mxfp8_row_bytes(D);
    const size_t rb4 = rb >> 4;
    const uint4* rp4 = reinterpret_cast<const uint4*>(base_ptr + static_cast<size_t>(r_loc) * rb);

    __shared__ __align__(16) __nv_bfloat16 s_buf[8192];
    __shared__ __align__(16) uint8_t s_row[8448];
    uint4* sr4 = reinterpret_cast<uint4*>(s_row);
    for (size_t i = threadIdx.x; i < rb4; i += 256) sr4[i] = ld_cv_u4(rp4 + i);
    __syncthreads();

    const int wid   = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int n_blk = D >> 5;
    const uint32_t sh16 = (lane & 2) * 8;
    float sq_o = 0.0f;

    for (int b = wid; b < n_blk; b += 8) {
        const int d = (b << 5) + lane;
        const float sc = ue8m0_to_float(s_row[D + b]);
        const uint32_t wp = *reinterpret_cast<const uint32_t*>(s_row + (b << 5) + (lane & ~3));
        const float2 fp = unpack2_fp8_e4m3((wp >> sh16) & 0xFFFFu);
        const __nv_bfloat16 bf = __float2bfloat16(((lane & 1) ? fp.y : fp.x) * sc);
        s_buf[d] = bf;
        const float fb = __bfloat162float(bf);
        sq_o = fmaf(fb, fb, sq_o);
    }
    __syncthreads();
    sandwich_from_smem_to_fp8(
        s_buf, sq_o, x + static_cast<size_t>(row) * D, post_w, next_w,
        next_bf16 ? (next_bf16 + static_cast<size_t>(row) * D) : nullptr,
        reinterpret_cast<uint8_t*>(out_x_fp8) + static_cast<size_t>(row) * D,
        out_sx + row, D, post_eps, next_eps, next_h32, write_fp8);
}

// Exact BF16 Post-Exchange Reduce + Sandwich -> Direct Row-FP8 (supports BOTH TP=2 and TP=4!)
template <int WS>
__global__ void __launch_bounds__(256, 3) k_reduce_bf16_sandwich_to_fp8(
    const __nv_bfloat16* __restrict__ o_local,
    const __nv_bfloat16* __restrict__ o_cw,
    const __nv_bfloat16* __restrict__ o_ccw,
    const __nv_bfloat16* __restrict__ o_opp,
    __nv_bfloat16*       __restrict__ x,
    const __nv_bfloat16* __restrict__ post_w,
    const __nv_bfloat16* __restrict__ next_w,
    __nv_bfloat16*       __restrict__ next_bf16,
    __nv_fp8_e4m3*       __restrict__ out_x_fp8,
    float*               __restrict__ out_sx,
    int cur_m, int D, float post_eps, float next_eps, int rank,
    bool next_h32, bool write_fp8)
{
    const int row = blockIdx.x;
    if (row >= cur_m) return;
    __shared__ __align__(16) __nv_bfloat16 s_buf[8192];
    const int d8 = D >> 3;
    const size_t roff = static_cast<size_t>(row) * d8;
    const uint4* ol4  = reinterpret_cast<const uint4*>(o_local) + roff;
    const uint4* cw4  = reinterpret_cast<const uint4*>(o_cw)    + roff;
    const uint4* ccw4 = (WS == 4) ? (reinterpret_cast<const uint4*>(o_ccw) + roff) : nullptr;
    const uint4* opp4 = (WS == 4) ? (reinterpret_cast<const uint4*>(o_opp) + roff) : nullptr;

    float sq_o = 0.0f;
    for (int i = threadIdx.x; i < d8; i += 256) {
        uint4 obuf;
        if constexpr (WS == 4) obuf = reduce4_ordered_u4(ol4[i], ld_cv_u4(cw4 + i), ld_cv_u4(ccw4 + i), ld_cv_u4(opp4 + i), rank);
        else                   obuf = reduce2_ordered_u4(ol4[i], ld_cv_u4(cw4 + i), rank);
        const __nv_bfloat162* o2 = reinterpret_cast<const __nv_bfloat162*>(&obuf);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float fa = __bfloat162float(o2[j].x), fb = __bfloat162float(o2[j].y);
            sq_o = fmaf(fa, fa, fmaf(fb, fb, sq_o));
        }
        *reinterpret_cast<uint4*>(&s_buf[i * 8]) = obuf;
    }
    __syncthreads();
    sandwich_from_smem_to_fp8(
        s_buf, sq_o, x + static_cast<size_t>(row) * D, post_w, next_w,
        next_bf16 ? (next_bf16 + static_cast<size_t>(row) * D) : nullptr,
        reinterpret_cast<uint8_t*>(out_x_fp8) + static_cast<size_t>(row) * D,
        out_sx + row, D, post_eps, next_eps, next_h32, write_fp8);
}

__global__ void __launch_bounds__(256, 4) k_zero_fp8_pad_rows(
    __nv_fp8_e4m3* __restrict__ out_x_fp8, float* __restrict__ out_sx,
    int M, int M_pad, int D)
{
    const int row = M + blockIdx.x;
    if (row >= M_pad) return;
    if (threadIdx.x == 0) out_sx[row] = 1.0f;
    uint8_t* dst = reinterpret_cast<uint8_t*>(out_x_fp8) + static_cast<size_t>(row) * D;
    const int d8 = D >> 3;
    for (int i = threadIdx.x; i < d8; i += 256) *reinterpret_cast<uint2*>(dst + i * 8) = make_uint2(0u, 0u);
}

static inline bool stream_capturing(cudaStream_t s) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(s, &st) == cudaSuccess && st == cudaStreamCaptureStatusActive;
}

static inline bool use_prefill_ar_mxfp8() {
    static const bool en = []() {
        const char* e = std::getenv("MUSE_PREFILL_AR_BF16");
        return !(e && std::atoi(e) != 0);
    }();
    return en;
}

} // namespace

bool DirectComm::ring_bulk_ok() const noexcept {
    return (world_size_ == 2 || world_size_ == 4) && ring_active_ && d_ring_ctrl_ && d_send_[0] && d_recv_[0];
}

void DirectComm::ring_exchange_raw(const void* d_local, void* d_peer, size_t nbytes, cudaStream_t stream) {
    if (world_size_ <= 1 || nbytes == 0) return;
    const size_t cap = buf_bytes_ & ~size_t{255};
    const bool capturing = stream_capturing(stream);
    for (size_t off = 0; off < nbytes; off += cap) {
        const size_t cur = std::min(cap, nbytes - off);
        const int slot = next_slot_ & 3;
        next_slot_ = (next_slot_ + 1) & 3;
        if (capturing) ++capture_ring_ops_;
        else           ++ring_expected_seq_;
        const size_t cur_pad = (cur + 15ULL) & ~size_t{15};
        if ((reinterpret_cast<uintptr_t>(d_local) & 15ULL) == 0 && (cur & 15ULL) == 0) {
            const size_t n_u4 = cur >> 4;
            k_copy_u4<<<static_cast<int>((n_u4 + 255) / 256), 256, 0, stream>>>(d_send_[slot], static_cast<const uint8_t*>(d_local) + off, n_u4);
        } else {
            MUSE_CUDA_CHECK(cudaMemcpyAsync(d_send_[slot], static_cast<const uint8_t*>(d_local) + off, cur, cudaMemcpyDeviceToDevice, stream));
        }
        k_comm_ring_xchg<<<1, 32, 0, stream>>>(static_cast<CommRingCtrl*>(d_ring_ctrl_), static_cast<uint32_t>(slot), static_cast<uint32_t>(cur_pad), kRingOpXchg);
        if ((reinterpret_cast<uintptr_t>(d_peer) & 15ULL) == 0 && (cur & 15ULL) == 0) {
            const size_t n_u4 = cur >> 4;
            k_copy_u4<<<static_cast<int>((n_u4 + 255) / 256), 256, 0, stream>>>(static_cast<uint8_t*>(d_peer) + off, d_recv_[slot], n_u4);
        } else {
            MUSE_CUDA_CHECK(cudaMemcpyAsync(static_cast<uint8_t*>(d_peer) + off, d_recv_[slot], cur, cudaMemcpyDeviceToDevice, stream));
        }
    }
}

void DirectComm::ring_allgather_raw(const void* d_local, void* d_out_all, size_t nbytes, cudaStream_t stream) {
    if (world_size_ <= 1 || nbytes == 0) return;
    const int slot = next_slot_ & 3;
    next_slot_ = (next_slot_ + 1) & 3;
    if (stream_capturing(stream)) ++capture_ring_ops_;
    else                          ++ring_expected_seq_;

    if ((nbytes & 15ULL) == 0 && nbytes <= buf_bytes_) {
        const size_t n_u4 = nbytes >> 4;
        if (is_roce_tp4()) {
            k_ring_allgather_small<4><<<1, 256, 0, stream>>>(
                d_send_[slot], d_local, d_tp4_recv_[slot][0], d_tp4_recv_[slot][1], d_tp4_recv_[slot][2],
                d_out_all, n_u4, rank_, static_cast<CommRingCtrl*>(d_ring_ctrl_), static_cast<uint32_t>(slot), static_cast<uint32_t>(nbytes));
        } else {
            k_ring_allgather_small<2><<<1, 256, 0, stream>>>(
                d_send_[slot], d_local, d_recv_[slot], nullptr, nullptr,
                d_out_all, n_u4, rank_, static_cast<CommRingCtrl*>(d_ring_ctrl_), static_cast<uint32_t>(slot), static_cast<uint32_t>(nbytes));
        }
        return;
    }
    // Generic fallback
    MUSE_CUDA_CHECK(cudaMemcpyAsync(d_send_[slot], d_local, nbytes, cudaMemcpyDeviceToDevice, stream));
    k_comm_ring_xchg<<<1, 32, 0, stream>>>(static_cast<CommRingCtrl*>(d_ring_ctrl_), static_cast<uint32_t>(slot), static_cast<uint32_t>((nbytes + 15ULL) & ~15ULL), kRingOpXchg);
    uint8_t* dst = static_cast<uint8_t*>(d_out_all);
    MUSE_CUDA_CHECK(cudaMemcpyAsync(dst + static_cast<size_t>(rank_) * nbytes, d_local, nbytes, cudaMemcpyDeviceToDevice, stream));
    if (is_roce_tp4()) {
        MUSE_CUDA_CHECK(cudaMemcpyAsync(dst + static_cast<size_t>((rank_ + 1) & 3) * nbytes, d_tp4_recv_[slot][0], nbytes, cudaMemcpyDeviceToDevice, stream));
        MUSE_CUDA_CHECK(cudaMemcpyAsync(dst + static_cast<size_t>((rank_ + 3) & 3) * nbytes, d_tp4_recv_[slot][1], nbytes, cudaMemcpyDeviceToDevice, stream));
        MUSE_CUDA_CHECK(cudaMemcpyAsync(dst + static_cast<size_t>((rank_ + 2) & 3) * nbytes, d_tp4_recv_[slot][2], nbytes, cudaMemcpyDeviceToDevice, stream));
    } else {
        MUSE_CUDA_CHECK(cudaMemcpyAsync(dst + static_cast<size_t>(rank_ ^ 1) * nbytes, d_recv_[slot], nbytes, cudaMemcpyDeviceToDevice, stream));
    }
}

void DirectComm::allreduce_bf16_inplace(__nv_bfloat16* d_buf, size_t count, cudaStream_t stream) {
    if (world_size_ <= 1 || count == 0) return;
    const size_t nbytes = count * sizeof(__nv_bfloat16);
    const bool capturing = stream_capturing(stream);

    // 1-Launch Cooperative-Barrier fast path for decode/verify & DFlash2 drafter (<= 512 KiB, 16B aligned)!
    if (d_ring_bar_ && nbytes <= 524288ULL && nbytes <= buf_bytes_ &&
        (nbytes & 15ULL) == 0 && (reinterpret_cast<uintptr_t>(d_buf) & 15ULL) == 0) {
        const int slot = next_slot_ & 3;
        next_slot_ = (next_slot_ + 1) & 3;
        if (capturing) ++capture_ring_ops_;
        else           ++ring_expected_seq_;
        const size_t total_u4 = nbytes >> 4;
        const int num_ctas = static_cast<int>(std::min<size_t>(24ULL, std::max<size_t>(1ULL, (total_u4 + 255ULL) / 256ULL)));
        if (is_roce_tp4()) {
            k_ring_ar_inplace_mcta<4><<<num_ctas, 256, 0, stream>>>(
                d_send_[slot], d_buf, d_tp4_recv_[slot][0], d_tp4_recv_[slot][1], d_tp4_recv_[slot][2],
                total_u4, num_ctas, rank_, static_cast<CommRingCtrl*>(d_ring_ctrl_), d_ring_bar_,
                static_cast<uint32_t>(slot), static_cast<uint32_t>(nbytes));
        } else {
            k_ring_ar_inplace_mcta<2><<<num_ctas, 256, 0, stream>>>(
                d_send_[slot], d_buf, d_recv_[slot], nullptr, nullptr,
                total_u4, num_ctas, rank_, static_cast<CommRingCtrl*>(d_ring_ctrl_), d_ring_bar_,
                static_cast<uint32_t>(slot), static_cast<uint32_t>(nbytes));
        }
        stats_.allreduce_calls++;
        stats_.allreduce_bytes += nbytes;
        return;
    }

    const size_t cap = buf_bytes_ & ~size_t{255};
    for (size_t off = 0; off < nbytes; off += cap) {
        const size_t cur = std::min(cap, nbytes - off);
        const size_t cnt = cur / sizeof(__nv_bfloat16);
        const int slot = next_slot_ & 3;
        next_slot_ = (next_slot_ + 1) & 3;
        if (capturing) ++capture_ring_ops_;
        else           ++ring_expected_seq_;
        const size_t n_u4 = cur >> 4;
        if ((cur & 15ULL) == 0 && (reinterpret_cast<uintptr_t>(d_buf) & 15ULL) == 0) {
            k_copy_u4<<<static_cast<int>((n_u4 + 255) / 256), 256, 0, stream>>>(d_send_[slot], reinterpret_cast<const uint8_t*>(d_buf) + off, n_u4);
        } else {
            MUSE_CUDA_CHECK(cudaMemcpyAsync(d_send_[slot], reinterpret_cast<const uint8_t*>(d_buf) + off, cur, cudaMemcpyDeviceToDevice, stream));
        }
        k_comm_ring_xchg<<<1, 32, 0, stream>>>(static_cast<CommRingCtrl*>(d_ring_ctrl_), static_cast<uint32_t>(slot), static_cast<uint32_t>((cur + 15ULL) & ~size_t{15}), kRingOpXchg);
        const int grid = static_cast<int>(((cnt + 7) / 8 + 255) / 256);
        if (is_roce_tp4()) {
            k_reduce_bf16_ordered<4><<<grid, 256, 0, stream>>>(
                d_buf + off / sizeof(__nv_bfloat16), d_tp4_recv_[slot][0], d_tp4_recv_[slot][1], d_tp4_recv_[slot][2], cnt, rank_);
        } else {
            k_reduce_bf16_ordered<2><<<grid, 256, 0, stream>>>(
                d_buf + off / sizeof(__nv_bfloat16), d_recv_[slot], nullptr, nullptr, cnt, rank_);
        }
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
    cudaStream_t stream,
    const float* d_c0_sx,
    const float* d_c0_sw)
{
    if (world_size_ <= 1 || !ring_bulk_ok() || hidden > 8192 || (hidden & 31) != 0) return false;
    const bool capturing = stream_capturing(stream);
    const bool do_fp8    = write_fp8 && (d_next_norm_w != nullptr);
    const bool use_mxfp8 = use_prefill_ar_mxfp8() && (M >= 64);

    // ------------------------------------------------------------------------
    // Path A: TP=4 TRUE PIPE-4 Coalesced Block-32 UE8M0 MXFP8 RS4 + AG4!
    //         Overlaps BOTH stage(c+2) behind AG4(c) AND unpack(c-1) behind RS4(c)
    //         across all 4 slots + fuses raw c0 * sx * sw (ZERO d_o DRAM)!
    // ------------------------------------------------------------------------
    if (is_roce_tp4() && use_mxfp8 && (M >= 32) && ((M & 7) == 0)) {
        const size_t rb = mxfp8_row_bytes(hidden);
        int n_chunks = (M >= 1024) ? 4 : ((M >= 256) ? 2 : 1);
        if (const char* ce = std::getenv("MUSE_TP4_CHUNKS")) {
            int v = std::atoi(ce);
            if (v >= 1 && v <= 8) n_chunks = v;
        }
        while (n_chunks > 1 && ((M / n_chunks) & 7) != 0) n_chunks /= 2;
        int base_cm = M / n_chunks;
        while (static_cast<size_t>(base_cm / 4) * rb * 2ULL > buf_bytes_ && n_chunks < 16) {
            n_chunks *= 2;
            base_cm = M / n_chunks;
        }
        static const bool use_pipe = []() {
            const char* e = std::getenv("MUSE_TP4_PIPE");
            return !(e && std::atoi(e) == 0);
        }();
        static const bool ar_prof = []() {
            const char* e = std::getenv("MUSE_AR_PROF");
            return e && std::atoi(e) != 0;
        }();

        int offs[16], lens[16], subm[16], s_rs[16], s_ag[16];
        size_t s_bytes[16];
        int roff = 0;
        int actual_chunks = 0;
        for (int c = 0; c < n_chunks; ++c) {
            int cur_m = (c + 1 < n_chunks) ? ((M / n_chunks) & ~7) : (M - roff);
            if (cur_m <= 0) continue;
            offs[actual_chunks]    = roff;
            lens[actual_chunks]    = cur_m;
            subm[actual_chunks]    = cur_m / 4;
            s_bytes[actual_chunks] = static_cast<size_t>(cur_m / 4) * rb;
            s_rs[actual_chunks]    = (next_slot_ + 2 * actual_chunks) & 3;
            s_ag[actual_chunks]    = (next_slot_ + 2 * actual_chunks + 1) & 3;
            roff += cur_m;
            ++actual_chunks;
        }
        next_slot_ = (next_slot_ + 2 * actual_chunks) & 3;
        if (capturing) capture_ring_ops_ += static_cast<uint64_t>(2 * actual_chunks);
        else           ring_expected_seq_ += static_cast<uint64_t>(2 * actual_chunks);

        auto launch_stage = [&](int c) {
            k_stage_rs4_mxfp8_rows<<<3 * subm[c], 256, 0, stream>>>(
                d_o_local + static_cast<size_t>(offs[c]) * hidden,
                d_c0_sx ? (d_c0_sx + offs[c]) : nullptr, d_c0_sw,
                static_cast<uint8_t*>(d_send_[s_rs[c]]),
                static_cast<uint8_t*>(d_tp4_send_ccw_[s_rs[c]]),
                subm[c], hidden, rank_);
        };
        auto launch_unpack = [&](int c) {
            k_unpack_ag4_mxfp8_sandwich_to_fp8<<<lens[c], 256, 0, stream>>>(
                static_cast<const uint8_t*>(d_send_[s_ag[c]]),
                static_cast<const uint8_t*>(d_tp4_recv_[s_ag[c]][0]),
                static_cast<const uint8_t*>(d_tp4_recv_[s_ag[c]][1]),
                static_cast<const uint8_t*>(d_tp4_recv_[s_ag[c]][2]),
                d_x + static_cast<size_t>(offs[c]) * hidden,
                d_post_norm_w, d_next_norm_w,
                (do_fp8 || !d_next_bf16) ? nullptr : (d_next_bf16 + static_cast<size_t>(offs[c]) * hidden),
                static_cast<__nv_fp8_e4m3*>(d_out_x_fp8) + static_cast<size_t>(offs[c]) * hidden,
                d_out_sx + offs[c], subm[c], hidden, post_eps, next_eps, rank_, next_h32, do_fp8);
        };
        auto launch_reduce = [&](int c) {
            const int my_row_off = offs[c] + rank_ * subm[c];
            k_reduce_rs4_repack_mxfp8<<<subm[c], 256, 0, stream>>>(
                d_o_local + static_cast<size_t>(my_row_off) * hidden,
                d_c0_sx ? (d_c0_sx + my_row_off) : nullptr, d_c0_sw,
                static_cast<const uint8_t*>(d_tp4_recv_[s_rs[c]][0]),
                static_cast<const uint8_t*>(d_tp4_recv_[s_rs[c]][1]),
                static_cast<const uint8_t*>(d_tp4_recv_[s_rs[c]][2]),
                static_cast<uint8_t*>(d_send_[s_ag[c]]), subm[c], hidden, rank_);
        };

        if (ar_prof && rank_ == 0 && M >= 2048) {
            static int pcnt = 0;
            if (pcnt < 2) {
                ++pcnt;
                cudaEvent_t ev[6];
                for (int i = 0; i < 6; ++i) cudaEventCreate(&ev[i]);
                float ms_st = 0, ms_rs = 0, ms_rd = 0, ms_ag = 0, ms_un = 0;
                for (int c = 0; c < actual_chunks; ++c) {
                    cudaEventRecord(ev[0], stream); launch_stage(c);
                    cudaEventRecord(ev[1], stream); k_comm_ring_xchg<<<1, 32, 0, stream>>>(static_cast<CommRingCtrl*>(d_ring_ctrl_), static_cast<uint32_t>(s_rs[c]), static_cast<uint32_t>(s_bytes[c]), kRingOpRS4);
                    cudaEventRecord(ev[2], stream); launch_reduce(c);
                    cudaEventRecord(ev[3], stream); k_comm_ring_xchg<<<1, 32, 0, stream>>>(static_cast<CommRingCtrl*>(d_ring_ctrl_), static_cast<uint32_t>(s_ag[c]), static_cast<uint32_t>(s_bytes[c]), kRingOpXchg);
                    cudaEventRecord(ev[4], stream); launch_unpack(c);
                    cudaEventRecord(ev[5], stream); cudaEventSynchronize(ev[5]);
                    float t;
                    cudaEventElapsedTime(&t, ev[0], ev[1]); ms_st += t;
                    cudaEventElapsedTime(&t, ev[1], ev[2]); ms_rs += t;
                    cudaEventElapsedTime(&t, ev[2], ev[3]); ms_rd += t;
                    cudaEventElapsedTime(&t, ev[3], ev[4]); ms_ag += t;
                    cudaEventElapsedTime(&t, ev[4], ev[5]); ms_un += t;
                }
                for (int i = 0; i < 6; ++i) cudaEventDestroy(ev[i]);
                std::printf("  [AR_PROF M=%d chunks=%d] stage=%.2fms RS4=%.2fms reduce=%.2fms AG4=%.2fms unpack=%.2fms | tot=%.2fms (x104=%.0fms)\n",
                            M, actual_chunks, ms_st, ms_rs, ms_rd, ms_ag, ms_un, ms_st+ms_rs+ms_rd+ms_ag+ms_un, (ms_st+ms_rs+ms_rd+ms_ag+ms_un)*104.0f);
                std::fflush(stdout);
                if (do_fp8 && M_pad > M) k_zero_fp8_pad_rows<<<M_pad - M, 256, 0, stream>>>(static_cast<__nv_fp8_e4m3*>(d_out_x_fp8), d_out_sx, M, M_pad, hidden);
                stats_.allreduce_calls++; stats_.allreduce_bytes += static_cast<size_t>(M) * rb;
                return true;
            }
        }

        if (!use_pipe || actual_chunks == 1) {
            for (int c = 0; c < actual_chunks; ++c) {
                launch_stage(c);
                k_comm_ring_xchg<<<1, 32, 0, stream>>>(static_cast<CommRingCtrl*>(d_ring_ctrl_), static_cast<uint32_t>(s_rs[c]), static_cast<uint32_t>(s_bytes[c]), kRingOpRS4);
                launch_reduce(c);
                k_comm_ring_xchg<<<1, 32, 0, stream>>>(static_cast<CommRingCtrl*>(d_ring_ctrl_), static_cast<uint32_t>(s_ag[c]), static_cast<uint32_t>(s_bytes[c]), kRingOpXchg);
                launch_unpack(c);
            }
        } else {
            // ZERO-BUBBLE GPU/NIC PIPE-4 SCHEDULE (100% of reduce(0..N-1), stage(1..N-1), unpack(0..N-2) hidden behind NIC!)
            launch_stage(0);
            k_comm_ring_signal<<<1, 32, 0, stream>>>(
                static_cast<CommRingCtrl*>(d_ring_ctrl_), static_cast<uint32_t>(s_rs[0]), static_cast<uint32_t>(s_bytes[0]), kRingOpRS4);
            launch_stage(1);
            k_comm_ring_wait<<<1, 32, 0, stream>>>(static_cast<CommRingCtrl*>(d_ring_ctrl_));

            for (int c = 0; c + 1 < actual_chunks; ++c) {
                // RS4(c+1) [slot s_rs[c+1]] || unpack(c-1) [s_ag[c-1]] + reduce(c) [s_rs[c] -> s_ag[c]]
                k_comm_ring_signal<<<1, 32, 0, stream>>>(
                    static_cast<CommRingCtrl*>(d_ring_ctrl_), static_cast<uint32_t>(s_rs[c + 1]), static_cast<uint32_t>(s_bytes[c + 1]), kRingOpRS4);
                if (c > 0) launch_unpack(c - 1);
                launch_reduce(c);
                k_comm_ring_wait<<<1, 32, 0, stream>>>(static_cast<CommRingCtrl*>(d_ring_ctrl_));

                // AG4(c) [slot s_ag[c]] || stage(c+2) [s_rs[c+2] == s_rs[c]] OR reduce(last) [s_rs[last] -> s_ag[last]]!
                k_comm_ring_signal<<<1, 32, 0, stream>>>(
                    static_cast<CommRingCtrl*>(d_ring_ctrl_), static_cast<uint32_t>(s_ag[c]), static_cast<uint32_t>(s_bytes[c]), kRingOpXchg);
                if (c + 2 < actual_chunks) {
                    launch_stage(c + 2);
                } else {
                    launch_reduce(actual_chunks - 1);
                }
                k_comm_ring_wait<<<1, 32, 0, stream>>>(static_cast<CommRingCtrl*>(d_ring_ctrl_));
            }
            // Final AG4(last) || unpack(last-1), then unpack(last)!
            const int last = actual_chunks - 1;
            k_comm_ring_signal<<<1, 32, 0, stream>>>(
                static_cast<CommRingCtrl*>(d_ring_ctrl_), static_cast<uint32_t>(s_ag[last]), static_cast<uint32_t>(s_bytes[last]), kRingOpXchg);
            launch_unpack(last - 1);
            k_comm_ring_wait<<<1, 32, 0, stream>>>(static_cast<CommRingCtrl*>(d_ring_ctrl_));
            launch_unpack(last);
        }

        if (do_fp8 && M_pad > M) {
            k_zero_fp8_pad_rows<<<M_pad - M, 256, 0, stream>>>(static_cast<__nv_fp8_e4m3*>(d_out_x_fp8), d_out_sx, M, M_pad, hidden);
        }
        stats_.allreduce_calls++;
        stats_.allreduce_bytes += static_cast<size_t>(M) * rb;
        return true;
    }

    // ------------------------------------------------------------------------
    // Path B: TP=2 TRUE PIPE-4 Coalesced Block-32 UE8M0 MXFP8!
    //         Overlaps BOTH stage(c+1) AND unpack+sandwich(c-1) behind RDMA(c)
    //         + fuses raw c0 * sx * sw (ZERO d_o DRAM)!
    // ------------------------------------------------------------------------
    if (world_size_ == 2 && use_mxfp8) {
        const size_t rb = mxfp8_row_bytes(hidden);
        int n_chunks = (M >= 1024) ? 4 : ((M >= 256) ? 2 : 1);
        int offs[8], lens[8], slots[8];
        int roff = 0;
        for (int c = 0; c < n_chunks; ++c) {
            offs[c]  = roff;
            lens[c]  = (c + 1 < n_chunks) ? (M / n_chunks) : (M - roff);
            slots[c] = (next_slot_ + c) & 3;
            roff    += lens[c];
        }
        next_slot_ = (next_slot_ + n_chunks) & 3;
        if (capturing) capture_ring_ops_ += static_cast<uint64_t>(n_chunks);
        else           ring_expected_seq_ += static_cast<uint64_t>(n_chunks);

        auto launch_stage_tp2 = [&](int c) {
            k_stage_tp2_mxfp8_rows<<<lens[c], 256, 0, stream>>>(
                d_o_local + static_cast<size_t>(offs[c]) * hidden,
                d_c0_sx ? (d_c0_sx + offs[c]) : nullptr, d_c0_sw,
                static_cast<uint8_t*>(d_send_[slots[c]]), lens[c], hidden);
        };
        auto launch_reduce_tp2 = [&](int c) {
            k_reduce_tp2_mxfp8_sandwich_to_fp8<<<lens[c], 256, 0, stream>>>(
                static_cast<const uint8_t*>(d_send_[slots[c]]),
                static_cast<const uint8_t*>(d_recv_[slots[c]]),
                d_x + static_cast<size_t>(offs[c]) * hidden,
                d_post_norm_w, d_next_norm_w,
                (do_fp8 || !d_next_bf16) ? nullptr : (d_next_bf16 + static_cast<size_t>(offs[c]) * hidden),
                static_cast<__nv_fp8_e4m3*>(d_out_x_fp8) + static_cast<size_t>(offs[c]) * hidden,
                d_out_sx + offs[c], lens[c], hidden, post_eps, next_eps, rank_, next_h32, do_fp8);
        };

        launch_stage_tp2(0);
        for (int c = 0; c < n_chunks; ++c) {
            const size_t cbytes = static_cast<size_t>(lens[c]) * rb;
            k_comm_ring_signal<<<1, 32, 0, stream>>>(
                static_cast<CommRingCtrl*>(d_ring_ctrl_), static_cast<uint32_t>(slots[c]), static_cast<uint32_t>(cbytes), kRingOpXchg);
            if (c > 0) launch_reduce_tp2(c - 1);
            if (c + 1 < n_chunks) launch_stage_tp2(c + 1);
            k_comm_ring_wait<<<1, 32, 0, stream>>>(static_cast<CommRingCtrl*>(d_ring_ctrl_));
        }
        launch_reduce_tp2(n_chunks - 1);

        if (do_fp8 && M_pad > M) {
            k_zero_fp8_pad_rows<<<M_pad - M, 256, 0, stream>>>(static_cast<__nv_fp8_e4m3*>(d_out_x_fp8), d_out_sx, M, M_pad, hidden);
        }
        stats_.allreduce_calls++;
        stats_.allreduce_bytes += static_cast<size_t>(M) * rb;
        return true;
    }

    // ------------------------------------------------------------------------
    // Path C: Exact BF16 Chunked Prefill AllReduce + Sandwich -> Row-FP8
    //         (Supports BOTH TP=2 & TP=4, used when MUSE_PREFILL_AR_BF16=1 or small M)
    // ------------------------------------------------------------------------
    const size_t row_b = static_cast<size_t>(hidden) * sizeof(__nv_bfloat16);
    const int max_rows_slot = std::max(1, static_cast<int>(buf_bytes_ / row_b));
    for (int roff = 0; roff < M; roff += max_rows_slot) {
        const int cur_m = std::min(max_rows_slot, M - roff);
        const size_t cbytes = static_cast<size_t>(cur_m) * row_b;
        const int slot = next_slot_ & 3;
        next_slot_ = (next_slot_ + 1) & 3;
        if (capturing) ++capture_ring_ops_;
        else           ++ring_expected_seq_;

        const __nv_bfloat16* src = d_o_local + static_cast<size_t>(roff) * hidden;
        if (d_c0_sx && d_c0_sw) {
            k_stage_bf16_from_c0<<<cur_m, 256, 0, stream>>>(
                src, d_c0_sx + roff, d_c0_sw, static_cast<__nv_bfloat16*>(d_send_[slot]), cur_m, hidden);
        } else if (src != static_cast<const __nv_bfloat16*>(d_send_[slot])) {
            const size_t n_u4 = cbytes >> 4;
            k_copy_u4<<<static_cast<int>((n_u4 + 255) / 256), 256, 0, stream>>>(d_send_[slot], src, n_u4);
        }
        k_comm_ring_xchg<<<1, 32, 0, stream>>>(
            static_cast<CommRingCtrl*>(d_ring_ctrl_), static_cast<uint32_t>(slot), static_cast<uint32_t>(cbytes), kRingOpXchg);
        if (is_roce_tp4()) {
            k_reduce_bf16_sandwich_to_fp8<4><<<cur_m, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(d_send_[slot]),
                static_cast<const __nv_bfloat16*>(d_tp4_recv_[slot][0]),
                static_cast<const __nv_bfloat16*>(d_tp4_recv_[slot][1]),
                static_cast<const __nv_bfloat16*>(d_tp4_recv_[slot][2]),
                d_x + static_cast<size_t>(roff) * hidden,
                d_post_norm_w, d_next_norm_w,
                (do_fp8 || !d_next_bf16) ? nullptr : (d_next_bf16 + static_cast<size_t>(roff) * hidden),
                static_cast<__nv_fp8_e4m3*>(d_out_x_fp8) + static_cast<size_t>(roff) * hidden,
                d_out_sx + roff, cur_m, hidden, post_eps, next_eps, rank_, next_h32, do_fp8);
        } else {
            k_reduce_bf16_sandwich_to_fp8<2><<<cur_m, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(d_send_[slot]),
                static_cast<const __nv_bfloat16*>(d_recv_[slot]), nullptr, nullptr,
                d_x + static_cast<size_t>(roff) * hidden,
                d_post_norm_w, d_next_norm_w,
                (do_fp8 || !d_next_bf16) ? nullptr : (d_next_bf16 + static_cast<size_t>(roff) * hidden),
                static_cast<__nv_fp8_e4m3*>(d_out_x_fp8) + static_cast<size_t>(roff) * hidden,
                d_out_sx + roff, cur_m, hidden, post_eps, next_eps, rank_, next_h32, do_fp8);
        }
    }
    if (do_fp8 && M_pad > M) {
        k_zero_fp8_pad_rows<<<M_pad - M, 256, 0, stream>>>(static_cast<__nv_fp8_e4m3*>(d_out_x_fp8), d_out_sx, M, M_pad, hidden);
    }
    stats_.allreduce_calls++;
    stats_.allreduce_bytes += static_cast<size_t>(M) * row_b;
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

    // 1-Launch Cooperative-Barrier Fused AR + Sandwich + Next Norm + Inline Q8/H32 (M = 1..24, TP=2 & TP=4!)
    if (d_ring_bar_ && M <= 24 && hidden <= 8192 && ((hidden & 7) == 0) && nbytes <= buf_bytes_) {
        const int slot = next_slot_ & 3;
        next_slot_ = (next_slot_ + 1) & 3;
        if (stream_capturing(stream)) ++capture_ring_ops_;
        else                          ++ring_expected_seq_;
        inline_q8 = (d_next_norm_w && d_next_out && d_next_q8 && q8_gs == 64 && ((hidden & 63) == 0));
        if (is_roce_tp4()) {
            k_ring_ar_sandwich_norm_bf16_mcta<4><<<M, 256, 0, stream>>>(
                d_send_[slot], d_o_local, d_tp4_recv_[slot][0], d_tp4_recv_[slot][1], d_tp4_recv_[slot][2],
                d_x, d_post_norm_w, d_next_norm_w, d_next_out,
                inline_q8 ? d_next_q8 : nullptr, inline_q8 ? d_next_dx : nullptr, inline_q8 ? d_next_sx : nullptr,
                M, hidden, post_eps, next_eps, rank_, next_h32,
                static_cast<CommRingCtrl*>(d_ring_ctrl_), d_ring_bar_, static_cast<uint32_t>(slot));
        } else {
            k_ring_ar_sandwich_norm_bf16_mcta<2><<<M, 256, 0, stream>>>(
                d_send_[slot], d_o_local, d_recv_[slot], nullptr, nullptr,
                d_x, d_post_norm_w, d_next_norm_w, d_next_out,
                inline_q8 ? d_next_q8 : nullptr, inline_q8 ? d_next_dx : nullptr, inline_q8 ? d_next_sx : nullptr,
                M, hidden, post_eps, next_eps, rank_, next_h32,
                static_cast<CommRingCtrl*>(d_ring_ctrl_), d_ring_bar_, static_cast<uint32_t>(slot));
        }
        stats_.allreduce_calls++;
        stats_.allreduce_bytes += nbytes;
    } else {
        // Chunked fallback for M > 24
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
