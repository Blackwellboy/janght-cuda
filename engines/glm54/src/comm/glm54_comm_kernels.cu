#define GLM54_WITH_CUDA 1
#include "glm54_comm.h"
#include "glm54_config.h"


#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <algorithm>

namespace glm54::comm {
namespace {

// Exact rank-ordered BF16 AllReduce: rank0 + rank1 in FP32 -> 0-ULP rank-identical!
__global__ void __launch_bounds__(256, 4) k_reduce_bf16_pair_ordered(
    __nv_bfloat16* __restrict__ d_buf,
    const __nv_bfloat16* __restrict__ h_peer,
    size_t count,
    int rank
) {
    const size_t idx = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4ULL;
    if (idx >= count) return;
    if (idx + 4ULL <= count) {
        uint2 a = *reinterpret_cast<const uint2*>(d_buf + idx);
        // L1-bypass coherent load: h_peer is written by ConnectX-7 NIC DMA into pinned UMA RAM!
        uint2 b = __ldcv(reinterpret_cast<const uint2*>(h_peer + idx));
        const uint2 r0 = (rank == 0) ? a : b;
        const uint2 r1 = (rank == 0) ? b : a;
        auto add2 = [](uint32_t u0, uint32_t u1) -> uint32_t {
            float f0a = __uint_as_float(u0 << 16);
            float f0b = __uint_as_float(u0 & 0xffff0000u);
            float f1a = __uint_as_float(u1 << 16);
            float f1b = __uint_as_float(u1 & 0xffff0000u);
            __nv_bfloat162 out = __floats2bfloat162_rn(f0a + f1a, f0b + f1b);
            return *reinterpret_cast<const uint32_t*>(&out);
        };
        uint2 res = make_uint2(add2(r0.x, r1.x), add2(r0.y, r1.y));
        *reinterpret_cast<uint2*>(d_buf + idx) = res;
    } else {
        for (size_t i = idx; i < count; ++i) {
            float a = __bfloat162float(d_buf[i]);
            uint16_t raw_b = __ldcv(reinterpret_cast<const uint16_t*>(h_peer + i));
            float b = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&raw_b));
            d_buf[i] = __float2bfloat16((rank == 0) ? (a + b) : (b + a));
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_reduce_f32_pair_ordered(
    float* __restrict__ d_buf,
    const float* __restrict__ h_peer,
    size_t count,
    int rank
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    float a = d_buf[idx];
    float b = __ldcv(h_peer + idx);
    d_buf[idx] = (rank == 0) ? (a + b) : (b + a);
}

__global__ void __launch_bounds__(256, 4) k_reduce_f32_to_bf16_ordered(
    const float* __restrict__ d_in,
    const float* __restrict__ h_peer,
    __nv_bfloat16* __restrict__ d_out,
    size_t count,
    int rank
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    float a = d_in[idx];
    float b = __ldcv(h_peer + idx);
    d_out[idx] = __float2bfloat16((rank == 0) ? (a + b) : (b + a));
}

// Exact rank-ordered 4-rank BF16 AllReduce: ((r0 + r1) + (r2 + r3)) in FP32 -> 0-ULP rank-identical!
__global__ void __launch_bounds__(256, 4) k_reduce_bf16_quad_ordered(
    __nv_bfloat16* __restrict__ d_buf,
    const __nv_bfloat16* __restrict__ h_cw,
    const __nv_bfloat16* __restrict__ h_ccw,
    const __nv_bfloat16* __restrict__ h_opp,
    size_t count,
    int rank
) {
    const size_t idx = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4ULL;
    if (idx >= count) return;
    if (idx + 4ULL <= count) {
        const uint2 loc = *reinterpret_cast<const uint2*>(d_buf + idx);
        const uint2 cw  = __ldcv(reinterpret_cast<const uint2*>(h_cw  + idx));
        const uint2 ccw = __ldcv(reinterpret_cast<const uint2*>(h_ccw + idx));
        const uint2 opp = __ldcv(reinterpret_cast<const uint2*>(h_opp + idx));
        uint2 r0, r1, r2, r3;
        if (rank == 0)      { r0 = loc; r1 = cw;  r2 = opp; r3 = ccw; }
        else if (rank == 1) { r0 = ccw; r1 = loc; r2 = cw;  r3 = opp; }
        else if (rank == 2) { r0 = opp; r1 = ccw; r2 = loc; r3 = cw;  }
        else                { r0 = cw;  r1 = opp; r2 = ccw; r3 = loc; }
        auto add4 = [](uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3) -> uint32_t {
            float a = (__uint_as_float(u0 << 16) + __uint_as_float(u1 << 16)) +
                      (__uint_as_float(u2 << 16) + __uint_as_float(u3 << 16));
            float b = (__uint_as_float(u0 & 0xffff0000u) + __uint_as_float(u1 & 0xffff0000u)) +
                      (__uint_as_float(u2 & 0xffff0000u) + __uint_as_float(u3 & 0xffff0000u));
            __nv_bfloat162 out = __floats2bfloat162_rn(a, b);
            return *reinterpret_cast<const uint32_t*>(&out);
        };
        *reinterpret_cast<uint2*>(d_buf + idx) = make_uint2(add4(r0.x, r1.x, r2.x, r3.x),
                                                            add4(r0.y, r1.y, r2.y, r3.y));
    } else {
        for (size_t i = idx; i < count; ++i) {
            auto ld1 = [](const __nv_bfloat16* p) {
                uint16_t u = __ldcv(reinterpret_cast<const uint16_t*>(p));
                return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&u));
            };
            float loc = __bfloat162float(d_buf[i]);
            float cw = ld1(h_cw + i), ccw = ld1(h_ccw + i), opp = ld1(h_opp + i);
            float f0, f1, f2, f3;
            if (rank == 0)      { f0 = loc; f1 = cw;  f2 = opp; f3 = ccw; }
            else if (rank == 1) { f0 = ccw; f1 = loc; f2 = cw;  f3 = opp; }
            else if (rank == 2) { f0 = opp; f1 = ccw; f2 = loc; f3 = cw;  }
            else                { f0 = cw;  f1 = opp; f2 = ccw; f3 = loc; }
            d_buf[i] = __float2bfloat16((f0 + f1) + (f2 + f3));
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_reduce_f32_quad_ordered(
    float* __restrict__ d_buf,
    const float* __restrict__ h_cw,
    const float* __restrict__ h_ccw,
    const float* __restrict__ h_opp,
    size_t count,
    int rank
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    float loc = d_buf[idx], cw = __ldcv(h_cw + idx), ccw = __ldcv(h_ccw + idx), opp = __ldcv(h_opp + idx);
    float f0, f1, f2, f3;
    if (rank == 0)      { f0 = loc; f1 = cw;  f2 = opp; f3 = ccw; }
    else if (rank == 1) { f0 = ccw; f1 = loc; f2 = cw;  f3 = opp; }
    else if (rank == 2) { f0 = opp; f1 = ccw; f2 = loc; f3 = cw;  }
    else                { f0 = cw;  f1 = opp; f2 = ccw; f3 = loc; }
    d_buf[idx] = (f0 + f1) + (f2 + f3);
}

__global__ void __launch_bounds__(256, 4) k_reduce_f32_to_bf16_quad_ordered(
    const float* __restrict__ d_in,
    const float* __restrict__ h_cw,
    const float* __restrict__ h_ccw,
    const float* __restrict__ h_opp,
    __nv_bfloat16* __restrict__ d_out,
    size_t count,
    int rank
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    float loc = d_in[idx], cw = __ldcv(h_cw + idx), ccw = __ldcv(h_ccw + idx), opp = __ldcv(h_opp + idx);
    float f0, f1, f2, f3;
    if (rank == 0)      { f0 = loc; f1 = cw;  f2 = opp; f3 = ccw; }
    else if (rank == 1) { f0 = ccw; f1 = loc; f2 = cw;  f3 = opp; }
    else if (rank == 2) { f0 = opp; f1 = ccw; f2 = loc; f3 = cw;  }
    else                { f0 = cw;  f1 = opp; f2 = ccw; f3 = loc; }
    d_out[idx] = __float2bfloat16((f0 + f1) + (f2 + f3));
}

// Single-launch coherent write-through staging for TP=4 Reduce-Scatter & ScatterR0!
__global__ void __launch_bounds__(256, 4) k_stage_rs4_u4(
    void* __restrict__ dst_cw,
    void* __restrict__ dst_ccw,
    const void* __restrict__ src_cw,
    const void* __restrict__ src_ccw,
    const void* __restrict__ src_opp,
    size_t S_u4,
    size_t s0_u4
) {
    const size_t s1_u4 = S_u4 - s0_u4;
    const size_t n_cw  = S_u4 + s0_u4;
    const size_t n_ccw = S_u4 + s1_u4;
    const size_t n_max = (n_cw > n_ccw) ? n_cw : n_ccw;
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_max) return;
    auto st_wt = [](uint4* dp, uint4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                     :: "l"(dp), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
#else
        *dp = v;
#endif
    };
    if (i < n_cw) {
        const uint4 v = (i < S_u4)
            ? reinterpret_cast<const uint4*>(src_cw)[i]
            : reinterpret_cast<const uint4*>(src_opp)[i - S_u4];
        st_wt(reinterpret_cast<uint4*>(dst_cw) + i, v);
    }
    if (i < n_ccw) {
        const uint4 v = (i < S_u4)
            ? reinterpret_cast<const uint4*>(src_ccw)[i]
            : reinterpret_cast<const uint4*>(src_opp)[s0_u4 + (i - S_u4)];
        st_wt(reinterpret_cast<uint4*>(dst_ccw) + i, v);
    }
}

__global__ void __launch_bounds__(256, 4) k_cast_f32_bf16(
    const float* __restrict__ d_in, __nv_bfloat16* __restrict__ d_out, size_t count
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < count) d_out[idx] = __float2bfloat16(d_in[idx]);
}

__global__ void __launch_bounds__(256, 4) k_copy_u4(
    void* __restrict__ dst_ptr,
    const void* __restrict__ src_ptr,
    size_t n_u4
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n_u4) {
        reinterpret_cast<uint4*>(dst_ptr)[i] = reinterpret_cast<const uint4*>(src_ptr)[i];
    }
}

// Coherent 16B load from NIC-DMA-written pinned UMA RAM (bypasses stale GPU L1/L2 lines!).
__global__ void __launch_bounds__(256, 4) k_copy_u4_from_nic(
    void* __restrict__ dst_ptr,
    const void* __restrict__ src_nic_ptr,
    size_t n_u4
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n_u4) {
        const uint4* sp = reinterpret_cast<const uint4*>(src_nic_ptr) + i;
        uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(sp));
#else
        v = *sp;
#endif
        reinterpret_cast<uint4*>(dst_ptr)[i] = v;
    }
}

// Single-launch coherent 16B unpack of all 3 TP=4 RS4 peers (cw, ccw, opp) from NIC DMA recv slots!
__global__ void __launch_bounds__(256, 4) k_copy_3peers_from_nic_u4(
    void* __restrict__ dst_cw,
    void* __restrict__ dst_ccw,
    void* __restrict__ dst_opp,
    const void* __restrict__ nic_cw,
    const void* __restrict__ nic_ccw,
    const void* __restrict__ nic_opp,
    size_t n_u4
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_u4) return;
    auto ld_cv = [](const uint4* sp) -> uint4 {
        uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(sp));
#else
        v = *sp;
#endif
        return v;
    };
    reinterpret_cast<uint4*>(dst_cw)[i]  = ld_cv(reinterpret_cast<const uint4*>(nic_cw)  + i);
    reinterpret_cast<uint4*>(dst_ccw)[i] = ld_cv(reinterpret_cast<const uint4*>(nic_ccw) + i);
    reinterpret_cast<uint4*>(dst_opp)[i] = ld_cv(reinterpret_cast<const uint4*>(nic_opp) + i);
}

// Coherent 16B write-through store to pinned UMA RAM read by ConnectX-7 NIC DMA!
__global__ void __launch_bounds__(256, 4) k_copy_u4_to_nic(
    void* __restrict__ dst_nic_ptr,
    const void* __restrict__ src_ptr,
    size_t n_u4
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n_u4) {
        const uint4 v = reinterpret_cast<const uint4*>(src_ptr)[i];
        uint4* dp = reinterpret_cast<uint4*>(dst_nic_ptr) + i;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                     :: "l"(dp), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
#else
        *dp = v;
#endif
    }
}

static inline void stage_d2h_fast(void* d_dst, void* h_dst, const void* d_src, size_t nbytes, cudaStream_t stream) {
    if (d_dst != nullptr && nbytes >= 65536ULL && (nbytes & 15ULL) == 0ULL &&
        (reinterpret_cast<uintptr_t>(d_dst) & 15ULL) == 0ULL &&
        (reinterpret_cast<uintptr_t>(d_src) & 15ULL) == 0ULL) {
        const size_t n_u4 = nbytes >> 4;
        const int grid = static_cast<int>((n_u4 + 255ULL) / 256ULL);
        k_copy_u4_to_nic<<<grid, 256, 0, stream>>>(d_dst, d_src, n_u4);
    } else if (d_dst != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(d_dst, d_src, nbytes, cudaMemcpyDeviceToDevice, stream));
    } else {
        CUDA_CHECK(cudaMemcpyAsync(h_dst, d_src, nbytes, cudaMemcpyDeviceToHost, stream));
    }
}

static inline void sync_stream_or_event(void* ev_ptr, cudaStream_t stream) {
    if (ev_ptr != nullptr) {
        auto ev = static_cast<cudaEvent_t>(ev_ptr);
        CUDA_CHECK(cudaEventRecord(ev, stream));
        CUDA_CHECK(cudaEventSynchronize(ev));
    } else {
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

// 1-thread CUDA-Graph-Capturable GPU Signal & Wait for Host-Proxy RoCE Ring (DGX Spark TP=2 & TP=4!)
__global__ void __launch_bounds__(32, 1) k_comm_ring_signal(
    CommRingCtrl* __restrict__ ctrl,
    uint32_t slot,
    uint32_t nbytes,
    uint32_t op = 0u
) {
    const uint64_t next = ctrl->dev_seq + 1ULL;
    ctrl->dev_seq    = next;
    ctrl->gpu_slot   = slot;
    ctrl->gpu_nbytes = nbytes;
    ctrl->gpu_op     = op;
    ctrl->gpu_arg    = 0u;
    __threadfence_system();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(&ctrl->gpu_ready_seq), "l"(next) : "memory");
#else
    ctrl->gpu_ready_seq = next;
    __threadfence_system();
#endif
}

// Fused 1-kernel Zero-DMA Copy + Signal + Spin-Wait for Host-Proxy RoCE Ring (DGX Spark TP=2 & TP=4!)
// Eliminates cudaMemcpyAsync DMA-engine handoff + 2 extra kernel launches per AllReduce (80x/step)!
__global__ void __launch_bounds__(1024, 1) k_comm_ring_xchg_u4(
    void* __restrict__ d_send_dst,       // nullable if already staged or recv-only
    const void* __restrict__ d_src,      // nullable if d_send_dst == nullptr
    size_t n_u4,
    CommRingCtrl* __restrict__ ctrl,
    uint32_t slot,
    uint32_t nbytes,
    uint32_t op = 0u,
    uint32_t arg = 0u
) {
    if (d_send_dst != nullptr && d_src != nullptr) {
        uint4* dst4 = reinterpret_cast<uint4*>(d_send_dst);
        const uint4* src4 = reinterpret_cast<const uint4*>(d_src);
        for (size_t i = threadIdx.x; i < n_u4; i += blockDim.x) {
            const uint4 v = src4[i];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                         :: "l"(dst4 + i), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
#else
            dst4[i] = v;
#endif
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint64_t next = ctrl->dev_seq + 1ULL;
        ctrl->dev_seq    = next;
        ctrl->gpu_slot   = slot;
        ctrl->gpu_nbytes = nbytes;
        ctrl->gpu_op     = op;
        ctrl->gpu_arg    = arg;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(&ctrl->gpu_ready_seq), "l"(next) : "memory");
#else
        __threadfence_system();
        ctrl->gpu_ready_seq = next;
        __threadfence_system();
#endif
        uint32_t spins = 0u;
        for (;;) {
            uint64_t done = 0ULL;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(done) : "l"(&ctrl->cpu_done_seq) : "memory");
            if (done >= next) return;
#else
            done = ctrl->cpu_done_seq;
            __threadfence_system();
            if (done >= next) {
                __threadfence_system();
                return;
            }
#endif
            if ((spins & 63u) == 0u) {
                uint32_t flt = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(flt) : "l"(&ctrl->fault) : "memory");
#else
                flt = ctrl->fault;
#endif
                if (flt != 0u) return;
            }
            if (++spins >= 120000000u) {
                atomicOr_system(const_cast<uint32_t*>(&ctrl->fault), 1u);
                __threadfence_system();
                return;
            }
            if (spins > 8192u) __nanosleep(32u);
        }
    }
}

// Wave G6d.3: Non-blocking RoCE Ring Trigger + Wait pair for 2/4-Chunk GPU/NIC Pipelined AllReduce Overlap!
__global__ void __launch_bounds__(32, 1) k_comm_ring_pipe_trigger(
    CommRingCtrl* __restrict__ ctrl,
    uint32_t slot,
    uint32_t nbytes,
    uint32_t op,
    uint32_t arg = 0u
) {
    if (threadIdx.x == 0) {
        const uint64_t next = ctrl->dev_seq + 1ULL;
        ctrl->dev_seq    = next;
        ctrl->gpu_slot   = slot;
        ctrl->gpu_nbytes = nbytes;
        ctrl->gpu_op     = op;
        ctrl->gpu_arg    = arg;
        __threadfence_system();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(&ctrl->gpu_ready_seq), "l"(next) : "memory");
#else
        ctrl->gpu_ready_seq = next;
        __threadfence_system();
#endif
    }
}

__global__ void __launch_bounds__(32, 1) k_comm_ring_pipe_wait(
    CommRingCtrl* __restrict__ ctrl
) {
    if (threadIdx.x == 0) {
        const uint64_t target = ctrl->dev_seq;
        uint32_t spins = 0u;
        for (;;) {
            uint64_t done = 0ULL;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(done) : "l"(&ctrl->cpu_done_seq) : "memory");
#else
            done = ctrl->cpu_done_seq;
            __threadfence_system();
#endif
            if (done >= target) {
                __threadfence_system();
                return;
            }
            if ((spins & 63u) == 0u) {
                uint32_t flt = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(flt) : "l"(&ctrl->fault) : "memory");
#else
                flt = ctrl->fault;
#endif
                if (flt != 0u) return;
            }
            if (++spins >= 120000000u) {
                atomicOr_system(const_cast<uint32_t*>(&ctrl->fault), 1u);
                __threadfence_system();
                return;
            }
            if (spins > 8192u) __nanosleep(32u);
        }
    }
}

// Wave G2.8+G6c.4+G6c.5 Extreme M=1 Fusion: 1-Kernel TP=4 AllReduce(d_branch[6144]) + Residual(d_h += branch) + RMSNorm(d_h, d_norm_w) -> d_norm_out (+ optional d_norm_fp16)!
template <bool EXTRA_FENCE>
__global__ void __launch_bounds__(256, 1) k_comm_ring_ar4_add_rmsnorm_m1(
    void* __restrict__ d_send_dst,
    __nv_bfloat16* __restrict__ d_h,
    const __nv_bfloat16* __restrict__ d_branch,
    const void* __restrict__ d_recv_cw,
    const void* __restrict__ d_recv_ccw,
    const void* __restrict__ d_recv_opp,
    const __nv_bfloat16* __restrict__ d_norm_w,
    __nv_bfloat16* __restrict__ d_norm_out,
    __half* __restrict__ d_norm_fp16,
    float eps,
    int rank,
    CommRingCtrl* __restrict__ ctrl,
    uint32_t slot
) {
    // kHiddenSize = 6144 BF16 = 768 uint4 = 256 threads x 3 uint4/thread!
    uint4* sd = reinterpret_cast<uint4*>(d_send_dst);
    const uint4* br4 = reinterpret_cast<const uint4*>(d_branch);
    uint4 loc[3];
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = threadIdx.x + j * 256;
        loc[j] = br4[i];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                     :: "l"(sd + i), "r"(loc[j].x), "r"(loc[j].y), "r"(loc[j].z), "r"(loc[j].w));
#else
        sd[i] = loc[j];
#endif
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint64_t next = ctrl->dev_seq + 1ULL;
        ctrl->dev_seq    = next;
        ctrl->gpu_slot   = slot;
        ctrl->gpu_nbytes = static_cast<uint32_t>(kHiddenSize * sizeof(__nv_bfloat16));
        ctrl->gpu_op     = kRingOpXchg;
        ctrl->gpu_arg    = 0u;
        if constexpr (EXTRA_FENCE) __threadfence_system();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(&ctrl->gpu_ready_seq), "l"(next) : "memory");
#else
        ctrl->gpu_ready_seq = next;
        __threadfence_system();
#endif
        uint32_t spins = 0u;
        for (;;) {
            uint64_t done = 0ULL;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(done) : "l"(&ctrl->cpu_done_seq) : "memory");
#else
            done = ctrl->cpu_done_seq;
            __threadfence_system();
#endif
            if (done >= next) {
                if constexpr (EXTRA_FENCE) __threadfence_system();
                break;
            }
            if ((spins & 63u) == 0u) {
                uint32_t flt = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(flt) : "l"(&ctrl->fault) : "memory");
#else
                flt = ctrl->fault;
#endif
                if (flt != 0u) break;
            }
            if (++spins >= 120000000u) {
                atomicOr_system(const_cast<uint32_t*>(&ctrl->fault), 1u);
                __threadfence_system();
                break;
            }
            if (spins > 8192u) __nanosleep(32u);
        }
    }
    __syncthreads();

    const uint4* rcw  = reinterpret_cast<const uint4*>(d_recv_cw);
    const uint4* rccw = reinterpret_cast<const uint4*>(d_recv_ccw);
    const uint4* ropp = reinterpret_cast<const uint4*>(d_recv_opp);
    uint4* h4 = reinterpret_cast<uint4*>(d_h);

    auto ld_cv = [](const uint4* p) -> uint4 {
        uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#else
        v = *p;
#endif
        return v;
    };
    auto add4_u32 = [](uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3) -> uint32_t {
        float a = (__uint_as_float(u0 << 16) + __uint_as_float(u1 << 16)) +
                  (__uint_as_float(u2 << 16) + __uint_as_float(u3 << 16));
        float b = (__uint_as_float(u0 & 0xffff0000u) + __uint_as_float(u1 & 0xffff0000u)) +
                  (__uint_as_float(u2 & 0xffff0000u) + __uint_as_float(u3 & 0xffff0000u));
        __nv_bfloat162 out = __floats2bfloat162_rn(a, b);
        return *reinterpret_cast<const uint32_t*>(&out);
    };
    auto add2_res = [](uint32_t hu, uint32_t bu, float& sq_acc) -> uint32_t {
        float ha = __uint_as_float(hu << 16), hb = __uint_as_float(hu & 0xffff0000u);
        float ba = __uint_as_float(bu << 16), bb = __uint_as_float(bu & 0xffff0000u);
        __nv_bfloat162 s = __floats2bfloat162_rn(ha + ba, hb + bb);
        float2 sf = __bfloat1622float2(s);
        sq_acc = fmaf(sf.x, sf.x, fmaf(sf.y, sf.y, sq_acc));
        return *reinterpret_cast<const uint32_t*>(&s);
    };

    uint4 h_new[3];
    float sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = threadIdx.x + j * 256;
        const uint4 cw  = ld_cv(rcw  + i);
        const uint4 ccw = ld_cv(rccw + i);
        const uint4 opp = ld_cv(ropp + i);
        uint4 r0, r1, r2, r3;
        if (rank == 0)      { r0 = loc[j]; r1 = cw;     r2 = opp;    r3 = ccw;    }
        else if (rank == 1) { r0 = ccw;    r1 = loc[j]; r2 = cw;     r3 = opp;    }
        else if (rank == 2) { r0 = opp;    r1 = ccw;    r2 = loc[j]; r3 = cw;     }
        else                { r0 = cw;     r1 = opp;    r2 = ccw;    r3 = loc[j]; }
        uint4 br;
        br.x = add4_u32(r0.x, r1.x, r2.x, r3.x);
        br.y = add4_u32(r0.y, r1.y, r2.y, r3.y);
        br.z = add4_u32(r0.z, r1.z, r2.z, r3.z);
        br.w = add4_u32(r0.w, r1.w, r2.w, r3.w);

        const uint4 ho = h4[i];
        h_new[j].x = add2_res(ho.x, br.x, sq);
        h_new[j].y = add2_res(ho.y, br.y, sq);
        h_new[j].z = add2_res(ho.z, br.z, sq);
        h_new[j].w = add2_res(ho.w, br.w, sq);
        h4[i] = h_new[j];
    }

    if (d_norm_out == nullptr) return;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    __shared__ float sw[8];
    if ((threadIdx.x & 31) == 0) sw[threadIdx.x >> 5] = sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += sw[w];
        sw[0] = rsqrtf(tot / static_cast<float>(kHiddenSize) + eps);
    }
    __syncthreads();
    const float inv = sw[0];
    const uint4* w4 = reinterpret_cast<const uint4*>(d_norm_w);
    uint4* out4 = reinterpret_cast<uint4*>(d_norm_out);
    uint4* outh4 = reinterpret_cast<uint4*>(d_norm_fp16);

    auto norm2_u32 = [&](uint32_t hu, uint32_t wu, uint32_t& h2_out) -> uint32_t {
        float rx = __bfloat162float(__float2bfloat16(__uint_as_float(hu << 16) * inv));
        float ry = __bfloat162float(__float2bfloat16(__uint_as_float(hu & 0xffff0000u) * inv));
        float wx = __uint_as_float(wu << 16);
        float wy = __uint_as_float(wu & 0xffff0000u);
        __nv_bfloat162 r = __floats2bfloat162_rn(rx * wx, ry * wy);
        if (outh4 != nullptr) {
            float2 rf = __bfloat1622float2(r);
            __half2 h2 = __floats2half2_rn(rf.x, rf.y);
            h2_out = *reinterpret_cast<const uint32_t*>(&h2);
        }
        return *reinterpret_cast<const uint32_t*>(&r);
    };

    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = threadIdx.x + j * 256;
        const uint4 wv = __ldg(w4 + i);
        uint4 ov, hv;
        ov.x = norm2_u32(h_new[j].x, wv.x, hv.x);
        ov.y = norm2_u32(h_new[j].y, wv.y, hv.y);
        ov.z = norm2_u32(h_new[j].z, wv.z, hv.z);
        ov.w = norm2_u32(h_new[j].w, wv.w, hv.w);
        out4[i] = ov;
        if (outh4 != nullptr) outh4[i] = hv;
    }
}

// Wave G6c.5: 1-Launch Multi-CTA Cooperative-Barrier TP=4 AllReduce + Residual + RMSNorm (+ FP16 mirror) for M in 2..24!
// Replaces 3 separate kernel launches (stage + ring_xchg + reduce) with 1 single launch across M <= 24 <= 48 SMs!
// Exact 0-ULP bit-identical FP32 math to M=1!
__global__ void __launch_bounds__(256, 2) k_comm_ring_ar4_add_rmsnorm_mcta(
    void* __restrict__ d_send_dst,
    __nv_bfloat16* __restrict__ d_h,
    const __nv_bfloat16* __restrict__ d_branch,
    const void* __restrict__ d_recv_cw,
    const void* __restrict__ d_recv_ccw,
    const void* __restrict__ d_recv_opp,
    const __nv_bfloat16* __restrict__ d_norm_w,
    __nv_bfloat16* __restrict__ d_norm_out,
    __half* __restrict__ d_norm_fp16,
    int M,
    float eps,
    int rank,
    CommRingCtrl* __restrict__ ctrl,
    uint32_t* __restrict__ d_bar,
    uint32_t slot
) {
    const int m = blockIdx.x;
    constexpr int kH8 = kHiddenSize >> 3; // 768 uint4 = 256 threads x 3!
    const size_t off8 = static_cast<size_t>(m) * kH8;
    uint4* sd4        = reinterpret_cast<uint4*>(d_send_dst) + off8;
    const uint4* br4  = reinterpret_cast<const uint4*>(d_branch) + off8;

    uint4 loc[3];
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = threadIdx.x + j * 256;
        loc[j] = br4[i];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                     :: "l"(sd4 + i), "r"(loc[j].x), "r"(loc[j].y), "r"(loc[j].z), "r"(loc[j].w));
#else
        sd4[i] = loc[j];
#endif
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        uint32_t cur_gen = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(cur_gen) : "l"(d_bar + 1) : "memory");
#else
        cur_gen = d_bar[1];
#endif
        const uint32_t target_gen = cur_gen + 1u;
        __threadfence_system();
        const uint32_t prev = atomicAdd(d_bar, 1u);
        if (prev == static_cast<uint32_t>(M - 1)) {
            d_bar[0] = 0u;
            const uint64_t next = ctrl->dev_seq + 1ULL;
            ctrl->dev_seq    = next;
            ctrl->gpu_slot   = slot;
            ctrl->gpu_nbytes = static_cast<uint32_t>(static_cast<size_t>(M) * kHiddenSize * sizeof(__nv_bfloat16));
            ctrl->gpu_op     = kRingOpXchg;
            ctrl->gpu_arg    = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(&ctrl->gpu_ready_seq), "l"(next) : "memory");
#else
            __threadfence_system();
            ctrl->gpu_ready_seq = next;
            __threadfence_system();
#endif
            uint32_t spins = 0u;
            for (;;) {
                uint64_t done = 0ULL;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(done) : "l"(&ctrl->cpu_done_seq) : "memory");
#else
                done = ctrl->cpu_done_seq;
                __threadfence_system();
#endif
                if (done >= next) break;
                if ((spins & 63u) == 0u) {
                    uint32_t flt = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(flt) : "l"(&ctrl->fault) : "memory");
#else
                    flt = ctrl->fault;
#endif
                    if (flt != 0u) break;
                }
                if (++spins >= 120000000u) {
                    atomicOr_system(const_cast<uint32_t*>(&ctrl->fault), 1u);
                    __threadfence_system();
                    break;
                }
                if (spins > 8192u) __nanosleep(32u);
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(d_bar + 1), "r"(target_gen) : "memory");
#else
            __threadfence();
            d_bar[1] = target_gen;
#endif
        } else {
            uint32_t spins = 0u;
            for (;;) {
                uint32_t g = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(g) : "l"(d_bar + 1) : "memory");
#else
                g = d_bar[1];
#endif
                if (static_cast<int32_t>(g - target_gen) >= 0) break;
                if (++spins > 8192u) __nanosleep(32u);
            }
        }
    }
    __syncthreads();

    const uint4* rcw  = reinterpret_cast<const uint4*>(d_recv_cw)  + off8;
    const uint4* rccw = reinterpret_cast<const uint4*>(d_recv_ccw) + off8;
    const uint4* ropp = reinterpret_cast<const uint4*>(d_recv_opp) + off8;
    uint4* h4         = reinterpret_cast<uint4*>(d_h)              + off8;

    auto ld_cv = [](const uint4* p) -> uint4 {
        uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#else
        v = *p;
#endif
        return v;
    };
    auto add4_u32 = [](uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3) -> uint32_t {
        float a = (__uint_as_float(u0 << 16) + __uint_as_float(u1 << 16)) +
                  (__uint_as_float(u2 << 16) + __uint_as_float(u3 << 16));
        float b = (__uint_as_float(u0 & 0xffff0000u) + __uint_as_float(u1 & 0xffff0000u)) +
                  (__uint_as_float(u2 & 0xffff0000u) + __uint_as_float(u3 & 0xffff0000u));
        __nv_bfloat162 out = __floats2bfloat162_rn(a, b);
        return *reinterpret_cast<const uint32_t*>(&out);
    };
    auto add2_res = [](uint32_t hu, uint32_t bu, float& sq_acc) -> uint32_t {
        float ha = __uint_as_float(hu << 16), hb = __uint_as_float(hu & 0xffff0000u);
        float ba = __uint_as_float(bu << 16), bb = __uint_as_float(bu & 0xffff0000u);
        __nv_bfloat162 s = __floats2bfloat162_rn(ha + ba, hb + bb);
        float2 sf = __bfloat1622float2(s);
        sq_acc = fmaf(sf.x, sf.x, fmaf(sf.y, sf.y, sq_acc));
        return *reinterpret_cast<const uint32_t*>(&s);
    };

    uint4 h_new[3];
    float sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = threadIdx.x + j * 256;
        const uint4 cw  = ld_cv(rcw  + i);
        const uint4 ccw = ld_cv(rccw + i);
        const uint4 opp = ld_cv(ropp + i);
        uint4 r0, r1, r2, r3;
        if (rank == 0)      { r0 = loc[j]; r1 = cw;     r2 = opp;    r3 = ccw;    }
        else if (rank == 1) { r0 = ccw;    r1 = loc[j]; r2 = cw;     r3 = opp;    }
        else if (rank == 2) { r0 = opp;    r1 = ccw;    r2 = loc[j]; r3 = cw;     }
        else                { r0 = cw;     r1 = opp;    r2 = ccw;    r3 = loc[j]; }
        uint4 br;
        br.x = add4_u32(r0.x, r1.x, r2.x, r3.x);
        br.y = add4_u32(r0.y, r1.y, r2.y, r3.y);
        br.z = add4_u32(r0.z, r1.z, r2.z, r3.z);
        br.w = add4_u32(r0.w, r1.w, r2.w, r3.w);
        const uint4 ho = h4[i];
        h_new[j].x = add2_res(ho.x, br.x, sq);
        h_new[j].y = add2_res(ho.y, br.y, sq);
        h_new[j].z = add2_res(ho.z, br.z, sq);
        h_new[j].w = add2_res(ho.w, br.w, sq);
        h4[i] = h_new[j];
    }

    if (d_norm_out == nullptr) return;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    __shared__ float sw[8];
    if ((threadIdx.x & 31) == 0) sw[threadIdx.x >> 5] = sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += sw[w];
        sw[0] = rsqrtf(tot / static_cast<float>(kHiddenSize) + eps);
    }
    __syncthreads();
    const float inv = sw[0];
    const uint4* w4 = reinterpret_cast<const uint4*>(d_norm_w);
    uint4* out4     = reinterpret_cast<uint4*>(d_norm_out) + off8;
    uint4* outh4    = d_norm_fp16 ? (reinterpret_cast<uint4*>(d_norm_fp16) + off8) : nullptr;
    auto norm2_u32 = [&](uint32_t hu, uint32_t wu, uint32_t& h2_out) -> uint32_t {
        float rx = __bfloat162float(__float2bfloat16(__uint_as_float(hu << 16) * inv));
        float ry = __bfloat162float(__float2bfloat16(__uint_as_float(hu & 0xffff0000u) * inv));
        __nv_bfloat162 r = __floats2bfloat162_rn(rx * __uint_as_float(wu << 16), ry * __uint_as_float(wu & 0xffff0000u));
        if (outh4 != nullptr) {
            float2 rf = __bfloat1622float2(r);
            __half2 h2 = __floats2half2_rn(rf.x, rf.y);
            h2_out = *reinterpret_cast<const uint32_t*>(&h2);
        }
        return *reinterpret_cast<const uint32_t*>(&r);
    };
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = threadIdx.x + j * 256;
        const uint4 wv = __ldg(w4 + i);
        uint4 ov, h2v;
        ov.x = norm2_u32(h_new[j].x, wv.x, h2v.x);
        ov.y = norm2_u32(h_new[j].y, wv.y, h2v.y);
        ov.z = norm2_u32(h_new[j].z, wv.z, h2v.z);
        ov.w = norm2_u32(h_new[j].w, wv.w, h2v.w);
        out4[i] = ov;
        if (outh4 != nullptr) outh4[i] = h2v;
    }
}

// Wave G6c.5: 1-Launch Multi-CTA Cooperative-Barrier TP=4 QKV AllGather + Norm + MRoPE + KV Store (M in 2..24)!
__global__ void __launch_bounds__(256, 2) k_comm_ring_ag4_qkv_nr_mcta(
    void* __restrict__ d_send_dst,
    const __nv_bfloat16* __restrict__ d_qkv_shard,
    const void* __restrict__ d_recv_cw,
    const void* __restrict__ d_recv_ccw,
    const void* __restrict__ d_recv_opp,
    const __nv_bfloat16* __restrict__ q_nw,
    const __nv_bfloat16* __restrict__ kv_nw,
    __nv_bfloat16* __restrict__ q_resid,
    __half* __restrict__ q_resid_fp16,
    __nv_bfloat16* __restrict__ kv_cache,
    const int32_t* __restrict__ pos_1d,
    const int32_t* __restrict__ kv_slot_ptr,
    int M,
    bool is_ring_swa,
    int rank,
    int dcp_rank,
    int dcp_world,
    CommRingCtrl* __restrict__ ctrl,
    uint32_t* __restrict__ d_bar,
    uint32_t slot
) {
    constexpr int kShardU4 = 656 / 8; // 82
    __shared__ uint4 s_qkv_u4[4 * kShardU4]; // 5,248 B
    __shared__ float sw[8];

    const int m   = blockIdx.x;
    const int tid = threadIdx.x;
    const size_t base = static_cast<size_t>(m) * kShardU4;
    if (tid < kShardU4) {
        const uint4 v = reinterpret_cast<const uint4*>(d_qkv_shard)[base + tid];
        uint4* sd = reinterpret_cast<uint4*>(d_send_dst) + base;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                     :: "l"(sd + tid), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
#else
        sd[tid] = v;
#endif
        s_qkv_u4[rank * kShardU4 + tid] = v;
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t cur_gen = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(cur_gen) : "l"(d_bar + 1) : "memory");
#else
        cur_gen = d_bar[1];
#endif
        const uint32_t target_gen = cur_gen + 1u;
        __threadfence_system();
        const uint32_t prev = atomicAdd(d_bar, 1u);
        if (prev == static_cast<uint32_t>(M - 1)) {
            d_bar[0] = 0u;
            const uint64_t next = ctrl->dev_seq + 1ULL;
            ctrl->dev_seq    = next;
            ctrl->gpu_slot   = slot;
            ctrl->gpu_nbytes = static_cast<uint32_t>(static_cast<size_t>(M) * kShardU4 * 16ULL);
            ctrl->gpu_op     = kRingOpXchg;
            ctrl->gpu_arg    = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(&ctrl->gpu_ready_seq), "l"(next) : "memory");
#else
            __threadfence_system();
            ctrl->gpu_ready_seq = next;
            __threadfence_system();
#endif
            uint32_t spins = 0u;
            for (;;) {
                uint64_t done = 0ULL;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(done) : "l"(&ctrl->cpu_done_seq) : "memory");
#else
                done = ctrl->cpu_done_seq;
                __threadfence_system();
#endif
                if (done >= next) break;
                if ((spins & 63u) == 0u) {
                    uint32_t flt = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(flt) : "l"(&ctrl->fault) : "memory");
#else
                    flt = ctrl->fault;
#endif
                    if (flt != 0u) break;
                }
                if (++spins >= 120000000u) {
                    atomicOr_system(const_cast<uint32_t*>(&ctrl->fault), 1u);
                    __threadfence_system();
                    break;
                }
                if (spins > 8192u) __nanosleep(32u);
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(d_bar + 1), "r"(target_gen) : "memory");
#else
            __threadfence();
            d_bar[1] = target_gen;
#endif
        } else {
            uint32_t spins = 0u;
            for (;;) {
                uint32_t g = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(g) : "l"(d_bar + 1) : "memory");
#else
                g = d_bar[1];
#endif
                if (static_cast<int32_t>(g - target_gen) >= 0) break;
                if (++spins > 8192u) __nanosleep(32u);
            }
        }
    }
    __syncthreads();

    if (tid < kShardU4) {
        auto ld_cv = [](const uint4* p) -> uint4 {
            uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#else
            v = *p;
#endif
            return v;
        };
        s_qkv_u4[((rank + 1) & 3) * kShardU4 + tid] = ld_cv(reinterpret_cast<const uint4*>(d_recv_cw)  + base + tid);
        s_qkv_u4[((rank + 3) & 3) * kShardU4 + tid] = ld_cv(reinterpret_cast<const uint4*>(d_recv_ccw) + base + tid);
        s_qkv_u4[((rank + 2) & 3) * kShardU4 + tid] = ld_cv(reinterpret_cast<const uint4*>(d_recv_opp) + base + tid);
    }
    __syncthreads();

    const __nv_bfloat16* row = reinterpret_cast<const __nv_bfloat16*>(s_qkv_u4);
    const int32_t p1d  = pos_1d[m];
    const int32_t psl  = kv_slot_ptr ? kv_slot_ptr[m] : p1d;
    const bool write_kv = (dcp_world <= 1) || ((psl & (dcp_world - 1)) == dcp_rank);
    const int kv_slot = (dcp_world == 4)
        ? (is_ring_swa ? ((psl >> 2) & ((kLoopSwaCap >> 2) - 1)) : (psl >> 2))
        : (is_ring_swa ? (psl & (kLoopSwaCap - 1)) : psl);
    __nv_bfloat16* kv_dst = kv_cache + static_cast<size_t>(kv_slot) * kKvCompDim;

    {
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(row);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(q_nw);
        __nv_bfloat162* y2       = reinterpret_cast<__nv_bfloat162*>(q_resid + static_cast<size_t>(m) * kQLoraRank);
        float sq = 0.0f;
        #pragma unroll
        for (int i = tid; i < kQLoraRank / 2; i += 256) {
            float2 f = __bfloat1622float2(x2[i]);
            sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
        if ((tid & 31) == 0) sw[tid >> 5] = sq;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += sw[w];
            sw[0] = rsqrtf(tot / static_cast<float>(kQLoraRank) + kRmsNormEps);
        }
        __syncthreads();
        const float inv = sw[0];
        __half2* yh2 = q_resid_fp16 ? reinterpret_cast<__half2*>(q_resid_fp16 + static_cast<size_t>(m) * kQLoraRank) : nullptr;
        #pragma unroll
        for (int i = tid; i < kQLoraRank / 2; i += 256) {
            float2 xf = __bfloat1622float2(x2[i]);
            float2 wf = __bfloat1622float2(__ldg(w2 + i));
            float rx = __bfloat162float(__float2bfloat16(xf.x * inv));
            float ry = __bfloat162float(__float2bfloat16(xf.y * inv));
            __nv_bfloat162 r = __floats2bfloat162_rn(rx * wf.x, ry * wf.y);
            y2[i] = r;
            if (yh2 != nullptr) {
                float2 rf = __bfloat1622float2(r);
                yh2[i] = __floats2half2_rn(rf.x, rf.y);
            }
        }
    }
    if (!write_kv) return;
    __syncthreads();

    {
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(row + kQLoraRank);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(kv_nw);
        __nv_bfloat162* y2       = reinterpret_cast<__nv_bfloat162*>(kv_dst);
        float2 xf = __bfloat1622float2(x2[tid]);
        float sq = fmaf(xf.x, xf.x, xf.y * xf.y);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
        if ((tid & 31) == 0) sw[tid >> 5] = sq;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += sw[w];
            sw[0] = rsqrtf(tot / static_cast<float>(kKvLoraRank) + kRmsNormEps);
        }
        __syncthreads();
        const float inv = sw[0];
        float2 wf = __bfloat1622float2(__ldg(w2 + tid));
        float rx = __bfloat162float(__float2bfloat16(xf.x * inv));
        float ry = __bfloat162float(__float2bfloat16(xf.y * inv));
        y2[tid] = __floats2bfloat162_rn(rx * wf.x, ry * wf.y);
    }

    if (tid < 32) {
        const __nv_bfloat16* kr = row + kQLoraRank + kKvLoraRank;
        float k_even = __bfloat162float(kr[2 * tid]);
        float k_odd  = __bfloat162float(kr[2 * tid + 1]);
        float inv_f  = powf(kRopeTheta, -static_cast<float>(2 * tid) / static_cast<float>(kQkRopeHeadDim));
        float ang    = static_cast<float>(p1d) * inv_f;
        float c      = __bfloat162float(__float2bfloat16(cosf(ang)));
        float s      = __bfloat162float(__float2bfloat16(sinf(ang)));
        kv_dst[kKvLoraRank + tid]      = __float2bfloat16(k_even * c - k_odd * s);
        kv_dst[kKvLoraRank + 32 + tid] = __float2bfloat16(k_odd  * c + k_even * s);
    }
}

// Wave G6c.3: Multi-CTA MXFP8 Wire-Compressed Small-M AllReduce + Residual + RMSNorm (M in 1..24!)
// 1 CTA/row x 192 threads (1 thread = 1 full 32-elem MXFP8 block = 6,336 B/row -> 1.94x fewer wire bytes!)
// Uses the EXACT bit-for-bit same MXFP8-G32 math as k_comm_ring_ar4_add_rmsnorm_m1_mxfp8 -> 0-ULP M=1 vs M=2..24!
__global__ void __launch_bounds__(192, 4) k_comm_stage_mxfp8_rows_wt(
    void* __restrict__ d_send_dst,
    const __nv_bfloat16* __restrict__ d_src)
{
    constexpr int kNG = kHiddenSize / 32; // 192 -> 6,144B FP8 + 192B UE8M0 = 6,336 B/row (64B-aligned!)
    constexpr size_t kRowBytes = static_cast<size_t>(kHiddenSize + kNG);
    const int m   = blockIdx.x;
    const int tid = threadIdx.x; // 0..191

    const uint4* br4 = reinterpret_cast<const uint4*>(d_src + static_cast<size_t>(m) * kHiddenSize) + tid * 4;
    float loc[32];
    float amax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint4 v = br4[k];
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float a = __uint_as_float(w[j] << 16);
            const float b = __uint_as_float(w[j] & 0xFFFF0000u);
            loc[k * 8 + j * 2 + 0] = a;
            loc[k * 8 + j * 2 + 1] = b;
            amax = fmaxf(amax, fmaxf(fabsf(a), fabsf(b)));
        }
    }
    uint8_t sc_u8 = 1u;
    {
        const float sv = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
        const uint32_t bits = __float_as_uint(sv);
        const int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127;
        const int mant = static_cast<int>(bits & ((1u << 23) - 1u));
        const int biased = exp + (mant != 0 ? 1 : 0) + 127;
        sc_u8 = static_cast<uint8_t>(max(1, min(254, biased)));
    }
    const float inv_sc = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
    auto pack2 = [](float lo, float hi) -> uint32_t {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        uint32_t r;
        asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %2, %1; cvt.u32.u16 %0, t;}" : "=r"(r) : "f"(lo), "f"(hi));
        return r;
#else
        __nv_fp8x2_e4m3 p(make_float2(fminf(fmaxf(lo, -448.0f), 448.0f), fminf(fmaxf(hi, -448.0f), 448.0f)));
        return static_cast<uint32_t>(p.__x);
#endif
    };
    uint4 pk0, pk1;
    pk0.x = pack2(loc[ 0]*inv_sc, loc[ 1]*inv_sc) | (pack2(loc[ 2]*inv_sc, loc[ 3]*inv_sc) << 16);
    pk0.y = pack2(loc[ 4]*inv_sc, loc[ 5]*inv_sc) | (pack2(loc[ 6]*inv_sc, loc[ 7]*inv_sc) << 16);
    pk0.z = pack2(loc[ 8]*inv_sc, loc[ 9]*inv_sc) | (pack2(loc[10]*inv_sc, loc[11]*inv_sc) << 16);
    pk0.w = pack2(loc[12]*inv_sc, loc[13]*inv_sc) | (pack2(loc[14]*inv_sc, loc[15]*inv_sc) << 16);
    pk1.x = pack2(loc[16]*inv_sc, loc[17]*inv_sc) | (pack2(loc[18]*inv_sc, loc[19]*inv_sc) << 16);
    pk1.y = pack2(loc[20]*inv_sc, loc[21]*inv_sc) | (pack2(loc[22]*inv_sc, loc[23]*inv_sc) << 16);
    pk1.z = pack2(loc[24]*inv_sc, loc[25]*inv_sc) | (pack2(loc[26]*inv_sc, loc[27]*inv_sc) << 16);
    pk1.w = pack2(loc[28]*inv_sc, loc[29]*inv_sc) | (pack2(loc[30]*inv_sc, loc[31]*inv_sc) << 16);

    uint8_t* sd = static_cast<uint8_t*>(d_send_dst) + static_cast<size_t>(m) * kRowBytes;
    uint4* sd4  = reinterpret_cast<uint4*>(sd);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(sd4 + tid*2 + 0), "r"(pk0.x), "r"(pk0.y), "r"(pk0.z), "r"(pk0.w));
    asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(sd4 + tid*2 + 1), "r"(pk1.x), "r"(pk1.y), "r"(pk1.z), "r"(pk1.w));
    asm volatile("st.global.wt.u8 [%0], %1;" :: "l"(sd + kHiddenSize + tid), "r"(static_cast<uint32_t>(sc_u8)));
#else
    sd4[tid*2 + 0] = pk0; sd4[tid*2 + 1] = pk1; sd[kHiddenSize + tid] = sc_u8;
#endif
}

template <bool WITH_RES_NORM>
__global__ void __launch_bounds__(192, 4) k_comm_reduce_mxfp8_rows(
    __nv_bfloat16* __restrict__ d_h_or_buf,
    const void* __restrict__ d_send_loc,
    const void* __restrict__ d_recv_cw,
    const void* __restrict__ d_recv_ccw,
    const void* __restrict__ d_recv_opp,
    const __nv_bfloat16* __restrict__ d_norm_w,
    __nv_bfloat16* __restrict__ d_norm_out,
    float eps,
    int rank)
{
    constexpr int kNG = kHiddenSize / 32;
    constexpr size_t kRowBytes = static_cast<size_t>(kHiddenSize + kNG);
    const int m   = blockIdx.x;
    const int tid = threadIdx.x; // 0..191

    auto ld_cv_u4 = [](const void* p) -> uint4 {
        uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#else
        v = *reinterpret_cast<const uint4*>(p);
#endif
        return v;
    };
    auto ld_cv_u8 = [](const uint8_t* p) -> uint8_t {
        uint32_t v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("ld.global.cv.u8 %0, [%1];" : "=r"(v) : "l"(p));
#else
        v = *p;
#endif
        return static_cast<uint8_t>(v);
    };
    auto u8_to_sc = [](uint8_t s) -> float {
        return (s == 255u) ? 0.0f : ((s == 0u) ? __uint_as_float(0x00400000u) : __uint_as_float(static_cast<uint32_t>(s) << 23));
    };
    auto e4m3x2_f2 = [](uint32_t u16) -> float2 {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        uint32_t h2;
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(static_cast<uint16_t>(u16)));
        return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
        __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(u16), __NV_E4M3);
        return __half22float2(__half2(hr));
#endif
    };

    const size_t roff = static_cast<size_t>(m) * kRowBytes;
    const uint8_t* rloc = static_cast<const uint8_t*>(d_send_loc) + roff;
    const uint8_t* rcw  = static_cast<const uint8_t*>(d_recv_cw)  + roff;
    const uint8_t* rccw = static_cast<const uint8_t*>(d_recv_ccw) + roff;
    const uint8_t* ropp = static_cast<const uint8_t*>(d_recv_opp) + roff;

    const float sc_loc = u8_to_sc(ld_cv_u8(rloc + kHiddenSize + tid));
    const float sc_cw  = u8_to_sc(ld_cv_u8(rcw  + kHiddenSize + tid));
    const float sc_ccw = u8_to_sc(ld_cv_u8(rccw + kHiddenSize + tid));
    const float sc_opp = u8_to_sc(ld_cv_u8(ropp + kHiddenSize + tid));
    const uint4 lo0 = ld_cv_u4(rloc + tid*32 + 0), lo1 = ld_cv_u4(rloc + tid*32 + 16);
    const uint4 cw0 = ld_cv_u4(rcw  + tid*32 + 0), cw1 = ld_cv_u4(rcw  + tid*32 + 16);
    const uint4 cc0 = ld_cv_u4(rccw + tid*32 + 0), cc1 = ld_cv_u4(rccw + tid*32 + 16);
    const uint4 op0 = ld_cv_u4(ropp + tid*32 + 0), op1 = ld_cv_u4(ropp + tid*32 + 16);

    const uint32_t locw[8] = {lo0.x, lo0.y, lo0.z, lo0.w, lo1.x, lo1.y, lo1.z, lo1.w};
    const uint32_t cww[8]  = {cw0.x, cw0.y, cw0.z, cw0.w, cw1.x, cw1.y, cw1.z, cw1.w};
    const uint32_t ccw[8]  = {cc0.x, cc0.y, cc0.z, cc0.w, cc1.x, cc1.y, cc1.z, cc1.w};
    const uint32_t opw[8]  = {op0.x, op0.y, op0.z, op0.w, op1.x, op1.y, op1.z, op1.w};

    uint4* h4 = reinterpret_cast<uint4*>(d_h_or_buf + static_cast<size_t>(m) * kHiddenSize) + tid * 4;
    uint4 h_new[4];
    float sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint4 ho = WITH_RES_NORM ? h4[k] : make_uint4(0, 0, 0, 0);
        const uint32_t hw[4] = {ho.x, ho.y, ho.z, ho.w};
        uint32_t nw[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int wi = k * 2 + (j >> 1);
            const int sh = (j & 1) * 16;
            const float2 fl   = e4m3x2_f2((locw[wi] >> sh) & 0xFFFFu);
            const float2 fcw  = e4m3x2_f2((cww[wi]  >> sh) & 0xFFFFu);
            const float2 fccw = e4m3x2_f2((ccw[wi]  >> sh) & 0xFFFFu);
            const float2 fopp = e4m3x2_f2((opw[wi]  >> sh) & 0xFFFFu);
            const float lx = fl.x * sc_loc,   ly = fl.y * sc_loc;
            const float wx = fcw.x * sc_cw,   wy = fcw.y * sc_cw;
            const float cx = fccw.x * sc_ccw, cy = fccw.y * sc_ccw;
            const float ox = fopp.x * sc_opp, oy = fopp.y * sc_opp;
            float r0x, r1x, r2x, r3x, r0y, r1y, r2y, r3y;
            if (rank == 0)      { r0x=lx; r1x=wx; r2x=ox; r3x=cx; r0y=ly; r1y=wy; r2y=oy; r3y=cy; }
            else if (rank == 1) { r0x=cx; r1x=lx; r2x=wx; r3x=ox; r0y=cy; r1y=ly; r2y=wy; r3y=oy; }
            else if (rank == 2) { r0x=ox; r1x=cx; r2x=lx; r3x=wx; r0y=oy; r1y=cy; r2y=ly; r3y=wy; }
            else                { r0x=wx; r1x=ox; r2x=cx; r3x=lx; r0y=wy; r1y=oy; r2y=cy; r3y=ly; }
            const float sx = (r0x + r1x) + (r2x + r3x);
            const float sy = (r0y + r1y) + (r2y + r3y);
            if constexpr (WITH_RES_NORM) {
                const float hx = __uint_as_float(hw[j] << 16) + __bfloat162float(__float2bfloat16(sx));
                const float hy = __uint_as_float(hw[j] & 0xFFFF0000u) + __bfloat162float(__float2bfloat16(sy));
                __nv_bfloat162 hs = __floats2bfloat162_rn(hx, hy);
                float2 hsf = __bfloat1622float2(hs);
                sq = fmaf(hsf.x, hsf.x, fmaf(hsf.y, hsf.y, sq));
                nw[j] = *reinterpret_cast<const uint32_t*>(&hs);
            } else {
                __nv_bfloat162 hs = __floats2bfloat162_rn(sx, sy);
                nw[j] = *reinterpret_cast<const uint32_t*>(&hs);
            }
        }
        h_new[k] = make_uint4(nw[0], nw[1], nw[2], nw[3]);
        h4[k] = h_new[k];
    }

    if constexpr (!WITH_RES_NORM) return;
    if (d_norm_out == nullptr) return;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    __shared__ float sw[6];
    if ((tid & 31) == 0) sw[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = sw[0] + sw[1] + sw[2] + sw[3] + sw[4] + sw[5];
        sw[0] = rsqrtf(tot / static_cast<float>(kHiddenSize) + eps);
    }
    __syncthreads();
    const float inv = sw[0];
    const uint4* w4 = reinterpret_cast<const uint4*>(d_norm_w) + tid * 4;
    uint4* out4 = reinterpret_cast<uint4*>(d_norm_out + static_cast<size_t>(m) * kHiddenSize) + tid * 4;
    auto norm2_u32 = [&](uint32_t hu, uint32_t wu) -> uint32_t {
        float rx = __bfloat162float(__float2bfloat16(__uint_as_float(hu << 16) * inv));
        float ry = __bfloat162float(__float2bfloat16(__uint_as_float(hu & 0xffff0000u) * inv));
        __nv_bfloat162 r = __floats2bfloat162_rn(rx * __uint_as_float(wu << 16), ry * __uint_as_float(wu & 0xffff0000u));
        return *reinterpret_cast<const uint32_t*>(&r);
    };
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint4 wv = __ldg(w4 + k);
        out4[k] = make_uint4(norm2_u32(h_new[k].x, wv.x), norm2_u32(h_new[k].y, wv.y),
                             norm2_u32(h_new[k].z, wv.z), norm2_u32(h_new[k].w, wv.w));
    }
}

// Wave G2.9b MXFP8 Wire-Compressed M == 1 AllReduce+Residual+RMSNorm (6,336 B vs 12,288 B -> 1.94x fewer wire bytes!)
// 192 threads (6 warps): thread t owns 1 full 32-elem MXFP8 group -> ZERO quant shuffles, 1-cycle E4M3 HW cvt!
__global__ void __launch_bounds__(192, 1) k_comm_ring_ar4_add_rmsnorm_m1_mxfp8(
    void* __restrict__ d_send_dst,
    __nv_bfloat16* __restrict__ d_h,
    const __nv_bfloat16* __restrict__ d_branch,
    const void* __restrict__ d_recv_cw,
    const void* __restrict__ d_recv_ccw,
    const void* __restrict__ d_recv_opp,
    const __nv_bfloat16* __restrict__ d_norm_w,
    __nv_bfloat16* __restrict__ d_norm_out,
    float eps,
    int rank,
    CommRingCtrl* __restrict__ ctrl,
    uint32_t slot
) {
    constexpr int kNG = kHiddenSize / 32; // 192 groups -> 6,144B FP8 + 192B E8M0 = 6,336B total!
    const int tid = threadIdx.x;          // 0..191
    const uint4* br4 = reinterpret_cast<const uint4*>(d_branch) + tid * 4;
    float loc[32];
    float amax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint4 v = br4[k];
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float a = __uint_as_float(w[j] << 16);
            float b = __uint_as_float(w[j] & 0xFFFF0000u);
            loc[k * 8 + j * 2 + 0] = a;
            loc[k * 8 + j * 2 + 1] = b;
            amax = fmaxf(amax, fmaxf(fabsf(a), fabsf(b)));
        }
    }
    // Ceil power-of-2 UE8M0 scale for max / 448
    uint8_t sc_u8 = 1u;
    {
        float sv = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
        uint32_t bits = __float_as_uint(sv);
        int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127;
        int mant = static_cast<int>(bits & ((1u << 23) - 1u));
        int biased = exp + (mant != 0 ? 1 : 0) + 127;
        sc_u8 = static_cast<uint8_t>(max(1, min(254, biased)));
    }
    const float inv_sc = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
    auto pack2 = [](float lo, float hi) -> uint32_t {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        uint32_t r;
        asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %2, %1; cvt.u32.u16 %0, t;}" : "=r"(r) : "f"(lo), "f"(hi));
        return r;
#else
        __nv_fp8x2_e4m3 p(make_float2(fminf(fmaxf(lo, -448.0f), 448.0f), fminf(fmaxf(hi, -448.0f), 448.0f)));
        return static_cast<uint32_t>(p.__x);
#endif
    };
    uint4 pk0, pk1;
    pk0.x = pack2(loc[ 0]*inv_sc, loc[ 1]*inv_sc) | (pack2(loc[ 2]*inv_sc, loc[ 3]*inv_sc) << 16);
    pk0.y = pack2(loc[ 4]*inv_sc, loc[ 5]*inv_sc) | (pack2(loc[ 6]*inv_sc, loc[ 7]*inv_sc) << 16);
    pk0.z = pack2(loc[ 8]*inv_sc, loc[ 9]*inv_sc) | (pack2(loc[10]*inv_sc, loc[11]*inv_sc) << 16);
    pk0.w = pack2(loc[12]*inv_sc, loc[13]*inv_sc) | (pack2(loc[14]*inv_sc, loc[15]*inv_sc) << 16);
    pk1.x = pack2(loc[16]*inv_sc, loc[17]*inv_sc) | (pack2(loc[18]*inv_sc, loc[19]*inv_sc) << 16);
    pk1.y = pack2(loc[20]*inv_sc, loc[21]*inv_sc) | (pack2(loc[22]*inv_sc, loc[23]*inv_sc) << 16);
    pk1.z = pack2(loc[24]*inv_sc, loc[25]*inv_sc) | (pack2(loc[26]*inv_sc, loc[27]*inv_sc) << 16);
    pk1.w = pack2(loc[28]*inv_sc, loc[29]*inv_sc) | (pack2(loc[30]*inv_sc, loc[31]*inv_sc) << 16);

    uint8_t* sd = static_cast<uint8_t*>(d_send_dst);
    uint4* sd4  = reinterpret_cast<uint4*>(sd);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(sd4 + tid*2 + 0), "r"(pk0.x), "r"(pk0.y), "r"(pk0.z), "r"(pk0.w));
    asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(sd4 + tid*2 + 1), "r"(pk1.x), "r"(pk1.y), "r"(pk1.z), "r"(pk1.w));
    asm volatile("st.global.wt.u8 [%0], %1;" :: "l"(sd + kHiddenSize + tid), "r"(static_cast<uint32_t>(sc_u8)));
#else
    sd4[tid*2 + 0] = pk0; sd4[tid*2 + 1] = pk1; sd[kHiddenSize + tid] = sc_u8;
#endif
    __syncthreads();

    if (tid == 0) {
        const uint64_t next = ctrl->dev_seq + 1ULL;
        ctrl->dev_seq    = next;
        ctrl->gpu_slot   = slot;
        ctrl->gpu_nbytes = static_cast<uint32_t>(kHiddenSize + kNG); // 6,336 B!
        ctrl->gpu_op     = kRingOpXchg;
        ctrl->gpu_arg    = 0u;
        __threadfence_system();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(&ctrl->gpu_ready_seq), "l"(next) : "memory");
#else
        ctrl->gpu_ready_seq = next;
        __threadfence_system();
#endif
        uint32_t spins = 0u;
        for (;;) {
            uint64_t done = 0ULL;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(done) : "l"(&ctrl->cpu_done_seq) : "memory");
#else
            done = ctrl->cpu_done_seq;
            __threadfence_system();
#endif
            if (done >= next) { __threadfence_system(); break; }
            if ((spins & 63u) == 0u) {
                uint32_t flt = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(flt) : "l"(&ctrl->fault) : "memory");
#else
                flt = ctrl->fault;
#endif
                if (flt != 0u) break;
            }
            if (++spins >= 120000000u) {
                atomicOr_system(const_cast<uint32_t*>(&ctrl->fault), 1u);
                __threadfence_system();
                break;
            }
            if (spins > 8192u) __nanosleep(32u);
        }
    }
    __syncthreads();

    auto ld_cv_u4 = [](const void* p) -> uint4 {
        uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#else
        v = *reinterpret_cast<const uint4*>(p);
#endif
        return v;
    };
    auto ld_cv_u8 = [](const uint8_t* p) -> uint8_t {
        uint32_t v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("ld.global.cv.u8 %0, [%1];" : "=r"(v) : "l"(p));
#else
        v = *p;
#endif
        return static_cast<uint8_t>(v);
    };
    auto u8_to_sc = [](uint8_t s) -> float {
        return (s == 255u) ? 0.0f : ((s == 0u) ? __uint_as_float(0x00400000u) : __uint_as_float(static_cast<uint32_t>(s) << 23));
    };
    auto e4m3x2_f2 = [](uint32_t u16) -> float2 {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        uint32_t h2;
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(static_cast<uint16_t>(u16)));
        return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
        __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(u16), __NV_E4M3);
        return __half22float2(__half2(hr));
#endif
    };

    const uint8_t* rcw  = static_cast<const uint8_t*>(d_recv_cw);
    const uint8_t* rccw = static_cast<const uint8_t*>(d_recv_ccw);
    const uint8_t* ropp = static_cast<const uint8_t*>(d_recv_opp);
    const float sc_cw  = u8_to_sc(ld_cv_u8(rcw  + kHiddenSize + tid));
    const float sc_ccw = u8_to_sc(ld_cv_u8(rccw + kHiddenSize + tid));
    const float sc_opp = u8_to_sc(ld_cv_u8(ropp + kHiddenSize + tid));
    const uint4 cw0 = ld_cv_u4(rcw  + tid*32 +  0), cw1 = ld_cv_u4(rcw  + tid*32 + 16);
    const uint4 cc0 = ld_cv_u4(rccw + tid*32 +  0), cc1 = ld_cv_u4(rccw + tid*32 + 16);
    const uint4 op0 = ld_cv_u4(ropp + tid*32 +  0), op1 = ld_cv_u4(ropp + tid*32 + 16);

    const uint32_t locw[8] = {pk0.x, pk0.y, pk0.z, pk0.w, pk1.x, pk1.y, pk1.z, pk1.w};
    const float sc_loc = u8_to_sc(sc_u8);
    const uint32_t cww[8] = {cw0.x, cw0.y, cw0.z, cw0.w, cw1.x, cw1.y, cw1.z, cw1.w};
    const uint32_t ccw[8] = {cc0.x, cc0.y, cc0.z, cc0.w, cc1.x, cc1.y, cc1.z, cc1.w};
    const uint32_t opw[8] = {op0.x, op0.y, op0.z, op0.w, op1.x, op1.y, op1.z, op1.w};

    uint4* h4 = reinterpret_cast<uint4*>(d_h) + tid * 4;
    uint4 h_new[4];
    float sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint4 ho = h4[k];
        uint32_t hw[4] = {ho.x, ho.y, ho.z, ho.w};
        uint32_t nw[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int wi = k * 2 + (j >> 1);
            const int sh = (j & 1) * 16;
            const float2 fl   = e4m3x2_f2((locw[wi] >> sh) & 0xFFFFu);
            const float2 fcw  = e4m3x2_f2((cww[wi]  >> sh) & 0xFFFFu);
            const float2 fccw = e4m3x2_f2((ccw[wi]  >> sh) & 0xFFFFu);
            const float2 fopp = e4m3x2_f2((opw[wi]  >> sh) & 0xFFFFu);
            const float lx = fl.x * sc_loc,   ly = fl.y * sc_loc;
            const float wx = fcw.x * sc_cw,   wy = fcw.y * sc_cw;
            const float cx = fccw.x * sc_ccw, cy = fccw.y * sc_ccw;
            const float ox = fopp.x * sc_opp, oy = fopp.y * sc_opp;
            float r0x, r1x, r2x, r3x, r0y, r1y, r2y, r3y;
            if (rank == 0)      { r0x=lx; r1x=wx; r2x=ox; r3x=cx; r0y=ly; r1y=wy; r2y=oy; r3y=cy; }
            else if (rank == 1) { r0x=cx; r1x=lx; r2x=wx; r3x=ox; r0y=cy; r1y=ly; r2y=wy; r3y=oy; }
            else if (rank == 2) { r0x=ox; r1x=cx; r2x=lx; r3x=wx; r0y=oy; r1y=cy; r2y=ly; r3y=wy; }
            else                { r0x=wx; r1x=ox; r2x=cx; r3x=lx; r0y=wy; r1y=oy; r2y=cy; r3y=ly; }
            const float sx = (r0x + r1x) + (r2x + r3x);
            const float sy = (r0y + r1y) + (r2y + r3y);
            const float hx = __uint_as_float(hw[j] << 16) + __bfloat162float(__float2bfloat16(sx));
            const float hy = __uint_as_float(hw[j] & 0xFFFF0000u) + __bfloat162float(__float2bfloat16(sy));
            __nv_bfloat162 hs = __floats2bfloat162_rn(hx, hy);
            float2 hsf = __bfloat1622float2(hs);
            sq = fmaf(hsf.x, hsf.x, fmaf(hsf.y, hsf.y, sq));
            nw[j] = *reinterpret_cast<const uint32_t*>(&hs);
        }
        h_new[k] = make_uint4(nw[0], nw[1], nw[2], nw[3]);
        h4[k] = h_new[k];
    }

    if (d_norm_out == nullptr) return;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    __shared__ float sw[6];
    if ((tid & 31) == 0) sw[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = sw[0] + sw[1] + sw[2] + sw[3] + sw[4] + sw[5];
        sw[0] = rsqrtf(tot / static_cast<float>(kHiddenSize) + eps);
    }
    __syncthreads();
    const float inv = sw[0];
    const uint4* w4 = reinterpret_cast<const uint4*>(d_norm_w) + tid * 4;
    uint4* out4 = reinterpret_cast<uint4*>(d_norm_out) + tid * 4;
    auto norm2_u32 = [&](uint32_t hu, uint32_t wu) -> uint32_t {
        float rx = __bfloat162float(__float2bfloat16(__uint_as_float(hu << 16) * inv));
        float ry = __bfloat162float(__float2bfloat16(__uint_as_float(hu & 0xffff0000u) * inv));
        __nv_bfloat162 r = __floats2bfloat162_rn(rx * __uint_as_float(wu << 16), ry * __uint_as_float(wu & 0xffff0000u));
        return *reinterpret_cast<const uint32_t*>(&r);
    };
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint4 wv = __ldg(w4 + k);
        out4[k] = make_uint4(norm2_u32(h_new[k].x, wv.x), norm2_u32(h_new[k].y, wv.y),
                             norm2_u32(h_new[k].z, wv.z), norm2_u32(h_new[k].w, wv.w));
    }
}

// Wave G2.8+G6c.5 Extreme M=1 Fusion: 1-Kernel TP=4 AllGather(qkv_shard[656]) + q_a_norm + kv_a_norm + k_rot MRoPE + KV Cache Store!
template <bool EXTRA_FENCE>
__global__ void __launch_bounds__(256, 1) k_comm_ring_ag4_qkv_nr_m1(
    void* __restrict__ d_send_dst,
    const __nv_bfloat16* __restrict__ d_qkv_shard, // [656] BF16 = 82 uint4
    const void* __restrict__ d_recv_cw,
    const void* __restrict__ d_recv_ccw,
    const void* __restrict__ d_recv_opp,
    const __nv_bfloat16* __restrict__ q_nw,        // [2048]
    const __nv_bfloat16* __restrict__ kv_nw,       // [512]
    __nv_bfloat16* __restrict__ q_resid,           // [2048]
    __half* __restrict__ q_resid_fp16,             // optional [2048] FP16
    __nv_bfloat16* __restrict__ kv_cache,          // [cap, 576]
    const int32_t* __restrict__ pos_1d,
    bool is_ring_swa,
    int rank,
    int dcp_rank,
    int dcp_world,
    CommRingCtrl* __restrict__ ctrl,
    uint32_t slot
) {
    constexpr int kShardU4 = 656 / 8; // 82
    __shared__ uint4 s_qkv_u4[4 * kShardU4]; // 328 uint4 = 5,248 B
    __shared__ float sw[8];

    const int tid = threadIdx.x;
    if (tid < kShardU4) {
        const uint4 v = reinterpret_cast<const uint4*>(d_qkv_shard)[tid];
        uint4* sd = reinterpret_cast<uint4*>(d_send_dst);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                     :: "l"(sd + tid), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
#else
        sd[tid] = v;
#endif
        s_qkv_u4[rank * kShardU4 + tid] = v;
    }
    __syncthreads();

    if (tid == 0) {
        const uint64_t next = ctrl->dev_seq + 1ULL;
        ctrl->dev_seq    = next;
        ctrl->gpu_slot   = slot;
        ctrl->gpu_nbytes = static_cast<uint32_t>(kShardU4 * 16);
        ctrl->gpu_op     = kRingOpXchg;
        ctrl->gpu_arg    = 0u;
        if constexpr (EXTRA_FENCE) __threadfence_system();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(&ctrl->gpu_ready_seq), "l"(next) : "memory");
#else
        ctrl->gpu_ready_seq = next;
        __threadfence_system();
#endif
        uint32_t spins = 0u;
        for (;;) {
            uint64_t done = 0ULL;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(done) : "l"(&ctrl->cpu_done_seq) : "memory");
#else
            done = ctrl->cpu_done_seq;
            __threadfence_system();
#endif
            if (done >= next) {
                if constexpr (EXTRA_FENCE) __threadfence_system();
                break;
            }
            if ((spins & 63u) == 0u) {
                uint32_t flt = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(flt) : "l"(&ctrl->fault) : "memory");
#else
                flt = ctrl->fault;
#endif
                if (flt != 0u) break;
            }
            if (++spins >= 120000000u) {
                atomicOr_system(const_cast<uint32_t*>(&ctrl->fault), 1u);
                __threadfence_system();
                break;
            }
            if (spins > 8192u) __nanosleep(32u);
        }
    }
    __syncthreads();

    if (tid < kShardU4) {
        auto ld_cv = [](const uint4* p) -> uint4 {
            uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#else
            v = *p;
#endif
            return v;
        };
        s_qkv_u4[((rank + 1) & 3) * kShardU4 + tid] = ld_cv(reinterpret_cast<const uint4*>(d_recv_cw)  + tid);
        s_qkv_u4[((rank + 3) & 3) * kShardU4 + tid] = ld_cv(reinterpret_cast<const uint4*>(d_recv_ccw) + tid);
        s_qkv_u4[((rank + 2) & 3) * kShardU4 + tid] = ld_cv(reinterpret_cast<const uint4*>(d_recv_opp) + tid);
    }
    __syncthreads();

    const __nv_bfloat16* row = reinterpret_cast<const __nv_bfloat16*>(s_qkv_u4);
    const int32_t p1d = pos_1d[0];
    const bool write_kv = (dcp_world <= 1) || ((p1d & (dcp_world - 1)) == dcp_rank);
    const int kv_slot = (dcp_world == 4)
        ? (is_ring_swa ? ((p1d >> 2) & ((kLoopSwaCap >> 2) - 1)) : (p1d >> 2))
        : (is_ring_swa ? (p1d & (kLoopSwaCap - 1)) : p1d);
    __nv_bfloat16* kv_dst = kv_cache + static_cast<size_t>(kv_slot) * kKvCompDim;

    // Part A: RMSNorm(q_a[0..2047], q_nw) -> q_resid
    {
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(row);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(q_nw);
        __nv_bfloat162* y2       = reinterpret_cast<__nv_bfloat162*>(q_resid);
        float sq = 0.0f;
        #pragma unroll
        for (int i = tid; i < kQLoraRank / 2; i += 256) {
            float2 f = __bfloat1622float2(x2[i]);
            sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
        if ((tid & 31) == 0) sw[tid >> 5] = sq;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += sw[w];
            sw[0] = rsqrtf(tot / static_cast<float>(kQLoraRank) + kRmsNormEps);
        }
        __syncthreads();
        const float inv = sw[0];
        __half2* yh2 = reinterpret_cast<__half2*>(q_resid_fp16);
        #pragma unroll
        for (int i = tid; i < kQLoraRank / 2; i += 256) {
            float2 xf = __bfloat1622float2(x2[i]);
            float2 wf = __bfloat1622float2(__ldg(w2 + i));
            float rx = __bfloat162float(__float2bfloat16(xf.x * inv));
            float ry = __bfloat162float(__float2bfloat16(xf.y * inv));
            __nv_bfloat162 r = __floats2bfloat162_rn(rx * wf.x, ry * wf.y);
            y2[i] = r;
            if (yh2 != nullptr) {
                float2 rf = __bfloat1622float2(r);
                yh2[i] = __floats2half2_rn(rf.x, rf.y);
            }
        }
    }
    if (!write_kv) return;
    __syncthreads();

    // Part B: RMSNorm(kv_lat[2048..2559], kv_nw) -> kv_dst[0..511]
    {
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(row + kQLoraRank);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(kv_nw);
        __nv_bfloat162* y2       = reinterpret_cast<__nv_bfloat162*>(kv_dst);
        float2 xf = __bfloat1622float2(x2[tid]);
        float sq = fmaf(xf.x, xf.x, xf.y * xf.y);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
        if ((tid & 31) == 0) sw[tid >> 5] = sq;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += sw[w];
            sw[0] = rsqrtf(tot / static_cast<float>(kKvLoraRank) + kRmsNormEps);
        }
        __syncthreads();
        const float inv = sw[0];
        float2 wf = __bfloat1622float2(__ldg(w2 + tid));
        float rx = __bfloat162float(__float2bfloat16(xf.x * inv));
        float ry = __bfloat162float(__float2bfloat16(xf.y * inv));
        y2[tid] = __floats2bfloat162_rn(rx * wf.x, ry * wf.y);
    }

    // Part C: Interleaved 1D RoPE on k_rot[2560..2623] -> kv_dst[512..575]
    if (tid < 32) {
        const __nv_bfloat16* kr = row + kQLoraRank + kKvLoraRank;
        float k_even = __bfloat162float(kr[2 * tid]);
        float k_odd  = __bfloat162float(kr[2 * tid + 1]);
        float inv_f  = powf(kRopeTheta, -static_cast<float>(2 * tid) / static_cast<float>(kQkRopeHeadDim));
        float ang    = static_cast<float>(p1d) * inv_f;
        float c      = __bfloat162float(__float2bfloat16(cosf(ang)));
        float s      = __bfloat162float(__float2bfloat16(sinf(ang)));
        kv_dst[kKvLoraRank + tid]      = __float2bfloat16(k_even * c - k_odd * s);
        kv_dst[kKvLoraRank + 32 + tid] = __float2bfloat16(k_odd  * c + k_even * s);
    }
}

// (Wave G6c: M=2..24 small-M QKV AllGather+Norm+RoPE+KV uses Multi-CTA k_comm_ag4_qkv_nr_rows!)

// Wave G6c: Multi-CTA Exact BF16 Small-M AllReduce + Residual + RMSNorm (M CTAs = M SMs in parallel!)
// Eliminates the 1-SM memory bottleneck on M=2..24 (784KB/SM -> 98KB/SM -> ~8-10ms faster at M=8!)
// AND computes 100% 0-ULP bit-identical FP32 math to k_comm_ring_ar4_add_rmsnorm_m1!
__global__ void __launch_bounds__(256, 4) k_comm_stage_bf16_rows_wt(
    void* __restrict__ d_send_dst,
    const __nv_bfloat16* __restrict__ d_src,
    int row_u4)
{
    const int m = blockIdx.x;
    const size_t base = static_cast<size_t>(m) * static_cast<size_t>(row_u4);
    uint4* sd = reinterpret_cast<uint4*>(d_send_dst) + base;
    const uint4* src = reinterpret_cast<const uint4*>(d_src) + base;
    for (int i = threadIdx.x; i < row_u4; i += 256) {
        const uint4 v = src[i];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                     :: "l"(sd + i), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
#else
        sd[i] = v;
#endif
    }
}

__global__ void __launch_bounds__(256, 4) k_comm_reduce_add_rmsnorm_bf16_rows(
    __nv_bfloat16* __restrict__ d_h,
    const __nv_bfloat16* __restrict__ d_branch,
    const void* __restrict__ d_recv_cw,
    const void* __restrict__ d_recv_ccw,
    const void* __restrict__ d_recv_opp,
    const __nv_bfloat16* __restrict__ d_norm_w,
    __nv_bfloat16* __restrict__ d_norm_out,
    __half* __restrict__ d_norm_fp16,
    float eps,
    int rank)
{
    const int m = blockIdx.x;
    constexpr int kH8 = kHiddenSize >> 3; // 768 uint4 = 256 threads * 3!
    const size_t off8 = static_cast<size_t>(m) * kH8;
    const uint4* br4  = reinterpret_cast<const uint4*>(d_branch)   + off8;
    const uint4* rcw  = reinterpret_cast<const uint4*>(d_recv_cw)  + off8;
    const uint4* rccw = reinterpret_cast<const uint4*>(d_recv_ccw) + off8;
    const uint4* ropp = reinterpret_cast<const uint4*>(d_recv_opp) + off8;
    uint4* h4         = reinterpret_cast<uint4*>(d_h)              + off8;

    auto ld_cv = [](const uint4* p) -> uint4 {
        uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#else
        v = *p;
#endif
        return v;
    };
    auto add4_u32 = [](uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3) -> uint32_t {
        float a = (__uint_as_float(u0 << 16) + __uint_as_float(u1 << 16)) +
                  (__uint_as_float(u2 << 16) + __uint_as_float(u3 << 16));
        float b = (__uint_as_float(u0 & 0xffff0000u) + __uint_as_float(u1 & 0xffff0000u)) +
                  (__uint_as_float(u2 & 0xffff0000u) + __uint_as_float(u3 & 0xffff0000u));
        __nv_bfloat162 out = __floats2bfloat162_rn(a, b);
        return *reinterpret_cast<const uint32_t*>(&out);
    };
    auto add2_res = [](uint32_t hu, uint32_t bu, float& sq_acc) -> uint32_t {
        float ha = __uint_as_float(hu << 16), hb = __uint_as_float(hu & 0xffff0000u);
        float ba = __uint_as_float(bu << 16), bb = __uint_as_float(bu & 0xffff0000u);
        __nv_bfloat162 s = __floats2bfloat162_rn(ha + ba, hb + bb);
        float2 sf = __bfloat1622float2(s);
        sq_acc = fmaf(sf.x, sf.x, fmaf(sf.y, sf.y, sq_acc));
        return *reinterpret_cast<const uint32_t*>(&s);
    };

    uint4 h_new[3];
    float sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = threadIdx.x + j * 256;
        const uint4 loc = br4[i];
        const uint4 cw  = ld_cv(rcw  + i);
        const uint4 ccw = ld_cv(rccw + i);
        const uint4 opp = ld_cv(ropp + i);
        uint4 r0, r1, r2, r3;
        if (rank == 0)      { r0 = loc; r1 = cw;  r2 = opp; r3 = ccw; }
        else if (rank == 1) { r0 = ccw; r1 = loc; r2 = cw;  r3 = opp; }
        else if (rank == 2) { r0 = opp; r1 = ccw; r2 = loc; r3 = cw;  }
        else                { r0 = cw;  r1 = opp; r2 = ccw; r3 = loc; }
        uint4 br;
        br.x = add4_u32(r0.x, r1.x, r2.x, r3.x);
        br.y = add4_u32(r0.y, r1.y, r2.y, r3.y);
        br.z = add4_u32(r0.z, r1.z, r2.z, r3.z);
        br.w = add4_u32(r0.w, r1.w, r2.w, r3.w);
        const uint4 ho = h4[i];
        h_new[j].x = add2_res(ho.x, br.x, sq);
        h_new[j].y = add2_res(ho.y, br.y, sq);
        h_new[j].z = add2_res(ho.z, br.z, sq);
        h_new[j].w = add2_res(ho.w, br.w, sq);
        h4[i] = h_new[j];
    }

    if (d_norm_out == nullptr) return;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    __shared__ float sw[8];
    if ((threadIdx.x & 31) == 0) sw[threadIdx.x >> 5] = sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += sw[w];
        sw[0] = rsqrtf(tot / static_cast<float>(kHiddenSize) + eps);
    }
    __syncthreads();
    const float inv = sw[0];
    const uint4* w4 = reinterpret_cast<const uint4*>(d_norm_w);
    uint4* out4     = reinterpret_cast<uint4*>(d_norm_out) + off8;
    uint4* outh4    = d_norm_fp16 ? (reinterpret_cast<uint4*>(d_norm_fp16) + off8) : nullptr;
    auto norm2_u32 = [&](uint32_t hu, uint32_t wu, uint32_t& h2_out) -> uint32_t {
        float rx = __bfloat162float(__float2bfloat16(__uint_as_float(hu << 16) * inv));
        float ry = __bfloat162float(__float2bfloat16(__uint_as_float(hu & 0xffff0000u) * inv));
        __nv_bfloat162 r = __floats2bfloat162_rn(rx * __uint_as_float(wu << 16), ry * __uint_as_float(wu & 0xffff0000u));
        if (outh4 != nullptr) {
            float2 rf = __bfloat1622float2(r);
            __half2 h2 = __floats2half2_rn(rf.x, rf.y);
            h2_out = *reinterpret_cast<const uint32_t*>(&h2);
        }
        return *reinterpret_cast<const uint32_t*>(&r);
    };
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = threadIdx.x + j * 256;
        const uint4 wv = __ldg(w4 + i);
        uint4 ov, h2v;
        ov.x = norm2_u32(h_new[j].x, wv.x, h2v.x);
        ov.y = norm2_u32(h_new[j].y, wv.y, h2v.y);
        ov.z = norm2_u32(h_new[j].z, wv.z, h2v.z);
        ov.w = norm2_u32(h_new[j].w, wv.w, h2v.w);
        out4[i] = ov;
        if (outh4 != nullptr) outh4[i] = h2v;
    }
}

__global__ void __launch_bounds__(256, 4) k_comm_reduce_bf16_rows_inplace(
    __nv_bfloat16* __restrict__ d_buf,
    const void* __restrict__ d_recv_cw,
    const void* __restrict__ d_recv_ccw,
    const void* __restrict__ d_recv_opp,
    int rank)
{
    const int m = blockIdx.x;
    constexpr int kH8 = kHiddenSize >> 3;
    const size_t off8 = static_cast<size_t>(m) * kH8;
    uint4* b4         = reinterpret_cast<uint4*>(d_buf)      + off8;
    const uint4* rcw  = reinterpret_cast<const uint4*>(d_recv_cw)  + off8;
    const uint4* rccw = reinterpret_cast<const uint4*>(d_recv_ccw) + off8;
    const uint4* ropp = reinterpret_cast<const uint4*>(d_recv_opp) + off8;
    auto ld_cv = [](const uint4* p) -> uint4 {
        uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#else
        v = *p;
#endif
        return v;
    };
    auto add4_u32 = [](uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3) -> uint32_t {
        float a = (__uint_as_float(u0 << 16) + __uint_as_float(u1 << 16)) +
                  (__uint_as_float(u2 << 16) + __uint_as_float(u3 << 16));
        float b = (__uint_as_float(u0 & 0xffff0000u) + __uint_as_float(u1 & 0xffff0000u)) +
                  (__uint_as_float(u2 & 0xffff0000u) + __uint_as_float(u3 & 0xffff0000u));
        __nv_bfloat162 out = __floats2bfloat162_rn(a, b);
        return *reinterpret_cast<const uint32_t*>(&out);
    };
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = threadIdx.x + j * 256;
        const uint4 loc = b4[i];
        const uint4 cw  = ld_cv(rcw  + i);
        const uint4 ccw = ld_cv(rccw + i);
        const uint4 opp = ld_cv(ropp + i);
        uint4 r0, r1, r2, r3;
        if (rank == 0)      { r0 = loc; r1 = cw;  r2 = opp; r3 = ccw; }
        else if (rank == 1) { r0 = ccw; r1 = loc; r2 = cw;  r3 = opp; }
        else if (rank == 2) { r0 = opp; r1 = ccw; r2 = loc; r3 = cw;  }
        else                { r0 = cw;  r1 = opp; r2 = ccw; r3 = loc; }
        b4[i] = make_uint4(add4_u32(r0.x, r1.x, r2.x, r3.x), add4_u32(r0.y, r1.y, r2.y, r3.y),
                           add4_u32(r0.z, r1.z, r2.z, r3.z), add4_u32(r0.w, r1.w, r2.w, r3.w));
    }
}

__global__ void __launch_bounds__(256, 4) k_comm_ag4_qkv_nr_rows(
    const __nv_bfloat16* __restrict__ d_qkv_shard, // [M, 656]
    const void* __restrict__ d_recv_cw,
    const void* __restrict__ d_recv_ccw,
    const void* __restrict__ d_recv_opp,
    const __nv_bfloat16* __restrict__ q_nw,
    const __nv_bfloat16* __restrict__ kv_nw,
    __nv_bfloat16* __restrict__ q_resid,
    __half* __restrict__ q_resid_fp16,
    __nv_bfloat16* __restrict__ kv_cache,
    const int32_t* __restrict__ pos_1d,
    const int32_t* __restrict__ kv_slot_ptr,
    bool is_ring_swa,
    int rank,
    int dcp_rank,
    int dcp_world,
    __nv_bfloat16* __restrict__ d_swa_linear = nullptr,
    int swa_linear_base = -1)
{
    constexpr int kShardU4 = 656 / 8; // 82
    __shared__ uint4 s_qkv_u4[4 * kShardU4]; // 5,248 B
    __shared__ float sw[8];

    const int m   = blockIdx.x;
    const int tid = threadIdx.x;
    auto ld_cv = [](const uint4* p) -> uint4 {
        uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#else
        v = *p;
#endif
        return v;
    };
    const size_t row_off = static_cast<size_t>(m) * kShardU4;
    if (tid < kShardU4) {
        s_qkv_u4[rank * kShardU4 + tid]             = reinterpret_cast<const uint4*>(d_qkv_shard)[row_off + tid];
        s_qkv_u4[((rank + 2) & 3) * kShardU4 + tid] = ld_cv(reinterpret_cast<const uint4*>(d_recv_opp) + row_off + tid);
    } else if (tid < 2 * kShardU4) {
        const int u = tid - kShardU4;
        s_qkv_u4[((rank + 1) & 3) * kShardU4 + u]   = ld_cv(reinterpret_cast<const uint4*>(d_recv_cw)  + row_off + u);
    } else if (tid < 3 * kShardU4) {
        const int u = tid - 2 * kShardU4;
        s_qkv_u4[((rank + 3) & 3) * kShardU4 + u]   = ld_cv(reinterpret_cast<const uint4*>(d_recv_ccw) + row_off + u);
    }
    __syncthreads();

    const __nv_bfloat16* row = reinterpret_cast<const __nv_bfloat16*>(s_qkv_u4);
    const int32_t p1d  = pos_1d[m];
    const int32_t psl  = kv_slot_ptr ? kv_slot_ptr[m] : p1d;
    const bool write_kv  = (dcp_world <= 1) || ((psl & (dcp_world - 1)) == dcp_rank);
    const bool write_lin = (d_swa_linear != nullptr && swa_linear_base >= 0 && p1d >= swa_linear_base);
    const int kv_slot = (dcp_world == 4)
        ? (is_ring_swa ? ((psl >> 2) & ((kLoopSwaCap >> 2) - 1)) : (psl >> 2))
        : (is_ring_swa ? (psl & (kLoopSwaCap - 1)) : psl);
    __nv_bfloat16* kv_dst     = kv_cache + static_cast<size_t>(kv_slot) * kKvCompDim;
    __nv_bfloat16* kv_lin_dst = write_lin ? (d_swa_linear + static_cast<size_t>(p1d - swa_linear_base) * kKvCompDim) : nullptr;

    {
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(row);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(q_nw);
        __nv_bfloat162* y2       = reinterpret_cast<__nv_bfloat162*>(q_resid + static_cast<size_t>(m) * kQLoraRank);
        float sq = 0.0f;
        #pragma unroll
        for (int i = tid; i < kQLoraRank / 2; i += 256) {
            float2 f = __bfloat1622float2(x2[i]);
            sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
        if ((tid & 31) == 0) sw[tid >> 5] = sq;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += sw[w];
            sw[0] = rsqrtf(tot / static_cast<float>(kQLoraRank) + kRmsNormEps);
        }
        __syncthreads();
        const float inv = sw[0];
        __half2* yh2 = q_resid_fp16 ? reinterpret_cast<__half2*>(q_resid_fp16 + static_cast<size_t>(m) * kQLoraRank) : nullptr;
        #pragma unroll
        for (int i = tid; i < kQLoraRank / 2; i += 256) {
            float2 xf = __bfloat1622float2(x2[i]);
            float2 wf = __bfloat1622float2(__ldg(w2 + i));
            float rx = __bfloat162float(__float2bfloat16(xf.x * inv));
            float ry = __bfloat162float(__float2bfloat16(xf.y * inv));
            __nv_bfloat162 r = __floats2bfloat162_rn(rx * wf.x, ry * wf.y);
            y2[i] = r;
            if (yh2 != nullptr) {
                float2 rf = __bfloat1622float2(r);
                yh2[i] = __floats2half2_rn(rf.x, rf.y);
            }
        }
    }
    if (!write_kv && !write_lin) return;
    __syncthreads();

    {
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(row + kQLoraRank);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(kv_nw);
        float2 xf = __bfloat1622float2(x2[tid]);
        float sq = fmaf(xf.x, xf.x, xf.y * xf.y);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
        if ((tid & 31) == 0) sw[tid >> 5] = sq;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += sw[w];
            sw[0] = rsqrtf(tot / static_cast<float>(kKvLoraRank) + kRmsNormEps);
        }
        __syncthreads();
        const float inv = sw[0];
        float2 wf = __bfloat1622float2(__ldg(w2 + tid));
        float rx = __bfloat162float(__float2bfloat16(xf.x * inv));
        float ry = __bfloat162float(__float2bfloat16(xf.y * inv));
        const __nv_bfloat162 kv_r = __floats2bfloat162_rn(rx * wf.x, ry * wf.y);
        if (write_kv)  reinterpret_cast<__nv_bfloat162*>(kv_dst)[tid]     = kv_r;
        if (write_lin) reinterpret_cast<__nv_bfloat162*>(kv_lin_dst)[tid] = kv_r;
    }

    if (tid < 32) {
        const __nv_bfloat16* kr = row + kQLoraRank + kKvLoraRank;
        float k_even = __bfloat162float(kr[2 * tid]);
        float k_odd  = __bfloat162float(kr[2 * tid + 1]);
        float inv_f  = powf(kRopeTheta, -static_cast<float>(2 * tid) / static_cast<float>(kQkRopeHeadDim));
        float ang    = static_cast<float>(p1d) * inv_f;
        float c      = __bfloat162float(__float2bfloat16(cosf(ang)));
        float s      = __bfloat162float(__float2bfloat16(sinf(ang)));
        const __nv_bfloat16 ro0 = __float2bfloat16(k_even * c - k_odd * s);
        const __nv_bfloat16 ro1 = __float2bfloat16(k_odd  * c + k_even * s);
        if (write_kv) {
            kv_dst[kKvLoraRank + tid]      = ro0;
            kv_dst[kKvLoraRank + 32 + tid] = ro1;
        }
        if (write_lin) {
            kv_lin_dst[kKvLoraRank + tid]      = ro0;
            kv_lin_dst[kKvLoraRank + 32 + tid] = ro1;
        }
    }
}

// Wave G2.9c 1-Kernel CUDA-Graph-Safe 4-Rank uint32_t AllReduce (<= 256 KiB, 16B aligned, exact sum!)
__global__ void __launch_bounds__(1024, 1) k_comm_ring_ar4_u32(
    void* __restrict__ d_send_dst,
    uint32_t* __restrict__ d_buf,
    const void* __restrict__ d_recv_cw,
    const void* __restrict__ d_recv_ccw,
    const void* __restrict__ d_recv_opp,
    size_t n_u4,
    CommRingCtrl* __restrict__ ctrl,
    uint32_t slot,
    uint32_t nbytes
) {
    uint4* sd   = reinterpret_cast<uint4*>(d_send_dst);
    uint4* buf4 = reinterpret_cast<uint4*>(d_buf);
    for (size_t i = threadIdx.x; i < n_u4; i += blockDim.x) {
        const uint4 v = buf4[i];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                     :: "l"(sd + i), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
#else
        sd[i] = v;
#endif
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint64_t next = ctrl->dev_seq + 1ULL;
        ctrl->dev_seq    = next;
        ctrl->gpu_slot   = slot;
        ctrl->gpu_nbytes = nbytes;
        ctrl->gpu_op     = kRingOpXchg;
        ctrl->gpu_arg    = 0u;
        __threadfence_system();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(&ctrl->gpu_ready_seq), "l"(next) : "memory");
#else
        ctrl->gpu_ready_seq = next;
        __threadfence_system();
#endif
        uint32_t spins = 0u;
        for (;;) {
            uint64_t done = 0ULL;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(done) : "l"(&ctrl->cpu_done_seq) : "memory");
#else
            done = ctrl->cpu_done_seq;
            __threadfence_system();
#endif
            if (done >= next) { __threadfence_system(); break; }
            if ((spins & 63u) == 0u) {
                uint32_t flt = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(flt) : "l"(&ctrl->fault) : "memory");
#else
                flt = ctrl->fault;
#endif
                if (flt != 0u) break;
            }
            if (++spins >= 120000000u) {
                atomicOr_system(const_cast<uint32_t*>(&ctrl->fault), 1u);
                __threadfence_system();
                break;
            }
            if (spins > 8192u) __nanosleep(32u);
        }
    }
    __syncthreads();
    const uint4* rcw  = reinterpret_cast<const uint4*>(d_recv_cw);
    const uint4* rccw = reinterpret_cast<const uint4*>(d_recv_ccw);
    const uint4* ropp = reinterpret_cast<const uint4*>(d_recv_opp);
    auto ld_cv = [](const uint4* p) -> uint4 {
        uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#else
        v = *p;
#endif
        return v;
    };
    for (size_t i = threadIdx.x; i < n_u4; i += blockDim.x) {
        const uint4 loc = buf4[i];
        const uint4 cw  = ld_cv(rcw  + i);
        const uint4 ccw = ld_cv(rccw + i);
        const uint4 opp = ld_cv(ropp + i);
        buf4[i] = make_uint4(
            loc.x + cw.x + ccw.x + opp.x,
            loc.y + cw.y + ccw.y + opp.y,
            loc.z + cw.z + ccw.z + opp.z,
            loc.w + cw.w + ccw.w + opp.w);
    }
}

__global__ void __launch_bounds__(256, 4) k_reduce_u32_quad(
    uint32_t* __restrict__ d_buf,
    const uint32_t* __restrict__ h_cw,
    const uint32_t* __restrict__ h_ccw,
    const uint32_t* __restrict__ h_opp,
    size_t count
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    d_buf[idx] = d_buf[idx] + __ldcv(h_cw + idx) + __ldcv(h_ccw + idx) + __ldcv(h_opp + idx);
}

// Wave G2.9d Zero-Dup DCP=4 Exact FP32 LSE Combine Helpers (stride 516 FP32: [0..511] normalized O + [512] FP32 lse!)
__device__ __forceinline__ float dcp_ld_f32_cv(const float* p) {
    uint32_t bits;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(bits) : "l"(p));
#else
    bits = *reinterpret_cast<const uint32_t*>(p);
#endif
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint2 dcp_combine_f4_lse_to_bf16x4(
    float4 f0, float4 f1, float4 f2, float4 f3,
    float w0, float w1, float w2, float w3)
{
    float x = (w0 * f0.x + w1 * f1.x) + (w2 * f2.x + w3 * f3.x);
    float y = (w0 * f0.y + w1 * f1.y) + (w2 * f2.y + w3 * f3.y);
    float z = (w0 * f0.z + w1 * f1.z) + (w2 * f2.z + w3 * f3.z);
    float w = (w0 * f0.w + w1 * f1.w) + (w2 * f2.w + w3 * f3.w);
    __nv_bfloat162 r0 = __floats2bfloat162_rn(x, y);
    __nv_bfloat162 r1 = __floats2bfloat162_rn(z, w);
    return make_uint2(*reinterpret_cast<const uint32_t*>(&r0), *reinterpret_cast<const uint32_t*>(&r1));
}

// Wave G3c: Pack [516] FP32 (512 O + FP32 lse) -> 65 uint4 (1,040 B: 512 BF16 O + FP32 lse + 12B pad) -> 2x smaller RoCE!
__device__ __forceinline__ uint4 dcp_pack_row_u4(const float* __restrict__ src_base, uint32_t idx_u4) {
    const uint32_t row = idx_u4 / 65u;
    const uint32_t c   = idx_u4 - row * 65u;
    const float* rptr  = src_base + static_cast<size_t>(row) * 516ULL;
    if (c < 64u) {
        const float4 a = *reinterpret_cast<const float4*>(rptr + c * 8u);
        const float4 b = *reinterpret_cast<const float4*>(rptr + c * 8u + 4u);
        __nv_bfloat162 p0 = __floats2bfloat162_rn(a.x, a.y);
        __nv_bfloat162 p1 = __floats2bfloat162_rn(a.z, a.w);
        __nv_bfloat162 p2 = __floats2bfloat162_rn(b.x, b.y);
        __nv_bfloat162 p3 = __floats2bfloat162_rn(b.z, b.w);
        return make_uint4(
            *reinterpret_cast<const uint32_t*>(&p0),
            *reinterpret_cast<const uint32_t*>(&p1),
            *reinterpret_cast<const uint32_t*>(&p2),
            *reinterpret_cast<const uint32_t*>(&p3));
    }
    return make_uint4(__float_as_uint(rptr[kKvLoraRank]), 0u, 0u, 0u);
}

__device__ __forceinline__ float4 dcp_ld_bf16x4_to_f4_cv(const uint2* p) {
    uint2 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("ld.global.cv.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
#else
    v = *p;
#endif
    const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&v.x);
    const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&v.y);
    const float2 f0 = __bfloat1622float2(b0);
    const float2 f1 = __bfloat1622float2(b1);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

// 1-CTA Fused DCP=4 BF16-O + Exact FP32-LSE RS4 Exchange & Combine (MH <= 128 => M <= 8, 2x less RoCE wire traffic!)
__global__ void __launch_bounds__(256, 1) k_comm_ring_dcp_rs4_lse_small(
    void* __restrict__ dst_cw,
    void* __restrict__ dst_ccw,
    const float* __restrict__ src_loc, // [MH, 516] FP32
    const float* __restrict__ src_cw,  // [MH, 516] FP32
    const float* __restrict__ src_ccw, // [MH, 516] FP32
    const float* __restrict__ src_opp, // [MH, 516] FP32
    const uint4* __restrict__ recv_cw, // [MH, 65] uint4 (512 BF16 O + FP32 lse)
    const uint4* __restrict__ recv_ccw,// [MH, 65] uint4
    const uint4* __restrict__ recv_opp,// [MH, 65] uint4
    __nv_bfloat16* __restrict__ o_lat_out, // [MH, 512] BF16
    int MH, size_t S_u4, size_t s0_u4, int rank,
    CommRingCtrl* __restrict__ ctrl, uint32_t slot, uint32_t S_bytes
) {
    const size_t s1_u4 = S_u4 - s0_u4;
    const size_t n_cw  = S_u4 + s0_u4;
    const size_t n_ccw = S_u4 + s1_u4;
    const size_t n_max = (n_cw > n_ccw) ? n_cw : n_ccw;
    auto st_wt = [](uint4* dp, uint4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                     :: "l"(dp), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
#else
        *dp = v;
#endif
    };
    for (size_t i = threadIdx.x; i < n_max; i += blockDim.x) {
        if (i < n_cw) {
            const uint4 v = (i < S_u4)
                ? dcp_pack_row_u4(src_cw, static_cast<uint32_t>(i))
                : dcp_pack_row_u4(src_opp, static_cast<uint32_t>(i - S_u4));
            st_wt(reinterpret_cast<uint4*>(dst_cw) + i, v);
        }
        if (i < n_ccw) {
            const uint4 v = (i < S_u4)
                ? dcp_pack_row_u4(src_ccw, static_cast<uint32_t>(i))
                : dcp_pack_row_u4(src_opp, static_cast<uint32_t>(s0_u4 + (i - S_u4)));
            st_wt(reinterpret_cast<uint4*>(dst_ccw) + i, v);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint64_t next = ctrl->dev_seq + 1ULL;
        ctrl->dev_seq    = next;
        ctrl->gpu_slot   = slot;
        ctrl->gpu_nbytes = S_bytes;
        ctrl->gpu_op     = kRingOpRS4;
        ctrl->gpu_arg    = 0u;
        __threadfence_system();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(&ctrl->gpu_ready_seq), "l"(next) : "memory");
#else
        ctrl->gpu_ready_seq = next;
        __threadfence_system();
#endif
        uint32_t spins = 0u;
        for (;;) {
            uint64_t done = 0ULL;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(done) : "l"(&ctrl->cpu_done_seq) : "memory");
#else
            done = ctrl->cpu_done_seq;
            __threadfence_system();
#endif
            if (done >= next) { __threadfence_system(); break; }
            if ((spins & 63u) == 0u) {
                uint32_t flt = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(flt) : "l"(&ctrl->fault) : "memory");
#else
                flt = ctrl->fault;
#endif
                if (flt != 0u) break;
            }
            if (++spins >= 120000000u) {
                atomicOr_system(const_cast<uint32_t*>(&ctrl->fault), 1u);
                __threadfence_system();
                break;
            }
            if (spins > 8192u) __nanosleep(32u);
        }
    }
    __syncthreads();

    constexpr int kStr = 516;
    const int sub_row = threadIdx.x >> 7; // 0..1 (2 rows x 128 threads x 4 floats = 512 floats!)
    const int c4      = threadIdx.x & 127;
    for (int rbase = 0; rbase < MH; rbase += 2) {
        const int row = rbase + sub_row;
        if (row >= MH) continue;
        const float* p_loc = src_loc + static_cast<size_t>(row) * kStr;
        const uint4* r_cw  = recv_cw  + static_cast<size_t>(row) * 65ULL;
        const uint4* r_ccw = recv_ccw + static_cast<size_t>(row) * 65ULL;
        const uint4* r_opp = recv_opp + static_cast<size_t>(row) * 65ULL;

        const float l_loc = p_loc[kKvLoraRank];
        const float l_cw  = dcp_ld_f32_cv(reinterpret_cast<const float*>(r_cw  + 64));
        const float l_ccw = dcp_ld_f32_cv(reinterpret_cast<const float*>(r_ccw + 64));
        const float l_opp = dcp_ld_f32_cv(reinterpret_cast<const float*>(r_opp + 64));

        float lse0, lse1, lse2, lse3;
        if (rank == 0)      { lse0 = l_loc; lse1 = l_cw;  lse2 = l_opp; lse3 = l_ccw; }
        else if (rank == 1) { lse0 = l_ccw; lse1 = l_loc; lse2 = l_cw;  lse3 = l_opp; }
        else if (rank == 2) { lse0 = l_opp; lse1 = l_ccw; lse2 = l_loc; lse3 = l_cw;  }
        else                { lse0 = l_cw;  lse1 = l_opp; lse2 = l_ccw; lse3 = l_loc; }

        const float gm = fmaxf(fmaxf(lse0, lse1), fmaxf(lse2, lse3));
        float w0 = (lse0 > -1e37f) ? expf(lse0 - gm) : 0.0f;
        float w1 = (lse1 > -1e37f) ? expf(lse1 - gm) : 0.0f;
        float w2 = (lse2 > -1e37f) ? expf(lse2 - gm) : 0.0f;
        float w3 = (lse3 > -1e37f) ? expf(lse3 - gm) : 0.0f;
        const float sum = (w0 + w1) + (w2 + w3);
        const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        w0 *= inv; w1 *= inv; w2 *= inv; w3 *= inv;

        const float4 v_loc = *reinterpret_cast<const float4*>(p_loc + c4 * 4);
        const float4 v_cw  = dcp_ld_bf16x4_to_f4_cv(reinterpret_cast<const uint2*>(r_cw)  + c4);
        const float4 v_ccw = dcp_ld_bf16x4_to_f4_cv(reinterpret_cast<const uint2*>(r_ccw) + c4);
        const float4 v_opp = dcp_ld_bf16x4_to_f4_cv(reinterpret_cast<const uint2*>(r_opp) + c4);

        float4 u0, u1, u2, u3;
        if (rank == 0)      { u0 = v_loc; u1 = v_cw;  u2 = v_opp; u3 = v_ccw; }
        else if (rank == 1) { u0 = v_ccw; u1 = v_loc; u2 = v_cw;  u3 = v_opp; }
        else if (rank == 2) { u0 = v_opp; u1 = v_ccw; u2 = v_loc; u3 = v_cw;  }
        else                { u0 = v_cw;  u1 = v_opp; u2 = v_ccw; u3 = v_loc; }

        reinterpret_cast<uint2*>(o_lat_out + static_cast<size_t>(row) * kKvLoraRank)[c4] =
            dcp_combine_f4_lse_to_bf16x4(u0, u1, u2, u3, w0, w1, w2, w3);
    }
}

__global__ void __launch_bounds__(256, 4) k_stage_rs4_dcp_bf16_lse(
    void* __restrict__ dst_cw,
    void* __restrict__ dst_ccw,
    const float* __restrict__ src_cw,
    const float* __restrict__ src_ccw,
    const float* __restrict__ src_opp,
    size_t S_u4, size_t s0_u4
) {
    const size_t s1_u4 = S_u4 - s0_u4;
    const size_t n_cw  = S_u4 + s0_u4;
    const size_t n_ccw = S_u4 + s1_u4;
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n_cw) {
        const uint4 v = (i < S_u4)
            ? dcp_pack_row_u4(src_cw, static_cast<uint32_t>(i))
            : dcp_pack_row_u4(src_opp, static_cast<uint32_t>(i - S_u4));
        reinterpret_cast<uint4*>(dst_cw)[i] = v;
    }
    if (i < n_ccw) {
        const uint4 v = (i < S_u4)
            ? dcp_pack_row_u4(src_ccw, static_cast<uint32_t>(i))
            : dcp_pack_row_u4(src_opp, static_cast<uint32_t>(s0_u4 + (i - S_u4)));
        reinterpret_cast<uint4*>(dst_ccw)[i] = v;
    }
}

// Multi-CTA Bulk DCP=4 BF16-O + Exact FP32-LSE Rank-Ordered Combine (1 CTA = 128 threads = 1 row of 512!)
__global__ void __launch_bounds__(128, 4) k_dcp_combine_lse4_f32_to_bf16(
    const float* __restrict__ src_loc,  // [cur_rows, 516] FP32
    const uint4* __restrict__ recv_cw,  // [cur_rows, 65] uint4 (BF16 O + FP32 lse)
    const uint4* __restrict__ recv_ccw, // [cur_rows, 65] uint4
    const uint4* __restrict__ recv_opp, // [cur_rows, 65] uint4
    __nv_bfloat16* __restrict__ o_lat_out, // [cur_rows, 512] BF16
    int cur_rows, int rank
) {
    const int row = blockIdx.x;
    if (row >= cur_rows) return;
    constexpr int kStr = 516;
    const float* p_loc = src_loc  + static_cast<size_t>(row) * kStr;
    const uint4* r_cw  = recv_cw  + static_cast<size_t>(row) * 65ULL;
    const uint4* r_ccw = recv_ccw + static_cast<size_t>(row) * 65ULL;
    const uint4* r_opp = recv_opp + static_cast<size_t>(row) * 65ULL;

    __shared__ float sw[4];
    if (threadIdx.x == 0) {
        const float l_loc = p_loc[kKvLoraRank];
        const float l_cw  = dcp_ld_f32_cv(reinterpret_cast<const float*>(r_cw  + 64));
        const float l_ccw = dcp_ld_f32_cv(reinterpret_cast<const float*>(r_ccw + 64));
        const float l_opp = dcp_ld_f32_cv(reinterpret_cast<const float*>(r_opp + 64));
        float lse0, lse1, lse2, lse3;
        if (rank == 0)      { lse0 = l_loc; lse1 = l_cw;  lse2 = l_opp; lse3 = l_ccw; }
        else if (rank == 1) { lse0 = l_ccw; lse1 = l_loc; lse2 = l_cw;  lse3 = l_opp; }
        else if (rank == 2) { lse0 = l_opp; lse1 = l_ccw; lse2 = l_loc; lse3 = l_cw;  }
        else                { lse0 = l_cw;  lse1 = l_opp; lse2 = l_ccw; lse3 = l_loc; }
        const float gm = fmaxf(fmaxf(lse0, lse1), fmaxf(lse2, lse3));
        float w0 = (lse0 > -1e37f) ? expf(lse0 - gm) : 0.0f;
        float w1 = (lse1 > -1e37f) ? expf(lse1 - gm) : 0.0f;
        float w2 = (lse2 > -1e37f) ? expf(lse2 - gm) : 0.0f;
        float w3 = (lse3 > -1e37f) ? expf(lse3 - gm) : 0.0f;
        const float sum = (w0 + w1) + (w2 + w3);
        const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        sw[0] = w0 * inv; sw[1] = w1 * inv; sw[2] = w2 * inv; sw[3] = w3 * inv;
    }
    __syncthreads();
    const int c4 = threadIdx.x; // 0..127 (x4 floats = 512)
    const float4 v_loc = *reinterpret_cast<const float4*>(p_loc + c4 * 4);
    const float4 v_cw  = dcp_ld_bf16x4_to_f4_cv(reinterpret_cast<const uint2*>(r_cw)  + c4);
    const float4 v_ccw = dcp_ld_bf16x4_to_f4_cv(reinterpret_cast<const uint2*>(r_ccw) + c4);
    const float4 v_opp = dcp_ld_bf16x4_to_f4_cv(reinterpret_cast<const uint2*>(r_opp) + c4);
    float4 u0, u1, u2, u3;
    if (rank == 0)      { u0 = v_loc; u1 = v_cw;  u2 = v_opp; u3 = v_ccw; }
    else if (rank == 1) { u0 = v_ccw; u1 = v_loc; u2 = v_cw;  u3 = v_opp; }
    else if (rank == 2) { u0 = v_opp; u1 = v_ccw; u2 = v_loc; u3 = v_cw;  }
    else                { u0 = v_cw;  u1 = v_opp; u2 = v_ccw; u3 = v_loc; }
    reinterpret_cast<uint2*>(o_lat_out + static_cast<size_t>(row) * kKvLoraRank)[c4] =
        dcp_combine_f4_lse_to_bf16x4(u0, u1, u2, u3, sw[0], sw[1], sw[2], sw[3]);
}

// 1-Kernel CUDA-Graph-Safe 4-Rank BF16 AllReduce (<= 256 KiB, 16B aligned, exact FP32 ((r0+r1)+(r2+r3))!)
__global__ void __launch_bounds__(1024, 1) k_comm_ring_ar4_u4(
    void* __restrict__ d_send_dst,
    void* __restrict__ d_buf,
    const void* __restrict__ d_recv_cw,
    const void* __restrict__ d_recv_ccw,
    const void* __restrict__ d_recv_opp,
    size_t n_u4,
    int rank,
    CommRingCtrl* __restrict__ ctrl,
    uint32_t slot,
    uint32_t nbytes
) {
    uint4* sd       = reinterpret_cast<uint4*>(d_send_dst);
    uint4* buf4     = reinterpret_cast<uint4*>(d_buf);
    for (size_t i = threadIdx.x; i < n_u4; i += blockDim.x) {
        const uint4 v = buf4[i];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                     :: "l"(sd + i), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
#else
        sd[i] = v;
#endif
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint64_t next = ctrl->dev_seq + 1ULL;
        ctrl->dev_seq    = next;
        ctrl->gpu_slot   = slot;
        ctrl->gpu_nbytes = nbytes;
        ctrl->gpu_op     = kRingOpXchg;
        ctrl->gpu_arg    = 0u;
        __threadfence_system();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(&ctrl->gpu_ready_seq), "l"(next) : "memory");
#else
        ctrl->gpu_ready_seq = next;
        __threadfence_system();
#endif
        uint32_t spins = 0u;
        for (;;) {
            uint64_t done = 0ULL;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(done) : "l"(&ctrl->cpu_done_seq) : "memory");
#else
            done = ctrl->cpu_done_seq;
            __threadfence_system();
#endif
            if (done >= next) { __threadfence_system(); break; }
            if ((spins & 63u) == 0u) {
                uint32_t flt = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(flt) : "l"(&ctrl->fault) : "memory");
#else
                flt = ctrl->fault;
#endif
                if (flt != 0u) break;
            }
            if (++spins >= 120000000u) {
                atomicOr_system(const_cast<uint32_t*>(&ctrl->fault), 1u);
                __threadfence_system();
                break;
            }
            if (spins > 8192u) __nanosleep(32u);
        }
    }
    __syncthreads();
    const uint4* rcw  = reinterpret_cast<const uint4*>(d_recv_cw);
    const uint4* rccw = reinterpret_cast<const uint4*>(d_recv_ccw);
    const uint4* ropp = reinterpret_cast<const uint4*>(d_recv_opp);
    auto ld_cv = [](const uint4* p) -> uint4 {
        uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#else
        v = *p;
#endif
        return v;
    };
    auto add4 = [](uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3) -> uint32_t {
        float a = (__uint_as_float(u0 << 16) + __uint_as_float(u1 << 16)) +
                  (__uint_as_float(u2 << 16) + __uint_as_float(u3 << 16));
        float b = (__uint_as_float(u0 & 0xffff0000u) + __uint_as_float(u1 & 0xffff0000u)) +
                  (__uint_as_float(u2 & 0xffff0000u) + __uint_as_float(u3 & 0xffff0000u));
        __nv_bfloat162 out = __floats2bfloat162_rn(a, b);
        return *reinterpret_cast<const uint32_t*>(&out);
    };
    for (size_t i = threadIdx.x; i < n_u4; i += blockDim.x) {
        const uint4 loc = buf4[i];
        const uint4 cw  = ld_cv(rcw  + i);
        const uint4 ccw = ld_cv(rccw + i);
        const uint4 opp = ld_cv(ropp + i);
        uint4 r0, r1, r2, r3;
        if (rank == 0)      { r0 = loc; r1 = cw;  r2 = opp; r3 = ccw; }
        else if (rank == 1) { r0 = ccw; r1 = loc; r2 = cw;  r3 = opp; }
        else if (rank == 2) { r0 = opp; r1 = ccw; r2 = loc; r3 = cw;  }
        else                { r0 = cw;  r1 = opp; r2 = ccw; r3 = loc; }
        buf4[i] = make_uint4(
            add4(r0.x, r1.x, r2.x, r3.x),
            add4(r0.y, r1.y, r2.y, r3.y),
            add4(r0.z, r1.z, r2.z, r3.z),
            add4(r0.w, r1.w, r2.w, r3.w));
    }
}

// 1-Kernel CUDA-Graph-Safe 4-Rank AllGather (<= 256 KiB, 16B aligned, exact rank order [0, 1, 2, 3])!
__global__ void __launch_bounds__(1024, 1) k_comm_ring_ag4_u4(
    void* __restrict__ d_send_dst,
    const void* __restrict__ d_src,
    void* __restrict__ d_out_all,
    const void* __restrict__ d_recv_cw,
    const void* __restrict__ d_recv_ccw,
    const void* __restrict__ d_recv_opp,
    size_t n_u4,
    int rank,
    CommRingCtrl* __restrict__ ctrl,
    uint32_t slot,
    uint32_t nbytes
) {
    uint4* sd       = reinterpret_cast<uint4*>(d_send_dst);
    const uint4* ss = reinterpret_cast<const uint4*>(d_src);
    uint4* out_self = reinterpret_cast<uint4*>(d_out_all) + static_cast<size_t>(rank) * n_u4;
    const bool copy_self = (out_self != ss);
    for (size_t i = threadIdx.x; i < n_u4; i += blockDim.x) {
        const uint4 v = ss[i];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                     :: "l"(sd + i), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
#else
        sd[i] = v;
#endif
        if (copy_self) out_self[i] = v;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint64_t next = ctrl->dev_seq + 1ULL;
        ctrl->dev_seq    = next;
        ctrl->gpu_slot   = slot;
        ctrl->gpu_nbytes = nbytes;
        ctrl->gpu_op     = kRingOpXchg;
        ctrl->gpu_arg    = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(&ctrl->gpu_ready_seq), "l"(next) : "memory");
#else
        __threadfence_system();
        ctrl->gpu_ready_seq = next;
        __threadfence_system();
#endif
        uint32_t spins = 0u;
        for (;;) {
            uint64_t done = 0ULL;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(done) : "l"(&ctrl->cpu_done_seq) : "memory");
            if (done >= next) break;
#else
            done = ctrl->cpu_done_seq;
            __threadfence_system();
            if (done >= next) {
                __threadfence_system();
                break;
            }
#endif
            if ((spins & 63u) == 0u) {
                uint32_t flt = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(flt) : "l"(&ctrl->fault) : "memory");
#else
                flt = ctrl->fault;
#endif
                if (flt != 0u) break;
            }
            if (++spins >= 120000000u) {
                atomicOr_system(const_cast<uint32_t*>(&ctrl->fault), 1u);
                __threadfence_system();
                break;
            }
            if (spins > 8192u) __nanosleep(32u);
        }
    }
    __syncthreads();
    uint4* out_cw  = reinterpret_cast<uint4*>(d_out_all) + static_cast<size_t>((rank + 1) & 3) * n_u4;
    uint4* out_ccw = reinterpret_cast<uint4*>(d_out_all) + static_cast<size_t>((rank + 3) & 3) * n_u4;
    uint4* out_opp = reinterpret_cast<uint4*>(d_out_all) + static_cast<size_t>((rank + 2) & 3) * n_u4;
    const uint4* rcw  = reinterpret_cast<const uint4*>(d_recv_cw);
    const uint4* rccw = reinterpret_cast<const uint4*>(d_recv_ccw);
    const uint4* ropp = reinterpret_cast<const uint4*>(d_recv_opp);
    auto ld_cv = [](const uint4* p) -> uint4 {
        uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#else
        v = *p;
#endif
        return v;
    };
    for (size_t i = threadIdx.x; i < n_u4; i += blockDim.x) {
        out_cw[i]  = ld_cv(rcw  + i);
        out_ccw[i] = ld_cv(rccw + i);
        out_opp[i] = ld_cv(ropp + i);
    }
}

// Wave-10C + PR #46 (credit @Blackwellboy): 1-Kernel Zero-Host-Sync Raw Byte Exchange for In-Graph DSpark Markov
template <bool GuardFault>
__global__ void __launch_bounds__(256, 1) k_comm_ring_xchg_raw_u4(
    void* __restrict__ d_send_dst,
    const void* __restrict__ d_src,
    void* __restrict__ d_peer_dst,
    const void* __restrict__ d_recv_src,
    size_t n_u4,
    CommRingCtrl* __restrict__ ctrl,
    uint32_t slot,
    uint32_t nbytes
) {
    if (d_send_dst != nullptr && d_src != nullptr) {
        uint4* sd = reinterpret_cast<uint4*>(d_send_dst);
        const uint4* ss = reinterpret_cast<const uint4*>(d_src);
        for (size_t i = threadIdx.x; i < n_u4; i += blockDim.x) {
            const uint4 v = ss[i];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                         :: "l"(sd + i), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
#else
            sd[i] = v;
#endif
        }
    }
    __syncthreads();
    int fault = 0;
    if (threadIdx.x == 0) {
        const uint64_t next = ctrl->dev_seq + 1ULL;
        ctrl->dev_seq    = next;
        ctrl->gpu_slot   = slot;
        ctrl->gpu_nbytes = nbytes;
        ctrl->gpu_op     = kRingOpXchg;
        ctrl->gpu_arg    = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(&ctrl->gpu_ready_seq), "l"(next) : "memory");
#else
        __threadfence_system();
        ctrl->gpu_ready_seq = next;
        __threadfence_system();
#endif
        uint32_t spins = 0u;
        for (;;) {
            uint64_t done = 0ULL;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(done) : "l"(&ctrl->cpu_done_seq) : "memory");
            if (done >= next) break;
#else
            done = ctrl->cpu_done_seq;
            __threadfence_system();
            if (done >= next) {
                __threadfence_system();
                break;
            }
#endif
            if ((spins & 63u) == 0u) {
                uint32_t flt = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(flt) : "l"(&ctrl->fault) : "memory");
#else
                flt = ctrl->fault;
#endif
                if (flt != 0u) { fault = 1; break; }
            }
            if (++spins >= 120000000u) {
                atomicOr_system(const_cast<uint32_t*>(&ctrl->fault), 1u);
                __threadfence_system();
                fault = 1;
                break;
            }
            if (spins > 8192u) __nanosleep(32u);
        }
    }
    if constexpr (GuardFault) {
        if (__syncthreads_or(fault)) return;
    } else {
        __syncthreads();
    }
    if (d_peer_dst != nullptr && d_recv_src != nullptr) {
        uint4* pd = reinterpret_cast<uint4*>(d_peer_dst);
        const uint4* rs = reinterpret_cast<const uint4*>(d_recv_src);
        for (size_t i = threadIdx.x; i < n_u4; i += blockDim.x) {
            uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(rs + i));
#else
            v = rs[i];
#endif
            pd[i] = v;
        }
    }
}

__global__ void __launch_bounds__(32, 1) k_comm_ring_wait(
    CommRingCtrl* __restrict__ ctrl
) {
    const uint64_t want = ctrl->dev_seq;
    uint32_t spins = 0u;
    for (;;) {
        uint64_t done = 0ULL;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(done) : "l"(&ctrl->cpu_done_seq) : "memory");
        if (done >= want) return;
#else
        done = ctrl->cpu_done_seq;
        __threadfence_system();
        if (done >= want) {
            __threadfence_system();
            return;
        }
#endif
        if ((spins & 63u) == 0u) {
            uint32_t flt = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(flt) : "l"(&ctrl->fault) : "memory");
#else
            flt = ctrl->fault;
#endif
            if (flt != 0u) return;
        }
        if (++spins >= 120000000u) {
            atomicOr_system(const_cast<uint32_t*>(&ctrl->fault), 1u);
            __threadfence_system();
            return;
        }
        if (spins > 8192u) __nanosleep(32u);
    }
}

} // namespace

void DirectComm::ring_signal_gpu(int slot, size_t nbytes, cudaStream_t stream) {
    if (!ring_active_ || !d_ring_ctrl_) return;
    cudaStreamCaptureStatus cst = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cst) == cudaSuccess && cst != cudaStreamCaptureStatusNone) {
        ++capture_ring_ops_;
    } else {
        ++ring_expected_seq_;
    }
    k_comm_ring_signal<<<1, 1, 0, stream>>>(
        static_cast<CommRingCtrl*>(d_ring_ctrl_),
        static_cast<uint32_t>(slot),
        static_cast<uint32_t>(nbytes));
}

void DirectComm::ring_wait_gpu(cudaStream_t stream) {
    if (!ring_active_ || !d_ring_ctrl_) return;
    k_comm_ring_wait<<<1, 1, 0, stream>>>(static_cast<CommRingCtrl*>(d_ring_ctrl_));
}

void DirectComm::ring_exchange_raw(const void* d_local, void* d_peer, size_t nbytes, cudaStream_t stream) {
    if (world_size_ <= 1 || nbytes == 0) return;
    if (!ring_active_ || !d_ring_ctrl_ || (nbytes & 15ULL) != 0ULL || nbytes > buf_bytes_) {
        die("DirectComm::ring_exchange_raw requires active RoCE ring & 16B-aligned nbytes");
    }
    const int slot = next_slot_ & 1;
    next_slot_ ^= 1;
    cudaStreamCaptureStatus cst = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cst) == cudaSuccess && cst != cudaStreamCaptureStatusNone) {
        ++capture_ring_ops_;
    } else {
        ++ring_expected_seq_;
    }
    const int n_th = (nbytes <= 512ULL) ? 32 : 256;
    if (world_size_ == 4) {
        k_comm_ring_xchg_raw_u4<true><<<1, n_th, 0, stream>>>(
            d_send_[slot], d_local, d_peer, d_recv_[slot], nbytes >> 4,
            static_cast<CommRingCtrl*>(d_ring_ctrl_),
            static_cast<uint32_t>(slot), static_cast<uint32_t>(nbytes));
    } else {
        k_comm_ring_xchg_raw_u4<false><<<1, n_th, 0, stream>>>(
            d_send_[slot], d_local, d_peer, d_recv_[slot], nbytes >> 4,
            static_cast<CommRingCtrl*>(d_ring_ctrl_),
            static_cast<uint32_t>(slot), static_cast<uint32_t>(nbytes));
    }
    stats_.allreduce_calls++;
    stats_.allreduce_bytes += nbytes;
}

void DirectComm::allreduce_bf16_inplace(__nv_bfloat16* d_buf, size_t count, cudaStream_t stream) {
    if (world_size_ <= 1 || count == 0) return;
    if (is_pcie_p2p()) {
        pcie_detail::allreduce_bf16_inplace(*pcie_group_, rank_, d_buf, count, stream);
        stats_.allreduce_calls++;
        stats_.allreduce_bytes += count * sizeof(__nv_bfloat16);
        return;
    }
    const size_t total_bytes = count * sizeof(__nv_bfloat16);
    const size_t max_elems = buf_bytes_ / sizeof(__nv_bfloat16);

    // 4x DGX Spark Switchless 2-Hop RoCEv2 Ring (100% CUDA-Graph safe, 0-ULP fixed rank order!)
    if (is_roce_tp4()) {
        if (!ring_active_ || !d_ring_ctrl_) die("RoceTp4 requires active host-proxy RoCE ring");
        // Wave 4A: Exact 0-ULP BF16 RS4 + AG4 for >= 512 KiB (1.71x fewer wire bytes & 4x less reduce work!)
        {
            cudaStreamCaptureStatus cst_rs = cudaStreamCaptureStatusNone;
            const bool is_cap = (cudaStreamIsCapturing(stream, &cst_rs) == cudaSuccess &&
                                 cst_rs != cudaStreamCaptureStatusNone);
            if (!is_cap && total_bytes >= 524288ULL && (count & 31ULL) == 0ULL &&
                (reinterpret_cast<uintptr_t>(d_buf) & 15ULL) == 0ULL) {
                const size_t q = count >> 2;
                reduce_scatter_bf16(d_buf, d_buf + static_cast<size_t>(rank_) * q, q, stream);
                allgather_bytes_gpu(d_buf + static_cast<size_t>(rank_) * q, d_buf, q * sizeof(__nv_bfloat16), stream);
                return;
            }
        }
        for (size_t off = 0; off < count; off += max_elems) {
            const size_t cur = std::min(max_elems, count - off);
            const size_t nbytes = cur * sizeof(__nv_bfloat16);
            const int slot = next_slot_ & 1;
            next_slot_ ^= 1;
            cudaStreamCaptureStatus cst = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(stream, &cst) == cudaSuccess && cst != cudaStreamCaptureStatusNone) {
                ++capture_ring_ops_;
            } else {
                ++ring_expected_seq_;
            }
            const bool aligned16 = ((nbytes & 15ULL) == 0ULL &&
                                    (reinterpret_cast<uintptr_t>(d_buf + off) & 15ULL) == 0ULL);
            if (aligned16 && nbytes <= 262144ULL) {
                const int n_th = (nbytes <= 32768ULL) ? 256 : 1024;
                k_comm_ring_ar4_u4<<<1, n_th, 0, stream>>>(
                    d_send_[slot], d_buf + off,
                    d_tp4_recv_[slot][0], d_tp4_recv_[slot][1], d_tp4_recv_[slot][2],
                    nbytes >> 4, rank_,
                    static_cast<CommRingCtrl*>(d_ring_ctrl_),
                    static_cast<uint32_t>(slot), static_cast<uint32_t>(nbytes));
                continue;
            }
            if (aligned16) {
                const size_t n_u4 = nbytes >> 4;
                k_copy_u4_to_nic<<<static_cast<int>((n_u4 + 255ULL) / 256ULL), 256, 0, stream>>>(
                    d_send_[slot], d_buf + off, n_u4);
            } else {
                CUDA_CHECK(cudaMemcpyAsync(d_send_[slot], d_buf + off, nbytes, cudaMemcpyDeviceToDevice, stream));
            }
            k_comm_ring_xchg_u4<<<1, 32, 0, stream>>>(
                nullptr, nullptr, 0,
                static_cast<CommRingCtrl*>(d_ring_ctrl_),
                static_cast<uint32_t>(slot), static_cast<uint32_t>(nbytes), kRingOpXchg);
            const int grid = static_cast<int>(((cur + 3ULL) / 4ULL + 255ULL) / 256ULL);
            k_reduce_bf16_quad_ordered<<<grid, 256, 0, stream>>>(
                d_buf + off,
                static_cast<const __nv_bfloat16*>(d_tp4_recv_[slot][0]),
                static_cast<const __nv_bfloat16*>(d_tp4_recv_[slot][1]),
                static_cast<const __nv_bfloat16*>(d_tp4_recv_[slot][2]),
                cur, rank_);
        }
        stats_.allreduce_calls++;
        stats_.allreduce_bytes += total_bytes;
        return;
    }

    // CUDA-Graph-safe GPU-Direct Host-Proxy RoCE Ring path for decode/verify/DSpark buffers (<= 4 MiB, covers M<=256!)
    if (ring_active_ && total_bytes <= (4ULL << 20) && total_bytes <= buf_bytes_) {
        const int slot = next_slot_ & 1;
        next_slot_ ^= 1;
        cudaStreamCaptureStatus cst = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cst) == cudaSuccess && cst != cudaStreamCaptureStatusNone) {
            ++capture_ring_ops_;
        } else {
            ++ring_expected_seq_;
        }
        if (d_send_[slot] != nullptr && (total_bytes & 15ULL) == 0ULL &&
            (reinterpret_cast<uintptr_t>(d_buf) & 15ULL) == 0ULL && total_bytes <= 32768ULL) {
            k_comm_ring_xchg_u4<<<1, 256, 0, stream>>>(
                d_send_[slot], d_buf, total_bytes >> 4,
                static_cast<CommRingCtrl*>(d_ring_ctrl_),
                static_cast<uint32_t>(slot), static_cast<uint32_t>(total_bytes));
        } else {
            if (d_send_[slot] != nullptr && (total_bytes & 15ULL) == 0ULL &&
                (reinterpret_cast<uintptr_t>(d_buf) & 15ULL) == 0ULL) {
                const size_t n_u4 = total_bytes >> 4;
                k_copy_u4_to_nic<<<static_cast<int>((n_u4 + 255ULL) / 256ULL), 256, 0, stream>>>(d_send_[slot], d_buf, n_u4);
            } else {
                CUDA_CHECK(cudaMemcpyAsync(d_send_[slot], d_buf, total_bytes, cudaMemcpyDeviceToDevice, stream));
            }
            k_comm_ring_xchg_u4<<<1, 32, 0, stream>>>(
                nullptr, nullptr, 0,
                static_cast<CommRingCtrl*>(d_ring_ctrl_),
                static_cast<uint32_t>(slot), static_cast<uint32_t>(total_bytes));
        }
        const int grid = static_cast<int>(((count + 3ULL) / 4ULL + 255ULL) / 256ULL);
        k_reduce_bf16_pair_ordered<<<grid, 256, 0, stream>>>(
            d_buf, static_cast<const __nv_bfloat16*>(d_recv_[slot]), count, rank_);
        stats_.allreduce_calls++;
        stats_.allreduce_bytes += total_bytes;
        return;
    }

    // 2-chunk pipelined dual-rail RDMA for bulk prefill (>= 2 MiB): overlaps copy + reduce behind 400GbE wire!
    if (total_bytes >= (2ULL << 20) && count <= max_elems * 2ULL && (count & 15ULL) == 0ULL && pipe_ev_[0] && pipe_ev_[1]) {
        const int base_slot = (next_slot_ & 1) * 2;
        next_slot_ ^= 1;
        const size_t c0 = (count / 2ULL) & ~15ULL;
        const size_t c1 = count - c0;
        const size_t b0 = c0 * sizeof(__nv_bfloat16);
        const size_t b1 = c1 * sizeof(__nv_bfloat16);
        auto ev0 = static_cast<cudaEvent_t>(pipe_ev_[0]);
        auto ev1 = static_cast<cudaEvent_t>(pipe_ev_[1]);

        stage_d2h_fast(d_send_[base_slot + 0], h_send_[base_slot + 0], d_buf, b0, stream);
        CUDA_CHECK(cudaEventRecord(ev0, stream));
        stage_d2h_fast(d_send_[base_slot + 1], h_send_[base_slot + 1], d_buf + c0, b1, stream);
        CUDA_CHECK(cudaEventRecord(ev1, stream));

        CUDA_CHECK(cudaEventSynchronize(ev0));
        if (!rdma_exchange_pinned(base_slot + 0, b0)) {
            die("DirectComm::allreduce_bf16_inplace pipelined RDMA chunk 0 failed");
        }
        const int g0 = static_cast<int>(((c0 + 3ULL) / 4ULL + 255ULL) / 256ULL);
        k_reduce_bf16_pair_ordered<<<g0, 256, 0, stream>>>(
            d_buf, static_cast<const __nv_bfloat16*>(d_recv_[base_slot + 0]), c0, rank_);

        CUDA_CHECK(cudaEventSynchronize(ev1));
        if (!rdma_exchange_pinned(base_slot + 1, b1)) {
            die("DirectComm::allreduce_bf16_inplace pipelined RDMA chunk 1 failed");
        }
        const int g1 = static_cast<int>(((c1 + 3ULL) / 4ULL + 255ULL) / 256ULL);
        k_reduce_bf16_pair_ordered<<<g1, 256, 0, stream>>>(
            d_buf + c0, static_cast<const __nv_bfloat16*>(d_recv_[base_slot + 1]), c1, rank_);

        stats_.allreduce_calls++;
        stats_.allreduce_bytes += total_bytes;
        return;
    }

    for (size_t off = 0; off < count; off += max_elems) {
        const size_t cur = std::min(max_elems, count - off);
        const size_t nbytes = cur * sizeof(__nv_bfloat16);
        const int slot = next_slot_;
        next_slot_ = (next_slot_ + 1) % kRoceSlots;

        stage_d2h_fast(d_send_[slot], h_send_[slot], d_buf + off, nbytes, stream);
        sync_stream_or_event(pipe_ev_[0], stream);
        if (!rdma_exchange_pinned(slot, nbytes)) {
            die("DirectComm::allreduce_bf16_inplace RDMA exchange failed");
        }
        const int grid = static_cast<int>(((cur + 3ULL) / 4ULL + 255ULL) / 256ULL);
        k_reduce_bf16_pair_ordered<<<grid, 256, 0, stream>>>(
            d_buf + off, static_cast<const __nv_bfloat16*>(d_recv_[slot] ? d_recv_[slot] : h_recv_[slot]), cur, rank_);
        stats_.allreduce_calls++;
        stats_.allreduce_bytes += nbytes;
    }
}

bool DirectComm::allreduce_add_rmsnorm_bf16_m1(
    __nv_bfloat16* d_h,
    const __nv_bfloat16* d_branch,
    const __nv_bfloat16* d_norm_w,
    __nv_bfloat16* d_norm_out,
    float eps,
    cudaStream_t stream,
    __half* d_norm_fp16)
{
    if (!is_roce_tp4() || !ring_active_ || !d_ring_ctrl_) return false;
    const int slot = next_slot_ & 1;
    next_slot_ ^= 1;
    cudaStreamCaptureStatus cst = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cst) == cudaSuccess && cst != cudaStreamCaptureStatusNone) {
        ++capture_ring_ops_;
    } else {
        ++ring_expected_seq_;
    }
    static const bool use_mxfp8 = []() {
        const char* e = std::getenv("GLM54_AR_M1_MXFP8");
        // Wave G6b: Exact BF16 (61 regs) beats MXFP8 (128 regs) by -0.62 ms/tok on M=1 AR + 0-ULP exact!
        return (e && *e) ? (std::atoi(e) != 0) : false;
    }();
    if (use_mxfp8 && d_norm_fp16 == nullptr) {
        k_comm_ring_ar4_add_rmsnorm_m1_mxfp8<<<1, 192, 0, stream>>>(
            d_send_[slot], d_h, d_branch,
            d_tp4_recv_[slot][0], d_tp4_recv_[slot][1], d_tp4_recv_[slot][2],
            d_norm_w, d_norm_out, eps, rank_,
            static_cast<CommRingCtrl*>(d_ring_ctrl_), static_cast<uint32_t>(slot));
        stats_.allreduce_calls++;
        stats_.allreduce_bytes += static_cast<size_t>(kHiddenSize) + static_cast<size_t>(kHiddenSize / 32);
        return true;
    }
    static const bool extra_fence = []() {
        const char* e = std::getenv("GLM54_RING_FENCE");
        return (e && *e) ? (std::atoi(e) != 0) : false;
    }();
    if (extra_fence) {
        k_comm_ring_ar4_add_rmsnorm_m1<true><<<1, 256, 0, stream>>>(
            d_send_[slot], d_h, d_branch,
            d_tp4_recv_[slot][0], d_tp4_recv_[slot][1], d_tp4_recv_[slot][2],
            d_norm_w, d_norm_out, d_norm_fp16, eps, rank_,
            static_cast<CommRingCtrl*>(d_ring_ctrl_), static_cast<uint32_t>(slot));
    } else {
        k_comm_ring_ar4_add_rmsnorm_m1<false><<<1, 256, 0, stream>>>(
            d_send_[slot], d_h, d_branch,
            d_tp4_recv_[slot][0], d_tp4_recv_[slot][1], d_tp4_recv_[slot][2],
            d_norm_w, d_norm_out, d_norm_fp16, eps, rank_,
            static_cast<CommRingCtrl*>(d_ring_ctrl_), static_cast<uint32_t>(slot));
    }
    stats_.allreduce_calls++;
    stats_.allreduce_bytes += static_cast<size_t>(kHiddenSize) * sizeof(__nv_bfloat16);
    return true;
}

bool DirectComm::allreduce_add_rmsnorm_bf16_small_m(
    __nv_bfloat16* d_h,
    const __nv_bfloat16* d_branch,
    const __nv_bfloat16* d_norm_w,
    __nv_bfloat16* d_norm_out,
    int M,
    float eps,
    cudaStream_t stream,
    __half* d_norm_fp16)
{
    if (M < 2 || M > 64 || !is_roce_tp4() || !ring_active_ || !d_ring_ctrl_) return false;
    const int slot = next_slot_ & 1;
    next_slot_ ^= 1;
    cudaStreamCaptureStatus cst = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cst) == cudaSuccess && cst != cudaStreamCaptureStatusNone) {
        ++capture_ring_ops_;
    } else {
        ++ring_expected_seq_;
    }
    static const bool use_mxfp8 = []() {
        const char* e = std::getenv("GLM54_AR_SMALL_MXFP8");
        // Wave G6c.4: Default exact 0-ULP BF16 (faster AND 0-ULP bit-exact parity with M=1!)
        return (e && *e) ? (std::atoi(e) != 0) : false;
    }();
    static const bool use_mcta = []() {
        const char* e = std::getenv("GLM54_AR_SMALL_MCTA");
        return (e && *e) ? (std::atoi(e) != 0) : true;
    }();
    if (use_mxfp8 && d_norm_fp16 == nullptr) {
        const size_t nbytes = static_cast<size_t>(M) * (kHiddenSize + (kHiddenSize >> 5));
        k_comm_stage_mxfp8_rows_wt<<<M, 192, 0, stream>>>(d_send_[slot], d_branch);
        k_comm_ring_xchg_u4<<<1, 32, 0, stream>>>(
            nullptr, nullptr, 0, static_cast<CommRingCtrl*>(d_ring_ctrl_),
            static_cast<uint32_t>(slot), static_cast<uint32_t>(nbytes), kRingOpXchg);
        k_comm_reduce_mxfp8_rows<true><<<M, 192, 0, stream>>>(
            d_h, d_send_[slot],
            d_tp4_recv_[slot][0], d_tp4_recv_[slot][1], d_tp4_recv_[slot][2],
            d_norm_w, d_norm_out, eps, rank_);
        stats_.allreduce_calls++;
        stats_.allreduce_bytes += nbytes;
        return true;
    }
    const size_t nbytes = static_cast<size_t>(M) * kHiddenSize * sizeof(__nv_bfloat16);
    if (use_mcta && d_ring_bar_ != nullptr && M <= 32) {
        k_comm_ring_ar4_add_rmsnorm_mcta<<<M, 256, 0, stream>>>(
            d_send_[slot], d_h, d_branch,
            d_tp4_recv_[slot][0], d_tp4_recv_[slot][1], d_tp4_recv_[slot][2],
            d_norm_w, d_norm_out, d_norm_fp16, M, eps, rank_,
            static_cast<CommRingCtrl*>(d_ring_ctrl_), d_ring_bar_, static_cast<uint32_t>(slot));
        stats_.allreduce_calls++;
        stats_.allreduce_bytes += nbytes;
        return true;
    }
    k_comm_stage_bf16_rows_wt<<<M, 256, 0, stream>>>(d_send_[slot], d_branch, kHiddenSize >> 3);
    k_comm_ring_xchg_u4<<<1, 32, 0, stream>>>(
        nullptr, nullptr, 0, static_cast<CommRingCtrl*>(d_ring_ctrl_),
        static_cast<uint32_t>(slot), static_cast<uint32_t>(nbytes), kRingOpXchg);
    k_comm_reduce_add_rmsnorm_bf16_rows<<<M, 256, 0, stream>>>(
        d_h, d_branch,
        d_tp4_recv_[slot][0], d_tp4_recv_[slot][1], d_tp4_recv_[slot][2],
        d_norm_w, d_norm_out, d_norm_fp16, eps, rank_);
    stats_.allreduce_calls++;
    stats_.allreduce_bytes += nbytes;
    return true;
}

bool DirectComm::allreduce_bf16_mxfp8_small(__nv_bfloat16* d_buf, int M, cudaStream_t stream, bool force_mxfp8) {
    if (M < 1 || M > 64 || !is_roce_tp4() || !ring_active_ || !d_ring_ctrl_) return false;
    const int slot = next_slot_ & 1;
    next_slot_ ^= 1;
    cudaStreamCaptureStatus cst = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cst) == cudaSuccess && cst != cudaStreamCaptureStatusNone) {
        ++capture_ring_ops_;
    } else {
        ++ring_expected_seq_;
    }
    static const bool env_mxfp8 = []() {
        const char* e = std::getenv("GLM54_AR_SMALL_MXFP8");
        return (e && *e) ? (std::atoi(e) != 0) : false;
    }();
    if (force_mxfp8 || env_mxfp8) {
        const size_t nbytes = static_cast<size_t>(M) * (kHiddenSize + (kHiddenSize >> 5));
        k_comm_stage_mxfp8_rows_wt<<<M, 192, 0, stream>>>(d_send_[slot], d_buf);
        k_comm_ring_xchg_u4<<<1, 32, 0, stream>>>(
            nullptr, nullptr, 0, static_cast<CommRingCtrl*>(d_ring_ctrl_),
            static_cast<uint32_t>(slot), static_cast<uint32_t>(nbytes), kRingOpXchg);
        k_comm_reduce_mxfp8_rows<false><<<M, 192, 0, stream>>>(
            d_buf, d_send_[slot],
            d_tp4_recv_[slot][0], d_tp4_recv_[slot][1], d_tp4_recv_[slot][2],
            nullptr, nullptr, 0.0f, rank_);
        stats_.allreduce_calls++;
        stats_.allreduce_bytes += nbytes;
        return true;
    }
    const size_t nbytes = static_cast<size_t>(M) * kHiddenSize * sizeof(__nv_bfloat16);
    k_comm_stage_bf16_rows_wt<<<M, 256, 0, stream>>>(d_send_[slot], d_buf, kHiddenSize >> 3);
    k_comm_ring_xchg_u4<<<1, 32, 0, stream>>>(
        nullptr, nullptr, 0, static_cast<CommRingCtrl*>(d_ring_ctrl_),
        static_cast<uint32_t>(slot), static_cast<uint32_t>(nbytes), kRingOpXchg);
    k_comm_reduce_bf16_rows_inplace<<<M, 256, 0, stream>>>(
        d_buf,
        d_tp4_recv_[slot][0], d_tp4_recv_[slot][1], d_tp4_recv_[slot][2],
        rank_);
    stats_.allreduce_calls++;
    stats_.allreduce_bytes += nbytes;
    return true;
}

bool DirectComm::allgather_qkv_norm_rope_cache_small_m(
    const __nv_bfloat16* d_qkv_shard,
    const __nv_bfloat16* d_q_norm,
    const __nv_bfloat16* d_kv_norm,
    __nv_bfloat16* d_q_resid,
    __nv_bfloat16* d_kv_cache_bank,
    const int32_t* d_pos_1d,
    int M,
    bool is_ring_swa,
    cudaStream_t stream,
    int dcp_rank,
    int dcp_world,
    const int32_t* d_kv_slot,
    __half* d_q_resid_fp16)
{
    if (M < 2 || M > 64 || !is_roce_tp4() || !ring_active_ || !d_ring_ctrl_) return false;
    const int slot = next_slot_ & 1;
    next_slot_ ^= 1;
    cudaStreamCaptureStatus cst = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cst) == cudaSuccess && cst != cudaStreamCaptureStatusNone) {
        ++capture_ring_ops_;
    } else {
        ++ring_expected_seq_;
    }
    constexpr int kShardU4 = (kQKvFusedDim / 4) / 8; // 82
    const size_t nbytes = static_cast<size_t>(M) * (kQKvFusedDim / 4) * sizeof(__nv_bfloat16);
    static const bool use_mcta = []() {
        const char* e = std::getenv("GLM54_AR_SMALL_MCTA");
        return (e && *e) ? (std::atoi(e) != 0) : true;
    }();
    if (use_mcta && d_ring_bar_ != nullptr && M <= 32) {
        k_comm_ring_ag4_qkv_nr_mcta<<<M, 256, 0, stream>>>(
            d_send_[slot], d_qkv_shard,
            d_tp4_recv_[slot][0], d_tp4_recv_[slot][1], d_tp4_recv_[slot][2],
            d_q_norm, d_kv_norm, d_q_resid, d_q_resid_fp16, d_kv_cache_bank, d_pos_1d, d_kv_slot,
            M, is_ring_swa, rank_, dcp_rank, dcp_world,
            static_cast<CommRingCtrl*>(d_ring_ctrl_), d_ring_bar_, static_cast<uint32_t>(slot));
        stats_.allgather_calls++;
        stats_.allgather_bytes += nbytes;
        return true;
    }
    k_comm_stage_bf16_rows_wt<<<M, 256, 0, stream>>>(d_send_[slot], d_qkv_shard, kShardU4);
    k_comm_ring_xchg_u4<<<1, 32, 0, stream>>>(
        nullptr, nullptr, 0, static_cast<CommRingCtrl*>(d_ring_ctrl_),
        static_cast<uint32_t>(slot), static_cast<uint32_t>(nbytes), kRingOpXchg);
    k_comm_ag4_qkv_nr_rows<<<M, 256, 0, stream>>>(
        d_qkv_shard,
        d_tp4_recv_[slot][0], d_tp4_recv_[slot][1], d_tp4_recv_[slot][2],
        d_q_norm, d_kv_norm, d_q_resid, d_q_resid_fp16, d_kv_cache_bank, d_pos_1d, d_kv_slot,
        is_ring_swa, rank_, dcp_rank, dcp_world);
    stats_.allgather_calls++;
    stats_.allgather_bytes += nbytes;
    return true;
}

bool DirectComm::allgather_qkv_norm_rope_cache_bulk(
    const __nv_bfloat16* d_qkv_shard,
    const __nv_bfloat16* d_q_norm,
    const __nv_bfloat16* d_kv_norm,
    __nv_bfloat16* d_q_resid,
    __nv_bfloat16* d_kv_cache_bank,
    const int32_t* d_pos_1d,
    int M,
    bool is_ring_swa,
    cudaStream_t stream,
    int dcp_rank,
    int dcp_world,
    __nv_bfloat16* d_swa_linear,
    int swa_linear_base)
{
    static const bool env_bulk_qkv = []() {
        const char* e = std::getenv("GLM54_PF_QKV_FUSE");
        return (e && *e) ? (std::atoi(e) != 0) : true;
    }();
    cudaStreamCaptureStatus cst = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(stream, &cst) == cudaSuccess && cst != cudaStreamCaptureStatusNone);
    if (!env_bulk_qkv || M < 64 || !is_roce_tp4() || !ring_active_ || !d_ring_ctrl_ || capturing) {
        return false;
    }
    constexpr int kShardElems = kQKvFusedDim / 4; // 656 BF16
    constexpr int kShardU4    = kShardElems / 8;  // 82 uint4
    constexpr size_t kRowB    = static_cast<size_t>(kShardElems) * sizeof(__nv_bfloat16); // 1312 B
    const int max_rows_slot   = static_cast<int>(buf_bytes_ / kRowB);
    if (max_rows_slot < 64) return false;

    auto* ctrl = static_cast<CommRingCtrl*>(d_ring_ctrl_);
    // 2-Chunk GPU/NIC Pipelined Ping-Pong for M >= 512 (overlaps GPU stage & unpack behind ConnectX-7 wire!)
    const int cap_chunk = std::min(max_rows_slot, std::max(256, (M >= 512) ? ((M + 1) / 2) : M));
    const int n_chunks  = (M + cap_chunk - 1) / cap_chunk;
    if (n_chunks >= 2) {
        const int sA = next_slot_ & 1;
        const int sB = sA ^ 1;
        auto stage_c = [&](int off_m, int cur_m, int sl) {
            k_comm_stage_bf16_rows_wt<<<cur_m, 256, 0, stream>>>(
                d_send_[sl], d_qkv_shard + static_cast<size_t>(off_m) * kShardElems, kShardU4);
        };
        auto unpack_c = [&](int off_m, int cur_m, int sl) {
            k_comm_ag4_qkv_nr_rows<<<cur_m, 256, 0, stream>>>(
                d_qkv_shard + static_cast<size_t>(off_m) * kShardElems,
                d_tp4_recv_[sl][0], d_tp4_recv_[sl][1], d_tp4_recv_[sl][2],
                d_q_norm, d_kv_norm,
                d_q_resid + static_cast<size_t>(off_m) * kQLoraRank, nullptr,
                d_kv_cache_bank, d_pos_1d + off_m, nullptr,
                is_ring_swa, rank_, dcp_rank, dcp_world,
                d_swa_linear, swa_linear_base);
        };
        for (int c = 0; c < n_chunks; c += 2) {
            const int off0 = c * cap_chunk;
            const int m0   = std::min(cap_chunk, M - off0);
            if (c + 1 < n_chunks) {
                const int off1 = (c + 1) * cap_chunk;
                const int m1   = std::min(cap_chunk, M - off1);
                ring_expected_seq_ += 2ULL;
                stage_c(off0, m0, sA);
                k_comm_ring_pipe_trigger<<<1, 32, 0, stream>>>(ctrl, static_cast<uint32_t>(sA), static_cast<uint32_t>(m0 * kRowB), kRingOpXchg);
                stage_c(off1, m1, sB);
                k_comm_ring_pipe_wait<<<1, 32, 0, stream>>>(ctrl);
                k_comm_ring_pipe_trigger<<<1, 32, 0, stream>>>(ctrl, static_cast<uint32_t>(sB), static_cast<uint32_t>(m1 * kRowB), kRingOpXchg);
                unpack_c(off0, m0, sA);
                k_comm_ring_pipe_wait<<<1, 32, 0, stream>>>(ctrl);
                unpack_c(off1, m1, sB);
            } else {
                const int sl = next_slot_ & 1;
                next_slot_ ^= 1;
                ++ring_expected_seq_;
                stage_c(off0, m0, sl);
                k_comm_ring_xchg_u4<<<1, 32, 0, stream>>>(
                    nullptr, nullptr, 0, ctrl, static_cast<uint32_t>(sl), static_cast<uint32_t>(m0 * kRowB), kRingOpXchg);
                unpack_c(off0, m0, sl);
            }
        }
    } else {
        const int sl = next_slot_ & 1;
        next_slot_ ^= 1;
        ++ring_expected_seq_;
        k_comm_stage_bf16_rows_wt<<<M, 256, 0, stream>>>(d_send_[sl], d_qkv_shard, kShardU4);
        k_comm_ring_xchg_u4<<<1, 32, 0, stream>>>(
            nullptr, nullptr, 0, ctrl, static_cast<uint32_t>(sl), static_cast<uint32_t>(M * kRowB), kRingOpXchg);
        k_comm_ag4_qkv_nr_rows<<<M, 256, 0, stream>>>(
            d_qkv_shard,
            d_tp4_recv_[sl][0], d_tp4_recv_[sl][1], d_tp4_recv_[sl][2],
            d_q_norm, d_kv_norm,
            d_q_resid, nullptr, d_kv_cache_bank, d_pos_1d, nullptr,
            is_ring_swa, rank_, dcp_rank, dcp_world,
            d_swa_linear, swa_linear_base);
    }
    stats_.allgather_calls++;
    stats_.allgather_bytes += static_cast<size_t>(M) * kRowB;
    return true;
}

bool DirectComm::allgather_qkv_norm_rope_cache_m1(
    const __nv_bfloat16* d_qkv_shard,
    const __nv_bfloat16* d_q_norm,
    const __nv_bfloat16* d_kv_norm,
    __nv_bfloat16* d_q_resid,
    __nv_bfloat16* d_kv_cache_bank,
    const int32_t* d_pos_1d,
    bool is_ring_swa,
    cudaStream_t stream,
    int dcp_rank,
    int dcp_world,
    __half* d_q_resid_fp16)
{
    if (!is_roce_tp4() || !ring_active_ || !d_ring_ctrl_) return false;
    const int slot = next_slot_ & 1;
    next_slot_ ^= 1;
    cudaStreamCaptureStatus cst = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cst) == cudaSuccess && cst != cudaStreamCaptureStatusNone) {
        ++capture_ring_ops_;
    } else {
        ++ring_expected_seq_;
    }
    static const bool extra_fence = []() {
        const char* e = std::getenv("GLM54_RING_FENCE");
        return (e && *e) ? (std::atoi(e) != 0) : false;
    }();
    if (extra_fence) {
        k_comm_ring_ag4_qkv_nr_m1<true><<<1, 256, 0, stream>>>(
            d_send_[slot], d_qkv_shard,
            d_tp4_recv_[slot][0], d_tp4_recv_[slot][1], d_tp4_recv_[slot][2],
            d_q_norm, d_kv_norm, d_q_resid, d_q_resid_fp16, d_kv_cache_bank, d_pos_1d,
            is_ring_swa, rank_, dcp_rank, dcp_world,
            static_cast<CommRingCtrl*>(d_ring_ctrl_), static_cast<uint32_t>(slot));
    } else {
        k_comm_ring_ag4_qkv_nr_m1<false><<<1, 256, 0, stream>>>(
            d_send_[slot], d_qkv_shard,
            d_tp4_recv_[slot][0], d_tp4_recv_[slot][1], d_tp4_recv_[slot][2],
            d_q_norm, d_kv_norm, d_q_resid, d_q_resid_fp16, d_kv_cache_bank, d_pos_1d,
            is_ring_swa, rank_, dcp_rank, dcp_world,
            static_cast<CommRingCtrl*>(d_ring_ctrl_), static_cast<uint32_t>(slot));
    }
    stats_.allgather_calls++;
    stats_.allgather_bytes += static_cast<size_t>(kQKvFusedDim / 4) * sizeof(__nv_bfloat16);
    return true;
}

void DirectComm::allreduce_u32_inplace(uint32_t* d_buf, size_t count, cudaStream_t stream) {
    if (world_size_ <= 1 || count == 0) return;
    if (!is_roce_tp4() || !ring_active_ || !d_ring_ctrl_) {
        die("DirectComm::allreduce_u32_inplace requires RoceTp4 active ring");
    }
    const size_t max_elems = buf_bytes_ / sizeof(uint32_t);
    for (size_t off = 0; off < count; off += max_elems) {
        const size_t cur = std::min(max_elems, count - off);
        const size_t nbytes = cur * sizeof(uint32_t);
        const int slot = next_slot_ & 1;
        next_slot_ ^= 1;
        cudaStreamCaptureStatus cst = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cst) == cudaSuccess && cst != cudaStreamCaptureStatusNone) {
            ++capture_ring_ops_;
        } else {
            ++ring_expected_seq_;
        }
        const bool aligned16 = ((nbytes & 15ULL) == 0ULL &&
                                (reinterpret_cast<uintptr_t>(d_buf + off) & 15ULL) == 0ULL);
        if (aligned16 && nbytes <= 262144ULL) {
            const int n_th = (nbytes <= 32768ULL) ? 256 : 1024;
            k_comm_ring_ar4_u32<<<1, n_th, 0, stream>>>(
                d_send_[slot], d_buf + off,
                d_tp4_recv_[slot][0], d_tp4_recv_[slot][1], d_tp4_recv_[slot][2],
                nbytes >> 4,
                static_cast<CommRingCtrl*>(d_ring_ctrl_),
                static_cast<uint32_t>(slot), static_cast<uint32_t>(nbytes));
            continue;
        }
        if (aligned16) {
            const size_t n_u4 = nbytes >> 4;
            k_copy_u4_to_nic<<<static_cast<int>((n_u4 + 255ULL) / 256ULL), 256, 0, stream>>>(
                d_send_[slot], d_buf + off, n_u4);
        } else {
            CUDA_CHECK(cudaMemcpyAsync(d_send_[slot], d_buf + off, nbytes, cudaMemcpyDeviceToDevice, stream));
        }
        k_comm_ring_xchg_u4<<<1, 32, 0, stream>>>(
            nullptr, nullptr, 0,
            static_cast<CommRingCtrl*>(d_ring_ctrl_),
            static_cast<uint32_t>(slot), static_cast<uint32_t>(nbytes), kRingOpXchg);
        const int grid = static_cast<int>((cur + 255ULL) / 256ULL);
        k_reduce_u32_quad<<<grid, 256, 0, stream>>>(
            d_buf + off,
            static_cast<const uint32_t*>(d_tp4_recv_[slot][0]),
            static_cast<const uint32_t*>(d_tp4_recv_[slot][1]),
            static_cast<const uint32_t*>(d_tp4_recv_[slot][2]),
            cur);
    }
    stats_.allreduce_calls++;
    stats_.allreduce_bytes += count * sizeof(uint32_t);
}

void DirectComm::dcp_rs4_lse_combine(
    const float* d_o_lse_all,
    __nv_bfloat16* d_o_lat_out,
    int M, int H_loc,
    cudaStream_t stream)
{
    if (M <= 0 || H_loc <= 0) return;
    if (!is_roce_tp4() || !ring_active_ || !d_ring_ctrl_) {
        die("DirectComm::dcp_rs4_lse_combine requires RoceTp4 active ring");
    }
    constexpr size_t kStr = 516;
    constexpr size_t kWireRowBytes = 65ULL * 16ULL; // 1,040 B: 512 BF16 O + FP32 lse + 12B pad (2x smaller RoCE!)
    const size_t MH = static_cast<size_t>(M) * static_cast<size_t>(H_loc);
    const size_t block_elems = MH * kStr;
    const float* p_loc = d_o_lse_all + static_cast<size_t>(rank_) * block_elems;
    const float* p_cw  = d_o_lse_all + static_cast<size_t>((rank_ + 1) & 3) * block_elems;
    const float* p_ccw = d_o_lse_all + static_cast<size_t>((rank_ + 3) & 3) * block_elems;
    const float* p_opp = d_o_lse_all + static_cast<size_t>((rank_ + 2) & 3) * block_elems;

    // Fast 1-CTA fused path for decode/verify & B=8 (MH <= 128 => M <= 8, S <= 133 KiB, 100% CUDA-Graph safe!)
    if (MH <= 128ULL) {
        const size_t S = MH * kWireRowBytes;
        const size_t s0 = (S >= 128ULL) ? ((S / 2ULL) & ~63ULL) : S;
        const int slot = next_slot_ & 1;
        next_slot_ ^= 1;
        cudaStreamCaptureStatus cst = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cst) == cudaSuccess && cst != cudaStreamCaptureStatusNone) {
            ++capture_ring_ops_;
        } else {
            ++ring_expected_seq_;
        }
        k_comm_ring_dcp_rs4_lse_small<<<1, 256, 0, stream>>>(
            d_send_[slot], d_tp4_send_ccw_[slot],
            p_loc, p_cw, p_ccw, p_opp,
            static_cast<const uint4*>(d_tp4_recv_[slot][0]),
            static_cast<const uint4*>(d_tp4_recv_[slot][1]),
            static_cast<const uint4*>(d_tp4_recv_[slot][2]),
            d_o_lat_out, static_cast<int>(MH), S >> 4, s0 >> 4, rank_,
            static_cast<CommRingCtrl*>(d_ring_ctrl_), static_cast<uint32_t>(slot),
            static_cast<uint32_t>(S));
        stats_.allreduce_calls++;
        stats_.allreduce_bytes += S;
        return;
    }

    // Bulk chunked RS4 + Multi-CTA BF16-O / Exact FP32-LSE Combine (2x less RoCE wire traffic!)
    const size_t max_rows = std::max<size_t>(16ULL, ((buf_bytes_ * 3ULL / 5ULL) / kWireRowBytes) & ~size_t{15});
    for (size_t row0 = 0; row0 < MH; row0 += max_rows) {
        const size_t cur_rows = std::min(max_rows, MH - row0);
        const size_t S = cur_rows * kWireRowBytes;
        const size_t s0 = (S >= 128ULL) ? ((S / 2ULL) & ~63ULL) : S;
        const size_t S_u4  = S >> 4;
        const size_t s0_u4 = s0 >> 4;
        const size_t n_max = S_u4 + std::max(s0_u4, S_u4 - s0_u4);
        const int slot = next_slot_ & 1;
        next_slot_ ^= 1;
        cudaStreamCaptureStatus cst = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cst) == cudaSuccess && cst != cudaStreamCaptureStatusNone) {
            ++capture_ring_ops_;
        } else {
            ++ring_expected_seq_;
        }
        const size_t eoff = row0 * kStr;
        k_stage_rs4_dcp_bf16_lse<<<static_cast<int>((n_max + 255ULL) / 256ULL), 256, 0, stream>>>(
            d_send_[slot], d_tp4_send_ccw_[slot],
            p_cw + eoff, p_ccw + eoff, p_opp + eoff, S_u4, s0_u4);
        k_comm_ring_xchg_u4<<<1, 32, 0, stream>>>(
            nullptr, nullptr, 0, static_cast<CommRingCtrl*>(d_ring_ctrl_),
            static_cast<uint32_t>(slot), static_cast<uint32_t>(S), kRingOpRS4);
        k_dcp_combine_lse4_f32_to_bf16<<<static_cast<int>(cur_rows), 128, 0, stream>>>(
            p_loc + eoff,
            static_cast<const uint4*>(d_tp4_recv_[slot][0]),
            static_cast<const uint4*>(d_tp4_recv_[slot][1]),
            static_cast<const uint4*>(d_tp4_recv_[slot][2]),
            d_o_lat_out + row0 * kKvLoraRank,
            static_cast<int>(cur_rows), rank_);
    }
    stats_.allreduce_calls++;
    stats_.allreduce_bytes += MH * kWireRowBytes;
}

void DirectComm::allreduce_f32_inplace(float* d_buf, size_t count, cudaStream_t stream) {
    if (world_size_ <= 1 || count == 0) return;
    if (is_pcie_p2p()) {
        pcie_detail::allreduce_f32_inplace(*pcie_group_, rank_, d_buf, count, stream);
        stats_.allreduce_calls++;
        stats_.allreduce_bytes += count * sizeof(float);
        return;
    }
    const size_t max_elems = buf_bytes_ / sizeof(float);
    if (is_roce_tp4()) {
        for (size_t off = 0; off < count; off += max_elems) {
            const size_t cur = std::min(max_elems, count - off);
            const size_t nbytes = cur * sizeof(float);
            const int slot = next_slot_ & 1;
            next_slot_ ^= 1;
            ++ring_expected_seq_;
            CUDA_CHECK(cudaMemcpyAsync(d_send_[slot], d_buf + off, nbytes, cudaMemcpyDeviceToDevice, stream));
            k_comm_ring_xchg_u4<<<1, 32, 0, stream>>>(
                nullptr, nullptr, 0, static_cast<CommRingCtrl*>(d_ring_ctrl_),
                static_cast<uint32_t>(slot), static_cast<uint32_t>(nbytes), kRingOpXchg);
            const int grid = static_cast<int>((cur + 255ULL) / 256ULL);
            k_reduce_f32_quad_ordered<<<grid, 256, 0, stream>>>(
                d_buf + off,
                static_cast<const float*>(d_tp4_recv_[slot][0]),
                static_cast<const float*>(d_tp4_recv_[slot][1]),
                static_cast<const float*>(d_tp4_recv_[slot][2]),
                cur, rank_);
            stats_.allreduce_calls++;
            stats_.allreduce_bytes += nbytes;
        }
        return;
    }
    for (size_t off = 0; off < count; off += max_elems) {
        const size_t cur = std::min(max_elems, count - off);
        const size_t nbytes = cur * sizeof(float);
        const int slot = next_slot_;
        next_slot_ ^= 1;

        CUDA_CHECK(cudaMemcpyAsync(h_send_[slot], d_buf + off, nbytes, cudaMemcpyDeviceToHost, stream));
        sync_stream_or_event(pipe_ev_[0], stream);
        if (!rdma_exchange_pinned(slot, nbytes)) {
            die("DirectComm::allreduce_f32_inplace RDMA exchange failed");
        }
        const int grid = static_cast<int>((cur + 255ULL) / 256ULL);
        k_reduce_f32_pair_ordered<<<grid, 256, 0, stream>>>(
            d_buf + off, static_cast<const float*>(h_recv_[slot]), cur, rank_);
        stats_.allreduce_calls++;
        stats_.allreduce_bytes += nbytes;
    }
}

void DirectComm::allreduce_f32_to_bf16(const float* d_in, __nv_bfloat16* d_out, size_t count, cudaStream_t stream) {
    if (count == 0) return;
    if (world_size_ <= 1) {
        const int grid = static_cast<int>((count + 255ULL) / 256ULL);
        k_cast_f32_bf16<<<grid, 256, 0, stream>>>(d_in, d_out, count);
        return;
    }
    if (is_pcie_p2p()) {
        pcie_detail::allreduce_f32_to_bf16(*pcie_group_, rank_, d_in, d_out, count, stream);
        stats_.allreduce_calls++;
        stats_.allreduce_bytes += count * sizeof(float);
        return;
    }
    const size_t max_elems = buf_bytes_ / sizeof(float);
    if (is_roce_tp4()) {
        for (size_t off = 0; off < count; off += max_elems) {
            const size_t cur = std::min(max_elems, count - off);
            const size_t nbytes = cur * sizeof(float);
            const int slot = next_slot_ & 1;
            next_slot_ ^= 1;
            ++ring_expected_seq_;
            CUDA_CHECK(cudaMemcpyAsync(d_send_[slot], d_in + off, nbytes, cudaMemcpyDeviceToDevice, stream));
            k_comm_ring_xchg_u4<<<1, 32, 0, stream>>>(
                nullptr, nullptr, 0, static_cast<CommRingCtrl*>(d_ring_ctrl_),
                static_cast<uint32_t>(slot), static_cast<uint32_t>(nbytes), kRingOpXchg);
            const int grid = static_cast<int>((cur + 255ULL) / 256ULL);
            k_reduce_f32_to_bf16_quad_ordered<<<grid, 256, 0, stream>>>(
                d_in + off,
                static_cast<const float*>(d_tp4_recv_[slot][0]),
                static_cast<const float*>(d_tp4_recv_[slot][1]),
                static_cast<const float*>(d_tp4_recv_[slot][2]),
                d_out + off, cur, rank_);
            stats_.allreduce_calls++;
            stats_.allreduce_bytes += nbytes;
        }
        return;
    }
    for (size_t off = 0; off < count; off += max_elems) {
        const size_t cur = std::min(max_elems, count - off);
        const size_t nbytes = cur * sizeof(float);
        const int slot = next_slot_;
        next_slot_ ^= 1;

        CUDA_CHECK(cudaMemcpyAsync(h_send_[slot], d_in + off, nbytes, cudaMemcpyDeviceToHost, stream));
        sync_stream_or_event(pipe_ev_[0], stream);
        if (!rdma_exchange_pinned(slot, nbytes)) {
            die("DirectComm::allreduce_f32_to_bf16 RDMA exchange failed");
        }
        const int grid = static_cast<int>((cur + 255ULL) / 256ULL);
        k_reduce_f32_to_bf16_ordered<<<grid, 256, 0, stream>>>(
            d_in + off, static_cast<const float*>(h_recv_[slot]), d_out + off, cur, rank_);
        stats_.allreduce_calls++;
        stats_.allreduce_bytes += nbytes;
    }
}

// Queues a bulk exchange on `stream`: copy to the send slot, signal + wait on the ring, then consume(received, offset, bytes).
// The host never waits. Only one stream at a time may have ring operations in flight, in the same order on both Sparks.
template <typename F>
void DirectComm::ring_bulk(const void* d_src, size_t nbytes, cudaStream_t stream, F consume) {
    const size_t cap = buf_bytes_ & ~size_t{255};
    for (size_t off = 0; off < nbytes; off += cap) {
        const size_t cur = std::min(cap, nbytes - off);
        const int slot = next_slot_ & 1;
        next_slot_ ^= 1;
        ++ring_expected_seq_;
        const size_t n_u4 = cur >> 4;
        k_copy_u4_to_nic<<<static_cast<int>((n_u4 + 255ULL) / 256ULL), 256, 0, stream>>>(d_send_[slot], static_cast<const uint8_t*>(d_src) + off, n_u4);
        k_comm_ring_xchg_u4<<<1, 32, 0, stream>>>(nullptr, nullptr, 0, static_cast<CommRingCtrl*>(d_ring_ctrl_),
                                                  static_cast<uint32_t>(slot), static_cast<uint32_t>(cur));
        consume(d_recv_[slot], off, cur);
    }
}

bool DirectComm::ring_bulk_ok() const {
    static const bool on = [] { const char* e = std::getenv("GLM54_SPARK_SHARD"); return e == nullptr || std::atoi(e) != 0; }();
    return on && (world_size_ == 2 || is_roce_tp4()) && !is_pcie_p2p() && ring_active_ && d_ring_ctrl_ && d_send_[0] && d_send_[1] && d_recv_[0] && d_recv_[1];
}

static inline bool u4_aligned(const void* a, const void* b, size_t nbytes) {
    return ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b) | nbytes) & 15ULL) == 0ULL;
}

static inline bool stream_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus cst = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(stream, &cst) == cudaSuccess && cst != cudaStreamCaptureStatusNone;
}

void DirectComm::allgather_bf16(const __nv_bfloat16* d_in, __nv_bfloat16* d_out, size_t count_per_rank, cudaStream_t stream) {
    if (count_per_rank == 0) return;
    const size_t nbytes = count_per_rank * sizeof(__nv_bfloat16);
    if (world_size_ <= 1) {
        if (d_in != d_out) CUDA_CHECK(cudaMemcpyAsync(d_out, d_in, nbytes, cudaMemcpyDeviceToDevice, stream));
        return;
    }
    if (is_pcie_p2p()) {
        pcie_detail::allgather_bf16(*pcie_group_, rank_, d_in, d_out, count_per_rank, stream);
        stats_.allgather_calls++;
        stats_.allgather_bytes += nbytes;
        return;
    }
    if (is_roce_tp4()) {
        allgather_bytes_gpu(d_in, d_out, nbytes, stream, false);
        return;
    }
    if (ring_bulk_ok() && u4_aligned(d_in, d_out, nbytes) && !stream_capturing(stream)) {
        uint8_t* out = reinterpret_cast<uint8_t*>(d_out);
        uint8_t* mine = out + static_cast<size_t>(rank_) * nbytes;
        if (static_cast<const void*>(mine) != static_cast<const void*>(d_in)) CUDA_CHECK(cudaMemcpyAsync(mine, d_in, nbytes, cudaMemcpyDeviceToDevice, stream));
        uint8_t* peer_out = out + static_cast<size_t>(rank_ ^ 1) * nbytes;
        ring_bulk(d_in, nbytes, stream, [&](const void* got, size_t off, size_t cur) {
            const size_t n_u4 = cur >> 4;
            k_copy_u4_from_nic<<<static_cast<int>((n_u4 + 255ULL) / 256ULL), 256, 0, stream>>>(peer_out + off, got, n_u4);
        });
        stats_.allgather_calls++;
        stats_.allgather_bytes += nbytes;
        return;
    }
    const int slot = next_slot_;
    next_slot_ ^= 1;
    CUDA_CHECK(cudaMemcpyAsync(h_send_[slot], d_in, nbytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_out + static_cast<size_t>(rank_) * count_per_rank, d_in, nbytes,
                               cudaMemcpyDeviceToDevice, stream));
    sync_stream_or_event(pipe_ev_[0], stream);
    if (!rdma_exchange_pinned(slot, nbytes)) {
        die("DirectComm::allgather_bf16 RDMA exchange failed");
    }
    const int peer = rank_ ^ 1;
    CUDA_CHECK(cudaMemcpyAsync(d_out + static_cast<size_t>(peer) * count_per_rank, h_recv_[slot], nbytes,
                               cudaMemcpyHostToDevice, stream));
    stats_.allgather_calls++;
    stats_.allgather_bytes += nbytes;
}

void DirectComm::allgather_bytes_gpu(const void* d_in, void* d_out_all, size_t nbytes_per_rank, cudaStream_t stream, bool force_dma) {
    if (nbytes_per_rank == 0) return;
    if (world_size_ <= 1) {
        if (d_in != d_out_all) CUDA_CHECK(cudaMemcpyAsync(d_out_all, d_in, nbytes_per_rank, cudaMemcpyDeviceToDevice, stream));
        return;
    }
    if (is_pcie_p2p()) {
        pcie_detail::allgather_bytes_gpu(*pcie_group_, rank_, d_in, d_out_all, nbytes_per_rank, stream, force_dma);
        stats_.allgather_calls++;
        stats_.allgather_bytes += nbytes_per_rank;
        return;
    }
    if (is_roce_tp4()) {
        if (!ring_active_ || !d_ring_ctrl_) die("RoceTp4 allgather_bytes_gpu requires active RoCE ring");
        // Fast 1-kernel CUDA-Graph-safe path for small payloads (<= 256 KiB, 16B aligned)
        if (nbytes_per_rank <= 262144ULL && nbytes_per_rank <= buf_bytes_ && u4_aligned(d_in, d_out_all, nbytes_per_rank)) {
            const int slot = next_slot_ & 1;
            next_slot_ ^= 1;
            if (stream_capturing(stream)) ++capture_ring_ops_;
            else ++ring_expected_seq_;
            const int n_th = (nbytes_per_rank <= 512ULL) ? 32 : ((nbytes_per_rank > 32768ULL) ? 1024 : 256);
            k_comm_ring_ag4_u4<<<1, n_th, 0, stream>>>(
                d_send_[slot], d_in, d_out_all,
                d_tp4_recv_[slot][0], d_tp4_recv_[slot][1], d_tp4_recv_[slot][2],
                nbytes_per_rank >> 4, rank_,
                static_cast<CommRingCtrl*>(d_ring_ctrl_),
                static_cast<uint32_t>(slot), static_cast<uint32_t>(nbytes_per_rank));
            stats_.allgather_calls++;
            stats_.allgather_bytes += nbytes_per_rank;
            return;
        }
        // Bulk chunked 2-hop AllGather (0 host sync, 100% async on stream_comm_!)
        uint8_t* out_b = static_cast<uint8_t*>(d_out_all);
        uint8_t* out_self = out_b + static_cast<size_t>(rank_) * nbytes_per_rank;
        uint8_t* out_cw   = out_b + static_cast<size_t>((rank_ + 1) & 3) * nbytes_per_rank;
        uint8_t* out_ccw  = out_b + static_cast<size_t>((rank_ + 3) & 3) * nbytes_per_rank;
        uint8_t* out_opp  = out_b + static_cast<size_t>((rank_ + 2) & 3) * nbytes_per_rank;
        if (static_cast<const void*>(out_self) != d_in) {
            CUDA_CHECK(cudaMemcpyAsync(out_self, d_in, nbytes_per_rank, cudaMemcpyDeviceToDevice, stream));
        }
        const size_t cap = buf_bytes_ & ~size_t{255};
        for (size_t off = 0; off < nbytes_per_rank; off += cap) {
            const size_t cur = std::min(cap, nbytes_per_rank - off);
            const int slot = next_slot_ & 1;
            next_slot_ ^= 1;
            if (stream_capturing(stream)) ++capture_ring_ops_;
            else ++ring_expected_seq_;
            const bool a16 = u4_aligned(static_cast<const uint8_t*>(d_in) + off, out_b + off, cur) &&
                             ((nbytes_per_rank & 15ULL) == 0ULL);
            if (a16) {
                const size_t n_u4 = cur >> 4;
                k_copy_u4_to_nic<<<static_cast<int>((n_u4 + 255ULL) / 256ULL), 256, 0, stream>>>(
                    d_send_[slot], static_cast<const uint8_t*>(d_in) + off, n_u4);
            } else {
                CUDA_CHECK(cudaMemcpyAsync(d_send_[slot], static_cast<const uint8_t*>(d_in) + off, cur, cudaMemcpyDeviceToDevice, stream));
            }
            k_comm_ring_xchg_u4<<<1, 32, 0, stream>>>(
                nullptr, nullptr, 0, static_cast<CommRingCtrl*>(d_ring_ctrl_),
                static_cast<uint32_t>(slot), static_cast<uint32_t>(cur), kRingOpXchg);
            if (a16) {
                const size_t n_u4 = cur >> 4;
                const int g = static_cast<int>((n_u4 + 255ULL) / 256ULL);
                k_copy_u4_from_nic<<<g, 256, 0, stream>>>(out_cw  + off, d_tp4_recv_[slot][0], n_u4);
                k_copy_u4_from_nic<<<g, 256, 0, stream>>>(out_ccw + off, d_tp4_recv_[slot][1], n_u4);
                k_copy_u4_from_nic<<<g, 256, 0, stream>>>(out_opp + off, d_tp4_recv_[slot][2], n_u4);
            } else {
                CUDA_CHECK(cudaMemcpyAsync(out_cw  + off, d_tp4_recv_[slot][0], cur, cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(out_ccw + off, d_tp4_recv_[slot][1], cur, cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(out_opp + off, d_tp4_recv_[slot][2], cur, cudaMemcpyDeviceToDevice, stream));
            }
        }
        stats_.allgather_calls++;
        stats_.allgather_bytes += nbytes_per_rank;
        return;
    }
    if (ring_bulk_ok() && u4_aligned(d_in, d_out_all, nbytes_per_rank) && !stream_capturing(stream)) {
        uint8_t* out = reinterpret_cast<uint8_t*>(d_out_all);
        uint8_t* mine = out + static_cast<size_t>(rank_) * nbytes_per_rank;
        if (static_cast<const void*>(mine) != static_cast<const void*>(d_in)) CUDA_CHECK(cudaMemcpyAsync(mine, d_in, nbytes_per_rank, cudaMemcpyDeviceToDevice, stream));
        uint8_t* peer_out = out + static_cast<size_t>(rank_ ^ 1) * nbytes_per_rank;
        ring_bulk(d_in, nbytes_per_rank, stream, [&](const void* got, size_t off, size_t cur) {
            const size_t n_u4 = cur >> 4;
            k_copy_u4_from_nic<<<static_cast<int>((n_u4 + 255ULL) / 256ULL), 256, 0, stream>>>(peer_out + off, got, n_u4);
        });
        stats_.allgather_calls++;
        stats_.allgather_bytes += nbytes_per_rank;
        return;
    }
    const int slot = next_slot_;
    next_slot_ ^= 1;
    uint8_t* out_b = static_cast<uint8_t*>(d_out_all);
    CUDA_CHECK(cudaMemcpyAsync(h_send_[slot], d_in, nbytes_per_rank, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(out_b + static_cast<size_t>(rank_) * nbytes_per_rank, d_in, nbytes_per_rank,
                               cudaMemcpyDeviceToDevice, stream));
    sync_stream_or_event(pipe_ev_[0], stream);
    if (!rdma_exchange_pinned(slot, nbytes_per_rank)) {
        die("DirectComm::allgather_bytes_gpu RDMA exchange failed");
    }
    const int peer = rank_ ^ 1;
    CUDA_CHECK(cudaMemcpyAsync(out_b + static_cast<size_t>(peer) * nbytes_per_rank, h_recv_[slot], nbytes_per_rank,
                               cudaMemcpyHostToDevice, stream));
    stats_.allgather_calls++;
    stats_.allgather_bytes += nbytes_per_rank;
}

void DirectComm::bcast_bytes_from_rank(int root, void* d_buf, size_t nbytes, cudaStream_t stream) {
    if (world_size_ <= 1 || nbytes == 0) return;
    if (is_roce_tp4()) {
        if (!ring_active_ || !d_ring_ctrl_) die("RoceTp4 bcast_bytes_from_rank requires active RoCE ring");
        const size_t cap = buf_bytes_ & ~size_t{255};
        uint8_t* ptr = static_cast<uint8_t*>(d_buf);
        const int rel = (rank_ - (root & 3) + 4) & 3;
        const int src_peer = (rel == 1) ? 1 : ((rel == 2) ? 2 : 0);
        for (size_t off = 0; off < nbytes; off += cap) {
            const size_t cur = std::min(cap, nbytes - off);
            const int slot = next_slot_ & 1;
            next_slot_ ^= 1;
            if (stream_capturing(stream)) ++capture_ring_ops_;
            else ++ring_expected_seq_;
            const bool a16 = ((cur & 15ULL) == 0ULL &&
                              (reinterpret_cast<uintptr_t>(ptr + off) & 15ULL) == 0ULL);
            if (rel == 0 && a16 && cur <= 262144ULL) {
                k_comm_ring_xchg_u4<<<1, 256, 0, stream>>>(
                    d_send_[slot], ptr + off, cur >> 4,
                    static_cast<CommRingCtrl*>(d_ring_ctrl_),
                    static_cast<uint32_t>(slot), static_cast<uint32_t>(cur),
                    kRingOpBcastR0, static_cast<uint32_t>(root & 3));
            } else {
                if (rel == 0) {
                    if (a16) {
                        const size_t n_u4 = cur >> 4;
                        k_copy_u4_to_nic<<<static_cast<int>((n_u4 + 255ULL) / 256ULL), 256, 0, stream>>>(
                            d_send_[slot], ptr + off, n_u4);
                    } else {
                        CUDA_CHECK(cudaMemcpyAsync(d_send_[slot], ptr + off, cur, cudaMemcpyDeviceToDevice, stream));
                    }
                }
                k_comm_ring_xchg_u4<<<1, 32, 0, stream>>>(
                    nullptr, nullptr, 0, static_cast<CommRingCtrl*>(d_ring_ctrl_),
                    static_cast<uint32_t>(slot), static_cast<uint32_t>(cur),
                    kRingOpBcastR0, static_cast<uint32_t>(root & 3));
            }
            if (rel != 0) {
                if (a16) {
                    const size_t n_u4 = cur >> 4;
                    k_copy_u4_from_nic<<<static_cast<int>((n_u4 + 255ULL) / 256ULL), 256, 0, stream>>>(
                        ptr + off, d_tp4_recv_[slot][src_peer], n_u4);
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(ptr + off, d_tp4_recv_[slot][src_peer], cur, cudaMemcpyDeviceToDevice, stream));
                }
            }
        }
        return;
    }
    if (world_size_ == 2 && ring_bulk_ok() && u4_aligned(d_buf, d_buf, nbytes) && !stream_capturing(stream)) {
        uint8_t* ptr = static_cast<uint8_t*>(d_buf);
        const size_t cap = buf_bytes_ & ~size_t{255};
        for (size_t off = 0; off < nbytes; off += cap) {
            const size_t cur = std::min(cap, nbytes - off);
            const int slot = next_slot_ & 1;
            next_slot_ ^= 1;
            ++ring_expected_seq_;
            const size_t n_u4 = cur >> 4;
            if (rank_ == root) {
                k_copy_u4_to_nic<<<static_cast<int>((n_u4 + 255ULL) / 256ULL), 256, 0, stream>>>(
                    d_send_[slot], ptr + off, n_u4);
            }
            k_comm_ring_xchg_u4<<<1, 32, 0, stream>>>(
                nullptr, nullptr, 0, static_cast<CommRingCtrl*>(d_ring_ctrl_),
                static_cast<uint32_t>(slot), static_cast<uint32_t>(cur));
            if (rank_ != root) {
                k_copy_u4_from_nic<<<static_cast<int>((n_u4 + 255ULL) / 256ULL), 256, 0, stream>>>(
                    ptr + off, d_recv_[slot], n_u4);
            }
        }
        return;
    }
    if (root == 0 && (nbytes & 1ULL) == 0ULL) {
        bcast_bf16_from_r0(static_cast<__nv_bfloat16*>(d_buf), nbytes >> 1, stream);
        return;
    }
    die("DirectComm::bcast_bytes_from_rank unsupported transport for root=%d", root);
}

void DirectComm::bcast_bf16_from_r0(__nv_bfloat16* d_buf, size_t count, cudaStream_t stream) {
    if (world_size_ <= 1 || count == 0) return;
    if (is_pcie_p2p()) {
        pcie_detail::bcast_bf16_from_r0(*pcie_group_, rank_, d_buf, count, stream);
        return;
    }
    if (is_roce_tp4()) {
        if (!ring_active_ || !d_ring_ctrl_) die("RoceTp4 bcast_bf16_from_r0 requires active RoCE ring");
        const size_t max_elems = (buf_bytes_ & ~size_t{255}) / sizeof(__nv_bfloat16);
        for (size_t off = 0; off < count; off += max_elems) {
            const size_t cur = std::min(max_elems, count - off);
            const size_t nbytes = cur * sizeof(__nv_bfloat16);
            const int slot = next_slot_ & 1;
            next_slot_ ^= 1;
            if (stream_capturing(stream)) ++capture_ring_ops_;
            else ++ring_expected_seq_;
            const bool a16 = ((nbytes & 15ULL) == 0ULL &&
                              (reinterpret_cast<uintptr_t>(d_buf + off) & 15ULL) == 0ULL);
            if (rank_ == 0 && a16 && nbytes <= 262144ULL) {
                k_comm_ring_xchg_u4<<<1, 256, 0, stream>>>(
                    d_send_[slot], d_buf + off, nbytes >> 4,
                    static_cast<CommRingCtrl*>(d_ring_ctrl_),
                    static_cast<uint32_t>(slot), static_cast<uint32_t>(nbytes), kRingOpBcastR0);
            } else {
                if (rank_ == 0) {
                    if (a16) {
                        const size_t n_u4 = nbytes >> 4;
                        k_copy_u4_to_nic<<<static_cast<int>((n_u4 + 255ULL) / 256ULL), 256, 0, stream>>>(
                            d_send_[slot], d_buf + off, n_u4);
                    } else {
                        CUDA_CHECK(cudaMemcpyAsync(d_send_[slot], d_buf + off, nbytes, cudaMemcpyDeviceToDevice, stream));
                    }
                }
                k_comm_ring_xchg_u4<<<1, 32, 0, stream>>>(
                    nullptr, nullptr, 0, static_cast<CommRingCtrl*>(d_ring_ctrl_),
                    static_cast<uint32_t>(slot), static_cast<uint32_t>(nbytes), kRingOpBcastR0);
            }
            if (rank_ != 0) {
                // Rank 1 receives from CCW (r0), Rank 2 from OPP (r1+r3), Rank 3 from CW (r0)
                const int src_peer = (rank_ == 1) ? 1 : ((rank_ == 2) ? 2 : 0);
                if (a16) {
                    const size_t n_u4 = nbytes >> 4;
                    k_copy_u4_from_nic<<<static_cast<int>((n_u4 + 255ULL) / 256ULL), 256, 0, stream>>>(
                        d_buf + off, d_tp4_recv_[slot][src_peer], n_u4);
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(d_buf + off, d_tp4_recv_[slot][src_peer], nbytes, cudaMemcpyDeviceToDevice, stream));
                }
            }
        }
        return;
    }
    const size_t total_bytes = count * sizeof(__nv_bfloat16);
    if (ring_active_ && total_bytes <= (1ULL << 20) && total_bytes <= buf_bytes_) {
        const int slot = next_slot_ & 1;
        next_slot_ ^= 1;
        cudaStreamCaptureStatus cst = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cst) == cudaSuccess && cst != cudaStreamCaptureStatusNone) {
            ++capture_ring_ops_;
        } else {
            ++ring_expected_seq_;
        }
        const bool copy_u4_ok = (d_send_[slot] != nullptr && (total_bytes & 15ULL) == 0ULL &&
                                 (reinterpret_cast<uintptr_t>(d_buf) & 15ULL) == 0ULL);
        if (rank_ == 0 && copy_u4_ok && total_bytes <= 262144ULL) {
            k_comm_ring_xchg_u4<<<1, 256, 0, stream>>>(
                d_send_[slot], d_buf, total_bytes >> 4,
                static_cast<CommRingCtrl*>(d_ring_ctrl_),
                static_cast<uint32_t>(slot), static_cast<uint32_t>(total_bytes));
        } else {
            if (rank_ == 0) {
                if (copy_u4_ok) {
                    const size_t n_u4 = total_bytes >> 4;
                    k_copy_u4_to_nic<<<static_cast<int>((n_u4 + 255ULL) / 256ULL), 256, 0, stream>>>(d_send_[slot], d_buf, n_u4);
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(d_send_[slot], d_buf, total_bytes, cudaMemcpyDeviceToDevice, stream));
                }
            }
            k_comm_ring_xchg_u4<<<1, 32, 0, stream>>>(
                nullptr, nullptr, 0,
                static_cast<CommRingCtrl*>(d_ring_ctrl_),
                static_cast<uint32_t>(slot), static_cast<uint32_t>(total_bytes));
        }
        if (rank_ == 1) {
            if (d_recv_[slot] != nullptr && (total_bytes & 15ULL) == 0ULL &&
                (reinterpret_cast<uintptr_t>(d_buf) & 15ULL) == 0ULL) {
                const size_t n_u4 = total_bytes >> 4;
                k_copy_u4_from_nic<<<static_cast<int>((n_u4 + 255ULL) / 256ULL), 256, 0, stream>>>(d_buf, d_recv_[slot], n_u4);
            } else {
                CUDA_CHECK(cudaMemcpyAsync(d_buf, d_recv_[slot], total_bytes, cudaMemcpyDeviceToDevice, stream));
            }
        }
        return;
    }
    const size_t max_elems = buf_bytes_ / sizeof(__nv_bfloat16);
    for (size_t off = 0; off < count; off += max_elems) {
        const size_t cur = std::min(max_elems, count - off);
        const size_t nbytes = cur * sizeof(__nv_bfloat16);
        const int slot = next_slot_;
        next_slot_ = (next_slot_ + 1) % kRoceSlots;
        if (rank_ == 0) {
            stage_d2h_fast(d_send_[slot], h_send_[slot], d_buf + off, nbytes, stream);
        }
        sync_stream_or_event(pipe_ev_[0], stream);
        if (!rdma_exchange_pinned(slot, nbytes)) {
            die("DirectComm::bcast_bf16_from_r0 RDMA exchange failed");
        }
        if (rank_ == 1) {
            if (d_recv_[slot] != nullptr && nbytes >= 65536ULL && (nbytes & 15ULL) == 0ULL &&
                (reinterpret_cast<uintptr_t>(d_buf + off) & 15ULL) == 0ULL) {
                const size_t n_u4 = nbytes >> 4;
                k_copy_u4_from_nic<<<static_cast<int>((n_u4 + 255ULL) / 256ULL), 256, 0, stream>>>(
                    d_buf + off, d_recv_[slot], n_u4);
            } else {
                CUDA_CHECK(cudaMemcpyAsync(d_buf + off, h_recv_[slot], nbytes, cudaMemcpyHostToDevice, stream));
            }
        }
    }
}

void DirectComm::reduce_scatter_bf16(const __nv_bfloat16* d_in, __nv_bfloat16* d_out_shard, size_t elems_per_rank, cudaStream_t stream) {
    if (elems_per_rank == 0) return;
    if (world_size_ <= 1) {
        if (d_in != d_out_shard) {
            CUDA_CHECK(cudaMemcpyAsync(d_out_shard, d_in, elems_per_rank * sizeof(__nv_bfloat16),
                                       cudaMemcpyDeviceToDevice, stream));
        }
        return;
    }
    if (is_pcie_p2p()) {
        pcie_detail::reduce_scatter_bf16(*pcie_group_, rank_, d_in, d_out_shard, elems_per_rank, stream);
        stats_.allreduce_calls++;
        stats_.allreduce_bytes += elems_per_rank * sizeof(__nv_bfloat16);
        return;
    }
    const size_t nbytes = elems_per_rank * sizeof(__nv_bfloat16);
    if (is_roce_tp4()) {
        if (!ring_active_ || !d_ring_ctrl_ || !u4_aligned(d_in, d_out_shard, nbytes)) {
            die("RoceTp4 reduce_scatter_bf16 requires active RoCE ring & 16B alignment");
        }
        const __nv_bfloat16* mine = d_in + static_cast<size_t>(rank_) * elems_per_rank;
        if (d_out_shard != mine) {
            CUDA_CHECK(cudaMemcpyAsync(d_out_shard, mine, nbytes, cudaMemcpyDeviceToDevice, stream));
        }
        const uint8_t* in_cw  = reinterpret_cast<const uint8_t*>(d_in + static_cast<size_t>((rank_ + 1) & 3) * elems_per_rank);
        const uint8_t* in_ccw = reinterpret_cast<const uint8_t*>(d_in + static_cast<size_t>((rank_ + 3) & 3) * elems_per_rank);
        const uint8_t* in_opp = reinterpret_cast<const uint8_t*>(d_in + static_cast<size_t>((rank_ + 2) & 3) * elems_per_rank);
        // S + S/2 <= buf_bytes_ => cap = (buf_bytes_ / 2) & ~255 (12 MiB per chunk -> 18 MiB <= 24 MiB!)
        const size_t cap = (buf_bytes_ / 2ULL) & ~size_t{255};
        for (size_t off = 0; off < nbytes; off += cap) {
            const size_t cur = std::min(cap, nbytes - off);
            const size_t s0  = (cur >= 128ULL) ? ((cur / 2ULL) & ~63ULL) : cur;
            const size_t cur_u4 = cur >> 4;
            const size_t s0_u4  = s0 >> 4;
            const size_t n_max  = cur_u4 + std::max(s0_u4, cur_u4 - s0_u4);
            const int slot = next_slot_ & 1;
            next_slot_ ^= 1;
            if (stream_capturing(stream)) ++capture_ring_ops_;
            else ++ring_expected_seq_;
            k_stage_rs4_u4<<<static_cast<int>((n_max + 255ULL) / 256ULL), 256, 0, stream>>>(
                d_send_[slot], d_tp4_send_ccw_[slot],
                in_cw + off, in_ccw + off, in_opp + off, cur_u4, s0_u4);
            k_comm_ring_xchg_u4<<<1, 32, 0, stream>>>(
                nullptr, nullptr, 0, static_cast<CommRingCtrl*>(d_ring_ctrl_),
                static_cast<uint32_t>(slot), static_cast<uint32_t>(cur), kRingOpRS4);
            const size_t cnt = cur / sizeof(__nv_bfloat16);
            k_reduce_bf16_quad_ordered<<<static_cast<int>(((cnt + 3ULL) / 4ULL + 255ULL) / 256ULL), 256, 0, stream>>>(
                d_out_shard + off / sizeof(__nv_bfloat16),
                static_cast<const __nv_bfloat16*>(d_tp4_recv_[slot][0]),
                static_cast<const __nv_bfloat16*>(d_tp4_recv_[slot][1]),
                static_cast<const __nv_bfloat16*>(d_tp4_recv_[slot][2]),
                cnt, rank_);
        }
        stats_.allreduce_calls++;
        stats_.allreduce_bytes += nbytes;
        return;
    }
    if (ring_bulk_ok() && u4_aligned(d_in, d_out_shard, nbytes)) {
        const __nv_bfloat16* mine = d_in + static_cast<size_t>(rank_) * elems_per_rank;
        if (d_out_shard != mine) CUDA_CHECK(cudaMemcpyAsync(d_out_shard, mine, nbytes, cudaMemcpyDeviceToDevice, stream));
        ring_bulk(d_in + static_cast<size_t>(rank_ ^ 1) * elems_per_rank, nbytes, stream, [&](const void* got, size_t off, size_t cur) {
            const size_t cnt = cur / sizeof(__nv_bfloat16);
            k_reduce_bf16_pair_ordered<<<static_cast<int>(((cnt + 3ULL) / 4ULL + 255ULL) / 256ULL), 256, 0, stream>>>(
                d_out_shard + off / sizeof(__nv_bfloat16), static_cast<const __nv_bfloat16*>(got), cnt, rank_);
        });
        stats_.allreduce_calls++;
        stats_.allreduce_bytes += nbytes;
        return;
    }
    die("DirectComm::reduce_scatter_bf16 needs PCIe P2P or the RoCE ring");
}

namespace {

__device__ __forceinline__ uint8_t comm_ceil_pow2_ue8m0(float val) {
    if (!(val > 0.0f)) return 1u;
    const uint32_t bits = __float_as_uint(val);
    const int exp  = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    const int mant = static_cast<int>(bits & ((1u << 23) - 1u));
    int biased = exp + (mant != 0 ? 1 : 0) + 127;
    if (biased < 1) biased = 1;
    if (biased > 254) biased = 254;
    return static_cast<uint8_t>(biased);
}

__device__ __forceinline__ float comm_ue8m0_f32(uint8_t s) {
    if (s == 255u) return 0.0f;
    if (s == 0u) return __uint_as_float(0x00400000u);
    return __uint_as_float(static_cast<uint32_t>(s) << 23);
}

__device__ __forceinline__ uint32_t comm_f32x2_to_e4m3x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t r;
    asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %2, %1; cvt.u32.u16 %0, t;}" : "=r"(r) : "f"(lo), "f"(hi));
    return r;
#else
    __nv_fp8x2_e4m3 p(make_float2(fminf(fmaxf(lo, -448.0f), 448.0f), fminf(fmaxf(hi, -448.0f), 448.0f)));
    return static_cast<uint32_t>(p.__x);
#endif
}

__device__ __forceinline__ void comm_st_wt_u4(void* p, uint4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
#else
    *reinterpret_cast<uint4*>(p) = v;
#endif
}

__device__ __forceinline__ uint4 comm_ld_cv_u4(const void* p) {
    uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#else
    v = *reinterpret_cast<const uint4*>(p);
#endif
    return v;
}

__device__ __forceinline__ uint4 comm_pack16_bf16_to_mxfp8(const __nv_bfloat16* src_base, size_t data_off, int sub, uint8_t& out_sc) {
    const uint4 xv0 = __ldg(reinterpret_cast<const uint4*>(src_base + data_off));
    const uint4 xv1 = __ldg(reinterpret_cast<const uint4*>(src_base + data_off + 8ULL));
    float f[16];
    f[ 0] = __uint_as_float(xv0.x << 16); f[ 1] = __uint_as_float(xv0.x & 0xffff0000u);
    f[ 2] = __uint_as_float(xv0.y << 16); f[ 3] = __uint_as_float(xv0.y & 0xffff0000u);
    f[ 4] = __uint_as_float(xv0.z << 16); f[ 5] = __uint_as_float(xv0.z & 0xffff0000u);
    f[ 6] = __uint_as_float(xv0.w << 16); f[ 7] = __uint_as_float(xv0.w & 0xffff0000u);
    f[ 8] = __uint_as_float(xv1.x << 16); f[ 9] = __uint_as_float(xv1.x & 0xffff0000u);
    f[10] = __uint_as_float(xv1.y << 16); f[11] = __uint_as_float(xv1.y & 0xffff0000u);
    f[12] = __uint_as_float(xv1.z << 16); f[13] = __uint_as_float(xv1.z & 0xffff0000u);
    f[14] = __uint_as_float(xv1.w << 16); f[15] = __uint_as_float(xv1.w & 0xffff0000u);
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(f[i]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    out_sc = comm_ceil_pow2_ue8m0(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
    const float inv = __uint_as_float(static_cast<uint32_t>(254u - out_sc) << 23);
    uint4 out4;
    out4.x = comm_f32x2_to_e4m3x2(f[ 0] * inv, f[ 1] * inv) | (comm_f32x2_to_e4m3x2(f[ 2] * inv, f[ 3] * inv) << 16);
    out4.y = comm_f32x2_to_e4m3x2(f[ 4] * inv, f[ 5] * inv) | (comm_f32x2_to_e4m3x2(f[ 6] * inv, f[ 7] * inv) << 16);
    out4.z = comm_f32x2_to_e4m3x2(f[ 8] * inv, f[ 9] * inv) | (comm_f32x2_to_e4m3x2(f[10] * inv, f[11] * inv) << 16);
    out4.w = comm_f32x2_to_e4m3x2(f[12] * inv, f[13] * inv) | (comm_f32x2_to_e4m3x2(f[14] * inv, f[15] * inv) << 16);
    (void)sub;
    return out4;
}

__device__ __forceinline__ void comm_store_warp16_scales_wt(uint8_t* dst_sc_warp, uint8_t my_sc, int lane) {
    // 2 lanes per block -> even lanes 0,2,4,...,30 hold the 16 consecutive block scales for this warp!
    const uint32_t s_lo = static_cast<uint32_t>(my_sc);
    const uint32_t s1   = __shfl_down_sync(0xffffffffu, s_lo, 2);
    const uint32_t s2   = __shfl_down_sync(0xffffffffu, s_lo, 4);
    const uint32_t s3   = __shfl_down_sync(0xffffffffu, s_lo, 6);
    const uint32_t w    = s_lo | (s1 << 8) | (s2 << 16) | (s3 << 24); // valid on lanes 0, 8, 16, 24!
    const uint32_t w0   = __shfl_sync(0xffffffffu, w, 0);
    const uint32_t w1   = __shfl_sync(0xffffffffu, w, 8);
    const uint32_t w2   = __shfl_sync(0xffffffffu, w, 16);
    const uint32_t w3   = __shfl_sync(0xffffffffu, w, 24);
    if (lane == 0) comm_st_wt_u4(dst_sc_warp, make_uint4(w0, w1, w2, w3));
}

__device__ __forceinline__ uint4 comm_pack16_bf16_plus_i32_to_mxfp8(
    const __nv_bfloat16* src_base, const int32_t* i32_base, float i32_scale, size_t data_off, uint8_t& out_sc)
{
    const uint4 xv0 = __ldg(reinterpret_cast<const uint4*>(src_base + data_off));
    const uint4 xv1 = __ldg(reinterpret_cast<const uint4*>(src_base + data_off + 8ULL));
    const int4  iv0 = __ldg(reinterpret_cast<const int4*>(i32_base + data_off));
    const int4  iv1 = __ldg(reinterpret_cast<const int4*>(i32_base + data_off + 4ULL));
    const int4  iv2 = __ldg(reinterpret_cast<const int4*>(i32_base + data_off + 8ULL));
    const int4  iv3 = __ldg(reinterpret_cast<const int4*>(i32_base + data_off + 12ULL));
    float f[16];
    f[ 0] = fmaf(static_cast<float>(iv0.x), i32_scale, __uint_as_float(xv0.x << 16));
    f[ 1] = fmaf(static_cast<float>(iv0.y), i32_scale, __uint_as_float(xv0.x & 0xffff0000u));
    f[ 2] = fmaf(static_cast<float>(iv0.z), i32_scale, __uint_as_float(xv0.y << 16));
    f[ 3] = fmaf(static_cast<float>(iv0.w), i32_scale, __uint_as_float(xv0.y & 0xffff0000u));
    f[ 4] = fmaf(static_cast<float>(iv1.x), i32_scale, __uint_as_float(xv0.z << 16));
    f[ 5] = fmaf(static_cast<float>(iv1.y), i32_scale, __uint_as_float(xv0.z & 0xffff0000u));
    f[ 6] = fmaf(static_cast<float>(iv1.z), i32_scale, __uint_as_float(xv0.w << 16));
    f[ 7] = fmaf(static_cast<float>(iv1.w), i32_scale, __uint_as_float(xv0.w & 0xffff0000u));
    f[ 8] = fmaf(static_cast<float>(iv2.x), i32_scale, __uint_as_float(xv1.x << 16));
    f[ 9] = fmaf(static_cast<float>(iv2.y), i32_scale, __uint_as_float(xv1.x & 0xffff0000u));
    f[10] = fmaf(static_cast<float>(iv2.z), i32_scale, __uint_as_float(xv1.y << 16));
    f[11] = fmaf(static_cast<float>(iv2.w), i32_scale, __uint_as_float(xv1.y & 0xffff0000u));
    f[12] = fmaf(static_cast<float>(iv3.x), i32_scale, __uint_as_float(xv1.z << 16));
    f[13] = fmaf(static_cast<float>(iv3.y), i32_scale, __uint_as_float(xv1.z & 0xffff0000u));
    f[14] = fmaf(static_cast<float>(iv3.z), i32_scale, __uint_as_float(xv1.w << 16));
    f[15] = fmaf(static_cast<float>(iv3.w), i32_scale, __uint_as_float(xv1.w & 0xffff0000u));
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(f[i]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    out_sc = comm_ceil_pow2_ue8m0(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
    const float inv = __uint_as_float(static_cast<uint32_t>(254u - out_sc) << 23);
    uint4 out4;
    out4.x = comm_f32x2_to_e4m3x2(f[ 0] * inv, f[ 1] * inv) | (comm_f32x2_to_e4m3x2(f[ 2] * inv, f[ 3] * inv) << 16);
    out4.y = comm_f32x2_to_e4m3x2(f[ 4] * inv, f[ 5] * inv) | (comm_f32x2_to_e4m3x2(f[ 6] * inv, f[ 7] * inv) << 16);
    out4.z = comm_f32x2_to_e4m3x2(f[ 8] * inv, f[ 9] * inv) | (comm_f32x2_to_e4m3x2(f[10] * inv, f[11] * inv) << 16);
    out4.w = comm_f32x2_to_e4m3x2(f[12] * inv, f[13] * inv) | (comm_f32x2_to_e4m3x2(f[14] * inv, f[15] * inv) << 16);
    return out4;
}

// Wave G6d.5: Fused MoE (sh_down BF16 + routed i32 * scale) -> RS4 MXFP8 staging (eliminates 100 MB/layer roundtrip!)
__global__ void __launch_bounds__(256, 4) k_stage_rs4_bf16_plus_i32_to_mxfp8(
    uint8_t* __restrict__ send_cw,
    uint8_t* __restrict__ send_ccw,
    const __nv_bfloat16* __restrict__ in_cw,
    const __nv_bfloat16* __restrict__ in_ccw,
    const __nv_bfloat16* __restrict__ in_opp,
    const int32_t* __restrict__ i32_cw,
    const int32_t* __restrict__ i32_ccw,
    const int32_t* __restrict__ i32_opp,
    float i32_scale,
    size_t cur_e, size_t s_pack, size_t s0_bytes
) {
    const size_t tid_g    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t data_off = tid_g * 16ULL;
    if (data_off >= cur_e) return;
    const int    lane     = threadIdx.x & 31;
    const size_t warp_blk = (tid_g >> 5) * 16ULL;

    uint8_t sc_cw = 127u, sc_ccw = 127u, sc_opp = 127u;
    const uint4 o_cw  = comm_pack16_bf16_plus_i32_to_mxfp8(in_cw,  i32_cw,  i32_scale, data_off, sc_cw);
    const uint4 o_ccw = comm_pack16_bf16_plus_i32_to_mxfp8(in_ccw, i32_ccw, i32_scale, data_off, sc_ccw);
    const uint4 o_opp = comm_pack16_bf16_plus_i32_to_mxfp8(in_opp, i32_opp, i32_scale, data_off, sc_opp);

    comm_st_wt_u4(send_cw  + data_off, o_cw);
    comm_st_wt_u4(send_ccw + data_off, o_ccw);
    if (data_off < s0_bytes) {
        comm_st_wt_u4(send_cw  + s_pack + data_off, o_opp);
    } else {
        comm_st_wt_u4(send_ccw + s_pack + (data_off - s0_bytes), o_opp);
    }
    comm_store_warp16_scales_wt(send_cw  + cur_e + warp_blk, sc_cw,  lane);
    comm_store_warp16_scales_wt(send_ccw + cur_e + warp_blk, sc_ccw, lane);
    comm_store_warp16_scales_wt(send_ccw + s_pack + (cur_e + warp_blk - s0_bytes), sc_opp, lane);
}

// Wave G6d.5: Fallback helper to add scaled int32 MoE accumulator into BF16 buffer
__global__ void __launch_bounds__(256, 4) k_add_i32_scaled_to_bf16_opt(
    __nv_bfloat16* __restrict__ d_out, const int32_t* __restrict__ d_i32, float scale, size_t n_elems
) {
    const size_t i = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 2ULL;
    if (i + 1ULL >= n_elems) return;
    const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(d_out + i);
    const int2 b = __ldg(reinterpret_cast<const int2*>(d_i32 + i));
    *reinterpret_cast<__nv_bfloat162*>(d_out + i) = __floats2bfloat162_rn(
        fmaf(static_cast<float>(b.x), scale, __bfloat162float(a.x)),
        fmaf(static_cast<float>(b.y), scale, __bfloat162float(a.y)));
}

// Wave 2I: Coalesced 16B st.global.wt + 1-cycle PTX cvt.e4m3x2 + 16B warp-packed scale stores!
// Pack 32-elem BF16 blocks from 3 remote peer shards directly into RoceTp4 RS4 CW/CCW NIC send buffers
// (cur_e % 2048 == 0 => warp covers 512 elems = 16 blocks, 100% 16B-aligned!).
__global__ void __launch_bounds__(256, 4) k_stage_rs4_bf16_to_mxfp8(
    uint8_t* __restrict__ send_cw,
    uint8_t* __restrict__ send_ccw,
    const __nv_bfloat16* __restrict__ in_cw,
    const __nv_bfloat16* __restrict__ in_ccw,
    const __nv_bfloat16* __restrict__ in_opp,
    size_t cur_e, size_t s_pack, size_t s0_bytes
) {
    // 2 lanes per 32-elem block (16 elems/lane) -> 16 blocks/warp, 128 blocks/CTA!
    const size_t tid_g    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t data_off = tid_g * 16ULL;
    if (data_off >= cur_e) return;
    const int    lane     = threadIdx.x & 31;
    const int    sub      = lane & 1;
    const size_t warp_blk = (tid_g >> 5) * 16ULL;

    uint8_t sc_cw = 127u, sc_ccw = 127u, sc_opp = 127u;
    const uint4 o_cw  = comm_pack16_bf16_to_mxfp8(in_cw,  data_off, sub, sc_cw);
    const uint4 o_ccw = comm_pack16_bf16_to_mxfp8(in_ccw, data_off, sub, sc_ccw);
    const uint4 o_opp = comm_pack16_bf16_to_mxfp8(in_opp, data_off, sub, sc_opp);

    comm_st_wt_u4(send_cw  + data_off, o_cw);
    comm_st_wt_u4(send_ccw + data_off, o_ccw);
    if (data_off < s0_bytes) {
        comm_st_wt_u4(send_cw  + s_pack + data_off, o_opp);
    } else {
        comm_st_wt_u4(send_ccw + s_pack + (data_off - s0_bytes), o_opp);
    }
    comm_store_warp16_scales_wt(send_cw  + cur_e + warp_blk, sc_cw,  lane);
    comm_store_warp16_scales_wt(send_ccw + cur_e + warp_blk, sc_ccw, lane);
    // Scales live at offset cur_e + warp_blk >= s0_bytes (both multiples of 16!) => always in send_ccw!
    comm_store_warp16_scales_wt(send_ccw + s_pack + (cur_e + warp_blk - s0_bytes), sc_opp, lane);
}

__device__ __forceinline__ float2 comm_fp8x2_to_f32x2(uint16_t raw16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2_u;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_u) : "h"(raw16));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2_u));
#else
    __nv_fp8x2_e4m3 p;
    p.__x = static_cast<__nv_fp8x2_storage_t>(raw16);
    return static_cast<float2>(p);
#endif
}

__device__ __forceinline__ float comm_load_warp16_scale_cv(const uint8_t* p_sc_warp, int lane) {
    uint4 sv = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
    if (lane == 0) sv = comm_ld_cv_u4(p_sc_warp);
    const uint32_t w0 = __shfl_sync(0xffffffffu, sv.x, 0);
    const uint32_t w1 = __shfl_sync(0xffffffffu, sv.y, 0);
    const uint32_t w2 = __shfl_sync(0xffffffffu, sv.z, 0);
    const uint32_t w3 = __shfl_sync(0xffffffffu, sv.w, 0);
    const int biw = lane >> 1; // 0..15
    const uint32_t w = (biw < 4) ? w0 : ((biw < 8) ? w1 : ((biw < 12) ? w2 : w3));
    return comm_ue8m0_f32(static_cast<uint8_t>((w >> ((biw & 3) * 8)) & 0xFFu));
}

// Wave 2I: Coalesced 16B ld.global.cv.v4.u32 (115+ GB/s!) + 1 warp-wide 16B scale read + 1-cycle PTX cvt.rn.f16x2.e4m3x2!
__global__ void __launch_bounds__(256, 4) k_reduce_mxfp8_quad_ordered_to_bf16(
    __nv_bfloat16* __restrict__ d_out,
    const uint8_t* __restrict__ p_cw,
    const uint8_t* __restrict__ p_ccw,
    const uint8_t* __restrict__ p_opp,
    const __nv_bfloat16* __restrict__ d_add_opt,
    size_t cur_e, int rank
) {
    const size_t tid_g = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t idx   = tid_g * 16ULL;
    if (idx >= cur_e) return;
    const int    lane     = threadIdx.x & 31;
    const size_t warp_blk = (tid_g >> 5) * 16ULL;

    const float sc_cw  = comm_load_warp16_scale_cv(p_cw  + cur_e + warp_blk, lane);
    const float sc_ccw = comm_load_warp16_scale_cv(p_ccw + cur_e + warp_blk, lane);
    const float sc_opp = comm_load_warp16_scale_cv(p_opp + cur_e + warp_blk, lane);

    const uint4 cw4  = comm_ld_cv_u4(p_cw  + idx);
    const uint4 ccw4 = comm_ld_cv_u4(p_ccw + idx);
    const uint4 opp4 = comm_ld_cv_u4(p_opp + idx);

    auto reduce_half8 = [&](uint32_t c0, uint32_t c1, uint32_t k0, uint32_t k1, uint32_t o0, uint32_t o1, size_t off8) {
        const uint4 loc4 = *reinterpret_cast<const uint4*>(d_out + off8);
        float fl[8], fcw[8], fccw[8], fopp[8];
        fl[0] = __uint_as_float(loc4.x << 16); fl[1] = __uint_as_float(loc4.x & 0xffff0000u);
        fl[2] = __uint_as_float(loc4.y << 16); fl[3] = __uint_as_float(loc4.y & 0xffff0000u);
        fl[4] = __uint_as_float(loc4.z << 16); fl[5] = __uint_as_float(loc4.z & 0xffff0000u);
        fl[6] = __uint_as_float(loc4.w << 16); fl[7] = __uint_as_float(loc4.w & 0xffff0000u);
        auto unpack8 = [](uint32_t u0, uint32_t u1, float sc, float out[8]) {
            const float2 f0 = comm_fp8x2_to_f32x2(static_cast<uint16_t>(u0 & 0xFFFFu));
            const float2 f1 = comm_fp8x2_to_f32x2(static_cast<uint16_t>(u0 >> 16));
            const float2 f2 = comm_fp8x2_to_f32x2(static_cast<uint16_t>(u1 & 0xFFFFu));
            const float2 f3 = comm_fp8x2_to_f32x2(static_cast<uint16_t>(u1 >> 16));
            out[0] = f0.x * sc; out[1] = f0.y * sc;
            out[2] = f1.x * sc; out[3] = f1.y * sc;
            out[4] = f2.x * sc; out[5] = f2.y * sc;
            out[6] = f3.x * sc; out[7] = f3.y * sc;
        };
        unpack8(c0, c1, sc_cw,  fcw);
        unpack8(k0, k1, sc_ccw, fccw);
        unpack8(o0, o1, sc_opp, fopp);
        float s[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float r0, r1, r2, r3;
            if (rank == 0)      { r0 = fl[i];   r1 = fcw[i];  r2 = fopp[i]; r3 = fccw[i]; }
            else if (rank == 1) { r0 = fccw[i]; r1 = fl[i];   r2 = fcw[i];  r3 = fopp[i]; }
            else if (rank == 2) { r0 = fopp[i]; r1 = fccw[i]; r2 = fl[i];   r3 = fcw[i];  }
            else                { r0 = fcw[i];  r1 = fopp[i]; r2 = fccw[i]; r3 = fl[i];   }
            s[i] = (r0 + r1) + (r2 + r3);
        }
        if (d_add_opt != nullptr) {
            const uint4 a4 = __ldg(reinterpret_cast<const uint4*>(d_add_opt + off8));
            const __nv_bfloat162 r0 = __floats2bfloat162_rn(s[0], s[1]);
            const __nv_bfloat162 r1 = __floats2bfloat162_rn(s[2], s[3]);
            const __nv_bfloat162 r2 = __floats2bfloat162_rn(s[4], s[5]);
            const __nv_bfloat162 r3 = __floats2bfloat162_rn(s[6], s[7]);
            const uint32_t u0 = *reinterpret_cast<const uint32_t*>(&r0);
            const uint32_t u1 = *reinterpret_cast<const uint32_t*>(&r1);
            const uint32_t u2 = *reinterpret_cast<const uint32_t*>(&r2);
            const uint32_t u3 = *reinterpret_cast<const uint32_t*>(&r3);
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(__uint_as_float(u0 << 16) + __uint_as_float(a4.x << 16),
                                                            __uint_as_float(u0 & 0xffff0000u) + __uint_as_float(a4.x & 0xffff0000u));
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(__uint_as_float(u1 << 16) + __uint_as_float(a4.y << 16),
                                                            __uint_as_float(u1 & 0xffff0000u) + __uint_as_float(a4.y & 0xffff0000u));
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(__uint_as_float(u2 << 16) + __uint_as_float(a4.z << 16),
                                                            __uint_as_float(u2 & 0xffff0000u) + __uint_as_float(a4.z & 0xffff0000u));
            const __nv_bfloat162 b3 = __floats2bfloat162_rn(__uint_as_float(u3 << 16) + __uint_as_float(a4.w << 16),
                                                            __uint_as_float(u3 & 0xffff0000u) + __uint_as_float(a4.w & 0xffff0000u));
            uint4 out4;
            out4.x = *reinterpret_cast<const uint32_t*>(&b0);
            out4.y = *reinterpret_cast<const uint32_t*>(&b1);
            out4.z = *reinterpret_cast<const uint32_t*>(&b2);
            out4.w = *reinterpret_cast<const uint32_t*>(&b3);
            *reinterpret_cast<uint4*>(d_out + off8) = out4;
            return;
        }
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(s[0], s[1]);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(s[2], s[3]);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(s[4], s[5]);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(s[6], s[7]);
        uint4 out4;
        out4.x = *reinterpret_cast<const uint32_t*>(&b0);
        out4.y = *reinterpret_cast<const uint32_t*>(&b1);
        out4.z = *reinterpret_cast<const uint32_t*>(&b2);
        out4.w = *reinterpret_cast<const uint32_t*>(&b3);
        *reinterpret_cast<uint4*>(d_out + off8) = out4;
    };
    reduce_half8(cw4.x, cw4.y, ccw4.x, ccw4.y, opp4.x, opp4.y, idx);
    reduce_half8(cw4.z, cw4.w, ccw4.z, ccw4.w, opp4.z, opp4.w, idx + 8ULL);
}

// Wave G3c+G5.2c+G6d.5: Fused RS4 quad-reduce (+ optional routed MoE i32 add!) -> write reduced BF16 (or add into d_h_mine!) AND stage MXFP8 for AG4!
__global__ void __launch_bounds__(256, 4) k_reduce_mxfp8_quad_to_bf16_and_mxfp8(
    __nv_bfloat16* __restrict__ d_mine_bf16,
    __nv_bfloat16* __restrict__ d_h_mine, // optional: if non-null, d_h_mine += reduced instead of writing d_mine_bf16!
    uint8_t*       __restrict__ d_next_send_pack,
    const uint8_t* __restrict__ p_cw,
    const uint8_t* __restrict__ p_ccw,
    const uint8_t* __restrict__ p_opp,
    size_t cur_e, int rank,
    const int32_t* __restrict__ d_i32_mine = nullptr,
    float i32_scale = 0.0f
) {
    const size_t tid_g = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t idx   = tid_g * 16ULL;
    if (idx >= cur_e) return;
    const int    lane     = threadIdx.x & 31;
    const size_t warp_blk = (tid_g >> 5) * 16ULL;

    const float sc_cw  = comm_load_warp16_scale_cv(p_cw  + cur_e + warp_blk, lane);
    const float sc_ccw = comm_load_warp16_scale_cv(p_ccw + cur_e + warp_blk, lane);
    const float sc_opp = comm_load_warp16_scale_cv(p_opp + cur_e + warp_blk, lane);

    const uint4 cw4  = comm_ld_cv_u4(p_cw  + idx);
    const uint4 ccw4 = comm_ld_cv_u4(p_ccw + idx);
    const uint4 opp4 = comm_ld_cv_u4(p_opp + idx);

    float vals[16];
    auto reduce_half8 = [&](uint32_t c0, uint32_t c1, uint32_t k0, uint32_t k1, uint32_t o0, uint32_t o1, size_t off8, float* out8) {
        const uint4 loc4 = *reinterpret_cast<const uint4*>(d_mine_bf16 + off8);
        float fl[8], fcw[8], fccw[8], fopp[8];
        fl[0] = __uint_as_float(loc4.x << 16); fl[1] = __uint_as_float(loc4.x & 0xffff0000u);
        fl[2] = __uint_as_float(loc4.y << 16); fl[3] = __uint_as_float(loc4.y & 0xffff0000u);
        fl[4] = __uint_as_float(loc4.z << 16); fl[5] = __uint_as_float(loc4.z & 0xffff0000u);
        fl[6] = __uint_as_float(loc4.w << 16); fl[7] = __uint_as_float(loc4.w & 0xffff0000u);
        if (d_i32_mine != nullptr) {
            const int4 iv0 = __ldg(reinterpret_cast<const int4*>(d_i32_mine + off8));
            const int4 iv1 = __ldg(reinterpret_cast<const int4*>(d_i32_mine + off8 + 4ULL));
            fl[0] = fmaf(static_cast<float>(iv0.x), i32_scale, fl[0]);
            fl[1] = fmaf(static_cast<float>(iv0.y), i32_scale, fl[1]);
            fl[2] = fmaf(static_cast<float>(iv0.z), i32_scale, fl[2]);
            fl[3] = fmaf(static_cast<float>(iv0.w), i32_scale, fl[3]);
            fl[4] = fmaf(static_cast<float>(iv1.x), i32_scale, fl[4]);
            fl[5] = fmaf(static_cast<float>(iv1.y), i32_scale, fl[5]);
            fl[6] = fmaf(static_cast<float>(iv1.z), i32_scale, fl[6]);
            fl[7] = fmaf(static_cast<float>(iv1.w), i32_scale, fl[7]);
        }
        auto unpack8 = [](uint32_t u0, uint32_t u1, float sc, float out[8]) {
            const float2 f0 = comm_fp8x2_to_f32x2(static_cast<uint16_t>(u0 & 0xFFFFu));
            const float2 f1 = comm_fp8x2_to_f32x2(static_cast<uint16_t>(u0 >> 16));
            const float2 f2 = comm_fp8x2_to_f32x2(static_cast<uint16_t>(u1 & 0xFFFFu));
            const float2 f3 = comm_fp8x2_to_f32x2(static_cast<uint16_t>(u1 >> 16));
            out[0] = f0.x * sc; out[1] = f0.y * sc;
            out[2] = f1.x * sc; out[3] = f1.y * sc;
            out[4] = f2.x * sc; out[5] = f2.y * sc;
            out[6] = f3.x * sc; out[7] = f3.y * sc;
        };
        unpack8(c0, c1, sc_cw,  fcw);
        unpack8(k0, k1, sc_ccw, fccw);
        unpack8(o0, o1, sc_opp, fopp);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float r0, r1, r2, r3;
            if (rank == 0)      { r0 = fl[i];   r1 = fcw[i];  r2 = fopp[i]; r3 = fccw[i]; }
            else if (rank == 1) { r0 = fccw[i]; r1 = fl[i];   r2 = fcw[i];  r3 = fopp[i]; }
            else if (rank == 2) { r0 = fopp[i]; r1 = fccw[i]; r2 = fl[i];   r3 = fcw[i];  }
            else                { r0 = fcw[i];  r1 = fopp[i]; r2 = fccw[i]; r3 = fl[i];   }
            out8[i] = (r0 + r1) + (r2 + r3);
        }
        if (d_h_mine != nullptr) {
            const uint4 h4 = *reinterpret_cast<const uint4*>(d_h_mine + off8);
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(__uint_as_float(h4.x << 16) + out8[0], __uint_as_float(h4.x & 0xffff0000u) + out8[1]);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(__uint_as_float(h4.y << 16) + out8[2], __uint_as_float(h4.y & 0xffff0000u) + out8[3]);
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(__uint_as_float(h4.z << 16) + out8[4], __uint_as_float(h4.z & 0xffff0000u) + out8[5]);
            const __nv_bfloat162 b3 = __floats2bfloat162_rn(__uint_as_float(h4.w << 16) + out8[6], __uint_as_float(h4.w & 0xffff0000u) + out8[7]);
            *reinterpret_cast<uint4*>(d_h_mine + off8) = make_uint4(
                *reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1),
                *reinterpret_cast<const uint32_t*>(&b2), *reinterpret_cast<const uint32_t*>(&b3));
        } else {
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(out8[0], out8[1]);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(out8[2], out8[3]);
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(out8[4], out8[5]);
            const __nv_bfloat162 b3 = __floats2bfloat162_rn(out8[6], out8[7]);
            *reinterpret_cast<uint4*>(d_mine_bf16 + off8) = make_uint4(
                *reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1),
                *reinterpret_cast<const uint32_t*>(&b2), *reinterpret_cast<const uint32_t*>(&b3));
        }
    };
    reduce_half8(cw4.x, cw4.y, ccw4.x, ccw4.y, opp4.x, opp4.y, idx, vals);
    reduce_half8(cw4.z, cw4.w, ccw4.z, ccw4.w, opp4.z, opp4.w, idx + 8ULL, vals + 8);

    // Quantize the same 16 reduced values directly into MXFP8 (32-elem pair via lane^1!)
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(vals[i]));
    const float pair_max = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    const uint8_t sc_u8 = comm_ceil_pow2_ue8m0(fmaxf(pair_max, 1e-4f) * (1.0f / 448.0f));
    const float inv_sc = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
    uint4 o4;
    o4.x = comm_f32x2_to_e4m3x2(vals[ 0] * inv_sc, vals[ 1] * inv_sc) | (comm_f32x2_to_e4m3x2(vals[ 2] * inv_sc, vals[ 3] * inv_sc) << 16);
    o4.y = comm_f32x2_to_e4m3x2(vals[ 4] * inv_sc, vals[ 5] * inv_sc) | (comm_f32x2_to_e4m3x2(vals[ 6] * inv_sc, vals[ 7] * inv_sc) << 16);
    o4.z = comm_f32x2_to_e4m3x2(vals[ 8] * inv_sc, vals[ 9] * inv_sc) | (comm_f32x2_to_e4m3x2(vals[10] * inv_sc, vals[11] * inv_sc) << 16);
    o4.w = comm_f32x2_to_e4m3x2(vals[12] * inv_sc, vals[13] * inv_sc) | (comm_f32x2_to_e4m3x2(vals[14] * inv_sc, vals[15] * inv_sc) << 16);
    comm_st_wt_u4(d_next_send_pack + idx, o4);
    comm_store_warp16_scales_wt(d_next_send_pack + cur_e + warp_blk, sc_u8, lane);
}

// Wave G6d: Fused Row-Wise RS4 Quad-Reduce + Residual Add + RMSNorm + MXFP8 AG4 Stage!
// 1 CTA = 1 complete row of 6144 (384 threads x 16 elems = 6144 exact, 12 warps -> 0 tail checks, 0 extra d_h reads!)
__global__ void __launch_bounds__(384, 2) k_reduce_mxfp8_quad_to_bf16_and_mxfp8_res_rmsnorm(
    const __nv_bfloat16* __restrict__ d_mine_bf16,
    __nv_bfloat16*       __restrict__ d_h_mine,
    const __nv_bfloat16* __restrict__ d_norm_w,
    __nv_bfloat16*       __restrict__ d_norm_out_mine,
    uint8_t*             __restrict__ d_next_send_pack,
    const uint8_t*       __restrict__ p_cw,
    const uint8_t*       __restrict__ p_ccw,
    const uint8_t*       __restrict__ p_opp,
    size_t cur_e, int rank, float eps
) {
    const size_t row     = static_cast<size_t>(blockIdx.x);
    const size_t col     = static_cast<size_t>(threadIdx.x) * 16ULL; // 0..6128
    const size_t idx     = row * kHiddenSize + col;
    const int    wid     = threadIdx.x >> 5;  // 0..11
    const int    lane    = threadIdx.x & 31;
    const size_t warp_blk = (row * 12ULL + static_cast<size_t>(wid)) * 16ULL;

    const float sc_cw  = comm_load_warp16_scale_cv(p_cw  + cur_e + warp_blk, lane);
    const float sc_ccw = comm_load_warp16_scale_cv(p_ccw + cur_e + warp_blk, lane);
    const float sc_opp = comm_load_warp16_scale_cv(p_opp + cur_e + warp_blk, lane);

    const uint4 cw4  = comm_ld_cv_u4(p_cw  + idx);
    const uint4 ccw4 = comm_ld_cv_u4(p_ccw + idx);
    const uint4 opp4 = comm_ld_cv_u4(p_opp + idx);

    float vals[16];
    float hnew[16];
    auto reduce_half8 = [&](uint32_t c0, uint32_t c1, uint32_t k0, uint32_t k1, uint32_t o0, uint32_t o1,
                            size_t off8, float* out8, float* hout8) {
        const uint4 loc4 = *reinterpret_cast<const uint4*>(d_mine_bf16 + off8);
        const uint4 h4   = *reinterpret_cast<const uint4*>(d_h_mine + off8);
        float fl[8], fh[8], fcw[8], fccw[8], fopp[8];
        fl[0] = __uint_as_float(loc4.x << 16); fl[1] = __uint_as_float(loc4.x & 0xffff0000u);
        fl[2] = __uint_as_float(loc4.y << 16); fl[3] = __uint_as_float(loc4.y & 0xffff0000u);
        fl[4] = __uint_as_float(loc4.z << 16); fl[5] = __uint_as_float(loc4.z & 0xffff0000u);
        fl[6] = __uint_as_float(loc4.w << 16); fl[7] = __uint_as_float(loc4.w & 0xffff0000u);
        fh[0] = __uint_as_float(h4.x << 16);   fh[1] = __uint_as_float(h4.x & 0xffff0000u);
        fh[2] = __uint_as_float(h4.y << 16);   fh[3] = __uint_as_float(h4.y & 0xffff0000u);
        fh[4] = __uint_as_float(h4.z << 16);   fh[5] = __uint_as_float(h4.z & 0xffff0000u);
        fh[6] = __uint_as_float(h4.w << 16);   fh[7] = __uint_as_float(h4.w & 0xffff0000u);
        auto unpack8 = [](uint32_t u0, uint32_t u1, float sc, float out[8]) {
            const float2 f0 = comm_fp8x2_to_f32x2(static_cast<uint16_t>(u0 & 0xFFFFu));
            const float2 f1 = comm_fp8x2_to_f32x2(static_cast<uint16_t>(u0 >> 16));
            const float2 f2 = comm_fp8x2_to_f32x2(static_cast<uint16_t>(u1 & 0xFFFFu));
            const float2 f3 = comm_fp8x2_to_f32x2(static_cast<uint16_t>(u1 >> 16));
            out[0] = f0.x * sc; out[1] = f0.y * sc;
            out[2] = f1.x * sc; out[3] = f1.y * sc;
            out[4] = f2.x * sc; out[5] = f2.y * sc;
            out[6] = f3.x * sc; out[7] = f3.y * sc;
        };
        unpack8(c0, c1, sc_cw,  fcw);
        unpack8(k0, k1, sc_ccw, fccw);
        unpack8(o0, o1, sc_opp, fopp);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float r0, r1, r2, r3;
            if (rank == 0)      { r0 = fl[i];   r1 = fcw[i];  r2 = fopp[i]; r3 = fccw[i]; }
            else if (rank == 1) { r0 = fccw[i]; r1 = fl[i];   r2 = fcw[i];  r3 = fopp[i]; }
            else if (rank == 2) { r0 = fopp[i]; r1 = fccw[i]; r2 = fl[i];   r3 = fcw[i];  }
            else                { r0 = fcw[i];  r1 = fopp[i]; r2 = fccw[i]; r3 = fl[i];   }
            out8[i] = (r0 + r1) + (r2 + r3);
        }
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(fh[0] + out8[0], fh[1] + out8[1]);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(fh[2] + out8[2], fh[3] + out8[3]);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(fh[4] + out8[4], fh[5] + out8[5]);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(fh[6] + out8[6], fh[7] + out8[7]);
        *reinterpret_cast<uint4*>(d_h_mine + off8) = make_uint4(
            *reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1),
            *reinterpret_cast<const uint32_t*>(&b2), *reinterpret_cast<const uint32_t*>(&b3));
        // Match standalone rms_norm(d_h_mine) bit-for-bit using the BF16-rounded residual!
        const float2 p0 = __bfloat1622float2(b0), p1 = __bfloat1622float2(b1);
        const float2 p2 = __bfloat1622float2(b2), p3 = __bfloat1622float2(b3);
        hout8[0] = p0.x; hout8[1] = p0.y; hout8[2] = p1.x; hout8[3] = p1.y;
        hout8[4] = p2.x; hout8[5] = p2.y; hout8[6] = p3.x; hout8[7] = p3.y;
    };
    reduce_half8(cw4.x, cw4.y, ccw4.x, ccw4.y, opp4.x, opp4.y, idx, vals, hnew);
    reduce_half8(cw4.z, cw4.w, ccw4.z, ccw4.w, opp4.z, opp4.w, idx + 8ULL, vals + 8, hnew + 8);

    // Stage MXFP8 for AG4
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(vals[i]));
    const float pair_max = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    const uint8_t sc_u8 = comm_ceil_pow2_ue8m0(fmaxf(pair_max, 1e-4f) * (1.0f / 448.0f));
    const float inv_sc = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
    uint4 o4;
    o4.x = comm_f32x2_to_e4m3x2(vals[ 0] * inv_sc, vals[ 1] * inv_sc) | (comm_f32x2_to_e4m3x2(vals[ 2] * inv_sc, vals[ 3] * inv_sc) << 16);
    o4.y = comm_f32x2_to_e4m3x2(vals[ 4] * inv_sc, vals[ 5] * inv_sc) | (comm_f32x2_to_e4m3x2(vals[ 6] * inv_sc, vals[ 7] * inv_sc) << 16);
    o4.z = comm_f32x2_to_e4m3x2(vals[ 8] * inv_sc, vals[ 9] * inv_sc) | (comm_f32x2_to_e4m3x2(vals[10] * inv_sc, vals[11] * inv_sc) << 16);
    o4.w = comm_f32x2_to_e4m3x2(vals[12] * inv_sc, vals[13] * inv_sc) | (comm_f32x2_to_e4m3x2(vals[14] * inv_sc, vals[15] * inv_sc) << 16);
    comm_st_wt_u4(d_next_send_pack + idx, o4);
    comm_store_warp16_scales_wt(d_next_send_pack + cur_e + warp_blk, sc_u8, lane);

    // Fused RMSNorm across all 12 warps (0 extra DRAM reads of d_h_mine!)
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) sq = fmaf(hnew[i], hnew[i], sq);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    __shared__ float s_sq[12];
    if (lane == 0) s_sq[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 12) ? s_sq[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) t += __shfl_xor_sync(0xFFFFFFFFu, t, off);
        if (lane == 0) s_sq[0] = rsqrtf(t * (1.0f / static_cast<float>(kHiddenSize)) + eps);
    }
    __syncthreads();
    const float inv_rms = s_sq[0];
    auto write_norm8 = [&](const float* hv, size_t col_off, size_t out_off) {
        const uint4 w4 = __ldg(reinterpret_cast<const uint4*>(d_norm_w + col_off));
        const __nv_bfloat162 n0 = __floats2bfloat162_rn(hv[0] * inv_rms * __uint_as_float(w4.x << 16), hv[1] * inv_rms * __uint_as_float(w4.x & 0xffff0000u));
        const __nv_bfloat162 n1 = __floats2bfloat162_rn(hv[2] * inv_rms * __uint_as_float(w4.y << 16), hv[3] * inv_rms * __uint_as_float(w4.y & 0xffff0000u));
        const __nv_bfloat162 n2 = __floats2bfloat162_rn(hv[4] * inv_rms * __uint_as_float(w4.z << 16), hv[5] * inv_rms * __uint_as_float(w4.z & 0xffff0000u));
        const __nv_bfloat162 n3 = __floats2bfloat162_rn(hv[6] * inv_rms * __uint_as_float(w4.w << 16), hv[7] * inv_rms * __uint_as_float(w4.w & 0xffff0000u));
        *reinterpret_cast<uint4*>(d_norm_out_mine + out_off) = make_uint4(
            *reinterpret_cast<const uint32_t*>(&n0), *reinterpret_cast<const uint32_t*>(&n1),
            *reinterpret_cast<const uint32_t*>(&n2), *reinterpret_cast<const uint32_t*>(&n3));
    };
    write_norm8(hnew,     col,        idx);
    write_norm8(hnew + 8, col + 8ULL, idx + 8ULL);
}

// Wave G6d: Fused Row-Wise 3-Peer AG4 MXFP8 Unpack + Residual Add + RMSNorm (dim3(R, 3) CTAs x 384 threads!)
__global__ void __launch_bounds__(384, 2) k_unpack_mxfp8_tp4_all3_res_rmsnorm(
    __nv_bfloat16*       __restrict__ h_cw,
    __nv_bfloat16*       __restrict__ h_ccw,
    __nv_bfloat16*       __restrict__ h_opp,
    __nv_bfloat16*       __restrict__ n_cw,
    __nv_bfloat16*       __restrict__ n_ccw,
    __nv_bfloat16*       __restrict__ n_opp,
    const __nv_bfloat16* __restrict__ d_norm_w,
    const uint8_t*       __restrict__ p_cw,
    const uint8_t*       __restrict__ p_ccw,
    const uint8_t*       __restrict__ p_opp,
    size_t cur_e, float eps
) {
    const int    peer    = blockIdx.y; // 0=cw, 1=ccw, 2=opp
    const size_t row     = static_cast<size_t>(blockIdx.x);
    const size_t col     = static_cast<size_t>(threadIdx.x) * 16ULL;
    const size_t idx     = row * kHiddenSize + col;
    const int    wid     = threadIdx.x >> 5;
    const int    lane    = threadIdx.x & 31;
    const size_t warp_blk = (row * 12ULL + static_cast<size_t>(wid)) * 16ULL;

    __nv_bfloat16* dst_h = (peer == 0) ? h_cw  : ((peer == 1) ? h_ccw  : h_opp);
    __nv_bfloat16* dst_n = (peer == 0) ? n_cw  : ((peer == 1) ? n_ccw  : n_opp);
    const uint8_t* src   = (peer == 0) ? p_cw  : ((peer == 1) ? p_ccw  : p_opp);

    const float sc = comm_load_warp16_scale_cv(src + cur_e + warp_blk, lane);
    const uint4 v4 = comm_ld_cv_u4(src + idx);
    float hnew[16];
    auto add8 = [&](uint32_t u0, uint32_t u1, size_t off8, float* hout8) {
        const float2 f0 = comm_fp8x2_to_f32x2(static_cast<uint16_t>(u0 & 0xFFFFu));
        const float2 f1 = comm_fp8x2_to_f32x2(static_cast<uint16_t>(u0 >> 16));
        const float2 f2 = comm_fp8x2_to_f32x2(static_cast<uint16_t>(u1 & 0xFFFFu));
        const float2 f3 = comm_fp8x2_to_f32x2(static_cast<uint16_t>(u1 >> 16));
        const uint4 h4 = *reinterpret_cast<const uint4*>(dst_h + off8);
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(__uint_as_float(h4.x << 16) + f0.x * sc, __uint_as_float(h4.x & 0xffff0000u) + f0.y * sc);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(__uint_as_float(h4.y << 16) + f1.x * sc, __uint_as_float(h4.y & 0xffff0000u) + f1.y * sc);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(__uint_as_float(h4.z << 16) + f2.x * sc, __uint_as_float(h4.z & 0xffff0000u) + f2.y * sc);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(__uint_as_float(h4.w << 16) + f3.x * sc, __uint_as_float(h4.w & 0xffff0000u) + f3.y * sc);
        *reinterpret_cast<uint4*>(dst_h + off8) = make_uint4(
            *reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1),
            *reinterpret_cast<const uint32_t*>(&b2), *reinterpret_cast<const uint32_t*>(&b3));
        const float2 p0 = __bfloat1622float2(b0), p1 = __bfloat1622float2(b1);
        const float2 p2 = __bfloat1622float2(b2), p3 = __bfloat1622float2(b3);
        hout8[0] = p0.x; hout8[1] = p0.y; hout8[2] = p1.x; hout8[3] = p1.y;
        hout8[4] = p2.x; hout8[5] = p2.y; hout8[6] = p3.x; hout8[7] = p3.y;
    };
    add8(v4.x, v4.y, idx, hnew);
    add8(v4.z, v4.w, idx + 8ULL, hnew + 8);

    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) sq = fmaf(hnew[i], hnew[i], sq);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    __shared__ float s_sq[12];
    if (lane == 0) s_sq[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 12) ? s_sq[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) t += __shfl_xor_sync(0xFFFFFFFFu, t, off);
        if (lane == 0) s_sq[0] = rsqrtf(t * (1.0f / static_cast<float>(kHiddenSize)) + eps);
    }
    __syncthreads();
    const float inv_rms = s_sq[0];
    auto write_norm8 = [&](const float* hv, size_t col_off, size_t out_off) {
        const uint4 w4 = __ldg(reinterpret_cast<const uint4*>(d_norm_w + col_off));
        const __nv_bfloat162 n0 = __floats2bfloat162_rn(hv[0] * inv_rms * __uint_as_float(w4.x << 16), hv[1] * inv_rms * __uint_as_float(w4.x & 0xffff0000u));
        const __nv_bfloat162 n1 = __floats2bfloat162_rn(hv[2] * inv_rms * __uint_as_float(w4.y << 16), hv[3] * inv_rms * __uint_as_float(w4.y & 0xffff0000u));
        const __nv_bfloat162 n2 = __floats2bfloat162_rn(hv[4] * inv_rms * __uint_as_float(w4.z << 16), hv[5] * inv_rms * __uint_as_float(w4.z & 0xffff0000u));
        const __nv_bfloat162 n3 = __floats2bfloat162_rn(hv[6] * inv_rms * __uint_as_float(w4.w << 16), hv[7] * inv_rms * __uint_as_float(w4.w & 0xffff0000u));
        *reinterpret_cast<uint4*>(dst_n + out_off) = make_uint4(
            *reinterpret_cast<const uint32_t*>(&n0), *reinterpret_cast<const uint32_t*>(&n1),
            *reinterpret_cast<const uint32_t*>(&n2), *reinterpret_cast<const uint32_t*>(&n3));
    };
    write_norm8(hnew,     col,        idx);
    write_norm8(hnew + 8, col + 8ULL, idx + 8ULL);
}

// Wave G3c+G5.2c: Single-launch 3-peer MXFP8 Unpack (with optional fused += into d_h!)
template <bool FUSE_ADD>
__global__ void __launch_bounds__(256, 4) k_unpack_mxfp8_tp4_all3(
    __nv_bfloat16* __restrict__ out_cw,
    __nv_bfloat16* __restrict__ out_ccw,
    __nv_bfloat16* __restrict__ out_opp,
    const uint8_t* __restrict__ p_cw,
    const uint8_t* __restrict__ p_ccw,
    const uint8_t* __restrict__ p_opp,
    size_t cur_e
) {
    const size_t tid_g = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t idx   = tid_g * 16ULL;
    if (idx >= cur_e) return;
    const int    lane     = threadIdx.x & 31;
    const size_t warp_blk = (tid_g >> 5) * 16ULL;
    auto do_peer = [&](__nv_bfloat16* dst, const uint8_t* src) {
        const float sc = comm_load_warp16_scale_cv(src + cur_e + warp_blk, lane);
        const uint4 v4 = comm_ld_cv_u4(src + idx);
        auto write8 = [&](uint32_t u0, uint32_t u1, size_t off8) {
            const float2 f0 = comm_fp8x2_to_f32x2(static_cast<uint16_t>(u0 & 0xFFFFu));
            const float2 f1 = comm_fp8x2_to_f32x2(static_cast<uint16_t>(u0 >> 16));
            const float2 f2 = comm_fp8x2_to_f32x2(static_cast<uint16_t>(u1 & 0xFFFFu));
            const float2 f3 = comm_fp8x2_to_f32x2(static_cast<uint16_t>(u1 >> 16));
            if constexpr (FUSE_ADD) {
                const uint4 h4 = *reinterpret_cast<const uint4*>(dst + off8);
                const __nv_bfloat162 b0 = __floats2bfloat162_rn(__uint_as_float(h4.x << 16) + f0.x * sc, __uint_as_float(h4.x & 0xffff0000u) + f0.y * sc);
                const __nv_bfloat162 b1 = __floats2bfloat162_rn(__uint_as_float(h4.y << 16) + f1.x * sc, __uint_as_float(h4.y & 0xffff0000u) + f1.y * sc);
                const __nv_bfloat162 b2 = __floats2bfloat162_rn(__uint_as_float(h4.z << 16) + f2.x * sc, __uint_as_float(h4.z & 0xffff0000u) + f2.y * sc);
                const __nv_bfloat162 b3 = __floats2bfloat162_rn(__uint_as_float(h4.w << 16) + f3.x * sc, __uint_as_float(h4.w & 0xffff0000u) + f3.y * sc);
                *reinterpret_cast<uint4*>(dst + off8) = make_uint4(
                    *reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1),
                    *reinterpret_cast<const uint32_t*>(&b2), *reinterpret_cast<const uint32_t*>(&b3));
            } else {
                const __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x * sc, f0.y * sc);
                const __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x * sc, f1.y * sc);
                const __nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x * sc, f2.y * sc);
                const __nv_bfloat162 b3 = __floats2bfloat162_rn(f3.x * sc, f3.y * sc);
                *reinterpret_cast<uint4*>(dst + off8) = make_uint4(
                    *reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1),
                    *reinterpret_cast<const uint32_t*>(&b2), *reinterpret_cast<const uint32_t*>(&b3));
            }
        };
        write8(v4.x, v4.y, idx);
        write8(v4.z, v4.w, idx + 8ULL);
    };
    do_peer(out_cw,  p_cw);
    do_peer(out_ccw, p_ccw);
    do_peer(out_opp, p_opp);
}

// Wave 2I: 2x Spark RoCEv2 MXFP8 Stage (16B st.global.wt + 1-cycle PTX cvt.e4m3x2 + 16B scale store!)
__global__ void __launch_bounds__(256, 4) k_stage_one_bf16_to_mxfp8(
    uint8_t* __restrict__ dst_pack,
    const __nv_bfloat16* __restrict__ src,
    size_t cur_e
) {
    const size_t tid_g    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t data_off = tid_g * 16ULL;
    if (data_off >= cur_e) return;
    const int    lane     = threadIdx.x & 31;
    const size_t warp_blk = (tid_g >> 5) * 16ULL;
    uint8_t sc_u8 = 127u;
    const uint4 o4 = comm_pack16_bf16_to_mxfp8(src, data_off, lane & 1, sc_u8);
    comm_st_wt_u4(dst_pack + data_off, o4);
    comm_store_warp16_scales_wt(dst_pack + cur_e + warp_blk, sc_u8, lane);
}

// Wave 2I: 2x Spark RoCEv2 MXFP8 Unpack (16B ld.global.cv + 16B warp scale load!)
__global__ void __launch_bounds__(256, 4) k_unpack_mxfp8_to_bf16(
    __nv_bfloat16* __restrict__ d_out,
    const uint8_t* __restrict__ p_src,
    size_t cur_e
) {
    const size_t tid_g = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t idx   = tid_g * 16ULL;
    if (idx >= cur_e) return;
    const int    lane     = threadIdx.x & 31;
    const size_t warp_blk = (tid_g >> 5) * 16ULL;
    const float sc = comm_load_warp16_scale_cv(p_src + cur_e + warp_blk, lane);
    const uint4 v4 = comm_ld_cv_u4(p_src + idx);
    auto write8 = [&](uint32_t u0, uint32_t u1, size_t off8) {
        const float2 f0 = comm_fp8x2_to_f32x2(static_cast<uint16_t>(u0 & 0xFFFFu));
        const float2 f1 = comm_fp8x2_to_f32x2(static_cast<uint16_t>(u0 >> 16));
        const float2 f2 = comm_fp8x2_to_f32x2(static_cast<uint16_t>(u1 & 0xFFFFu));
        const float2 f3 = comm_fp8x2_to_f32x2(static_cast<uint16_t>(u1 >> 16));
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x * sc, f0.y * sc);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x * sc, f1.y * sc);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x * sc, f2.y * sc);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(f3.x * sc, f3.y * sc);
        uint4 out4;
        out4.x = *reinterpret_cast<const uint32_t*>(&b0);
        out4.y = *reinterpret_cast<const uint32_t*>(&b1);
        out4.z = *reinterpret_cast<const uint32_t*>(&b2);
        out4.w = *reinterpret_cast<const uint32_t*>(&b3);
        *reinterpret_cast<uint4*>(d_out + off8) = out4;
    };
    write8(v4.x, v4.y, idx);
    write8(v4.z, v4.w, idx + 8ULL);
}

// Wave 2I: 2x Spark RoCEv2 MXFP8 Pair Reduce (16B ld.global.cv + 16B warp scale load!)
__global__ void __launch_bounds__(256, 4) k_reduce_mxfp8_pair_to_bf16(
    __nv_bfloat16* __restrict__ d_out,
    const uint8_t* __restrict__ p_peer,
    const __nv_bfloat16* __restrict__ d_add_opt,
    size_t cur_e
) {
    const size_t tid_g = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t idx   = tid_g * 16ULL;
    if (idx >= cur_e) return;
    const int    lane     = threadIdx.x & 31;
    const size_t warp_blk = (tid_g >> 5) * 16ULL;
    const float sc = comm_load_warp16_scale_cv(p_peer + cur_e + warp_blk, lane);
    const uint4 v4 = comm_ld_cv_u4(p_peer + idx);
    auto pair8 = [&](uint32_t u0, uint32_t u1, size_t off8) {
        const uint4 loc4 = *reinterpret_cast<const uint4*>(d_out + off8);
        const float2 f0 = comm_fp8x2_to_f32x2(static_cast<uint16_t>(u0 & 0xFFFFu));
        const float2 f1 = comm_fp8x2_to_f32x2(static_cast<uint16_t>(u0 >> 16));
        const float2 f2 = comm_fp8x2_to_f32x2(static_cast<uint16_t>(u1 & 0xFFFFu));
        const float2 f3 = comm_fp8x2_to_f32x2(static_cast<uint16_t>(u1 >> 16));
        float s0 = __uint_as_float(loc4.x << 16)         + f0.x * sc;
        float s1 = __uint_as_float(loc4.x & 0xffff0000u) + f0.y * sc;
        float s2 = __uint_as_float(loc4.y << 16)         + f1.x * sc;
        float s3 = __uint_as_float(loc4.y & 0xffff0000u) + f1.y * sc;
        float s4 = __uint_as_float(loc4.z << 16)         + f2.x * sc;
        float s5 = __uint_as_float(loc4.z & 0xffff0000u) + f2.y * sc;
        float s6 = __uint_as_float(loc4.w << 16)         + f3.x * sc;
        float s7 = __uint_as_float(loc4.w & 0xffff0000u) + f3.y * sc;
        if (d_add_opt != nullptr) {
            const uint4 a4 = __ldg(reinterpret_cast<const uint4*>(d_add_opt + off8));
            const __nv_bfloat162 r0 = __floats2bfloat162_rn(s0, s1);
            const __nv_bfloat162 r1 = __floats2bfloat162_rn(s2, s3);
            const __nv_bfloat162 r2 = __floats2bfloat162_rn(s4, s5);
            const __nv_bfloat162 r3 = __floats2bfloat162_rn(s6, s7);
            const uint32_t x0 = *reinterpret_cast<const uint32_t*>(&r0);
            const uint32_t x1 = *reinterpret_cast<const uint32_t*>(&r1);
            const uint32_t x2 = *reinterpret_cast<const uint32_t*>(&r2);
            const uint32_t x3 = *reinterpret_cast<const uint32_t*>(&r3);
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(__uint_as_float(x0 << 16) + __uint_as_float(a4.x << 16),
                                                            __uint_as_float(x0 & 0xffff0000u) + __uint_as_float(a4.x & 0xffff0000u));
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(__uint_as_float(x1 << 16) + __uint_as_float(a4.y << 16),
                                                            __uint_as_float(x1 & 0xffff0000u) + __uint_as_float(a4.y & 0xffff0000u));
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(__uint_as_float(x2 << 16) + __uint_as_float(a4.z << 16),
                                                            __uint_as_float(x2 & 0xffff0000u) + __uint_as_float(a4.z & 0xffff0000u));
            const __nv_bfloat162 b3 = __floats2bfloat162_rn(__uint_as_float(x3 << 16) + __uint_as_float(a4.w << 16),
                                                            __uint_as_float(x3 & 0xffff0000u) + __uint_as_float(a4.w & 0xffff0000u));
            uint4 out4;
            out4.x = *reinterpret_cast<const uint32_t*>(&b0);
            out4.y = *reinterpret_cast<const uint32_t*>(&b1);
            out4.z = *reinterpret_cast<const uint32_t*>(&b2);
            out4.w = *reinterpret_cast<const uint32_t*>(&b3);
            *reinterpret_cast<uint4*>(d_out + off8) = out4;
            return;
        }
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(s0, s1);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(s2, s3);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(s4, s5);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(s6, s7);
        uint4 out4;
        out4.x = *reinterpret_cast<const uint32_t*>(&b0);
        out4.y = *reinterpret_cast<const uint32_t*>(&b1);
        out4.z = *reinterpret_cast<const uint32_t*>(&b2);
        out4.w = *reinterpret_cast<const uint32_t*>(&b3);
        *reinterpret_cast<uint4*>(d_out + off8) = out4;
    };
    pair8(v4.x, v4.y, idx);
    pair8(v4.z, v4.w, idx + 8ULL);
}

__global__ void __launch_bounds__(256, 4) k_add_bf16_opt(
    __nv_bfloat16* __restrict__ d_out, const __nv_bfloat16* __restrict__ d_add, size_t n_elems
) {
    const size_t i = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 2ULL;
    if (i + 1ULL >= n_elems) return;
    const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(d_out + i);
    const __nv_bfloat162 b = __ldg(reinterpret_cast<const __nv_bfloat162*>(d_add + i));
    *reinterpret_cast<__nv_bfloat162*>(d_out + i) = __floats2bfloat162_rn(
        __bfloat162float(a.x) + __bfloat162float(b.x),
        __bfloat162float(a.y) + __bfloat162float(b.y));
}

} // namespace

void DirectComm::allgather_bf16_fp8(const __nv_bfloat16* d_in, __nv_bfloat16* d_out, size_t count_per_rank, cudaStream_t stream) {
    if (count_per_rank == 0) return;
    if (world_size_ == 4 && is_roce_tp4() && ring_active_ && d_ring_ctrl_ &&
        (count_per_rank & 2047ULL) == 0ULL &&
        u4_aligned(d_in, d_out, count_per_rank * sizeof(__nv_bfloat16))) {
        __nv_bfloat16* mine = d_out + static_cast<size_t>(rank_) * count_per_rank;
        if (mine != d_in) {
            CUDA_CHECK(cudaMemcpyAsync(mine, d_in, count_per_rank * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
        }
        __nv_bfloat16* out_cw  = d_out + static_cast<size_t>((rank_ + 1) & 3) * count_per_rank;
        __nv_bfloat16* out_ccw = d_out + static_cast<size_t>((rank_ + 3) & 3) * count_per_rank;
        __nv_bfloat16* out_opp = d_out + static_cast<size_t>((rank_ + 2) & 3) * count_per_rank;
        const size_t max_pack = buf_bytes_ & ~size_t{255};
        const size_t cap_e    = ((max_pack * 32ULL) / 33ULL) & ~size_t{2047};
        for (size_t off_e = 0; off_e < count_per_rank; off_e += cap_e) {
            const size_t cur_e  = std::min(cap_e, count_per_rank - off_e);
            const size_t s_pack = cur_e + (cur_e >> 5);
            const int slot = next_slot_ & 1;
            next_slot_ ^= 1;
            if (stream_capturing(stream)) ++capture_ring_ops_;
            else ++ring_expected_seq_;
            const size_t tot_th = cur_e >> 4;
            k_stage_one_bf16_to_mxfp8<<<static_cast<int>((tot_th + 255ULL) / 256ULL), 256, 0, stream>>>(
                static_cast<uint8_t*>(d_send_[slot]), d_in + off_e, cur_e);
            k_comm_ring_xchg_u4<<<1, 32, 0, stream>>>(
                nullptr, nullptr, 0, static_cast<CommRingCtrl*>(d_ring_ctrl_),
                static_cast<uint32_t>(slot), static_cast<uint32_t>(s_pack), kRingOpXchg);
            const int unp_grid = static_cast<int>((tot_th + 255ULL) / 256ULL);
            k_unpack_mxfp8_tp4_all3<false><<<unp_grid, 256, 0, stream>>>(
                out_cw + off_e, out_ccw + off_e, out_opp + off_e,
                static_cast<const uint8_t*>(d_tp4_recv_[slot][0]),
                static_cast<const uint8_t*>(d_tp4_recv_[slot][1]),
                static_cast<const uint8_t*>(d_tp4_recv_[slot][2]), cur_e);
        }
        stats_.allgather_calls++;
        stats_.allgather_bytes += count_per_rank + (count_per_rank >> 5);
        return;
    }
    if (world_size_ != 2 || !ring_bulk_ok() || stream_capturing(stream) ||
        (count_per_rank & 2047ULL) != 0ULL ||
        !u4_aligned(d_in, d_out, count_per_rank * sizeof(__nv_bfloat16))) {
        allgather_bf16(d_in, d_out, count_per_rank, stream);
        return;
    }
    __nv_bfloat16* mine = d_out + static_cast<size_t>(rank_) * count_per_rank;
    if (mine != d_in) {
        CUDA_CHECK(cudaMemcpyAsync(mine, d_in, count_per_rank * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
    }
    __nv_bfloat16* peer_out = d_out + static_cast<size_t>(rank_ ^ 1) * count_per_rank;
    const size_t max_pack = buf_bytes_ & ~size_t{255};
    const size_t cap_e    = ((max_pack * 32ULL) / 33ULL) & ~size_t{2047};
    for (size_t off_e = 0; off_e < count_per_rank; off_e += cap_e) {
        const size_t cur_e  = std::min(cap_e, count_per_rank - off_e);
        const size_t s_pack = cur_e + (cur_e >> 5);
        const int slot = next_slot_ & 1;
        next_slot_ ^= 1;
        ++ring_expected_seq_;
        const size_t tot_th = cur_e >> 4;
        k_stage_one_bf16_to_mxfp8<<<static_cast<int>((tot_th + 255ULL) / 256ULL), 256, 0, stream>>>(
            static_cast<uint8_t*>(d_send_[slot]), d_in + off_e, cur_e);
        k_comm_ring_xchg_u4<<<1, 32, 0, stream>>>(
            nullptr, nullptr, 0, static_cast<CommRingCtrl*>(d_ring_ctrl_),
            static_cast<uint32_t>(slot), static_cast<uint32_t>(s_pack));
        const size_t unp_th = cur_e >> 4;
        k_unpack_mxfp8_to_bf16<<<static_cast<int>((unp_th + 255ULL) / 256ULL), 256, 0, stream>>>(
            peer_out + off_e, static_cast<const uint8_t*>(d_recv_[slot]), cur_e);
    }
    stats_.allgather_calls++;
    stats_.allgather_bytes += count_per_rank + (count_per_rank >> 5);
}

void DirectComm::reduce_scatter_bf16_fp8(const __nv_bfloat16* d_in, __nv_bfloat16* d_out_shard, size_t elems_per_rank, cudaStream_t stream,
                                         const __nv_bfloat16* d_add_opt) {
    if (elems_per_rank == 0) return;
    if (world_size_ == 2 && ring_bulk_ok() && !stream_capturing(stream) &&
        (elems_per_rank & 2047ULL) == 0ULL &&
        u4_aligned(d_in, d_out_shard, elems_per_rank * sizeof(__nv_bfloat16))) {
        const __nv_bfloat16* mine = d_in + static_cast<size_t>(rank_) * elems_per_rank;
        const __nv_bfloat16* peer_in = d_in + static_cast<size_t>(rank_ ^ 1) * elems_per_rank;
        if (d_out_shard != mine) {
            CUDA_CHECK(cudaMemcpyAsync(d_out_shard, mine, elems_per_rank * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
        }
        const size_t max_pack = buf_bytes_ & ~size_t{255};
        const size_t cap_e    = ((max_pack * 32ULL) / 33ULL) & ~size_t{2047};
        for (size_t off_e = 0; off_e < elems_per_rank; off_e += cap_e) {
            const size_t cur_e  = std::min(cap_e, elems_per_rank - off_e);
            const size_t s_pack = cur_e + (cur_e >> 5);
            const int slot = next_slot_ & 1;
            next_slot_ ^= 1;
            ++ring_expected_seq_;
            const size_t tot_th = cur_e >> 4;
            k_stage_one_bf16_to_mxfp8<<<static_cast<int>((tot_th + 255ULL) / 256ULL), 256, 0, stream>>>(
                static_cast<uint8_t*>(d_send_[slot]), peer_in + off_e, cur_e);
            k_comm_ring_xchg_u4<<<1, 32, 0, stream>>>(
                nullptr, nullptr, 0, static_cast<CommRingCtrl*>(d_ring_ctrl_),
                static_cast<uint32_t>(slot), static_cast<uint32_t>(s_pack));
            const size_t red_th = cur_e >> 4;
            k_reduce_mxfp8_pair_to_bf16<<<static_cast<int>((red_th + 255ULL) / 256ULL), 256, 0, stream>>>(
                d_out_shard + off_e, static_cast<const uint8_t*>(d_recv_[slot]),
                d_add_opt ? (d_add_opt + off_e) : nullptr, cur_e);
        }
        stats_.allreduce_calls++;
        stats_.allreduce_bytes += elems_per_rank + (elems_per_rank >> 5);
        return;
    }
    if (!is_roce_tp4() || !ring_active_ || !d_ring_ctrl_ || (elems_per_rank & 2047ULL) != 0ULL ||
        !u4_aligned(d_in, d_out_shard, elems_per_rank * sizeof(__nv_bfloat16))) {
        reduce_scatter_bf16(d_in, d_out_shard, elems_per_rank, stream);
        if (d_add_opt != nullptr) {
            const size_t n_pairs = elems_per_rank >> 1;
            k_add_bf16_opt<<<static_cast<int>((n_pairs + 255ULL) / 256ULL), 256, 0, stream>>>(d_out_shard, d_add_opt, elems_per_rank);
        }
        return;
    }
    const __nv_bfloat16* mine = d_in + static_cast<size_t>(rank_) * elems_per_rank;
    if (d_out_shard != mine) {
        CUDA_CHECK(cudaMemcpyAsync(d_out_shard, mine, elems_per_rank * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
    }
    const __nv_bfloat16* in_cw  = d_in + static_cast<size_t>((rank_ + 1) & 3) * elems_per_rank;
    const __nv_bfloat16* in_ccw = d_in + static_cast<size_t>((rank_ + 3) & 3) * elems_per_rank;
    const __nv_bfloat16* in_opp = d_in + static_cast<size_t>((rank_ + 2) & 3) * elems_per_rank;

    // Max elements per chunk such that S_pack = cur_e * 33 / 32 <= buf_bytes_ / 2 (12 MiB -> ~12.2M elems!)
    const size_t max_pack = (buf_bytes_ / 2ULL) & ~size_t{255};
    const size_t cap_e = ((max_pack * 32ULL) / 33ULL) & ~size_t{2047};
    for (size_t off_e = 0; off_e < elems_per_rank; off_e += cap_e) {
        const size_t cur_e  = std::min(cap_e, elems_per_rank - off_e);
        const size_t s_pack = cur_e + (cur_e >> 5); // exact multiple of 64 B!
        const size_t s0_b   = (s_pack / 2ULL) & ~size_t{63};
        const int slot = next_slot_ & 1;
        next_slot_ ^= 1;
        if (stream_capturing(stream)) ++capture_ring_ops_;
        else ++ring_expected_seq_;
        const size_t tot_th = cur_e >> 4;
        k_stage_rs4_bf16_to_mxfp8<<<static_cast<int>((tot_th + 255ULL) / 256ULL), 256, 0, stream>>>(
            static_cast<uint8_t*>(d_send_[slot]), static_cast<uint8_t*>(d_tp4_send_ccw_[slot]),
            in_cw + off_e, in_ccw + off_e, in_opp + off_e, cur_e, s_pack, s0_b);
        k_comm_ring_xchg_u4<<<1, 32, 0, stream>>>(
            nullptr, nullptr, 0, static_cast<CommRingCtrl*>(d_ring_ctrl_),
            static_cast<uint32_t>(slot), static_cast<uint32_t>(s_pack), kRingOpRS4);
        const size_t red_th = cur_e >> 4;
        k_reduce_mxfp8_quad_ordered_to_bf16<<<static_cast<int>((red_th + 255ULL) / 256ULL), 256, 0, stream>>>(
            d_out_shard + off_e,
            static_cast<const uint8_t*>(d_tp4_recv_[slot][0]),
            static_cast<const uint8_t*>(d_tp4_recv_[slot][1]),
            static_cast<const uint8_t*>(d_tp4_recv_[slot][2]),
            d_add_opt ? (d_add_opt + off_e) : nullptr,
            cur_e, rank_);
    }
    stats_.allreduce_calls++;
    stats_.allreduce_bytes += elems_per_rank + (elems_per_rank >> 5);
}

bool DirectComm::allreduce_bf16_fp8_inplace(__nv_bfloat16* d_buf, size_t count, cudaStream_t stream,
                                            __nv_bfloat16* d_h_res,
                                            const __nv_bfloat16* d_norm_w,
                                            __nv_bfloat16* d_norm_out,
                                            float eps,
                                            const int32_t* d_add_i32,
                                            float i32_scale) {
    if (world_size_ <= 1 || count == 0) {
        if (d_add_i32 != nullptr && count > 0) {
            const size_t n_pairs = count >> 1;
            k_add_i32_scaled_to_bf16_opt<<<static_cast<int>((n_pairs + 255ULL) / 256ULL), 256, 0, stream>>>(
                d_buf, d_add_i32, i32_scale, count);
        }
        return false;
    }
    if (world_size_ != 4 || !is_roce_tp4() || !ring_active_ || !d_ring_ctrl_ ||
        (count & 8191ULL) != 0ULL || !u4_aligned(d_buf, d_buf, count * sizeof(__nv_bfloat16))) {
        if (d_add_i32 != nullptr) {
            const size_t n_pairs = count >> 1;
            k_add_i32_scaled_to_bf16_opt<<<static_cast<int>((n_pairs + 255ULL) / 256ULL), 256, 0, stream>>>(
                d_buf, d_add_i32, i32_scale, count);
        }
        allreduce_bf16_inplace(d_buf, count, stream);
        if (d_h_res != nullptr) {
            const size_t n_pairs = count >> 1;
            k_add_bf16_opt<<<static_cast<int>((n_pairs + 255ULL) / 256ULL), 256, 0, stream>>>(d_h_res, d_buf, count);
        }
        return false;
    }
    const size_t per_rank = count >> 2;
    __nv_bfloat16* p_mine = d_buf + static_cast<size_t>(rank_) * per_rank;
    __nv_bfloat16* p_cw   = d_buf + static_cast<size_t>((rank_ + 1) & 3) * per_rank;
    __nv_bfloat16* p_ccw  = d_buf + static_cast<size_t>((rank_ + 3) & 3) * per_rank;
    __nv_bfloat16* p_opp  = d_buf + static_cast<size_t>((rank_ + 2) & 3) * per_rank;

    const int32_t* i_mine = d_add_i32 ? (d_add_i32 + static_cast<size_t>(rank_) * per_rank) : nullptr;
    const int32_t* i_cw   = d_add_i32 ? (d_add_i32 + static_cast<size_t>((rank_ + 1) & 3) * per_rank) : nullptr;
    const int32_t* i_ccw  = d_add_i32 ? (d_add_i32 + static_cast<size_t>((rank_ + 3) & 3) * per_rank) : nullptr;
    const int32_t* i_opp  = d_add_i32 ? (d_add_i32 + static_cast<size_t>((rank_ + 2) & 3) * per_rank) : nullptr;

    __nv_bfloat16* h_mine = d_h_res ? (d_h_res + static_cast<size_t>(rank_) * per_rank) : nullptr;
    __nv_bfloat16* h_cw   = d_h_res ? (d_h_res + static_cast<size_t>((rank_ + 1) & 3) * per_rank) : p_cw;
    __nv_bfloat16* h_ccw  = d_h_res ? (d_h_res + static_cast<size_t>((rank_ + 3) & 3) * per_rank) : p_ccw;
    __nv_bfloat16* h_opp  = d_h_res ? (d_h_res + static_cast<size_t>((rank_ + 2) & 3) * per_rank) : p_opp;

    const size_t max_pack = (buf_bytes_ / 2ULL) & ~size_t{255};
    const size_t cap_e    = ((max_pack * 32ULL) / 33ULL) & ~size_t{2047};
    static const bool env_fuse_norm = []() {
        const char* e = std::getenv("GLM54_AR_FUSE_NORM");
        return (e && *e) ? (std::atoi(e) != 0) : false;
    }();
    const bool can_fuse_norm_base = (env_fuse_norm && d_h_res != nullptr && d_norm_w != nullptr && d_norm_out != nullptr &&
                                     (per_rank % kHiddenSize) == 0ULL &&
                                     u4_aligned(d_h_res, d_norm_out, count * sizeof(__nv_bfloat16)));
    const bool fuse_norm  = can_fuse_norm_base && per_rank <= cap_e;
    __nv_bfloat16* n_mine = can_fuse_norm_base ? (d_norm_out + static_cast<size_t>(rank_) * per_rank) : nullptr;
    __nv_bfloat16* n_cw   = can_fuse_norm_base ? (d_norm_out + static_cast<size_t>((rank_ + 1) & 3) * per_rank) : nullptr;
    __nv_bfloat16* n_ccw  = can_fuse_norm_base ? (d_norm_out + static_cast<size_t>((rank_ + 3) & 3) * per_rank) : nullptr;
    __nv_bfloat16* n_opp  = can_fuse_norm_base ? (d_norm_out + static_cast<size_t>((rank_ + 2) & 3) * per_rank) : nullptr;

    // Wave G6d.3+G6d.4: 2/4-Chunk GPU/NIC Pipelined Ping-Pong RoCE AllReduce + Fused Residual & RMSNorm (-360 ms @ 4K!)
    static const bool env_ar_pipe = []() {
        const char* e = std::getenv("GLM54_AR_PIPE");
        return (e && *e) ? (std::atoi(e) != 0) : true;
    }();
    if (env_ar_pipe && !stream_capturing(stream) && per_rank >= 1048576ULL) {
        const size_t n_chunks = (per_rank >= 4194304ULL && (per_rank & 8191ULL) == 0ULL && (per_rank >> 2) <= cap_e)
                              ? 4ULL
                              : (((per_rank & 4095ULL) == 0ULL && (per_rank >> 1) <= cap_e) ? 2ULL : 0ULL);
        if (n_chunks >= 2ULL) {
            const size_t chunk_e = per_rank / n_chunks;
            const size_t s_pack  = chunk_e + (chunk_e >> 5);
            const size_t s0_b    = (s_pack / 2ULL) & ~size_t{63};
            const int grid       = static_cast<int>(((chunk_e >> 4) + 255ULL) / 256ULL);
            const bool pipe_fuse_norm = can_fuse_norm_base && ((chunk_e % kHiddenSize) == 0ULL);
            const int chunk_rows = pipe_fuse_norm ? static_cast<int>(chunk_e / kHiddenSize) : 0;
            const int s0         = next_slot_ & 1;
            // Zero-race 4-slot RDMA schedule (sA, sB, sC, sD) = (s0, 2, s0^1, 3):
            // Every one-sided RDMA recv slot is separated by >= 2 synchronous ring barriers before reuse!
            const int sA         = s0;
            const int sB         = 2;
            const int sC         = s0 ^ 1;
            const int sD         = 3;
            const size_t npairs  = n_chunks >> 1;
            ring_expected_seq_  += 2ULL * n_chunks;
            auto* ctrl           = static_cast<CommRingCtrl*>(d_ring_ctrl_);

            static const bool cprof = (std::getenv("GLM54_COMM_PROF") != nullptr);
            static thread_local double cp_pipe_tot = 0.0;
            static thread_local int cp_pipe_n = 0;
            static thread_local cudaEvent_t cp_ev0{}, cp_ev1{};
            static thread_local bool cp_pinit = false;
            const bool do_cp = cprof && rank_ == 0;
            if (do_cp) {
                if (!cp_pinit) { cudaEventCreate(&cp_ev0); cudaEventCreate(&cp_ev1); cp_pinit = true; }
                cudaEventRecord(cp_ev0, stream);
            }

            auto launch_stage = [&](size_t c, int sl) {
                const size_t off = c * chunk_e;
                if (d_add_i32 != nullptr) {
                    k_stage_rs4_bf16_plus_i32_to_mxfp8<<<grid, 256, 0, stream>>>(
                        static_cast<uint8_t*>(d_send_[sl]), static_cast<uint8_t*>(d_tp4_send_ccw_[sl]),
                        p_cw + off, p_ccw + off, p_opp + off,
                        i_cw + off, i_ccw + off, i_opp + off, i32_scale, chunk_e, s_pack, s0_b);
                } else {
                    k_stage_rs4_bf16_to_mxfp8<<<grid, 256, 0, stream>>>(
                        static_cast<uint8_t*>(d_send_[sl]), static_cast<uint8_t*>(d_tp4_send_ccw_[sl]),
                        p_cw + off, p_ccw + off, p_opp + off, chunk_e, s_pack, s0_b);
                }
            };
            auto launch_red = [&](size_t c, int rs_sl, int ag_sl) {
                const size_t off = c * chunk_e;
                if (pipe_fuse_norm && d_add_i32 == nullptr) {
                    k_reduce_mxfp8_quad_to_bf16_and_mxfp8_res_rmsnorm<<<chunk_rows, 384, 0, stream>>>(
                        p_mine + off, h_mine + off, d_norm_w, n_mine + off,
                        static_cast<uint8_t*>(d_send_[ag_sl]),
                        static_cast<const uint8_t*>(d_tp4_recv_[rs_sl][0]),
                        static_cast<const uint8_t*>(d_tp4_recv_[rs_sl][1]),
                        static_cast<const uint8_t*>(d_tp4_recv_[rs_sl][2]),
                        chunk_e, rank_, eps);
                } else {
                    k_reduce_mxfp8_quad_to_bf16_and_mxfp8<<<grid, 256, 0, stream>>>(
                        p_mine + off, h_mine ? (h_mine + off) : nullptr,
                        static_cast<uint8_t*>(d_send_[ag_sl]),
                        static_cast<const uint8_t*>(d_tp4_recv_[rs_sl][0]),
                        static_cast<const uint8_t*>(d_tp4_recv_[rs_sl][1]),
                        static_cast<const uint8_t*>(d_tp4_recv_[rs_sl][2]),
                        chunk_e, rank_, i_mine ? (i_mine + off) : nullptr, i32_scale);
                }
            };
            auto launch_unpack = [&](size_t c, int sl) {
                const size_t off = c * chunk_e;
                if (pipe_fuse_norm) {
                    k_unpack_mxfp8_tp4_all3_res_rmsnorm<<<dim3(chunk_rows, 3), 384, 0, stream>>>(
                        h_cw + off, h_ccw + off, h_opp + off,
                        n_cw + off, n_ccw + off, n_opp + off, d_norm_w,
                        static_cast<const uint8_t*>(d_tp4_recv_[sl][0]),
                        static_cast<const uint8_t*>(d_tp4_recv_[sl][1]),
                        static_cast<const uint8_t*>(d_tp4_recv_[sl][2]),
                        chunk_e, eps);
                } else if (d_h_res != nullptr) {
                    k_unpack_mxfp8_tp4_all3<true><<<grid, 256, 0, stream>>>(
                        h_cw + off, h_ccw + off, h_opp + off,
                        static_cast<const uint8_t*>(d_tp4_recv_[sl][0]),
                        static_cast<const uint8_t*>(d_tp4_recv_[sl][1]),
                        static_cast<const uint8_t*>(d_tp4_recv_[sl][2]), chunk_e);
                } else {
                    k_unpack_mxfp8_tp4_all3<false><<<grid, 256, 0, stream>>>(
                        p_cw + off, p_ccw + off, p_opp + off,
                        static_cast<const uint8_t*>(d_tp4_recv_[sl][0]),
                        static_cast<const uint8_t*>(d_tp4_recv_[sl][1]),
                        static_cast<const uint8_t*>(d_tp4_recv_[sl][2]), chunk_e);
                }
            };
            auto launch_trig = [&](int sl, uint32_t op) {
                k_comm_ring_pipe_trigger<<<1, 32, 0, stream>>>(ctrl, static_cast<uint32_t>(sl), static_cast<uint32_t>(s_pack), op);
            };
            auto launch_wait = [&]() {
                k_comm_ring_pipe_wait<<<1, 32, 0, stream>>>(ctrl);
            };

            launch_stage(0, sA);
            launch_trig(sA, kRingOpRS4);
            for (size_t p = 0; p < npairs; ++p) {
                const size_t a = p * 2ULL;
                const size_t b = a + 1ULL;
                const bool has_next = (p + 1ULL < npairs);
                if (p > 0ULL) launch_unpack(a - 1ULL, sD);
                launch_stage(b, sB);
                launch_wait();
                launch_trig(sB, kRingOpRS4);
                launch_red(a, sA, sC);
                launch_wait();
                launch_trig(sC, kRingOpXchg);
                launch_red(b, sB, sD);
                launch_wait();
                launch_trig(sD, kRingOpXchg);
                launch_unpack(a, sC);
                if (has_next) launch_stage(b + 1ULL, sA);
                launch_wait();
                if (has_next) launch_trig(sA, kRingOpRS4);
            }
            launch_unpack(n_chunks - 1ULL, sD);

            if (do_cp) {
                cudaEventRecord(cp_ev1, stream);
                cudaEventSynchronize(cp_ev1);
                float t = 0.0f;
                cudaEventElapsedTime(&t, cp_ev0, cp_ev1);
                cp_pipe_tot += t;
                if (++cp_pipe_n == 212) {
                    std::printf("[COMM_PROF 212xAR PIPE-%zu] TOT=%.1fms (chunk=%.2fMB)\n",
                                n_chunks, cp_pipe_tot, static_cast<double>(s_pack) / 1e6);
                    std::fflush(stdout);
                    cp_pipe_tot = 0.0;
                    cp_pipe_n = 0;
                }
            }
            stats_.allreduce_calls += 2;
            stats_.allreduce_bytes += 2ULL * (per_rank + (per_rank >> 5));
            return pipe_fuse_norm && (d_add_i32 == nullptr);
        }
    }

    for (size_t off_e = 0; off_e < per_rank; off_e += cap_e) {
        const size_t cur_e  = std::min(cap_e, per_rank - off_e);
        const size_t s_pack = cur_e + (cur_e >> 5);
        const size_t s0_b   = (s_pack / 2ULL) & ~size_t{63};
        const int slot_rs   = next_slot_ & 1;
        const int slot_ag   = slot_rs ^ 1;
        next_slot_          = slot_rs; // 2 ring ops -> parity unchanged!
        if (stream_capturing(stream)) capture_ring_ops_ += 2ULL;
        else ring_expected_seq_ += 2ULL;

        const size_t tot_th = cur_e >> 4;
        const int grid = static_cast<int>((tot_th + 255ULL) / 256ULL);
        static const bool cprof = (std::getenv("GLM54_COMM_PROF") != nullptr);
        static thread_local double cp_t[5] = {0,0,0,0,0};
        static thread_local int cp_n = 0;
        static thread_local cudaEvent_t cp_ev[6]{};
        static thread_local bool cp_init = false;
        const bool do_cp = cprof && rank_ == 0 && !stream_capturing(stream);
        if (do_cp) { if (!cp_init) { for (auto& e : cp_ev) cudaEventCreate(&e); cp_init = true; } cudaEventRecord(cp_ev[0], stream); }
        if (d_add_i32 != nullptr) {
            k_stage_rs4_bf16_plus_i32_to_mxfp8<<<grid, 256, 0, stream>>>(
                static_cast<uint8_t*>(d_send_[slot_rs]), static_cast<uint8_t*>(d_tp4_send_ccw_[slot_rs]),
                p_cw + off_e, p_ccw + off_e, p_opp + off_e,
                i_cw + off_e, i_ccw + off_e, i_opp + off_e, i32_scale, cur_e, s_pack, s0_b);
        } else {
            k_stage_rs4_bf16_to_mxfp8<<<grid, 256, 0, stream>>>(
                static_cast<uint8_t*>(d_send_[slot_rs]), static_cast<uint8_t*>(d_tp4_send_ccw_[slot_rs]),
                p_cw + off_e, p_ccw + off_e, p_opp + off_e, cur_e, s_pack, s0_b);
        }
        if (do_cp) cudaEventRecord(cp_ev[1], stream);
        k_comm_ring_xchg_u4<<<1, 32, 0, stream>>>(
            nullptr, nullptr, 0, static_cast<CommRingCtrl*>(d_ring_ctrl_),
            static_cast<uint32_t>(slot_rs), static_cast<uint32_t>(s_pack), kRingOpRS4);
        if (do_cp) cudaEventRecord(cp_ev[2], stream);
        if (fuse_norm && d_add_i32 == nullptr) {
            const int n_rows = static_cast<int>(cur_e / kHiddenSize);
            k_reduce_mxfp8_quad_to_bf16_and_mxfp8_res_rmsnorm<<<n_rows, 384, 0, stream>>>(
                p_mine, h_mine, d_norm_w, n_mine,
                static_cast<uint8_t*>(d_send_[slot_ag]),
                static_cast<const uint8_t*>(d_tp4_recv_[slot_rs][0]),
                static_cast<const uint8_t*>(d_tp4_recv_[slot_rs][1]),
                static_cast<const uint8_t*>(d_tp4_recv_[slot_rs][2]),
                cur_e, rank_, eps);
        } else {
            k_reduce_mxfp8_quad_to_bf16_and_mxfp8<<<grid, 256, 0, stream>>>(
                p_mine + off_e,
                h_mine ? (h_mine + off_e) : nullptr,
                static_cast<uint8_t*>(d_send_[slot_ag]),
                static_cast<const uint8_t*>(d_tp4_recv_[slot_rs][0]),
                static_cast<const uint8_t*>(d_tp4_recv_[slot_rs][1]),
                static_cast<const uint8_t*>(d_tp4_recv_[slot_rs][2]),
                cur_e, rank_, i_mine ? (i_mine + off_e) : nullptr, i32_scale);
        }
        if (do_cp) cudaEventRecord(cp_ev[3], stream);
        k_comm_ring_xchg_u4<<<1, 32, 0, stream>>>(
            nullptr, nullptr, 0, static_cast<CommRingCtrl*>(d_ring_ctrl_),
            static_cast<uint32_t>(slot_ag), static_cast<uint32_t>(s_pack), kRingOpXchg);
        if (do_cp) cudaEventRecord(cp_ev[4], stream);
        if (fuse_norm) {
            const int n_rows = static_cast<int>(cur_e / kHiddenSize);
            k_unpack_mxfp8_tp4_all3_res_rmsnorm<<<dim3(n_rows, 3), 384, 0, stream>>>(
                h_cw, h_ccw, h_opp, n_cw, n_ccw, n_opp, d_norm_w,
                static_cast<const uint8_t*>(d_tp4_recv_[slot_ag][0]),
                static_cast<const uint8_t*>(d_tp4_recv_[slot_ag][1]),
                static_cast<const uint8_t*>(d_tp4_recv_[slot_ag][2]),
                cur_e, eps);
        } else if (d_h_res != nullptr) {
            k_unpack_mxfp8_tp4_all3<true><<<grid, 256, 0, stream>>>(
                h_cw + off_e, h_ccw + off_e, h_opp + off_e,
                static_cast<const uint8_t*>(d_tp4_recv_[slot_ag][0]),
                static_cast<const uint8_t*>(d_tp4_recv_[slot_ag][1]),
                static_cast<const uint8_t*>(d_tp4_recv_[slot_ag][2]),
                cur_e);
        } else {
            k_unpack_mxfp8_tp4_all3<false><<<grid, 256, 0, stream>>>(
                p_cw + off_e, p_ccw + off_e, p_opp + off_e,
                static_cast<const uint8_t*>(d_tp4_recv_[slot_ag][0]),
                static_cast<const uint8_t*>(d_tp4_recv_[slot_ag][1]),
                static_cast<const uint8_t*>(d_tp4_recv_[slot_ag][2]),
                cur_e);
        }
        if (do_cp) {
            cudaEventRecord(cp_ev[5], stream);
            cudaEventSynchronize(cp_ev[5]);
            for (int k = 0; k < 5; ++k) { float t = 0; cudaEventElapsedTime(&t, cp_ev[k], cp_ev[k+1]); cp_t[k] += t; }
            if (++cp_n == 212) {
                std::printf("[COMM_PROF 212xAR] TOT=%.1fms | stage=%.1f rs4=%.1f red=%.1f xchg=%.1f unpack=%.1f (per_rank=%.2fMB)\n",
                            cp_t[0]+cp_t[1]+cp_t[2]+cp_t[3]+cp_t[4], cp_t[0], cp_t[1], cp_t[2], cp_t[3], cp_t[4],
                            static_cast<double>(s_pack) / 1e6);
                std::fflush(stdout);
                for (int k = 0; k < 5; ++k) cp_t[k] = 0;
                cp_n = 0;
            }
        }
    }
    stats_.allreduce_calls += 2;
    stats_.allreduce_bytes += 2ULL * (per_rank + (per_rank >> 5));
    return fuse_norm;
}

bool DirectComm::prepare_rs_bf16_fp8_direct(size_t elems_per_rank, cudaStream_t stream, RsFp8DirectSlot& out) {
    out = RsFp8DirectSlot{};
    if (elems_per_rank == 0 || (elems_per_rank & 2047ULL) != 0ULL || stream_capturing(stream)) return false;
    const size_t s_pack = elems_per_rank + (elems_per_rank >> 5);
    if (world_size_ == 2 && ring_bulk_ok()) {
        const size_t max_pack = buf_bytes_ & ~size_t{255};
        if (s_pack > max_pack) return false;
        const int slot = next_slot_ & 1;
        next_slot_ ^= 1;
        ++ring_expected_seq_;
        out.active   = true;
        out.world    = 2;
        out.rank     = rank_;
        out.slot     = slot;
        out.send_cw  = static_cast<uint8_t*>(d_send_[slot]);
        out.send_ccw = nullptr;
        out.cur_e    = elems_per_rank;
        out.s_pack   = s_pack;
        out.s0_bytes = 0;
        return true;
    }
    if (world_size_ == 4 && is_roce_tp4() && ring_active_ && d_ring_ctrl_) {
        const size_t max_pack = (buf_bytes_ / 2ULL) & ~size_t{255};
        if (s_pack > max_pack) return false;
        const int slot = next_slot_ & 1;
        next_slot_ ^= 1;
        ++ring_expected_seq_;
        out.active   = true;
        out.world    = 4;
        out.rank     = rank_;
        out.slot     = slot;
        out.send_cw  = static_cast<uint8_t*>(d_send_[slot]);
        out.send_ccw = static_cast<uint8_t*>(d_tp4_send_ccw_[slot]);
        out.cur_e    = elems_per_rank;
        out.s_pack   = s_pack;
        out.s0_bytes = (s_pack / 2ULL) & ~size_t{63};
        return true;
    }
    return false;
}

void DirectComm::finish_rs_bf16_fp8_direct(const RsFp8DirectSlot& info, __nv_bfloat16* d_out_shard, cudaStream_t stream,
                                           const __nv_bfloat16* d_add_opt) {
    if (!info.active || info.cur_e == 0) return;
    const size_t red_th = info.cur_e >> 4;
    if (info.world == 2) {
        k_comm_ring_xchg_u4<<<1, 32, 0, stream>>>(
            nullptr, nullptr, 0, static_cast<CommRingCtrl*>(d_ring_ctrl_),
            static_cast<uint32_t>(info.slot), static_cast<uint32_t>(info.s_pack));
        k_reduce_mxfp8_pair_to_bf16<<<static_cast<int>((red_th + 255ULL) / 256ULL), 256, 0, stream>>>(
            d_out_shard, static_cast<const uint8_t*>(d_recv_[info.slot]), d_add_opt, info.cur_e);
    } else if (info.world == 4) {
        k_comm_ring_xchg_u4<<<1, 32, 0, stream>>>(
            nullptr, nullptr, 0, static_cast<CommRingCtrl*>(d_ring_ctrl_),
            static_cast<uint32_t>(info.slot), static_cast<uint32_t>(info.s_pack), kRingOpRS4);
        k_reduce_mxfp8_quad_ordered_to_bf16<<<static_cast<int>((red_th + 255ULL) / 256ULL), 256, 0, stream>>>(
            d_out_shard,
            static_cast<const uint8_t*>(d_tp4_recv_[info.slot][0]),
            static_cast<const uint8_t*>(d_tp4_recv_[info.slot][1]),
            static_cast<const uint8_t*>(d_tp4_recv_[info.slot][2]),
            d_add_opt, info.cur_e, rank_);
    }
    stats_.allreduce_calls++;
    stats_.allreduce_bytes += info.cur_e + (info.cur_e >> 5);
}

void DirectComm::scatter_bytes_from_rank(int root, const void* d_src_all_root, void* d_dst_local, size_t nbytes_per_rank, cudaStream_t stream) {
    if (nbytes_per_rank == 0) return;
    if (world_size_ <= 1) {
        if (d_src_all_root != d_dst_local) {
            CUDA_CHECK(cudaMemcpyAsync(d_dst_local, d_src_all_root, nbytes_per_rank, cudaMemcpyDeviceToDevice, stream));
        }
        return;
    }
    if (is_pcie_p2p()) {
        if (root == 0) {
            pcie_detail::scatter_bytes_from_r0(*pcie_group_, rank_, d_src_all_root, d_dst_local, nbytes_per_rank, stream);
            return;
        }
        die("PCIe P2P scatter_bytes_from_rank only supports root=0 (got %d)", root);
    }
    if (is_roce_tp4()) {
        if (!ring_active_ || !d_ring_ctrl_ || !u4_aligned(d_src_all_root, d_dst_local, nbytes_per_rank)) {
            die("RoceTp4 scatter_bytes_from_rank requires active RoCE ring & 16B alignment");
        }
        const int r_root = root & 3;
        const int rel = (rank_ - r_root + 4) & 3;
        const uint8_t* s_all = static_cast<const uint8_t*>(d_src_all_root);
        uint8_t* dst = static_cast<uint8_t*>(d_dst_local);
        if (rel == 0) {
            const uint8_t* my_src = s_all + static_cast<size_t>(r_root) * nbytes_per_rank;
            if (dst != my_src) {
                const size_t n_u4 = nbytes_per_rank >> 4;
                k_copy_u4<<<static_cast<int>((n_u4 + 255ULL) / 256ULL), 256, 0, stream>>>(dst, my_src, n_u4);
            }
        }
        const int r_cw  = (r_root + 1) & 3;
        const int r_opp = (r_root + 2) & 3;
        const int r_ccw = (r_root + 3) & 3;
        const size_t cap = (buf_bytes_ / 2ULL) & ~size_t{255};
        for (size_t off = 0; off < nbytes_per_rank; off += cap) {
            const size_t cur = std::min(cap, nbytes_per_rank - off);
            const int slot = next_slot_ & 1;
            next_slot_ ^= 1;
            if (stream_capturing(stream)) ++capture_ring_ops_;
            else ++ring_expected_seq_;
            if (rel == 0) {
                const size_t s0 = (cur >= 128ULL) ? ((cur / 2ULL) & ~63ULL) : cur;
                const size_t cur_u4 = cur >> 4;
                const size_t s0_u4  = s0 >> 4;
                const size_t n_max  = cur_u4 + std::max(s0_u4, cur_u4 - s0_u4);
                k_stage_rs4_u4<<<static_cast<int>((n_max + 255ULL) / 256ULL), 256, 0, stream>>>(
                    d_send_[slot], d_tp4_send_ccw_[slot],
                    s_all + static_cast<size_t>(r_cw)  * nbytes_per_rank + off,
                    s_all + static_cast<size_t>(r_ccw) * nbytes_per_rank + off,
                    s_all + static_cast<size_t>(r_opp) * nbytes_per_rank + off,
                    cur_u4, s0_u4);
            }
            k_comm_ring_xchg_u4<<<1, 32, 0, stream>>>(
                nullptr, nullptr, 0, static_cast<CommRingCtrl*>(d_ring_ctrl_),
                static_cast<uint32_t>(slot), static_cast<uint32_t>(cur), kRingOpScatterR0, static_cast<uint32_t>(r_root));
            if (rel != 0) {
                const int src_peer = (rel == 1) ? 1 : ((rel == 2) ? 2 : 0);
                const size_t n_u4 = cur >> 4;
                k_copy_u4_from_nic<<<static_cast<int>((n_u4 + 255ULL) / 256ULL), 256, 0, stream>>>(
                    dst + off, d_tp4_recv_[slot][src_peer], n_u4);
            }
        }
        return;
    }
    if (ring_bulk_ok() && world_size_ == 2 && u4_aligned(d_src_all_root, d_dst_local, nbytes_per_rank) && !stream_capturing(stream)) {
        const int r_root = root & 1;
        const int r_peer = r_root ^ 1;
        const uint8_t* s_all = static_cast<const uint8_t*>(d_src_all_root);
        uint8_t* dst = static_cast<uint8_t*>(d_dst_local);
        if (rank_ == r_root) {
            const uint8_t* my_src = s_all + static_cast<size_t>(r_root) * nbytes_per_rank;
            if (dst != my_src) {
                const size_t n_u4 = nbytes_per_rank >> 4;
                k_copy_u4<<<static_cast<int>((n_u4 + 255ULL) / 256ULL), 256, 0, stream>>>(dst, my_src, n_u4);
            }
            ring_bulk(s_all + static_cast<size_t>(r_peer) * nbytes_per_rank, nbytes_per_rank, stream,
                      [](const void*, size_t, size_t) {});
        } else {
            const size_t cap = buf_bytes_ & ~size_t{255};
            for (size_t off = 0; off < nbytes_per_rank; off += cap) {
                const size_t cur = std::min(cap, nbytes_per_rank - off);
                const int slot = next_slot_ & 1;
                next_slot_ ^= 1;
                ++ring_expected_seq_;
                k_comm_ring_xchg_u4<<<1, 32, 0, stream>>>(nullptr, nullptr, 0, static_cast<CommRingCtrl*>(d_ring_ctrl_),
                                                          static_cast<uint32_t>(slot), static_cast<uint32_t>(cur));
                const size_t n_u4 = cur >> 4;
                k_copy_u4_from_nic<<<static_cast<int>((n_u4 + 255ULL) / 256ULL), 256, 0, stream>>>(dst + off, d_recv_[slot], n_u4);
            }
        }
        return;
    }
    die("DirectComm::scatter_bytes_from_rank needs PCIe P2P or the RoCE ring");
}

void DirectComm::scatter_bytes_from_r0(const void* d_src_all_r0, void* d_dst_local, size_t nbytes_per_rank, cudaStream_t stream) {
    scatter_bytes_from_rank(0, d_src_all_r0, d_dst_local, nbytes_per_rank, stream);
}

bool DirectComm::alltoall_bytes_tp4(const void* d_in_4r, void* d_out_4r, size_t nbytes_per_peer, cudaStream_t stream) {
    if (nbytes_per_peer == 0) return true;
    if (world_size_ != 4 || !is_roce_tp4() || !ring_active_ || !d_ring_ctrl_ ||
        stream_capturing(stream) || (nbytes_per_peer & 15ULL) != 0ULL ||
        !u4_aligned(d_in_4r, d_out_4r, nbytes_per_peer)) {
        return false;
    }
    const uint8_t* in_b  = static_cast<const uint8_t*>(d_in_4r);
    uint8_t*       out_b = static_cast<uint8_t*>(d_out_4r);
    const uint8_t* in_loc  = in_b  + static_cast<size_t>(rank_) * nbytes_per_peer;
    uint8_t*       out_loc = out_b + static_cast<size_t>(rank_) * nbytes_per_peer;
    const uint8_t* in_cw   = in_b  + static_cast<size_t>((rank_ + 1) & 3) * nbytes_per_peer;
    const uint8_t* in_ccw  = in_b  + static_cast<size_t>((rank_ + 3) & 3) * nbytes_per_peer;
    const uint8_t* in_opp  = in_b  + static_cast<size_t>((rank_ + 2) & 3) * nbytes_per_peer;
    uint8_t*       out_cw  = out_b + static_cast<size_t>((rank_ + 1) & 3) * nbytes_per_peer;
    uint8_t*       out_ccw = out_b + static_cast<size_t>((rank_ + 3) & 3) * nbytes_per_peer;
    uint8_t*       out_opp = out_b + static_cast<size_t>((rank_ + 2) & 3) * nbytes_per_peer;

    const size_t max_cur = (buf_bytes_ / 2ULL) & ~size_t{255};
    const size_t half_b  = (((nbytes_per_peer + 1ULL) / 2ULL) + 63ULL) & ~size_t{63};
    const size_t cap_cur = std::min(max_cur, (nbytes_per_peer >= 262144ULL) ? half_b : nbytes_per_peer);
    const size_t n_chunks = (nbytes_per_peer + cap_cur - 1ULL) / cap_cur;
    auto* ctrl = static_cast<CommRingCtrl*>(d_ring_ctrl_);

    auto stage_c = [&](size_t off, size_t cur, int sl) {
        const size_t s0     = (cur >= 128ULL) ? ((cur / 2ULL) & ~63ULL) : cur;
        const size_t cur_u4 = cur >> 4;
        const size_t s0_u4  = s0 >> 4;
        const size_t n_max  = cur_u4 + std::max(s0_u4, cur_u4 - s0_u4);
        k_stage_rs4_u4<<<static_cast<int>((n_max + 255ULL) / 256ULL), 256, 0, stream>>>(
            d_send_[sl], d_tp4_send_ccw_[sl],
            in_cw + off, in_ccw + off, in_opp + off, cur_u4, s0_u4);
    };
    auto unpack_c = [&](size_t off, size_t cur, int sl) {
        const size_t cur_u4 = cur >> 4;
        k_copy_3peers_from_nic_u4<<<static_cast<int>((cur_u4 + 255ULL) / 256ULL), 256, 0, stream>>>(
            out_cw + off, out_ccw + off, out_opp + off,
            d_tp4_recv_[sl][0], d_tp4_recv_[sl][1], d_tp4_recv_[sl][2], cur_u4);
    };
    auto local_copy = [&]() {
        if (out_loc != in_loc) {
            const size_t loc_u4 = nbytes_per_peer >> 4;
            k_copy_u4<<<static_cast<int>((loc_u4 + 255ULL) / 256ULL), 256, 0, stream>>>(out_loc, in_loc, loc_u4);
        }
    };

    if (n_chunks >= 2ULL) {
        const int sA = next_slot_ & 1;
        const int sB = sA ^ 1;
        for (size_t c = 0; c < n_chunks; c += 2ULL) {
            const size_t off0 = c * cap_cur;
            const size_t cur0 = std::min(cap_cur, nbytes_per_peer - off0);
            if (c + 1ULL < n_chunks) {
                const size_t off1 = (c + 1ULL) * cap_cur;
                const size_t cur1 = std::min(cap_cur, nbytes_per_peer - off1);
                ring_expected_seq_ += 2ULL;
                stage_c(off0, cur0, sA);
                k_comm_ring_pipe_trigger<<<1, 32, 0, stream>>>(ctrl, static_cast<uint32_t>(sA), static_cast<uint32_t>(cur0), kRingOpRS4);
                stage_c(off1, cur1, sB);
                if (c == 0ULL) local_copy();
                k_comm_ring_pipe_wait<<<1, 32, 0, stream>>>(ctrl);
                k_comm_ring_pipe_trigger<<<1, 32, 0, stream>>>(ctrl, static_cast<uint32_t>(sB), static_cast<uint32_t>(cur1), kRingOpRS4);
                unpack_c(off0, cur0, sA);
                k_comm_ring_pipe_wait<<<1, 32, 0, stream>>>(ctrl);
                unpack_c(off1, cur1, sB);
            } else {
                const int sl = next_slot_ & 1;
                next_slot_ ^= 1;
                ++ring_expected_seq_;
                stage_c(off0, cur0, sl);
                k_comm_ring_xchg_u4<<<1, 32, 0, stream>>>(
                    nullptr, nullptr, 0, ctrl, static_cast<uint32_t>(sl), static_cast<uint32_t>(cur0), kRingOpRS4);
                unpack_c(off0, cur0, sl);
            }
        }
    } else {
        const int sl = next_slot_ & 1;
        next_slot_ ^= 1;
        ++ring_expected_seq_;
        stage_c(0ULL, nbytes_per_peer, sl);
        k_comm_ring_pipe_trigger<<<1, 32, 0, stream>>>(ctrl, static_cast<uint32_t>(sl), static_cast<uint32_t>(nbytes_per_peer), kRingOpRS4);
        local_copy();
        k_comm_ring_pipe_wait<<<1, 32, 0, stream>>>(ctrl);
        unpack_c(0ULL, nbytes_per_peer, sl);
    }
    stats_.allgather_calls++;
    stats_.allgather_bytes += nbytes_per_peer;
    return true;
}

namespace {

__device__ __forceinline__ float uly_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

__device__ __forceinline__ uint32_t uly_pack_e4m3x4(float f0, float f1, float f2, float f3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t lo, hi;
    asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %2, %1; cvt.u32.u16 %0, t;}" : "=r"(lo) : "f"(f0), "f"(f1));
    asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %2, %1; cvt.u32.u16 %0, t;}" : "=r"(hi) : "f"(f2), "f"(f3));
    return lo | (hi << 16);
#else
    __nv_fp8x4_e4m3 p(make_float4(fminf(fmaxf(f0, -448.0f), 448.0f), fminf(fmaxf(f1, -448.0f), 448.0f),
                                  fminf(fmaxf(f2, -448.0f), 448.0f), fminf(fmaxf(f3, -448.0f), 448.0f)));
    return static_cast<uint32_t>(p.__x);
#endif
}

template <bool WRITE_THROUGH>
__device__ __forceinline__ void uly_quant_one_query_16h(
    const __nv_bfloat16* __restrict__ q_abs,
    const __nv_bfloat16* __restrict__ q_full,
    uint8_t* __restrict__ dst_q,
    int m, int wid, int lane)
{
    constexpr float kUlyAttnScale = 0.0625f; // 1 / sqrt(256) == kAttnScale
    auto st_u2 = [](uint2* dp, uint2 v) {
        if constexpr (WRITE_THROUGH) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm volatile("st.global.wt.v2.u32 [%0], {%1, %2};" :: "l"(dp), "r"(v.x), "r"(v.y));
#else
            *dp = v;
#endif
        } else {
            *dp = v;
        }
    };
    #pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int hl = wid * 2 + rr;
        const size_t mh = static_cast<size_t>(m) * 16ULL + hl;
        const __nv_bfloat16* qa  = q_abs  + mh * kKvLoraRank;
        const __nv_bfloat16* qrp = q_full + mh * kQkHeadDim + kQkNopeHeadDim;
        uint8_t* dst = dst_q + static_cast<size_t>(hl) * 592ULL;

        float nmx = 0.0f;
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            const uint4 qv = __ldg(reinterpret_cast<const uint4*>(qa) + c * 32 + lane);
            const auto* p  = reinterpret_cast<const __nv_bfloat162*>(&qv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __bfloat1622float2(p[j]);
                nmx = fmaxf(nmx, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
        nmx = uly_warp_max(nmx);
        const float nsc = fmaxf(nmx, 1e-6f) * (1.0f / 448.0f), ninv = 1.0f / nsc;
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            const uint4 qv = __ldg(reinterpret_cast<const uint4*>(qa) + c * 32 + lane);
            const auto* p  = reinterpret_cast<const __nv_bfloat162*>(&qv);
            const float2 f0 = __bfloat1622float2(p[0]), f1 = __bfloat1622float2(p[1]);
            const float2 f2 = __bfloat1622float2(p[2]), f3 = __bfloat1622float2(p[3]);
            const uint2 pk = make_uint2(
                uly_pack_e4m3x4(f0.x * ninv, f0.y * ninv, f1.x * ninv, f1.y * ninv),
                uly_pack_e4m3x4(f2.x * ninv, f2.y * ninv, f3.x * ninv, f3.y * ninv));
            st_u2(reinterpret_cast<uint2*>(dst + (c * 32 + lane) * 8), pk);
        }
        const float2 rf = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(qrp) + lane));
        const float rmx = uly_warp_max(fmaxf(fabsf(rf.x), fabsf(rf.y)));
        const float rsc = fmaxf(rmx, 1e-6f) * (1.0f / 448.0f), rinv = 1.0f / rsc;
        const uint32_t rp = uly_pack_e4m3x4(rf.x * rinv, rf.y * rinv, 0.0f, 0.0f);
        if constexpr (WRITE_THROUGH) {
            const uint32_t rp_hi = __shfl_down_sync(0xFFFFFFFFu, rp, 1);
            const uint32_t rp_w  = (rp & 0xFFFFu) | ((rp_hi & 0xFFFFu) << 16);
            const uint32_t rp_w2 = __shfl_down_sync(0xFFFFFFFFu, rp_w, 2);
            if ((lane & 3) == 0) {
                st_u2(reinterpret_cast<uint2*>(dst + kKvLoraRank + (lane >> 2) * 8), make_uint2(rp_w, rp_w2));
            }
        } else {
            *reinterpret_cast<uint16_t*>(dst + kKvLoraRank + lane * 2) = static_cast<uint16_t>(rp & 0xFFFFu);
        }
        if (lane == 0) {
            const float2 sc2 = make_float2(nsc * kUlyAttnScale, rsc * kUlyAttnScale);
            st_u2(reinterpret_cast<uint2*>(dst + 576), *reinterpret_cast<const uint2*>(&sc2));
            st_u2(reinterpret_cast<uint2*>(dst + 584), make_uint2(0u, 0u));
        }
    }
}

// Fused Q_abs+Q_rope E4M3 quantize directly into write-through RS4 CW/CCW NIC staging buffers (ZERO d_q_snd!)
__global__ __launch_bounds__(256, 4)
void k_stage_rs4_q_ulysses(
    uint8_t* __restrict__ dst_cw,
    uint8_t* __restrict__ dst_ccw,
    const __nv_bfloat16* __restrict__ q_abs,
    const __nv_bfloat16* __restrict__ q_full,
    int M_q, int off_mq, int cur_mq, int rank)
{
    const int mq_in = blockIdx.x;
    const int peer  = blockIdx.y; // 0=cw, 1=ccw, 2=opp
    if (mq_in >= cur_mq) return;
    constexpr size_t kQBytes = 16ULL * 592ULL; // 9,472 B = 148 * 64 B!
    const int dst_r = (peer == 0) ? ((rank + 1) & 3) : ((peer == 1) ? ((rank + 3) & 3) : ((rank + 2) & 3));
    const int m     = dst_r * M_q + off_mq + mq_in;
    const size_t cur_bytes = static_cast<size_t>(cur_mq) * kQBytes;
    const int half_mq      = cur_mq >> 1;
    uint8_t* dst_q = nullptr;
    if (peer == 0) {
        dst_q = dst_cw + static_cast<size_t>(mq_in) * kQBytes;
    } else if (peer == 1) {
        dst_q = dst_ccw + static_cast<size_t>(mq_in) * kQBytes;
    } else if (mq_in < half_mq) {
        dst_q = dst_cw + cur_bytes + static_cast<size_t>(mq_in) * kQBytes;
    } else {
        dst_q = dst_ccw + cur_bytes + static_cast<size_t>(mq_in - half_mq) * kQBytes;
    }
    uly_quant_one_query_16h<true>(q_abs, q_full, dst_q, m, threadIdx.x >> 5, threadIdx.x & 31);
}

__global__ __launch_bounds__(256, 4)
void k_quant_local_q_ulysses(
    uint8_t* __restrict__ dst_loc,
    const __nv_bfloat16* __restrict__ q_abs,
    const __nv_bfloat16* __restrict__ q_full,
    int M_q, int rank)
{
    const int mq = blockIdx.x;
    if (mq >= M_q) return;
    const int m = rank * M_q + mq;
    uly_quant_one_query_16h<false>(q_abs, q_full, dst_loc + static_cast<size_t>(mq) * 16ULL * 592ULL,
                                   m, threadIdx.x >> 5, threadIdx.x & 31);
}

} // namespace

bool DirectComm::alltoall_q_ulysses_tp4(
    const __nv_bfloat16* d_q_abs, const __nv_bfloat16* d_q_full,
    void* d_q_recv_4r, int M, cudaStream_t stream)
{
    if (M <= 0) return true;
    if (world_size_ != 4 || !is_roce_tp4() || !ring_active_ || !d_ring_ctrl_ ||
        stream_capturing(stream) || (M & 7) != 0) {
        return false;
    }
    const int M_q = M >> 2;
    constexpr size_t kQBytes = 16ULL * 592ULL; // 9,472 B
    const size_t nbytes_per_peer = static_cast<size_t>(M_q) * kQBytes;
    const size_t max_cur_b = (buf_bytes_ / 2ULL) & ~size_t{255};
    const int max_mq       = static_cast<int>(max_cur_b / kQBytes) & ~1; // MUST be even so s0 lands on exact query boundary!
    if (max_mq < 2) return false;
    const int half_mq  = ((M_q + 1) / 2 + 1) & ~1;
    const int cap_mq   = std::min(max_mq, (M_q >= 32) ? half_mq : M_q);
    const int n_chunks = (M_q + cap_mq - 1) / cap_mq;
    if ((M_q & 1) != 0) return false;

    uint8_t* out_b   = static_cast<uint8_t*>(d_q_recv_4r);
    uint8_t* out_loc = out_b + static_cast<size_t>(rank_) * nbytes_per_peer;
    uint8_t* out_cw  = out_b + static_cast<size_t>((rank_ + 1) & 3) * nbytes_per_peer;
    uint8_t* out_ccw = out_b + static_cast<size_t>((rank_ + 3) & 3) * nbytes_per_peer;
    uint8_t* out_opp = out_b + static_cast<size_t>((rank_ + 2) & 3) * nbytes_per_peer;
    auto* ctrl = static_cast<CommRingCtrl*>(d_ring_ctrl_);

    auto stage_c = [&](int off_mq, int cur_mq, int sl) {
        k_stage_rs4_q_ulysses<<<dim3(cur_mq, 3), 256, 0, stream>>>(
            static_cast<uint8_t*>(d_send_[sl]), static_cast<uint8_t*>(d_tp4_send_ccw_[sl]),
            d_q_abs, d_q_full, M_q, off_mq, cur_mq, rank_);
    };
    auto unpack_c = [&](int off_mq, int cur_mq, int sl) {
        const size_t off_b  = static_cast<size_t>(off_mq) * kQBytes;
        const size_t cur_u4 = (static_cast<size_t>(cur_mq) * kQBytes) >> 4;
        k_copy_3peers_from_nic_u4<<<static_cast<int>((cur_u4 + 255ULL) / 256ULL), 256, 0, stream>>>(
            out_cw + off_b, out_ccw + off_b, out_opp + off_b,
            d_tp4_recv_[sl][0], d_tp4_recv_[sl][1], d_tp4_recv_[sl][2], cur_u4);
    };
    auto local_quant = [&]() {
        k_quant_local_q_ulysses<<<M_q, 256, 0, stream>>>(out_loc, d_q_abs, d_q_full, M_q, rank_);
    };

    if (M_q >= 128 && (M_q & 7) == 0 && (M_q >> 2) <= max_mq) {
        // Wave G6d.5: 4-Chunk 4-Slot Zero-Race GPU/NIC Pipeline (cuts exposed GPU staging/unpack in HALF!)
        const int c_mq = M_q >> 2;
        const uint32_t c_bytes = static_cast<uint32_t>(static_cast<size_t>(c_mq) * kQBytes);
        const int s0 = next_slot_ & 1;
        const int sA = s0, sB = 2, sC = s0 ^ 1, sD = 3;
        ring_expected_seq_ += 4ULL;
        stage_c(0 * c_mq, c_mq, sA);
        k_comm_ring_pipe_trigger<<<1, 32, 0, stream>>>(ctrl, static_cast<uint32_t>(sA), c_bytes, kRingOpRS4);
        stage_c(1 * c_mq, c_mq, sB);
        local_quant();
        k_comm_ring_pipe_wait<<<1, 32, 0, stream>>>(ctrl);
        k_comm_ring_pipe_trigger<<<1, 32, 0, stream>>>(ctrl, static_cast<uint32_t>(sB), c_bytes, kRingOpRS4);
        unpack_c(0 * c_mq, c_mq, sA);
        stage_c(2 * c_mq, c_mq, sC);
        k_comm_ring_pipe_wait<<<1, 32, 0, stream>>>(ctrl);
        k_comm_ring_pipe_trigger<<<1, 32, 0, stream>>>(ctrl, static_cast<uint32_t>(sC), c_bytes, kRingOpRS4);
        unpack_c(1 * c_mq, c_mq, sB);
        stage_c(3 * c_mq, c_mq, sD);
        k_comm_ring_pipe_wait<<<1, 32, 0, stream>>>(ctrl);
        k_comm_ring_pipe_trigger<<<1, 32, 0, stream>>>(ctrl, static_cast<uint32_t>(sD), c_bytes, kRingOpRS4);
        unpack_c(2 * c_mq, c_mq, sC);
        k_comm_ring_pipe_wait<<<1, 32, 0, stream>>>(ctrl);
        unpack_c(3 * c_mq, c_mq, sD);
    } else if (n_chunks >= 2) {
        const int sA = next_slot_ & 1;
        const int sB = sA ^ 1;
        for (int c = 0; c < n_chunks; c += 2) {
            const int off0 = c * cap_mq;
            const int mq0  = std::min(cap_mq, M_q - off0);
            if (c + 1 < n_chunks) {
                const int off1 = (c + 1) * cap_mq;
                const int mq1  = std::min(cap_mq, M_q - off1);
                ring_expected_seq_ += 2ULL;
                stage_c(off0, mq0, sA);
                k_comm_ring_pipe_trigger<<<1, 32, 0, stream>>>(ctrl, static_cast<uint32_t>(sA), static_cast<uint32_t>(mq0 * kQBytes), kRingOpRS4);
                stage_c(off1, mq1, sB);
                if (c == 0) local_quant();
                k_comm_ring_pipe_wait<<<1, 32, 0, stream>>>(ctrl);
                k_comm_ring_pipe_trigger<<<1, 32, 0, stream>>>(ctrl, static_cast<uint32_t>(sB), static_cast<uint32_t>(mq1 * kQBytes), kRingOpRS4);
                unpack_c(off0, mq0, sA);
                k_comm_ring_pipe_wait<<<1, 32, 0, stream>>>(ctrl);
                unpack_c(off1, mq1, sB);
            } else {
                const int sl = next_slot_ & 1;
                next_slot_ ^= 1;
                ++ring_expected_seq_;
                stage_c(off0, mq0, sl);
                k_comm_ring_xchg_u4<<<1, 32, 0, stream>>>(
                    nullptr, nullptr, 0, ctrl, static_cast<uint32_t>(sl), static_cast<uint32_t>(mq0 * kQBytes), kRingOpRS4);
                unpack_c(off0, mq0, sl);
            }
        }
    } else {
        const int sl = next_slot_ & 1;
        next_slot_ ^= 1;
        ++ring_expected_seq_;
        stage_c(0, M_q, sl);
        k_comm_ring_pipe_trigger<<<1, 32, 0, stream>>>(ctrl, static_cast<uint32_t>(sl), static_cast<uint32_t>(nbytes_per_peer), kRingOpRS4);
        local_quant();
        k_comm_ring_pipe_wait<<<1, 32, 0, stream>>>(ctrl);
        unpack_c(0, M_q, sl);
    }
    stats_.allgather_calls++;
    stats_.allgather_bytes += nbytes_per_peer;
    return true;
}

bool DirectComm::alltoall_bf16_mxfp8_tp4(const __nv_bfloat16* d_in_4r, __nv_bfloat16* d_out_4r, size_t elems_per_peer, cudaStream_t stream, bool skip_local_copy) {
    if (elems_per_peer == 0) return true;
    if (world_size_ != 4 || !is_roce_tp4() || !ring_active_ || !d_ring_ctrl_ ||
        stream_capturing(stream) || (elems_per_peer & 2047ULL) != 0ULL ||
        !u4_aligned(d_in_4r, d_out_4r, elems_per_peer * sizeof(__nv_bfloat16))) {
        return false;
    }
    const __nv_bfloat16* in_loc  = d_in_4r  + static_cast<size_t>(rank_) * elems_per_peer;
    __nv_bfloat16*       out_loc = d_out_4r + static_cast<size_t>(rank_) * elems_per_peer;
    const __nv_bfloat16* in_cw   = d_in_4r  + static_cast<size_t>((rank_ + 1) & 3) * elems_per_peer;
    const __nv_bfloat16* in_ccw  = d_in_4r  + static_cast<size_t>((rank_ + 3) & 3) * elems_per_peer;
    const __nv_bfloat16* in_opp  = d_in_4r  + static_cast<size_t>((rank_ + 2) & 3) * elems_per_peer;
    __nv_bfloat16*       out_cw  = d_out_4r + static_cast<size_t>((rank_ + 1) & 3) * elems_per_peer;
    __nv_bfloat16*       out_ccw = d_out_4r + static_cast<size_t>((rank_ + 3) & 3) * elems_per_peer;
    __nv_bfloat16*       out_opp = d_out_4r + static_cast<size_t>((rank_ + 2) & 3) * elems_per_peer;

    const size_t max_pack = (buf_bytes_ / 2ULL) & ~size_t{255};
    const size_t max_e    = ((max_pack * 32ULL) / 33ULL) & ~size_t{2047};
    const size_t half_e   = (((elems_per_peer + 1ULL) / 2ULL) + 2047ULL) & ~size_t{2047};
    const size_t cap_e    = std::min(max_e, (elems_per_peer >= 262144ULL) ? half_e : elems_per_peer);
    const size_t n_chunks = (elems_per_peer + cap_e - 1ULL) / cap_e;
    auto* ctrl = static_cast<CommRingCtrl*>(d_ring_ctrl_);

    auto stage_c = [&](size_t off, size_t cur_e, int sl, size_t& out_spack) {
        const size_t s_pack = cur_e + (cur_e >> 5);
        const size_t s0_b   = (s_pack >= 128ULL) ? ((s_pack / 2ULL) & ~63ULL) : s_pack;
        const size_t tot_th = cur_e >> 4;
        k_stage_rs4_bf16_to_mxfp8<<<static_cast<int>((tot_th + 255ULL) / 256ULL), 256, 0, stream>>>(
            static_cast<uint8_t*>(d_send_[sl]), static_cast<uint8_t*>(d_tp4_send_ccw_[sl]),
            in_cw + off, in_ccw + off, in_opp + off, cur_e, s_pack, s0_b);
        out_spack = s_pack;
    };
    auto unpack_c = [&](size_t off, size_t cur_e, int sl) {
        const size_t tot_th = cur_e >> 4;
        k_unpack_mxfp8_tp4_all3<false><<<static_cast<int>((tot_th + 255ULL) / 256ULL), 256, 0, stream>>>(
            out_cw + off, out_ccw + off, out_opp + off,
            static_cast<const uint8_t*>(d_tp4_recv_[sl][0]),
            static_cast<const uint8_t*>(d_tp4_recv_[sl][1]),
            static_cast<const uint8_t*>(d_tp4_recv_[sl][2]), cur_e);
    };
    auto local_copy = [&]() {
        if (!skip_local_copy && out_loc != in_loc) {
            const size_t loc_u4 = (elems_per_peer * sizeof(__nv_bfloat16)) >> 4;
            k_copy_u4<<<static_cast<int>((loc_u4 + 255ULL) / 256ULL), 256, 0, stream>>>(out_loc, in_loc, loc_u4);
        }
    };

    if (n_chunks >= 2ULL) {
        const int sA = next_slot_ & 1;
        const int sB = sA ^ 1;
        for (size_t c = 0; c < n_chunks; c += 2ULL) {
            const size_t off0 = c * cap_e;
            const size_t cur0 = std::min(cap_e, elems_per_peer - off0);
            if (c + 1ULL < n_chunks) {
                const size_t off1 = (c + 1ULL) * cap_e;
                const size_t cur1 = std::min(cap_e, elems_per_peer - off1);
                size_t sp0 = 0, sp1 = 0;
                ring_expected_seq_ += 2ULL;
                stage_c(off0, cur0, sA, sp0);
                k_comm_ring_pipe_trigger<<<1, 32, 0, stream>>>(ctrl, static_cast<uint32_t>(sA), static_cast<uint32_t>(sp0), kRingOpRS4);
                stage_c(off1, cur1, sB, sp1);
                if (c == 0ULL) local_copy();
                k_comm_ring_pipe_wait<<<1, 32, 0, stream>>>(ctrl);
                k_comm_ring_pipe_trigger<<<1, 32, 0, stream>>>(ctrl, static_cast<uint32_t>(sB), static_cast<uint32_t>(sp1), kRingOpRS4);
                unpack_c(off0, cur0, sA);
                k_comm_ring_pipe_wait<<<1, 32, 0, stream>>>(ctrl);
                unpack_c(off1, cur1, sB);
            } else {
                const int sl = next_slot_ & 1;
                next_slot_ ^= 1;
                size_t sp0 = 0;
                ++ring_expected_seq_;
                stage_c(off0, cur0, sl, sp0);
                k_comm_ring_xchg_u4<<<1, 32, 0, stream>>>(
                    nullptr, nullptr, 0, ctrl, static_cast<uint32_t>(sl), static_cast<uint32_t>(sp0), kRingOpRS4);
                unpack_c(off0, cur0, sl);
            }
        }
    } else {
        const int sl = next_slot_ & 1;
        next_slot_ ^= 1;
        size_t sp0 = 0;
        ++ring_expected_seq_;
        stage_c(0ULL, elems_per_peer, sl, sp0);
        k_comm_ring_pipe_trigger<<<1, 32, 0, stream>>>(ctrl, static_cast<uint32_t>(sl), static_cast<uint32_t>(sp0), kRingOpRS4);
        local_copy();
        k_comm_ring_pipe_wait<<<1, 32, 0, stream>>>(ctrl);
        unpack_c(0ULL, elems_per_peer, sl);
    }
    stats_.allgather_calls++;
    stats_.allgather_bytes += elems_per_peer + (elems_per_peer >> 5);
    return true;
}

// Wave G6d.5: Pure Write-Through 16B Copy of Pre-Packed Block-32 MXFP8 Peer Shards into RS4 NIC Buffers (0 BF16 Quant!)
__global__ void __launch_bounds__(256, 4) k_stage_rs4_mxfp8_copy(
    uint8_t* __restrict__ send_cw,
    uint8_t* __restrict__ send_ccw,
    const uint8_t* __restrict__ in_cw_d,  const uint8_t* __restrict__ in_cw_s,
    const uint8_t* __restrict__ in_ccw_d, const uint8_t* __restrict__ in_ccw_s,
    const uint8_t* __restrict__ in_opp_d, const uint8_t* __restrict__ in_opp_s,
    size_t cur_e, size_t s_pack, size_t s0_bytes
) {
    const size_t tid_g    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t data_off = tid_g * 16ULL;
    if (data_off >= cur_e) return;
    const int    lane     = threadIdx.x & 31;
    const size_t warp_blk = (tid_g >> 5) * 16ULL;

    const uint4 o_cw  = __ldg(reinterpret_cast<const uint4*>(in_cw_d  + data_off));
    const uint4 o_ccw = __ldg(reinterpret_cast<const uint4*>(in_ccw_d + data_off));
    const uint4 o_opp = __ldg(reinterpret_cast<const uint4*>(in_opp_d + data_off));
    comm_st_wt_u4(send_cw  + data_off, o_cw);
    comm_st_wt_u4(send_ccw + data_off, o_ccw);
    if (data_off < s0_bytes) {
        comm_st_wt_u4(send_cw  + s_pack + data_off, o_opp);
    } else {
        comm_st_wt_u4(send_ccw + s_pack + (data_off - s0_bytes), o_opp);
    }
    if (lane == 0) {
        comm_st_wt_u4(send_cw  + cur_e + warp_blk, __ldg(reinterpret_cast<const uint4*>(in_cw_s  + warp_blk)));
        comm_st_wt_u4(send_ccw + cur_e + warp_blk, __ldg(reinterpret_cast<const uint4*>(in_ccw_s + warp_blk)));
        comm_st_wt_u4(send_ccw + s_pack + (cur_e + warp_blk - s0_bytes), __ldg(reinterpret_cast<const uint4*>(in_opp_s + warp_blk)));
    }
}

bool DirectComm::alltoall_mxfp8_to_bf16_tp4(
    const uint8_t* d_in_mxfp8_4r, __nv_bfloat16* d_out_4r,
    size_t elems_per_peer, cudaStream_t stream, bool skip_local_copy)
{
    if (elems_per_peer == 0) return true;
    if (world_size_ != 4 || !is_roce_tp4() || !ring_active_ || !d_ring_ctrl_ ||
        stream_capturing(stream) || (elems_per_peer & 2047ULL) != 0ULL) {
        return false;
    }
    const size_t peer_stride = elems_per_peer + (elems_per_peer >> 5);
    const uint8_t* in_cw_d  = d_in_mxfp8_4r + static_cast<size_t>((rank_ + 1) & 3) * peer_stride;
    const uint8_t* in_ccw_d = d_in_mxfp8_4r + static_cast<size_t>((rank_ + 3) & 3) * peer_stride;
    const uint8_t* in_opp_d = d_in_mxfp8_4r + static_cast<size_t>((rank_ + 2) & 3) * peer_stride;
    const uint8_t* in_cw_s  = in_cw_d  + elems_per_peer;
    const uint8_t* in_ccw_s = in_ccw_d + elems_per_peer;
    const uint8_t* in_opp_s = in_opp_d + elems_per_peer;

    __nv_bfloat16* out_cw  = d_out_4r + static_cast<size_t>((rank_ + 1) & 3) * elems_per_peer;
    __nv_bfloat16* out_ccw = d_out_4r + static_cast<size_t>((rank_ + 3) & 3) * elems_per_peer;
    __nv_bfloat16* out_opp = d_out_4r + static_cast<size_t>((rank_ + 2) & 3) * elems_per_peer;

    const size_t max_pack = (buf_bytes_ / 2ULL) & ~size_t{255};
    const size_t max_e    = ((max_pack * 32ULL) / 33ULL) & ~size_t{2047};
    auto* ctrl = static_cast<CommRingCtrl*>(d_ring_ctrl_);

    auto stage_c = [&](size_t off, size_t cur_e, int sl, size_t& out_spack) {
        const size_t s_pack = cur_e + (cur_e >> 5);
        const size_t s0_b   = (s_pack >= 128ULL) ? ((s_pack / 2ULL) & ~63ULL) : s_pack;
        const size_t tot_th = cur_e >> 4;
        k_stage_rs4_mxfp8_copy<<<static_cast<int>((tot_th + 255ULL) / 256ULL), 256, 0, stream>>>(
            static_cast<uint8_t*>(d_send_[sl]), static_cast<uint8_t*>(d_tp4_send_ccw_[sl]),
            in_cw_d  + off, in_cw_s  + (off >> 5),
            in_ccw_d + off, in_ccw_s + (off >> 5),
            in_opp_d + off, in_opp_s + (off >> 5),
            cur_e, s_pack, s0_b);
        out_spack = s_pack;
    };
    auto unpack_c = [&](size_t off, size_t cur_e, int sl) {
        const size_t tot_th = cur_e >> 4;
        k_unpack_mxfp8_tp4_all3<false><<<static_cast<int>((tot_th + 255ULL) / 256ULL), 256, 0, stream>>>(
            out_cw + off, out_ccw + off, out_opp + off,
            static_cast<const uint8_t*>(d_tp4_recv_[sl][0]),
            static_cast<const uint8_t*>(d_tp4_recv_[sl][1]),
            static_cast<const uint8_t*>(d_tp4_recv_[sl][2]), cur_e);
    };
    (void)skip_local_copy;

    if (elems_per_peer >= 1048576ULL && (elems_per_peer & 8191ULL) == 0ULL && (elems_per_peer >> 2) <= max_e) {
        // 4-Chunk 4-Slot Zero-Race GPU/NIC Pipeline!
        const size_t ce = elems_per_peer >> 2;
        const int s0 = next_slot_ & 1;
        const int sA = s0, sB = 2, sC = s0 ^ 1, sD = 3;
        size_t sp = 0;
        ring_expected_seq_ += 4ULL;
        stage_c(0 * ce, ce, sA, sp);
        k_comm_ring_pipe_trigger<<<1, 32, 0, stream>>>(ctrl, static_cast<uint32_t>(sA), static_cast<uint32_t>(sp), kRingOpRS4);
        stage_c(1 * ce, ce, sB, sp);
        k_comm_ring_pipe_wait<<<1, 32, 0, stream>>>(ctrl);
        k_comm_ring_pipe_trigger<<<1, 32, 0, stream>>>(ctrl, static_cast<uint32_t>(sB), static_cast<uint32_t>(sp), kRingOpRS4);
        unpack_c(0 * ce, ce, sA);
        stage_c(2 * ce, ce, sC, sp);
        k_comm_ring_pipe_wait<<<1, 32, 0, stream>>>(ctrl);
        k_comm_ring_pipe_trigger<<<1, 32, 0, stream>>>(ctrl, static_cast<uint32_t>(sC), static_cast<uint32_t>(sp), kRingOpRS4);
        unpack_c(1 * ce, ce, sB);
        stage_c(3 * ce, ce, sD, sp);
        k_comm_ring_pipe_wait<<<1, 32, 0, stream>>>(ctrl);
        k_comm_ring_pipe_trigger<<<1, 32, 0, stream>>>(ctrl, static_cast<uint32_t>(sD), static_cast<uint32_t>(sp), kRingOpRS4);
        unpack_c(2 * ce, ce, sC);
        k_comm_ring_pipe_wait<<<1, 32, 0, stream>>>(ctrl);
        unpack_c(3 * ce, ce, sD);
    } else {
        const size_t half_e   = (((elems_per_peer + 1ULL) / 2ULL) + 2047ULL) & ~size_t{2047};
        const size_t cap_e    = std::min(max_e, (elems_per_peer >= 262144ULL) ? half_e : elems_per_peer);
        const size_t n_chunks = (elems_per_peer + cap_e - 1ULL) / cap_e;
        if (n_chunks >= 2ULL) {
            const int sA = next_slot_ & 1, sB = sA ^ 1;
            for (size_t c = 0; c < n_chunks; c += 2ULL) {
                const size_t off0 = c * cap_e;
                const size_t cur0 = std::min(cap_e, elems_per_peer - off0);
                if (c + 1ULL < n_chunks) {
                    const size_t off1 = (c + 1ULL) * cap_e;
                    const size_t cur1 = std::min(cap_e, elems_per_peer - off1);
                    size_t sp0 = 0, sp1 = 0;
                    ring_expected_seq_ += 2ULL;
                    stage_c(off0, cur0, sA, sp0);
                    k_comm_ring_pipe_trigger<<<1, 32, 0, stream>>>(ctrl, static_cast<uint32_t>(sA), static_cast<uint32_t>(sp0), kRingOpRS4);
                    stage_c(off1, cur1, sB, sp1);
                    k_comm_ring_pipe_wait<<<1, 32, 0, stream>>>(ctrl);
                    k_comm_ring_pipe_trigger<<<1, 32, 0, stream>>>(ctrl, static_cast<uint32_t>(sB), static_cast<uint32_t>(sp1), kRingOpRS4);
                    unpack_c(off0, cur0, sA);
                    k_comm_ring_pipe_wait<<<1, 32, 0, stream>>>(ctrl);
                    unpack_c(off1, cur1, sB);
                } else {
                    const int sl = next_slot_ & 1; next_slot_ ^= 1;
                    size_t sp0 = 0; ++ring_expected_seq_;
                    stage_c(off0, cur0, sl, sp0);
                    k_comm_ring_xchg_u4<<<1, 32, 0, stream>>>(
                        nullptr, nullptr, 0, ctrl, static_cast<uint32_t>(sl), static_cast<uint32_t>(sp0), kRingOpRS4);
                    unpack_c(off0, cur0, sl);
                }
            }
        } else {
            const int sl = next_slot_ & 1; next_slot_ ^= 1;
            size_t sp0 = 0; ++ring_expected_seq_;
            stage_c(0ULL, elems_per_peer, sl, sp0);
            k_comm_ring_xchg_u4<<<1, 32, 0, stream>>>(
                nullptr, nullptr, 0, ctrl, static_cast<uint32_t>(sl), static_cast<uint32_t>(sp0), kRingOpRS4);
            unpack_c(0ULL, elems_per_peer, sl);
        }
    }
    stats_.allgather_calls++;
    stats_.allgather_bytes += elems_per_peer + (elems_per_peer >> 5);
    return true;
}

void DirectComm::gpu_barrier(cudaStream_t stream) {
    if (world_size_ <= 1) return;
    if (is_pcie_p2p()) {
        pcie_detail::gpu_barrier(*pcie_group_, rank_, stream);
    }
}

} // namespace glm54::comm
