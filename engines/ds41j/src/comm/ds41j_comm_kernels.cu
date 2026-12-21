#define DS41J_WITH_CUDA 1
#include "ds41j_comm.h"
#include "ds41j_config.h"
#include "ds41j_kernels.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>

namespace ds41j::comm {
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

static inline void stage_d2h_fast(void* d_dst, void* h_dst, const void* d_src, size_t nbytes, cudaStream_t stream) {
    if (d_dst != nullptr && nbytes >= 65536ULL && (nbytes & 15ULL) == 0ULL &&
        (reinterpret_cast<uintptr_t>(d_dst) & 15ULL) == 0ULL &&
        (reinterpret_cast<uintptr_t>(d_src) & 15ULL) == 0ULL) {
        const size_t n_u4 = nbytes >> 4;
        const int grid = static_cast<int>((n_u4 + 255ULL) / 256ULL);
        k_copy_u4<<<grid, 256, 0, stream>>>(d_dst, d_src, n_u4);
    } else if (d_dst != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(d_dst, d_src, nbytes, cudaMemcpyDeviceToDevice, stream));
    } else {
        CUDA_CHECK(cudaMemcpyAsync(h_dst, d_src, nbytes, cudaMemcpyDeviceToHost, stream));
    }
}

// 1-thread CUDA-Graph-Capturable GPU Signal & Wait for Host-Proxy RoCE Ring (DGX Spark TP=2 only!)
__global__ void __launch_bounds__(32, 1) k_comm_ring_signal(
    CommRingCtrl* __restrict__ ctrl,
    uint32_t slot,
    uint32_t nbytes
) {
    const uint64_t next = ctrl->dev_seq + 1ULL;
    ctrl->dev_seq    = next;
    ctrl->gpu_slot   = slot;
    ctrl->gpu_nbytes = nbytes;
    __threadfence_system();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(&ctrl->gpu_ready_seq), "l"(next) : "memory");
#else
    ctrl->gpu_ready_seq = next;
    __threadfence_system();
#endif
}

// Fused 1-kernel Zero-DMA Copy + Signal + Spin-Wait for Host-Proxy RoCE Ring (DGX Spark TP=2!)
// Eliminates cudaMemcpyAsync DMA-engine handoff + 2 extra kernel launches per AllReduce (80x/step)!
__global__ void __launch_bounds__(1024, 1) k_comm_ring_xchg_u4(
    void* __restrict__ d_send_dst,       // nullable if already staged or rank 1 bcast recv-only
    const void* __restrict__ d_src,      // nullable if d_send_dst == nullptr
    size_t n_u4,
    CommRingCtrl* __restrict__ ctrl,
    uint32_t slot,
    uint32_t nbytes
) {
    if (d_send_dst != nullptr && d_src != nullptr) {
        uint4* dst4 = reinterpret_cast<uint4*>(d_send_dst);
        const uint4* src4 = reinterpret_cast<const uint4*>(d_src);
        for (size_t i = threadIdx.x; i < n_u4; i += blockDim.x) {
            dst4[i] = src4[i];
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint64_t next = ctrl->dev_seq + 1ULL;
        ctrl->dev_seq    = next;
        ctrl->gpu_slot   = slot;
        ctrl->gpu_nbytes = nbytes;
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
            if (done >= next) {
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

// Wave-10C: 1-Kernel Zero-Host-Sync Raw Byte Exchange for In-Graph DSpark Markov (32B..256B, 0 CPU sync!)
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
        for (size_t i = threadIdx.x; i < n_u4; i += blockDim.x) sd[i] = ss[i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint64_t next = ctrl->dev_seq + 1ULL;
        ctrl->dev_seq    = next;
        ctrl->gpu_slot   = slot;
        ctrl->gpu_nbytes = nbytes;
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
            if (done >= next) {
                __threadfence_system();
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
    if (d_peer_dst != nullptr && d_recv_src != nullptr) {
        uint4* pd = reinterpret_cast<uint4*>(d_peer_dst);
        const uint4* rs = reinterpret_cast<const uint4*>(d_recv_src);
        for (size_t i = threadIdx.x; i < n_u4; i += blockDim.x) pd[i] = rs[i];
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
#else
        done = ctrl->cpu_done_seq;
        __threadfence_system();
#endif
        if (done >= want) {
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

} // namespace

void DirectComm::ring_signal_gpu(int slot, size_t nbytes, cudaStream_t stream) {
    if (!ring_active_ || !d_ring_ctrl_) return;
    cudaStreamCaptureStatus cst = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cst) == cudaSuccess && cst == cudaStreamCaptureStatusActive) {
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
    if (cudaStreamIsCapturing(stream, &cst) == cudaSuccess && cst == cudaStreamCaptureStatusActive) {
        ++capture_ring_ops_;
    } else {
        ++ring_expected_seq_;
    }
    const int n_th = (nbytes <= 512ULL) ? 32 : 256;
    k_comm_ring_xchg_raw_u4<<<1, n_th, 0, stream>>>(
        d_send_[slot], d_local, d_peer, d_recv_[slot], nbytes >> 4,
        static_cast<CommRingCtrl*>(d_ring_ctrl_),
        static_cast<uint32_t>(slot), static_cast<uint32_t>(nbytes));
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

    // CUDA-Graph-safe GPU-Direct Host-Proxy RoCE Ring path for small decode/verify/DSpark buffers (<= 1 MiB)
    if (ring_active_ && total_bytes <= (1ULL << 20) && total_bytes <= buf_bytes_) {
        const int slot = next_slot_ & 1;
        next_slot_ ^= 1;
        cudaStreamCaptureStatus cst = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cst) == cudaSuccess && cst == cudaStreamCaptureStatusActive) {
            ++capture_ring_ops_;
        } else {
            ++ring_expected_seq_;
        }
        if (d_send_[slot] != nullptr && (total_bytes & 15ULL) == 0ULL &&
            (reinterpret_cast<uintptr_t>(d_buf) & 15ULL) == 0ULL && total_bytes <= 262144ULL) {
            const int n_th = (total_bytes > 32768ULL) ? 1024 : 256;
            k_comm_ring_xchg_u4<<<1, n_th, 0, stream>>>(
                d_send_[slot], d_buf, total_bytes >> 4,
                static_cast<CommRingCtrl*>(d_ring_ctrl_),
                static_cast<uint32_t>(slot), static_cast<uint32_t>(total_bytes));
        } else {
            if (d_send_[slot] != nullptr && (total_bytes & 15ULL) == 0ULL &&
                (reinterpret_cast<uintptr_t>(d_buf) & 15ULL) == 0ULL) {
                const size_t n_u4 = total_bytes >> 4;
                k_copy_u4<<<static_cast<int>((n_u4 + 255ULL) / 256ULL), 256, 0, stream>>>(d_send_[slot], d_buf, n_u4);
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
        CUDA_CHECK(cudaStreamSynchronize(stream));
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

void DirectComm::allreduce_f32_inplace(float* d_buf, size_t count, cudaStream_t stream) {
    if (world_size_ <= 1 || count == 0) return;
    if (is_pcie_p2p()) {
        pcie_detail::allreduce_f32_inplace(*pcie_group_, rank_, d_buf, count, stream);
        stats_.allreduce_calls++;
        stats_.allreduce_bytes += count * sizeof(float);
        return;
    }
    const size_t max_elems = buf_bytes_ / sizeof(float);
    for (size_t off = 0; off < count; off += max_elems) {
        const size_t cur = std::min(max_elems, count - off);
        const size_t nbytes = cur * sizeof(float);
        const int slot = next_slot_;
        next_slot_ ^= 1;

        CUDA_CHECK(cudaMemcpyAsync(h_send_[slot], d_buf + off, nbytes, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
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
    for (size_t off = 0; off < count; off += max_elems) {
        const size_t cur = std::min(max_elems, count - off);
        const size_t nbytes = cur * sizeof(float);
        const int slot = next_slot_;
        next_slot_ ^= 1;

        CUDA_CHECK(cudaMemcpyAsync(h_send_[slot], d_in + off, nbytes, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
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
        k_copy_u4<<<static_cast<int>((n_u4 + 255ULL) / 256ULL), 256, 0, stream>>>(d_send_[slot], static_cast<const uint8_t*>(d_src) + off, n_u4);
        k_comm_ring_xchg_u4<<<1, 32, 0, stream>>>(nullptr, nullptr, 0, static_cast<CommRingCtrl*>(d_ring_ctrl_),
                                                  static_cast<uint32_t>(slot), static_cast<uint32_t>(cur));
        consume(d_recv_[slot], off, cur);
    }
}

bool DirectComm::ring_bulk_ok() const {
    static const bool on = [] { const char* e = std::getenv("DS41J_SPARK_SHARD"); return e == nullptr || std::atoi(e) != 0; }();
    return on && world_size_ == 2 && !is_pcie_p2p() && ring_active_ && d_ring_ctrl_ && d_send_[0] && d_send_[1] && d_recv_[0] && d_recv_[1];
}

static inline bool u4_aligned(const void* a, const void* b, size_t nbytes) {
    return ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b) | nbytes) & 15ULL) == 0ULL;
}

static inline bool stream_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus cst = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(stream, &cst) == cudaSuccess && cst == cudaStreamCaptureStatusActive;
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
    if (ring_bulk_ok() && u4_aligned(d_in, d_out, nbytes) && !stream_capturing(stream)) {
        uint8_t* out = reinterpret_cast<uint8_t*>(d_out);
        uint8_t* mine = out + static_cast<size_t>(rank_) * nbytes;
        if (static_cast<const void*>(mine) != static_cast<const void*>(d_in)) CUDA_CHECK(cudaMemcpyAsync(mine, d_in, nbytes, cudaMemcpyDeviceToDevice, stream));
        uint8_t* peer_out = out + static_cast<size_t>(rank_ ^ 1) * nbytes;
        ring_bulk(d_in, nbytes, stream, [&](const void* got, size_t off, size_t cur) {
            const size_t n_u4 = cur >> 4;
            k_copy_u4<<<static_cast<int>((n_u4 + 255ULL) / 256ULL), 256, 0, stream>>>(peer_out + off, got, n_u4);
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
    CUDA_CHECK(cudaStreamSynchronize(stream));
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
    if (ring_bulk_ok() && u4_aligned(d_in, d_out_all, nbytes_per_rank) && !stream_capturing(stream)) {
        uint8_t* out = reinterpret_cast<uint8_t*>(d_out_all);
        uint8_t* mine = out + static_cast<size_t>(rank_) * nbytes_per_rank;
        if (static_cast<const void*>(mine) != static_cast<const void*>(d_in)) CUDA_CHECK(cudaMemcpyAsync(mine, d_in, nbytes_per_rank, cudaMemcpyDeviceToDevice, stream));
        uint8_t* peer_out = out + static_cast<size_t>(rank_ ^ 1) * nbytes_per_rank;
        ring_bulk(d_in, nbytes_per_rank, stream, [&](const void* got, size_t off, size_t cur) {
            const size_t n_u4 = cur >> 4;
            k_copy_u4<<<static_cast<int>((n_u4 + 255ULL) / 256ULL), 256, 0, stream>>>(peer_out + off, got, n_u4);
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
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (!rdma_exchange_pinned(slot, nbytes_per_rank)) {
        die("DirectComm::allgather_bytes_gpu RDMA exchange failed");
    }
    const int peer = rank_ ^ 1;
    CUDA_CHECK(cudaMemcpyAsync(out_b + static_cast<size_t>(peer) * nbytes_per_rank, h_recv_[slot], nbytes_per_rank,
                               cudaMemcpyHostToDevice, stream));
    stats_.allgather_calls++;
    stats_.allgather_bytes += nbytes_per_rank;
}

void DirectComm::bcast_bf16_from_r0(__nv_bfloat16* d_buf, size_t count, cudaStream_t stream) {
    if (world_size_ <= 1 || count == 0) return;
    if (is_pcie_p2p()) {
        pcie_detail::bcast_bf16_from_r0(*pcie_group_, rank_, d_buf, count, stream);
        return;
    }
    const size_t total_bytes = count * sizeof(__nv_bfloat16);
    if (ring_active_ && total_bytes <= (1ULL << 20) && total_bytes <= buf_bytes_) {
        const int slot = next_slot_ & 1;
        next_slot_ ^= 1;
        cudaStreamCaptureStatus cst = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cst) == cudaSuccess && cst == cudaStreamCaptureStatusActive) {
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
                    k_copy_u4<<<static_cast<int>((n_u4 + 255ULL) / 256ULL), 256, 0, stream>>>(d_send_[slot], d_buf, n_u4);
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
                k_copy_u4<<<static_cast<int>((n_u4 + 255ULL) / 256ULL), 256, 0, stream>>>(d_buf, d_recv_[slot], n_u4);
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
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (!rdma_exchange_pinned(slot, nbytes)) {
            die("DirectComm::bcast_bf16_from_r0 RDMA exchange failed");
        }
        if (rank_ == 1) {
            if (d_recv_[slot] != nullptr && nbytes >= 65536ULL && (nbytes & 15ULL) == 0ULL &&
                (reinterpret_cast<uintptr_t>(d_buf + off) & 15ULL) == 0ULL) {
                const size_t n_u4 = nbytes >> 4;
                k_copy_u4<<<static_cast<int>((n_u4 + 255ULL) / 256ULL), 256, 0, stream>>>(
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

void DirectComm::scatter_bytes_from_r0(const void* d_src_all_r0, void* d_dst_local, size_t nbytes_per_rank, cudaStream_t stream) {
    if (nbytes_per_rank == 0) return;
    if (world_size_ <= 1) {
        if (d_src_all_r0 != d_dst_local) {
            CUDA_CHECK(cudaMemcpyAsync(d_dst_local, d_src_all_r0, nbytes_per_rank, cudaMemcpyDeviceToDevice, stream));
        }
        return;
    }
    if (is_pcie_p2p()) {
        pcie_detail::scatter_bytes_from_r0(*pcie_group_, rank_, d_src_all_r0, d_dst_local, nbytes_per_rank, stream);
        return;
    }
    die("DirectComm::scatter_bytes_from_r0 is PCIe P2P only");
}

void DirectComm::gpu_barrier(cudaStream_t stream) {
    if (world_size_ <= 1) return;
    if (is_pcie_p2p()) {
        pcie_detail::gpu_barrier(*pcie_group_, rank_, stream);
    }
}

void DirectComm::allreduce_bf16_mhc_post_collapse(
    const __nv_bfloat16* d_branch,
    const __nv_bfloat16* d_h4_in,
    const float* d_post,
    const float* d_comb,
    __nv_bfloat16* d_h4_out,
    const float* d_next_pre,
    const __nv_bfloat16* d_norm_w,
    __nv_bfloat16* d_out_x,
    float* d_out_rsqrt_h,
    uint8_t* d_out_x_fp8,
    uint8_t* d_out_x_sc_lin,
    int M,
    cudaStream_t stream,
    int8_t*  d_out_x_i8,
    float*   d_out_x_i8_sc,
    int32_t* d_out_x_i8_sum8
) {
    if (M <= 0 || world_size_ <= 1) return;
    if (is_pcie_p2p()) {
        pcie_detail::allreduce_bf16_mhc_post_collapse(
            *pcie_group_, rank_, d_branch, d_h4_in, d_post, d_comb, d_h4_out,
            d_next_pre, d_norm_w, d_out_x, d_out_rsqrt_h, d_out_x_fp8, d_out_x_sc_lin, M, stream);
        stats_.allreduce_calls++;
        stats_.allreduce_bytes += static_cast<size_t>(M) * kHiddenSize * sizeof(__nv_bfloat16);
        return;
    }
    // RoCEv2 TP=2 fused path: GPU-Direct Host-Proxy RoCE Ring (100% CUDA-Graph safe!) or fallback host RDMA!
    const size_t nbytes = static_cast<size_t>(M) * kHiddenSize * sizeof(__nv_bfloat16);
    if (nbytes > buf_bytes_) {
        die("DirectComm::allreduce_bf16_mhc_post_collapse nbytes exceeds RoCE staging buffer");
    }
    const int slot = next_slot_ & 1;
    next_slot_ ^= 1;
    bool fused = false;
    if (ring_active_) {
        cudaStreamCaptureStatus cst = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cst) == cudaSuccess && cst == cudaStreamCaptureStatusActive) {
            ++capture_ring_ops_;
        } else {
            ++ring_expected_seq_;
        }
        fused = kernels::mhc_can_exchange(M) && d_send_[slot] != nullptr && d_recv_[slot] != nullptr &&
                (reinterpret_cast<uintptr_t>(d_branch) & 15ULL) == 0ULL;
        if (fused) {
            // the launch below sends, waits and combines
        } else if (d_send_[slot] != nullptr && (nbytes & 15ULL) == 0ULL &&
            (reinterpret_cast<uintptr_t>(d_branch) & 15ULL) == 0ULL && nbytes <= 262144ULL) {
            const int n_th = (nbytes > 32768ULL) ? 1024 : 256;
            k_comm_ring_xchg_u4<<<1, n_th, 0, stream>>>(
                d_send_[slot], d_branch, nbytes >> 4,
                static_cast<CommRingCtrl*>(d_ring_ctrl_),
                static_cast<uint32_t>(slot), static_cast<uint32_t>(nbytes));
        } else {
            if (d_send_[slot] != nullptr && (nbytes & 15ULL) == 0ULL &&
                (reinterpret_cast<uintptr_t>(d_branch) & 15ULL) == 0ULL) {
                const size_t n_u4 = nbytes >> 4;
                k_copy_u4<<<static_cast<int>((n_u4 + 255ULL) / 256ULL), 256, 0, stream>>>(d_send_[slot], d_branch, n_u4);
            } else {
                CUDA_CHECK(cudaMemcpyAsync(d_send_[slot], d_branch, nbytes, cudaMemcpyDeviceToDevice, stream));
            }
            k_comm_ring_xchg_u4<<<1, 32, 0, stream>>>(
                nullptr, nullptr, 0,
                static_cast<CommRingCtrl*>(d_ring_ctrl_),
                static_cast<uint32_t>(slot), static_cast<uint32_t>(nbytes));
        }
    } else {
        if (d_send_[slot] != nullptr && (nbytes & 15ULL) == 0ULL &&
            (reinterpret_cast<uintptr_t>(d_branch) & 15ULL) == 0ULL) {
            const size_t n_u4 = nbytes >> 4;
            k_copy_u4<<<static_cast<int>((n_u4 + 255ULL) / 256ULL), 256, 0, stream>>>(d_send_[slot], d_branch, n_u4);
        } else {
            CUDA_CHECK(cudaMemcpyAsync(h_send_[slot], d_branch, nbytes, cudaMemcpyDeviceToHost, stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (!rdma_exchange_pinned(slot, nbytes)) {
            die("DirectComm::allreduce_bf16_mhc_post_collapse RDMA exchange failed");
        }
    }
    const __nv_bfloat16* peer_ptr = static_cast<const __nv_bfloat16*>(d_recv_[slot] ? d_recv_[slot] : h_recv_[slot]);
    kernels::mhc_post_collapse_roce(
        d_branch, peer_ptr, rank_,
        d_h4_in, d_post, d_comb, d_h4_out, d_next_pre, d_norm_w,
        d_out_x, d_out_rsqrt_h, d_out_x_fp8, d_out_x_sc_lin,
        d_out_x_i8, d_out_x_i8_sc, d_out_x_i8_sum8, M, stream,
        fused ? d_send_[slot] : nullptr, fused ? d_ring_ctrl_ : nullptr,
        static_cast<uint32_t>(slot), static_cast<uint32_t>(nbytes));
    stats_.allreduce_calls++;
    stats_.allreduce_bytes += nbytes;
}

} // namespace ds41j::comm
