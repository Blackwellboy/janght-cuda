#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#if defined(__CUDACC__) || defined(DS41J_WITH_CUDA)
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace ds41j::comm {

// ============================================================================
// Direct 2x DGX Spark ConnectX-7 200GbE / 400GbE RoCEv2 Transport (and TP=1 no-op)
//
// - TP=1: zero overhead, zero threads, zero RDMA, zero copies.
// - TP=2: direct 1-hop P2P RDMA over 1 cable (200GbE) or 2 cables (400GbE),
//         auto-discovered from ibverbs/RDMA devices.
//         * One-shot low-latency path (<= 1 MiB): ~10.9 us @ 10 KiB, ~17 us @ 60 KiB.
//         * Dual-rail striped bulk path (> 1 MiB): 50/50 split across 2 cables when
//           available (~40+ GB/s bidirectional on prefill chunks).
//         * Fixed rank-0 + rank-1 FP32 reduction order -> 0-ULP rank invariance!
//         * Host-proxy RDMA doorbell (NO GPU-polling RoCE inside CUDA graphs -> zero
//           GB10 hard-reset risk).
// ============================================================================

inline constexpr int    kMaxRails        = 2;
inline constexpr int    kCommSlots       = 2;    // double-buffered ping-pong slots
inline constexpr size_t kDefaultBufBytes = 64ULL * 1024ULL * 1024ULL; // 64 MiB per slot

struct CommConfig {
    int rank = 0;
    int world_size = 1;                  // 1 or 2
    std::string peer_ip;                 // Peer IP for TCP bootstrap (e.g. 10.10.4.2 or 10.10.100.4)
    int tcp_port = 29620;
    std::vector<std::string> ib_devs;    // Up to 2 RoCE HCAs (e.g. {"rocep1s0f0", "roceP2p1s0f0"})
    int gid_index = -1;                  // -1 = auto-select RoCEv2 IPv4 GID
    int traffic_class = 0;
    size_t max_buf_bytes = kDefaultBufBytes;
};

struct CommStats {
    uint64_t allreduce_calls = 0;
    uint64_t allreduce_bytes = 0;
    uint64_t allgather_calls = 0;
    uint64_t allgather_bytes = 0;
    int      active_rails    = 0;
    bool     roce_active     = false;
};

class DirectComm {
public:
    DirectComm() = default;
    ~DirectComm();
    DirectComm(const DirectComm&) = delete;
    DirectComm& operator=(const DirectComm&) = delete;

    bool init(const CommConfig& cfg, std::string* err = nullptr);
    void destroy();

    int rank() const noexcept { return rank_; }
    int world_size() const noexcept { return world_size_; }
    int active_rails() const noexcept { return num_rails_; }
    bool is_distributed() const noexcept { return world_size_ > 1; }

    // Synchronous TCP control-plane exchange (rank-invariant batch plan broadcast, small metadata)
    bool tcp_send_all(const void* buf, size_t nbytes);
    bool tcp_recv_all(void* buf, size_t nbytes);
    bool tcp_barrier();
    // Broadcast from rank 0 to rank 1 over TCP control plane
    bool bcast_ctrl(void* buf, size_t nbytes);
    // Exchange equal-sized small buffers between rank 0 and rank 1
    bool exchange_small(const void* send_buf, void* recv_buf, size_t nbytes);

    // Raw RDMA P2P exchange of `nbytes` from pinned staging slot `s` -> peer recv slot `s`
    // Splits across 2 rails automatically when num_rails_ == 2 && nbytes >= 65536!
    bool rdma_exchange_pinned(int slot, size_t nbytes);

    // Pinned host-visible unified memory staging pointers (accessible directly by GB10 GPU!)
    void* send_buf(int slot) const noexcept { return h_send_[slot]; }
    void* recv_buf(int slot) const noexcept { return h_recv_[slot]; }
    size_t slot_capacity() const noexcept { return buf_bytes_; }

    CommStats stats() const noexcept { return stats_; }

#if defined(__CUDACC__) || defined(DS41J_WITH_CUDA)
    // Exact rank-ordered (rank0 + rank1 in FP32) BF16 AllReduce in-place on GPU buffer.
    // On TP=1, returns immediately with zero work.
    void allreduce_bf16_inplace(__nv_bfloat16* d_buf, size_t count, cudaStream_t stream);

    // Exact rank-ordered FP32 AllReduce in-place on GPU buffer.
    void allreduce_f32_inplace(float* d_buf, size_t count, cudaStream_t stream);

    // Exact BF16 AllGather: each rank supplies `count_per_rank` BF16 elems -> `d_out [2 * count_per_rank]`.
    void allgather_bf16(const __nv_bfloat16* d_in, __nv_bfloat16* d_out, size_t count_per_rank, cudaStream_t stream);

    // Fused AllReduce (BF16 partial) + FP32 scale/residual add if needed
    void allreduce_f32_to_bf16(const float* d_in, __nv_bfloat16* d_out, size_t count, cudaStream_t stream);

    // Fast P2P broadcast of GPU BF16 buffer from rank 0 -> rank 1 (e.g. Engram or Vision embeddings)
    void bcast_bf16_from_r0(__nv_bfloat16* d_buf, size_t count, cudaStream_t stream);
#endif

private:
    struct Impl;
    Impl* impl_ = nullptr;
    int rank_ = 0;
    int world_size_ = 1;
    int num_rails_ = 0;
    int next_slot_ = 0;
    size_t buf_bytes_ = 0;
    void* h_send_[kCommSlots]{};
    void* h_recv_[kCommSlots]{};
    CommStats stats_{};
};

// Auto-detect active ConnectX-7 RoCE devices on this DGX Spark (up to 2 rails facing peer)
std::vector<std::string> detect_local_roce_devs();

} // namespace ds41j::comm
