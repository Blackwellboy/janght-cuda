#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#if defined(__CUDACC__) || defined(MUSE_WITH_CUDA)
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace muse::comm {

// ============================================================================
// Direct 1x / 2x DGX Spark ConnectX-7 400GbE RoCEv2 Transport
//
// Features:
//  - TP=1: zero overhead, zero background threads
//  - TP=2 (2x DGX Spark):
//      * Dual-rail 200GbE/400GbE ConnectX-7 RoCEv2 (stripes >= 16 KiB across both rails)
//      * GPU-Direct Host-Proxy RoCE Ring (`CommRingCtrl` on 2 disjoint 128B cache lines)
//        -> 100% CUDA-Graph safe for AR decode, DFlash2 draft, AND DFlash2 verify!
//      * RDMA Decode-Step Control Mailbox (64 x 256B ring + sequence watermark ordering
//        with TCP fallback, zero TCP syscall jitter on decode/verify steps!)
//      * Fused RoCE AllReduce + Muse-Glimmer Dual-Eps Sandwich Residual Norm + Next Norm
//        (+ optional INT8 / H32 pre-quant!) overlapping exchange with hidden-state reads!
// ============================================================================

inline constexpr int    kRoceSlots        = 4;
inline constexpr int    kSmallSlots       = 2;
inline constexpr size_t kDefaultBufBytes  = 64ULL * 1024ULL * 1024ULL; // 64 MiB/slot (fits M=4096 x 6656 BF16 = 54.5 MiB!)

struct alignas(128) CommRingCtrl {
    uint64_t dev_seq;
    volatile uint64_t gpu_ready_seq;
    volatile uint32_t gpu_slot;
    volatile uint32_t gpu_nbytes;
    uint8_t  pad0[104];
    volatile uint64_t cpu_done_seq;
    volatile uint32_t fault;
    uint8_t  pad1[116];
};
static_assert(sizeof(CommRingCtrl) == 256, "CommRingCtrl must occupy 2 disjoint 128B cache lines");

struct CommConfig {
    int rank = 0;
    int world_size = 1;                 // 1 or 2
    std::string peer_ip;                // peer RoCE/LAN IP for TCP bootstrap
    int tcp_port = 29720;
    std::vector<std::string> ib_devs;   // up to 2 RoCE HCAs (auto-detected if empty)
    int gid_index = -1;                 // -1 = auto-select RoCEv2 IPv4 GID
    size_t max_buf_bytes = kDefaultBufBytes;
};

struct CommStats {
    uint64_t allreduce_calls = 0;
    uint64_t allreduce_bytes = 0;
    int      active_rails    = 0;
    bool     roce_active     = false;
    bool     ctrl_rdma       = false;
};

class DirectComm {
public:
    DirectComm() = default;
    ~DirectComm();
    DirectComm(const DirectComm&) = delete;
    DirectComm& operator=(const DirectComm&) = delete;

    bool init(const CommConfig& cfg, std::string* err = nullptr);
    void destroy();

    int  rank() const noexcept { return rank_; }
    int  world_size() const noexcept { return world_size_; }
    bool is_distributed() const noexcept { return world_size_ > 1; }
    bool ring_active() const noexcept { return ring_active_; }
    bool ring_bulk_ok() const noexcept;
    void expect_close();

    // Control plane (RDMA mailbox for decode steps + TCP fallback with exact sequence watermark)
    bool tcp_barrier();
    bool bcast_ctrl(void* buf, size_t nbytes);
    bool send_step(uint32_t op);
    bool recv_op(uint32_t* op);
    bool bcast_step(void* buf, size_t nbytes);
    bool exchange_small(const void* send_buf, void* recv_buf, size_t nbytes);

    bool ring_wait_idle();
    int  next_slot() const noexcept { return next_slot_ & 1; }
    void set_next_slot(int s) noexcept { next_slot_ = s & 1; }
    void advance_slot(uint64_t n_ops) noexcept { next_slot_ = (next_slot_ ^ static_cast<int>(n_ops & 1ULL)) & 1; }
    void reset_capture_ring_ops() noexcept { capture_ring_ops_ = 0; }
    uint64_t take_capture_ring_ops() noexcept { uint64_t v = capture_ring_ops_; capture_ring_ops_ = 0; return v; }
    void ring_note_submitted(uint64_t n_ops) noexcept { ring_expected_seq_ += n_ops; }

    CommStats stats() const noexcept { return stats_; }

#if defined(__CUDACC__) || defined(MUSE_WITH_CUDA)
    // Exact rank-ordered (r0 + r1 in FP32) BF16 AllReduce in-place on GPU buffer (CUDA-Graph safe!).
    void allreduce_bf16_inplace(__nv_bfloat16* d_buf, size_t count, cudaStream_t stream);

    // CUDA-Graph-safe raw byte exchange via GPU-Direct RoCE Ring (nbytes % 16 == 0, <= 1 MiB)
    void ring_exchange_raw(const void* d_local, void* d_peer, size_t nbytes, cudaStream_t stream);

    // Zero-copy send buffer pointer for the next RoCE op (lets FP8 rescale write directly into d_send_[slot]!)
    __nv_bfloat16* ring_send_bf16(size_t nbytes) const noexcept {
        return (ring_bulk_ok() && nbytes <= buf_bytes_) ? static_cast<__nv_bfloat16*>(d_send_[next_slot_ & 1]) : nullptr;
    }

    // Fused 2x Spark RoCE AllReduce + Dual-Eps Sandwich Residual Norm -> Direct Row-FP8 (+ inline H32)!
    // If `d_o_local == d_send_[slot]`, skips the 54 MB copy completely!
    bool allreduce_sandwich_norm_to_fp8(
        const __nv_bfloat16* d_o_local,
        __nv_bfloat16*       d_x,
        const __nv_bfloat16* d_post_norm_w,
        const __nv_bfloat16* d_next_norm_w,
        __nv_bfloat16*       d_next_bf16,   // used when write_fp8 == false
        void*                d_out_x_fp8,   // __nv_fp8_e4m3* [M_pad, hidden]
        float*               d_out_sx,      // [M_pad]
        int M, int M_pad, int hidden,
        float post_eps, float next_eps,
        bool next_h32, bool write_fp8,
        cudaStream_t stream);

    // Fused 2x Spark RoCE AllReduce + Dual-Eps Sandwich Residual Norm + Next RMSNorm
    // (and optional fused INT8 g64/g32 quant OR H32 Hadamard rotation!).
    // Overlaps the RoCE exchange with reading `d_x` and norm weights; 100% CUDA-Graph safe!
    void allreduce_sandwich_norm_bf16(
        const __nv_bfloat16* d_o_local,     // [M, hidden] local partial output
        __nv_bfloat16*       d_x,           // [M, hidden] residual stream (updated in-place!)
        const __nv_bfloat16* d_post_norm_w, // [hidden] post-attn or post-ff norm weight (1+w already folded)
        const __nv_bfloat16* d_next_norm_w, // [hidden] next norm weight (nullable if no next norm)
        __nv_bfloat16*       d_next_out,    // [M, hidden] normalized output (nullable if d_next_norm_w == nullptr)
        int                  M,
        int                  hidden,
        float                post_eps,
        float                next_eps,
        cudaStream_t         stream,
        int8_t*              d_next_q8    = nullptr, // optional fused INT8 quant [M, hidden]
        float*               d_next_dx    = nullptr, // optional [M, hidden/q8_gs]
        float*               d_next_sx    = nullptr, // optional [M, hidden/q8_gs]
        int                  q8_gs        = 64,
        bool                 next_h32     = false);  // if true, fuse H32 Hadamard on d_next_out
#endif

private:
    struct Impl;
    Impl* impl_ = nullptr;
    int rank_ = 0;
    int world_size_ = 1;
    int num_rails_ = 0;
    int next_slot_ = 0;
    int small_slot_ = 0;

    bool mbox_on() const;
    bool mbox_send(const void* buf, size_t nbytes);
    bool mbox_take(void* buf, size_t nbytes);
    uint64_t mbox_seq_  = 1;
    uint64_t ctrl_tcp_  = 0;
    bool     ctrl_rdma_ = false;
    bool     wm_pending_= false;
    uint64_t wm_        = 0;

    size_t buf_bytes_ = 0;
    void*  h_send_[kRoceSlots]{};
    void*  h_recv_[kRoceSlots]{};
    void*  d_send_[kRoceSlots]{};
    void*  d_recv_[kRoceSlots]{};
    void*  h_small_send_[kSmallSlots]{};
    void*  h_small_recv_[kSmallSlots]{};
    void*  h_ring_ctrl_ = nullptr;
    void*  d_ring_ctrl_ = nullptr;
    bool   ring_active_ = false;
    uint64_t ring_expected_seq_ = 0;
    uint64_t capture_ring_ops_  = 0;
    CommStats stats_{};
};

std::vector<std::string> detect_local_roce_devs();

} // namespace muse::comm
