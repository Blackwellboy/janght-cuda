#pragma once

#include "ds41j_config.h"
#include "ds41j_pack.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace ds41j::engram {

// ============================================================================
// SSD-Resident Engram Provider (203 GB stays on NVMe — NEVER loaded into RAM!)
//
// Features:
//  - Probes STATX_DIOALIGN (512 B sector alignment on Samsung NVMe -> 6.16x less I/O
//    amplification than 4096 B DIO for 256B weight + 8B scale random reads!).
//  - 8-worker parallel raw Linux io_uring (IORING_OP_READ_FIXED, zero liburing dep!)
//    overlapping weight + scale reads directly into registered pinned staging buffers.
//  - Configurable bounded LRU RAM hot cache (e.g. 2-4 GiB) -> high hit rate on
//    multi-turn agentic code/prose without risking OOM.
//  - 25 ms background NVMe APST keepalive preventing Samsung SSD power-state spikes.
//  - Asynchronous prefetch handle so L1 Engram overlaps with Embed+L0 and L14 Engram
//    overlaps with L2..L13 (0.000 ms host wait on decode & L14 prefill!).
// ============================================================================

inline constexpr size_t kEngramPackedTokBytes = static_cast<size_t>(kEngramInDim) + static_cast<size_t>(kEngramInDim / 32); // 6144B FP8 + 192B UE8M0 = 6336B (16B-aligned!)

struct EngramConfig {
    std::string engram_dir;                 // Directory containing model-00047 & model-00048 safetensors
    size_t      ram_cache_bytes = 0;        // 0 = auto-size from MemAvailable (up to 32 GiB on 128 GiB host, 2 GiB on UMA)
    int         num_workers     = 16;       // Up to 16 parallel io_uring workers (clamped by CPU cores)
    int         apst_keepalive_ms = 25;     // 25 ms APST keepalive
    bool        use_o_direct    = true;
    int         resident_scales = -1;       // -1 = auto (>=30 GiB MemAvailable), 0 = off, 1 = force on (~6.14 GiB RAM)
};

struct EngramStats {
    uint64_t total_row_lookups = 0;
    uint64_t cache_hits        = 0;
    uint64_t ssd_reads         = 0;
    uint64_t ssd_bytes_read    = 0;
    uint32_t dio_align_bytes   = 512;
    bool     io_uring_active   = false;
    int      workers           = 0;
    int      io_uring_workers  = 0;         // workers with their own ring; the rest read one row at a time with pread
    int      io_uring_errno    = 0;         // why the first missing ring could not be opened
    bool     resident_scales   = false;
    size_t   cache_budget_mib  = 0;
};

class EngramStore {
public:
    EngramStore() = default;
    ~EngramStore();
    EngramStore(const EngramStore&) = delete;
    EngramStore& operator=(const EngramStore&) = delete;

    bool init(const EngramHashMeta& meta, const EngramConfig& cfg, std::string* err = nullptr);
    void destroy();

    bool available() const noexcept { return available_; }
    EngramStats stats() const noexcept;
    bool read_failed() const noexcept;

    // Exact 1214 N-gram hash computation (0-ULP identical to golden_teacher_1214.py).
    // Given full token history prefix (at least last 3 tokens before `start_pos`) + new `tokens[0..n-1]`,
    // writes `out_rows[2][n * 24]` (layer 0 = L1, layer 1 = L14).
    // If `sibling_prefix_pos >= 0`, all tokens at positions >= sibling_prefix_pos hash against
    // `[tok, hist[P-1], hist[P-2], hist[P-3]]` (for sibling draft trees).
    void hash_span(
        const int32_t* prev3_raw,           // up to 3 preceding raw token IDs (pad with kEngramPadTokenId)
        const int32_t* tokens,
        int n_tokens,
        int64_t* out_rows_l1,               // [n_tokens * 24]
        int64_t* out_rows_l14,              // [n_tokens * 24]
        int sibling_local_start = -1        // -1 = sequential; >=0 = sibling mode from this index
    ) const;

    // Synchronous gather + FP8/UE8M0 -> BF16 dequant into caller-provided `[n_tokens, 6144]` uint16_t (BF16) buffer.
    // `layer_slot`: 0 for L1, 1 for L14.
    bool fetch_bf16(
        int layer_slot,
        const int64_t* row_ids,             // [n_tokens * 24]
        int n_tokens,
        uint16_t* out_bf16                  // [n_tokens * 6144] (24 * 256)
    );

    // Wave 5A-1: Zero-CPU-dequant raw FP8+UE8M0 gather into caller-provided `[n_tokens, 6336]` packed bytes
    // (per token: [0..6143] = 24x256B FP8 E4M3, [6144..6335] = 24x8B UE8M0 scales). 1.94x smaller H2D & P2P!
    bool fetch_packed_fp8(
        int layer_slot,
        const int64_t* row_ids,             // [n_tokens * 24]
        int n_tokens,
        uint8_t* out_packed                 // [n_tokens * kEngramPackedTokBytes]
    );

    // Asynchronous prefetch: kicks off background fetch on worker pool; wait_prefetch() joins it.
    void begin_prefetch(
        int layer_slot,
        const int64_t* row_ids,
        int n_tokens,
        uint16_t* out_bf16
    );
    void begin_prefetch_packed_fp8(
        int layer_slot,
        const int64_t* row_ids,
        int n_tokens,
        uint8_t* out_packed
    );
    bool is_prefetch_done(int layer_slot) const noexcept;
    bool wait_prefetch(int layer_slot);

private:
    struct Impl;
    Impl* impl_ = nullptr;
    bool available_ = false;
};

} // namespace ds41j::engram
