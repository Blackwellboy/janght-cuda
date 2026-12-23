#pragma once
// MXFP8 activation layouts shared by kernels and host tests (PR #42, credit @Blackwellboy).
//   128x4 swizzled UE8M0 scales: what cuBLASLt's block-scaled MXFP8 GEMM reads.
//   Linear scales [M, K/32]: what the 16-row MMA fallbacks read.
#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define DS41J_HD __device__ __host__ __forceinline__
#else
#define DS41J_HD inline
#endif

namespace ds41j::kernels {

// Byte offset of the scale of row r, 32-column block kb, in a 128x4 swizzled scale matrix with k_blk_pad blocks per row.
DS41J_HD size_t swz128x4_offset(int r, int kb, int k_blk_pad) {
    const size_t bm = static_cast<size_t>(r >> 7);
    const size_t bk = static_cast<size_t>(kb >> 2);
    const size_t kb4 = static_cast<size_t>(k_blk_pad >> 2);
    return (bm * kb4 + bk) * 512ULL +
           static_cast<size_t>(r & 31) * 16ULL +
           static_cast<size_t>((r >> 5) & 3) * 4ULL +
           static_cast<size_t>(kb & 3);
}

// Fused attention output for wo_a (csa2 epilogue, out_fp8_swz128x4): G groups of [M, 4096] FP8, then G groups of
// [m_pad, 128] swizzled scales. Where row `row`, column `col` (0 <= col < G*4096) of the concatenated [M, G*4096]
// activation lives, for its FP8 byte and for its block scale.
struct WoaPrequant {
    int M, m_pad;
    DS41J_HD size_t fp8_at(int row, int col) const {
        return static_cast<size_t>(col >> 12) * static_cast<size_t>(M) * 4096ULL + static_cast<size_t>(row) * 4096ULL +
               static_cast<size_t>(col & 4095);
    }
    DS41J_HD size_t scale_at(int row, int kb) const {   // kb = col / 32, 0 <= kb < G*128
        return static_cast<size_t>(kb >> 7) * static_cast<size_t>(m_pad) * 128ULL + swz128x4_offset(row, kb & 127, 128);
    }
};

// One step of the repack into the fallback's linear layout: 16 FP8 bytes of row r (local, 0 <= r < cur), from column c
// (a multiple of 16), plus the block scale when c starts a 32-column block. out_fp8 [cur, K], out_sc_lin [cur, K/32].
DS41J_HD void woa_prequant_copy16(const uint8_t* pre_fp8, const uint8_t* pre_sc, const WoaPrequant& lay,
                                  uint8_t* out_fp8, uint8_t* out_sc_lin, int off, int r, int c, int K) {
    const uint8_t* src = pre_fp8 + lay.fp8_at(off + r, c);
    uint8_t* dst = out_fp8 + static_cast<size_t>(r) * K + c;
    for (int i = 0; i < 16; ++i) dst[i] = src[i];
    if ((c & 31) == 0) out_sc_lin[static_cast<size_t>(r) * (K >> 5) + (c >> 5)] = pre_sc[lay.scale_at(off + r, c >> 5)];
}

} // namespace ds41j::kernels
