// CPU test: when cuBLASLt declines grouped wo_a, the 16-row fallback must read the fused attention output as the MXFP8
// it is (G x [M, 4096] FP8 + G x [m_pad, 128] swizzled scales), not as BF16.
// The producer below copies the indexing of the csa2 attention epilogue (out_fp8_swz128x4) on its own; the consumer is the
// repack the fallback runs (woa_prequant_copy16). Every byte must land where the linear quantizer would have put it.
//   g++ -std=c++17 -Iinclude tests/test_woa_fallback_layout.cpp -o /tmp/t && /tmp/t
#include "ds41j_mxfp8_layout.h"

#include <cstdio>
#include <vector>

using namespace ds41j::kernels;

static size_t swz_attn(int r, int kb, int k_blk_pad) {   // as swz128x4_offset_attn in ds41j_attn_csa2.cu
    const size_t bm = static_cast<size_t>(r >> 7), bk = static_cast<size_t>(kb >> 2), kb4 = static_cast<size_t>(k_blk_pad >> 2);
    return (bm * kb4 + bk) * 512ULL + static_cast<size_t>(r & 31) * 16ULL + static_cast<size_t>((r >> 5) & 3) * 4ULL + static_cast<size_t>(kb & 3);
}
static uint8_t val(int r, int col) { return static_cast<uint8_t>((r * 131 + col * 7 + (col >> 9)) & 0xff); }
static uint8_t scl(int r, int kb) { return static_cast<uint8_t>(100 + ((r * 5 + kb * 3) % 50)); }

int main() {
    int fails = 0, cases = 0;
    for (int G : {1, 2, 4}) {
        for (int M : {1, 15, 16, 17, 130, 300}) {
            const int K = G * 4096, m_pad = (M + 127) & ~127, kHeadDim = 512;
            std::vector<uint8_t> buf(static_cast<size_t>(G) * M * 4096 + static_cast<size_t>(G) * m_pad * 128, 0);
            uint8_t* out_fp8 = buf.data();
            uint8_t* out_sc = buf.data() + static_cast<size_t>(G) * M * 4096;
            // Producer: the epilogue's writes for every row m, head h_abs, dim d.
            for (int m = 0; m < M; ++m)
                for (int h_abs = 0; h_abs < G * 8; ++h_abs)
                    for (int d = 0; d < kHeadDim; ++d) {
                        const int grp = h_abs >> 3, hl = h_abs & 7, col = h_abs * kHeadDim + d;
                        out_fp8[(static_cast<size_t>(grp) * M + m) * 4096ULL + hl * kHeadDim + d] = val(m, col);
                        if ((d & 31) == 0) {
                            const int kb = hl * 16 + (d >> 5);
                            out_sc[static_cast<size_t>(grp) * m_pad * 128ULL + swz_attn(m, kb, 128)] = scl(m, grp * 128 + kb);
                        }
                    }
            // Consumer: the fallback walks the rows 16 at a time.
            const WoaPrequant lay{M, m_pad};
            for (int off = 0; off < M; off += 16) {
                const int cur = M - off < 16 ? M - off : 16;
                std::vector<uint8_t> fp8(static_cast<size_t>(cur) * K, 0xEE), sc(static_cast<size_t>(cur) * (K / 32), 0xEE);
                for (int r = 0; r < cur; ++r)
                    for (int c = 0; c < K; c += 16) woa_prequant_copy16(out_fp8, out_sc, lay, fp8.data(), sc.data(), off, r, c, K);
                size_t bad = 0;
                for (int r = 0; r < cur; ++r) {
                    for (int col = 0; col < K; ++col) bad += fp8[static_cast<size_t>(r) * K + col] != val(off + r, col);
                    for (int kb = 0; kb < K / 32; ++kb) bad += sc[static_cast<size_t>(r) * (K / 32) + kb] != scl(off + r, kb);
                }
                ++cases;
                if (bad) { ++fails; std::printf("FAIL G=%d M=%d off=%d: %zu wrong bytes\n", G, M, off, bad); }
            }
        }
    }
    std::printf("%s: %d row blocks, %d failed\n", fails ? "WOA FALLBACK LAYOUT FAIL" : "WOA FALLBACK LAYOUT PASS", cases, fails);
    return fails ? 1 : 0;
}
