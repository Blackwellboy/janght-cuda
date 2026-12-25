// Early rows of a long prompt have few keys: their id lists are full of -1, and the kernels skip 16 ids at a time.
// The result must not depend on which thread runs first, and must equal the one-row kernel's to BF16 accuracy.
//   python3 tests/run_on_cpu.py tests/test_mla_skip_tiles.cpp
#include "kernels/hy41_mla_index.cu"
using namespace hy41;

static uint32_t seed = 1;
static __nv_bfloat16 rnd() { seed = seed * 1664525u + 1013904223u; return __float2bfloat16_rn((static_cast<int>(seed >> 16) - 32768) / 32768.0f); }

int main() {
    constexpr int M = 17, CAP = 128, TOPK = 128;
    int bad = 0;
    for (int H : {8, 16}) {
        std::vector<uint4> kv(CAP * 64), pe(CAP * 8), q(M * H * 64), qp(M * H * 8), out(M * H * 64);      // uint4 = 8 BF16
        for (auto* v : {&kv, &pe, &q, &qp})
            for (size_t i = 0; i < v->size() * 8; ++i) reinterpret_cast<__nv_bfloat16*>(v->data())[i] = rnd();
        const auto bf = [](std::vector<uint4>& v) { return reinterpret_cast<__nv_bfloat16*>(v.data()); };
        std::vector<__nv_bfloat16> sinks(H, __float2bfloat16_rn(0.5f));
        // As k_indexer_topk_expand lays them out: the older groups, -1 for those that do not exist, the row's own group last.
        std::vector<int32_t> ids(M * TOPK, -1);
        for (int m = 0; m < M; ++m) {
            for (int i = 0; i < m / 4 * 4; ++i) ids[m * TOPK + i] = i;
            for (int r = 0; r <= m % 4; ++r) ids[m * TOPK + TOPK - 4 + r] = m / 4 * 4 + r;
        }
        std::vector<uint4> want(M * H * 64), row_q(H * 64), row_qp(H * 8), row_out(H * 64);
        std::vector<float> split(static_cast<size_t>(H) * 16 * 514);
        for (int m = 0; m < M; ++m) {                          // prefill rows lie [H, M, ...]
            for (int h = 0; h < H; ++h) { std::copy_n(&q[(h * M + m) * 64], 64, &row_q[h * 64]); std::copy_n(&qp[(h * M + m) * 8], 8, &row_qp[h * 8]); }
            kernels::launch_absorbed_flash_mla(bf(row_q), bf(row_qp), bf(kv), bf(pe), sinks.data(), &ids[m * TOPK], bf(row_out),
                                               split.data(), 1, H, m, TOPK, 0, 0, kMlaSoftmaxScale, nullptr);
            for (int h = 0; h < H; ++h) std::copy_n(&row_out[h * 64], 64, &want[(h * M + m) * 64]);
        }
        for (bool reversed : {true, false}) {
            cpu::reversed = reversed;
            std::printf("%d heads, %s thread first: ", H, reversed ? "last" : "first");
            kernels::launch_absorbed_flash_mla(bf(q), bf(qp), bf(kv), bf(pe), sinks.data(), ids.data(), bf(out),
                                               nullptr, M, H, 0, TOPK, 0, 0, kMlaSoftmaxScale, nullptr);
            float off = 0.0f;
            for (int i = 0; i < M * H * 512; ++i) off = std::max(off, std::fabs(__bfloat162float(bf(out)[i]) - __bfloat162float(bf(want)[i])));
            const bool ok = off < 0.02f;
            std::printf("%s, largest difference %.4f\n", ok ? "ok" : "WRONG", off);
            bad += !ok;
        }
        cpu::reversed = false;
    }
    return bad != 0;
}
