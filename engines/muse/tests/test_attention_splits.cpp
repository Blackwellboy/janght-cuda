// Run with python3 tests/test_attention_splits.py
#include "../../hy41/tests/cuda_on_cpu.h"
#include <random>
using u32 = uint32_t;
using i64 = int64_t;
using bf = __nv_bfloat16;
#define __float2bfloat16 __float2bfloat16_rn
#define blockDim dim3(cpu::n_threads, 1, 1)

// ldmatrix.x4: each group of eight lanes supplies eight row addresses.
template<bool Transpose>
static void load_matrix(u32 (&r)[4], const void* ptr) {
    static const bf* rows[1024];
    int me = cpu::now, lane = me % 32;
    rows[me] = static_cast<const bf*>(ptr);
    cpu::warp_meet();
    for (int i = 0; i < 4; ++i) {
        auto a = rows + me - lane + i * 8;
        auto value = [&](int j) {
            int x = lane / 4, y = (lane % 4) * 2 + j;
            return unsigned(Transpose ? a[y][x].v : a[x][y].v);
        };
        r[i] = value(0) | (value(1) << 16);
    }
    cpu::warp_meet();
}
#define tc_ldmatrix_x4 load_matrix<false>
#define tc_ldmatrix_x4_trans load_matrix<true>
static void tc_mma_bf16(float (&d)[4], const u32 (&a)[4], u32 x, u32 y) {
    cpu_mma_bf16_m16n8k16(d[0], d[1], d[2], d[3], a[0], a[1], a[2], a[3], x, y);
}
#include "attention.inc"

int main() {
    setbuf(stdout, nullptr);
    constexpr int cap = 8448;
    std::mt19937 gen(17);
    std::vector<bf> k(cap * 128), v(k.size()), q(96 * 16 * 128), gate(q.size());
    for (auto a : {&q, &k, &v, &gate})
        for (auto& x : *a) x = __float2bfloat16_rn((int(gen() % 4097) - 2048) / 1024.f);
    int bad = 0;
    for (int heads : {16, 8}) {
        int width = heads * 128;
        auto run = [&](int start_pos, int M, int window, bool graph, int offset, bool fork) {
            #include "graph.inc"
            std::vector<float> scratch(std::min(M, 32) * heads * 32 * 130, NAN);
            std::vector<bf> out(M * width, bf{0x7fff});
            int pos[96];
            uint32_t mask[96] = {};
            for (int i = 0; i < M; ++i) pos[i] = start_pos + i;
            if (fork) pos[M - 1] = start_pos + 2;
            gated_gqa_attention(q.data() + offset * width, k.data(), v.data(), gate.data() + offset * width,
                out.data(), scratch.data(), M, heads, 1, 128, cap, start_pos, window, window != 0, true,
                1.f / sqrtf(128.f), nullptr, fork ? mask : nullptr, -1, graph ? &start_pos : nullptr,
                graph ? captured : eager, fork ? pos : nullptr);
            return out;
        };
        auto check = [&](int prefix, int n, int window, bool graph, bool fork) {
            auto batch = run(prefix, n, window, graph, 0, fork);
            int wrong = 0;
            for (int i = 0; i < n; ++i) {
                // The alternative word occupies the last physical slot but replaces word 2.
                if (fork && i == n - 1) {
                    for (auto a : {&k, &v})
                        std::copy_n(&(*a)[(prefix + i) * 128], 128, &(*a)[(prefix + 2) * 128]);
                }
                int pos = prefix + (fork && i == n - 1 ? 2 : i);
                auto one = run(pos, 1, window, graph, i, false);
                for (int j = 0; j < width; ++j)
                    wrong += !std::isfinite(__bfloat162float(one[j])) || batch[i * width + j].v != one[j].v;
            }
            printf("GQA%d prefix=%d M=%d window=%d graph=%d fork=%d differing BF16 values=%d\n",
                   heads, prefix, n, window, graph, fork, wrong);
            bad += wrong;
        };
        // Read the last 67 rows of a long chat with or without another 29 rows.
        for (int window : {0, 2048}) {
            auto whole = run(2072, 96, window, false, 0, false);
            auto suffix = run(2101, 67, window, false, 29, false);
            int wrong = 0;
            for (int j = 0; j < 67 * width; ++j)
                wrong += !std::isfinite(__bfloat162float(suffix[j])) || whole[29 * width + j].v != suffix[j].v;
            printf("GQA%d long window=%d differing BF16 values=%d\n", heads, window, wrong);
            bad += wrong;
        }
        check(94, 7, 0, true, false);
        check(700, 7, 2048, true, false);
        check(509, 7, 0, true, false);
        check(2046, 7, 0, true, false);
        check(2099, 7, 2048, true, true);
        check(700, 7, 0, false, false);
        check(8190, 5, 0, true, false);
        check(750, 16, 2048, true, true);
        check(101, 19, 0, false, false);
        check(2101, 7, 2048, false, false);
    }
    return bad != 0;
}
