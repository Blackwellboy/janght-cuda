// The picks of the sparse attention: the best groups by score, the oldest of equal ones, always in the same order.
//   python3 tests/run_on_cpu.py tests/test_indexer_order.cpp
#include "kernels/hy41_mla_index.cu"
using namespace hy41;

int main() {
    int bad = 0;
    uint32_t seed = 1;
    struct Case { int older, values; };          // older groups, different scores among them
    for (Case c : {Case{500, 1 << 20}, {512, 1 << 20}, {513, 3}, {3000, 1 << 20}, {3000, 40}, {3000, 1}, {40000, 700}}) {
        constexpr int M = 3, K = 511;
        const int prev = c.older * 4, total = c.older + 1;
        std::vector<float> scores(static_cast<size_t>(M) * total);
        for (float& s : scores) { seed = seed * 1664525u + 1013904223u; s = (static_cast<int>((seed >> 8) % c.values) - c.values / 2) * 0.01f; }
        std::vector<int32_t> want(M * 2048, -1);
        for (int m = 0; m < M; ++m) {
            const float* sr = &scores[static_cast<size_t>(m) * total];
            std::vector<int> g(c.older);
            for (int i = 0; i < c.older; ++i) g[i] = i;
            std::stable_sort(g.begin(), g.end(), [&](int a, int b) { return sr[a] > sr[b]; });
            g.resize(std::min(c.older, K));
            std::sort(g.begin(), g.end());
            for (size_t i = 0; i < g.size() * 4; ++i) want[m * 2048 + i] = g[i / 4] * 4 + i % 4;
            for (int r = 0; r <= m; ++r) want[m * 2048 + K * 4 + r] = prev + r;
        }
        for (int mode = 0; mode < 3; ++mode) {
            cpu::reversed = mode == 1; cpu::eager = mode == 2;
            std::vector<int32_t> ids(M * 2048, -7);
            cpu_launch(M, 256, [&] { kernels::k_indexer_topk_expand(scores.data(), ids.data(), M, prev, total, K); });
            const bool ok = ids == want;
            std::printf("%s: %d older groups, up to %d different scores, %s\n", ok ? "ok" : "WRONG", c.older, c.values,
                        mode == 0 ? "first thread first" : mode == 1 ? "last thread first" : "one thread ahead");
            bad += !ok;
        }
    }
    return bad != 0;
}
