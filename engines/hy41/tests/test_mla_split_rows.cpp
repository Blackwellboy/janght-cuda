// A few rows (2 to 16) forwarded together must each see their whole context, also when the step passes token 512.
// Every row of an M-row launch_absorbed_flash_mla has to equal the same row launched alone.
//   python3 tests/run_on_cpu.py tests/test_mla_split_rows.cpp
#include "kernels/hy41_mla_index.cu"
using namespace hy41;

static uint32_t seed = 1;
static __nv_bfloat16 rnd() { seed = seed * 1664525u + 1013904223u; return __float2bfloat16_rn((static_cast<int>(seed >> 16) - 32768) / 32768.0f); }

int main() {
    constexpr int H = 2, CAP = 640;
    std::vector<uint4> kv(CAP * 64), pe(CAP * 8), q(16 * H * 64), qp(16 * H * 8);      // uint4 = 8 BF16
    for (auto* v : {&kv, &pe, &q, &qp})
        for (size_t i = 0; i < v->size() * 8; ++i) reinterpret_cast<__nv_bfloat16*>(v->data())[i] = rnd();
    const auto bf = [](std::vector<uint4>& v) { return reinterpret_cast<__nv_bfloat16*>(v.data()); };
    const __nv_bfloat16 sinks[H] = {__float2bfloat16_rn(0.5f), __float2bfloat16_rn(-0.25f)};
    int bad = 0;
    struct Case { int prev, M; };
    for (Case c : {Case{100, 3}, {504, 8}, {508, 8}, {511, 2}, {512, 2}})
        for (int window : {0, kSlidingWindow}) {
            std::vector<uint4> all(c.M * H * 64), one(H * 64);
            std::vector<float> split(static_cast<size_t>(c.M) * H * 16 * 514);
            auto run = [&](int first, int M, std::vector<uint4>& out) {
                kernels::launch_absorbed_flash_mla(bf(q) + first * H * 512, bf(qp) + first * H * 64, bf(kv), bf(pe), sinks, nullptr, bf(out),
                                                   split.data(), M, H, c.prev + first, 0, window, 0, kMlaSoftmaxScale, nullptr);
            };
            run(0, c.M, all);
            int wrong = 0;
            for (int m = 0; m < c.M; ++m) { run(m, 1, one); wrong += std::memcmp(one.data(), &all[m * H * 64], one.size() * 16) != 0; }
            if (wrong) { std::printf("WRONG: %d tokens before, %d rows, window %d: %d rows differ from the same row alone\n", c.prev, c.M, window, wrong); ++bad; }
        }
    std::printf(bad ? "%d WRONG\n" : "ALL RIGHT\n", bad);
    return bad != 0;
}
