// A long read (more than 256 tokens) must give the same bits whatever order the experts finish in, and the
// same values as a short read, which adds the 16 results of a token one after another.
//   python3 tests/run_on_cpu.py tests/test_moe_order.cpp
#include "kernels/hy41_nvfp4_moe.cu"
using namespace hy41;

static uint32_t seed = 7;
static uint32_t rnd() { seed = seed * 1664525u + 1013904223u; return seed >> 8; }

int main() {
    constexpr int M = 264, EXPERTS = 17;
    int bad = 0;
    for (int inter : {128, 384}) {                // the general down kernel, and the one for four Sparks
        const auto bytes = [](size_t n) { std::vector<uint4> v(n / 16 + 1); return v; };
        const auto u8 = [](std::vector<uint4>& v) { return reinterpret_cast<uint8_t*>(v.data()); };
        const auto fill = [&](std::vector<uint4>& v, bool scales) {
            for (size_t i = 0; i < v.size() * 16; ++i) u8(v)[i] = scales ? 64 + rnd() % 56 : rnd();
        };
        auto gu_w = bytes(size_t(EXPERTS) * 2 * inter * 768), gu_s = bytes(size_t(EXPERTS) * 2 * inter * 96);
        auto dn_w = bytes(size_t(EXPERTS) * 1536 * inter / 2), dn_s = bytes(size_t(EXPERTS) * 1536 * inter / 16);
        auto act = bytes(size_t(M) * 768), act_s = bytes(size_t(M) * 96);
        fill(gu_w, false); fill(gu_s, true); fill(dn_w, false); fill(dn_s, true); fill(act, false); fill(act_s, true);
        std::vector<float> gu_s2(EXPERTS, 1e-4f), dn_s2(EXPERTS), act_s2(M), w(M * 16);
        for (float& v : dn_s2) v = 1e-5f * (1 + rnd() % 900);           // experts of very different size
        for (float& v : act_s2) v = 1e-3f * (1 + rnd() % 9);
        std::vector<int32_t> ids(M * 16);
        for (int m = 0; m < M; ++m) for (int k = 0; k < 16; ++k) {
            ids[m * 16 + k] = (m * 7 + k) % EXPERTS;
            w[m * 16 + k] = (1 + rnd() % 1000) * 1e-3f;
        }
        for (int k = 0; k < 16; ++k) ids[(M - 1) * 16 + k] = -1;       // an empty row, as several Sparks pad them

        std::vector<int32_t> count(512), off(513), pairs(M * 16), active(512), n_active(1);
        auto mid = bytes(size_t(M) * 16 * inter * 2);
        std::vector<float> out_f32(M * 1536), pair_out(size_t(256) * 16 * 1536);
        kernels::Nvfp4MoeScratch sc;
        sc.d_mid = reinterpret_cast<__nv_bfloat16*>(mid.data());
        sc.d_exp_counts = count.data(); sc.d_exp_offsets = off.data(); sc.d_sorted_pairs = pairs.data();
        sc.d_active_exps = active.data(); sc.d_num_active = n_active.data();
        sc.d_act_fp4 = u8(act); sc.d_act_sf = u8(act_s); sc.d_act_row_s2 = act_s2.data();
        sc.d_out_f32 = out_f32.data(); sc.d_pair_out = pair_out.data();
        const auto run = [&](int rows, bool last_block_first) {
            cpu::blocks_reversed = last_block_first;
            std::vector<__nv_bfloat16> out(rows * 1536);
            kernels::launch_nvfp4_latent_moe_prequant(ids.data(), w.data(), u8(gu_w), u8(gu_s), gu_s2.data(), gu_s2.data(),
                u8(dn_w), u8(dn_s), dn_s2.data(), out.data(), sc, rows, inter, 10.0f, nullptr);
            return out;
        };
        const auto a = run(M, false), b = run(M, true), small = run(256, false);
        int differ = 0, empty = 0;
        for (size_t i = 0; i < a.size(); ++i) differ += a[i].v != b[i].v;
        for (int i = 0; i < 1536; ++i) empty += (a[(M - 1) * 1536 + i].v & 0x7FFF) != 0;
        double err = 0, sum = 0;
        for (size_t i = 0; i < small.size(); ++i) {
            const double x = __bfloat162float(a[i]), y = __bfloat162float(small[i]);
            err += (x - y) * (x - y); sum += y * y;
        }
        const double rel = std::sqrt(err / sum);
        const bool ok = !differ && !empty && sum > 0 && rel < 2e-3;    // two BF16 roundings differ by about 1e-3
        std::printf("%s: %d wide, %d of %zu numbers depend on the order, difference to a short read %.1e\n",
                    ok ? "ok" : "WRONG", inter, differ, a.size(), rel);
        bad += !ok;
    }
    return bad != 0;
}
