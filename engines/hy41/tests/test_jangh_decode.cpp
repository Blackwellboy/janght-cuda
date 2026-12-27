// The 2- and 3-bit JANGH kernels against plain sums over the unpacked weights: one row, and eight rows that share experts,
// which must give the same bits. Also the loader that unpacks the weights for long reads.
//   python3 tests/run_on_cpu.py tests/test_jangh_decode.cpp
#include "kernels/hy41_jang_moe.cu"
using namespace hy41;

static uint32_t seed = 7;
static uint32_t rnd() { seed = seed * 1664525u + 1013904223u; return seed >> 8; }
static uint32_t word() { return rnd() << 16 ^ rnd(); }

static uint32_t code(const uint32_t* w, int k, int bits) {
    uint32_t c = 0;
    for (int i = 0; i < bits; ++i) c |= (w[(k * bits + i) / 32] >> ((k * bits + i) % 32) & 1u) << i;
    return c;
}
static float value(uint32_t c, int bits) { return bits == 2 ? kJangh2Lut[c] : kJangh3Lut[c]; }

static void rotate(std::vector<double>& v) {
    for (size_t at = 0; at < v.size(); at += 32) {
        for (int s = 1; s < 32; s *= 2) for (int i = 0; i < 32; ++i) if (!(i & s)) {
            const double a = v[at + i], b = v[at + i + s];
            v[at + i] = a + b; v[at + i + s] = a - b;
        }
        for (int i = 0; i < 32; ++i) v[at + i] /= std::sqrt(32.0);
    }
}

static bool moe(int gu_bits, int dn_bits, int inter) {
    constexpr int M = 8, EXPERTS = 17;
    const int gu_words = kLatentDim / 32 * gu_bits, dn_words = inter / 32 * dn_bits;
    std::vector<uint32_t> gu(size_t(EXPERTS) * 2 * inter * gu_words), dn(size_t(EXPERTS) * kLatentDim * dn_words);
    for (auto& w : gu) w = word();
    for (auto& w : dn) w = word();
    std::vector<uint16_t> gu_s(EXPERTS * 2 * inter), dn_s(EXPERTS * kLatentDim);        // half floats, 0.0156 to 0.0312
    for (auto& v : gu_s) v = 0x2000 + rnd() % 1024;
    for (auto& v : dn_s) v = 0x2000 + rnd() % 1024;
    std::vector<__nv_bfloat16> x(M * kLatentDim);
    for (auto& v : x) v = __float2bfloat16_rn((rnd() % 2001 - 1000.0f) * 1e-3f);
    std::vector<int32_t> ids(M * 16);
    std::vector<float> w(M * 16);
    for (int i = 0; i < M * 16; ++i) { ids[i] = (i / 16 * 7 + i % 16) % EXPERTS; w[i] = (1 + rnd() % 1000) * 1e-3f; }

    std::vector<int32_t> count(512), off(513), pairs(M * 16), active(512), n_active(1);
    std::vector<__nv_bfloat16> mid(M * 16 * inter);
    std::vector<float4> xq(M * 16 * (kLatentDim + 16) / 4);
    std::vector<float> pair_out(M * 16 * kLatentDim);
    kernels::Nvfp4MoeScratch sc;
    sc.d_mid = mid.data(); sc.d_exp_counts = count.data(); sc.d_exp_offsets = off.data(); sc.d_sorted_pairs = pairs.data();
    sc.d_active_exps = active.data(); sc.d_num_active = n_active.data(); sc.d_pair_out = pair_out.data();
    kernels::JangMoeScratch js;
    js.d_xq = reinterpret_cast<decltype(js.d_xq)>(xq.data());
    const auto kind = [](int bits) { return bits == 2 ? kExpJangh2 : kExpJangh3; };
    const auto run = [&](int first, int rows) {
        std::vector<__nv_bfloat16> out(rows * kLatentDim);
        kernels::launch_jang_latent_moe(&x[first * kLatentDim], &ids[first * 16], &w[first * 16], kind(gu_bits), gu.data(), gu_s.data(), nullptr,
                                        kind(dn_bits), dn.data(), dn_s.data(), nullptr, out.data(), sc, js, rows, inter, 10.0f, nullptr);
        return out;
    };
    const auto all = run(0, M);
    int differ = 0;
    double err = 0, sum = 0;
    for (int m = 0; m < M; ++m) {
        const auto one = run(m, 1);
        for (int i = 0; i < kLatentDim; ++i) differ += one[i].v != all[m * kLatentDim + i].v;
        if (m > 1) continue;
        std::vector<double> xr(kLatentDim), want(kLatentDim);
        for (int i = 0; i < kLatentDim; ++i) xr[i] = __bfloat162float(x[m * kLatentDim + i]);
        rotate(xr);
        for (int k = 0; k < 16; ++k) {
            const size_t e = ids[m * 16 + k];
            std::vector<double> h(inter);
            const auto dot = [](const uint32_t* row, int bits, const std::vector<double>& v, uint16_t scale) {
                double s = 0;
                for (size_t i = 0; i < v.size(); ++i) s += value(code(row, i, bits), bits) * v[i];
                return s * __half2float({scale});
            };
            for (int j = 0; j < inter; ++j) {
                const size_t g = e * 2 * inter + j, u = g + inter;
                const double a = std::min(10.0, dot(&gu[g * gu_words], gu_bits, xr, gu_s[g]));
                const double b = std::max(-10.0, std::min(10.0, dot(&gu[u * gu_words], gu_bits, xr, gu_s[u])));
                h[j] = a / (1 + std::exp(-a)) * b;
            }
            rotate(h);
            for (int d = 0; d < kLatentDim; ++d) want[d] += w[m * 16 + k] * dot(&dn[(e * kLatentDim + d) * dn_words], dn_bits, h, dn_s[e * kLatentDim + d]);
        }
        for (int d = 0; d < kLatentDim; ++d) { const double z = __bfloat162float(one[d]) - want[d]; err += z * z; sum += want[d] * want[d]; }
    }
    const double rel = std::sqrt(err / sum);
    const bool ok = !differ && sum > 0 && rel < 4e-3;       // BF16 rounds by up to 4e-3
    std::printf("%s: gate/up %d bits, down %d, %d wide: error %.1e, %d numbers differ between one row and eight\n", ok ? "ok" : "WRONG", gu_bits, dn_bits, inter, rel, differ);
    return ok;
}

template <int BITS>
static bool tile() {
    constexpr int ROWS = 100, K = 128;                        // the second tile runs past the last row
    std::vector<uint32_t> w(ROWS * K / 32 * BITS);
    for (auto& v : w) v = word();
    int bad = 0;
    for (int col0 : {0, 64}) for (int kt : {0, 1}) {
        alignas(16) static uint8_t s_w[64][64];
        cpu_launch(1, 256, [&] {
            kernels::load_jangh_w_tile_64x64_256t<BITS>(w.data(), s_w, 0x13121110u, 0x17161514u, col0, ROWS, kt, K / 32 * BITS, threadIdx.x);
        });
        for (int r = 0; r < 64; ++r) for (int i = 0; i < 64; ++i) {
            const int row = col0 + r;
            const uint32_t want = row < ROWS ? 0x10 + code(&w[row * K / 32 * BITS], kt * 64 + i, BITS) : 0;
            bad += s_w[r][kernels::swz64(r, i >> 4) + (i & 15)] != want;
        }
    }
    std::printf("%s: %d-bit weights for long reads, %d wrong\n", bad ? "WRONG" : "ok", BITS, bad);
    return !bad;
}

int main() {
    bool ok = tile<2>() & tile<3>();
    ok = moe(3, 3, 384) & moe(2, 3, 384) & moe(3, 2, 384) & ok;
    return !ok;
}
