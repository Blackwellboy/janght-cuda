// A long read (more than 256 tokens) must give the same bits whatever order the experts finish in, and the
// same values as a short read, which adds the 16 results of a token one after another.
//   python3 tests/run_on_cpu.py tests/test_moe_order.cpp
#include "kernels/hy41_nvfp4_moe.cu"
using namespace hy41;

static uint32_t seed = 7;
static uint32_t rnd() { seed = seed * 1664525u + 1013904223u; return seed >> 8; }

// Keep the anonymous warp helpers in the two CUDA translation units distinct.
#define warp_sum jwarp_sum
#define warp_max jwarp_max
#include "kernels/hy41_jang_moe.cu"
#undef warp_sum
#undef warp_max
#include <random>

// A full set of 16 experts per live row, plus padding like the all-gather path.
// The optional wide run uses the full shard widths instead of one 64-column tile.
static int jang(ExpertQuantKind kind, int inter) {
    constexpr int M = 258, E = 16, D = kLatentDim, P = M * kTopK;
    const int live = inter == 64 ? 256 : 32;
    // Synthetic weights: random packed codes, log-normal scales, nonzero
    // affine offsets. Normalize the 16 positive route weights to kRoutedScale.
    std::mt19937 rng(1729 + int(kind));
    std::normal_distribution<float> normal;
    struct Weights { std::vector<uint32_t> w; std::vector<uint16_t> s, b; };
    auto weights = [&](int n, int k) {
        Weights a;
        a.w.resize(size_t(E)*n*exp_word_cols(kind, k));
        for (auto& word : a.w) word = rng();
        int groups = exp_group_cols(kind, k);
        a.s.resize(size_t(E)*n*(groups ? groups : 1));
        if (groups) a.b.resize(a.s.size());
        for (size_t i = 0; i < a.s.size(); i++) {
            float sigma = 0.02f * std::exp(0.28f * normal(rng));
            if (groups) {
                float scale = sigma * 4.5f / (kind == kExpAffine6G64 ? 63 : 15);
                a.s[i] = __float2bfloat16_rn(scale).v;
                a.b[i] = __float2bfloat16_rn(sigma * (-2.25f + 0.35f * normal(rng))).v;
            } else {
                __half h = sigma;
                std::memcpy(&a.s[i], &h, 2);
            }
        }
        return a;
    };
    auto gu = weights(2*inter, D), dn = weights(D, inter);
    std::vector<__nv_bfloat16> x(M*D), mid(size_t(P)*inter);
    for (auto& b : x) b = __float2bfloat16_rn(normal(rng));
    std::vector<int> ids(P, -1), counts(512), offsets(513), sorted(P), active(512), meta(4096*4);
    std::vector<float> w(P), dx(P*48), sx(P*48), out(M*D), pair(size_t(256)*16*D);
    for (int m = 0; m < live; m++) {
        float sum = 0;
        for (int k = 0; k < 16; k++) {
            ids[m*16+k] = (m + k)%E;
            sum += w[m*16+k] = std::exp(0.6f*normal(rng));
        }
        for (int k = 0; k < 16; k++) w[m*16+k] *= kRoutedScale / sum;
    }
    // The 257th row repeats the first. The last is padding. On the slow
    // full-width run also pad the middle, keeping all 16 routes per live row.
    std::copy_n(x.data(), D, x.data() + 256*D);
    std::copy_n(ids.data(), 16, ids.data() + 256*16);
    std::copy_n(w.data(), 16, w.data() + 256*16);
    std::vector<int8_t> quant(P*D);
    int na, nt, ctr;
    kernels::Nvfp4MoeScratch sc;
    sc.d_mid = mid.data(); sc.d_exp_counts = counts.data(); sc.d_exp_offsets = offsets.data();
    sc.d_sorted_pairs = sorted.data(); sc.d_active_exps = active.data(); sc.d_num_active=&na;
    sc.d_out_f32 = out.data(); sc.d_pair_out = pair.data();
    kernels::JangMoeScratch js;
    js.d_xq = quant.data(); js.d_dx = dx.data(); js.d_sx = sx.data();
    js.d_tile_meta = meta.data(); js.d_tile_cnt=&nt; js.d_tile_ctr=&ctr; js.max_tiles = meta.size()/4;
    auto run = [&](int m, bool reverse) {
        cpu::blocks_reversed = reverse;
        std::vector<__nv_bfloat16> y(m*D);
        kernels::launch_jang_latent_moe(x.data(), ids.data(), w.data(),
            kind, gu.w.data(), gu.s.data(), gu.b.data(), kind, dn.w.data(), dn.s.data(), dn.b.data(),
            y.data(), sc, js, m, inter, 10.f, nullptr);
        return y;
    };
    auto a = run(M, false);
    auto raw = out;
    // The long path stores FP32 counts of steps, then rescales in the final cast.
    std::vector<float2> steps(live);
    std::memcpy(steps.data(), mid.data(), live*sizeof(float2));
    auto b = run(M, true);
    int changed = 0, bits = 0, pad = 0, repeat = 0;
    for (int i = 0; i < M*D; i++) {
        changed += __float_as_uint(raw[i]) != __float_as_uint(out[i]);
        bits += a[i].v != b[i].v;
        if (i/D == 256) repeat += a[i].v != a[i%D].v;
        else if (i >= live*D) pad += (a[i].v & 32767) != 0;
    }
    if (changed || bits || pad || repeat) {
        std::printf("WRONG JANG kind %d K=%d: order changes %d FP32, %d BF16, padding %d, repeat %d\n",
                    int(kind), inter, changed, bits, pad, repeat);
        std::fflush(stdout);
        return 1;
    }
    auto small = run(live, false);
    // Replay the short path's individual contributions. Their rounded
    // integer sum must be exact, even when the signed result is near zero.
    double peak = 0;
    double dif = 0, norm = 0, bf = 0, err = 0;
    for (int i = 0; i < live*D; ++i) {
        float ref = 0;
        double units = 0, absolute = 0;
        auto st = steps[i/D];
        int exponent;
        if (!(st.x > 0 && st.x * st.y == 1 && std::frexp(st.x, &exponent) == 0.5f)) return 1;
        for (int k = 0; k < 16; ++k) {
            float v = pair[(i/D*16+k)*D+i%D];
            ref += v;
            double u = std::nearbyint(double(v)*st.y);
            units += u;
            absolute += std::fabs(u);
        }
        peak = std::max(peak, absolute);
        if (units != raw[i] || absolute > 16777216 ||
            __float2bfloat16_rn(ref).v != small[i].v ||
            __float2bfloat16_rn(float(units) * st.x).v != a[i].v) {
            std::printf("WRONG JANG kind %d: rounded routes at %d: %.0f vs %.0f (absolute %.0f)\n",
                        int(kind), i, units, raw[i], absolute);
            return 1;
        }
        double r = __bfloat162float(small[i]), d = __bfloat162float(a[i])-r;
        dif += d*d; norm += double(ref)*ref; bf+=(ref-r)*(ref-r);
        double e = raw[i] * st.x - ref;
        err += e*e;
    }
    double rel = std::sqrt(dif/norm), ratio = std::sqrt(err/bf);
    bool ok = norm > 0 && rel < 2e-3 && ratio < 0.25;
    std::printf("%s JANG kind %d K=%d: order changes %d FP32, %d BF16, nonzero padding %d, "
                "vs short %.3g, error/BF16 %.3g, max %.0f units\n",
                ok ? "ok" : "WRONG", int(kind), inter, changed, bits, pad, rel, ratio, peak);
    std::fflush(stdout);
    return !ok;
}

int main() {
    // Optional full-size check: HY41_TEST_KIND=4 HY41_TEST_INTER=1536
    // selects JANGH2, single rank. Kinds 1..5, widths 1536, 768 or 384.
    const char* kind = std::getenv("HY41_TEST_KIND");
    const char* width = std::getenv("HY41_TEST_INTER");
    const int which = kind ? std::atoi(kind) : 0, inter = width ? std::atoi(width) : 64;
    if (kind && (which < 1 || which > 5)) return 2;
    if (inter != 64 && inter != 384 && inter != 768 && inter != 1536) return 2;
    int jang_bad = 0;
    for (auto k : {kExpAffine4G64, kExpAffine4G32, kExpAffine6G64, kExpJangh2, kExpJangh3})
        if (!which || which == int(k)) jang_bad += jang(k, inter);
    if (which) return jang_bad != 0;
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
    return (bad + jang_bad) != 0;
}
