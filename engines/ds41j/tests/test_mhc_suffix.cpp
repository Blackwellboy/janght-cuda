// The CPU shim emulates the GPU instructions. Check row parity only.
#include "../../hy41/tests/cuda_on_cpu.h"
#include "ds41j_config.h"
#include "ds41j_pack.h"
#include <cassert>
#include <random>

using namespace ds41j;
using std::vector;
using BF = __nv_bfloat16;
constexpr int D = kHiddenSize, H = D * kHcMult;
#define __float2bfloat16 __float2bfloat16_rn
#define mma_m16n8k16_bf16 cpu_mma_bf16_m16n8k16
static dim3 blockDim;
static void launch(dim3 grid, int threads, const std::function<void()>& fn) {
    blockDim = threads;
    cpu_launch(grid, threads, fn);
}

template<class T> static T __shfl_sync(unsigned mask, T v, int src) {
    // The upper half may already be waiting at the next full-width shuffle.
    const int i = cpu::now, id = (mask == 0xffffu ? 33 : 1) + i / 32;
    assert((mask & (1u << (i & 31))) && (mask & (1u << src)));
    static_assert(sizeof(T) == 4);
    memcpy(cpu::lanes[i], &v, 4);
    cpu::meet(id, __builtin_popcount(mask));
    T out;
    memcpy(&out, cpu::lanes[(i & ~31) + src], 4);
    cpu::meet(id, __builtin_popcount(mask));
    return out;
}
static void ldmatrix_x4(unsigned& a, unsigned& b, unsigned& c, unsigned& d, const void* p) {
    const int i = cpu::now, src = (i & ~31) + (i & 31) / 4;
    memcpy(cpu::lanes[i], p, 16);
    cpu::warp_meet();
    a = cpu::lanes[src][i % 4];
    b = cpu::lanes[src + 8][i % 4];
    c = cpu::lanes[src + 16][i % 4];
    d = cpu::lanes[src + 24][i % 4];
    cpu::warp_meet();
}
static void mhc_cp_async16_cg(void* dst, const void* src, bool valid) {
    if (valid) memcpy(dst, src, 16);
    else memset(dst, 0, 16);
}
static float ld_cg_f32(const float* p) { return *p; }
static void st_cs_u4(uint4* p, uint4 v) { *p = v; }
static uint4 ld_l2_evict_first_u4(const uint4* p) { return *p; }
// Emulate the finite, signed E4M3 conversion for the activation bytes.
static uint8_t f32_to_fp8_e4m3(float x) {
    float a = std::min(448.f, std::fabs(x));
    int e = a ? std::max(-9, std::ilogb(a) - 3) : -9;
    int n = int(std::nearbyint(std::ldexp(a, -e)));
    return (std::signbit(x) ? 128 : 0) | ((e + 9) * 8 + n);
}
static void emit_warp32_nvfp4_swz(...) { abort(); }
static int __float2int_rn(float v) { return std::nearbyint(v); }
#include "kernels.inc"

static bool exact, standalone;
namespace kernels { bool exact_batch_mode() { return exact; } }
using cudaEvent_t = int*;
#define CUDA_CHECK(call) (call)
static void cudaEventRecord(int* event, cudaStream_t) { ++*event; }
static void cudaStreamWaitEvent(cudaStream_t, int*, int) {}
struct Scratch {
    float d_rsqrt[128], mix[128*24*4];
    void ensure(int m) { assert(m <= 128); }
};
static Scratch& current_mhc_scratch() { static Scratch s; return s; }

// Only the small BF16 prefill projection is needed here.
static void launch_mhc_fn_and_sinkhorn(Scratch& s, const BF* h, const HcWeights& hc,
                                       float* pre, float* post, float* comb, int m, cudaStream_t) {
    standalone = true;
    launch(dim3((m+15)/16,4),64,[&] {
        k_mhc_fn_gemm_pf_tc_sk4<16,true>(h,nullptr,static_cast<const BF*>(hc.fn_bf16),s.mix,m);
    });
    launch((m+7)/8,256,[&] {
        k_mhc_sinkhorn_warp(s.mix,s.d_rsqrt,hc.scale,hc.base,pre,post,comb,m,4);
    });
}
#include "dispatch.inc"

int main() {
    setenv("DS41J_PF_FUSED_MHC", "1", 1);
    constexpr int N = 63, K = D/32;
    vector<BF> h(N*H), w(24*H), norm(D);
    vector<float> prev(N*4);
    std::mt19937 gen(138);
    std::normal_distribution<float> normal;
    for (auto& v : h) v = __float2bfloat16(normal(gen));
    for (auto& v : w) v = __float2bfloat16(normal(gen)/sqrtf(float(H)));
    for (auto& v : norm) v = __float2bfloat16(1 + 0.1f*normal(gen));
    for (auto& v : prev) v = 1 / (1 + expf(-normal(gen)));
    // One row on a BF16 rounding boundary. Only its first stream contributes.
    BF* row = h.data() + (N-7)*H;
    std::fill_n(row, H, BF{});
    std::fill_n(prev.data() + (N-7)*4, 4, 0.0f);
    prev[(N-7)*4] = 1;
    row[0] = __float2bfloat16(1);
    row[1] = __float2bfloat16(0x1.acp-2f);
    for (int i = 2; i < 8; ++i) row[i] = __float2bfloat16(0x1.96p-12f);
    norm[0] = __float2bfloat16(0x1.9cp+0f);
    float scale[3] = {1,1,1}, base[24] = {};
    HcWeights hc{};
    hc.fn_bf16 = w.data();
    hc.scale = scale;
    hc.base = base;

    struct Output {
        vector<BF> x;
        vector<float> pre, post, comb;
        vector<uint8_t> fp, sc;
        Output(int m) : x(m*D), pre(m*4), post(m*4), comb(m*16), fp(m*D), sc(128*K,255) {}
    };
    auto read = [&](int m, bool bf = true) {
        int go = 0, done = 0;
        standalone = false;
        Output y(m);
        mhc_pre_and_norm(h.data()+(N-m)*H, prev.data()+(N-m)*4, hc, norm.data(),
                         y.pre.data(), y.post.data(), y.comb.data(), bf ? y.x.data() : nullptr, m,
                         nullptr, y.fp.data(), y.sc.data(), &go, &go, &done,
                         nullptr, nullptr, nullptr, true, false);
        assert(done == 1 && go == int(standalone));
        for (int i = m; i < 128; ++i) for (int j = 0; j < K; ++j)
            assert(y.sc[swz128x4_offset_mhc(i,j,K)] == 127);
        return y;
    };
    auto fresh = read(N);
    assert(!standalone);
    for (int m : {7,1,2,3,4,5,6,8,9,10,11,12,13,14,15,16}) {
        auto tail = read(m);
        auto same = [](const auto& a, const auto& b) {
            return !memcmp(a.data()+a.size()-b.size(), b.data(), b.size()*sizeof(b[0]));
        };
        if (!same(fresh.x,tail.x) || !same(fresh.pre,tail.pre) || !same(fresh.post,tail.post) ||
            !same(fresh.comb,tail.comb) || !same(fresh.fp,tail.fp)) {
            printf("FAIL: last %d rows differ from a fresh %d-row read (BF16 %04x vs %04x)\n",
                   m, N, tail.x[0].v, fresh.x[(N-m)*D].v);
            return 1;
        }
        for (int i = 0; i < m; ++i) for (int j = 0; j < K; ++j)
            assert(tail.sc[swz128x4_offset_mhc(i,j,K)] == fresh.sc[swz128x4_offset_mhc(N-m+i,j,K)]);
    }
    read(7, false);
    assert(standalone);
    exact = true;
    read(7);
    assert(standalone);
    exact = false;
    // A BF16 + INT8 caller needs the standalone kernel even with fusion enabled.
    vector<int8_t> q(7*D);
    vector<float> sc(7*K, -1);
    vector<int32_t> sum(7*K);
    Output y(7);
    mhc_pre_and_norm(h.data(), prev.data(), hc, norm.data(), y.pre.data(), y.post.data(),
                     y.comb.data(), y.x.data(), 7, nullptr, nullptr, nullptr, nullptr, nullptr,
                     nullptr, q.data(), sc.data(), sum.data(), false, false);
    assert(*std::min_element(sc.begin(), sc.end()) >= 0);
    puts("ok: suffixes 1-16 match fresh prefill, null BF16, exact and INT8 paths stay separate");
}
