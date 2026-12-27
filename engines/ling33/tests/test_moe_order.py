"""Replay both long-prefill epilogues with shuffled arrivals on a CPU."""
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def test_moe_order(tmp_path):
    src = (ROOT / "src/kernels/ling33_janght_moe.cu").read_text()
    stores = re.findall(r"atomicAdd\(dst_row [^;]+;", src)
    assert len(stores) == 4

    def function(name):
        i = src.index(name + "(")
        return src[i:src.index("\n}", i) + 2]

    helpers = ""
    if "k_lmoe_pair_bounds(" in src:
        helpers = "#define FIXED\n"
        for name in ("float warp_max", "float warp_sum", "void k_lmoe_pair_bounds",
                     "void k_lmoe_sum_steps"):
            helpers += function(name) + "\n"
    helpers += function("void k_lmoe_cast_f32_bf16")
    cpp = tmp_path / "order.cpp"
    cpp.write_text(r"""
#include "cuda_on_cpu.h"
#include <cassert>
#include <random>
#include <numeric>
// All scale fixtures are exactly representable in half.
#define __half float
#define __half2float(x) (x)
#define make_float2(a,b) float2{a,b}
#define blockDim dim3(256)
#define __nv_fp8_e4m3 magnitude
struct magnitude {
    unsigned char __x;
    explicit operator float() const {
        int e = __x >> 3, m = __x & 7;
        return e ? std::ldexp(8.f + m, e - 10) : std::ldexp(float(m), -9);
    }
};
constexpr int kHidden = 4096;
""" + helpers + r"""
float2 scale(int K, bool trellis, bool sorted, int M) {
#ifdef FIXED
    constexpr int N = 8;
    int off[N+1], pairs[N], cols[N*2];
    float xs[N], weights[N], bound[N];
    std::vector<float> sc(N*kHidden), wo(2*N*kHidden);
    std::vector<uint8_t> fp8(N*K, 0xb8); // -1
    std::vector<__nv_bfloat16> mid(N*K);
    std::vector<int> ids(M*N, -1);
    std::vector<float> bounds(M*N);
    std::vector<float2> steps(M);
    std::iota(off, off+N+1, 0);
    for (int i=0; i<N; ++i) {
        pairs[i] = 7-i;
        xs[i] = (i+1)/1024.f;
        weights[i] = (8-i)/8.f;
        sc[(i+1)*kHidden-1] = -1;
        cols[2*i] = K-1;
        cols[2*i+1] = -1;
        wo[(i+1)*kHidden*2-2] = -0.25f;
        mid[(i+1)*K-1] = __float2bfloat16_rn(2);
    }
    cpu_launch(N, 256, [&] {
        k_lmoe_pair_bounds(off, pairs, weights, fp8.data(), xs, mid.data(),
                           trellis ? sc.data() : nullptr, trellis ? nullptr : sc.data(),
                           trellis ? cols : nullptr, trellis ? wo.data() : nullptr,
                           2, K, sorted, bound);
    });
    for (int p=0; p<N; ++p) {
        assert(bound[p] == (3*K*xs[sorted ? 7-p : p] + (trellis ? .5f : 0))*weights[p]);
        ids[(M-1)*N+p] = 7-p;
        bounds[(M-1)*N+p] = bound[p];
    }
    blockIdx = (M-1)/256;
    threadIdx = (M-1)%256;
    k_lmoe_sum_steps(bounds.data(), ids.data(), N, M, N, steps.data());
    float2 s = steps.back();
    assert(s.x*s.y == 1 && std::accumulate(bound, bound+N, 0.f)*s.y + 4 < 16777216);
    return s;
#else
    return {1, 1};
#endif
}
int main() {
    std::mt19937 rng(32123);
    int changed = 0;
    for (int K : {640,1280}) for (int M : {257,4096})
    for (bool trellis : {true,false}) for (bool sorted : {true,false}) {
        if (trellis && !sorted) continue;
        cpu::reversed = !cpu::reversed;
        float2 s = scale(K, trellis, sorted, M);
        int order[] = {0,1,2,3,4,5,6,7};
        for (int trial=0; trial<64; ++trial) {
            float values[8] = {1, 0x1p-25f, -1};
            if (trial) for (float &v : values)
                v = std::uniform_real_distribution<float>(-.2f, .2f)(rng);
            float ref = 0;
            for (int rep=0; rep<128; ++rep) {
                std::shuffle(order, order+8, rng);
                float dst_row[64]{}, s_ep[64]{}, s_inv[] = {s.y};
                constexpr int lane=0, lr=0, r=0;
                for (int p : order) {
                    s_ep[0] = s_ep[32] = values[p];
                    if (trellis) {
""" + "\n".join(stores[:2]) + r"""
                    } else {
""" + "\n".join(stores[2:]) + r"""
                    }
                }
                assert(dst_row[0] == dst_row[32]);
                __nv_bfloat16 result;
                blockIdx = threadIdx = 0;
#ifdef FIXED
                k_lmoe_cast_f32_bf16(dst_row, &result, 1, &s);
                double exact = std::accumulate(values, values+8, 0.);
                assert(std::fabs(dst_row[0]*s.x - exact) <= 4*s.x);
#else
                k_lmoe_cast_f32_bf16(dst_row, &result, 1);
#endif
                float out = __bfloat162float(result);
                if (!rep) ref = out;
                if (out != ref) ++changed;
            }
        }
    }
    printf("BF16 changes after shuffle: %d\n", changed);
    return changed != 0;
}
""")
    exe = tmp_path / "order"
    subprocess.run(["g++", "-std=c++17", "-O2", "-U_FORTIFY_SOURCE", "-I", ROOT.parent / "hy41/tests",
                    cpp, "-o", exe], check=True)
    subprocess.run([exe], check=True)


if __name__ == "__main__":
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as tmp:
        test_moe_order(Path(tmp))
