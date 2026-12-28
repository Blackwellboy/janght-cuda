"""CPU only: with 32 weights per group, every row of a prompt goes through the MLP, though its kernels take at most 16 rows.

Runs the real fused_gate_up_swiglu_forward() from muse_kernels_int8.cu, with stand-ins for CUDA and the kernels."""
import os, re, subprocess, tempfile

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
KERNELS = open(os.path.join(ROOT, "src/muse_kernels_int8.cu")).read()
start = KERNELS.index("void fused_gate_up_swiglu_forward(")
mlp = KERNELS[start:KERNELS.index("\n}\n", start) + 3]
mlp = re.sub(r"\bk_affine_gate_up_swiglu_dp4a<B, (\d+)><<<.*?>>>\(", r"rows<\1>(", mlp)
mlp = re.sub(r"\bk_\w+(<[^;<>]*>)?<<<.*?>>>\(", "other(", mlp)

CODE = r"""
#include "muse_config.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <type_traits>
#include <vector>
using namespace muse;
using u32 = uint32_t; using i64 = long long; using __nv_bfloat16 = uint16_t; using __half = uint16_t; using cudaStream_t = void*;
constexpr int K = 128, N = 24;
struct Scratch { int8_t* d_xq; float *d_dx, *d_sx; __nv_bfloat16* d_h32; };
static Scratch& scratch_q8(size_t) { static Scratch s{}; return s; }
static const int8_t* x0; static const float *dx0, *sx0; static __nv_bfloat16* act0;
static std::vector<int> done;
static bool fits, same;
template <int R> static void rows(const u32*, const __nv_bfloat16*, const __nv_bfloat16*, const u32*, const __nv_bfloat16*, const __nv_bfloat16*,
                                  const int8_t* xq, const float* dx, const float* sx, __nv_bfloat16* act, int M, int, int, int, int, int) {
    fits &= M <= R;
    const i64 r0 = (act - act0) / N;
    same &= xq == x0 + r0 * K && dx == dx0 + r0 * (K / 64) && sx == sx0 + r0 * (K / 64);
    for (int r = 0; r < std::min(M, R); ++r) ++done.at(r0 + r);
}
template <class... A> static void other(A...) {}
template <u32, bool> static void launch_fused_mlp_tc(...) {}
static bool fp8_prefill_fused_gate_up_swiglu(...) { return false; }
static void quantize_bf16_to_q8(...) {}
static void hadamard32_to_q8(...) {}
static void hadamard32_bf16(...) {}
static void linear_forward(const LinearWeight&, const __nv_bfloat16*, __nv_bfloat16*, int, cudaStream_t, const int8_t*, const float*, const float*, int, bool) {}
void swiglu_inplace_bf16(__nv_bfloat16*, const __nv_bfloat16*, size_t, cudaStream_t) {}
MLP
int main() {
    LinearWeight w;
    w.kind = QuantKind::Affine; w.bits = 4; w.group_size = 32; w.K = K; w.N = N;
    std::vector<int8_t> x(100 * K); std::vector<float> dx(200), sx(200); std::vector<__nv_bfloat16> act(100 * N);
    x0 = x.data(); dx0 = dx.data(); sx0 = sx.data(); act0 = act.data();
    int fails = 0;
    for (int M : {1, 4, 7, 16, 17, 32, 63, 100}) {
        done.assign(M, 0); fits = same = true;
        fused_gate_up_swiglu_forward(w, w, nullptr, act0, M, nullptr, x0, dx0, sx0, 64, false, false, nullptr, nullptr, nullptr, 64);
        const int once = std::count(done.begin(), done.end(), 1);
        const bool ok = fits && same && once == M;
        std::printf("%s: %d of %d rows\n", ok ? "ok" : "FAIL", once, M);
        fails += !ok;
    }
    return fails != 0;
}
""".replace("MLP", mlp)

with tempfile.TemporaryDirectory() as d:
    src, exe = os.path.join(d, "t.cpp"), os.path.join(d, "t")
    open(src, "w").write(CODE)
    subprocess.run(["g++", "-std=c++17", "-w", "-I", os.path.join(ROOT, "include"), src, "-o", exe], check=True)
    raise SystemExit(subprocess.run([exe]).returncode)
