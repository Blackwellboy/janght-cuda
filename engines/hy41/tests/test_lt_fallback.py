"""Run the two MXFP8 dispatchers with Lt accepting or rejecting a read."""
from pathlib import Path
import re
import subprocess
import tempfile


def test_missing_bf16_shadow():
    src = (Path(__file__).resolve().parents[1] / "src/kernels/hy41_mxfp8.cu").read_text()
    dispatch = src[src.index("void launch_mxfp8_linear("):src.index("void launch_mla_q_absorb_rope_mxfp8(")]
    dispatch = re.sub(r"<<<(.*?), (?:128|256), 0, stream>>>\(", r"(\1, ", dispatch)
    program = r"""
#include <cassert>
#include <cstdint>
#include <cstddef>
#include <initializer_list>
using __nv_bfloat16 = uint16_t;
using cudaStream_t = void*;
using cublasHandle_t = void*;
struct dim3 { int x,y; dim3(int x,int y=1):x(x),y(y){} };
struct MxFp8Workspace { size_t act_fp8_bytes; uint8_t *d_act_fp8, *d_act_sc_swz; };
struct MxFp8Weight { uint8_t *w_fp8, *sc_raw, *sc_swz; bool replicated = false; bool valid() const { return w_fp8 && sc_raw; } };
enum { NONE, LT, BF16, RAW } path;
bool accept;
int biased;
void launch_mxfp8_quantize_act(...) {}
bool run_cublaslt_mxfp8(...) { if (accept) path = LT; return accept; }
void k_add_bias_2d_mx(...) { ++biased; }
void launch_bf16_linear(const void*, const uint16_t* w, const uint16_t* b, ...) {
    assert(w && "BF16 shadow is absent");
    path = BF16;
    biased += b != nullptr;
}
void launch_bf16_linear_f32_out(const void* x, const uint16_t* w, ...) { launch_bf16_linear(x,w,nullptr); }
template<class T, bool B> void k_mxfp8_gemv_m1(...) { assert(false); }
template<int Tile, class T, bool B>
void k_mxfp8_gemm_small_m(dim3 grid, const uint16_t*, uint8_t* w, uint8_t* sc,
                         const uint16_t* b, T*, int m, int n, int) {
    assert(w && sc && B == (b != nullptr));
    assert(grid.y == (m+Tile-1)/Tile && grid.x == (n+3)/4);
    path = RAW;
    biased += B;
}
""" + dispatch + r"""
int main() {
    uint8_t data = 1;
    uint16_t x = 0;
    float out = 0;
    MxFp8Workspace ws{1u<<26, &data, &data};
    MxFp8Weight mx{&data, &data, &data};
    for (int m : {16, 17, 257, 2048}) for (bool ok : {true, false})
    for (bool kept : {true, false}) for (int mode : {0, 1, 2}) {
        accept = ok;
        path = NONE;
        biased = 0;
        auto* w = kept ? &x : nullptr;
        if (mode == 2)
            launch_mxfp8_linear_f32_out(&x, mx, w, &out, m, 512, 3072, ws, nullptr, nullptr, false);
        else
            launch_mxfp8_linear(&x, mx, w, mode ? &x : nullptr, &x, m, 3072, 1536, ws, nullptr, nullptr, false);
        assert(path == (m <= 16 ? RAW : ok ? LT : kept ? BF16 : RAW));
        assert(biased == (mode == 1));
    }
}
"""
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "fallback"
        subprocess.run(["c++", "-std=c++17", "-x", "c++", "-", "-o", exe],
                       input=program, text=True, check=True)
        subprocess.run([exe], check=True)


if __name__ == "__main__":
    test_missing_bf16_shadow()
