"""Exercise the CUDA selector's score ranking and placement with shuffled arrivals."""
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def test_csa_order():
    src = (ROOT / "src/kernels/ling33_mla_csa.cu").read_text()
    start = src.index("void k_csa_select_topk512(")
    kernel = src[start:src.index("\n}", start)]
    legacy = "s_cnt" in kernel
    helpers = ""
    if legacy:
        # Replay the old histograms and three atomic gathers in barrier order.
        body = """
        auto mm = minmax_element(sc, sc + n_blks);
        float s_min = *mm.first, s_max = *mm.second;
        uint32_t s_hist[256] = {};
        int s_cnt = 0, tid = 0;
        """
        kernel = kernel.replace("s_hist[tid] = 0u;", "fill_n(s_hist, 256, 0u);")
        steps = kernel[kernel.index("float lo ="):].split("__syncthreads();")
        for step in steps:
            if "for (int b = tid;" in step:
                # One 256-lane batch at a time, permuting arrivals within each batch.
                step = step.replace("b = tid;", "b = batch + tid;").replace("b += 256", "b += n_blks")
                body += "\nfor (int batch = 0; batch < n_blks; batch += 256) for (int tid : schedule) {\n" + step + "\n}\n"
            else:
                body += step
    else:
        helpers = src[src.index("__device__ __forceinline__ uint32_t csa_score_key"):
                      src.rindex("__global__", 0, start)]
        # Execute the same histogram, count and write phases, a lane at a time.
        histogram = kernel[kernel.index("const uint32_t prefix"):].split("__syncthreads();")[0]
        scan = kernel[kernel.index("const int lane ="):].split("__syncthreads();")
        body = """
        int hist[256], n_higher[8], n_tied[8], need = kIdxBudgetBlocks;
        uint32_t cutoff = 0, mask = 0;
        for (int shift = 24; shift >= 0; shift -= 8) {
            fill_n(hist, 256, 0);
            for (int tid : schedule) {
        """ + histogram + """
            }
            if (csa_refine(hist, shift, cutoff, need)) break;
            mask |= 255u << shift;
        }
        for (int tid : schedule) {
        """ + scan[0].split("__shared__")[0] + scan[0][scan[0].index("int higher ="):] + """
        }
        for (int tid : schedule) {
            int higher, tied;
        """ + scan[0].split("__shared__")[0] + scan[1] + "\n}"
    code = r"""
#include "ling33_config.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>
using namespace ling33;
using namespace std;
#define __device__
#define __forceinline__ inline
#define __popc __builtin_popcount
uint32_t __float_as_uint(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
template<class T> T atomicAdd(T* p, T v) { T old = *p; *p += v; return old; }
// Replay a warp vote by evaluating its predicate at all 32 lanes.
#define __ballot_sync(mask, pred) ([&]() { \
    uint32_t bits = 0; \
    for (int i = 0; i < 32; i++) { \
        const int b = base + i; \
        const uint32_t key = b < end ? csa_score_key(sc[b]) : 0; \
        if (pred) bits |= 1u << i; \
    } \
    return bits; \
}())
HELPERS
void select_blocks(const float* sc, int n_blks, int32_t* dst, const vector<int>& schedule) {
    BODY
}
int main() {
    mt19937 rng(907);
    vector<int> schedule(256);
    iota(schedule.begin(), schedule.end(), 0);
    int runs = 0, wrong_set = 0, wrong_order = 0, unstable = 0;
    for (int n : {513, 544, 769, 1024, 4097, 32768, 262144}) for (int mode = 0; mode < 8; ++mode) {
        vector<float> x(n);
        for (int i = 0; i < n; ++i) {
            switch (mode) {
                case 0: x[i] = 1; break;
                case 1: x[i] = int(rng() % 7) - 3; break;
                case 2: x[i] = 1.f + i * 0x1p-23f; break;
                case 3: x[i] = uniform_real_distribution<float>(-20, 20)(rng); break;
                case 4: x[i] = i % 2 ? -0.f : 0.f; break;
                case 5: x[i] = i < 512 ? 1 : -1; break;
                case 6: x[i] = i * -1.f; break;
                case 7: x[i] = i % 3 ? -INFINITY : i % 2 ? INFINITY : NAN; break;
            }
        }
        if (LEGACY && mode == 7) continue;  // old float-to-bin conversion requires finite inputs
        shuffle(x.begin(), x.end(), rng);
        vector<int> ref(n);
        iota(ref.begin(), ref.end(), 0);
        stable_sort(ref.begin(), ref.end(), [&](int a, int b) {
            if (isnan(x[a]) || isnan(x[b])) return !isnan(x[a]) && isnan(x[b]);
            return x[a] > x[b];
        });
        ref.resize(kIdxBudgetBlocks);
        sort(ref.begin(), ref.end());
        vector<int> first;
        for (int it = 0; it < (n > 32768 ? 2 : n > 5000 ? 8 : 64); ++it) {
            shuffle(schedule.begin(), schedule.end(), rng);
            vector<int> got(kIdxBudgetBlocks + 2, -1);
            select_blocks(x.data(), n, got.data() + 1, schedule);
            if (got.front() != -1 || got.back() != -1) return 2;
            got.pop_back();
            got.erase(got.begin());
            if (it == 0) first = got;
            else unstable += got != first;
            wrong_order += !is_sorted(got.begin(), got.end());
            sort(got.begin(), got.end());
            wrong_set += got != ref;
            ++runs;
        }
    }
    printf("%d selections, %d wrong sets, %d unordered, %d changed after reshuffle\n",
           runs, wrong_set, wrong_order, unstable);
    return wrong_set || wrong_order || unstable;
}
"""
    code = code.replace("HELPERS", helpers).replace("BODY", body).replace("LEGACY", str(legacy).lower())
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "order"
        subprocess.run(["c++", "-std=c++17", "-O2", "-ffp-contract=off", "-I", ROOT / "include",
                        "-x", "c++", "-", "-o", exe], input=code, text=True, check=True)
        subprocess.run([exe], check=True)


if __name__ == "__main__":
    test_csa_order()
