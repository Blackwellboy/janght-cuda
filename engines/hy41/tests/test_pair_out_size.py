#!/usr/bin/env python3
"""CPU test, no GPU: the buffer for the 16 expert results of each token is only as long as the pack's kernels need."""
import pathlib, subprocess as sp, sys, tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "cpu_engine"))
from build import build

MAIN = r'''
#include "fake_engine_parts.h"
#include "fake_cuda.h"
#include <cstdio>
using namespace hy41;
static bool jang;
static size_t largest;   // rows of the largest buffer with [16, 1536] floats a row, 0 = none
constexpr size_t kRow = 16 * 1536 * sizeof(float);
extern "C" cudaError_t __real__Z11fake_mallocPPvm(void** p, size_t n);
extern "C" cudaError_t __wrap__Z11fake_mallocPPvm(void** p, size_t n) {
    for (size_t rows : {size_t(256), size_t(8192 + 16)})
        if (n == rows * kRow && rows > largest) largest = rows;
    return __real__Z11fake_mallocPPvm(p, n);
}
#define LOAD(x) x##_ZN4hy4112ModelWeights4loadERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEEiiPS6_
extern "C" bool LOAD(__real_)(ModelWeights* w, const std::string& dir, int rank, int world, std::string* err);
extern "C" bool LOAD(__wrap_)(ModelWeights* w, const std::string& dir, int rank, int world, std::string* err) {
    const bool ok = LOAD(__real_)(w, dir, rank, world, err);
    if (jang) w->layers[kNumLayers - 1].moe.exp_dn_kind = kExpAffine4G64;
    return ok;
}
int main() {
    int bad = 0;
    for (bool j : {false, true}) {
        jang = j; largest = 0;
        EngineConfig cfg;
        cfg.world_size = 1; cfg.max_seq_len = 16384; cfg.prefill_chunk = 8192;
        cfg.enable_engram = false; cfg.enable_graphs = false;
        Hy41Engine e; std::string err;
        const size_t want = j ? 8192 + 16 : 256;
        const bool ok = e.init(cfg, &err) && largest == want;
        std::printf("%s %s: %zu rows, %.0f MiB\n", ok ? "PASS" : "FAIL", j ? "pack with one JANG layer" : "NVFP4 pack", largest, largest * kRow / 1048576.0);
        bad += !ok;
    }
    return bad != 0;
}
'''
with tempfile.TemporaryDirectory() as t:
    exe = build(t, MAIN, ["-Wl,--wrap=_Z11fake_mallocPPvm", "-Wl,--wrap=_ZN4hy4112ModelWeights4loadERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEEiiPS6_"])
    sys.exit(sp.run([exe], timeout=60).returncode)
