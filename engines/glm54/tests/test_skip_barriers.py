#!/usr/bin/env python3
"""The four sparse prefill kernels skip a tile when no query needs it. All threads have to agree on that, also when the
first warp is already at the next tile. Runs the engine's own kernels on a CPU (g++ only), first warp far ahead.
The tensor core code is left out, so this checks which tiles the threads take, not the numbers."""
import os, re, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
KERNELS = {"k_mla_prefill_tc_32q": 32, "k_mla_prefill_2h16q_db": 16, "k_mla_prefill_fp8_32q": 32, "k_mla_prefill_4h16q_fp8_bn64": 64}
HEAD = r'''
#include "cuda_on_cpu.h"
#include "glm54_config.h"
#define __syncwarp() cpu::warp_meet()
namespace cpu { inline int tiles[512]; }
static inline float __fdividef(float a, float b) { return a / b; }
static inline float2 make_float2(float a, float b) { return {a, b}; }
static inline __nv_bfloat16 __float2bfloat16(float f) { return __float2bfloat16_rn(f); }
struct __nv_fp8x2_e4m3 { uint16_t __x = 0; __nv_fp8x2_e4m3(float2) {} };
static inline int __any_sync(unsigned, int v) {
    const int me = cpu::now, w = me & ~31; int any = 0;
    cpu::lanes[me][0] = v; cpu::warp_meet();
    for (int i = 0; i < 32; ++i) any |= cpu::lanes[w + i][0];
    cpu::warp_meet(); return any;
}
using namespace glm54;
#define sm smem_raw
'''
MAIN = r'''
int main(int, char** a) {
    cpu::eager = true;
    const int M = 32, H = 4, KV = 2048 + M, WORDS = KV / 32 + 2, which = std::atoi(a[1]), tile = std::atoi(a[2]);
    std::vector<uint4> q(M * H * 64), qf(M * H * 32), kv((KV + 64) * 72), out(M * H * 64);
    std::vector<uint8_t> k8((KV + 64) * 576), v8((KV + 64) * 512); std::vector<float2> sc(KV + 64, float2{1.0f, 1.0f});
    std::vector<int32_t> pos(M); for (int i = 0; i < M; ++i) pos[i] = 2048 + i;
    std::vector<uint32_t> mask(M * WORDS);                                  // every other tile is needed by nobody
    for (int m = 0; m < M; ++m) for (int k = 0; k < KV; ++k) if (k / tile % 2) mask[m * WORDS + k / 32] |= 1u << (k % 32);
    auto* Q = reinterpret_cast<__nv_bfloat16*>(q.data()); auto* F = reinterpret_cast<__nv_bfloat16*>(qf.data());
    auto* K = reinterpret_cast<__nv_bfloat16*>(kv.data()); auto* O = reinterpret_cast<__nv_bfloat16*>(out.data());
    cpu_launch(1, which == 3 ? 512 : 256, [&] {
        if (which == 0) k_mla_prefill_tc_32q(Q, F, K, nullptr, pos.data(), O, M, H, KV, mask.data(), WORDS, -1);
        if (which == 1) k_mla_prefill_2h16q_db(Q, F, K, nullptr, pos.data(), O, M, H, KV, mask.data(), WORDS, -1);
        if (which == 2) k_mla_prefill_fp8_32q(Q, F, K, nullptr, pos.data(), O, M, H, KV, mask.data(), WORDS, -1);
        if (which == 3) k_mla_prefill_4h16q_fp8_bn64(Q, F, k8.data(), v8.data(), sc.data(), nullptr, nullptr, nullptr, pos.data(), O, M, H, KV, 0, 0, mask.data(), WORDS);
    });
    for (int i = 0; i < (which == 3 ? 512 : 256); ++i) if (cpu::tiles[i] != cpu::tiles[0]) { std::printf("the threads took different numbers of tiles\n"); return 1; }
    std::printf("%d tiles for every thread\n", cpu::tiles[0]);
    return cpu::tiles[0] == (2048 + (which % 2 ? 16 : 32)) / tile / 2 ? 0 : 1;      // up to the block's last query
}
'''


def function(text, name):
    start = re.search(r"^(?:__global__|template|__device__)[^;{}]*?\b" + name + r"\s*\(", text, re.M).start()
    i = text.index("{", start); depth = 0
    while True:
        depth += (text[i] == "{") - (text[i] == "}"); i += 1
        if not depth: return text[start:i] + "\n"


def main():
    with open(f"{HERE}/../src/kernels/glm54_mla_loop.cu") as f: text = f.read()
    helpers = ["warp_sum_f32", "warp_max_f32", "mla_cp_async_cg_16", "mla_cp_async_commit", "mla_cp_async_wait", "mla_pack_e4m3x4", "mla_swz_kv", "mla_swz_vt"]
    code = "constexpr int kPfBm = 32;\nconstexpr int kPfBn = 32;\n" + "".join(re.findall(r"^constexpr int +kMlaStride.*\n", text, re.M))
    code += "".join(function(text, n) for n in helpers)
    for n in KERNELS:                                                      # count the tiles that each thread works on: one softmax each
        k = function(text, n); assert k.count("Online Softmax") == 1, n
        code += re.sub(r"(// Phase B:.*Online Softmax.*\n)", r"\1++cpu::tiles[cpu::now];\n", k)
    code = re.sub(r"extern __shared__ uint8_t \w+\[\];", "", code).replace("Online Softmax", "")
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        with open(f"{tmp}/t.cpp", "w") as f: f.write(HEAD + code + MAIN)
        if subprocess.run(["g++", "-std=c++17", "-O1", "-w", "-U_FORTIFY_SOURCE", f"-I{HERE}/../../hy41/tests", f"-I{HERE}/../include", f"{tmp}/t.cpp", "-o", f"{tmp}/t"]).returncode: sys.exit(2)
        for i, (n, tile) in enumerate(KERNELS.items()):
            r = subprocess.run([f"{tmp}/t", str(i), str(tile)], capture_output=True, text=True); ok = r.returncode == 0; bad += not ok
            print("ok  " if ok else "FAIL", n + ":", r.stdout.strip()[:120] or f"ended with {r.returncode}")
    sys.exit(bad != 0)


if __name__ == "__main__": main()
