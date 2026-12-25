#!/usr/bin/env python3
"""k_merge_split_topk_512 skips a split that has nothing better. All threads have to agree on that, also when thread 0 is
already at the next split. Runs the engine's own kernel on a CPU (g++ only) in three thread orders and compares it with a plain sort."""
import os, re, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
HEAD = r'''
#include "cuda_on_cpu.h"
#define __syncwarp() cpu::warp_meet()
namespace attn { struct ScoreIdx { float score; int32_t idx; }; }
constexpr int kIndexTopK = 512;
'''
MAIN = r'''
int main() {
    int bad = 0;
    for (int order = 0; order < 3; ++order) for (int splits : {2, 3, 4, 6}) for (int skip = 0; skip < 1 << (splits - 1); ++skip) {
        cpu::reversed = order == 1; cpu::eager = order == 2;
        std::vector<attn::ScoreIdx> in, all, out(512);
        for (int s = 0; s < splits; ++s) for (int i = 0; i < 512; ++i) {           // bit s-1 of skip: split s is all below the others
            const int id = s * 1000 + i; const float low = s && (skip >> (s - 1) & 1) ? 1000.0f : 0.0f;
            in.push_back({900.0f - i * 1.5f - 0.1f * s - low, id});
        }
        all = in; std::sort(all.begin(), all.end(), [](auto& a, auto& b) { return a.score > b.score || (a.score == b.score && a.idx < b.idx); });
        cpu_launch(1, 128, [&] { k_merge_split_topk_512(in.data(), nullptr, out.data(), 1, splits); });
        int wrong = 0; for (int i = 0; i < 512; ++i) wrong += out[i].idx != all[i].idx;
        if (wrong) std::printf("FAIL order %d, %d splits, skipped 0x%x: %d of 512 wrong\n", order, splits, skip, wrong), ++bad;
    }
    if (!bad) std::printf("ok: every order of the threads gives the sorted top 512\n");
    return bad != 0;
}
'''


def function(text, name):
    start = [m.start() for m in re.finditer(r"^(?:template[^\n]*\n)?__(?:global|device)__[^;{}]*?\b" + name + r"\s*\(", text, re.M)][0]
    i = text.index("{", start); depth = 0
    while True:
        depth += (text[i] == "{") - (text[i] == "}"); i += 1
        if not depth: return text[start:i] + "\n"


def main():
    with open(f"{HERE}/../src/kernels/ds41j_attn_csa2.cu") as f: text = f.read()
    code = "".join(function(text, n) for n in ("score_better", "smem_bitonic_sort_idx_asc", "smem_bitonic_merge_512_desc", "k_merge_split_topk_512"))
    with tempfile.TemporaryDirectory() as tmp:
        with open(f"{tmp}/t.cpp", "w") as f: f.write(HEAD + code + MAIN)
        if subprocess.run(["g++", "-std=c++17", "-O1", "-w", "-U_FORTIFY_SOURCE", f"-I{HERE}/../../hy41/tests", f"{tmp}/t.cpp", "-o", f"{tmp}/t"]).returncode: sys.exit(2)
        sys.exit(subprocess.run([f"{tmp}/t"]).returncode)


if __name__ == "__main__": main()
