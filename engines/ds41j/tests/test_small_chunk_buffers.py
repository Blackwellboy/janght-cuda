#!/usr/bin/env python3
"""CPU test, no GPU: takes the DS41J_PREFILL_CHUNK range, the buffer rows and the widest writing step out of the real source.
Prompt reading and writing share the same buffers, so they must hold the widest writing step at every chunk size we accept."""
import pathlib, subprocess as sp, tempfile

root = pathlib.Path(__file__).resolve().parents[1]
eng = (root / "src/model/ds41j_engine.cu").read_text()
att = (root / "src/kernels/ds41j_attn_csa2.cu").read_text()
cfg = (root / "include/ds41j_config.h").read_text()


def line(s, a):
    i = s.index(a)
    return s[i:s.index("\n", i)] + "\n"


i = eng.index('std::getenv("DS41J_PREFILL_CHUNK")')
accept = line(eng[i:], "int c = std::atoi(env);") + line(eng[i:], "if (c >=")
code = r'''
#include <algorithm>
#include <cstdio>
#include <cstdlib>
''' + line(cfg, "inline constexpr int kMaxVerifyRows") + line((root / "include/ds41j_attn.h").read_text(), "inline constexpr int kSplitKvMaxM") + r'''
int main() {
    int bad = 0;
    for (const char* env : {"64", "128", "255", "256", "4096", "32768"}) for (int heads_local : {16, 32, 64}) for (int is_uma_dev : {0, 1}) {
        int max_prefill_chunk_ = 2048, split_kv_cap = 0;
        ''' + accept + "        " + line(eng, "const int Mmax =") + "        " + line(att, "split_kv_cap = (heads_local") + r'''
        if (Mmax < split_kv_cap) {
            ++bad;
            printf("chunk %s, %d GPU(s), %s: buffers of %d rows, writing steps of up to %d\n",
                   env, 64 / heads_local, is_uma_dev ? "Spark" : "card", Mmax, split_kv_cap);
        }
    }
    printf("%d settings with buffers that are too small\n", bad);
    return bad != 0;
}
'''
with tempfile.TemporaryDirectory() as t:
    src, exe = pathlib.Path(t, "t.cpp"), pathlib.Path(t, "t")
    src.write_text(code)
    sp.run(["g++", "-std=c++17", "-O1", "-fsanitize=undefined,address", src, "-o", exe], check=True)
    sp.run([exe], check=True, timeout=60)
