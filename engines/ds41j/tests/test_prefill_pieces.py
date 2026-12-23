#!/usr/bin/env python3
"""CPU test, no GPU: takes prefill_piece out of ds41j_engine.cu and checks that the pieces cover every prompt once and in order,
and that DS41J_PF_ALIGN=16 leaves under 512 tokens of a long prompt for the route without the row split."""
import pathlib, subprocess as sp, tempfile

s = (pathlib.Path(__file__).resolve().parents[1] / "src/model/ds41j_engine.cu").read_text()


def cut(a, b):
    i = s.index(a)
    return s[i:s.index(b, i) + len(b)]


piece = cut("int Engine::prefill_piece(int start_pos, int end) const {", "\n}\n").replace("Engine::", "").replace(") const {", ") {")
align = cut("static int prefill_align() {", "\n}\n")
code = r'''
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
int engram_mode_ = 1, max_prefill_chunk_ = 8192;
struct { int world_size = 4; } weights_;
struct { bool ring_bulk_ok() { return true; } } comm_;
''' + align + piece + r'''
int main() {
    for (int chunk : {8192, 16384}) for (int len = 1; len <= 70000; len += 13) {
        max_prefill_chunk_ = chunk;
        int at = 0, slow = 0;
        while (at < len) {
            const int p = prefill_piece(at, len);
            assert(p > 0 && p <= chunk && at + p <= len);
            if (p < 512 || p % 16) slow += p;
            at += p;
        }
        assert(at == len);
        if (prefill_align() == 16 && len >= chunk) assert(slow < 512);
    }
    max_prefill_chunk_ = 8192;
    for (int len : {6641, 7261, 25916, 26556, 27143, 52867, 80242, 80905, 81469}) {
        int at = 0, slow = 0, n_p = 0;
        while (at < len) { const int p = prefill_piece(at, len); if (p < 512 || p % 16) slow += p; at += p; ++n_p; }
        printf("prompt %6d: %2d pieces, %4d tokens without the row split\n", len, n_p, slow);
    }
}
'''
with tempfile.TemporaryDirectory() as t:
    src, exe = pathlib.Path(t, "t.cpp"), pathlib.Path(t, "t")
    src.write_text(code)
    sp.run(["g++", "-std=c++17", "-O1", "-fsanitize=undefined,address", "-fno-sanitize-recover=all", src, "-o", exe], check=True)
    for a in ("2048", "16"):
        print("DS41J_PF_ALIGN=" + a, flush=True)
        sp.run([exe], check=True, env={"DS41J_PF_ALIGN": a}, timeout=120)
