#!/usr/bin/env python3
"""CPU test, no GPU: a prompt that shares its start with the last one must only read KV rows of its own text.
Three prompts, each sharing less than the one before. Every step back is short enough to reuse on its own, but together they
go further back than the 16384-row sliding-window ring still holds."""
import pathlib, subprocess as sp, sys, tempfile

sys.dont_write_bytecode = True

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "cpu_engine"))
from build import build

code = r'''
#include "fake_engine_parts.h"
#include <cstdio>
using namespace hy41;
static std::vector<int32_t> prompt(int shared, int total, int tag) {
    std::vector<int32_t> p(total);
    for (int i = 0; i < total; ++i) p[i] = i < shared ? 100 + i % 5000 : 60000 + tag * 1000 + i % 977;
    return p;
}
int main() {
    EngineConfig cfg; cfg.max_seq_len = 32768; cfg.enable_engram = false; cfg.enable_graphs = false;
    Hy41Engine e; std::string err;
    if (!e.init(cfg, &err)) return 2;
    SamplingParams sp; sp.max_tokens = 40;
    struct { int shared, total; } turns[] = {{24000, 24000}, {10000, 10400}, {6000, 6200}, {5800, 18000}, {4000, 4200}, {3000, 24000}, {8000, 8100}};
    int bad = 0, tag = 0;
    for (auto t : turns) {
        const auto p = prompt(t.shared, t.total, ++tag);
        std::vector<int32_t> out; StepTiming tm; fake::count = {};
        if (!e.generate(p, sp, out, &tm)) return 3;
        int32_t w = p.back(); bool words_ok = out.size() == 40;
        for (int32_t o : out) { w = fake::next_word(w); words_ok = words_ok && o == w; }
        const bool ok = words_ok && !fake::count.kv_rows_of_other_text && !fake::count.kv_rows_outside;
        std::printf("%s prompt %5d, reused %5d, KV rows of other text %ld\n", ok ? "PASS" : "FAIL", t.total, tm.cached_tokens, fake::count.kv_rows_of_other_text);
        bad += !ok;
    }
    return bad != 0;
}
'''
with tempfile.TemporaryDirectory() as t:
    sys.exit(sp.run([build(t, code)]).returncode)
