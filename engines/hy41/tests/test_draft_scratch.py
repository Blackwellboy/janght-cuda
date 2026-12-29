"""The drafter's INT4 scratch must hold 1 to 7 guesses, also on one Spark, where its layers are widest."""
from pathlib import Path
import subprocess as sp
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent / "cpu_engine"))
from build import build

load = "_ZN4hy4112ModelWeights4loadERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEEiiPS6_"
code = r'''
#include "fake_engine_parts.h"
#include <cstdio>
#include <cstdlib>
using namespace hy41;

extern "C" bool __real_LOAD(ModelWeights*, const std::string&, int, int, std::string*);
extern "C" bool __wrap_LOAD(ModelWeights* w, const std::string& path, int rank, int world, std::string* err) {
    if (!__real_LOAD(w, path, rank, world, err)) return false;
    static uint8_t some[64];
    auto int4 = [](auto& x) { x.w_i4 = some; x.s_i4 = some; x.N = x.K = 1; };
    int4(w->dfly.eh_proj_i4);
    int4(w->dfly.lm_head_i4);
    for (auto& l : w->dfly.layers) { int4(l.qkvl_i4); int4(l.q_b_i4); int4(l.o_proj_i4); int4(l.mlp_gu_i4); int4(l.mlp_dn_i4); }
    return true;
}

int main(int, char** argv) {
    EngineConfig cfg;
    cfg.world_size = std::atoi(argv[1]);
    cfg.dfly_draft_k = std::atoi(argv[2]);
    cfg.max_seq_len = 4096;
    cfg.enable_engram = cfg.enable_graphs = false;
    fake::draft_word = [](int32_t prev) { return fake::next_word(prev); };   // perfect guesses, so that the rounds grow
    Hy41Engine engine;
    std::string err;
    if (!engine.init(cfg, &err)) return 2;
    std::vector<int32_t> prompt{60000, 60123, 60456, 60789}, out;
    SamplingParams sp;
    sp.max_tokens = 60;
    fake::text = prompt;
    if (!engine.generate(prompt, sp, out)) return 3;
    std::printf("%ld %ld", fake::count.int4_rows, fake::count.int4_inputs_outside);
    return 0;
}
'''

with tempfile.TemporaryDirectory() as d:
    exe = build(d, code.replace("LOAD", load), ["-Wl,--wrap=" + load])
    wrong = []
    for sparks in (1, 2, 4):
        for guesses in range(1, 8):
            run = sp.run([exe, str(sparks), str(guesses)], capture_output=True, text=True, timeout=60)
            if run.returncode or run.stdout != f"{guesses} 0":
                wrong.append((sparks, guesses, run.returncode, run.stdout))
    assert not wrong, wrong
