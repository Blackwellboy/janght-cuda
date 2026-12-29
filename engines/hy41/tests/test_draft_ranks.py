"""CPU startup and the first request when a rank lacks the DFly2 weights."""
from pathlib import Path
import socket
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

static bool present;
extern "C" bool __real_LOAD(ModelWeights*, const std::string&, int, int, std::string*);
extern "C" bool __wrap_LOAD(ModelWeights* w, const std::string& path, int rank, int world, std::string* err) {
    if (!__real_LOAD(w, path, rank, world, err)) return false;
    w->dfly.present = present;
    return true;
}

int main(int argc, char** argv) {
    EngineConfig cfg;
    cfg.rank = std::atoi(argv[1]);
    cfg.world_size = 2;
    cfg.max_seq_len = 4096;
    cfg.enable_engram = cfg.enable_graphs = false;
    const std::string packs = argv[2];
    present = packs[cfg.rank] != '0';
    cfg.enable_dfly2 = packs[cfg.rank] != '-';
    fake::peer_fd = std::atoi(argv[3]);
    Hy41Engine engine;
    std::string err;
    if (!engine.init(cfg, &err)) return 2;
    const bool draft = packs == "11";
    bool ok = engine.has_dfly2() == draft;
    if (cfg.rank) return engine.run_worker_loop() || !ok;

    std::vector<int32_t> prompt{60000,60123,60456,60789}, out;
    SamplingParams sp;
    sp.max_tokens = 12;
    fake::text = prompt;
    if (!engine.generate(prompt, sp, out)) return 3;
    engine.stop_workers();
    int word = prompt.back();
    for (int token : out) {
        word = fake::next_word(word);
        if (token != word) return 4;
    }
    return !ok || out.size() != 12 || (fake::draft_calls > 0) != draft;
}
'''

with tempfile.TemporaryDirectory() as d:
    exe = build(d, code.replace("LOAD", load), ["-Wl,--wrap=" + load])
    failures = []
    for packs in ("11", "00", "10", "01", "1-", "-1"):
        a, b = socket.socketpair()
        with a, b:
            procs = [sp.Popen([exe, str(rank), packs, str(s.fileno())], pass_fds=(s.fileno(),))
                     for rank, s in enumerate((a, b))]
        try:
            results = [p.wait(timeout=30) for p in procs]
            if any(results):
                failures.append((packs, results))
        finally:
            for p in procs:
                if p.poll() is None:
                    p.kill()
                    p.wait()
    assert not failures, failures
