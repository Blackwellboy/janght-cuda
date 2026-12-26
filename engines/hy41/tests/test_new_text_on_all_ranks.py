#!/usr/bin/env python3
"""CPU test, no GPU: hy41_logprobs reads several texts one after another. On two Sparks the worker must forget the last text too.
Rank 0 does what the tool does while its messages are recorded, then a second engine plays them back as rank 1."""
import pathlib, re, subprocess as sp, sys, tempfile

sys.dont_write_bytecode = True

here = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(here / "cpu_engine"))
from build import build

# The call the tool makes between two texts, taken from its source
call = re.search(r"engine\.(\w+)\(\);[^\n]*\n\s*int32_t unused", (here.parent / "src/hy41_logprobs.cpp").read_text()).group(1)
code = r'''
#include <vector>
#include <cstdio>
#include <cstring>
#define private public
#include "fake_engine_parts.h"
using namespace hy41;
static std::vector<uint8_t> wire;
static size_t at = 0;
static bool take(void* p, size_t n) { if (at + n > wire.size()) return false; std::memcpy(p, wire.data() + at, n); at += n; return true; }
static void put(const void* p, size_t n) { auto b = static_cast<const uint8_t*>(p); wire.insert(wire.end(), b, b + n); }
namespace hy41::comm {
bool DirectComm::send_step(uint32_t op) { put(&op, 4); return true; }
bool DirectComm::recv_op(uint32_t* op) { return take(op, 4); }
bool DirectComm::bcast_step(void* p, size_t n) { if (rank_ == 0) { put(p, n); return true; } return take(p, n); }
}
int main() {
    EngineConfig cfg; cfg.max_seq_len = 4096; cfg.enable_engram = false; cfg.enable_graphs = false; cfg.world_size = 2;
    Hy41Engine e[2]; std::string err;
    for (int r = 0; r < 2; ++r) { cfg.rank = r; if (!e[r].init(cfg, &err)) { std::printf("init: %s\n", err.c_str()); return 2; } }
    const int len[] = {300, 40, 170};
    Hy41Engine& engine = e[0];
    for (int n : len) {
        engine.CALL();
        std::vector<int32_t> t(n, 77);
        for (int p = 0; p < n; p += 16) if (!engine.forward_tokens(t.data() + p, std::min(16, n - p), 1, nullptr, false, nullptr)) return 3;
    }
    e[1].run_worker_loop();
    std::printf("rank 0 holds %d tokens, rank 1 holds %d, the last text has %d\n", e[0].state_.seq_len, e[1].state_.seq_len, len[2]);
    return e[0].state_.seq_len != len[2] || e[1].state_.seq_len != len[2];
}
'''.replace("CALL", call)
with tempfile.TemporaryDirectory() as t:
    sys.exit(sp.run([build(t, code)]).returncode)
