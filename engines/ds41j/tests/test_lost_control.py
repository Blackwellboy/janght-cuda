#!/usr/bin/env python3
"""CPU test: an engine that misses a control message stops instead of going on with a plan of its own.

    python3 engines/ds41j/tests/test_lost_control.py"""
from pathlib import Path
import re, subprocess as sp, tempfile

src = (Path(__file__).resolve().parents[1] / "src/model/ds41j_engine.cu").read_text()

# Every send or receive has to go through the checked helpers. The startup settings are checked where they are sent.
raw = [x.strip() for x in src.splitlines() if re.search(r"comm_\.(bcast_ctrl|bcast_step|send_step)\(", x)
       and "if (!comm_." not in x and "need_sync(comm_." not in x]
assert not raw, f"{len(raw)} control messages without a check, the first: {raw[0]}"

helpers = src[src.index("void Engine::need_sync("):src.index("bool Engine::answer_next()")]
main = r'''
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
[[noreturn]] static void die(const char* f, ...) { va_list a; va_start(a, f); std::vprintf(f, a); std::fflush(stdout); std::_Exit(7); }
struct Comm {
    bool ok, pcie;
    bool is_pcie_p2p() const { return pcie; }
    bool bcast_ctrl(void*, size_t) { return ok; }
    bool bcast_step(void*, size_t) { return ok; }
};
struct Engine {
    Comm comm_; struct { int rank; } weights_;
    void need_sync(bool ok); void sync_ctrl(void*, size_t); void sync_step(void*, size_t);
};
''' + helpers + r'''
int main(int, char** v) {
    Engine e{{v[1][0] == '1', v[2][0] == '1'}, {1}};
    int x = 0;
    if (v[3][0] == 's') e.sync_step(&x, 4); else e.sync_ctrl(&x, 4);
}
'''
with tempfile.TemporaryDirectory() as d:
    (Path(d) / "t.cpp").write_text(main)
    sp.run(["g++", "-std=c++17", f"{d}/t.cpp", "-o", f"{d}/t"], check=True)
    for ok, pcie, want in (("1", "0", 0), ("0", "0", 7), ("0", "1", 0)):
        for kind in ("ctrl", "step"):
            r = sp.run([f"{d}/t", ok, pcie, kind], capture_output=True, text=True)
            assert r.returncode == want and ("Rank 1" in r.stdout) == (want == 7), (ok, pcie, kind, r)
print("PASS")
