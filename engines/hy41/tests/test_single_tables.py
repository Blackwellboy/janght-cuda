"""One rank has no peer to supply a missing Engram table. Exercise real engine startup on CPU."""
import os, pathlib, subprocess as sp, sys, tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "cpu_engine"))
from build import build

code = r'''
#include "fake_engine_parts.h"
#include <cstdio>
int main(int argc, char** argv) {
    hy41::EngineConfig cfg;
    cfg.pack_dir = argv[1];
    if (argc > 2) cfg.engram_dir = argv[2];
    cfg.enable_engram = argc < 4;
    cfg.enable_graphs = false;
    cfg.engram_lru_mb = 1;
    cfg.max_seq_len = 4096;
    hy41::Hy41Engine engine;
    std::string error;
    if (engine.init(cfg, &error)) return 0;
    std::fprintf(stderr, "%s\n", error.c_str());
    return 1;
}
'''

with tempfile.TemporaryDirectory() as tmp:
    folder = pathlib.Path(tmp)
    exe = build(folder, code)

    def start(*args, missing=None):
        r = sp.run([exe, folder, *args], capture_output=True, text=True, timeout=10,
                   env=dict(os.environ, HY41_ENGRAM_RAM="0"))
        if missing is None:
            assert r.returncode == 0, r.stderr
            return "WITHOUT all four Engram tables" in r.stderr.splitlines()[-1]
        else:
            assert r.returncode == 1 and missing in r.stderr, f"missing {missing}, exit {r.returncode}"

    assert start()  # no automatic tables: the last line says so
    assert not start(folder, "off")
    for layer in (1, 11, 21, 31):
        (folder / f"engram_L{layer}.bin").write_bytes(bytes(16 * 61 * 192))
    assert not start(folder)
    assert not start()
    for table in folder.glob("engram_L*.bin"):
        moved = table.with_suffix(".away")
        table.rename(moved)
        start(folder, missing=table.name)
        start(missing=table.name)
        start(folder, "off")
        moved.rename(table)
    start(folder / "missing", missing="engram_L1.bin")
print("PASS")
