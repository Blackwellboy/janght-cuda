#!/usr/bin/env python3
"""CPU only (g++). A mistyped option must stop the start instead of being ignored."""
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
# Stand-in engine: shows that the start got as far as the engine, and with which context size.
ENGINE = r'''
#include "glm54_capi.h"
#include <cstdio>
extern "C" int glm54_engine_open(const glm54_config_t* c, glm54_engine_t**) { std::printf("engine %u\n", c->max_ctx_len); return 1; }
'''
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    (tmp / "engine.cpp").write_text(ENGINE)
    (tmp / "tokenizer.json").write_text('{"added_tokens":[],"model":{"vocab":{"a":0},"merges":[]}}')
    for source, need in (("serve/glm54_serve.cpp", ["--pack", "p", "--tokenizer", tmp / "tokenizer.json"]),
                         ("src/worker/glm54_worker.cpp", ["--pack", "p", "--peers", "a:1,b:1", "--rank", "1"])):
        program = tmp / Path(source).stem
        subprocess.run(["g++", "-std=c++17", "-w", f"-I{root}/include", root / source, tmp / "engine.cpp",
                        "-no-pie", "-Wl,--unresolved-symbols=ignore-all", "-lpthread", "-o", program], check=True)

        def start(*args):
            run = subprocess.run([program, *need, *args], capture_output=True, text=True, timeout=20)
            return run.returncode, run.stdout, run.stderr

        code, out, err = start("--max-ctx", "4096")
        assert "engine 4096" in out, (source, out, err)
        for args in (["--max-context", "4096"], ["--max-ctx", "4096", "8192"], ["--max-ctx=4096"]):
            code, out, err = start(*args)
            assert code == 1 and "engine" not in out and "unknown option" in err, (source, args, code, out, err)
print("unknown options passed")
