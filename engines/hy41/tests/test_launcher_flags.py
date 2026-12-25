#!/usr/bin/env python3
"""CPU test: hy41spark start / bench give the workers the switches that rank 0 gets.
A worker with Engram on next to a rank 0 with --no-engram waits forever in the owner exchange at startup.
ssh and the engine programs are stand-ins that only write down their arguments.

    python3 tests/test_launcher_flags.py"""
import os, pathlib, subprocess as sp, tempfile

script = pathlib.Path(__file__).resolve().parents[1] / "scripts/hy41spark"
SWITCHES = ("--no-engram", "--no-dfly2", "--no-fuse012")

# The programs skip switches they don't know, so each of them has to know all three.
for name in ("server/hy41_server.cpp", "hy41_bench.cpp", "hy41_worker.cpp"):
    text = (script.parents[1] / "src" / name).read_text()
    for s in SWITCHES:
        assert f'a == "{s}"' in text, f"{name} does not know {s}"

with tempfile.TemporaryDirectory() as t:
    t = pathlib.Path(t)
    for name in ("ssh", "hy41_serve", "hy41_bench"):
        (t / name).write_text(f'#!/bin/sh\necho {name} "$@" >> {t}/log\n')
        (t / name).chmod(0o755)
    env = {**os.environ, "PATH": f"{t}:{os.environ['PATH']}", "HY41_BIN_DIR": str(t)}
    for cmd in ("start", "bench"):
        for tp in (2, 4):
            for given in ((), ("--no-engram",), SWITCHES):
                (t / "log").write_text("")
                sp.run(["bash", str(script), cmd, "--tp", str(tp), "--pack", "/p", *given], env=env, check=True, capture_output=True)
                lines = (t / "log").read_text().splitlines()
                ranks = [l for l in lines if "--pack" in l]
                assert len(ranks) == tp, lines
                for l in ranks:
                    got = tuple(s for s in SWITCHES if s in l.split())
                    assert got == given, f"{cmd} --tp {tp} {' '.join(given)}: a rank was started without them:\n{l}"
print("PASS")
