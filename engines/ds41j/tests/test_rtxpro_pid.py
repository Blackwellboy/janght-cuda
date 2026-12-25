"""Linux CPU test. janght-rtxpro only signals its own server, never a program that got its old PID."""
import os
from pathlib import Path
import shutil
import subprocess as sp
import tempfile
import time

script = Path(__file__).resolve().parents[1] / "scripts/janght-rtxpro"

with tempfile.TemporaryDirectory() as folder:
    tmp = Path(folder)
    server, pid_file = tmp / "cargo-target/release/janght-serve", tmp / "janght-serve.pid"
    server.parent.mkdir(parents=True)
    source = b"#include <unistd.h>\nint main(void) { for (;;) pause(); }\n"
    sp.run(["cc", "-x", "c", "-", "-o", server], check=True, input=source)
    for name in ("libds41j.so", "rank0.ds41j"):
        (tmp / name).touch()
    for name in ("curl", "nvidia-smi"):
        (tmp / name).write_text("#!/bin/sh\nexit 0\n")
        (tmp / name).chmod(0o700)
    env = dict(PATH=f"{tmp}:/usr/bin:/bin", HOME=folder, DS41J_BUILD_DIR=folder, DS41J_MODELS_ROOT=folder)

    def cli(*args):
        run = sp.run(["bash", script, *args], env=env, text=True, capture_output=True, timeout=30)
        assert run.returncode == 0, (run.stdout, run.stderr)
        return run.stdout

    def alive(pid):
        return Path(f"/proc/{pid}/exe").exists()

    start = ("start", "--profile", "1x-1.4", "--pack", str(tmp / "rank0.ds41j"))
    pids = []
    other = sp.Popen(["sleep", "60"])
    try:
        for command in (("status",), ("stop",), start):
            pid_file.write_text(f"{other.pid}\n")
            text = cli(*command)
            assert other.poll() is None, f"{command[0]} killed an unrelated program"
            assert command[0] != "status" or "RUNNING" not in text
        pids.append(int(pid_file.read_text()))
        assert "RUNNING" in cli("status")
        # A rebuild replaces the file of the running server. It is still ours.
        shutil.copy(server, tmp / "new")
        os.replace(tmp / "new", server)
        assert "RUNNING" in cli("status")
        cli(*start)
        pids.append(int(pid_file.read_text()))
        assert not alive(pids[0]) and alive(pids[1])
        cli("stop")
        assert not alive(pids[1]) and not pid_file.exists()
    finally:
        other.kill()
        for pid in pids:
            if alive(pid):
                os.kill(pid, 9)
print("rtxpro PID file passed")
