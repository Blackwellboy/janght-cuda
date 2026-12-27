"""A rejected restart must leave the current server and saved start intact."""
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

repo = Path(__file__).resolve().parents[3]

for launcher in ("janght-spark", "janght-rtxpro"):
    with tempfile.TemporaryDirectory() as folder:
        home = Path(folder)
        pack = home / "my pack"
        pack.mkdir()
        rank = pack / "rank0.ds41j"
        rank.touch()
        (pack / "tokenizer.json").write_text("{}")
        (home / "libds41j.so").touch()
        server = home / "cargo-target/release/janght-serve"
        server.parent.mkdir(parents=True)
        subprocess.run(["cc", "-x", "c", "-", "-o", server], check=True, input=b"""
#include <stdio.h>
#include <unistd.h>
int main(void) { puts("loaded"); fflush(stdout); for (;;) pause(); }
""")
        for tool, body in {
            "nvidia-smi": "echo 0",
            "timeout": "exit 1",  # free port
            "ssh": "exit 1",
            "curl": 'grep -q loaded "$HOME/janght-serve.log"',
        }.items():
            path = home / tool
            path.write_text("#!/bin/sh\n" + body + "\n")
            path.chmod(0o700)
        env = dict(HOME=folder, PATH=f"{folder}:/usr/bin:/bin", DS41J_STATE_DIR=folder,
                   DS41J_BUILD_DIR=folder, DS41J_MODELS_ROOT=folder)

        def run(*args, ok=True):
            r = subprocess.run(["bash", repo / launcher, *args], cwd=home, env=env,
                               text=True, capture_output=True, timeout=25)
            assert (r.returncode == 0) == ok, (launcher, args, r.stdout, r.stderr)
            return r.stdout if ok else r.stderr

        def current_pid():
            status = run("status")
            match = re.search(r"RUNNING \(PID (\d+)", status)
            assert match, (launcher, status)
            return match[1]

        try:
            run("start", "--profile", "1x-1.4", "--model", pack.name)
            old = current_pid()
            assert "--model" in run("restart", "--model", "missing", ok=False)
            assert current_pid() == old
            run("reload", "--help")
            assert current_pid() == old
            rank.rename(pack / "away")
            run("restart", ok=False)
            assert current_pid() == old
            (pack / "away").rename(rank)
            run("restart")
            assert current_pid() != old and not Path("/proc", old, "exe").exists()
            old = current_pid()
            run("restart", "--profile", "1x-1.4", "--pack", rank, "--pid-file", home / "other.pid")
            assert not Path("/proc", old, "exe").exists(), "a new PID file left the old server running"
            run("restart", "--profile", "1x-1.4", "--pack", rank, "--pid-file", home / "other.pid")
            run("stop", "--pid-file", home / "other.pid")
            run("start", "--profile", "1x-1.4", "--pack", rank)
            if launcher == "janght-spark":
                # A change to one of the bundled engines still ends this server first.
                old = current_pid()
                scripts = shutil.copytree(repo / "engines/ds41j/scripts", home / "engines/ds41j/scripts")
                other = home / "engines/ergo/ergospark"
                other.parent.mkdir()
                other.write_text(f'#!/bin/sh\ntest ! -e /proc/{old}/exe && echo "ergo $1"\n')
                other.chmod(0o700)
                r = subprocess.run(["bash", scripts / launcher, "restart", "--profile", "4x-ergo"], cwd=home,
                                   env=env, text=True, capture_output=True, timeout=25)
                assert r.returncode == 0 and "ergo up" in r.stdout, ("both engines running", r.stdout, r.stderr)
        finally:
            run("stop")
        print(launcher, "rejected and successful restarts passed")
