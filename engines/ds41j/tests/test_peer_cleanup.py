"""Exercise the two-rank launcher with local children and fake SSH."""
import ctypes
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import tempfile
import time


def test(d, mode):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    root = d / "engines/ds41j/scripts"
    root.mkdir(parents=True)
    for name in ("janght-spark", "spark_pid.py"):
        if (scripts / name).exists():
            shutil.copy(scripts / name, root)
    (d / "scripts").mkdir()
    (d / "scripts/discover_sparks.sh").touch()
    for name in ("libds41j.so", "rank0.ds41j", "rank1.ds41j"):
        (d / name).touch()
    for name, body in {
        "nvidia-smi": "exit 0",
        "curl": """if [[ -e "$HOME/change" ]]; then
    mv "$HOME/.last_peer" "$HOME/original"
    printf 'fake\t1\t%s\n' "$(cat /proc/sys/kernel/random/uuid)" > "$HOME/.last_peer"
    mv "$HOME/change" "$HOME/changed"
fi
test ! -e "$HOME/unhealthy" """,
        "sleep": "exec /bin/sleep 0.01",
        "seq": "echo 1 2",
        "ssh": r'''set -eu
cmd="${!#}"
[[ "$*" == *" fake "* && "$cmd" == *"/tmp/ds41j_worker_r1"* ]]
if [[ "$cmd" == *"--pack"* ]]; then
    echo start >> "$HOME/events"
else
    echo stop >> "$HOME/events"
    [[ ! -e "$HOME/offline" ]] || exit 255
fi
exec bash -c "${cmd//\/tmp\/ds41j_worker_r1/$HOME\/ds41j_worker_r1}"'''
    }.items():
        tool = d / name
        tool.write_text("#!/bin/bash\n" + body + "\n")
        tool.chmod(0o700)
    head = d / "janght-serve"
    worker = d / "ds41j_worker"
    sp.run(["cc", "-x", "c", "-", "-o", worker], check=True, text=True,
           input="""#include <unistd.h>
#include <stdlib.h>
int main(void) {
    alarm(30);
    if (chdir(getenv("HOME"))) return 1;
    while (access("finish", F_OK)) usleep(10000);
    return 0;
}""")
    shutil.copy(worker, head)
    env = dict(HOME=str(d), DS41J_STATE_DIR=str(d), DS41J_BUILD_DIR=str(d),
               PATH=f"{d}:/usr/bin:/bin", CUDA_VISIBLE_DEVICES="")
    start = ["start", "--profile", "2x-3.0", "--peer", "fake", "--peers", "a,b",
             "--pack", str(d / "rank0.ds41j")]
    peer = d / ".last_peer"
    offline = d / "offline"

    def cli(*args):
        return sp.run(["bash", root / "janght-spark", *args], env=env, cwd=d, text=True,
                      capture_output=True, timeout=6)

    def alive(pid):
        return Path(f"/proc/{pid}/exe").exists()

    def stopped(pid):
        for _ in range(100):
            if not alive(pid):
                return True
            time.sleep(.01)
        return False

    if mode:
        (d / "unhealthy").touch()
        if mode == "exec":
            head.write_text("invalid executable")
        elif mode in ("exit", "offline"):
            shutil.copy("/usr/bin/false", head)
        if mode == "offline":
            offline.touch()
        if mode == "changed":
            (d / "change").touch()
        failed = cli(*start)
        assert failed.returncode and "READY in" not in failed.stdout
        actions = (d / "events").read_text().splitlines()
        print(mode, "actions", actions, "record retained", peer.exists())
        if mode == "changed":
            assert actions == ["start"] and peer.exists()
            (d / "original").replace(peer)
            assert cli("stop").returncode == 0
        else:
            assert actions == ["start", "stop"]
        if mode == "offline":
            assert peer.exists()
            offline.unlink()
            assert cli("stop").returncode == 0
        assert not peer.exists() and not list(d.glob("ds41j_worker_r1*.pid"))
        for pid in Path(f"/proc/self/task/{os.getpid()}/children").read_text().split():
            assert stopped(pid), "child still running"
        return

    assert cli(*start).returncode == 0
    name, = d.glob("ds41j_worker_r1*.pid")
    saved = peer.read_bytes()
    record = json.loads(name.read_text())
    pid = record["pid"] if isinstance(record, dict) else record
    assert alive(pid)
    offline.touch()
    failed = cli("stop")
    print("SSH failure", failed.returncode, "retained", peer.exists(), "live", alive(pid))
    assert failed.returncode and "Stopped." not in failed.stdout and peer.read_bytes() == saved
    for action in ("start", "restart"):
        assert cli(action, *start[1:]).returncode and peer.read_bytes() == saved
    assert alive(pid) and name.exists() and (d / "events").read_text().count("start") == 1
    offline.unlink()
    assert cli("stop").returncode == 0 and stopped(pid)
    assert not name.exists() and not peer.exists()


def run(mode):
    # Reap only our own children, including launcher grandchildren.
    assert ctypes.CDLL(None).prctl(36, 1, 0, 0, 0) == 0
    with tempfile.TemporaryDirectory() as path:
        try:
            test(Path(path), mode)
        finally:
            (Path(path) / "finish").touch()
            while True:
                try:
                    os.wait()
                except ChildProcessError:
                    break

if __name__ == "__main__":
    for mode in ("", "exec", "exit", "timeout", "offline", "changed"):
        run(mode)
