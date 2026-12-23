"""Exercise the four-Spark launcher with local children and fake SSH (CPU only)."""
import ctypes
import os
from pathlib import Path
import shutil
import subprocess as sp
import tempfile
import time

HOSTS = ("fake1", "fake2", "fake3")


def test(d, mode):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    root = d / "engines/ds41j/scripts"
    root.mkdir(parents=True)
    for name in ("janght-spark", "spark_pid.py"):
        shutil.copy(scripts / name, root)
    (d / "scripts").mkdir()
    (d / "scripts/discover_sparks.sh").touch()
    for name in ("libds41j.so", "rank0.ds41j", "rank1.ds41j", "rank2.ds41j", "rank3.ds41j"):
        (d / name).touch()
    for name, body in {
        "nvidia-smi": "exit 0",
        "curl": 'test ! -e "$HOME/unhealthy"',
        "sleep": "exec /bin/sleep 0.01",
        "seq": "echo 1 2",
        # Each fake host keeps its worker PID files in its own folder.
        "ssh": r'''set -eu
cmd="${!#}"
host=""
for a in "$@"; do [[ "$a" == fake[123] ]] && host="$a"; done
[[ -n "$host" && "$cmd" == *"/tmp/ds41j_worker_r"* ]]
mkdir -p "$HOME/$host"
if [[ "$cmd" == *"--pack"* ]]; then
    echo "start $host" >> "$HOME/events"
    [[ ! -e "$HOME/nostart-$host" ]] || exit 255
else
    echo "stop $host" >> "$HOME/events"
    [[ ! -e "$HOME/offline-$host" ]] || exit 255
fi
exec bash -c "${cmd//\/tmp\/ds41j_worker_r/$HOME\/$host\/ds41j_worker_r}"''',
    }.items():
        tool = d / name
        tool.write_text("#!/bin/bash\n" + body + "\n")
        tool.chmod(0o700)
    head, worker = d / "janght-serve", d / "ds41j_worker"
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
    start = ["start", "--profile", "4x-native", "--rank-hosts", ",".join(HOSTS),
             "--peers", "a:1,b:1,c:1,d:1", "--pack", str(d / "rank0.ds41j")]
    record = d / ".last_peer"

    def cli(*args):
        return sp.run(["bash", root / "janght-spark", *args], env=env, cwd=d, text=True,
                      capture_output=True, timeout=10)

    def events():
        p = d / "events"
        return p.read_text().splitlines() if p.exists() else []

    def workers():
        return sorted(d.glob("fake*/ds41j_worker_r*.pid"))

    def alive(pid):
        return Path(f"/proc/{pid}/exe").exists()

    def stopped(pid):
        for _ in range(200):
            if not alive(pid):
                return True
            time.sleep(.01)
        return False

    if mode == "ok":
        r = cli(*start)
        assert r.returncode == 0, r.stderr
        lines = record.read_text().splitlines()
        assert [l.split("\t")[:2] for l in lines] == [[h, str(i + 1)] for i, h in enumerate(HOSTS)]
        assert len({l.split("\t")[2] for l in lines}) == 1
        assert len(workers()) == 3
        # One Spark can't be reached: the other two stop, its line stays.
        (d / "offline-fake2").touch()
        r = cli("stop")
        assert r.returncode and "Stopped." not in r.stdout
        assert [l.split("\t")[0] for l in record.read_text().splitlines()] == ["fake2"]
        assert [p.parent.name for p in workers()] == ["fake2"]
        assert cli(*start).returncode and events().count("start fake1") == 1, "started over a live worker"
        (d / "offline-fake2").unlink()
        assert cli("stop").returncode == 0 and not record.exists() and not workers()
        print("4x start, partial stop, retry passed")
    elif mode == "nostart":
        # Rank 2 fails to start: rank 1 (already running) is stopped, nothing is left behind.
        (d / "nostart-fake2").touch()
        r = cli(*start)
        assert r.returncode and "READY" not in r.stdout
        assert "start fake3" not in events() and "stop fake1" in events()
        assert not record.exists() and not workers()
        print("4x failed worker start rolled back")
    elif mode == "unhealthy":
        # The server never answers: all three workers are stopped.
        (d / "unhealthy").touch()
        shutil.copy("/usr/bin/false", head)
        r = cli(*start)
        assert r.returncode and "READY" not in r.stdout
        assert sorted(e for e in events() if e.startswith("stop")) == [f"stop {h}" for h in HOSTS]
        assert not record.exists() and not workers()
        print("4x failed server start rolled back")
    elif mode == "legacy":
        # A record written by the old launcher: one host per line, plain PID files.
        assert cli(*start).returncode == 0
        for i, f in enumerate(sorted(workers(), key=lambda p: p.parent.name)):
            import json
            pid = json.loads(f.read_text())["pid"]
            f.unlink()
            (f.parent / f"ds41j_worker_r{i + 1}.pid").write_text(f"{pid}\n")
            os.utime(f.parent / f"ds41j_worker_r{i + 1}.pid", (time.time() + 5,) * 2)
        record.write_text("".join(h + "\n" for h in HOSTS))
        pids = [int(p.read_text()) for p in workers()]
        assert cli("stop").returncode == 0 and not record.exists()
        assert all(stopped(p) for p in pids)
        print("4x legacy record stopped")


def run(mode):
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
    for mode in ("ok", "nostart", "unhealthy", "legacy"):
        run(mode)
