"""Linux CPU test. A stop waits for a worker that is already on its way out."""
import json
import os
from pathlib import Path
import select
import subprocess as sp
import sys
import tempfile
import time

guard = Path(__file__).resolve().parents[1] / "scripts/spark_pid.py"
# The first thread ends, another one lives on: like an engine whose memory the
# kernel is still freeing, the process has no program path but is not gone.
worker = r"""
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/syscall.h>
#include <unistd.h>
static volatile sig_atomic_t term;
static void on_term(int s) { term = 1; }
static void *rest(void *seconds) { usleep(atof(seconds) * 1e6); _exit(0); }
int main(int argc, char **argv) {
    signal(SIGTERM, on_term);
    while (!term && access("leave", F_OK)) usleep(5000);
    pthread_t t;
    pthread_create(&t, NULL, rest, argv[argc - 1]);
    syscall(SYS_exit, 0);
}
"""


def run(d, *args):
    return sp.run([sys.executable, guard, *args], cwd=d, text=True, capture_output=True, timeout=60)


def stop(d, seconds, before):
    """Returns the stop's result, how long it took and whether the worker was gone after it."""
    (d / "leave").unlink(missing_ok=True)
    pid = int(run(d, "start", "w.pid", "1", d / "log", d / "worker", "--rank", "1", "--pack", "x", seconds).stdout)
    fd = os.pidfd_open(pid)
    proc = Path(f"/proc/{pid}")
    if before != "running":
        (d / "leave").touch()
        while (proc / "exe").exists() or before == "gone" and proc.exists():
            time.sleep(.01)
    t = time.monotonic()
    r = run(d, "stop", "w.pid", "1", d / "worker")
    gone = bool(select.select([fd], [], [], 0)[0])
    os.close(fd)
    return r, time.monotonic() - t, gone


with tempfile.TemporaryDirectory() as tmp:
    d = Path(tmp)
    sp.run(["cc", "-pthread", "-x", "c", "-", "-o", d / "worker"], check=True, input=worker, text=True)
    failed = 0
    for what, seconds, before in (("already stopping", "2", "leaving"),
                                  ("slow after SIGTERM", "7", "running"),
                                  ("already gone", "0", "gone")):
        r, took, gone = stop(d, seconds, before)
        ok = r.returncode == 0 and gone and "Cannot verify" not in r.stderr and not (d / "w.pid").exists()
        failed += not ok
        print(f"{'ok' if ok else 'FAIL'}: {what}: {took:.1f} s, worker {'gone' if gone else 'STILL THERE'}:",
              " | ".join((r.stdout + r.stderr).split("\n")).strip(" |"))
    # Another process under the same number is still left alone.
    other = sp.Popen(["sleep", "30"])
    (d / "w.pid").write_text(json.dumps({"pid": other.pid, "rank": "1", "exe": str(d / "worker"), "start": 1, "boot": "x"}))
    r = run(d, "stop", "w.pid", "1", d / "worker")
    ok = other.poll() is None and "Cannot verify" in r.stderr
    other.kill(); other.wait()
    print("ok" if ok else "FAIL", "unrelated process left alone")
    sys.exit(failed or not ok)
