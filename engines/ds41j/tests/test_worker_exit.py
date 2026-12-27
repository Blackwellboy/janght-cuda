"""Linux CPU test. A stop, and a new start, wait for an engine that is already on its way out."""
import ctypes
import json
import os
from pathlib import Path
import select
import subprocess as sp
import sys
import tempfile
import time

scripts = Path(__file__).resolve().parents[1] / "scripts"
guard = scripts / "spark_pid.py"
# Its engines become our children, so ended ones can be collected in a container too.
ctypes.CDLL(None).prctl(36, 1, 0, 0, 0)  # PR_SET_CHILD_SUBREAPER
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
    alarm(60);
    signal(SIGTERM, on_term);
    while (!term && access("leave", F_OK)) usleep(5000);
    pthread_t t;
    pthread_create(&t, NULL, rest, argv[argc - 1]);
    syscall(SYS_exit, 0);
}
"""


def run(d, *args):
    return sp.run([sys.executable, guard, *args], cwd=d, text=True, capture_output=True, timeout=60)


def begin(d, record, rank, seconds, leave=True):
    """Starts an engine that needs some seconds to end, and lets it begin to."""
    (d / "leave").unlink(missing_ok=True)
    pid = int(run(d, "start", record, rank, d / "log", d / "worker", "--rank", rank, "--pack", "x", seconds).stdout)
    if leave:
        (d / "leave").touch()
        while Path(f"/proc/{pid}/exe").exists():
            time.sleep(.01)
    return pid


def stop(d, seconds, before):
    """Returns the stop's result, how long it took and whether the worker was gone after it."""
    pid = begin(d, "w.pid", "1", seconds, before != "running")
    fd = os.pidfd_open(pid)
    if before == "gone":
        os.waitpid(pid, 0)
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
    # A look at the status keeps the record of an engine that is still ending.
    pid = begin(d, "w.pid", "1", "1")
    seen = run(d, "status", "w.pid", "1", d / "worker"), (d / "w.pid").exists()
    os.waitpid(pid, 0)
    after = run(d, "status", "w.pid", "1", d / "worker"), (d / "w.pid").exists()
    ok = seen[0].stdout == f"{pid}\n" and seen[1] and after[0].returncode == 1 and not after[1]
    failed += not ok
    print("ok" if ok else "FAIL", "status of an ending engine")
    # So a start waits for it, here with a new engine that looks for the old one's second thread.
    serve = d / "cargo-target/release/janght-serve"
    serve.parent.mkdir(parents=True)
    serve.write_text("#!/bin/sh\n[ $(ls /proc/$OLD/task | wc -l) -lt 2 ] || touch $HOME/both\ntouch $HOME/started\n")
    serve.chmod(0o755)
    for name in ("libds41j.so", "rank0.ds41j", "tokenizer.json"):
        (d / name).touch()
    pid = begin(d, "janght-serve.pid", "0", "2")
    env = dict(HOME=tmp, PATH="/usr/bin:/bin", DS41J_BUILD_DIR=tmp, DS41J_STATE_DIR=tmp, OLD=str(pid))
    r = sp.run(["bash", scripts / "janght-spark", "start", "--foreground", "--profile", "1x-1.4", "--pack", d / "rank0.ds41j",
                "--tokenizer", d / "tokenizer.json"], cwd=d, env=env, text=True, capture_output=True, timeout=60)
    ok = (d / "started").exists() and not (d / "both").exists()
    failed += not ok
    print("ok" if ok else "FAIL", "start after an ending engine", "" if ok else r.stdout + r.stderr)
    # Another process under the same number is still left alone.
    other = sp.Popen(["sleep", "30"])
    (d / "w.pid").write_text(json.dumps({"pid": other.pid, "rank": "1", "exe": str(d / "worker"), "start": 1, "boot": "x"}))
    r = run(d, "stop", "w.pid", "1", d / "worker")
    ok = other.poll() is None and "Cannot verify" in r.stderr
    other.kill(); other.wait()
    print("ok" if ok else "FAIL", "unrelated process left alone")
    sys.exit(failed or not ok)
