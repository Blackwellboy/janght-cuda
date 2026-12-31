"""A missing local model must leave the running server and its saved start alone."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

engine = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    (root / "scripts").mkdir()
    (root / "build").mkdir()
    (root / "good model").mkdir()
    for name in ("musespark", "scripts/start_cluster.sh", "scripts/stop_cluster.sh"):
        shutil.copy(engine / name, root / name)
    for name, body in {
        "ssh": 'case "$*" in *setsid*) touch "$HOME/launched" ;; esac', "scp": "exit 0",
        "pkill": 'echo "$*" >> "$HOME/stops"', "pgrep": "exit 1", "sleep": "exit 0",
        "curl": 'test ! -f "$HOME/fleet.conf" || test -f "$HOME/launched"',
        "setsid": "exit 0", "build/muse_server": "exit 0", "python": "exit 0",
    }.items():
        (root / name).write_text("#!/bin/sh\n" + body + "\n")
        (root / name).chmod(0o700)

    def run(*args):
        return subprocess.run(["bash", *args], cwd=root, timeout=5, text=True, capture_output=True,
                              env=dict(HOME=folder, RUN_DIR=folder, LOG_DIR=folder,
                                       PATH=f"{folder}:/usr/bin:/bin", PYTHON_BIN=str(root / "python")))

    saved = root / ".last_start_args"
    record = root / "http.pid"
    stops = root / "stops"
    good = run("musespark", "start", "--local", "--model", "good model")
    assert good.returncode == 0 and "API READY" in good.stdout, good.stderr
    previous = saved.read_text()
    stops.write_text("")
    http = root / "scripts/muse_http_server.py"
    http.write_text("import time\ntime.sleep(30)\n")
    with subprocess.Popen([sys.executable, http, "--model-dir", "good model"]) as server:
        try:
            record.write_text(str(server.pid))
            for cmd in (["musespark", "start"], ["musespark", "restart"], ["scripts/start_cluster.sh"]):
                for option in ("--model", "--model-dir"):
                    result = run(*cmd, "--local", option, "missing")
                    assert server.poll() is None and not stops.read_text(), (cmd, stops.read_text())
                    assert result.returncode and "missing" in result.stderr, (cmd, result.stderr)
                    assert saved.read_text() == previous and record.read_text() == str(server.pid)
        finally:
            server.terminate()
            record.unlink(missing_ok=True)
    retry = run("musespark", "restart")
    assert retry.returncode == 0 and "good model" in retry.stdout, retry.stderr
    # A remote model need not be installed here, even if its API name looks like a flag.
    (root / "fleet.conf").write_text("RANK0_SSH=0\n")
    stops.write_text("")
    for cmd in ("start", "restart"):
        (root / "launched").unlink(missing_ok=True)
        remote = run("musespark", cmd, "--model", "remote", "--model-name", "--local")
        assert remote.returncode == 0 and "READY" in remote.stdout, remote.stderr
        assert not stops.read_text(), "a cluster " + cmd + " stopped the local server"
    print("Missing local model left the server and its saved restart intact")
