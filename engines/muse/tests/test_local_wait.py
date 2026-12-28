"""Blocking local start succeeds only on health, even if both children stay alive."""
from pathlib import Path
import shutil
import subprocess
import tempfile

engine = Path(__file__).resolve().parents[1]
for ready_at, opts in ((2, []), (90, []), (91, ["--no-wait"]), (91, [])):
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        (root / "scripts").mkdir()
        (root / "build").mkdir()
        shutil.copy(engine / "musespark", root)
        shutil.copy(engine / "scripts/start_cluster.sh", root / "scripts")
        for name, body in {
            "curl": 'echo poll >> "$HOME/polls"\ntest "$(wc -l < "$HOME/polls")" -ge "$READY_AT"',
            "setsid": 'while test -d "$HOME"; do /bin/sleep 0.05; done',
            "sleep": "exit 0", "pgrep": "exit 1", "pkill": "exit 0",
            "build/muse_server": "exit 0", "python": "exit 0",
        }.items():
            (root / name).write_text("#!/bin/sh\n" + body + "\n")
            (root / name).chmod(0o700)

        polls = root / "polls"
        polls.touch()
        env = dict(HOME=folder, PATH=f"{folder}:/usr/bin:/bin", READY_AT=str(ready_at),
                   PYTHON_BIN=str(root / "python"), LOG_DIR=folder, RUN_DIR=folder)
        result = subprocess.run(["bash", "musespark", "start", "--local", "--model", folder, *opts],
                                cwd=root, env=env, timeout=10, text=True, capture_output=True)
        assert len(polls.read_text().splitlines()) == (0 if opts else min(ready_at, 90))
        assert ("API READY" in result.stdout) == (ready_at <= 90)
        for name in ("rank0", "http"):
            pid = (root / f"{name}.pid").read_text().strip()
            assert Path("/proc", pid, "exe").exists(), (name, result.stderr)
        assert (result.returncode == 0) == (ready_at <= 90 or bool(opts)), (result.returncode, result.stderr)
print("Local delayed readiness, final poll, no-wait and timeout passed")
