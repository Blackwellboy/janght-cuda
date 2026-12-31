"""Ergo start and restart must leave the cluster alone if a rank is offline."""
from pathlib import Path
import shutil
import subprocess
import tempfile

engine = Path(__file__).resolve().parents[1] / "engines/ergo"
with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    shutil.copy(engine / "ergospark", root)
    (root / "scripts").mkdir()
    for script in ("start_cluster.sh", "stop_cluster.sh"):
        shutil.copy(engine / "scripts" / script, root / "scripts")
    (root / "fleet.conf").write_text("BIN_DIR=bin\nLOG_DIR=log\nSERVICE_DIR=run\n" +
        "".join(f"RANK{i}_SSH={i}\nRANK{i}_WEIGHTS=w{i}\n" for i in range(4)))
    for name, body in {
        "ssh": r'''rank=${@: -2:1}
cmd=${!#}
[[ $rank != "$MISSING" ]] || exit 255
case "$cmd" in
    *pkill*) echo "stop $rank" >> "$HOME/log" ;;
    *setsid*) echo "start $rank" >> "$HOME/log" ;;
    *"IPC server listening"*) echo 1 ;;
esac''',
        "scp": "exit 0", "curl": 'grep -q "^start " "$HOME/log"', "sleep": "exit 0",
    }.items():
        (root / name).write_text("#!/bin/bash\n" + body + "\n")
        (root / name).chmod(0o700)

    log = root / "log"
    for cmd, args in (("start", ["--model", "model"]), ("restart", [])):
        for missing in ("3", ""):
            log.write_text("")
            result = subprocess.run(["bash", "ergospark", cmd, *args], cwd=root,
                                    env=dict(HOME=folder, PATH=folder + ":/usr/bin:/bin", MISSING=missing),
                                    text=True, capture_output=True, timeout=5)
            events = log.read_text().splitlines()
            if missing:
                assert result.returncode and not events, (cmd, events, result.stderr)
                assert missing in result.stderr
            else:
                assert result.returncode == 0 and "READY" in result.stdout, result.stderr
                assert sorted(events[:4]) == [f"stop {i}" for i in range(4)]
                assert events[4:] == ["start 0", "start 1", "start 2", "start 3", "start 0"]
    print("Ergo start and saved restart passed with a missing rank and a complete fleet")
