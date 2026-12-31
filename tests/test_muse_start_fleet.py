"""Check every rank a Muse start needs before stopping any, and still allow a smaller restart."""
from pathlib import Path
import shutil
import subprocess
import tempfile

engine = Path(__file__).resolve().parents[1] / "engines/muse"
with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    shutil.copy(engine / "musespark", root)
    (root / "scripts").mkdir()
    for script in ("start_cluster.sh", "stop_cluster.sh"):
        shutil.copy(engine / "scripts" / script, root / "scripts")
    for name, body in {
        "ssh": r'''rank=${@: -2:1}
cmd=${!#}
[[ $rank != "$MISSING" ]] || exit 255
case "$cmd" in
    *pkill*) echo "stop $rank" >> "$HOME/log" ;;
    *setsid*) echo "start $rank" >> "$HOME/log" ;;
esac''',
        "scp": "exit 0", "curl": 'grep -q "^start " "$HOME/log"', "sleep": "exit 0", "pkill": "exit 1",
    }.items():
        (root / name).write_text("#!/bin/bash\n" + body + "\n")
        (root / name).chmod(0o700)

    log = root / "log"
    model = ["--model", "model"]
    for size in (2, 4):
        (root / "fleet.conf").write_text(f"WORLD_SIZE={size}\n" + "".join(
            f"RANK{i}_SSH={i}\nRANK{i}_PEER_IP={i}\nRANK{i}_VERBS=v{i}\n" for i in range(size)))

        def run(cmd, args, missing="", tp=size, stops=size):
            log.write_text("")
            result = subprocess.run(["bash", "musespark", cmd, *args], cwd=root,
                                    env=dict(HOME=folder, PATH=folder + ":/usr/bin:/bin", MISSING=missing),
                                    text=True, capture_output=True, timeout=5)
            events = log.read_text().splitlines()
            if missing and tp <= int(missing) < stops:
                stops -= 1  # An unused rank that is offline is only mentioned.
                assert missing in result.stderr
            if missing and int(missing) < tp:
                assert result.returncode and not events, (cmd, args, events, result.stderr)
                assert missing in result.stderr
            else:
                assert result.returncode == 0 and "READY" in result.stdout, result.stderr
                assert sorted(events[:stops]) == [f"stop {i}" for i in range(stops)], events
                assert events[stops:] == [f"start {i}" for i in range(1, tp)] + ["start 0", "start 0"]

        for cmd, args in (("start", model), ("restart", [])):
            run(cmd, args, missing=str(size - 1))
            run(cmd, args)
        # A restart stops old workers too, if it can reach them. A plain start only touches the selected ranks.
        single = model + ["--tp", "1"]
        run("restart", single, missing=str(size - 1), tp=1)
        run("restart", single, tp=1)
        run("start", single, missing=str(size - 1), tp=1, stops=1)
    print("Muse starts, saved restarts and smaller fleets passed")
