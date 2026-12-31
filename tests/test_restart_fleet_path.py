"""A saved restart must stop and launch the original fleet from any directory."""
from pathlib import Path
import shutil
import subprocess
import tempfile

engines = Path(__file__).resolve().parents[1] / "engines"
wrong = []
for family in ("muse", "ergo"):
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        cli = root / (family + "spark")
        shutil.copy(engines / family / cli.name, cli)
        (root / "scripts").mkdir()
        for script in ("start_cluster.sh", "stop_cluster.sh"):
            shutil.copy(engines / family / "scripts" / script, root / "scripts")
        for tool, body in {
            "ssh": r'''case "${!#}" in
    *pkill*) echo "stop ${@: -2:1}" >> "$HOME/actions" ;;
    *setsid*) echo "start ${@: -2:1}" >> "$HOME/actions" ;;
    *"IPC server listening"*) echo 1 ;;
esac''',
            "scp": "exit 0", "curl": 'grep -q "^start " "$HOME/actions"', "sleep": "exit 0",
        }.items():
            (root / tool).write_text("#!/bin/bash\n" + body + "\n")
            (root / tool).chmod(0o700)

        for group in ("first", "other"):
            (root / group).mkdir()
            (root / group / "my fleet").write_text(
                "WORLD_SIZE=4\nBIN_DIR=bin\nLOG_DIR=log\nSERVICE_DIR=run\n" +
                "".join(f"RANK{i}_SSH={group}{i}\nRANK{i}_WEIGHTS=w{i}\n" for i in range(4)))

        actions = root / "actions"
        for where, args in (("first", ["start", "--model", "my model", "--fleet", "my fleet"]),
                            ("other", ["restart"])):
            actions.write_text("")
            result = subprocess.run(["bash", cli, *args], cwd=root / where, timeout=5,
                                    env=dict(HOME=folder, PATH=f"{folder}:/usr/bin:/bin"),
                                    text=True, capture_output=True)
            assert result.returncode == 0 and "READY" in result.stdout, result.stderr
            seen = set(actions.read_text().splitlines())
            if seen != {f"{action} first{i}" for action in ("stop", "start") for i in range(4)}:
                wrong.append((family, args, seen))

assert not wrong, wrong
print("Both restarts used the original fleet")
