"""Check both four-rank launchers before giving up the running DS41J server."""
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

repo = Path(__file__).resolve().parents[3]
with tempfile.TemporaryDirectory() as folder:
    home = Path(folder)
    shutil.copy(repo / "janght-spark", home)
    shutil.copytree(repo / "engines/ds41j/scripts", home / "engines/ds41j/scripts")
    for family, cli in (("ergo", "ergospark"), ("kimi", "k3spark")):
        target = home / "engines" / family
        (target / "scripts").mkdir(parents=True)
        shutil.copy(repo / "engines" / family / cli, target)
        shutil.copy(repo / "engines" / family / "scripts/start_cluster.sh", target / "scripts")
        (target / "fleet.conf").write_text("BIN_DIR=bin\nLOG_DIR=log\nSERVICE_DIR=run\n" +
            "".join(f"RANK{i}_SSH={i}\nRANK{i}_WEIGHTS=w{i}\n" for i in range(4)))

    (home / "libds41j.so").touch()
    (home / "rank0.ds41j").touch()
    subprocess.run(["cc", "-x", "c", "-", "-o", home / "janght-serve"], check=True,
                   input=b"#include <unistd.h>\nint main(void) { alarm(45); for (;;) pause(); }\n")
    for tool, body in {
        "ssh": r'''rank=${@: -2:1}
[[ $rank != "$OFFLINE" ]] || exit 255
case "${!#}" in
    *pkill*|*setsid*|*nohup*)
        [[ ! -e /proc/$OLD/exe ]] || echo overlap >> "$HOME/actions"
        echo "$rank" >> "$HOME/actions" ;;
    *"IPC server listening"*) echo 1 ;;
esac''',
        "nvidia-smi": "echo 0", "curl": '[[ -z "$OLD" || $(wc -l < "$HOME/actions") -gt 4 ]]', "timeout": "exit 1", "scp": "exit 0",
    }.items():
        (home / tool).write_text("#!/bin/bash\n" + body + "\n")
        (home / tool).chmod(0o700)
    env = dict(HOME=folder, PATH=f"{folder}:/usr/bin:/bin", DS41J_BUILD_DIR=folder, DS41J_STATE_DIR=folder)

    def run(*args, **extra):
        return subprocess.run(["bash", "janght-spark", *args], cwd=home, env=dict(env, **extra),
                              text=True, capture_output=True, timeout=10)

    actions = home / "actions"
    errors = []
    try:
        for command, profile in (("restart", "4x-ergo"), ("reload", "4x-kimi")):
            started = run("start", "--profile", "1x-1.4", "--model", folder)
            assert started.returncode == 0, started.stderr
            old = re.search(r"RUNNING \(PID (\d+)", run("status").stdout)[1]
            actions.write_text("")
            switch = (command, "--profile", profile, "--model", "new model")
            for args, missing in ((switch, "3"), (switch[:3], "")):
                failed = run(*args, OLD=old, OFFLINE=missing)
                assert failed.returncode, failed.stdout
                if not Path("/proc", old, "exe").exists() or actions.read_text():
                    errors.append((profile, args, actions.read_text()))
                    break
            actions.write_text("")
            # Both engines also accept the model directory from the environment.
            if command == "reload":
                success = run(*switch[:3], OLD=old, MODEL_DIR="new model")
            else:
                success = run(*switch, OLD=old)
            assert success.returncode == 0 and "READY" in success.stdout, success.stderr
            assert not Path("/proc", old, "exe").exists()
            assert sorted(actions.read_text().splitlines()) == list("000112233"), actions.read_text()
    finally:
        run("stop")
    assert not errors, errors
    print("Both switches preserved the old server on failure and stopped it before a healthy launch")
