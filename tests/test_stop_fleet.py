"""An explicit stop target must never fall back to the default cluster."""
from pathlib import Path
import shutil
import subprocess as sp
import tempfile

engines = Path(__file__).resolve().parents[1] / "engines"


def fleet(path, prefix):
    path.write_text("WORLD_SIZE=4\nBIN_DIR=bin\nLOG_DIR=log\nSERVICE_DIR=run\n" +
                    "".join(f"RANK{i}_SSH={prefix}{i}\nRANK{i}_WEIGHTS=w{i}\n" for i in range(4)))


with tempfile.TemporaryDirectory() as folder:
    tmp = Path(folder)
    env = dict(HOME=folder, PATH=f"{folder}:/usr/bin:/bin")
    log = tmp / "targets"
    for name in ("ssh", "pkill", "docker", "scp", "sleep"):
        stub = tmp / name
        stub.write_text('#!/bin/bash\n'
                        'if [[ ${!#} == *pkill* || ${!#} == *killall* ]]; then\n'
                        '    echo "${@: -2:1}" >> "$HOME/targets"\nfi\n')
        stub.chmod(0o700)
    (tmp / "curl").write_text("#!/bin/sh\nexit 1\n")
    (tmp / "curl").chmod(0o700)
    fleet(tmp / "fleet.conf", "default")
    chosen = tmp / "other fleet.conf"
    fleet(chosen, "chosen")
    (tmp / "scripts").mkdir()
    for family, name in (("ergo", "ergospark"), ("kimi", "k3spark"), ("muse", "musespark")):
        shutil.copy(engines / family / name, tmp / name)
        shutil.copy(engines / family / "scripts/stop_cluster.sh", tmp / "scripts")
        for args, prefix in (([], "default"), (["--fleet", chosen], "chosen"),
                             (["--fleet", tmp / "missing"], None), (["--fleet"], None)):
            log.write_text("")
            result = sp.run(["bash", tmp / name, "stop", *args], cwd=tmp, env=env,
                            text=True, capture_output=True, timeout=5)
            targets = log.read_text().splitlines()
            assert (result.returncode == 0) == bool(prefix), (family, result.stderr)
            expected = [f"{prefix}{i}" for i in range(4)] if prefix else []
            assert targets == expected, (family, targets)
        print(f"{family} stop targets passed")

        if family == "kimi":
            continue  # has no restart
        # A restart can stop the old ranks inside the start script itself.
        shutil.copy(engines / family / "scripts/start_cluster.sh", tmp / "scripts/launch.sh")
        (tmp / "scripts/start_cluster.sh").write_text('printf "%s\\n" "$@" > "$HOME/started"\n'
                                                    'exec bash "$HOME/scripts/launch.sh" "$@" --no-wait\n')
        given = ["--model", "a model", "--fleet", str(chosen)]
        for args, prefix, started in ((given, "chosen", given), ([], "chosen", given),   # without options: those of the last start
                                      (["--model", "x"], "default", ["--model", "x"])):
            log.write_text("")
            result = sp.run(["bash", tmp / name, "restart", *args], cwd=tmp, env=env, text=True, capture_output=True, timeout=5)
            assert result.returncode == 0, (family, result.stderr)
            assert set(log.read_text().splitlines()) == {f"{prefix}{i}" for i in range(4)}, (family, args, log.read_text())
            assert (tmp / "started").read_text().splitlines() == started, (family, args)
        (tmp / ".last_start_args").unlink()
        print(f"{family} restart targets passed")
