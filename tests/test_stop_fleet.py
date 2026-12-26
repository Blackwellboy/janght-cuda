"""An explicit stop target must never fall back to the default cluster."""
from pathlib import Path
import shutil
import subprocess as sp
import tempfile

engines = Path(__file__).resolve().parents[1] / "engines"


def fleet(path, prefix):
    path.write_text("".join(f"RANK{i}_SSH={prefix}{i}\n" for i in range(4)))


with tempfile.TemporaryDirectory() as folder:
    tmp = Path(folder)
    env = dict(HOME=folder, PATH=f"{folder}:/usr/bin:/bin")
    log = tmp / "targets"
    for name in ("ssh", "pkill", "docker"):
        stub = tmp / name
        stub.write_text('#!/bin/bash\necho "${@: -2:1}" >> "$HOME/targets"\n')
        stub.chmod(0o700)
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
