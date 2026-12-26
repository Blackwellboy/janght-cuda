#!/usr/bin/env python3
"""A local restart must leave a configured remote fleet alone."""
from pathlib import Path
import shutil
import subprocess as sp
import tempfile

engine = Path(__file__).resolve().parents[1] / "engines/muse"
with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    shutil.copy(engine / "musespark", root)
    (root / "scripts").mkdir()
    shutil.copy(engine / "scripts/stop_cluster.sh", root / "scripts")
    (root / "fleet.conf").write_text("RUN_DIR=run\n" + "".join(f"RANK{i}_SSH={i}\n" for i in range(4)))
    for tool in ("ssh", "pkill", "docker"):
        (root / tool).write_text('#!/bin/bash\necho "${@: -2:1}" >> "$HOME/targets"\n')
        (root / tool).chmod(0o700)
    (root / "scripts/start_cluster.sh").write_text('printf "%s\\n" "$@" > "$HOME/started"\n')
    remote = ["--model", "a model"]
    local = ["--model", folder + "/a model", "--local", "--no-wait"]
    for flags, expected in ((remote, remote), (local, local), ([], local)):
        (root / "targets").write_text("")
        sp.run(["bash", "musespark", "restart", *flags], cwd=root, timeout=5, check=True,
               env=dict(HOME=folder, PATH=folder + ":/usr/bin:/bin"))
        assert (root / "started").read_text().splitlines() == expected
        targets = (root / "targets").read_text().splitlines()
        assert targets == ([] if expected == local else list("0123")), (flags, targets)
    print("remote, local and saved local restarts passed")
