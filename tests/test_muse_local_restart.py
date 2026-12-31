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
    for tool in ("ssh", "docker", "scp"):
        (root / tool).write_text('#!/bin/bash\nif [[ ${!#} == *pkill* ]]; then echo "${@: -2:1}" >> "$HOME/targets"; fi\n')
        (root / tool).chmod(0o700)
    (root / "pkill").write_text("#!/bin/sh\n")
    (root / "pkill").chmod(0o700)
    (root / "curl").write_text("#!/bin/sh\nexit 1\n")
    (root / "curl").chmod(0o700)
    # The recorded number may belong to another program by now.
    other = sp.Popen(["sleep", "60"])
    record = root / "http.pid"
    shutil.copy(engine / "scripts/start_cluster.sh", root / "scripts/launch.sh")
    (root / "scripts/start_cluster.sh").write_text('printf "%s\\n" "$@" > "$HOME/started"\n'
                                                 'if [[ " $* " != *" --local "* ]]; then\n'
                                                 '    exec bash "$HOME/scripts/launch.sh" "$@" --no-wait\nfi\n')
    remote = ["--model", "a model"]
    (root / "a model").mkdir()
    local = ["--model", folder + "/a model", "--local", "--no-wait"]
    for flags, expected in ((remote, remote), (local, local), ([], local)):
        (root / "targets").write_text("")
        record.write_text(f"{other.pid}\n")
        sp.run(["bash", "musespark", "restart", *flags], cwd=root, timeout=5, check=True,
               env=dict(HOME=folder, RUN_DIR=folder, PATH=folder + ":/usr/bin:/bin"))
        assert (root / "started").read_text().splitlines() == expected
        targets = (root / "targets").read_text().splitlines()
        # The start script kills what the record names, so a stale one must be gone by then.
        assert other.poll() is None and (expected == remote or not record.exists())
        assert sorted(targets) == ([] if expected == local else list("0123")), (flags, targets)
    other.kill()
    print("remote, local and saved local restarts passed")
