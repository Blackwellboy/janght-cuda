#!/usr/bin/env python3
"""CPU only. run_4x_spark.sh takes its settings from GLM54_* variables: an option must not be ignored."""
from pathlib import Path
import subprocess
import tempfile

script = Path(__file__).resolve().parents[1] / "scripts/run_4x_spark.sh"
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    for name in ("ssh", "glm54_serve"):
        (tmp / name).write_text(f'#!/bin/sh\necho "{name} $*" >> "{tmp}/calls"\n')
        (tmp / name).chmod(0o755)
    env = dict(PATH=f"{tmp}:/usr/bin:/bin", HOME=str(tmp), GLM54_BIN_DIR=str(tmp), GLM54_PACK_DIR=str(tmp), GLM54_MAX_CTX="4096")

    def start(*args):
        (tmp / "calls").write_text("")
        run = subprocess.run(["bash", script, *args], env=env, capture_output=True, text=True, timeout=20)
        return run.returncode, (tmp / "calls").read_text(), run.stderr

    code, calls, err = start()
    assert code == 0 and calls.count("--world-size 4") == 3, (calls, err)
    assert "glm54_serve --pack" in calls and "--max-ctx 4096" in calls, calls
    for args in (["--tp", "1"], ["--max-ctx", "8192"]):
        code, calls, err = start(*args)
        assert code == 2 and not calls and "GLM54_" in err, (args, code, calls, err)
print("run_4x_spark options passed")
