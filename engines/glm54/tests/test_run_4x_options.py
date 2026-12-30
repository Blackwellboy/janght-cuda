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

    # Management SSH destinations can differ from the worker links.
    hosts = ["a", "b", "c"]
    peers = ",".join(f"p{i}:1234" for i in range(4))
    env.update(GLM54_USER="test", GLM54_SSH_HOSTS=",".join(hosts), GLM54_PEERS=peers)
    code, calls, err = start()
    assert code == 0 and calls.count(f"--peers {peers}") == 4, (calls, err)
    for rank, host in enumerate(hosts, 1):
        remote = [line for line in calls.splitlines() if line.startswith(f"ssh -n test@{host} ")]
        assert len(remote) == 2, remote
        assert any(f"--rank {rank} " in line for line in remote), remote
        assert any("pkill -x glm54_worker" in line for line in remote), remote
    for bad in ("a,b", "a,,c", "a,b,c,d", "a,b,c,"):
        env["GLM54_SSH_HOSTS"] = bad
        code, calls, err = start()
        assert code == 2 and not calls and "GLM54_SSH_HOSTS" in err, (bad, code, calls, err)
print("run_4x_spark options passed")
