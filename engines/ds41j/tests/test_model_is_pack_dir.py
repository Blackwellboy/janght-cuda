"""Linux CPU test. `start --model <directory with rank0.ds41j>` must serve that pack, not the profile's default one."""
from pathlib import Path
import shutil
import subprocess as sp
import tempfile

repo = Path(__file__).resolve().parents[3]

for name, build in (("janght-spark", "build-spark"), ("janght-rtxpro", "build-rtxpro")):
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        scripts = tmp / "engines/ds41j/scripts"
        scripts.mkdir(parents=True)
        shutil.copy(repo / "engines/ds41j/scripts" / name, scripts)
        engine = scripts.parent / build
        serve = engine / "cargo-target/release/janght-serve"
        serve.parent.mkdir(parents=True)
        (engine / "libds41j.so").touch()
        serve.write_text('#!/bin/sh\necho "args: $*"\n')   # stands in for the server, prints what it is given
        serve.chmod(0o755)
        packs = tmp / "packs"
        for d in ("janght14-tp1", "my model"):
            (packs / d).mkdir(parents=True)
            (packs / d / "rank0.ds41j").touch()
        plain = tmp / "hf"
        plain.mkdir()

        def served(*args):
            env = dict(PATH="/usr/bin:/bin", HOME=folder, DS41J_STATE_DIR=folder, DS41J_PACKS_ROOT=str(packs))
            run = sp.run(["bash", scripts / name, "start", "--profile", "1x-1.4", "--foreground", *args],
                         env=env, text=True, capture_output=True)
            assert run.returncode == 0, run.stdout + run.stderr
            line = run.stdout.splitlines()[-1]
            return line.split("--pack ")[1].split(" --")[0]

        default, own = (str(packs / d / "rank0.ds41j") for d in ("janght14-tp1", "my model"))
        assert served() == default
        assert served("--model", own) == own
        got = served("--model", packs / "my model")
        assert got == own, f"{name} --model '{packs / 'my model'}' served {got}"
        assert served("--model", packs / "my model", "--pack", default) == default
        assert served("--model", plain) == default
print("model is a pack directory passed")
