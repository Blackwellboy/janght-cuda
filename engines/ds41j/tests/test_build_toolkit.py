"""Exercise toolkit selection without building or running CUDA code."""
from pathlib import Path
import subprocess
import tempfile

launcher = Path(__file__).resolve().parents[1] / "scripts/janght-spark"

with tempfile.TemporaryDirectory() as tmp:
    home = Path(tmp)

    def script(path, body):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/sh\n" + body + "\n")
        path.chmod(0o755)

    old, current, runtime = (home / f"cuda-13.{v}" for v in (2, 9, 10))
    for toolkit in (old, current):
        script(toolkit / "bin/nvcc", "exit 1")
    (runtime / "targets/sbsa-linux/lib").mkdir(parents=True)
    script(home / "ls", 'printf "%s\\n" "$HOME"/cuda-13.*')
    script(home / "cmake", 'printf "%s\\n" "$@" >> "$HOME/args"')
    env = dict(HOME=tmp, PATH=f"{home}:{old}/bin:/usr/bin:/bin")
    log = home / "args"

    def install(*opts, **settings):
        log.unlink(missing_ok=True)
        return subprocess.run(["bash", launcher, "install", "--no-rust", *opts], env={**env, **settings},
                              cwd=home, text=True, capture_output=True, timeout=5)

    # Prefer the latest compiler even if newer runtime libraries are installed.
    for opts, settings, expected in [
        ([], {}, current),
        ([], {"DS41J_CUDA_ROOT": old.name}, old),
        (["--cuda-root", str(current)], {"DS41J_CUDA_ROOT": str(old)}, current),
    ]:
        result = install(*opts, **settings)
        assert result.returncode == 0, result.stderr
        args = log.read_text().splitlines()
        assert f"-DCMAKE_CUDA_COMPILER={expected}/bin/nvcc" in args, args
        assert f"-DCUDAToolkit_ROOT={expected}" in args, args
        assert "--build" in args

    # A specific request must never quietly build with the compiler on PATH.
    for bad in (runtime, home / "missing"):
        result = install("--cuda-root", str(bad))
        assert result.returncode != 0 and not log.exists(), result.stdout
        assert str(bad) in result.stderr and "nvcc" in result.stderr
