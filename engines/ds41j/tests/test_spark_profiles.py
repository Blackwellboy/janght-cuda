"""Linux CPU test. `janght-spark start --profile 4x-ergo|4x-kimi` hands the user's options to those engines."""
from pathlib import Path
import shutil
import subprocess as sp
import tempfile

repo = Path(__file__).resolve().parents[3]

with tempfile.TemporaryDirectory() as folder:
    tmp = Path(folder)
    scripts = tmp / "engines/ds41j/scripts"
    scripts.mkdir(parents=True)
    shutil.copy(repo / "engines/ds41j/scripts/janght-spark", scripts)
    # The real entry points and argument parsers. Only the part that starts the cluster is cut off.
    for engine, entry in (("ergo", "ergospark"), ("kimi", "k3spark")):
        target = tmp / "engines" / engine / "scripts"
        target.mkdir(parents=True)
        shutil.copy(repo / "engines" / engine / entry, target.parent)
        source = (repo / "engines" / engine / "scripts/start_cluster.sh").read_text()
        head, done, _ = source.partition("\ndone\n")
        assert done
        (target / "start_cluster.sh").write_text(
            head + done + 'echo "model=$MODEL_DIR listen=$HTTP_LISTEN key=${API_KEY:-} conc=${MAX_CONC:-}"\n')

    def start(*args, **extra):
        env = dict(PATH="/usr/bin:/bin", HOME=folder, DS41J_STATE_DIR=folder, **extra)
        run = sp.run(["bash", scripts / "janght-spark", "start", *args], env=env, text=True, capture_output=True)
        return run.returncode, (run.stdout + run.stderr).strip()

    ergo, kimi = ("--profile", "4x-ergo"), ("--profile", "4x-kimi")
    assert start(*ergo, "--model", "/m/a b", "--port", "9000", "--api-key", "k 1", "--max-slots", "2") == (
        0, "model=/m/a b listen=0.0.0.0:9000 key=k 1 conc=2")
    assert start(*ergo, "--model", "/m", "--listen", "127.0.0.1", DS41_API_KEY="k2") == (
        0, "model=/m listen=127.0.0.1:8000 key=k2 conc=4")
    assert start(*ergo, MODEL_DIR="/env") == (0, "model=/env listen=0.0.0.0:8000 key= conc=4")
    assert start("--model", "/m", *kimi, "--bind", "127.0.0.1:7000") == (
        0, "model=/m listen=127.0.0.1:7000 key= conc=")
    # K3 has no key option: refuse to start instead of serving without the key.
    code, text = start(*kimi, "--model", "/m", "--api-key", "k")
    assert code and "--api-key" in text, text
print("4x profile options passed")
