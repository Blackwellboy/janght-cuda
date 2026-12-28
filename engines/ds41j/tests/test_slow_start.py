"""Linux CPU test. A start that needs more than three minutes to read its pack is waited for, not stopped."""
from pathlib import Path
import subprocess as sp
import tempfile

scripts = Path(__file__).resolve().parents[1] / "scripts"


# Stands in for the engine: ends when the clock file has TICKS characters. The launcher checks the program's path, so no script.
SERVER = """
#include <sys/stat.h>
#include <unistd.h>
int main(void) {
    struct stat s;
    alarm(900);
    while (stat("clock", &s) == 0 && s.st_size < TICKS) usleep(1000);
    return 1;
}
"""


def tool(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/bash\n" + text)
    path.chmod(0o755)


def start(seconds, ends_after=None):
    """A server that answers after some seconds. `sleep` returns at once and counts them."""
    with tempfile.TemporaryDirectory() as folder:
        d = Path(folder)
        (d / "clock").write_text("")
        tool(d / "bin/sleep", f'printf x >> "{d}/clock"\n')
        tool(d / "bin/curl", f'[ $(wc -c < "{d}/clock") -ge {seconds} ]\n')
        serve = d / "cargo-target/release/janght-serve"
        serve.parent.mkdir(parents=True)
        sp.run(["cc", "-x", "c", "-", "-o", serve, f"-DTICKS={ends_after or 10 ** 6}"], input=SERVER, text=True, check=True)
        for name in ("libds41j.so", "rank0.ds41j", "tokenizer.json"):
            (d / name).touch()
        env = dict(HOME=folder, PATH=f"{d}/bin:/usr/bin:/bin", DS41J_BUILD_DIR=folder, DS41J_STATE_DIR=folder)
        run = sp.run(["bash", scripts / "janght-spark", "start", "--profile", "1x-1.4", "--pack", d / "rank0.ds41j", "--tokenizer",
                      d / "tokenizer.json", "--port", "18437"], cwd=d, env=env, text=True, capture_output=True, timeout=900)
        sp.run(["bash", scripts / "janght-spark", "stop"], cwd=d, env=env, capture_output=True, timeout=60)
        return run.returncode, run.stdout + run.stderr, len((d / "clock").read_text())


code, text, waited = start(400)
assert code == 0 and "READY in 401s" in text, (code, waited, text[-400:])
code, text, waited = start(5000)
assert code and "Timed out" in text and waited == 900, (code, waited, text[-400:])
code, text, waited = start(5000, ends_after=20)
assert code and "exited" in text and waited < 200, (code, waited, text[-400:])
print("a slow start is waited for, a server that ends is noticed at once")
