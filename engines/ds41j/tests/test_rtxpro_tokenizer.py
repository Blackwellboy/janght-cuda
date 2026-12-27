"""CPU only. Check the vocabulary passed to the server by the RTX launcher."""
import json
from pathlib import Path
import struct
import subprocess
import tempfile

launcher = Path(__file__).resolve().parents[3] / "janght-rtxpro"

with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    profile = root / "DeepSeek-V4.1-Flash-1214-UNCENSORED-JANGHT1.4"
    pack = root / "my pack"
    override = root / "other"
    for path, vocab in ((profile, "xyz"), (pack, "yxz"), (override, "yzx")):
        path.mkdir()
        model = dict(type="BPE", vocab={v: i for i, v in enumerate(vocab)}, merges=[])
        (path / "tokenizer.json").write_text(json.dumps(dict(model=model)))
    rank = pack / "rank0.ds41j"
    rank.write_bytes(struct.pack("<8s4I", b"DS41JPAK", 1, 0, 1, 0))
    (root / "libds41j.so").touch()
    server = root / "cargo-target/release/janght-serve"
    server.parent.mkdir(parents=True)
    for path, body in {
        server: 'printf "%s\\n" "$@" > "$HOME/args"',
        root / "nvidia-smi": "echo 0",
        root / "timeout": "exit 1",  # free port
    }.items():
        path.write_text("#!/bin/sh\n" + body + "\n")
        path.chmod(0o700)
    env = dict(HOME=folder, PATH=f"{folder}:/usr/bin:/bin",
               DS41J_BUILD_DIR=folder, DS41J_MODELS_ROOT=folder)

    def check(expected, *args):
        run = subprocess.run(["bash", launcher, *args], env=env, cwd=pack,
                             text=True, capture_output=True, timeout=5)
        assert run.returncode == 0, run.stderr
        argv = (root / "args").read_text().splitlines()
        (root / "args").unlink()
        assert (pack / argv[argv.index("--pack") + 1]).samefile(rank)
        path = pack / argv[argv.index("--tokenizer") + 1]
        got = json.loads(path.read_text())["model"]["vocab"]["x"]
        assert got == expected, (args, got, expected)

    start = ("start", "--foreground")
    check(1, *start, "--pack", rank)
    check(1, "restart")
    check(1, *start, "--model", rank)
    check(1, *start, "--model", pack)
    check(1, *start, "--pack", rank.name)
    check(2, *start, "--pack", rank, "--tokenizer", override / "tokenizer.json")
    check(2, *start, "--pack", rank, "--model", override)
    (pack / "tokenizer.json").unlink()
    check(0, *start, "--pack", rank)
print("RTX pack, restart, explicit vocabulary and profile fallback passed")
