"""Linux CPU test. Packing into the model's own folder must leave its tokenizer and config alone,
and a failed copy of them must not end as a finished pack."""
import json
import os
from pathlib import Path
import struct
import subprocess as sp
import tempfile

root = Path(__file__).resolve().parents[1]
names = ("tokenizer.json", "tokenizer_config.json", "config.json", "generation_config.json")

with tempfile.TemporaryDirectory() as folder:
    tmp = Path(folder)
    packer = tmp / "ds41j_pack"
    sp.run(["g++", "-std=c++17", "-O1", "-I", root / "include", root / "src/packer/ds41j_pack.cpp", "-o", packer],
           check=True)
    model = tmp / "model"
    model.mkdir()
    header = json.dumps({"norm.weight": {"dtype": "BF16", "shape": [4], "data_offsets": [0, 8]}}).encode()
    (model / "a.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + bytes(8))
    (model / "model.safetensors.index.json").write_text('{"weight_map": {"norm.weight": "a.safetensors"}}')
    for name in names:
        (model / name).write_text(f'{{"file": "{name}"}}')
    # The first profile pack also needs to create the parent of the rank directory.
    launcher = root / "scripts/janght-rtxpro"
    env = dict(HOME=folder, PATH="/usr/bin:/bin", DS41J_BUILD_DIR=folder, DS41J_MODELS_ROOT=folder)
    run = sp.run(["bash", launcher, "pack", "--profile", "4x-3.0", "--model", model],
                 env=env, text=True, capture_output=True)
    assert run.returncode == 0, run.stderr
    for rank in range(4):
        assert (tmp / "janght-packs/janght30-tp4" / f"rank{rank}.ds41j").stat().st_size
    blocked = model / "config.json" / "pack"
    run = sp.run([packer, "--model", model, "--out", blocked], text=True, capture_output=True)
    assert run.returncode == 1 and str(blocked) in run.stderr, run.stderr
    for out in (tmp / "pack", model, model / "../model"):
        run = sp.run([packer, "--model", model, "--out", out, "--tp", "1"], text=True, capture_output=True)
        assert run.returncode == 0 and (out / "rank0.ds41j").stat().st_size, run.stderr
        for name in names:
            for where in (model, out):
                assert (where / name).read_text() == f'{{"file": "{name}"}}', f"{where / name} was damaged"
    # A full disk: no "DONE" with an empty or cut tokenizer.
    out = tmp / "full"
    out.mkdir()
    (out / "tokenizer.json").symlink_to("/dev/full")
    run = sp.run([packer, "--model", model, "--out", out, "--tp", "1"], text=True, capture_output=True)
    assert run.returncode and "DONE" not in run.stdout and "tokenizer.json" in run.stderr, run.stdout + run.stderr
    assert (out / "rank0.ds41j").read_bytes()[:8] != b"DS41JHT1"
    # An empty file is copied as it is.
    (model / "generation_config.json").write_text("")
    run = sp.run([packer, "--model", model, "--out", tmp / "empty", "--tp", "1"], text=True, capture_output=True)
    assert run.returncode == 0 and (tmp / "empty/generation_config.json").stat().st_size == 0, run.stderr
    # A repack must not leave a new model with the old vocabulary.
    out = tmp / "reuse"
    cmd = [packer, "--model", model, "--tp", "2", "--out", out]
    tokenizer = model / "tokenizer.json"
    old = '{"model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]}}'
    new = '{"model":{"type":"BPE","vocab":{"a":1,"b":0},"merges":[]}}'
    tokenizer.write_text(old)
    sp.run(cmd, capture_output=True, check=True)
    saved = {path: path.read_bytes() for path in out.glob("rank*.ds41j")}
    assert len(saved) == 2
    (model / "a.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + b"\x80\x3f" * 4)
    tokenizer.unlink()
    # An empty output folder still allows a separate tokenizer at serve time.
    sp.run([*cmd[:-1], tmp / "external"], capture_output=True, check=True)
    for missing in (True, False):
        if not missing:
            tokenizer.write_bytes(b"")
        run = sp.run(cmd, capture_output=True, text=True)
        assert run.returncode != 0 and "tokenizer.json" in run.stderr, run.stdout + run.stderr
        assert (out / "tokenizer.json").read_text() == old
        assert all(path.read_bytes() == data for path, data in saved.items())
    tokenizer.write_text(new)
    # An old, readable vocabulary can remain in place if the copy fails.
    vocab = out / "tokenizer.json"
    vocab.chmod(0o444)
    if not os.access(vocab, os.W_OK):
        run = sp.run(cmd, capture_output=True)
        assert run.returncode and b"tokenizer.json" in run.stderr
        assert vocab.read_text() == old
        assert all(path.read_bytes()[:8] != b"DS41JHT1" for path in saved)
    vocab.chmod(0o644)
    sp.run(cmd, capture_output=True, check=True)
    assert (out / "tokenizer.json").read_text() == new
    assert all(path.read_bytes() != data for path, data in saved.items())
print("pack in model dir passed")
