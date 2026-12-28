"""Linux CPU test. Packing into the model's own folder must leave its tokenizer and config alone,
and a failed copy of them must not end as a finished pack."""
import json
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
    # An empty file is copied as it is.
    (model / "generation_config.json").write_text("")
    run = sp.run([packer, "--model", model, "--out", tmp / "empty", "--tp", "1"], text=True, capture_output=True)
    assert run.returncode == 0 and (tmp / "empty/generation_config.json").stat().st_size == 0, run.stderr
print("pack in model dir passed")
