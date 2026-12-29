#!/usr/bin/env python3
"""CPU test, no model: hy41_pack must not report SUCCESS when it could not write the tokenizer or a config file (full disk), and says so when there is no tokenizer.
Builds the packer and packs a made-up checkpoint. Files are sparse. /dev/full stands for the full disk.

    python3 tests/test_pack_copies.py"""
import json, os, pathlib, struct, subprocess as sp, tempfile

from pack_nvfp4 import HIDDEN, nvfp4

root = pathlib.Path(__file__).resolve().parents[1]

with tempfile.TemporaryDirectory() as t:
    t = pathlib.Path(t)
    m = t / "model"
    m.mkdir()
    experts = nvfp4(t, m)
    sp.run(["g++", "-std=c++17", "-O1", f"-I{t}", f"-I{root}/include", str(root / "src/packer/hy41_pack.cpp"), "-o", str(t / "hy41_pack"), "-lpthread"], check=True)
    (m / "config.json").write_text(json.dumps({"engram_layer_head_vocab_sizes": {str(i): [101] * 16 for i in (2, 12, 22, 32)}}))
    weight_map = {**experts, "model.norm.weight": "a.safetensors"}
    (m / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    h = json.dumps({"model.norm.weight": {"dtype": "BF16", "shape": [HIDDEN], "data_offsets": [0, HIDDEN * 2]}}).encode()
    (m / "a.safetensors").write_bytes(struct.pack("<Q", len(h)) + h + bytes(HIDDEN * 2))

    def pack(name, full=None):
        out = t / name
        out.mkdir()
        if full:
            os.symlink("/dev/full", out / full)
        return out, sp.run([str(t / "hy41_pack"), "--model", str(m), "--out", str(out), "--tp", "1", "--threads", "1", "--skip-engram"], capture_output=True, text=True)

    out, r = pack("plain")
    assert r.returncode == 0, r.stderr
    warned = "no tokenizer.json" in r.stderr
    print("ok  " if warned else "FAIL", "a missing tokenizer is mentioned")
    previous = '{"model":{"type":"BPE","vocab":{"x":1,"y":0},"merges":[]}}'
    (m / "tokenizer.json").write_text(previous)
    out, r = pack("whole")
    assert r.returncode == 0 and (out / "tokenizer.json").read_text() == previous and (out / "config.json").exists(), r.stderr
    print("ok   finished pack has its tokenizer")
    # Repeat in the same folder after switching to a download with no vocabulary.
    (m / "tokenizer.json").unlink()
    rank = out / "rank0.hy41"
    with rank.open("ab") as f:
        f.write(b"previous pack")
    before = rank.stat().st_size
    again = [str(t / "hy41_pack"), "--model", str(m), "--out", str(out),
             "--tp", "1", "--threads", "1", "--skip-engram"]
    r = sp.run(again, capture_output=True, text=True)
    assert r.returncode != 0 and "tokenizer.json" in r.stderr and "SUCCESS" not in r.stderr, "stale tokenizer accepted"
    assert rank.stat().st_size == before
    assert (out / "tokenizer.json").read_text() == previous
    (m / "tokenizer.json").write_text('{"model":{"type":"BPE","vocab":{"x":0,"y":1},"merges":[]}}')
    (m / "a.safetensors").write_bytes(struct.pack("<Q", len(h)) + h + b"\x80\x3f" * HIDDEN)
    # Repack both ranks while the old vocabulary is readable but cannot be replaced.
    again[again.index("--tp") + 1] = "2"
    vocab = out / "tokenizer.json"
    vocab.chmod(0o444)
    if not os.access(vocab, os.W_OK):
        r = sp.run(again, capture_output=True)
        assert r.returncode and b"tokenizer.json" in r.stderr
        assert vocab.read_text() == previous
        for i in range(2):
            with (out / f"rank{i}.hy41").open("rb") as f:
                assert f.read(8) != b"JANGHY41"
    vocab.chmod(0o644)
    assert sp.run(again, capture_output=True).returncode == 0
    for i in range(2):
        with (out / f"rank{i}.hy41").open("rb") as f:
            assert f.read(8) == b"JANGHY41"
    assert (out / "tokenizer.json").read_bytes() == (m / "tokenizer.json").read_bytes()
    bad = []
    for name in ("tokenizer.json", "config.json"):
        out, r = pack("full-" + name, name)
        ok = r.returncode != 0 and "SUCCESS" not in r.stderr and name in r.stderr
        print("ok  " if ok else "FAIL", f"{name} on a full disk is an error")
        with (out / "rank0.hy41").open("rb") as f:
            assert f.read(8) != b"JANGHY41", name
        bad += [] if ok else [name]
    assert warned and not bad

    # Opening an in-place copy with O_TRUNC loses the source if the packer stops.
    (m / "tokenizer_config.json").write_text("{}")
    (m / "chat_template.jinja").write_text("{{ messages }}")
    files = [m / name for name in ("tokenizer.json", "config.json", "tokenizer_config.json", "chat_template.jinja")]
    for f in files:
        os.utime(f, (1, 1))
    linked = t / "linked"
    linked.mkdir()
    os.link(m / "tokenizer.json", linked / "tokenizer.json")
    for dest in (m, linked):
        r = sp.run([t / "hy41_pack", "--model", m, "--out", dest, "--tp", "2", "--skip-engram"],
                   capture_output=True)
        assert r.returncode == 0, r.stderr
        assert all(f.stat().st_mtime == 1 for f in files), "source rewritten"
        assert all((dest / f.name).read_bytes() == f.read_bytes() for f in files)
print("PASS")
