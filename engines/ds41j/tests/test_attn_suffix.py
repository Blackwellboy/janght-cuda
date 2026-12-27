"""A short cached suffix must take the same attention path as a fresh read, on the CPU with the kernels replaced by a log."""
from pathlib import Path
import re
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent


def test_attn_suffix():
    src = (HERE.parent / "src/kernels/ds41j_attn_csa2.cu").read_text()
    start = src.index("void csa2_sparse_flash_attn(\n")
    dispatch = src[start:src.index("\n}", start) + 2]
    dispatch = re.sub(r"cudaFuncSetAttribute\([^;]*\)\);", "0);", dispatch)
    # Log each launch and its arguments instead of running it.
    dispatch, n = re.subn(r"(k_\w+)(<\w+>)?<<<(.*?), s>>>\(([^;]+)\);",
                          lambda m: f'launch("{m[1]}{m[2] or ""}", {m[4]});', dispatch, flags=re.S)
    assert n >= 11 and "<<<" not in dispatch
    engine = (HERE.parent / "src/model/ds41j_engine.cu").read_text()
    fuse = re.search(r"const bool fuse_att_nv4 = .*?;", engine, re.S)[0]
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "dispatch.inc").write_text(dispatch)
        (Path(tmp) / "fuse.inc").write_text(fuse)
        exe = Path(tmp) / "attn"
        subprocess.run(["g++", "-std=c++20", "-O1", "-I", tmp, "-I", HERE.parent / "include",
                        HERE / "test_attn_suffix.cpp", "-o", exe], check=True)
        subprocess.run([exe], check=True)


if __name__ == "__main__":
    test_attn_suffix()
