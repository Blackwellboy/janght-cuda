"""A transposed or shortened expert must not be interpreted with another stride."""
import json
from pathlib import Path
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def test_experts():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        exe = tmp / "expert"
        src = r"""
#define main pack_main
#include "ling33_pack.cpp"
#undef main
int main(int argc, char** argv) {
    SafetensorsIndex idx;
    if (!idx.add_file("draft")) return 2;
    const int world = std::atoi(argv[1]), rank = std::atoi(argv[2]);
    PackWriter out("packed", rank, world, true);
    pack_bf16_experts_to_jangh4(idx, out, "dspark.layers.0", "down_proj", "ds.down",
                               4, 128, 64, rank, world, true);
    out.finalize();
}
"""
        subprocess.run(["c++", "-std=c++17", "-pthread", "-I", ROOT / "include",
                        "-I", ROOT / "src/packer", "-x", "c++", "-", "-o", exe],
                       input=src, text=True, check=True)
        for shape, size in [([128, 64], 8192), ([64, 128], 8192), ([128, 64], 8191)]:
            data = bytearray()
            header = {}
            for i in range(4):
                offset = len(data)
                data.extend(bytes([i + 3, 61]) * (8192 if i < 3 else size))
                header[f"dspark.layers.0.mlp.experts.{i}.down_proj.weight"] = dict(
                    dtype="BF16", shape=[128, 64] if i < 3 else shape, data_offsets=[offset, len(data)])
            raw = json.dumps(header).encode()
            (tmp / "draft").write_bytes(struct.pack("<Q", len(raw)) + raw + data)
            for world, rank in [(1, 0), (2, 0), (2, 1)]:
                run = subprocess.run([exe, str(world), str(rank)], cwd=tmp, capture_output=True)
                if shape == [128, 64] and size == 8192:
                    assert run.returncode == 0, run.stderr
                else:
                    assert run.returncode and b"experts.3.down_proj" in run.stderr, (shape, size, run)


if __name__ == "__main__":
    test_experts()
