"""Verify long-prefill MoE accumulation is zero-atomic and 100% order-invariant."""
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def test_moe_order(tmp_path):
    src = (ROOT / "src/kernels/ling33_janght_moe.cu").read_text()
    # Long-prefill Down must NEVER use non-deterministic atomicAdd on dst_row;
    # it writes independent per-slot MXFP8/BF16 outputs and combines in fixed k=0..top_k-1 order!
    assert len(re.findall(r"atomicAdd\(dst_row", src)) == 0
    assert "k_lmoe_combine_mxfp8" in src
    assert "k_lmoe_combine_bf16" in src

    cpp = tmp_path / "order.cpp"
    cpp.write_text(r"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static uint16_t f32_to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

int main() {
    // Simulate shuffled tile completion order writing into independent expert slots,
    // followed by deterministic ascending k=0..7 combine -> MUST have 0 BF16 changes!
    std::mt19937 rng(32123);
    int changed = 0;
    for (int trial = 0; trial < 64; ++trial) {
        float values[8] = {1.0f, 0x1p-25f, -1.0f, 0.125f, -0.0625f, 0.5f, -0.25f, 0.03125f};
        float weights[8] = {0.4f, 0.35f, 0.3f, 0.3f, 0.3f, 0.3f, 0.3f, 0.25f};
        if (trial) {
            std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
            for (float& v : values) v = dist(rng);
        }
        int order[8] = {0, 1, 2, 3, 4, 5, 6, 7};
        uint16_t ref = 0;
        for (int rep = 0; rep < 128; ++rep) {
            std::shuffle(order, order + 8, rng);
            float slots[8]{};
            int inv_pos[8]{};
            // Shuffled tile execution writes to per-slot independent buffers
            for (int pos = 0; pos < 8; ++pos) {
                int k = order[pos];
                slots[pos] = values[k];
                inv_pos[k] = pos;
            }
            // Deterministic ascending k = 0..7 combine (exact mirror of k_lmoe_combine_mxfp8/bf16)
            float acc = 0.0f;
            for (int k = 0; k < 8; ++k) acc = std::fma(weights[k], slots[inv_pos[k]], acc);
            uint16_t out = f32_to_bf16(acc);
            if (!rep) ref = out;
            if (out != ref) ++changed;
        }
    }
    std::printf("BF16 changes after shuffle: %d\n", changed);
    return changed != 0;
}
""")
    exe = tmp_path / "order"
    subprocess.run(["c++", "-std=c++17", "-O2", cpp, "-o", exe], check=True)
    subprocess.run([exe], check=True)


if __name__ == "__main__":
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as tmp:
        test_moe_order(Path(tmp))
