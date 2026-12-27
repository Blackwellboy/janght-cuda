"""CPU only. Every scale the packer stores as FP16 must be the nearest one."""
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CHECK = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
FUNCTIONS
int main() {
    int bad = 0;
    // Three points between every pair of neighbours, the last one just below the next value.
    for (int h = 1; h < 0x7BFF; ++h) {
        const float a = f16_to_f32(h), b = f16_to_f32(h + 1);
        const float x[3] = {a, a + (b - a) * 0.25f, std::nextafter(b, a)};
        const float want[3] = {a, a, b};
        for (int i = 0; i < 3; ++i) {
            const float got = f16_to_f32(f32_to_f16(x[i])), neg = f16_to_f32(f32_to_f16(-x[i]));
            if (got == want[i] && neg == -want[i]) continue;
            if (!bad++) std::printf("FAIL: %.9g is stored as %g instead of %g\n", x[i], got, want[i]);
        }
    }
    // Too large for FP16: the largest finite value, never infinity.
    for (float v : {65504.0f, 65519.0f, 65520.0f, 65535.0f, 1e9f}) bad += f16_to_f32(f32_to_f16(v)) != 65504.0f;
    std::printf("%d values stored wrongly\n", bad);
    return bad != 0;
}
"""


def test_half():
    src = (ROOT / "src/packer/ling33_pack.cpp").read_text()
    parts = []
    for name in ("uint16_t f32_to_f16(", "float f16_to_f32("):
        start = src.index("inline " + name)
        parts.append(src[start:src.index("\n}", start) + 3])
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "half"
        subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-O2", "-x", "c++", "-", "-o", str(exe)],
                       input=CHECK.replace("FUNCTIONS", "\n".join(parts)), text=True, check=True)
        subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    test_half()
