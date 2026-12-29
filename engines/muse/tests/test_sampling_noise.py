"""CPU only: no draw of the sampling noise is infinite. An infinite one beats every logit, so a random word would be written.

Runs the real philox_gumbel() from muse_kernels_ops.cu over the whole vocabulary for 200 words of a reply."""
import os, re, subprocess, tempfile

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
KERNELS = open(os.path.join(ROOT, "src/muse_kernels_ops.cu")).read()
noise = re.search(r"static __host__ __device__ __forceinline__ float philox_gumbel\(.*?\n}\n", KERNELS, re.S)[0]

CODE = r"""
#include "muse_config.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#define __host__
#define __device__
#define __forceinline__ inline
NOISE
int main() {
    const int vocab = muse::MuseModelConfig{}.vocab_size, words = 200;
    int bad = 0;
    float top = 0;
    for (int pos = 0; pos < words; ++pos) {
        bool finite = true;
        for (int id = 0; id < vocab; ++id) {
            const float g = philox_gumbel(42, pos, id);
            if (std::isfinite(g)) top = std::fmax(top, g); else finite = false;
        }
        bad += !finite;
    }
    std::printf("%s: %d of %d words have infinite noise, largest finite noise %.1f\n", bad ? "FAIL" : "ok", bad, words, top);
    return bad != 0;
}
""".replace("NOISE", noise)

with tempfile.TemporaryDirectory() as d:
    src, exe = os.path.join(d, "t.cpp"), os.path.join(d, "t")
    open(src, "w").write(CODE)
    subprocess.run(["g++", "-std=c++17", "-O2", "-w", "-I", os.path.join(ROOT, "include"), src, "-o", exe], check=True)
    raise SystemExit(subprocess.run([exe]).returncode)
