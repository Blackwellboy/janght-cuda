"""Check nucleus sampling against the cumulative mass of a known distribution."""
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CHECK = r"""
#include "ling33_sampling.h"
#include <cstdio>

int main() {
    constexpr int n = 1024;
    float logits[n], probs[n];
    for (int width : {40, 250}) {
        // Exponentially decreasing weights, with the ranks scattered across IDs.
        for (int i = 0; i < n; ++i) logits[i] = -float(i * 37 % n) / width;
        for (int k : {-1, 0, 20, n}) {
            ling33::sampling_probs(logits, n, 1.0f, k, 0.95f, probs);
            const auto mass = [=](int count) { return 1 - std::exp(-double(count) / width); };
            int want = 1;
            while (mass(want) < 0.95 * mass(n)) ++want;
            if (k > 0) want = std::min(k, want);
            const int got = std::count_if(probs, probs + n, [](float p) { return p > 0; });
            std::printf("width=%d top_k=%d kept=%d expected=%d\n", width, k, got, want);
            if (got != want) return 1;
            for (int i = 0; i < n; ++i) {
                const int rank = i * 37 % n;
                const double expected = rank < want ? std::exp(-double(rank) / width) * mass(1) / mass(want) : 0;
                if (!(std::abs(probs[i] - expected) < 1e-6)) return 1;
            }
        }
    }
}
"""


def test_top_p():
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "sampling"
        subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-I", ROOT / "include",
                        "-x", "c++", "-", "-o", exe], input=CHECK, text=True, check=True)
        subprocess.run([exe], check=True)


if __name__ == "__main__":
    test_top_p()
