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
        for (float top_p : {0.95f, 0.99995f, 1.0f}) for (int k : {-1, 0, 20, n}) {
            ling33::sampling_probs(logits, n, 1.0f, k, top_p, probs);
            const auto mass = [=](int count) { return 1 - std::exp(-double(count) / width); };
            int want = 1;
            while (mass(want) < top_p * mass(n)) ++want;
            if (k > 0) want = std::min(k, want);
            const int got = std::count_if(probs, probs + n, [](float p) { return p > 0; });
            std::printf("width=%d top_k=%d top_p=%g kept=%d expected=%d\n", width, k, top_p, got, want);
            if (got != want) return 1;
            for (int i = 0; i < n; ++i) {
                const int rank = i * 37 % n;
                const double expected = rank < want ? std::exp(-double(rank) / width) * mass(1) / mass(want) : 0;
                if (!(std::abs(probs[i] - expected) < 1e-6)) return 1;
            }
        }
    }
    // The server masks disallowed words with -1e30. Only the tied leaders
    // are needed for 90% of the mass, even at an ordinary temperature.
    const float masked[] = {-1e30f, 2.0f, -1.0f, 2.0f, -1e30f};
    for (float temp : {0.7f, 1e-6f, 1e-40f}) {
        ling33::sampling_probs(masked, 5, temp, 0, 0.9f, probs);
        for (int i = 0; i < 5; ++i) {
            const float want = i == 1 || i == 3 ? 0.5f : 0.0f;
            if (!(std::abs(probs[i] - want) < 1e-6f)) {
                std::printf("temperature=%g token=%d got=%g expected=%g\n", temp, i, probs[i], want);
                return 1;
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
