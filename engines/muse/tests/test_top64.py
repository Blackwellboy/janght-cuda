"""CPU only: sampling with top_k, top_p or min_p gets the real 64 best words, also when many of them are read by the same thread.

Runs the real k_sample_shard_rows() from muse_kernels_ops.cu on a CPU (g++ only)."""
import os, re, subprocess, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
KERNELS = open(os.path.join(HERE, "../src/muse_kernels_ops.cu")).read()


def function(pattern):
    start = re.search(pattern, KERNELS, re.M | re.S).start()
    return re.sub(r"^static (__host__ )?__device__", "static", KERNELS[start:KERNELS.index("\n}\n", start) + 3])


CODE = r"""
#include "cuda_on_cpu.h"
#include <random>
using u32 = uint32_t; using i64 = long long;
struct TopKCand { float val; int32_t id; };
struct RowFilterPacket { float max_logit, sum_exp, top_vals[64]; int32_t top_ids[64]; };
KERNELS
int main() {
    std::mt19937 rng(1);
    std::normal_distribution<float> noise;
    int failed = 0;
    for (int ws : {1, 2}) {
        const int vocab = 202048 / ws, rows = 24, rank = ws - 1;
        std::vector<float> logits(static_cast<size_t>(rows) * vocab);
        for (auto& v : logits) v = std::round(noise(rng) * 256) / 256;   // some words tie
        for (int i = 0; i < 70; ++i) logits[5 + 256 * i] = 20 - i * 0.1f; // row 0: one thread reads all of the best words
        for (int i = 0; i < vocab; ++i) if (i % 256 != 7 || i > 256 * 9) logits[vocab + i] = -1e30f; // row 1: a mask leaves 10 words
        std::vector<TopKCand> best(rows);
        std::vector<RowFilterPacket> pkt(rows);
        cpu_launch(rows, 256, [&] { k_sample_shard_rows(logits.data(), rows, vocab, 0, ws, rank, 1.0f, 42, 0, true, best.data(), pkt.data()); });
        int wrong = 0;
        for (int r = 0; r < rows; ++r) {
            const float* l = logits.data() + static_cast<size_t>(r) * vocab;
            std::vector<int> ids(vocab);
            for (int i = 0; i < vocab; ++i) ids[i] = i;
            std::partial_sort(ids.begin(), ids.begin() + 64, ids.end(), [&](int a, int b) { return l[a] != l[b] ? l[a] > l[b] : a < b; });
            int miss = 0;
            for (int k = 0; k < 64; ++k) {
                if (l[ids[k]] <= -1e29f) { miss += pkt[r].top_vals[k] > -1e29f; continue; }
                miss += pkt[r].top_ids[k] != map_vocab_gid(ids[k], 0, ws, rank) || pkt[r].top_vals[k] != l[ids[k]];
            }
            double sum = 0;
            for (int i = 0; i < vocab; ++i) sum += std::exp(static_cast<double>(l[i]) - l[ids[0]]);
            miss += std::fabs(pkt[r].sum_exp - sum) > 1e-3 * sum || pkt[r].max_logit != l[ids[0]];
            wrong += miss != 0;
        }
        std::printf("%s: %d Spark(s), %d of %d words have a wrong list\n", wrong ? "FAIL" : "ok", ws, wrong, rows);
        failed += wrong != 0;
    }
    return failed;
}
""".replace("KERNELS", "".join(function(p) for p in (
    r"^static __host__ __device__ __forceinline__ float philox_gumbel\(", r"^static __device__ __forceinline__ float warp_sum\(", r"^static __device__ __forceinline__ float block_sum_256\(",
    r"^static __device__ __forceinline__ int map_vocab_gid\(", r"^__global__ void [^\n]*k_sample_shard_rows\(")))

with tempfile.TemporaryDirectory() as d:
    src, exe = os.path.join(d, "t.cpp"), os.path.join(d, "t")
    open(src, "w").write(CODE)
    subprocess.run(["g++", "-std=c++17", "-O2", "-w", "-U_FORTIFY_SOURCE", "-I", os.path.join(HERE, "../../hy41/tests"), src, "-o", exe], check=True)
    raise SystemExit(subprocess.run([exe]).returncode)
