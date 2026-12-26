#!/usr/bin/env python3
"""CPU test, no GPU: above temperature 0 long repeats are copied from the chat too, and the replies keep the odds of plain sampling.
The real engine runs against a made-up model with three likely words at each place, so the odds of every reply are worked out exactly."""
import concurrent.futures as cf, os, pathlib, subprocess as sp, sys, tempfile

sys.dont_write_bytecode = True
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "cpu_engine"))
from build import build

code = r'''
#include "fake_engine_parts.h"
#include "hy41_sampling.h"
#include <cmath>
#include <cstdio>
#include <map>
using namespace hy41;
static uint32_t mix(uint32_t h) { h ^= h >> 16; h *= 0x7feb352d; h ^= h >> 15; h *= 0x846ca68b; return h ^ (h >> 16); }
static int part = kVocab;             // the made-up model gives every rank the same scores: word t of the second rank counts as word t
static std::vector<int32_t> page;      // the text that gets copied
// Three likely words: the next one on the page is favoured, but far from certain
static void model(const int32_t* text, int n, float* l, int vocab) {
    uint32_t h = 7;
    for (int i = std::max(0, n - 6); i < n; ++i) h = mix(h * 31 + text[i] % part);
    std::fill(l, l + vocab, -30.0f);
    for (int t = 10; t < 13; ++t) l[t] = 2.0f * (mix(h + t * 2654435761u) % 65536) / 65536.0f;
    l[page[n % page.size()]] += 1.5f;
}
static uint32_t guesses = 0;

int main(int argc, char** argv) {
    EngineConfig cfg; cfg.max_seq_len = 4096; cfg.enable_engram = false; cfg.enable_graphs = false; cfg.world_size = std::atoi(argv[1]);
    Hy41Engine e; std::string err;
    if (!e.init(cfg, &err)) return 2;
    part = kVocab / cfg.world_size;
    for (int i = 0; i < 40; ++i) page.push_back(10 + mix(i + 5) % 3);
    fake::target_logits = model;
    fake::draft_word = [&](int32_t) { ++guesses; return 10; };
    fake::draft_logits = [&](int, float* out, int n) { ++guesses; std::fill(out, out + n, -30.0f); out[10] = out[11] = out[12] = 0; };

    SamplingParams sp;
    sp.temperature = 0.9f; sp.top_p = std::strtof(argv[2], nullptr); sp.max_tokens = 7;
    std::vector<int32_t> prompt = page;
    prompt.insert(prompt.end(), page.begin(), page.begin() + 16);
    std::map<std::vector<int32_t>, double> odds;
    std::function<void(std::vector<int32_t>, double)> walk = [&](std::vector<int32_t> r, double p) {
        if (r.size() == 7) { odds[r] += p; return; }
        std::vector<int32_t> text = prompt; text.insert(text.end(), r.begin(), r.end());
        std::vector<float> lg(kVocab, -30.0f), pr(kVocab);
        model(text.data(), text.size(), lg.data(), part);
        sampling_probs(lg.data(), kVocab, sp.temperature, sp.top_k, sp.top_p, pr.data());
        for (int t = 10; t < 13; ++t) if (pr[t] > 0) { auto q = r; q.push_back(t); walk(q, p * pr[t]); }
    };
    walk({}, 1.0);

    const int runs = std::atoi(argv[3]); StepTiming tm; long taken = 0, drafted = 0;
    std::map<std::vector<int32_t>, int> seen;
    for (int i = 0; i < runs; ++i) {
        std::vector<int32_t> out;
        sp.seed = mix(i + 1) * 2654435761ull;
        if (!e.generate(prompt, sp, out, &tm)) return 3;
        for (int32_t& t : out) t %= part;
        ++seen[out]; taken += tm.dfly_accepted; drafted += tm.dfly_drafted;
    }
    double chi = 0, rest_p = 0; int rest = runs, cells = 0;
    for (auto& [r, p] : odds) if (p * runs >= 8) { const double d = seen[r] - p * runs; chi += d * d / (p * runs); rest -= seen[r]; rest_p += p; ++cells; }
    const double left = (1 - rest_p) * runs;
    if (left >= 8) { chi += (rest - left) * (rest - left) / left; ++cells; }
    const double limit = (cells - 1) + 4 * std::sqrt(2.0 * (cells - 1)) + 4;
    const long copied = drafted - guesses;
    int bad = 0;
    std::printf("%d replies, %d kinds, chi2 %.1f (limit %.1f), %ld of %ld drafts taken, %ld copied\n", runs, cells, chi, limit, taken, drafted, copied);
    for (auto& [r, n] : seen) if (!odds.count(r)) { std::puts("a reply the model never gives"); ++bad; break; }
    const char* sam = std::getenv("HY41_SAM");
    if ((copied > runs) != (*sam == '1')) { std::puts("copying expected with HY41_SAM=1 only"); ++bad; }
    if (chi > limit || cells < 30 || !taken || taken == drafted) { std::puts("wrong odds"); ++bad; }
    return bad != 0;
}
'''


def check(exe, sam, ranks, top_p):
    r = sp.run([exe, str(ranks), str(top_p), "2500"], env={**os.environ, "HY41_SAM": str(sam)}, capture_output=True, text=True)
    return r.returncode == 0, f"{'PASS' if r.returncode == 0 else 'FAIL'} copying {'on' if sam else 'off'}, {ranks} rank{'s' * (ranks > 1)}, top_p {top_p}: " + "; ".join(r.stdout.splitlines() or [r.stderr[-300:]])


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as t, cf.ThreadPoolExecutor(os.cpu_count()) as pool:
        exe = build(t, code)
        results = list(pool.map(lambda a: check(exe, *a), [(1, 1, 1.0), (0, 1, 1.0), (1, 2, 1.0), (1, 1, 0.8)]))
    print("\n".join(r[1] for r in results))
    sys.exit(not all(r[0] for r in results))
