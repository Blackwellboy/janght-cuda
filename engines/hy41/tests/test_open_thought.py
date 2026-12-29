#!/usr/bin/env python3
"""CPU test, no GPU: a reply does not end inside an open thought. The end-of-text word closes the thought there, and the answer follows.
The real engine runs against a made-up model that stops in its thought after 0 to 12 words, so that word falls on every place of a draft."""
import concurrent.futures as cf, os, pathlib, subprocess as sp, sys, tempfile

sys.dont_write_bytecode = True
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "cpu_engine"))
from build import build

code = r'''
#include "fake_engine_parts.h"
#include <cstdio>
using namespace hy41;
static const int kThought = 1000, kClose = 900, kAnswer = 2000, kAfterEnd = 3000;
static int thought = 0;               // words before the model stops in its thought
static int follow(int w) {
    if (w == 500) return thought ? kThought : kEosTokId;
    if (w == kClose) return kAnswer;
    if (w == kEosTokId) return kAfterEnd;
    if (w == kAfterEnd) return kAnswer + 7;
    if (w == kThought + thought - 1 || w == kAnswer + 9) return kEosTokId;
    return w + 1;
}
// With a penalty for words that were said, two places of the answer have a word that is better by itself: the tag that closed the
// thought (said, so it must lose there) and a word that was only guessed after the end (not said, so it must win).
static bool penalty = false;
static int better(int w) { return !penalty ? -1 : w == kAnswer + 4 ? kClose : w == kAnswer + 6 ? kAfterEnd : -1; }
static std::vector<int32_t> said;
static uint32_t guesses = 0;

int main(int, char** argv) {
    EngineConfig cfg; cfg.max_seq_len = 4096; cfg.enable_engram = false; cfg.enable_graphs = false;
    Hy41Engine e; std::string err;
    if (!e.init(cfg, &err)) return 2;
    fake::target_logits = [](const int32_t* text, int n, float* l, int vocab) { std::fill(l, l + vocab, -90.0f); l[follow(text[n - 1])] = 30.0f; if (better(text[n - 1]) >= 0) l[better(text[n - 1])] = 60.0f; };
    fake::best_word = follow;
    fake::draft_word = [](int32_t prev) { return ++guesses % 9 ? follow(prev) : 7; };
    fake::draft_logits = [](int slot, float* l, int n) {
        int w = said.back(); for (int i = 0; i <= slot; ++i) w = follow(w);
        std::fill(l, l + n, -30.0f); l[++guesses % 9 ? w : 7] = 30.0f;
    };
    SamplingParams sp;
    sp.temperature = std::strtof(argv[1], nullptr); sp.use_dfly2 = *argv[2] == '1'; sp.max_tokens = 100;
    if (*argv[3] == '1') sp.logit_mask_fn = [](const std::vector<int32_t>&, std::vector<uint64_t>& bits) { std::fill(bits.begin(), bits.end(), ~0ull); };
    penalty = *argv[4] == '1'; if (penalty) sp.presence_penalty = 60.0f;
    int bad = 0; long taken = 0;
    for (int open = 0; open < 2; ++open) for (thought = 0; thought <= 12; ++thought) {
        std::vector<int32_t> prompt(20 + thought, 300), want, out, streamed; prompt.push_back(500);
        for (int i = 0; i < thought; ++i) want.push_back(kThought + i);
        if (open) { want.push_back(kClose); for (int i = 0; i < 10; ++i) { want.push_back(kAnswer + i); if (penalty && i == 6) want.push_back(kAfterEnd); } }
        want.push_back(kEosTokId);
        sp.thought_end = open ? kClose : -1;
        said = prompt; StepTiming tm;
        if (!e.generate(prompt, sp, out, &tm, [&](int32_t t) { said.push_back(t); streamed.push_back(t); return true; })) return 3;
        taken += tm.dfly_accepted;
        if (out != want || out != streamed) {
            std::printf("FAIL %s, %d words:", open ? "open thought" : "no thought", thought); for (int t : out) std::printf(" %d", t); std::puts(""); ++bad;
        }
    }
    if ((taken > 0) != sp.use_dfly2) { std::puts("FAIL drafts taken only with the drafter"); ++bad; }
    if (fake::count.kv_rows_of_other_text) { std::puts("FAIL old words left in the KV cache"); ++bad; }
    return bad != 0;
}
'''

if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as t, cf.ThreadPoolExecutor(os.cpu_count()) as pool:
        exe = build(t, code)
        cases = [(temp, draft, mask, pen) for temp in ("0", "0.8") for draft in "01" for mask in "01" for pen in "01"]
        results = list(pool.map(lambda c: sp.run([exe, *c], capture_output=True, text=True), cases))
    for case, r in zip(cases, results):
        print("temperature %s, drafter %s, mask %s, penalty %s:" % case, "PASS" if r.returncode == 0 else f"FAIL {r.returncode}\n{r.stdout[-900:]}{r.stderr[-300:]}")
    sys.exit(any(r.returncode for r in results))
