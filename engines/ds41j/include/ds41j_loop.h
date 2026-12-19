// ds41j_loop.h: notices when thinking repeats itself without end, so the engine can close it and let the model answer.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace ds41j {

// Every rank runs this on the exact same token history with rank-0-synchronized enablement, so all ranks stay in lockstep.
struct ThinkLoopGuard {
    static constexpr int32_t kThinkStart = 128821, kThinkEnd = 128822;
    static constexpr int kMaxPeriod = 1024;   // longest repeated passage looked for, in tokens
    static constexpr int kMinRun    = 240;    // repeated tokens needed at least, and kMinTimes more copies of the passage
    static constexpr int kMinTimes  = 4;

    bool   open = false;      // inside thinking
    size_t start = 0;         // first generated token of the thinking
    size_t seen = 0;          // tokens looked at so far
    int    period = 0;        // length of the repeated passage once found
    std::vector<int32_t> run; // run[p]: how many tokens in a row equal the one p places earlier

    static bool env_enabled() {   // DS41J_LOOP_GUARD=0 turns it off (read on rank 0, broadcast to peers)
        const char* e = std::getenv("DS41J_LOOP_GUARD");
        return !e || std::atoi(e) != 0;
    }

    void begin(const int32_t* prompt, size_t n, bool enabled = true) {
        open = false;
        start = seen = n;
        period = 0;
        if (!enabled) return;
        for (size_t i = n; i-- > 0;) {
            if (prompt[i] == kThinkEnd) break;
            if (prompt[i] == kThinkStart) { open = true; break; }
        }
        if (open) run.assign(kMaxPeriod + 1, 0);
    }

    // Advance one token at index `pos` using virtual sequence = `history` followed by `drafts`.
    bool feed_at(const std::vector<int32_t>& history, const int32_t* drafts, size_t pos) {
        auto tok_at = [&](size_t idx) -> int32_t {
            return (idx < history.size()) ? history[idx] : drafts[idx - history.size()];
        };
        const int32_t t = tok_at(pos);
        seen = pos + 1;
        if (t == kThinkEnd) {
            open = false;
            return false;
        }
        const int far = static_cast<int>(std::min<size_t>(kMaxPeriod, pos - start));
        for (int p = 1; p <= far; ++p) {
            const int32_t r = (tok_at(pos - static_cast<size_t>(p)) == t) ? (run[p] + 1) : 0;
            run[p] = r;
            if (r >= kMinRun && r >= kMinTimes * p) {
                period = p;
                return true;
            }
        }
        return false;
    }

    // Evaluate BEFORE committing KV / emitting accepted draft tokens, preserving exact AR == Speculative parity.
    bool apply_verify(const std::vector<int32_t>& history,
                      const int32_t* drafts,
                      int& n_acc,
                      int32_t& bonus_or_fix_tok,
                      int32_t eos_tok,
                      bool ignore_eos,
                      int rank) {
        if (!open) return false;
        const size_t hlen = history.size();
        auto handle_trigger = [&](int trunc_acc, int32_t orig_next) -> bool {
            open = false;
            if (orig_next == kThinkEnd || (!ignore_eos && orig_next == eos_tok)) {
                return false;
            }
            n_acc = trunc_acc;
            bonus_or_fix_tok = kThinkEnd;
            if (rank == 0) {
                std::fprintf(stderr, "ds41j: thinking repeated a %d-token passage, closed after %zu tokens\n",
                             period, seen - start);
            }
            return true;
        };

        while (open && seen < hlen) {
            if (feed_at(history, drafts, seen)) {
                if (seen == hlen) {
                    const int32_t orig_next = (n_acc > 0) ? drafts[0] : bonus_or_fix_tok;
                    return handle_trigger(0, orig_next);
                }
                open = false;
                return false;
            }
        }

        for (int j = 0; open && j < n_acc; ++j) {
            if (!ignore_eos && drafts[j] == eos_tok) break;
            if (feed_at(history, drafts, hlen + static_cast<size_t>(j))) {
                const int32_t orig_next = (j + 1 < n_acc) ? drafts[j + 1] : bonus_or_fix_tok;
                return handle_trigger(j + 1, orig_next);
            }
        }
        return false;
    }
};

}  // namespace ds41j
