// ds41j_loop.h: notices when thinking repeats itself without end, so the engine can close it and let the model answer.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace ds41j {

// Every rank runs this on the same words, so all ranks decide the same.
struct ThinkLoopGuard {
    static constexpr int32_t kThinkStart = 128821, kThinkEnd = 128822;
    static constexpr int kMaxPeriod = 1024;   // longest repeated passage looked for, in tokens
    static constexpr int kMinRun    = 240;    // repeated tokens needed at least, and kMinTimes more copies of the passage
    static constexpr int kMinTimes  = 4;

    bool   open = false;      // inside thinking
    size_t start = 0;         // first token of the thinking
    size_t seen = 0;          // tokens looked at so far
    int    period = 0;        // length of the repeated passage once found
    std::vector<int32_t> run; // run[p]: how many tokens in a row equal the one p places earlier

    static bool enabled() {   // DS41J_LOOP_GUARD=0 turns it off
        static const bool v = [] { const char* e = std::getenv("DS41J_LOOP_GUARD"); return !e || std::atoi(e) != 0; }();
        return v;
    }
    void begin(const int32_t* prompt, size_t n) {
        open = false; start = seen = n; period = 0;
        if (!enabled()) return;
        for (size_t i = n; i-- > 0;) {
            if (prompt[i] == kThinkEnd) break;
            if (prompt[i] == kThinkStart) { open = true; break; }
        }
        if (open) run.assign(kMaxPeriod + 1, 0);
    }
    // True when the thinking in `tokens` has been repeating one passage for long enough to call it a loop.
    bool looping(const std::vector<int32_t>& tokens) {
        for (; open && seen < tokens.size(); ++seen) {
            const int32_t t = tokens[seen];
            if (t == kThinkEnd) { open = false; return false; }
            const int far = static_cast<int>(std::min<size_t>(kMaxPeriod, seen - start));
            for (int p = 1; p <= far; ++p) {
                run[p] = (tokens[seen - p] == t) ? run[p] + 1 : 0;
                if (run[p] >= kMinRun && run[p] >= kMinTimes * p) { period = p; return true; }
            }
        }
        return false;
    }
};

}  // namespace ds41j
