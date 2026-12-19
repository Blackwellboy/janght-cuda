#pragma once
// Host-side step timers: DS41J_HOST_T=1 prints the mean of each interval every 200 UMA decode steps, on every rank.
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>

namespace ds41j::hostt {

enum Id { kIdle, kPlan, kDraft, kPick, kPrep, kWaitL1, kWaitL14, kVerify, kPost, kCount };
inline const char* kName[kCount] = {
    "between-steps", "plan", "draft", "pick", "prep", "wait-L1", "wait-L14", "verify", "post"
};

inline bool on() noexcept {
    static const bool v = [] {
        const char* e = std::getenv("DS41J_HOST_T");
        return e && std::atoi(e) != 0;
    }();
    return v;
}

inline double now() noexcept {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline thread_local double g_sum[kCount]{};
inline thread_local long   g_n[kCount]{};
inline thread_local double g_last = 0.0;
inline thread_local int    g_steps = 0;
inline thread_local bool   g_in_uma_step = false;

inline bool in_uma_step() noexcept { return on() && g_in_uma_step; }

struct UmaScope {
    UmaScope() noexcept { if (on()) g_in_uma_step = true; }
    ~UmaScope() noexcept { g_in_uma_step = false; }
};

inline void reset_idle() noexcept {
    if (on()) g_last = 0.0;
}

// lap(id): time since the previous lap goes to id
inline void lap(Id id) noexcept {
    if (!on()) return;
    const double t = now();
    if (g_last > 0.0) {
        g_sum[id] += t - g_last;
        ++g_n[id];
    }
    g_last = t;
}

inline void add(Id id, double us) noexcept {
    if (!in_uma_step()) return;
    g_sum[id] += us;
    ++g_n[id];
}

inline void step_done(int rank) noexcept {
    if (!on()) return;
    if (++g_steps < 200) return;
    char buf[512];
    int o = std::snprintf(buf, sizeof buf, "[host_t r%d]", rank);
    for (int i = 0; i < kCount; ++i) {
        if (g_n[i] && o > 0 && static_cast<size_t>(o) < sizeof(buf)) {
            int n = std::snprintf(buf + o, sizeof(buf) - static_cast<size_t>(o),
                                  " %s %.0f", kName[i], g_sum[i] / g_n[i]);
            if (n > 0) o += n;
        }
        g_sum[i] = 0.0;
        g_n[i] = 0;
    }
    std::fprintf(stderr, "%s us\n", buf);
    g_steps = 0;
}

}  // namespace ds41j::hostt
