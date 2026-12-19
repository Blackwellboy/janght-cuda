#pragma once
// Host-side step timers: DS41J_HOST_T=1 prints the mean of each interval every 200 decode steps, on every rank.
#include <chrono>
#include <cstdio>
#include <cstdlib>
namespace ds41j::hostt {
enum Id { kIdle, kPlan, kDraft, kPick, kPrep, kWaitL1, kWaitL14, kVerify, kPost, kCount };
inline const char* kName[kCount] = {"between-steps", "plan", "draft", "pick", "prep", "wait-L1", "wait-L14", "verify", "post"};
inline bool on() { static const bool v = [] { const char* e = std::getenv("DS41J_HOST_T"); return e && std::atoi(e) != 0; }(); return v; }
inline double now() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
inline double g_sum[kCount]{};
inline long   g_n[kCount]{};
inline double g_last = 0.0;
// lap(id): time since the previous lap goes to id
inline void lap(Id id) { if (!on()) return; const double t = now(); if (g_last > 0.0) { g_sum[id] += t - g_last; ++g_n[id]; } g_last = t; }
inline void add(Id id, double us) { if (!on()) return; g_sum[id] += us; ++g_n[id]; }
inline void step_done(int rank) {
    if (!on()) return;
    static int steps = 0;
    if (++steps < 200) return;
    char buf[512]; int o = std::snprintf(buf, sizeof buf, "[host_t r%d]", rank);
    for (int i = 0; i < kCount; ++i) { if (g_n[i]) o += std::snprintf(buf + o, sizeof buf - o, " %s %.0f", kName[i], g_sum[i] / g_n[i]); g_sum[i] = 0.0; g_n[i] = 0; }
    std::fprintf(stderr, "%s us\n", buf); steps = 0;
}
}  // namespace ds41j::hostt
