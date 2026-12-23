#pragma once

#include "janght_capi.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace ds41j::engram {

// Only used when a pass has no sampler (or the exchange itself failed).
// There is no safe, rank-local return into the next collective.
[[noreturn]] inline void stop_reader(int rank, const char* reason) {
    std::fprintf(stderr, "[ds41j] Rank %d: %s. Discard the reply. Check storage and restart all ranks.\n",
                 rank, reason);
    std::fflush(stderr);
    std::_Exit(EXIT_FAILURE);
}

// Reuse the first row after the existing device-to-host fence. Token IDs
// are nonnegative, filter counts are -1 or nonnegative, score padding is 0.
// The failure marker must be consumed before ANY rank chooses a branch.
template<class Send, class Read>
inline bool checked_exchange(janght_rc_t& status, int rank, int world, bool failed,
                             int32_t& field, Send send, Read first) {
    if (failed) field = INT32_MIN;
    if (!send()) stop_reader(rank, "Cannot verify Engram status, peer exchange failed");
    for (int r = 0; r < world; ++r) {
        if (first(r) != INT32_MIN) continue;
        std::fprintf(stderr, "[ds41j] Engram table read failed on rank %d. Discarding batch. Check storage and restart.\n", r);
        status = JANGHT_ERR_ENGRAM;
        return false;
    }
    return true;
}

} // namespace ds41j::engram
