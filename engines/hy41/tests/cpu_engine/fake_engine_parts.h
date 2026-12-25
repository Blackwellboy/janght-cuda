#pragma once
#include "hy41_engine.h"

namespace fake {
struct Counters {
    long kv_rows_outside = 0;        // KV rows written past the end of the cache
    long kv_rows_of_other_text = 0;  // KV rows read by attention that belong to another position or word
    long broadcasts = 0;             // Engram broadcasts this rank took part in
};
extern Counters count;
extern uint32_t engram_masks[4];     // Engram tables each other rank has
inline int32_t next_word(int32_t w) { return 1000 + (w * 31 + 7) % 50000; }
} // namespace fake
