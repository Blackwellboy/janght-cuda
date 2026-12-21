#pragma once
// The random draw behind every sampled word. It depends only on the request's seed, the word's position in the sequence
// and the word itself, so the drafter can be given the very same draw as the verify pass that follows it.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>

namespace ds41j {

// DS41J_SPEC_TEMP: guess ahead at temperature > 0 too (default 1). A guess is kept only when it equals the word the sampler
// picks for that position, so for a given seed the reply is the same with or without it. 0: one word a step, as before.
// For up to DS41J_SPEC_TEMP_USERS users at once (default 8): with more, a guessed row costs as much time as it wins.
inline bool spec_temp(int users) {
    static const int most = [] {
        const char* e = std::getenv("DS41J_SPEC_TEMP");
        if (e && std::atoi(e) == 0) return 0;
        const char* u = std::getenv("DS41J_SPEC_TEMP_USERS");
        return (u && std::atoi(u) > 0) ? std::atoi(u) : 8;
    }();
    return users <= most;
}

#ifdef __CUDACC__
__device__ __forceinline__ uint4 philox4x32_10(uint4 ctr, uint2 key) {
    constexpr uint32_t kM0 = 0xD2511F53u;
    constexpr uint32_t kM1 = 0xCD9E8D57u;
    constexpr uint32_t kW0 = 0x9E3779B9u;
    constexpr uint32_t kW1 = 0xBB67AE85u;
#pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint64_t p0 = static_cast<uint64_t>(kM0) * ctr.x;
        uint64_t p1 = static_cast<uint64_t>(kM1) * ctr.z;
        uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        uint32_t lo0 = static_cast<uint32_t>(p0);
        uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        uint32_t lo1 = static_cast<uint32_t>(p1);
        ctr = make_uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
        key.x += kW0;
        key.y += kW1;
    }
    return ctr;
}

__device__ __forceinline__ double philox_gumbel_f64(uint64_t seed, uint64_t step, uint32_t vocab_id) {
    uint4 ctr = make_uint4(vocab_id, static_cast<uint32_t>(step), static_cast<uint32_t>(step >> 32), 0x47554D42u);
    uint2 key = make_uint2(static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32));
    uint4 rnd = philox4x32_10(ctr, key);
    uint64_t u53 = ((static_cast<uint64_t>(rnd.x) << 21) ^ static_cast<uint64_t>(rnd.y)) & ((1ULL << 53) - 1ULL);
    if (u53 == 0ULL) u53 = 1ULL;
    if (u53 >= ((1ULL << 53) - 1ULL)) u53 = (1ULL << 53) - 2ULL;
    double u = static_cast<double>(u53) * (1.0 / 9007199254740992.0); // 2^-53
    return -log(-log(u));
}
#endif

}  // namespace ds41j
