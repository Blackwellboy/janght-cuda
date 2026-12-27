// The dispatcher and the engine's output format choice are the real source. The kernels only leave their name in a log.
#include "ds41j_config.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <vector>

struct __nv_bfloat16 { uint16_t v; };
struct float2 { float x, y; };
struct dim3 { int x, y, z; dim3(int a, int b = 1, int c = 1) : x(a), y(b), z(c) {} };
using cudaStream_t = void*;
#define CUDA_CHECK(x) ((void)(x))
static int cudaGetDevice(int* d) { return *d = 0; }

using namespace ds41j;
constexpr int kSwaNvf4Stride = 368;
static int sms = 20;
static int current_device_sm_count() { return sms; }
static bool exact;
namespace kernels { bool exact_batch_mode() { return exact; } }
namespace attn { bool pf_attn_nvfp4_active() { return sms <= 64; } }
using attn::pf_attn_nvfp4_active;
static int splitkv_swa_splits(int) { return 1; }

static std::vector<std::string> calls;
template<class... A> static void launch(const char* name, const A&...) { calls.push_back(name); }

struct KvPool {
    int kv_world_size() { return 1; }
    int max_pages_per_src() { return 1; }
    __nv_bfloat16* d_win_ring() { return nullptr; }
    int* d_page_tables() { return nullptr; }
    int peer_ptrs() { return 0; }
};
struct AttnWorkspace {
    int32_t *d_topk_staged = nullptr, *d_topk_comp = nullptr;
    uint8_t* d_kv_stage_all = nullptr;
    float2* d_rope_cs = nullptr;
    __nv_bfloat16* d_idx_q = nullptr;
    float *d_split_o = nullptr, *d_split_max = nullptr, *d_split_sum = nullptr;
    int max_M = 0;
};
static int commits;
static void kv_commit_swa_ring(KvPool&, int, int, const __nv_bfloat16*, int, int, cudaStream_t) { ++commits; }
#include "dispatch.inc"

static bool engine_fuses(int M_cur, int heads_local_) {
    const bool fuse_q = kernels::exact_batch_mode() && M_cur <= 16;
    struct { struct { const void *w_nvfp4 = "", *s_nvfp4 = ""; } wo_a; } lw;
    struct { size_t max_M = 2048, max_K = 32768; } mws_;
    const int m_pad128 = (M_cur + 127) & ~127, max_prefill_chunk_ = 2048;
#include "fuse.inc"
    return fuse_att_nv4;
}

int main() {
    unsetenv("DS41J_PF_ATTN_NVFP4");
    KvPool pool;
    AttnWorkspace aws;
    std::vector<__nv_bfloat16> q(8);
    std::vector<float2> cs(8);
    std::vector<float> split(8);
    std::vector<uint8_t> out(8);
    aws.d_idx_q = q.data();
    aws.d_rope_cs = cs.data();
    aws.d_split_o = split.data();
    aws.max_M = 2048;
    const double freq = 1;
    auto read = [&](int M, int end, int heads, int ratio) {
        calls.clear();
        commits = 0;
        const bool nv4 = engine_fuses(M, heads);
        csa2_sparse_flash_attn(pool, aws, 0, 3, ratio ? 0 : -1, ratio, q.data(), q.data(), split.data(), q.data(),
                               end - M, M, heads, nullptr, &freq, nv4 ? out.data() : nullptr,
                               nv4 ? out.data() : nullptr, true, false, 0, nv4);
        calls.push_back(nv4 ? "4-bit output" : "BF16 output");
        return calls;
    };
    int bad = 0;
    for (int heads : {64, 32, 16}) for (int ratio : {0, 4, 8}) for (int end : {63, 126, 5000}) {
        exact = false;
        sms = 20;
        const auto fresh = read(63, end, heads, ratio);
        for (int M = 1; M <= 63; ++M) {
            const auto tail = read(M, end, heads, ratio);
            if (tail != fresh || commits != 1) {
                if (!bad++) printf("FAIL: %d heads, last %d rows: %s and %s, a 63-row read: %s and %s\n", heads, M,
                                   tail[0].c_str(), tail[tail.size() - 2].c_str(), fresh[0].c_str(), fresh[fresh.size() - 2].c_str());
            }
        }
        // Exact mode and larger GPUs never use the 4-bit kernel.
        for (int big = 0; big < 2; ++big) for (int M = 1; M <= 17; ++M) {
            exact = !big;
            sms = big ? 188 : 20;
            for (const auto& c : read(M, end, heads, ratio))
                if (c.find("nvf4") != std::string::npos || c == "4-bit output") ++bad;
            // One row on 16 heads can still commit its own window entry inside the kernel.
            const bool inside = M == 1 && heads == 16 && calls[0] == "k_csa2_sparse_flash_attn";
            const bool split_kv = calls[0] == "k_csa2_splitkv_part" || calls[0] == "k_precompute_post_rope_cs";
            if (commits != ((inside || split_kv) ? 0 : 1)) ++bad;
        }
    }
    if (bad) { printf("%d mismatches\n", bad); return 1; }
    puts("ok: 1 to 63 rows use the same attention kernels and output format as a fresh read");
}
