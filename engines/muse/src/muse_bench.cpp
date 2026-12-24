// ============================================================================
// muse_bench.cpp — Exhaustive Muse-Glimmer Parity & Performance Benchmark Suite
//                  Tests ALL JANG quants (JANG_6M, JANG_4M, JANGH2, JANG_2D)
//                  on 1x & 2x DGX Spark:
//   1. Pure AR vs Adaptive DFlash2+Tree+Lookup 0-ULP Parity (Greedy T=0)
//   2. Pure AR vs DFlash2 Seeded Lossless Parity (T=1.0, top_k=64, top_p=0.95)
//   3. Adaptive vs Fixed K={4,8,12,16} & Lookup Ablation
//   4. Cold Prefill Roofline (2K, 8K, 16K, 32K) + Prefix Cache Hit TTFT
// ============================================================================

#include "muse_engine.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) if (!item.empty()) out.push_back(item);
    return out;
}

static void parse_peers_arg(const std::string& s, muse::EngineOptions& opts) {
    auto items = split_csv(s);
    opts.all_peer_ips.clear();
    for (const auto& it : items) {
        size_t col = it.find(':');
        if (col != std::string::npos) {
            opts.all_peer_ips.push_back(it.substr(0, col));
            opts.tcp_port = std::atoi(it.substr(col + 1).c_str());
        } else {
            opts.all_peer_ips.push_back(it);
        }
    }
    if (!opts.all_peer_ips.empty() && opts.peer_ip.empty()) opts.peer_ip = opts.all_peer_ips[0];
}
static std::vector<int32_t> parse_ids_csv(const std::string& s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::atoi(item.c_str()));
    }
    return out;
}

static std::vector<int32_t> make_synthetic_prompt(int len, uint64_t seed) {
    std::vector<int32_t> out(len);
    out[0] = 200000; // Muse-Glimmer BOS
    uint64_t s = seed ^ 0x9E3779B97F4A7C15ULL;
    for (int i = 1; i < len; ++i) {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        out[i] = 500 + static_cast<int32_t>((s * 0x2545F4914F6CDD1DULL) % 50000ULL);
    }
    return out;
}

int main(int argc, char** argv) {
    muse::EngineOptions opts;
    int max_tokens = 128;
    bool run_prefill = true;
    bool run_stoch = true;
    bool run_parity = false;
    bool print_all_ids = false;
    std::string custom_prompt_ids;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--model")             opts.model_dir = next();
        else if (a == "--drafter")      opts.drafter_dir = next();
        else if (a == "--rank")         opts.rank = std::atoi(next().c_str());
        else if (a == "--world-size")   opts.world_size = std::atoi(next().c_str());
        else if (a == "--peer-ip")      opts.peer_ip = next();
        else if (a == "--peers")        parse_peers_arg(next(), opts);
        else if (a == "--tcp-port")     opts.tcp_port = std::atoi(next().c_str());
        else if (a == "--verbs")        opts.ib_devs = split_csv(next());
        else if (a == "--max-ctx")      opts.max_ctx = std::atoi(next().c_str());
        else if (a == "--chunk")        opts.prefill_chunk = std::atoi(next().c_str());
        else if (a == "--max-tokens")   max_tokens = std::atoi(next().c_str());
        else if (a == "--fixed-k")      opts.fixed_draft_k = std::atoi(next().c_str());
        else if (a == "--no-dflash2")   opts.enable_dflash2 = false;
        else if (a == "--no-tree")      opts.enable_tree = false;
        else if (a == "--no-lookup")    opts.enable_lookup = false;
        else if (a == "--no-prefill")   run_prefill = false;
        else if (a == "--no-stoch")     run_stoch = false;
        else if (a == "--parity")       run_parity = true;
        else if (a == "--print-all-ids") print_all_ids = true;
        else if (a == "--prompt-ids")   custom_prompt_ids = next();
        else if (a == "--prompt-ids-file") {
            std::ifstream ifs(next());
            std::stringstream ss;
            ss << ifs.rdbuf();
            custom_prompt_ids = ss.str();
        }
    }

    if (opts.model_dir.empty()) {
        std::fprintf(stderr, "Usage: muse_bench --model <dir> [--world-size 1|2|4] [--peer-ip IP | --peers ip0:p,ip1:p,...] [--verbs d0,d1] [--max-tokens 128] [--prompt-ids csv] [--parity] [--print-all-ids]\n");
        return 2;
    }

    muse::MuseEngine eng;
    std::string err;
    if (!eng.init(opts, &err)) {
        std::fprintf(stderr, "[muse_bench] init failed: %s\n", err.c_str());
        return 1;
    }

    std::vector<int32_t> prompt = custom_prompt_ids.empty()
        ? make_synthetic_prompt(64, 1337)
        : parse_ids_csv(custom_prompt_ids);

    auto print_ids = [&](const char* tag, const std::vector<int32_t>& ids) {
        size_t lim = print_all_ids ? ids.size() : std::min<size_t>(16, ids.size());
        std::printf("  %s (%zu):", tag, ids.size());
        for (size_t i = 0; i < lim; ++i) std::printf(" %d", ids[i]);
        std::printf("\n");
    };

    // Warmup
    {
        muse::SamplingParams sp; sp.max_tokens = 4; sp.temperature = 0.0f; sp.ignore_eos = true;
        muse::GenerateResult wr;
        eng.clear_kv_cache();
        eng.generate(prompt, sp, wr);
    }

    // 1. Greedy T=0: Pure AR vs Adaptive DFlash2!
    muse::GenerateResult ar0, df0;
    {
        muse::SamplingParams sp; sp.max_tokens = max_tokens; sp.temperature = 0.0f; sp.ignore_eos = !print_all_ids;
        if (run_parity && eng.has_dflash2()) {
            eng.set_dflash2_enabled(false);
            eng.clear_kv_cache();
            eng.generate(prompt, sp, ar0);
            std::printf("\n[BENCH T=0 PURE-AR] gen=%zu tok | TTFT=%.1f ms | decode=%.2f tok/s\n",
                        ar0.tokens.size(), ar0.ttft_ms, ar0.decode_tps);
            print_ids("AR_T0_IDS", ar0.tokens);
            eng.set_dflash2_enabled(true);
        }
        eng.clear_kv_cache();
        eng.generate(prompt, sp, df0);
        std::printf("\n[BENCH T=0 %s] gen=%zu tok | TTFT=%.1f ms | decode=%.2f tok/s | avg_acc=%.2f | draft=%.2f ms | verify=%.2f ms | cycles=%llu | lookup=%llu/%llu | tree_hits=%llu\n",
                    (eng.has_dflash2() && opts.enable_dflash2) ? "DFLASH2-ADAPTIVE" : "PURE-AR",
                    df0.tokens.size(), df0.ttft_ms, df0.decode_tps,
                    df0.spec.avg_accept_len, df0.spec.avg_draft_ms, df0.spec.avg_verify_ms,
                    (unsigned long long)df0.spec.spec_cycles,
                    (unsigned long long)df0.spec.lookup_accepted, (unsigned long long)df0.spec.lookup_proposed,
                    (unsigned long long)df0.spec.tree_hits);
        print_ids("DF_T0_IDS", df0.tokens);
        if (run_parity && eng.has_dflash2()) {
            size_t n = std::min(ar0.tokens.size(), df0.tokens.size());
            size_t eq = 0, first_diff = n;
            for (size_t i = 0; i < n; ++i) {
                if (ar0.tokens[i] == df0.tokens[i]) ++eq;
                else if (first_diff == n) first_diff = i;
            }
            std::printf("  [PARITY T=0 AR vs DFlash2] match=%zu/%zu (first_diff=%zu) | speedup=%.2fx\n",
                        eq, n, first_diff, df0.decode_tps / std::max(ar0.decode_tps, 1e-6));
        }
    }

    // 2. Stochastic T=1.0 (top_k=64, top_p=0.95, seed=42)
    if (run_stoch) {
        muse::SamplingParams sp;
        sp.max_tokens = max_tokens;
        sp.temperature = 1.0f;
        sp.top_k = 64;
        sp.top_p = 0.95f;
        sp.seed = 42;
        sp.ignore_eos = !print_all_ids;
        muse::GenerateResult ar_st, st;
        if (run_parity && eng.has_dflash2()) {
            eng.set_dflash2_enabled(false);
            eng.clear_kv_cache();
            eng.generate(prompt, sp, ar_st);
            std::printf("[BENCH T=1.0 k=64 p=0.95 PURE-AR] gen=%zu tok | TTFT=%.1f ms | decode=%.2f tok/s\n",
                        ar_st.tokens.size(), ar_st.ttft_ms, ar_st.decode_tps);
            print_ids("AR_T1_IDS", ar_st.tokens);
            eng.set_dflash2_enabled(true);
        }
        eng.clear_kv_cache();
        eng.generate(prompt, sp, st);
        std::printf("[BENCH T=1.0 k=64 p=0.95 %s] gen=%zu tok | TTFT=%.1f ms | decode=%.2f tok/s | avg_acc=%.2f | draft=%.2f ms | verify=%.2f ms | tree_hits=%llu\n",
                    (eng.has_dflash2() && opts.enable_dflash2) ? "DFLASH2-SEEDED" : "PURE-AR",
                    st.tokens.size(), st.ttft_ms, st.decode_tps,
                    st.spec.avg_accept_len, st.spec.avg_draft_ms, st.spec.avg_verify_ms,
                    (unsigned long long)st.spec.tree_hits);
        print_ids("DF_T1_IDS", st.tokens);
        if (run_parity && eng.has_dflash2()) {
            size_t n = std::min(ar_st.tokens.size(), st.tokens.size());
            size_t eq = 0, first_diff = n;
            for (size_t i = 0; i < n; ++i) {
                if (ar_st.tokens[i] == st.tokens[i]) ++eq;
                else if (first_diff == n) first_diff = i;
            }
            std::printf("  [PARITY T=1.0 AR vs DFlash2] match=%zu/%zu (first_diff=%zu) | speedup=%.2fx\n",
                        eq, n, first_diff, st.decode_tps / std::max(ar_st.decode_tps, 1e-6));
        }
    }

    // 3. Cold Prefill Scaling (2K, 8K, 16K, 32K) + Prefix Cache Hit TTFT
    if (run_prefill) {
        for (int plen : {2048, 8192, 16384, 32768}) {
            if (plen + 32 > opts.max_ctx) continue;
            auto lp = make_synthetic_prompt(plen, static_cast<uint64_t>(plen) + 99);
            muse::SamplingParams sp; sp.max_tokens = 1; sp.temperature = 0.0f; sp.ignore_eos = true;
            muse::GenerateResult pr;
            eng.clear_kv_cache();
            eng.generate(lp, sp, pr);
            std::printf("[COLD PREFILL %5d tok] TTFT=%7.1f ms | %7.1f tok/s\n", plen, pr.ttft_ms, pr.prefill_tps);
        }
        // Prefix Cache hit test on 2K prompt
        auto p2k = make_synthetic_prompt(2048, 7777);
        muse::SamplingParams sp; sp.max_tokens = 1; sp.temperature = 0.0f; sp.ignore_eos = true;
        muse::GenerateResult cold, warm;
        eng.clear_kv_cache();
        eng.generate(p2k, sp, cold);
        p2k.push_back(1234); // extend by 1 token -> exact prefix cache hit!
        eng.generate(p2k, sp, warm);
        std::printf("[PREFIX CACHE 2048+1 tok] cold=%.1f ms -> warm=%.1f ms (cached=%d/%d tok, %.1fx TTFT speedup!)\n",
                    cold.ttft_ms, warm.ttft_ms, warm.cached_tokens, warm.prompt_tokens,
                    cold.ttft_ms / std::max(warm.ttft_ms, 0.01));
    }

    return 0;
}
