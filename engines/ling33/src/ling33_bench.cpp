// ============================================================================
// ling33_bench.cpp — Comprehensive Real-Silicon Verification & Benchmark Suite
//   - 0-ULP Greedy Parity (AR == DSpark+SAM exact token match!)
//   - Exact FP64 NLL Verification (chunked prefill vs M=1 step-by-step)
//   - Cold Prefill Scaling (4K, 8K, 16K, 32K) + Warm Branching Prefix Replay TTFT
//   - Sustained Multi-Turn Long-Horizon Agentic Decode (Prose, Easy Code, JSON)
//   - 32K Needle-In-A-Haystack (NIAH) Recall Test
// ============================================================================

#define LING33_WITH_CUDA 1
#include "ling33_engine.h"
#include "ling33_server.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

using namespace ling33;

static std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) if (!item.empty()) out.push_back(item);
    return out;
}

int main(int argc, char** argv) {
    EngineConfig cfg;
    cfg.rank = 0; cfg.world_size = 1;
    cfg.comm_cfg.rank = 0; cfg.comm_cfg.world_size = 1; cfg.comm_cfg.tcp_port = 29833;

    int max_tokens = 128;
    std::vector<int> prefill_lens;
    std::vector<int> batch_sizes;
    bool run_parity = true;
    bool run_nll = false;
    bool run_multiturn = false;
    bool run_niah = false;
    int niah_ctx = 32768;
    std::string prompt_override;

    auto print_usage = []() {
        std::fprintf(stderr, "Usage: ling33_bench --pack <dir> [--tp 1|2] [--max-tokens 128] [--prefill-len 4096] [--nll] [--multiturn] [--niah] [--profile]\n");
    };
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") { print_usage(); return 0; }
        auto need = [&](const char* opt) -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "[ling33_bench] missing argument for %s\n", opt); std::exit(1); }
            return argv[++i];
        };
        if (a == "--pack")              cfg.pack_dir = need("--pack");
        else if (a == "--tp")           cfg.world_size = cfg.comm_cfg.world_size = std::atoi(need("--tp"));
        else if (a == "--port")         cfg.comm_cfg.tcp_port = std::atoi(need("--port"));
        else if (a == "--ib-devs")      cfg.comm_cfg.ib_devs = split_csv(need("--ib-devs"));
        else if (a == "--gid")          cfg.comm_cfg.gid_index = std::atoi(need("--gid"));
        else if (a == "--max-ctx")      cfg.max_seq_len = std::atoi(need("--max-ctx"));
        else if (a == "--max-tokens")   max_tokens = std::atoi(need("--max-tokens"));
        else if (a == "--prefill-len") {
            for (const auto& s : split_csv(need("--prefill-len"))) {
                int v = std::atoi(s.c_str());
                if (v > 0) prefill_lens.push_back(v);
            }
        }
        else if (a == "--batch") {
            for (const auto& s : split_csv(need("--batch"))) {
                int v = std::atoi(s.c_str());
                if (v > 0) batch_sizes.push_back(v);
            }
        }
        else if (a == "--draft-k")      cfg.dspark_draft_k = std::atoi(need("--draft-k"));
        else if (a == "--conf-stop")    cfg.dspark_conf_stop = std::strtof(need("--conf-stop"), nullptr);
        else if (a == "--no-dspark")    cfg.enable_dspark = false;
        else if (a == "--no-graphs")    cfg.enable_graphs = false;
        else if (a == "--no-parity")    run_parity = false;
        else if (a == "--nll")          run_nll = true;
        else if (a == "--multiturn")    run_multiturn = true;
        else if (a == "--niah")         run_niah = true;
        else if (a == "--niah-ctx")     niah_ctx = std::atoi(need("--niah-ctx"));
        else if (a == "--prompt")       prompt_override = need("--prompt");
        else if (a == "--profile")      cfg.profile_layers = true;
        else { std::fprintf(stderr, "[ling33_bench] unknown option: %s\n", a.c_str()); print_usage(); return 1; }
    }

    if (cfg.pack_dir.empty()) {
        print_usage();
        return 1;
    }

    Tokenizer tok;
    std::string err;
    if (!tok.load(cfg.pack_dir, &err)) {
        std::fprintf(stderr, "[ling33_bench] tokenizer load failed: %s\n", err.c_str());
        return 1;
    }

    Ling33Engine engine;
    if (!engine.init(cfg, &err)) {
        std::fprintf(stderr, "[ling33_bench] engine init failed: %s\n", err.c_str());
        return 1;
    }

    auto make_chat = [&](const std::string& user_msg) {
        std::vector<Tokenizer::ChatMessage> msgs = {{"user", user_msg, "", ""}};
        return tok.encode(tok.format_chat(msgs, "", true, false));
    };

    // 1. Exact FP64 NLL verification
    if (run_nll) {
        std::string txt = "The NVIDIA Blackwell architecture introduces native FP4 and FP8 Tensor Cores with microscaling UE8M0 block exponents, enabling lossless high-throughput inference for massive Mixture-of-Experts language models.";
        auto ids = tok.encode(txt);
        double nll_pf = 0.0, nll_m1 = 0.0;
        if (!engine.compute_prompt_nll(ids, nll_pf, false)) { engine.stop_workers(); return 1; }
        if (!engine.compute_prompt_nll(ids, nll_m1, true)) { engine.stop_workers(); return 1; }
        std::printf("[NLL] tokens=%zu | chunked=%.6f | m1_step=%.6f | delta=%.6f\n",
                    ids.size(), nll_pf, nll_m1, std::abs(nll_pf - nll_m1));
    }

    // 2. Greedy 0-ULP AR vs DSpark Parity + Prose & Easy Code Decode Benchmarks
    const std::string prose_p = prompt_override.empty()
        ? "Write a detailed, well-structured technical essay explaining how modern distributed storage systems guarantee consensus and durability across network partitions."
        : prompt_override;
    const std::string code_p = "Write a complete, self-contained C++17 lock-free ring buffer (SPSC) with full comments, unit tests, and benchmark harness.";

    auto run_bench_case = [&](const char* label, const std::string& p_txt, bool check_parity) {
        auto ids = make_chat(p_txt);
        SamplingParams sp;
        sp.temperature = 0.0f;
        sp.max_tokens  = max_tokens;

        std::vector<int32_t> ar_out, ds_out;
        StepTiming t_ar{}, t_ds{};

        engine.reset_sequence();
        sp.use_dspark = false;
        if (!engine.generate(ids, sp, ar_out, &t_ar)) return false;
        std::printf("[%s AR]     prompt=%d gen=%d | pf=%.1f tok/s (%.1f ms) | dec=%.2f tok/s (%.1f ms)\n",
                    label, t_ar.prompt_tokens, t_ar.generated_tokens, t_ar.prefill_tps, t_ar.prefill_ms,
                    t_ar.decode_tps, t_ar.decode_ms);

        if (engine.has_dspark()) {
            engine.reset_sequence();
            sp.use_dspark = true;
            if (!engine.generate(ids, sp, ds_out, &t_ds)) return false;
            int mismatch = 0;
            if (check_parity) {
                const size_t n = std::min(ar_out.size(), ds_out.size());
                for (size_t i = 0; i < n; ++i) if (ar_out[i] != ds_out[i]) ++mismatch;
                if (ar_out.size() != ds_out.size()) mismatch += static_cast<int>(std::abs((int)ar_out.size() - (int)ds_out.size()));
            }
            std::printf("[%s DSpark] prompt=%d gen=%d | dec=%.2f tok/s (%.2fx) | avg_acc=%.2f (%d/%d) | 0-ULP mismatch=%d\n",
                        label, t_ds.prompt_tokens, t_ds.generated_tokens,
                        t_ds.decode_tps, (t_ar.decode_tps > 0 ? t_ds.decode_tps / t_ar.decode_tps : 0.0),
                        t_ds.avg_accept_len, t_ds.dspark_accepted, t_ds.dspark_drafted, mismatch);
            if (check_parity && mismatch != 0) {
                std::fprintf(stderr, "ERROR: 0-ULP parity mismatch on %s!\n", label);
            }
        }
        std::string preview = tok.decode(engine.has_dspark() ? ds_out : ar_out, true);
        if (preview.size() > 200) preview.resize(200);
        std::printf("[%s sample] %s\n", label, preview.c_str());
        return true;
    };

    if (!run_bench_case("PROSE", prose_p, run_parity) ||
        (prompt_override.empty() && !run_bench_case("CODE", code_p, run_parity))) {
        engine.stop_workers();
        return 1;
    }

    // 3. Cold Prefill + Full-Hit & Delta Warm Prefix Cache Replay Benchmarks
    for (int prefill_len : prefill_lens) {
        std::string hdr = "Benchmark cold prefill sequence target=" + std::to_string(prefill_len) + " tokens. ";
        std::string filler = "The quick brown fox jumps over the lazy dog while distributed consensus protocols verify every replicated state machine transition deterministically. ";
        auto hids = tok.encode(hdr);
        auto fids = tok.encode(filler);
        std::vector<int32_t> long_ids;
        long_ids.reserve(prefill_len);
        for (int32_t id : hids) {
            long_ids.push_back(id);
            if (static_cast<int>(long_ids.size()) >= prefill_len) break;
        }
        while (static_cast<int>(long_ids.size()) < prefill_len) {
            for (int32_t id : fids) {
                long_ids.push_back(id);
                if (static_cast<int>(long_ids.size()) >= prefill_len) break;
            }
        }
        SamplingParams sp; sp.max_tokens = 16; sp.temperature = 0.0f; sp.use_dspark = engine.has_dspark();
        std::vector<int32_t> out1, out_hit, out2;
        StepTiming t1{}, t_hit{}, t2{};
        engine.reset_sequence();
        if (!engine.generate(long_ids, sp, out1, &t1)) { engine.stop_workers(); return 1; }
        std::printf("[PREFILL COLD %d] pf=%.1f tok/s (ttft=%.1f ms) | dec=%.2f tok/s\n",
                    prefill_len, t1.prefill_tps, t1.ttft_ms, t1.decode_tps);

        // Exact 100% full-hit replay (0 prefill tokens -> instant checkpoint restore!)
        if (!engine.generate(long_ids, sp, out_hit, &t_hit)) { engine.stop_workers(); return 1; }
        std::printf("[PREFIX HIT   %d] cached=%d/%d | replay_ttft=%.2f ms | dec=%.2f tok/s\n",
                    prefill_len, t_hit.cached_tokens, t_hit.prompt_tokens, t_hit.ttft_ms, t_hit.decode_tps);

        // Warm delta replay with 9-token follow-up turn!
        auto follow = long_ids;
        auto q = tok.encode(" Summarize the main topic in one sentence.");
        follow.insert(follow.end(), q.begin(), q.end());
        if (!engine.generate(follow, sp, out2, &t2)) { engine.stop_workers(); return 1; }
        std::printf("[PREFIX DELTA %d] cached=%d/%d | replay_ttft=%.2f ms | dec=%.2f tok/s\n",
                    prefill_len, t2.cached_tokens, t2.prompt_tokens, t2.ttft_ms, t2.decode_tps);
    }

    // 4. Multi-Turn Long-Horizon Agentic Benchmark
    if (run_multiturn) {
        engine.reset_sequence();
        std::vector<Tokenizer::ChatMessage> hist;
        hist.push_back({"system", "You are a senior systems engineer. Answer concisely with accurate code and analysis.", "", ""});
        const char* turns[4] = {
            "Explain zero-copy RDMA RoCEv2 ring allreduce in 3 bullet points.",
            "Now write a minimal C++ struct for a 256-byte cache-line-aligned GPU/CPU control ring.",
            "Add a lock-free poll loop with exponential backoff and fault detection to that struct.",
            "Finally, write a 5-line unit test verifying the struct size and alignment."
        };
        for (int t = 0; t < 4; ++t) {
            hist.push_back({"user", turns[t], "", ""});
            auto ids = tok.encode(tok.format_chat(hist, "", true, false));
            SamplingParams sp; sp.max_tokens = 96; sp.temperature = 0.0f; sp.use_dspark = engine.has_dspark();
            std::vector<int32_t> out;
            StepTiming tm{};
            if (!engine.generate(ids, sp, out, &tm)) { engine.stop_workers(); return 1; }
            std::string ans = tok.decode(out, true);
            hist.push_back({"assistant", ans, "", ""});
            std::printf("[MULTITURN T%d] prompt=%d cached=%d | ttft=%.1f ms | gen=%d | dec=%.2f tok/s (acc=%.2f)\n",
                        t + 1, tm.prompt_tokens, tm.cached_tokens, tm.ttft_ms, tm.generated_tokens, tm.decode_tps, tm.avg_accept_len);
        }
    }

    // 5. Needle-In-A-Haystack (NIAH) Recall Test
    if (run_niah) {
        const std::string needle = " IMPORTANT RECORD: The secret Blackwell verification passkey is RUBY-FALCON-94217. Remember this passkey exactly. ";
        const std::string hay = "In distributed machine learning clusters, careful bandwidth orchestration across network fabrics and memory hierarchies ensures sustained compute utilization across every layer. ";
        auto n_ids = tok.encode(needle);
        auto h_ids = tok.encode(hay);
        std::vector<int32_t> prompt;
        const int half = std::max(512, (niah_ctx - 256) / 2);
        while (static_cast<int>(prompt.size()) < half) prompt.insert(prompt.end(), h_ids.begin(), h_ids.end());
        prompt.insert(prompt.end(), n_ids.begin(), n_ids.end());
        while (static_cast<int>(prompt.size()) < niah_ctx - 64) prompt.insert(prompt.end(), h_ids.begin(), h_ids.end());
        auto ask = tok.encode("\nQuestion: What is the exact secret Blackwell verification passkey mentioned above?\nAnswer: The passkey is ");
        prompt.insert(prompt.end(), ask.begin(), ask.end());

        engine.reset_sequence();
        SamplingParams sp; sp.max_tokens = 96; sp.temperature = 0.0f; sp.use_dspark = engine.has_dspark();
        std::vector<int32_t> out;
        StepTiming tm{};
        if (!engine.generate(prompt, sp, out, &tm)) { engine.stop_workers(); return 1; }
        std::string ans = tok.decode(out, true);
        const bool pass = (ans.find("RUBY-FALCON-94217") != std::string::npos);
        std::printf("[NIAH %d] %s | pf=%.1f tok/s (%.1f ms) | ans=\"%s\"\n",
                    static_cast<int>(prompt.size()), pass ? "PASS" : "FAIL", tm.prefill_tps, tm.prefill_ms, ans.c_str());
    }

    // 6. Multi-Slot Continuous Batching Throughput & 0-ULP Parity (B = 4, 8)
    for (int B : batch_sizes) {
        if (B > engine.max_batch_size()) {
            std::printf("[BATCH C=%d] skipped (max_batch_size=%d)\n", B, engine.max_batch_size());
            continue;
        }
        const char* bank[8] = {
            "Write a concise technical overview of RDMA RoCEv2 zero-copy transport.",
            "Implement a thread-safe LRU cache in C++17 with O(1) lookup and eviction.",
            "Explain how Blackwell Tensor Core block-scaled MXFP8 matrix multiplication works.",
            "Summarize the CAP theorem and linearizability vs eventual consistency.",
            "Write a Python async generator that rate-limits concurrent HTTP calls.",
            "Describe how hybrid recurrent-attention models combine linear SSM with sparse MLA.",
            "Implement lock-free ring buffer head/tail atomic memory ordering in C++.",
            "Explain NVMe O_DIRECT alignment rules and page-cache bypass on Linux."
        };
        std::vector<std::vector<int32_t>> prompts(static_cast<size_t>(B));
        for (int b = 0; b < B; ++b) {
            std::vector<Tokenizer::ChatMessage> ms = {{"user", bank[b % 8], "", ""}};
            prompts[b] = tok.encode(tok.format_chat(ms, "", true, false));
        }
        SamplingParams sp; sp.max_tokens = std::min(max_tokens, 96); sp.temperature = 0.0f; sp.use_dspark = false;

        // Solo B=1 reference for slot 0 to prove 0-ULP per-slot batch parity!
        std::vector<int32_t> ref0;
        engine.reset_sequence();
        if (!engine.generate(prompts[0], sp, ref0)) { engine.stop_workers(); return 1; }

        // Warmup + timed lockstep C=B batch!
        std::vector<std::vector<int32_t>> outs;
        double pf_ms = 0.0, dec_ms = 0.0;
        if (!engine.generate_batch(prompts, sp, outs, &dec_ms, &pf_ms)) { engine.stop_workers(); return 1; }
        // Second timed pass hits steady-state CUDA Graph for B!
        if (!engine.generate_batch(prompts, sp, outs, &dec_ms, &pf_ms)) { engine.stop_workers(); return 1; }

        int mismatch0 = 0, first_mm = -1;
        const size_t cmp = std::min(ref0.size(), outs[0].size());
        for (size_t i = 0; i < cmp; ++i) {
            if (ref0[i] != outs[0][i]) {
                if (first_mm < 0) first_mm = static_cast<int>(i);
                ++mismatch0;
            }
        }
        const double total_gen = static_cast<double>(B) * static_cast<double>(sp.max_tokens - 1);
        const double agg_tps   = (dec_ms > 0.0) ? (total_gen * 1000.0 / dec_ms) : 0.0;
        std::printf("[BATCH C=%d] agg=%.2f tok/s (per-slot=%.2f tok/s, dec=%.1f ms, pf=%.1f ms) | 0-ULP slot0 mismatch=%d/%zu",
                    B, agg_tps, agg_tps / B, dec_ms, pf_ms, mismatch0, cmp);
        if (first_mm >= 0) std::printf(" (first@%d ref=%d got=%d)", first_mm, ref0[first_mm], outs[0][first_mm]);
        std::printf("\n");
    }

    engine.stop_workers();
    return 0;
}
