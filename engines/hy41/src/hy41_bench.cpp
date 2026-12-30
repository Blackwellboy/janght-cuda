// ============================================================================
// hy41_bench.cpp — Exhaustive Verification & Benchmark Harness for Hy4.1-flash
//                  (Pure AR, DFly2.1 Speculative, 0-ULP Parity, Cold Prefill,
//                   Exact Replay TTFT, 32K NIAH Recall, Layer Profiler)
// ============================================================================

#define HY41_WITH_CUDA 1
#include "hy41_engine.h"
#include "hy41_server.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace hy41;
using namespace hy41::server;

static std::string make_niah_prompt(const Hy41Tokenizer& tok, int target_tokens, const std::string& needle, int depth_pct) {
    const std::string filler =
        "The architectural study of distributed systems requires careful attention to bandwidth, "
        "synchronization latency, memory hierarchy locality, and cache-coherent interconnects. ";
    std::vector<int32_t> f_ids = tok.encode(filler, false);
    int f_toks = std::max(1, static_cast<int>(f_ids.size()));
    int reps = std::max(4, (target_tokens - 96) / f_toks);
    int needle_at = (reps * depth_pct) / 100;

    std::string body;
    body.reserve(static_cast<size_t>(reps) * filler.size() + 256);
    for (int i = 0; i < reps; ++i) {
        if (i == needle_at) {
            body += "\nIMPORTANT ARCHIVAL RECORD: " + needle + "\n";
        }
        body += filler;
    }
    ChatMessage m;
    m.role = "user";
    m.content = body + "\nQuestion: What is the exact archival code mentioned in the IMPORTANT ARCHIVAL RECORD? Reply with only the code.";
    std::vector<ChatMessage> msgs = {std::move(m)};
    return tok.apply_chat_template(msgs, "no_think", "", true);
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    EngineConfig cfg;
    cfg.rank = 0;
    std::string tok_path;
    int max_tokens = 128;
    float bench_temp = 0.0f;
    float bench_top_p = 0.95f;
    bool run_ar = true;
    bool run_dfly = true;
    bool run_parity = true;
    bool run_prefill = false;
    bool run_niah = false;
    bool run_nll = false;
    int  bench_batch = 0;
    int  batch_tokens = 128;
    int  batch_prompt_pad = 0;
    std::string image_path;
    std::string image_prompt = "Describe this image accurately, including any exact text, numbers, shapes, and colors you see.";
    bool explicit_all = false;
    int niah_len = 32768;
    std::vector<int> prefill_lens = {4096, 8192, 16384, 32768};

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if      (a == "--pack" && i + 1 < argc)       cfg.pack_dir = argv[++i];
        else if (a == "--engram-dir" && i + 1 < argc) cfg.engram_dir = argv[++i];
        else if (a == "--tokenizer" && i + 1 < argc)  tok_path = argv[++i];
        else if (a == "--tp" && i + 1 < argc)         cfg.world_size = std::atoi(argv[++i]);
        else if (a == "--peer-ip" && i + 1 < argc)    cfg.comm_cfg.peer_ip = argv[++i];
        else if (a == "--peers" && i + 1 < argc) {
            std::string list = argv[++i];
            size_t p = 0;
            while (p < list.size()) {
                size_t c = list.find(',', p);
                if (c == std::string::npos) c = list.size();
                cfg.comm_cfg.all_peer_ips.push_back(list.substr(p, c - p));
                p = c + 1;
            }
        }
        else if (a == "--tcp-port" && i + 1 < argc)   cfg.comm_cfg.tcp_port = std::atoi(argv[++i]);
        else if (a == "--max-seq" && i + 1 < argc)    cfg.max_seq_len = std::atoi(argv[++i]);
        else if (a == "--max-tokens" && i + 1 < argc) max_tokens = std::atoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc)       bench_temp = std::strtof(argv[++i], nullptr);
        else if (a == "--top-p" && i + 1 < argc)      bench_top_p = std::strtof(argv[++i], nullptr);
        else if (a == "--draft-k" && i + 1 < argc)    cfg.dfly_draft_k = std::atoi(argv[++i]);
        else if (a == "--no-fuse012")                 cfg.dfly_fuse012 = false;
        else if (a == "--conf-stop" && i + 1 < argc)  cfg.dfly_conf_stop = std::strtof(argv[++i], nullptr);
        else if (a == "--no-dfly2")                   { cfg.enable_dfly2 = false; run_dfly = false; run_parity = false; }
        else if (a == "--no-engram")                  cfg.enable_engram = false;
        else if (a == "--no-vision")                  cfg.enable_vision = false;
        else if (a == "--image" && i + 1 < argc)      { image_path = argv[++i]; if (!explicit_all) { run_ar = false; run_dfly = false; run_parity = false; } }
        else if (a == "--image-prompt" && i + 1 < argc) image_prompt = argv[++i];
        else if (a == "--profile")                    cfg.profile_layers = true;
        else if (a == "--prefill")                    run_prefill = true;
        else if (a == "--niah")                       run_niah = true;
        else if (a == "--niah-len" && i + 1 < argc)   { run_niah = true; niah_len = std::atoi(argv[++i]); }
        else if (a == "--only-prefill")               { run_ar = false; run_dfly = false; run_parity = false; run_prefill = true; }
        else if (a == "--nll")                        run_nll = true;
        else if (a == "--nll-only")                   { run_ar = false; run_dfly = false; run_parity = false; run_prefill = false; run_niah = false; run_nll = true; }
        else if (a == "--batch" && i + 1 < argc)      { bench_batch = std::atoi(argv[++i]); cfg.max_batch = std::max(cfg.max_batch, bench_batch); run_ar = false; run_dfly = false; run_parity = false; }
        else if (a == "--batch-tokens" && i + 1 < argc) batch_tokens = std::atoi(argv[++i]);
        else if (a == "--batch-ctx" && i + 1 < argc)  cfg.batch_slot_ctx = std::atoi(argv[++i]);
        else if (a == "--batch-pad" && i + 1 < argc)  batch_prompt_pad = std::atoi(argv[++i]);
        else if (a == "--all")                        { explicit_all = true; run_ar = true; run_dfly = true; run_parity = true; run_prefill = true; run_niah = true; run_nll = true; }
    }

    if (cfg.pack_dir.empty()) {
        std::fprintf(stderr, "Usage: %s --pack <dir> --tp <1|2|4> [--peers ...] [--all] [--profile]\n", argv[0]);
        return 1;
    }
    if (tok_path.empty()) tok_path = cfg.pack_dir + "/tokenizer.json";

    Hy41Tokenizer tok;
    std::string err;
    if (!tok.load(tok_path, &err)) {
        std::fprintf(stderr, "[hy41_bench] Tokenizer error: %s\n", err.c_str());
        return 1;
    }

    Hy41Engine engine;
    if (!engine.init(cfg, &err)) {
        std::fprintf(stderr, "[hy41_bench] Engine init error: %s\n", err.c_str());
        return 1;
    }

    std::printf("\n====================================================================\n");
    std::printf("  Hy4.1-flash Native Blackwell Benchmark | TP=%d | DFly2.1=%s (K=%d, conf=%.2f) | Vision=%s\n",
                cfg.world_size, engine.has_dfly2() ? "ON" : "OFF", cfg.dfly_draft_k, cfg.dfly_conf_stop,
                engine.has_vision() ? "ON" : "OFF");
    std::printf("====================================================================\n");

    auto make_user_msg = [](std::string s) {
        ChatMessage m;
        m.role = "user";
        m.content = std::move(s);
        return std::vector<ChatMessage>{std::move(m)};
    };
    const std::string prose_prompt = tok.apply_chat_template(
        make_user_msg("Explain the physics of superconducting Josephson junctions and how they enable SQUID magnetometers in clear detail."),
        "no_think", "", true);
    const std::string code_prompt = tok.apply_chat_template(
        make_user_msg("Write a complete, clean C++17 lock-free single-producer single-consumer ring buffer class with acquire/release memory ordering and a short main() test."),
        "no_think", "", true);
    const std::string struct_prompt = tok.apply_chat_template(
        make_user_msg(
            "Update the following C++ struct by adding a `uint64_t timestamp_ns = 0;` field to `TelemetrySample` and changing `kMaxNodes` from 4 to 8, preserving all other lines verbatim:\n"
            "```cpp\n"
            "namespace cluster {\n"
            "inline constexpr int kMaxNodes = 4;\n"
            "struct TelemetrySample {\n"
            "    int node_id = 0;\n"
            "    float gpu_temp_c = 0.0f;\n"
            "    float gpu_clock_mhz = 0.0f;\n"
            "    float power_watts = 0.0f;\n"
            "    uint64_t tokens_generated = 0;\n"
            "    uint64_t bytes_transferred = 0;\n"
            "};\n"
            "struct ClusterSnapshot {\n"
            "    TelemetrySample nodes[kMaxNodes];\n"
            "    int active_count = 0;\n"
            "    double avg_decode_tps = 0.0;\n"
            "    double avg_prefill_tps = 0.0;\n"
            "};\n"
            "} // namespace cluster\n"
            "```"),
        "no_think", "", true);

    auto prose_ids  = tok.encode(prose_prompt, false);
    auto code_ids   = tok.encode(code_prompt, false);
    auto struct_ids = tok.encode(struct_prompt, false);

    // 0. Exact FP64 Prompt NLL Gate (1024-tok Prefill + 64-tok M=1 Decode!)
    if (run_nll) {
        const std::string nll_para =
            "Superconducting Josephson junctions exhibit macroscopic quantum coherence across a thin insulating barrier "
            "separating two superconductors. When a direct current below the critical current flows through the junction, "
            "no voltage develops across the barrier, governed by the DC Josephson relation I = I_c sin(phi). Above the "
            "critical current, a finite voltage V causes the superconducting phase difference phi to evolve in time at a "
            "rate proportional to 2eV/hbar, generating high-frequency alternating currents. By combining two junctions in "
            "a superconducting loop, a DC SQUID converts minuscule changes in magnetic flux into measurable voltage "
            "modulations with flux sensitivity approaching a tiny fraction of the magnetic flux quantum Phi_0 = h / 2e. "
            "In modern distributed GPU clusters, high-bandwidth low-latency RDMA fabrics such as ConnectX-7 RoCEv2 link "
            "tensor-parallel ranks in switchless rings so that matrix-vector and tensor-core workloads remain compute "
            "or memory-bandwidth bound rather than stall on host synchronization barriers. ";
        std::string nll_txt;
        while (nll_txt.size() < 9000) nll_txt += nll_para;
        auto nll_ids = tok.encode(nll_txt, true);
        int want_pf = 1024;
        if (const char* e = std::getenv("HY41_NLL_LEN")) want_pf = std::max(2, std::atoi(e));
        if (static_cast<int>(nll_ids.size()) > want_pf) nll_ids.resize(want_pf);
        double nll_pf = 0.0, nll_m1 = 0.0;
        engine.compute_prompt_nll(nll_ids, nll_pf, false);
        int want_m1 = std::min<int>(64, static_cast<int>(nll_ids.size()));
        if (const char* e = std::getenv("HY41_NLL_M1_LEN")) want_m1 = std::min<int>(static_cast<int>(nll_ids.size()), std::max(2, std::atoi(e)));
        std::vector<int32_t> nll_short(nll_ids.begin(), nll_ids.begin() + want_m1);
        engine.compute_prompt_nll(nll_short, nll_m1, true);
        std::printf("[NLL Gate]   Prefill-%zu NLL = %.6f | Decode-M1-%zu NLL = %.6f\n",
                    nll_ids.size(), nll_pf, nll_short.size(), nll_m1);
    }

    // 1. Pure AR vs DFly2.1+SAM 0-ULP Exact Parity + Speed (Prose, Code, & Struct/Edit)
    std::vector<int32_t> ar_prose, dfly_prose, ar_code, dfly_code, ar_struct, dfly_struct;
    StepTiming t_ar_p{}, t_df_p{}, t_ar_c{}, t_df_c{}, t_ar_s{}, t_df_s{};

    if (run_ar) {
        SamplingParams sp;
        sp.temperature = bench_temp;
        sp.top_p = bench_top_p;
        sp.max_tokens = max_tokens;
        sp.use_dfly2 = false;

        engine.reset_sequence();
        engine.reset_profile();
        engine.generate(prose_ids, sp, ar_prose, &t_ar_p);
        std::printf("[AR Prose]   prompt=%d gen=%d | TTFT=%.1fms | AR=%.2f tok/s\n",
                    t_ar_p.prompt_tokens, t_ar_p.generated_tokens, t_ar_p.ttft_ms, t_ar_p.decode_tps);
        std::printf("  Sample: %.180s...\n", tok.decode(ar_prose, true).c_str());

        if (cfg.profile_layers) {
            auto pr = engine.get_profile();
            int steps = std::max(1, pr.steps);
            std::printf("  [Profile/step] engram=%.2fms ihc=%.2fms attn=%.2fms moe=%.2fms comm=%.2fms lm=%.2fms (steps=%d)\n",
                        pr.engram_ms / steps, pr.ihc_ms / steps, pr.attn_ms / steps,
                        pr.moe_ms / steps, pr.comm_ms / steps, pr.lm_ms / steps, pr.steps);
        }

        engine.reset_sequence();
        engine.generate(code_ids, sp, ar_code, &t_ar_c);
        std::printf("[AR Code]    prompt=%d gen=%d | TTFT=%.1fms | AR=%.2f tok/s\n",
                    t_ar_c.prompt_tokens, t_ar_c.generated_tokens, t_ar_c.ttft_ms, t_ar_c.decode_tps);

        engine.reset_sequence();
        engine.generate(struct_ids, sp, ar_struct, &t_ar_s);
        std::printf("[AR Struct]  prompt=%d gen=%d | TTFT=%.1fms | AR=%.2f tok/s\n",
                    t_ar_s.prompt_tokens, t_ar_s.generated_tokens, t_ar_s.ttft_ms, t_ar_s.decode_tps);
    }

    if (run_dfly && engine.has_dfly2()) {
        SamplingParams sp;
        sp.temperature = bench_temp;
        sp.top_p = bench_top_p;
        sp.max_tokens = max_tokens;
        sp.use_dfly2 = true;

        engine.reset_sequence();
        engine.reset_profile();
        engine.generate(prose_ids, sp, dfly_prose, &t_df_p);
        std::printf("[DFly Prose] prompt=%d gen=%d | TTFT=%.1fms | DFly2.1=%.2f tok/s | accept=%.2f tok/step (%d/%d)\n",
                    t_df_p.prompt_tokens, t_df_p.generated_tokens, t_df_p.ttft_ms, t_df_p.decode_tps,
                    t_df_p.avg_accept_len, t_df_p.dfly_accepted, t_df_p.dfly_drafted);

        engine.reset_sequence();
        engine.generate(code_ids, sp, dfly_code, &t_df_c);
        std::printf("[DFly Code]  prompt=%d gen=%d | TTFT=%.1fms | DFly2.1=%.2f tok/s | accept=%.2f tok/step (%d/%d)\n",
                    t_df_c.prompt_tokens, t_df_c.generated_tokens, t_df_c.ttft_ms, t_df_c.decode_tps,
                    t_df_c.avg_accept_len, t_df_c.dfly_accepted, t_df_c.dfly_drafted);

        engine.reset_sequence();
        engine.generate(struct_ids, sp, dfly_struct, &t_df_s);
        std::printf("[DFly Struct]prompt=%d gen=%d | TTFT=%.1fms | DFly2.1+SAM=%.2f tok/s | accept=%.2f tok/step (%d/%d)\n",
                    t_df_s.prompt_tokens, t_df_s.generated_tokens, t_df_s.ttft_ms, t_df_s.decode_tps,
                    t_df_s.avg_accept_len, t_df_s.dfly_accepted, t_df_s.dfly_drafted);

        if (cfg.profile_layers) {
            auto pr = engine.get_profile();
            std::printf("  [DFly Profile] dfly_total=%.1fms (%d steps, %.2fms/draft)\n",
                        pr.dfly_ms, t_df_p.dfly_steps + t_df_c.dfly_steps + t_df_s.dfly_steps,
                        pr.dfly_ms / std::max(1, t_df_p.dfly_steps + t_df_c.dfly_steps + t_df_s.dfly_steps));
        }

        if (run_parity && run_ar && bench_temp <= 1e-6f) {
            bool match_p = (ar_prose == dfly_prose);
            bool match_c = (ar_code == dfly_code);
            bool match_s = (ar_struct == dfly_struct);
            int first_diff_p = -1, first_diff_c = -1, first_diff_s = -1;
            for (size_t i = 0; i < std::min(ar_prose.size(), dfly_prose.size()); ++i)
                if (ar_prose[i] != dfly_prose[i]) { first_diff_p = static_cast<int>(i); break; }
            for (size_t i = 0; i < std::min(ar_code.size(), dfly_code.size()); ++i)
                if (ar_code[i] != dfly_code[i]) { first_diff_c = static_cast<int>(i); break; }
            for (size_t i = 0; i < std::min(ar_struct.size(), dfly_struct.size()); ++i)
                if (ar_struct[i] != dfly_struct[i]) { first_diff_s = static_cast<int>(i); break; }
            std::printf("[0-ULP Parity] Prose=%s (diff=%d) | Code=%s (diff=%d) | Struct=%s (diff=%d)\n",
                        match_p ? "EXACT PASS" : "DIFF", first_diff_p,
                        match_c ? "EXACT PASS" : "DIFF", first_diff_c,
                        match_s ? "EXACT PASS" : "DIFF", first_diff_s);
        }
    }

    // 2. Cold Raw Prefill & Exact Replay TTFT (4K .. 32K)
    if (run_prefill) {
        std::printf("\n--- Cold Raw Prefill & Prefix-Cache Replay TTFT ---\n");
        for (int plen : prefill_lens) {
            if (plen + 64 > cfg.max_seq_len) continue;
            std::vector<int32_t> p(plen);
            for (int i = 0; i < plen; ++i) p[i] = 1000 + ((i * 7919) % 50000);
            p[0] = kBosTokId;

            SamplingParams sp;
            sp.max_tokens = 2;
            sp.use_dfly2 = false;
            std::vector<int32_t> out;
            StepTiming t_cold{}, t_rep{};
            engine.reset_sequence();
            engine.reset_profile();
            engine.generate(p, sp, out, &t_cold);
            if (cfg.profile_layers && (plen == 4096 || plen == 8192)) {
                auto pr = engine.get_profile();
                std::printf("  [Prefill %d Profile] engram=%.1fms ihc=%.1fms attn=%.1fms moe=%.1fms comm=%.1fms lm=%.1fms (steps=%d)\n",
                            plen, pr.engram_ms, pr.ihc_ms, pr.attn_ms, pr.moe_ms, pr.comm_ms, pr.lm_ms, pr.steps);
            }
            // Replay exact same prompt -> hits prefix cache!
            engine.generate(p, sp, out, &t_rep);
            std::printf("[Prefill %5d] Cold=%.1f tok/s (TTFT=%.2fs) | Replay TTFT=%.3fs (cached=%d/%d)\n",
                        plen, t_cold.prefill_tps, t_cold.ttft_ms / 1000.0,
                        t_rep.ttft_ms / 1000.0, t_rep.cached_tokens, t_rep.prompt_tokens);
        }
    }

    // 3. Long-Context NIAH Recall (32K+)
    if (run_niah && niah_len + 128 <= cfg.max_seq_len) {
        std::printf("\n--- Long-Context NIAH Recall (%d tokens) ---\n", niah_len);
        const std::string code = "QUANTUM-FALCON-94721";
        std::string np = make_niah_prompt(tok, niah_len, "The archival code is " + code + ".", 50);
        auto nids = tok.encode(np, false);
        SamplingParams sp;
        sp.max_tokens = 192;
        sp.temperature = 0.0f;
        sp.use_dfly2 = engine.has_dfly2();
        std::vector<int32_t> nout;
        StepTiming nt{};
        engine.reset_sequence();
        engine.generate(nids, sp, nout, &nt);
        std::string ans = tok.decode(nout, true);
        bool ok = (ans.find(code) != std::string::npos);
        std::printf("[NIAH %zu tok] %s | Prefill=%.1f tok/s (TTFT=%.2fs) | Decode=%.2f tok/s | Ans: %s\n",
                    nids.size(), ok ? "PASS" : "FAIL", nt.prefill_tps, nt.ttft_ms / 1000.0, nt.decode_tps, ans.c_str());
    }

    // 4. Wave H4: Continuous Batching Benchmark & 0-ULP Exact Parity Gate (B=2..16!)
    if (bench_batch >= 2) {
        if (engine.max_batch() < bench_batch) {
            std::fprintf(stderr, "[Batch] Requested B=%d but engine max_batch=%d\n", bench_batch, engine.max_batch());
            engine.stop_workers();
            engine.destroy();
            return 1;
        }
        std::printf("\n--- Wave H4 Multi-Slot Continuous Batching (B=%d, %d tok/slot, pad=%d) ---\n",
                    bench_batch, batch_tokens, batch_prompt_pad);

        const std::vector<std::string> base_qs = {
            "Explain the physics of superconducting Josephson junctions and how they enable SQUID magnetometers in clear detail.",
            "Write a complete, clean C++17 lock-free single-producer single-consumer ring buffer class with acquire/release memory ordering.",
            "Summarize the key differences between RDMA RoCEv2, InfiniBand, and TCP/IP for low-latency GPU collective communication.",
            "Design a deterministic cache-coherent LRU eviction table in C++20 for fixed-size 192-byte blocks with 64-way striping.",
            "Describe how sliding-window attention combines with dynamic sparse attention to bound KV cache memory at 128K context.",
            "Explain the numerical structure of OCP MXFP8 (E4M3 with UE8M0 block-32 scales) versus NVFP4 (E2M1 with E4M3 block-16 scales).",
            "Write a concise Python async client that streams Server-Sent Events from an OpenAI-compatible /v1/chat/completions endpoint.",
            "Explain how speculative decoding with exact rejection sampling preserves the exact target distribution with zero quality loss.",
        };
        std::vector<std::vector<int32_t>> b_prompts(bench_batch);
        for (int b = 0; b < bench_batch; ++b) {
            std::string body = base_qs[b % base_qs.size()];
            if (batch_prompt_pad > 0 && b % 2 == 1) {
                // Mix long sparse (>2048) & short dense (<2048) slots in the SAME batch!
                std::string pad;
                while (static_cast<int>(pad.size()) < batch_prompt_pad * 4) {
                    pad += "Context archival block " + std::to_string(b) + ": distributed Blackwell tensor-core pipelines sustain bandwidth. ";
                }
                body = pad + "\n" + body;
            }
            std::string templ = tok.apply_chat_template(make_user_msg(body), "no_think", "", true);
            b_prompts[b] = tok.encode(templ, false);
        }

        // Reference standalone B=1 AR on slot 0 and slot 1 for 0-ULP parity check!
        SamplingParams sp_ref;
        sp_ref.temperature = 0.0f;
        sp_ref.max_tokens = batch_tokens;
        sp_ref.use_dfly2 = false;
        std::vector<int32_t> ref0, ref1;
        engine.reset_sequence();
        engine.generate(b_prompts[0], sp_ref, ref0);
        engine.reset_sequence();
        engine.generate(b_prompts[1], sp_ref, ref1);

        // Prefill all B prompts into active SeqState and copy each into BatchPool slot b
        std::vector<int32_t> slot_ids(bench_batch);
        std::vector<int32_t> cur_toks(bench_batch);
        std::vector<int32_t> next_toks(bench_batch);
        std::vector<std::vector<int32_t>> batch_outs(bench_batch);
        for (int b = 0; b < bench_batch; ++b) {
            slot_ids[b] = b;
            int32_t first_tok = 0;
            engine.reset_sequence();
            if (!engine.prefill_prompt_into_active(b_prompts[b], false, nullptr, &first_tok)) {
                std::fprintf(stderr, "[Batch] Prefill failed on slot %d\n", b);
                engine.stop_workers(); engine.destroy(); return 1;
            }
            if (!engine.batch_copy_from_active(b)) {
                std::fprintf(stderr, "[Batch] batch_copy_from_active failed on slot %d\n", b);
                engine.stop_workers(); engine.destroy(); return 1;
            }
            cur_toks[b] = first_tok;
            batch_outs[b].push_back(first_tok);
        }

        // Warmup 1 step (captures BatchGraphPlan!) so steady-state timing is pure decode!
        if (batch_tokens > 1) {
            if (!engine.forward_batch_step(slot_ids.data(), cur_toks.data(), bench_batch, nullptr, next_toks.data())) {
                std::fprintf(stderr, "[Batch] Warmup forward_batch_step failed\n");
                engine.stop_workers(); engine.destroy(); return 1;
            }
            for (int b = 0; b < bench_batch; ++b) {
                cur_toks[b] = next_toks[b];
                batch_outs[b].push_back(cur_toks[b]);
            }
        }

        const int timed_steps = std::max(0, batch_tokens - 2);
        const auto t_b0 = std::chrono::steady_clock::now();
        for (int step = 0; step < timed_steps; ++step) {
            if (!engine.forward_batch_step(slot_ids.data(), cur_toks.data(), bench_batch, nullptr, next_toks.data())) {
                std::fprintf(stderr, "[Batch] forward_batch_step failed at step %d\n", step);
                engine.stop_workers(); engine.destroy(); return 1;
            }
            for (int b = 0; b < bench_batch; ++b) {
                cur_toks[b] = next_toks[b];
                batch_outs[b].push_back(cur_toks[b]);
            }
        }
        const auto t_b1 = std::chrono::steady_clock::now();
        const double b_ms = std::chrono::duration<double, std::milli>(t_b1 - t_b0).count();
        const double step_ms = (timed_steps > 0) ? (b_ms / timed_steps) : 0.0;
        const double per_slot_tps = (step_ms > 0.0) ? (1000.0 / step_ms) : 0.0;
        const double agg_tps = per_slot_tps * bench_batch;

        auto first_diff = [](const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
            const size_t n = std::min(a.size(), b.size());
            for (size_t i = 0; i < n; ++i) {
                if (a[i] != b[i]) return static_cast<int>(i);
                if (a[i] == kEosTokId) return -1;
            }
            return -1;
        };
        const int d0 = first_diff(ref0, batch_outs[0]);
        const int d1 = first_diff(ref1, batch_outs[1]);
        std::printf("[Batch B=%2d] Agg=%.2f tok/s | Per-Stream=%.2f tok/s | Step=%.2f ms (%d steps)\n",
                    bench_batch, agg_tps, per_slot_tps, step_ms, timed_steps);
        std::printf("[Batch 0-ULP Parity] Slot0=%s (diff=%d, len=%zu) | Slot1=%s (diff=%d, len=%zu)\n",
                    (d0 < 0) ? "EXACT PASS" : "DIFF", d0, b_prompts[0].size(),
                    (d1 < 0) ? "EXACT PASS" : "DIFF", d1, b_prompts[1].size());
        std::printf("  Slot0 sample: %.140s...\n", tok.decode(batch_outs[0], true).c_str());
    }

    // 5. Wave H5: Native Vision-Language (VL) Benchmark + 0-ULP AR vs DFly2.1 Parity Gate
    if (!image_path.empty()) {
        if (!engine.has_vision()) {
            std::fprintf(stderr, "[VL] Vision is not loaded (missing vision.hy41 or --no-vision)\n");
            engine.stop_workers(); engine.destroy(); return 1;
        }
        int img_w = 0, img_h = 0;
        std::vector<uint8_t> rgb;
        if (!vision::decode_image_file_to_rgb(image_path, img_w, img_h, rgb, &err)) {
            std::fprintf(stderr, "[VL] Image decode error: %s\n", err.c_str());
            engine.stop_workers(); engine.destroy(); return 1;
        }
        vision::PreprocessedImage pimg;
        if (!vision::preprocess_image_rgb(rgb.data(), img_w, img_h, pimg, &err)) {
            std::fprintf(stderr, "[VL] Image preprocess error: %s\n", err.c_str());
            engine.stop_workers(); engine.destroy(); return 1;
        }
        std::string vis_content = "Picture 1: <\xef\xbd\x9c" "hy_image\xe2\x96\x81" "start:opensource\xef\xbd\x9c>";
        vis_content.reserve(vis_content.size() + static_cast<size_t>(pimg.num_tokens()) * 32 + image_prompt.size() + 64);
        for (int t = 0; t < pimg.num_tokens(); ++t) {
            vis_content += "<\xef\xbd\x9c" "hy_image\xe2\x96\x81" "pad:opensource\xef\xbd\x9c>";
        }
        vis_content += "<\xef\xbd\x9c" "hy_image\xe2\x96\x81" "end:opensource\xef\xbd\x9c>\n" + image_prompt;
        std::string vl_prompt = tok.apply_chat_template(make_user_msg(vis_content), "no_think", "", true);
        auto vl_ids = tok.encode(vl_prompt, false);
        std::vector<vision::PreprocessedImage> imgs = {std::move(pimg)};

        std::printf("\n--- Wave H5 Native Vision-Language (VL) | %dx%d -> grid %dx%d (%d vis toks, %zu total prompt) ---\n",
                    img_w, img_h, imgs[0].grid_h, imgs[0].grid_w, imgs[0].num_tokens(), vl_ids.size());

        SamplingParams sp_ar;
        sp_ar.temperature = bench_temp;
        sp_ar.top_p = bench_top_p;
        sp_ar.max_tokens = max_tokens;
        sp_ar.use_dfly2 = false;
        std::vector<int32_t> vl_ar_out, vl_df_out;
        StepTiming t_vl_ar{}, t_vl_df{};
        if (!engine.generate_vl(vl_ids, imgs, sp_ar, vl_ar_out, &t_vl_ar)) {
            std::fprintf(stderr, "[VL] AR generate_vl failed\n");
            engine.stop_workers(); engine.destroy(); return 1;
        }
        std::printf("[VL AR]      prompt=%d gen=%d | TTFT=%.1fms | AR=%.2f tok/s\n",
                    t_vl_ar.prompt_tokens, t_vl_ar.generated_tokens, t_vl_ar.ttft_ms, t_vl_ar.decode_tps);
        if (engine.has_dfly2()) {
            SamplingParams sp_df = sp_ar;
            sp_df.use_dfly2 = true;
            if (!engine.generate_vl(vl_ids, imgs, sp_df, vl_df_out, &t_vl_df)) {
                std::fprintf(stderr, "[VL] DFly2.1 generate_vl failed\n");
                engine.stop_workers(); engine.destroy(); return 1;
            }
            int first_diff = -1;
            for (size_t i = 0; i < std::min(vl_ar_out.size(), vl_df_out.size()); ++i) {
                if (vl_ar_out[i] != vl_df_out[i]) { first_diff = static_cast<int>(i); break; }
            }
            bool exact = (vl_ar_out == vl_df_out);
            std::printf("[VL DFly2.1] prompt=%d gen=%d | TTFT=%.1fms | DFly2.1=%.2f tok/s | accept=%.2f tok/step (%d/%d)\n",
                        t_vl_df.prompt_tokens, t_vl_df.generated_tokens, t_vl_df.ttft_ms, t_vl_df.decode_tps,
                        t_vl_df.avg_accept_len, t_vl_df.dfly_accepted, t_vl_df.dfly_drafted);
            if (bench_temp <= 1e-6f) {
                std::printf("[VL 0-ULP Parity] AR vs DFly2.1 = %s (diff=%d)\n", exact ? "EXACT PASS" : "DIFF", first_diff);
            }
        }
        std::printf("  VL Answer: %s\n", tok.decode(vl_ar_out, true).c_str());
    }

    auto es = engine.engram().stats();
    std::printf("\n[Engram Stats] lookups=%llu hits=%llu (%.1f%%) ssd_reads=%llu wait=%.1fms\n",
                static_cast<unsigned long long>(es.lookups),
                static_cast<unsigned long long>(es.cache_hits),
                es.lookups ? (100.0 * es.cache_hits / es.lookups) : 0.0,
                static_cast<unsigned long long>(es.ssd_reads), es.wait_ms_total);

    engine.stop_workers();
    engine.destroy();
    return 0;
}
