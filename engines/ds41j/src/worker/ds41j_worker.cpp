// ============================================================================
// ds41j_worker.cpp — Standalone Remote Worker Daemon for 2x / 4x DGX Spark
//                    (TP=2 direct RoCEv2 & TP=4 switchless 2-hop RoCEv2 ring)
// ============================================================================

#include "janght_capi.h"
#include "ds41j_config.h"

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

extern "C" int ds41j_run_worker(const janght_config_t* cfg);

static uint32_t env_u32_or(const char* name, uint32_t def_val) {
    const char* v = std::getenv(name);
    if (!v || !*v) return def_val;
    long n = std::atol(v);
    return (n > 0) ? static_cast<uint32_t>(n) : def_val;
}

int main(int argc, char** argv) {
    // Allow SIGTERM/SIGINT to exit promptly if Rank 0 is already gone
    std::signal(SIGPIPE, SIG_IGN);

    janght_config_t cfg{};
    cfg.abi_version = JANGHT_CAPI_VERSION;
    cfg.struct_size = sizeof(janght_config_t);
    cfg.rank = 1u;
    cfg.world_size = 2u;
    cfg.max_ctx_len = env_u32_or("DS41_MAX_MODEL_LEN", ds41j::kMaxCtx);
    cfg.kv_pool_tokens = env_u32_or("DS41J_KV_POOL_TOKENS",
                                    env_u32_or("DS41_KV_TOKENS", cfg.max_ctx_len));
    cfg.max_slots = env_u32_or("DS41_MAX_SLOTS", 16u);
    cfg.enable_prefix_reuse = 1u;
    cfg.enable_sam_draft = 1u;
    cfg.enable_adaptive_depth = 1u;
    // Rank 0 owns vision encoding and broadcasts BF16 image embeddings to Rank 1+
    cfg.enable_vision = 0u;

    std::string pack_path, peers, verbs;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--pack" && i + 1 < argc) pack_path = argv[++i];
        else if (a == "--peers" && i + 1 < argc) peers = argv[++i];
        else if (a == "--verbs" && i + 1 < argc) verbs = argv[++i];
        else if (a == "--rank" && i + 1 < argc) cfg.rank = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (a == "--world-size" && i + 1 < argc) cfg.world_size = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (a == "--max-ctx" && i + 1 < argc) {
            cfg.max_ctx_len = static_cast<uint32_t>(std::atoi(argv[++i]));
            cfg.kv_pool_tokens = cfg.max_ctx_len;
        } else if (a == "--kv-tokens" && i + 1 < argc) {
            cfg.kv_pool_tokens = static_cast<uint32_t>(std::atoi(argv[++i]));
        } else if ((a == "--max-slots" || a == "--max-conc") && i + 1 < argc) {
            cfg.max_slots = static_cast<uint32_t>(std::atoi(argv[++i]));
        } else if (a == "--vision") {
            // Accepted for CLI parity with Rank 0; Rank 0 encodes and broadcasts VL embeddings
        } else if (a == "--vision-pack" && i + 1 < argc) {
            ++i; // Accepted for CLI parity with Rank 0
        }
    }
    if (pack_path.empty() || peers.empty()) {
        std::fprintf(stderr,
            "Usage: %s --pack <rankN.ds41j> --peers <r0_ip:port,r1_ip:port[,r2_ip:port,r3_ip:port]> "
            "[--verbs <dev0,dev1>] [--rank 1..3] [--world-size 2|4] [--max-ctx 1048576] "
            "[--kv-tokens 1048576] [--max-slots 16]\n", argv[0]);
        return 1;
    }
    cfg.pack_path = pack_path.c_str();
    cfg.peers = peers.c_str();
    cfg.verbs = verbs.empty() ? nullptr : verbs.c_str();

    return ds41j_run_worker(&cfg);
}
