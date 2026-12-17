// ============================================================================
// ds41j_worker.cpp — Standalone Rank-1 Worker Daemon for 2x DGX Spark TP=2
// ============================================================================

#include "ds41_fast.h"
#include "ds41j_config.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

extern "C" int ds41j_run_worker(const ds41_init_cfg_t* cfg);

int main(int argc, char** argv) {
    ds41_init_cfg_t cfg{};
    cfg.abi_version = DS41_ABI_VERSION;
    cfg.rank = 1u;
    cfg.world_size = 2u;
    cfg.max_model_len = ds41j::kMaxCtx;
    cfg.kv_pool_tokens = ds41j::kMaxCtx;
    cfg.max_slots = 16u;
    cfg.reuse_exact = 1u;
    cfg.enable_skeleton_sam = 1u;
    cfg.enable_conf_alloc = 1u;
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
            cfg.max_model_len = static_cast<uint32_t>(std::atoi(argv[++i]));
            cfg.kv_pool_tokens = cfg.max_model_len;
        } else if (a == "--kv-tokens" && i + 1 < argc) {
            cfg.kv_pool_tokens = static_cast<uint32_t>(std::atoi(argv[++i]));
        } else if (a == "--max-slots" && i + 1 < argc) {
            cfg.max_slots = static_cast<uint32_t>(std::atoi(argv[++i]));
        }
    }
    if (pack_path.empty() || peers.empty()) {
        std::fprintf(stderr, "Usage: %s --pack <rank1.ds41j> --peers <r0_ip:port,r1_ip:port> [--verbs <dev0,dev1>] [--max-ctx 1048576]\n", argv[0]);
        return 1;
    }
    cfg.pack_path = pack_path.c_str();
    cfg.peers = peers.c_str();
    cfg.verbs = verbs.empty() ? nullptr : verbs.c_str();

    return ds41j_run_worker(&cfg);
}
