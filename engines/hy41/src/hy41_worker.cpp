// ============================================================================
// hy41_worker.cpp — Headless Distributed Worker for Ranks 1..TP-1 (TP=2 & TP=4)
// ============================================================================

#define HY41_WITH_CUDA 1
#include "hy41_engine.h"

#include <cstdio>
#include <cstdlib>
#include <string>

int main(int argc, char** argv) {
    hy41::EngineConfig cfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if      (a == "--pack" && i + 1 < argc)       cfg.pack_dir = argv[++i];
        else if (a == "--engram-dir" && i + 1 < argc) cfg.engram_dir = argv[++i];
        else if (a == "--rank" && i + 1 < argc)       cfg.rank = std::atoi(argv[++i]);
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
        else if (a == "--max-batch" && i + 1 < argc)  cfg.max_batch = std::atoi(argv[++i]);
        else if (a == "--batch-ctx" && i + 1 < argc)  cfg.batch_slot_ctx = std::atoi(argv[++i]);
        else if (a == "--draft-k" && i + 1 < argc)    cfg.dfly_draft_k = std::atoi(argv[++i]);
        else if (a == "--conf-stop" && i + 1 < argc)  cfg.dfly_conf_stop = std::strtof(argv[++i], nullptr);
        else if (a == "--no-fuse012")                 cfg.dfly_fuse012 = false;
        else if (a == "--no-dfly2")                   cfg.enable_dfly2 = false;
        else if (a == "--no-engram")                  cfg.enable_engram = false;
    }

    if (cfg.pack_dir.empty() || cfg.rank <= 0 || (cfg.world_size != 2 && cfg.world_size != 4)) {
        std::fprintf(stderr, "Usage: %s --pack <dir> --rank <1..TP-1> --tp <2|4> [--peer-ip IP | --peers r0,r1,...]\n", argv[0]);
        return 1;
    }

    hy41::Hy41Engine engine;
    std::string err;
    if (!engine.init(cfg, &err)) {
        std::fprintf(stderr, "[hy41_worker rank %d] Init failed: %s\n", cfg.rank, err.c_str());
        return 1;
    }
    int rc = engine.run_worker_loop();
    engine.destroy();
    return rc;
}
