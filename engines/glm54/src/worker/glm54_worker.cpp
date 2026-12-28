// ============================================================================
// glm54_worker.cpp — Headless TP=4 Rank 1/2/3 Worker Daemon for 4x DGX Spark
// ============================================================================

#include "glm54_capi.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

int main(int argc, char** argv) {
    glm54_config_t cfg{};
    cfg.abi_version         = GLM54_CAPI_VERSION;
    cfg.rank                = 1;
    cfg.world_size          = 4;
    cfg.max_ctx_len         = 16384;
    cfg.mtp_draft_steps     = 3;
    cfg.enable_prefix_cache = 1;
    cfg.enable_vision       = 0;
    cfg.enable_cuda_graphs  = 1;
    cfg.force_w4a4_decode   = 0;
    cfg.enable_fp8_attn     = 1;
    cfg.enable_dcp          = 2;

    std::string pack_path, dflash2_path, peers, verbs;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "glm54_worker: missing argument for %s\n", a.c_str());
                std::exit(1);
            }
            return argv[++i];
        };
        if      (a == "--pack")       pack_path = next();
        else if (a == "--dflash2")    dflash2_path = next();
        else if (a == "--peers")      peers = next();
        else if (a == "--verbs")      verbs = next();
        else if (a == "--rank")       cfg.rank = static_cast<uint32_t>(std::atoi(next().c_str()));
        else if (a == "--world-size" || a == "--tp") cfg.world_size = static_cast<uint32_t>(std::atoi(next().c_str()));
        else if (a == "--max-ctx")    cfg.max_ctx_len = static_cast<uint32_t>(std::atoi(next().c_str()));
        else if (a == "--mtp")        cfg.mtp_draft_steps = static_cast<uint32_t>(std::atoi(next().c_str()));
        else if (a == "--w4a4")       cfg.force_w4a4_decode = 1;
        else if (a == "--fp8-attn")   cfg.enable_fp8_attn = 1;
        else if (a == "--bf16-attn")  cfg.enable_fp8_attn = 0;
        else if (a == "--cuda-graphs") cfg.enable_cuda_graphs = 1;
        else if (a == "--no-graphs")  cfg.enable_cuda_graphs = 0;
        else if (a == "--dcp")        cfg.enable_dcp = 1;
        else if (a == "--no-dcp")     cfg.enable_dcp = 0;
        else if (a == "-h" || a == "--help") {
            std::printf("Usage: glm54_worker --pack <rankN.glm54> --peers <ip0:p,ip1:p,ip2:p,ip3:p> "
                        "--rank <1..3> --world-size 4 [--max-ctx 16384] [--mtp 3] [--fp8-attn|--bf16-attn] "
                        "[--cuda-graphs|--no-graphs] [--dflash2 <path>] [--verbs ...]\n");
            return 0;
        } else {
            std::fprintf(stderr, "glm54_worker: unknown option %s (see --help)\n", a.c_str());
            return 1;
        }
    }
    if (pack_path.empty() || peers.empty()) {
        std::fprintf(stderr, "glm54_worker: --pack and --peers are required\n");
        return 1;
    }
    cfg.pack_path         = pack_path.c_str();
    cfg.dflash2_pack_path = dflash2_path.empty() ? nullptr : dflash2_path.c_str();
    cfg.peers             = peers.c_str();
    cfg.verbs             = verbs.empty() ? nullptr : verbs.c_str();

    glm54_engine_t* eng = nullptr;
    if (glm54_engine_open(&cfg, &eng) != 0) return 1;
    int rc = glm54_engine_worker_loop(eng);
    glm54_engine_close(eng);
    return rc;
}
