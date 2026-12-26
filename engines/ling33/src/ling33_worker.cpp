// ============================================================================
// ling33_worker.cpp — Headless Distributed TP=2 Rank-1 Worker for Ling-3.3-flash
// ============================================================================

#define LING33_WITH_CUDA 1
#include "ling33_engine.h"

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
    cfg.rank = 1;
    cfg.world_size = 2;
    cfg.comm_cfg.rank = 1;
    cfg.comm_cfg.world_size = 2;
    cfg.comm_cfg.tcp_port = 29833;

    auto print_usage = []() {
        std::fprintf(stderr, "Usage: ling33_worker --pack <dir> --peer <rank0_ip> [--port 29833] [--ib-devs d0,d1] [--gid 3] [--max-ctx 65536] [--prefix-slots 16] [--no-dspark] [--no-graphs]\n");
    };
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") { print_usage(); return 0; }
        auto need = [&](const char* opt) -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "[ling33_worker] missing argument for %s\n", opt); std::exit(1); }
            return argv[++i];
        };
        if (a == "--pack")              cfg.pack_dir = need("--pack");
        else if (a == "--rank")         cfg.rank = cfg.comm_cfg.rank = std::atoi(need("--rank"));
        else if (a == "--tp")           cfg.world_size = cfg.comm_cfg.world_size = std::atoi(need("--tp"));
        else if (a == "--peer")         cfg.comm_cfg.peer_ip = need("--peer");
        else if (a == "--port")         cfg.comm_cfg.tcp_port = std::atoi(need("--port"));
        else if (a == "--ib-devs")      cfg.comm_cfg.ib_devs = split_csv(need("--ib-devs"));
        else if (a == "--gid")          cfg.comm_cfg.gid_index = std::atoi(need("--gid"));
        else if (a == "--max-ctx")      cfg.max_seq_len = std::atoi(need("--max-ctx"));
        else if (a == "--no-dspark")    cfg.enable_dspark = false;
        else if (a == "--no-graphs")    cfg.enable_graphs = false;
        else if (a == "--prefix-slots") cfg.prefix_slots = std::atoi(need("--prefix-slots"));
        else { std::fprintf(stderr, "[ling33_worker] unknown option: %s\n", a.c_str()); print_usage(); return 1; }
    }
    if (cfg.pack_dir.empty() || cfg.comm_cfg.peer_ip.empty()) {
        print_usage();
        return 1;
    }

    Ling33Engine engine;
    std::string err;
    if (!engine.init(cfg, &err)) {
        std::fprintf(stderr, "[ling33_worker] init failed: %s\n", err.c_str());
        return 1;
    }
    std::printf("[ling33_worker] Rank %d/%d ready (RoCE rails=%d, dspark=%d)\n",
                cfg.rank, cfg.world_size, engine.comm().stats().active_rails, engine.has_dspark() ? 1 : 0);
    std::fflush(stdout);
    return engine.run_worker_loop();
}
