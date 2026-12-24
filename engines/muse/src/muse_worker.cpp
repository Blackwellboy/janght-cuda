#include "muse_engine.h"

#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

static std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(item);
    }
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

int main(int argc, char** argv) {
    muse::EngineOptions opts;
    opts.rank = 1;
    opts.world_size = 2;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--model")           opts.model_dir = next();
        else if (a == "--drafter")    opts.drafter_dir = next();
        else if (a == "--rank")       opts.rank = std::atoi(next().c_str());
        else if (a == "--world-size") opts.world_size = std::atoi(next().c_str());
        else if (a == "--peer-ip")    opts.peer_ip = next();
        else if (a == "--peers")      parse_peers_arg(next(), opts);
        else if (a == "--tcp-port")   opts.tcp_port = std::atoi(next().c_str());
        else if (a == "--verbs")      opts.ib_devs = split_csv(next());
        else if (a == "--max-ctx")    opts.max_ctx = std::atoi(next().c_str());
        else if (a == "--chunk")      opts.prefill_chunk = std::atoi(next().c_str());
        else if (a == "--no-dflash2") opts.enable_dflash2 = false;
    }

    if (opts.model_dir.empty()) {
        std::fprintf(stderr, "Usage: muse_worker --model <dir> --rank <1..3> --world-size <2|4> (--peer-ip <r0_ip> | --peers ip0:p,...) [--tcp-port 29720] [--verbs dev0,dev1]\n");
        return 2;
    }

    muse::MuseEngine eng;
    std::string err;
    if (!eng.init(opts, &err)) {
        std::fprintf(stderr, "[muse_worker] init failed: %s\n", err.c_str());
        return 1;
    }
    if (!eng.run_worker_loop(&err)) {
        std::fprintf(stderr, "[muse_worker] worker error: %s\n", err.c_str());
        return 1;
    }
    return 0;
}
