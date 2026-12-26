// CPU only: build with the CUDA headers, no CUDA libraries or device.
// g++ -std=c++17 -Iinclude -I"$CUDA_HOME/include" src/muse_safetensors.cpp tests/test_end_tokens.cpp -Wl,--unresolved-symbols=ignore-all -no-pie -o test_end_tokens
#include "muse_safetensors.h"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

using Ids = std::vector<int>;
static std::string dir;
static int failed = 0;

static void put(const char* name, const std::string& text) {
    const std::string path = dir + "/" + name;
    if (text.empty()) std::remove(path.c_str());
    else std::ofstream(path, std::ios::binary) << text;
}

static void check(const char* what, const std::string& config, const std::string& generation,
                  const std::string& jang, const Ids& want) {
    put("config.json", config);
    put("generation_config.json", generation);
    put("jang_config.json", jang);
    // Three ranks are refused right after the config is read, before any GPU call.
    muse::MuseWeights w;
    std::string err;
    const bool loaded = muse::load_muse_weights(dir, 0, 3, w, &err);
    const bool ok = !loaded && err.find("world_size") != std::string::npos && w.cfg.eos_token_ids == want;
    std::printf("%s: %s, end tokens:", ok ? "ok" : "FAIL", what);
    for (int id : w.cfg.eos_token_ids) std::printf(" %d", id);
    std::printf("%s%s\n", ok ? "" : "  ", ok ? "" : err.c_str());
    failed += !ok;
}

int main() {
    char tmp[] = "/tmp/muse_end_XXXXXX";
    if (!mkdtemp(tmp)) return 2;
    dir = tmp;
    std::string header = R"({"model.norm.weight":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}})";
    while (header.size() % 8) header += ' ';
    const uint64_t size = header.size();
    put("model.safetensors", std::string(reinterpret_cast<const char*>(&size), sizeof size) + header + std::string(2, '\0'));

    const std::string one = R"({"text_config":{"eos_token_id":200001}})";
    const std::string both = R"({"eos_token_id":[200001,200008]})";
    check("Meta's BF16 files", one, both, "", {200001, 200008});
    check("a single id in generation_config.json", one, R"({"eos_token_id":200008})", "", {200001, 200008});
    check("ids only in config.json stay", R"({"eos_token_id":[200001,200007]})", both, "", {200001, 200007, 200008});
    check("no generation_config.json", one, "", "", {200001});
    check("generation_config.json without ids", one, R"({"eos_token_id":null,"top_k":64})", "", {200001});
    check("no ids anywhere", "{}", "", "", {200001, 200008});
    check("a JANG pack's own list wins", one, both,
          R"({"chat":{"generation_defaults":{"eos_token_id":[200008]}}})", {200008});

    for (const char* f : {"config.json", "generation_config.json", "jang_config.json", "model.safetensors"}) put(f, "");
    rmdir(tmp);
    return failed != 0;
}
