// CPU only. Build as for test_end_tokens.cpp. Stop before any device allocation.
#include "muse_safetensors.h"
#include <cstdio>
#include <fstream>
#include <unistd.h>

int main() {
    char tmp[] = "kv_heads_XXXXXX";
    if (!mkdtemp(tmp)) return 2;
    const std::string config = std::string(tmp) + "/config.json";
    const std::string shard = std::string(tmp) + "/model.safetensors";
    const uint64_t size = 8;
    std::ofstream(shard, std::ios::binary).write(reinterpret_cast<const char*>(&size), 8) << "{}      ";

    bool passed = true;
    for (int world : {1, 2, 4}) {
        for (int heads : {2, 0, -1}) {
            std::ofstream(config) << R"({"text_config":{"num_key_value_heads":)" << heads << "}}";
            muse::MuseWeights w;
            std::string err;
            // Two heads are valid even on four ranks. Only the missing embedding should stop that case.
            const char* want = heads > 0 ? "embed_tokens" : "num_key_value_heads";
            if (muse::load_muse_weights(tmp, 0, world, w, &err) || err.find(want) == std::string::npos) {
                std::fprintf(stderr, "world=%d heads=%d expected %s, got %s\n", world, heads, want, err.c_str());
                passed = false;
            }
        }
    }
    std::remove(shard.c_str());
    std::remove(config.c_str());
    rmdir(tmp);
    return !passed;
}
