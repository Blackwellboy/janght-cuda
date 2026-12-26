// CPU only: build with the CUDA headers, no CUDA libraries or device.
// g++ -std=c++17 -Iinclude -I"$CUDA_HOME/include" -ffunction-sections -fdata-sections src/muse_safetensors.cpp tests/test_duplicate_shards.cpp -Wl,--gc-sections -o test_shards
#include "muse_safetensors.h"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <unistd.h>

static void shard(const std::string& path, const std::string& name, uint16_t bits) {
    std::string header = "{\"" + name + R"(":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}})";
    while (header.size() % 8) header += ' ';
    uint64_t size = header.size();
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(&size), sizeof size) << header;
    out.write(reinterpret_cast<const char*>(&bits), sizeof bits);
}

int main() {
    char tmp[] = "/tmp/muse_shards_XXXXXX";
    if (!mkdtemp(tmp)) return 2;
    const std::string dir = tmp, a = dir + "/model-00001-of-00002.safetensors",
        b = dir + "/model-00002-of-00002.safetensors", old = dir + "/model-00001-of-00001.safetensors";
    shard(a, "model.norm.weight", 0x3f80);
    shard(b, "lm_head.weight", 0x4000);
    muse::SafeTensorDir st;
    std::string err;
    uint16_t value = 0;
    const bool good = st.open(dir, &err) && st.tensor_count() == 2 &&
        st.read_slice("model.norm.weight", 0, &value, 2, &err) && value == 0x3f80 &&
        st.read_slice("lm_head.weight", 0, &value, 2, &err) && value == 0x4000;
    shard(old, "model.norm.weight", 0x4040);
    const bool mixed = st.open(dir, &err);
    if (mixed && st.read_slice("model.norm.weight", 0, &value, 2, &err))
        std::fprintf(stderr, "FAIL: accepted duplicate, read 0x%04x instead of 0x3f80\n", value);
    std::remove(old.c_str());
    const bool again = st.open(dir) && st.tensor_count() == 2;
    std::remove(a.c_str());
    std::remove(b.c_str());
    rmdir(tmp);
    return !good || mixed || err.find("model.norm.weight") == std::string::npos || !again;
}
