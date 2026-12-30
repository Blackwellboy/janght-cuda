// CPU only, with CUDA headers. No device library is linked.
// g++ -std=c++17 -O1 -Iinclude -I"$CUDA_HOME/include" tests/test_pack_world.cpp src/weights/glm54_loader.cpp -pthread -no-pie -Wl,--unresolved-symbols=ignore-all -o test_pack_world
#include "glm54_pack.h"
#include <cuda_runtime.h>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <unistd.h>

// Stop at the first allocation. No kernels or transfers should run.
extern "C" cudaError_t cudaSetDevice(int) { return cudaSuccess; }
extern "C" cudaError_t cudaMalloc(void**, size_t) { return cudaErrorMemoryAllocation; }

int main() {
    using namespace glm54;
    std::string path = std::filesystem::temp_directory_path() / "glm54_pack_XXXXXX";
    int fd = mkstemp(path.data());
    assert(fd >= 0);
    close(fd);
    for (unsigned world : {1u, 2u, 4u, 0u}) {
        PackHeader h{};
        std::memcpy(h.magic, kPackMagic, sizeof h.magic);
        h.version = kPackVersion;
        h.world_size = world;
        h.num_entries = 1;
        h.table_offset = sizeof h;
        h.data_offset = 2 * kPackAlign;
        h.total_bytes = 3 * kPackAlign;
        PackEntry entry{"norm"};
        entry.offset = h.data_offset;
        entry.nbytes = 2;
        entry.ndim = entry.shape[0] = 1;
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(&h), sizeof h);
        out.write(reinterpret_cast<const char*>(&entry), sizeof entry);
        out.seekp(h.total_bytes - 1).put(0);
        out.close();
        assert(out);
        LoadedRankWeights weights;
        std::string err;
        assert(!weights.load_from_pack(path, false, false, &err));
        assert(err.find(world ? "cudaMalloc" : "world_size") != std::string::npos);
    }
    std::remove(path.c_str());
}
