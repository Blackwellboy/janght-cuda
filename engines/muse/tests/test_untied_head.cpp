// CPU only. Build with src/muse_safetensors.cpp and the CUDA headers.
#include "muse_safetensors.h"
#include <cuda_runtime.h>
#include <cstring>
#include <fstream>
#include <unistd.h>

extern "C" {
cudaError_t cudaMalloc(void** p, size_t n) { *p = std::malloc(n); return cudaSuccess; }
cudaError_t cudaFree(void* p) { std::free(p); return cudaSuccess; }
cudaError_t cudaMemcpy(void* dst, const void* src, size_t n, cudaMemcpyKind) {
    std::memcpy(dst, src, n);
    return cudaSuccess;
}
cudaError_t cudaMemGetInfo(size_t*, size_t*) { return cudaSuccess; }
const char* cudaGetErrorString(cudaError_t) { return "unexpected error"; }
}

int main() {
    char tmp[] = "head_XXXXXX";
    if (!mkdtemp(tmp)) return 2;
    const std::string config = std::string(tmp) + "/config.json";
    const std::string shard = std::string(tmp) + "/model.safetensors";
    bool passed = true;
    auto check = [&](const std::string& setting, bool head, bool expect_ok, const std::string& prefix = "model.") {
        std::ofstream(config) << R"({"text_config":{"num_hidden_layers":0,"vocab_size":2,"hidden_size":2)"
                              << setting << "}}";
        std::string header = "{\"" + prefix + R"(embed_tokens.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]},")" +
                             prefix + R"(norm.weight":{"dtype":"BF16","shape":[2],"data_offsets":[8,12]})";
        if (head) header += R"(,"lm_head.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[12,20]})";
        header += "}";
        while (header.size() % 8) header += ' ';
        const uint64_t size = header.size();
        // For hidden state [1, 0] the embedding picks token 0 and the output head picks token 1.
        const uint16_t data[] = {0x3f80, 0, 0, 0x3f80, 0, 0, 0, 0x3f80, 0x3f80, 0};
        std::ofstream(shard, std::ios::binary).write(reinterpret_cast<const char*>(&size), 8)
            .write(header.data(), size).write(reinterpret_cast<const char*>(data), head ? 20 : 12);
        muse::MuseWeights w;
        std::string err;
        bool ok = muse::load_muse_weights(tmp, 0, 1, w, &err);
        if (ok) {
            auto* rows = static_cast<uint16_t*>(w.lm_head.d_weight);
            passed &= (rows[2] > rows[0]) == head;
        }
        w.destroy();
        if (ok != expect_ok || (!ok && err.find("lm_head") == std::string::npos)) {
            std::fprintf(stderr, "Unexpected load result for %s, head=%d, loaded=%d, %s\n",
                         setting.c_str(), head, ok, err.c_str());
            passed = false;
        }
    };
    check(R"(,"tie_word_embeddings":false)", true, true);
    check(R"(,"tie_word_embeddings":true)", false, true);
    check("", false, true);
    check(R"(,"tie_word_embeddings":false)", false, false);
    // The head beside language_model, as in some MLX packs.
    check(R"(,"tie_word_embeddings":false)", true, true, "language_model.model.");
    check("", true, true, "language_model.model.");
    check(R"(,"tie_word_embeddings":false)", false, false, "language_model.model.");
    // The config and embedding are current, but the output shard may be
    // left over from a wider model. Check the row selected on both ranks.
    std::ofstream(config) << R"({"num_hidden_layers":0,"vocab_size":2,"hidden_size":2,"tie_word_embeddings":false})";
    for (int width : {2, 4, 1}) {
        const std::string header = R"({"model.embed_tokens.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]},)"
            R"("model.norm.weight":{"dtype":"BF16","shape":[2],"data_offsets":[8,12]},)"
            R"("lm_head.weight":{"dtype":"BF16","shape":[2,)" + std::to_string(width) +
            R"(],"data_offsets":[12,)" + std::to_string(12 + 4 * width) + "]}}";
        const uint64_t size = header.size();
        uint16_t data[14] = {};
        data[6 + width] = 0x3f80;
        std::ofstream(shard, std::ios::binary).write(reinterpret_cast<const char*>(&size), 8)
            .write(header.data(), size).write(reinterpret_cast<const char*>(data), 12 + 4 * width);
        for (int world : {1, 2}) for (int rank = 0; rank < world; ++rank) {
            muse::MuseWeights w;
            std::string err;
            bool ok = muse::load_muse_weights(tmp, rank, world, w, &err);
            if (width == 2) {
                auto* rows = static_cast<uint16_t*>(w.lm_head.d_weight);
                passed &= ok && rows[0] == (rank == 1 ? 0x3f80 : 0);
                if (world == 1) passed &= ok && rows[2] == 0x3f80;
            } else if (ok || err.find("lm_head.weight") == std::string::npos || err.find(shard) == std::string::npos) {
                std::fprintf(stderr, "Wrong head width accepted or not identified on rank %d/%d: %s\n", rank, world, err.c_str());
                passed = false;
            }
            w.destroy();
        }
    }
    std::remove(shard.c_str());
    std::remove(config.c_str());
    rmdir(tmp);
    return !passed;
}
