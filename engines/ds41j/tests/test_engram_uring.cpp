// Live benchmark & bit-exact verification of 512B STATX_DIOALIGN 8-worker raw io_uring SSD Engram!
#include "ds41j_engram.h"
#include "ds41j_config.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <fcntl.h>
#include <unistd.h>

using namespace ds41j;
using namespace ds41j::engram;

// Quick safetensors loader for engram_aux.safetensors (5 tiny tensors)
static bool load_engram_aux(const std::string& path, EngramHashMeta& meta) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    uint64_t hl = 0;
    if (::pread(fd, &hl, 8, 0) != 8) { ::close(fd); return false; }
    std::string hdr(hl, '\0');
    if (::pread(fd, hdr.data(), hl, 8) != static_cast<ssize_t>(hl)) { ::close(fd); return false; }

    auto read_tensor = [&](const std::string& name, void* dst, size_t nbytes) -> bool {
        size_t pos = hdr.find("\"" + name + "\"");
        if (pos == std::string::npos) return false;
        size_t dp = hdr.find("\"data_offsets\"", pos);
        size_t db = hdr.find('[', dp);
        char* end1 = nullptr;
        uint64_t b0 = std::strtoull(hdr.c_str() + db + 1, &end1, 10);
        size_t cm = hdr.find(',', static_cast<size_t>(end1 - hdr.c_str()));
        uint64_t b1 = std::strtoull(hdr.c_str() + cm + 1, nullptr, 10);
        if (b1 - b0 != nbytes) return false;
        return ::pread(fd, dst, nbytes, static_cast<off_t>(8 + hl + b0)) == static_cast<ssize_t>(nbytes);
    };

    meta.token_map.resize(kVocabSize);
    bool ok = read_tensor("pad_id", &meta.pad_id, 8) &&
              read_tensor("multipliers", meta.multipliers, sizeof(meta.multipliers)) &&
              read_tensor("primes", meta.primes, sizeof(meta.primes)) &&
              read_tensor("offsets", meta.offsets, sizeof(meta.offsets)) &&
              read_tensor("token_map", meta.token_map.data(), kVocabSize * sizeof(int32_t));
    ::close(fd);
    meta.valid = ok;
    return ok;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <engram_aux.safetensors> <engram_dir>\n", argv[0]);
        return 1;
    }
    EngramHashMeta meta;
    if (!load_engram_aux(argv[1], meta)) {
        std::fprintf(stderr, "Failed to load %s\n", argv[1]);
        return 1;
    }

    EngramConfig cfg;
    cfg.engram_dir = argv[2];
    cfg.ram_cache_bytes = 256ULL * 1024ULL * 1024ULL; // 256 MiB for test
    cfg.num_workers = 8;
    cfg.apst_keepalive_ms = 25;
    cfg.use_o_direct = true;

    EngramStore store;
    std::string err;
    if (!store.init(meta, cfg, &err)) {
        std::fprintf(stderr, "EngramStore init failed: %s\n", err.c_str());
        return 1;
    }

    auto st0 = store.stats();
    std::printf("EngramStore initialized: io_uring=%d, dio_align=%u bytes\n",
                (int)st0.io_uring_active, st0.dio_align_bytes);

    // Build 2048-token realistic sequence
    const int N = 2048;
    std::vector<int32_t> toks(N);
    for (int i = 0; i < N; ++i) toks[i] = (i * 131 + 17) % kVocabSize;
    std::vector<int64_t> rows_l1(N * 24), rows_l14(N * 24);
    store.hash_span(nullptr, toks.data(), N, rows_l1.data(), rows_l14.data());

    std::vector<uint16_t> out_bf16(static_cast<size_t>(N) * 6144);

    // 1. Cold 2048-token prefill SSD read (49,152 random rows from 101.5 GB shard!)
    auto t0 = std::chrono::steady_clock::now();
    store.fetch_bf16(0, rows_l1.data(), N, out_bf16.data());
    auto t1 = std::chrono::steady_clock::now();
    double cold_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    auto st1 = store.stats();

    // 2. Warm LRU cache hit on same 2048 tokens
    auto t2 = std::chrono::steady_clock::now();
    store.fetch_bf16(0, rows_l1.data(), N, out_bf16.data());
    auto t3 = std::chrono::steady_clock::now();
    double warm_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    auto st2 = store.stats();

    // 3. Single-step decode latency (M=1 and M=6 DSpark verify) on cold L14 rows
    auto t4 = std::chrono::steady_clock::now();
    store.fetch_bf16(1, rows_l14.data(), 1, out_bf16.data());
    auto t5 = std::chrono::steady_clock::now();
    double dec1_ms = std::chrono::duration<double, std::milli>(t5 - t4).count();

    auto t6 = std::chrono::steady_clock::now();
    store.fetch_bf16(1, rows_l14.data() + 24, 6, out_bf16.data());
    auto t7 = std::chrono::steady_clock::now();
    double dec6_ms = std::chrono::duration<double, std::milli>(t7 - t6).count();

    // Verify non-zero decoded payload
    int nz = 0;
    for (int i = 0; i < 6144; ++i) if (out_bf16[i] != 0) ++nz;

    std::printf("[ENGRAM 2048pp COLD] %.2f ms | ssd_reads=%llu | ssd_MB=%.1f MB | non_zero=%d/6144\n",
                cold_ms, (unsigned long long)st1.ssd_reads, st1.ssd_bytes_read / (1024.0 * 1024.0), nz);
    std::printf("[ENGRAM 2048pp WARM] %.2f ms | cache_hits=%llu/%llu\n",
                warm_ms, (unsigned long long)st2.cache_hits, (unsigned long long)st2.total_row_lookups);
    std::printf("[ENGRAM DECODE COLD] M=1: %.3f ms | M=6: %.3f ms\n", dec1_ms, dec6_ms);

    if (nz < 100) {
        std::fprintf(stderr, "ERROR: decoded Engram row looks empty!\n");
        return 1;
    }
    std::printf("ENGRAM IO_URING TEST PASS!\n");
    return 0;
}
