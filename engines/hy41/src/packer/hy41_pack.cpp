// ============================================================================
// hy41_pack.cpp — Multi-Threaded Single-Pass Streaming Packer for Hy4.1-flash
//
// Directly reads HuggingFace `lyber-ai/Hy4.1-flash-UNCENSORED-NVFP4` (132 shards)
// and writes pre-sharded, pre-fused 4096B-aligned `rank{0..TP-1}.hy41` packs
// for TP=1, TP=2, or TP=4 with <2 GiB peak RAM using direct pwrite()!
//
// Also streams the 4x 29.5 GiB Engram embedding tables directly into flat
// O_DIRECT-ready `engram_L{1,11,21,31}.bin` files (or skips if already present).
// ============================================================================

#include "hy41_config.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

using namespace hy41;

static inline uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1ULL) & ~(a - 1ULL);
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t f32_to_bf16_rn(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

static inline float f16_to_f32(uint16_t h) {
    uint32_t s = (h >> 15) & 1u;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) u = s << 31;
        else {
            float v = std::ldexp(static_cast<float>(m), -24);
            return s ? -v : v;
        }
    } else if (e == 31) {
        u = (s << 31) | 0x7f800000u | (m << 13);
    } else {
        u = (s << 31) | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static bool pread_exact(int fd, void* buf, size_t n, uint64_t off) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    while (n > 0) {
        ssize_t r = ::pread(fd, p, n, static_cast<off_t>(off));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        p += r;
        off += static_cast<uint64_t>(r);
        n -= static_cast<size_t>(r);
    }
    return true;
}

static bool pwrite_exact(int fd, const void* buf, size_t n, uint64_t off) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    while (n > 0) {
        ssize_t r = ::pwrite(fd, p, n, static_cast<off_t>(off));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        p += r;
        off += static_cast<uint64_t>(r);
        n -= static_cast<size_t>(r);
    }
    return true;
}

static std::string read_whole_file(const std::string& path) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return {};
    struct stat st{};
    if (::fstat(fd, &st) != 0) { ::close(fd); return {}; }
    std::string s(static_cast<size_t>(st.st_size), '\0');
    if (!pread_exact(fd, s.data(), s.size(), 0)) s.clear();
    ::close(fd);
    return s;
}

// Lightweight exact parser for HuggingFace model.safetensors.index.json weight_map
static bool parse_weight_map(const std::string& json, std::unordered_map<std::string, std::string>& wm) {
    size_t pos = json.find("\"weight_map\"");
    if (pos == std::string::npos) return false;
    pos = json.find('{', pos);
    if (pos == std::string::npos) return false;
    ++pos;
    const size_t n = json.size();
    auto skip_ws = [&]() {
        while (pos < n && (json[pos] == ' ' || json[pos] == '\n' || json[pos] == '\r' || json[pos] == '\t' || json[pos] == ','))
            ++pos;
    };
    auto read_str = [&]() -> std::string {
        skip_ws();
        if (pos >= n || json[pos] != '"') return {};
        ++pos;
        size_t s = pos;
        while (pos < n && json[pos] != '"') {
            if (json[pos] == '\\') ++pos;
            ++pos;
        }
        std::string out = json.substr(s, pos - s);
        if (pos < n) ++pos;
        return out;
    };
    while (pos < n) {
        skip_ws();
        if (pos >= n || json[pos] == '}') break;
        std::string k = read_str();
        skip_ws();
        if (pos < n && json[pos] == ':') ++pos;
        std::string v = read_str();
        if (!k.empty() && !v.empty()) wm.emplace(std::move(k), std::move(v));
    }
    return !wm.empty();
}

// Parse engram_layer_head_vocab_sizes from config.json
static bool parse_engram_primes(
    const std::string& cfg_json,
    std::array<std::array<int64_t, kEngramHeads>, kNumEngramLayers>& primes)
{
    size_t base = cfg_json.find("\"engram_layer_head_vocab_sizes\"");
    if (base == std::string::npos) return false;
    const int one_based[4] = {2, 12, 22, 32};
    for (int s = 0; s < 4; ++s) {
        std::string key = "\"" + std::to_string(one_based[s]) + "\"";
        size_t p = cfg_json.find(key, base);
        if (p == std::string::npos) return false;
        p = cfg_json.find('[', p);
        if (p == std::string::npos) return false;
        int got = 0;
        while (p < cfg_json.size() && got < kEngramHeads) {
            if (cfg_json[p] >= '0' && cfg_json[p] <= '9') {
                char* end = nullptr;
                int64_t v = std::strtoll(cfg_json.c_str() + p, &end, 10);
                primes[s][got++] = v;
                p = static_cast<size_t>(end - cfg_json.c_str());
            } else {
                ++p;
            }
        }
        if (got != kEngramHeads) return false;
    }
    return true;
}

struct SafetensorInfo {
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t data_off = 0; // absolute byte offset inside shard file
    uint64_t nbytes   = 0;
};

static bool parse_safetensors_header(
    const std::string& path,
    std::unordered_map<std::string, SafetensorInfo>& out)
{
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    uint64_t hlen = 0;
    if (!pread_exact(fd, &hlen, 8, 0) || hlen == 0 || hlen > (128ULL << 20)) {
        ::close(fd);
        return false;
    }
    std::string hdr(static_cast<size_t>(hlen), '\0');
    bool ok = pread_exact(fd, hdr.data(), hdr.size(), 8);
    ::close(fd);
    if (!ok) return false;

    const uint64_t data_base = 8ULL + hlen;
    size_t pos = 0;
    const size_t n = hdr.size();
    auto skip_ws = [&]() {
        while (pos < n && (hdr[pos] == ' ' || hdr[pos] == '\n' || hdr[pos] == '\r' || hdr[pos] == '\t' || hdr[pos] == ','))
            ++pos;
    };
    auto read_str = [&]() -> std::string {
        skip_ws();
        if (pos >= n || hdr[pos] != '"') return {};
        ++pos;
        size_t s = pos;
        while (pos < n && hdr[pos] != '"') {
            if (hdr[pos] == '\\') ++pos;
            ++pos;
        }
        std::string r = hdr.substr(s, pos - s);
        if (pos < n) ++pos;
        return r;
    };
    auto skip_obj = [&]() {
        skip_ws();
        int depth = 0;
        bool in_str = false;
        while (pos < n) {
            char c = hdr[pos++];
            if (in_str) {
                if (c == '\\') ++pos;
                else if (c == '"') in_str = false;
            } else {
                if (c == '"') in_str = true;
                else if (c == '{' || c == '[') ++depth;
                else if (c == '}' || c == ']') {
                    --depth;
                    if (depth <= 0) break;
                }
            }
        }
    };

    pos = hdr.find('{');
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < n) {
        skip_ws();
        if (pos >= n || hdr[pos] == '}') break;
        std::string name = read_str();
        skip_ws();
        if (pos < n && hdr[pos] == ':') ++pos;
        skip_ws();
        if (name == "__metadata__") {
            skip_obj();
            continue;
        }
        if (pos >= n || hdr[pos] != '{') break;
        ++pos;
        SafetensorInfo info;
        while (pos < n) {
            skip_ws();
            if (pos >= n || hdr[pos] == '}') { ++pos; break; }
            std::string fk = read_str();
            skip_ws();
            if (pos < n && hdr[pos] == ':') ++pos;
            skip_ws();
            if (fk == "dtype") {
                info.dtype = read_str();
            } else if (fk == "shape") {
                if (pos < n && hdr[pos] == '[') ++pos;
                while (pos < n && hdr[pos] != ']') {
                    if (hdr[pos] >= '0' && hdr[pos] <= '9') {
                        char* end = nullptr;
                        info.shape.push_back(std::strtoull(hdr.c_str() + pos, &end, 10));
                        pos = static_cast<size_t>(end - hdr.c_str());
                    } else {
                        ++pos;
                    }
                }
                if (pos < n && hdr[pos] == ']') ++pos;
            } else if (fk == "data_offsets") {
                if (pos < n && hdr[pos] == '[') ++pos;
                uint64_t b0 = 0, b1 = 0;
                int idx = 0;
                while (pos < n && hdr[pos] != ']') {
                    if (hdr[pos] >= '0' && hdr[pos] <= '9') {
                        char* end = nullptr;
                        uint64_t v = std::strtoull(hdr.c_str() + pos, &end, 10);
                        if (idx == 0) b0 = v; else b1 = v;
                        ++idx;
                        pos = static_cast<size_t>(end - hdr.c_str());
                    } else {
                        ++pos;
                    }
                }
                if (pos < n && hdr[pos] == ']') ++pos;
                info.data_off = data_base + b0;
                info.nbytes = b1 - b0;
            } else {
                if (hdr[pos] == '"') read_str();
                else if (hdr[pos] == '{' || hdr[pos] == '[') skip_obj();
                else while (pos < n && hdr[pos] != ',' && hdr[pos] != '}') ++pos;
            }
        }
        out.emplace(std::move(name), std::move(info));
    }
    return !out.empty();
}

struct PackLayout {
    int rank = 0;
    int world = 1;
    std::vector<PackTensorDesc> descs;
    std::unordered_map<std::string, size_t> by_name;
    uint64_t cur_off = 0;

    void add(const std::string& name, TensorDtype dt,
             std::initializer_list<uint32_t> shape, uint64_t align = 256)
    {
        PackTensorDesc d{};
        std::snprintf(d.name, sizeof(d.name), "%s", name.c_str());
        d.dtype = dt;
        d.ndim = static_cast<uint32_t>(shape.size());
        uint64_t elems = 1;
        uint32_t i = 0;
        for (uint32_t s : shape) {
            d.shape[i++] = s;
            elems *= s;
        }
        uint64_t esz = (dt == kDtypeF32 || dt == kDtypeI32 || dt == kDtypeU32) ? 4
                     : ((dt == kDtypeBF16 || dt == kDtypeF16) ? 2 : 1);
        d.nbytes = elems * esz;
        cur_off = align_up(cur_off, align);
        d.offset = cur_off;
        cur_off += d.nbytes;
        by_name[name] = descs.size();
        descs.push_back(d);
    }

    uint64_t off_of(const std::string& name) const {
        return descs.at(by_name.at(name)).offset;
    }
};

using LayerQuantTable = std::array<std::array<ExpertQuantKind, 2>, kNumLayers>;

static PackLayout build_layout(int rank, int world, bool has_dfly2, bool is_jang, const LayerQuantTable& qkinds) {
    PackLayout L;
    L.rank = rank;
    L.world = world;
    // Leave room for 4096B PackHeader + max tensor descriptor table, aligned to 4096B
    const uint64_t desc_bytes = static_cast<uint64_t>(kPackMaxTensors) * sizeof(PackTensorDesc);
    const uint64_t payload_start = align_up(sizeof(PackHeader) + desc_bytes, kPackAlign);
    L.cur_off = payload_start;

    const uint32_t vocab_loc = static_cast<uint32_t>(kVocab / world);

    // Global trunk
    L.add("embed_tokens", kDtypeBF16, {kVocab, kHidden}, 4096);
    L.add("lm_head", kDtypeBF16, {vocab_loc, kHidden}, 4096);
    L.add("final_norm", kDtypeBF16, {kHidden});
    L.add("hc_head.fn", kDtypeF32, {kHcMult, kHcMult * kHidden});
    L.add("hc_head.base", kDtypeF32, {kHcMult});
    L.add("hc_head.scale", kDtypeF32, {1});

    // Engram metadata (stored inside pack so loader doesn't need extra files)
    L.add("engram.lookup_table", kDtypeI32, {kVocab});
    L.add("engram.head_primes", kDtypeI32, {kNumEngramLayers, kEngramHeads});
    if (is_jang) {
        L.add("moe.quant_kinds", kDtypeU8, {kNumLayers, 2});
    }

    for (int i = 0; i < kNumLayers; ++i) {
        const std::string p = "L" + std::to_string(i) + ".";
        const bool dsa = is_dsa_layer(i);
        const uint32_t h_loc = static_cast<uint32_t>(num_heads_for_layer(i) / world);

        // iHC + norms
        L.add(p + "hc_attn.fn", kDtypeF32, {2 * kHcMult, kHcMult * kHidden});
        L.add(p + "hc_attn.base", kDtypeF32, {2 * kHcMult});
        L.add(p + "hc_attn.scale", kDtypeF32, {2});
        L.add(p + "hc_mlp.fn", kDtypeF32, {2 * kHcMult, kHcMult * kHidden});
        L.add(p + "hc_mlp.base", kDtypeF32, {2 * kHcMult});
        L.add(p + "hc_mlp.scale", kDtypeF32, {2});
        L.add(p + "input_norm", kDtypeBF16, {kHidden});
        L.add(p + "post_attn_norm", kDtypeBF16, {kHidden});

        // Engram projections (layers 1, 11, 21, 31)
        if (engram_index_of_layer(i) >= 0) {
            L.add(p + "eng.head_norms", kDtypeBF16, {kEngramHeads, kEngramHeadDim});
            L.add(p + "eng.val_w", kDtypeBF16, {kHidden, kEngramDim}, 4096);
            L.add(p + "eng.val_b", kDtypeBF16, {kHidden});
            L.add(p + "eng.key_w", kDtypeBF16, {kHcMult, kHidden, kEngramDim}, 4096);
            L.add(p + "eng.key_b", kDtypeBF16, {kHcMult, kHidden});
            L.add(p + "eng.norm_key", kDtypeBF16, {kHcMult, kHidden});
            L.add(p + "eng.norm_query", kDtypeBF16, {kHcMult, kHidden});
            L.add(p + "eng.pre_gamma", kDtypeBF16, {kHidden});
            L.add(p + "eng.per_hc_scales", kDtypeBF16, {kHcMult, kHidden});
        }

        // Attention
        const uint32_t qkvl_rows = kQLoraRank + (kKvLoraRank + kQkRopeDim) + h_loc * kVHeadDim;
        L.add(p + "attn.qkvl_w", kDtypeBF16, {qkvl_rows, kHidden}, 4096);
        L.add(p + "attn.q_a_norm", kDtypeBF16, {kQLoraRank});
        L.add(p + "attn.q_b_w", kDtypeBF16, {h_loc * kQkHeadDim, kQLoraRank}, 4096);
        L.add(p + "attn.kv_a_norm", kDtypeBF16, {kKvLoraRank});
        L.add(p + "attn.w_uk", kDtypeBF16, {h_loc, kKvLoraRank, kQkNopeDim}, 4096);
        L.add(p + "attn.w_uv", kDtypeBF16, {h_loc, kVHeadDim, kKvLoraRank}, 4096);
        L.add(p + "attn.sinks", kDtypeBF16, {h_loc});
        L.add(p + "attn.o_proj_w", kDtypeBF16, {kHidden, h_loc * kVHeadDim}, 4096);
        L.add(p + "attn.post_proj_norm", kDtypeBF16, {kHidden});

        if (dsa) {
            L.add(p + "idx.q_proj", kDtypeBF16, {kIdxNumHeads * kIdxHeadDim, kQLoraRank}, 4096);
            L.add(p + "idx.head_w_proj", kDtypeBF16, {kIdxNumHeads, kHidden});
            L.add(p + "idx.tok_k_proj", kDtypeBF16, {kIdxHeadDim, kHidden});
            L.add(p + "idx.tok_k_norm", kDtypeBF16, {kIdxHeadDim});
            L.add(p + "idx.key_val_w", kDtypeF32, {kIdxHeadDim, kIdxHeadDim});
            L.add(p + "idx.key_gate_w", kDtypeF32, {kIdxHeadDim, kIdxHeadDim});
            L.add(p + "idx.key_norm_w", kDtypeF32, {kIdxHeadDim});
            L.add(p + "idx.intra_ape", kDtypeF32, {kIdxCompressRatio, kIdxHeadDim});
        }

        // MLP
        if (i == 0) {
            const uint32_t inter_loc = static_cast<uint32_t>(kDenseInter / world);
            L.add(p + "dense.gu_w", kDtypeBF16, {2 * inter_loc, kHidden}, 4096);
            L.add(p + "dense.dn_w", kDtypeBF16, {kHidden, inter_loc}, 4096);
            L.add(p + "dense.post_fc2_norm", kDtypeBF16, {kHidden});
        } else {
            const uint32_t inter_loc = static_cast<uint32_t>(kMoeInter / world);
            L.add(p + "moe.router_w", kDtypeBF16, {kNumRoutedExperts, kHidden}, 4096);
            L.add(p + "moe.router_bias", kDtypeF32, {kNumRoutedExperts});
            L.add(p + "moe.lat_dn_w", kDtypeBF16, {kLatentDim, kHidden}, 4096);
            L.add(p + "moe.lat_up_w", kDtypeBF16, {kHidden, kLatentDim}, 4096);
            L.add(p + "moe.sh_gu_w", kDtypeBF16, {2 * inter_loc, kHidden}, 4096);
            L.add(p + "moe.sh_dn_w", kDtypeBF16, {kHidden, inter_loc}, 4096);
            L.add(p + "moe.combine_norm", kDtypeBF16, {kHidden});

            const ExpertQuantKind gu_k = qkinds[i][0];
            const ExpertQuantKind dn_k = qkinds[i][1];
            if (gu_k == kExpNvfp4) {
                L.add(p + "moe.exp_gu_w", kDtypeU8, {kNumRoutedExperts, 2 * inter_loc, kLatentDim / 2}, 4096);
                L.add(p + "moe.exp_gu_s", kDtypeFP8, {kNumRoutedExperts, 2 * inter_loc, kLatentDim / 16}, 4096);
                L.add(p + "moe.exp_g_s2", kDtypeF32, {kNumRoutedExperts});
                L.add(p + "moe.exp_u_s2", kDtypeF32, {kNumRoutedExperts});
                L.add(p + "moe.exp_gu_in_gs", kDtypeF32, {kNumRoutedExperts});
            } else if (is_affine_exp_kind(gu_k)) {
                L.add(p + "moe.exp_gu_u32",  kDtypeU32,  {kNumRoutedExperts, 2 * inter_loc, exp_word_cols(gu_k, kLatentDim)}, 4096);
                L.add(p + "moe.exp_gu_sb",   kDtypeBF16, {kNumRoutedExperts, 2 * inter_loc, exp_group_cols(gu_k, kLatentDim)}, 4096);
                L.add(p + "moe.exp_gu_bias", kDtypeBF16, {kNumRoutedExperts, 2 * inter_loc, exp_group_cols(gu_k, kLatentDim)}, 4096);
            } else {
                L.add(p + "moe.exp_gu_u32",  kDtypeU32,  {kNumRoutedExperts, 2 * inter_loc, exp_word_cols(gu_k, kLatentDim)}, 4096);
                L.add(p + "moe.exp_gu_sb",   kDtypeF16,  {kNumRoutedExperts, 2 * inter_loc}, 4096);
            }

            if (dn_k == kExpNvfp4) {
                L.add(p + "moe.exp_dn_w", kDtypeU8, {kNumRoutedExperts, kLatentDim, inter_loc / 2}, 4096);
                L.add(p + "moe.exp_dn_s", kDtypeFP8, {kNumRoutedExperts, kLatentDim, inter_loc / 16}, 4096);
                L.add(p + "moe.exp_dn_s2", kDtypeF32, {kNumRoutedExperts});
                L.add(p + "moe.exp_dn_in_gs", kDtypeF32, {kNumRoutedExperts});
            } else if (is_affine_exp_kind(dn_k)) {
                L.add(p + "moe.exp_dn_u32",  kDtypeU32,  {kNumRoutedExperts, kLatentDim, exp_word_cols(dn_k, inter_loc)}, 4096);
                L.add(p + "moe.exp_dn_sb",   kDtypeBF16, {kNumRoutedExperts, kLatentDim, exp_group_cols(dn_k, inter_loc)}, 4096);
                L.add(p + "moe.exp_dn_bias", kDtypeBF16, {kNumRoutedExperts, kLatentDim, exp_group_cols(dn_k, inter_loc)}, 4096);
            } else {
                L.add(p + "moe.exp_dn_u32",  kDtypeU32,  {kNumRoutedExperts, kLatentDim, exp_word_cols(dn_k, inter_loc)}, 4096);
                L.add(p + "moe.exp_dn_sb",   kDtypeF16,  {kNumRoutedExperts, kLatentDim}, 4096);
            }
        }
    }

    if (has_dfly2) {
        L.add("dfly.enorm", kDtypeBF16, {kHidden});
        L.add("dfly.hnorm", kDtypeBF16, {kHidden});
        L.add("dfly.eh_proj", kDtypeBF16, {kHidden, 2 * kHidden}, 4096);
        L.add("dfly.gate", kDtypeBF16, {kHidden});
        L.add("dfly.gate1", kDtypeBF16, {kHidden});
        L.add("dfly.gate2", kDtypeBF16, {kHidden});
        L.add("dfly.final_norm", kDtypeBF16, {kHidden});

        const uint32_t h_loc = static_cast<uint32_t>(kDflyHeads / world);
        const uint32_t inter_loc = static_cast<uint32_t>(kDflyInter / world);
        const uint32_t qkvl_rows = kQLoraRank + (kKvLoraRank + kQkRopeDim) + h_loc * kVHeadDim;
        for (int i = 0; i < kDflyNumLayers; ++i) {
            const std::string p = "dfly.L" + std::to_string(i) + ".";
            L.add(p + "input_norm", kDtypeBF16, {kHidden});
            L.add(p + "post_attn_norm", kDtypeBF16, {kHidden});
            L.add(p + "qkvl_w", kDtypeBF16, {qkvl_rows, kHidden}, 4096);
            L.add(p + "q_a_norm", kDtypeBF16, {kQLoraRank});
            L.add(p + "q_b_w", kDtypeBF16, {h_loc * kQkHeadDim, kQLoraRank}, 4096);
            L.add(p + "kv_a_norm", kDtypeBF16, {kKvLoraRank});
            L.add(p + "w_uk", kDtypeBF16, {h_loc, kKvLoraRank, kQkNopeDim}, 4096);
            L.add(p + "w_uv", kDtypeBF16, {h_loc, kVHeadDim, kKvLoraRank}, 4096);
            L.add(p + "sinks", kDtypeBF16, {h_loc});
            L.add(p + "o_proj_w", kDtypeBF16, {kHidden, h_loc * kVHeadDim}, 4096);
            L.add(p + "post_proj_norm", kDtypeBF16, {kHidden});
            L.add(p + "mlp_gu_w", kDtypeBF16, {2 * inter_loc, kHidden}, 4096);
            L.add(p + "mlp_dn_w", kDtypeBF16, {kHidden, inter_loc}, 4096);
        }

        // DFly2.1 logit_correction + confidence_head
        L.add("dfly.lc.hidden_norm", kDtypeBF16, {kHidden});
        L.add("dfly.lc.embed_norm", kDtypeBF16, {kHidden});
        L.add("dfly.lc.gu_w", kDtypeBF16, {2 * kDflyLcInter, 2 * kHidden}, 4096);
        L.add("dfly.lc.dn_w", kDtypeBF16, {kDflyLcRank, kDflyLcInter}, 4096);
        L.add("dfly.lc.out_w", kDtypeBF16, {vocab_loc, kDflyLcRank}, 4096);
        L.add("dfly.lc.slot_scale", kDtypeBF16, {kDflyMaxDraft});
        L.add("dfly.conf.w", kDtypeBF16, {kHidden + kDflyLcRank});
        L.add("dfly.conf.b", kDtypeBF16, {1});
    }

    L.cur_off = align_up(L.cur_off, kPackAlign);
    return L;
}

static void convert_to_f32(const std::string& dtype, const uint8_t* raw, size_t elems, float* dst) {
    if (dtype == "F32") {
        std::memcpy(dst, raw, elems * 4);
    } else if (dtype == "BF16") {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(raw);
        for (size_t i = 0; i < elems; ++i) dst[i] = bf16_to_f32(p[i]);
    } else if (dtype == "F16") {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(raw);
        for (size_t i = 0; i < elems; ++i) dst[i] = f16_to_f32(p[i]);
    }
}

static void convert_to_bf16(const std::string& dtype, const uint8_t* raw, size_t elems, uint16_t* dst) {
    if (dtype == "BF16") {
        std::memcpy(dst, raw, elems * 2);
    } else if (dtype == "F32") {
        const float* p = reinterpret_cast<const float*>(raw);
        for (size_t i = 0; i < elems; ++i) dst[i] = f32_to_bf16_rn(p[i]);
    } else if (dtype == "F16") {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(raw);
        for (size_t i = 0; i < elems; ++i) dst[i] = f32_to_bf16_rn(f16_to_f32(p[i]));
    }
}

// Write a tensor replicated across all TP ranks
static bool write_all_ranks(
    const std::vector<int>& fds, const std::vector<PackLayout>& layouts,
    const std::string& dst_name, uint64_t sub_off, const void* data, size_t nbytes)
{
    for (size_t r = 0; r < fds.size(); ++r) {
        if (!pwrite_exact(fds[r], data, nbytes, layouts[r].off_of(dst_name) + sub_off)) return false;
    }
    return true;
}

// Write a row-sharded (dim 0) matrix across all TP ranks
static bool write_row_sharded(
    const std::vector<int>& fds, const std::vector<PackLayout>& layouts,
    const std::string& dst_name, uint64_t sub_off,
    const uint8_t* src, uint64_t total_rows, uint64_t row_bytes)
{
    const size_t W = fds.size();
    const uint64_t rows_loc = total_rows / W;
    const size_t chunk = static_cast<size_t>(rows_loc * row_bytes);
    for (size_t r = 0; r < W; ++r) {
        if (!pwrite_exact(fds[r], src + r * chunk, chunk, layouts[r].off_of(dst_name) + sub_off))
            return false;
    }
    return true;
}

// Write a col-sharded (dim 1) matrix [rows, total_cols] across all TP ranks
static bool write_col_sharded(
    const std::vector<int>& fds, const std::vector<PackLayout>& layouts,
    const std::string& dst_name, uint64_t sub_off,
    const uint8_t* src, uint64_t rows, uint64_t total_col_bytes)
{
    const size_t W = fds.size();
    const uint64_t loc_col_bytes = total_col_bytes / W;
    std::vector<uint8_t> tmp(static_cast<size_t>(rows * loc_col_bytes));
    for (size_t r = 0; r < W; ++r) {
        const uint64_t src_col_off = r * loc_col_bytes;
        for (uint64_t row = 0; row < rows; ++row) {
            std::memcpy(tmp.data() + row * loc_col_bytes,
                        src + row * total_col_bytes + src_col_off,
                        static_cast<size_t>(loc_col_bytes));
        }
        if (!pwrite_exact(fds[r], tmp.data(), tmp.size(), layouts[r].off_of(dst_name) + sub_off))
            return false;
    }
    return true;
}

// Split kv_b_proj [H * (192 + 256), 512] BF16 -> W_UK [H_loc, 512, 192] & W_UV [H_loc, 256, 512]
static bool write_kv_b_split(
    const std::vector<int>& fds, const std::vector<PackLayout>& layouts,
    const std::string& uk_name, const std::string& uv_name,
    const uint16_t* src, int total_heads)
{
    const int W = static_cast<int>(fds.size());
    const int h_loc = total_heads / W;
    std::vector<uint16_t> w_uk(static_cast<size_t>(h_loc) * kKvLoraRank * kQkNopeDim);
    std::vector<uint16_t> w_uv(static_cast<size_t>(h_loc) * kVHeadDim * kKvLoraRank);

    for (int r = 0; r < W; ++r) {
        for (int lh = 0; lh < h_loc; ++lh) {
            const int h = r * h_loc + lh;
            const size_t h_base = static_cast<size_t>(h) * (kQkNopeDim + kVHeadDim);
            // K_nope: src[(h_base + d) * 512 + rank] -> w_uk[(lh * 512 + rank) * 192 + d]
            for (int d = 0; d < kQkNopeDim; ++d) {
                const uint16_t* row = src + (h_base + d) * kKvLoraRank;
                for (int rk = 0; rk < kKvLoraRank; ++rk) {
                    w_uk[(static_cast<size_t>(lh) * kKvLoraRank + rk) * kQkNopeDim + d] = row[rk];
                }
            }
            // V: src[(h_base + 192 + d) * 512 + rank] -> w_uv[(lh * 256 + d) * 512 + rank]
            std::memcpy(w_uv.data() + static_cast<size_t>(lh) * kVHeadDim * kKvLoraRank,
                        src + (h_base + kQkNopeDim) * kKvLoraRank,
                        static_cast<size_t>(kVHeadDim) * kKvLoraRank * 2);
        }
        if (!pwrite_exact(fds[r], w_uk.data(), w_uk.size() * 2, layouts[r].off_of(uk_name))) return false;
        if (!pwrite_exact(fds[r], w_uv.data(), w_uv.size() * 2, layouts[r].off_of(uv_name))) return false;
    }
    return true;
}

// Stream-pack 3D stacked experts.gate_up_proj [512, 3072, row_bytes] (non-interleaved Gate[0..1536), Up[1536..3072))
// into per-rank [512, 2*inter_loc, row_bytes] with bounded RAM (~24 MiB/thread).
static bool stream_pack_3d_gate_up(
    int src_fd, uint64_t src_off, uint64_t row_bytes,
    const std::vector<int>& fds, const std::vector<PackLayout>& layouts,
    const std::string& dst_name)
{
    const size_t W = fds.size();
    const uint64_t inter_loc = static_cast<uint64_t>(kMoeInter / W);
    const uint64_t exp_src_bytes = static_cast<uint64_t>(2 * kMoeInter) * row_bytes;
    const uint64_t exp_dst_bytes = static_cast<uint64_t>(2 * inter_loc) * row_bytes;
    const uint64_t half_dst_bytes = inter_loc * row_bytes;
    constexpr int kBatch = 8;
    std::vector<uint8_t> buf(static_cast<size_t>(kBatch) * exp_src_bytes);
    std::vector<uint8_t> dst_buf(static_cast<size_t>(kBatch) * exp_dst_bytes);

    for (int e0 = 0; e0 < kNumRoutedExperts; e0 += kBatch) {
        const int eb = std::min(kBatch, kNumRoutedExperts - e0);
        if (!pread_exact(src_fd, buf.data(), static_cast<size_t>(eb) * exp_src_bytes,
                         src_off + static_cast<uint64_t>(e0) * exp_src_bytes)) {
            return false;
        }
        if (W == 1) {
            if (!pwrite_exact(fds[0], buf.data(), static_cast<size_t>(eb) * exp_dst_bytes,
                              layouts[0].off_of(dst_name) + static_cast<uint64_t>(e0) * exp_dst_bytes)) {
                return false;
            }
            continue;
        }
        for (size_t r = 0; r < W; ++r) {
            const uint64_t gate_src_off = r * half_dst_bytes;
            const uint64_t up_src_off   = static_cast<uint64_t>(kMoeInter) * row_bytes + r * half_dst_bytes;
            for (int i = 0; i < eb; ++i) {
                const uint8_t* se = buf.data() + static_cast<size_t>(i) * exp_src_bytes;
                uint8_t* de       = dst_buf.data() + static_cast<size_t>(i) * exp_dst_bytes;
                std::memcpy(de, se + gate_src_off, static_cast<size_t>(half_dst_bytes));
                std::memcpy(de + half_dst_bytes, se + up_src_off, static_cast<size_t>(half_dst_bytes));
            }
            if (!pwrite_exact(fds[r], dst_buf.data(), static_cast<size_t>(eb) * exp_dst_bytes,
                              layouts[r].off_of(dst_name) + static_cast<uint64_t>(e0) * exp_dst_bytes)) {
                return false;
            }
        }
    }
    return true;
}

// Stream-pack 3D stacked experts.down_proj [512, 1536, total_col_bytes] -> col-sharded [512, 1536, total_col_bytes/TP]
static bool stream_pack_3d_down_col_sharded(
    int src_fd, uint64_t src_off, uint64_t total_col_bytes,
    const std::vector<int>& fds, const std::vector<PackLayout>& layouts,
    const std::string& dst_name)
{
    const size_t W = fds.size();
    const uint64_t loc_col_bytes = total_col_bytes / W;
    const uint64_t exp_src_bytes = static_cast<uint64_t>(kLatentDim) * total_col_bytes;
    const uint64_t exp_dst_bytes = static_cast<uint64_t>(kLatentDim) * loc_col_bytes;
    constexpr int kBatch = 8;
    std::vector<uint8_t> buf(static_cast<size_t>(kBatch) * exp_src_bytes);
    std::vector<uint8_t> dst_buf(static_cast<size_t>(kBatch) * exp_dst_bytes);

    for (int e0 = 0; e0 < kNumRoutedExperts; e0 += kBatch) {
        const int eb = std::min(kBatch, kNumRoutedExperts - e0);
        if (!pread_exact(src_fd, buf.data(), static_cast<size_t>(eb) * exp_src_bytes,
                         src_off + static_cast<uint64_t>(e0) * exp_src_bytes)) {
            return false;
        }
        if (W == 1) {
            if (!pwrite_exact(fds[0], buf.data(), static_cast<size_t>(eb) * exp_dst_bytes,
                              layouts[0].off_of(dst_name) + static_cast<uint64_t>(e0) * exp_dst_bytes)) {
                return false;
            }
            continue;
        }
        for (size_t r = 0; r < W; ++r) {
            const uint64_t c_off = r * loc_col_bytes;
            for (int i = 0; i < eb; ++i) {
                const uint8_t* se = buf.data() + static_cast<size_t>(i) * exp_src_bytes;
                uint8_t* de       = dst_buf.data() + static_cast<size_t>(i) * exp_dst_bytes;
                for (int row = 0; row < kLatentDim; ++row) {
                    std::memcpy(de + static_cast<size_t>(row) * loc_col_bytes,
                                se + static_cast<size_t>(row) * total_col_bytes + c_off,
                                static_cast<size_t>(loc_col_bytes));
                }
            }
            if (!pwrite_exact(fds[r], dst_buf.data(), static_cast<size_t>(eb) * exp_dst_bytes,
                              layouts[r].off_of(dst_name) + static_cast<uint64_t>(e0) * exp_dst_bytes)) {
                return false;
            }
        }
    }
    return true;
}

// Dequantize MLX/JANG 8-bit affine g64 (U32 weight [N, K/4], BF16/F16 scales & biases [N, K/64]) -> exact BF16 [N, K]
static void dequant_affine8_g64_to_bf16(
    const uint32_t* w_u32,
    const uint16_t* scales, const std::string& s_dtype,
    const uint16_t* biases, const std::string& b_dtype,
    size_t rows, size_t K, uint16_t* dst_bf16)
{
    const size_t words_per_row = K / 4;
    const size_t grps_per_row  = K / 64;
    const bool s_f16 = (s_dtype == "F16");
    const bool b_f16 = (b_dtype == "F16");
    for (size_t r = 0; r < rows; ++r) {
        const uint32_t* wr = w_u32 + r * words_per_row;
        const uint16_t* sr = scales + r * grps_per_row;
        const uint16_t* br = biases + r * grps_per_row;
        uint16_t* dr       = dst_bf16 + r * K;
        for (size_t g = 0; g < grps_per_row; ++g) {
            const float sc = s_f16 ? f16_to_f32(sr[g]) : bf16_to_f32(sr[g]);
            const float bi = b_f16 ? f16_to_f32(br[g]) : bf16_to_f32(br[g]);
            const size_t w0 = g * 16;
            const size_t k0 = g * 64;
            for (size_t wi = 0; wi < 16; ++wi) {
                const uint32_t word = wr[w0 + wi];
                dr[k0 + wi * 4 + 0] = f32_to_bf16_rn(static_cast<float>( word        & 0xFFu) * sc + bi);
                dr[k0 + wi * 4 + 1] = f32_to_bf16_rn(static_cast<float>((word >>  8) & 0xFFu) * sc + bi);
                dr[k0 + wi * 4 + 2] = f32_to_bf16_rn(static_cast<float>((word >> 16) & 0xFFu) * sc + bi);
                dr[k0 + wi * 4 + 3] = f32_to_bf16_rn(static_cast<float>((word >> 24) & 0xFFu) * sc + bi);
            }
        }
    }
}

static bool extract_engram_stream(
    int src_fd, uint64_t src_off, uint64_t nbytes, const std::string& dst_path)
{
    int out_fd = ::open(dst_path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
    if (out_fd < 0) return false;
    const size_t kBuf = 32ULL << 20;
    std::vector<uint8_t> buf(kBuf);
    uint64_t done = 0;
    while (done < nbytes) {
        size_t chunk = static_cast<size_t>(std::min<uint64_t>(kBuf, nbytes - done));
        if (!pread_exact(src_fd, buf.data(), chunk, src_off + done)) { ::close(out_fd); return false; }
        if (!pwrite_exact(out_fd, buf.data(), chunk, done)) { ::close(out_fd); return false; }
        done += chunk;
    }
    ::close(out_fd);
    return true;
}

static void usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s --model <hf_dir> --out <out_dir> --tp <1|2|4> [--threads 8] [--skip-engram] [--engram-dir <dir>]\n",
        prog);
}

} // namespace

int main(int argc, char** argv) {
    std::string model_dir;
    std::string out_dir;
    std::string engram_dir;
    int tp = 4;
    int threads = 8;
    bool skip_engram = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--engram-dir" && i + 1 < argc) engram_dir = argv[++i];
        else if (a == "--tp" && i + 1 < argc) tp = std::atoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (a == "--skip-engram") skip_engram = true;
        else { usage(argv[0]); return 1; }
    }
    if (model_dir.empty() || out_dir.empty() || (tp != 1 && tp != 2 && tp != 4)) {
        usage(argv[0]);
        return 1;
    }
    if (engram_dir.empty()) engram_dir = out_dir;

    const auto t0 = std::chrono::steady_clock::now();
    ::mkdir(out_dir.c_str(), 0755);
    ::mkdir(engram_dir.c_str(), 0755);

    std::string cfg_str = read_whole_file(model_dir + "/config.json");
    std::string idx_str = read_whole_file(model_dir + "/model.safetensors.index.json");
    if (cfg_str.empty() || idx_str.empty()) {
        std::fprintf(stderr, "[hy41_pack] ERROR: failed reading config.json or model.safetensors.index.json in %s\n",
                     model_dir.c_str());
        return 1;
    }

    // A reused output directory must not give new weights the previous tokenizer.
    std::string tokenizer = read_whole_file(model_dir + "/tokenizer.json");
    if (tokenizer.empty() && ::access((out_dir + "/tokenizer.json").c_str(), F_OK) == 0) {
        std::fprintf(stderr, "[hy41_pack] ERROR: no source tokenizer.json to replace the one in %s. Use a fresh output directory or supply the tokenizer.\n", out_dir.c_str());
        return 1;
    }

    std::unordered_map<std::string, std::string> weight_map;
    if (!parse_weight_map(idx_str, weight_map)) {
        std::fprintf(stderr, "[hy41_pack] ERROR: failed parsing weight_map\n");
        return 1;
    }
    std::array<std::array<int64_t, kEngramHeads>, kNumEngramLayers> primes{};
    if (!parse_engram_primes(cfg_str, primes)) {
        std::fprintf(stderr, "[hy41_pack] ERROR: failed parsing engram_layer_head_vocab_sizes\n");
        return 1;
    }

    bool has_dfly2 = weight_map.count("model.dfly_layers.0.input_layernorm.weight") > 0;
    // Classify the entire index. A missing first projection must not select NVFP4.
    bool is_jang = false, has_nvfp4 = false;
    for (const auto& item : weight_map) {
        const auto& key = item.first;
        auto at = key.find(".mlp.experts.");
        if (at == std::string::npos) continue;
        at += sizeof(".mlp.experts.") - 1;
        if (key.compare(at, 13, "gate_up_proj.") == 0 || key.compare(at, 10, "down_proj.") == 0) is_jang = true;
        else if (at < key.size() && key[at] >= '0' && key[at] <= '9') has_nvfp4 = true;
    }
    if (is_jang && has_nvfp4) {
        std::fprintf(stderr, "[hy41_pack] ERROR: mixed stacked and individual expert weights\n");
        return 1;
    }

    // Detect per-layer expert quantization profile for JANG_4M / JANGH2 models!
    LayerQuantTable qkinds{};
    for (int i = 0; i < kNumLayers; ++i) { qkinds[i][0] = kExpNvfp4; qkinds[i][1] = kExpNvfp4; }
    std::unordered_map<std::string, std::unordered_map<std::string, SafetensorInfo>> shard_hdr_cache;
    auto get_tensor_info = [&](const std::string& tname, std::string* out_shard = nullptr) -> const SafetensorInfo* {
        auto wit = weight_map.find(tname);
        if (wit == weight_map.end()) return nullptr;
        if (out_shard) *out_shard = wit->second;
        auto& sh_map = shard_hdr_cache[wit->second];
        if (sh_map.empty()) {
            if (!parse_safetensors_header(model_dir + "/" + wit->second, sh_map)) return nullptr;
        }
        auto tit = sh_map.find(tname);
        return (tit != sh_map.end()) ? &tit->second : nullptr;
    };
    if (is_jang) {
        for (int i = 1; i < kNumLayers; ++i) {
            const std::string pref = "model.layers." + std::to_string(i) + ".mlp.experts.";
            for (int p = 0; p < 2; ++p) {
                const std::string proj = (p == 0) ? "gate_up_proj" : "down_proj";
                const std::string key = pref + proj + ".";
                const uint64_t rows = p == 0 ? 2 * kMoeInter : kLatentDim;
                const uint32_t cols = p == 0 ? kLatentDim : kMoeInter;
                auto matches = [&](const char* field, const char* dtype, uint64_t width) {
                    const auto* ti = get_tensor_info(key + field);
                    if (!ti || ti->dtype != dtype) return false;
                    std::vector<uint64_t> shape{kNumRoutedExperts, rows};
                    if (width || ti->shape.size() == 3) shape.push_back(width ? width : 1);
                    return ti->shape == shape && ti->nbytes == kNumRoutedExperts * rows *
                           (width ? width : 1) * (ti->dtype == "U32" ? 4 : 2);
                };
                // Each projection may use its own encoding, but only one writer per output tensor.
                for (auto kind : {kExpAffine4G64, kExpAffine4G32, kExpAffine6G64, kExpJangh2, kExpJangh3}) {
                    if (is_affine_exp_kind(kind)) {
                        const auto groups = exp_group_cols(kind, cols);
                        if (weight_map.count(key + "tq2_packed") || weight_map.count(key + "tq2_scales") ||
                            !matches("weight", "U32", exp_word_cols(kind, cols)) ||
                            !matches("scales", "BF16", groups) || !matches("biases", "BF16", groups)) continue;
                    } else {
                        if (weight_map.count(key + "weight") || weight_map.count(key + "scales") ||
                            weight_map.count(key + "biases") || !matches("tq2_packed", "U32", exp_word_cols(kind, cols)) ||
                            !matches("tq2_scales", "F16", 0)) continue;
                    }
                    qkinds[i][p] = kind;
                    break;
                }
                if (qkinds[i][p] == kExpNvfp4) {
                    std::fprintf(stderr, "[hy41_pack] ERROR: missing or inconsistent JANG tensors for %s%s\n",
                                 pref.c_str(), proj.c_str());
                    return 1;
                }
            }
        }
    }

    std::fprintf(stderr, "[hy41_pack] Model: %s | Format=%s | TP=%d | DFly2.1=%s | threads=%d | skip_engram=%d\n",
                 model_dir.c_str(), is_jang ? "JANG-v2" : "NVFP4-v1", tp, has_dfly2 ? "YES" : "NO", threads, skip_engram ? 1 : 0);

    // A skipped external table may be the only tensor in its shard.
    if (skip_engram) {
        for (int layer : kEngramLayerIds)
            weight_map.erase("model.layers." + std::to_string(layer) + ".engram_layer.multi_head_embedding.embedding.weight");
    }

    // Group tensors by shard file
    std::unordered_map<std::string, std::vector<std::string>> shard_tensors;
    for (const auto& kv : weight_map) {
        if (kv.first.rfind("vit.", 0) == 0) continue; // Vision tower skipped for LLM pack
        shard_tensors[kv.second].push_back(kv.first);
    }
    std::vector<std::string> shards;
    shards.reserve(shard_tensors.size());
    for (const auto& kv : shard_tensors) shards.push_back(kv.first);
    std::sort(shards.begin(), shards.end());
    std::fprintf(stderr, "[hy41_pack] Scanning %zu safetensors shards...\n", shards.size());

    // Build exact per-rank layouts and pre-allocate output files
    std::vector<PackLayout> layouts(tp);
    std::vector<int> out_fds(tp, -1);
    std::vector<PackHeader> headers(tp); // written last, so an unfinished pack is never loadable
    for (int r = 0; r < tp; ++r) {
        layouts[r] = build_layout(r, tp, has_dfly2, is_jang, qkinds);
        std::string ppath = out_dir + "/rank" + std::to_string(r) + ".hy41";
        out_fds[r] = ::open(ppath.c_str(), O_CREAT | O_RDWR | O_TRUNC, 0644);
        if (out_fds[r] < 0) {
            std::fprintf(stderr, "[hy41_pack] ERROR: open(%s): %s\n", ppath.c_str(), std::strerror(errno));
            return 1;
        }
        if (::ftruncate(out_fds[r], static_cast<off_t>(layouts[r].cur_off)) != 0) {
            std::fprintf(stderr, "[hy41_pack] ERROR: ftruncate(%s): %s\n", ppath.c_str(), std::strerror(errno));
            return 1;
        }
        PackHeader& hdr = headers[r];
        hdr.magic            = kPackMagic;
        hdr.version          = is_jang ? kPackVersionJang : kPackVersion;
        hdr.tp_rank          = static_cast<uint32_t>(r);
        hdr.tp_world         = static_cast<uint32_t>(tp);
        hdr.has_dfly2        = has_dfly2 ? 1u : 0u;
        hdr.num_tensors      = static_cast<uint32_t>(layouts[r].descs.size());
        hdr.payload_offset   = layouts[r].descs[0].offset;
        hdr.payload_bytes    = layouts[r].cur_off - hdr.payload_offset;
        hdr.total_file_bytes = layouts[r].cur_off;
        if (!pwrite_exact(out_fds[r], layouts[r].descs.data(),
                          layouts[r].descs.size() * sizeof(PackTensorDesc), sizeof(hdr))) {
            std::fprintf(stderr, "[hy41_pack] ERROR: tensor table write failed for rank %d\n", r);
            return 1;
        }
        // Write engram primes (I32[4, 16])
        int32_t primes_i32[kNumEngramLayers][kEngramHeads];
        for (int s = 0; s < kNumEngramLayers; ++s)
            for (int h = 0; h < kEngramHeads; ++h)
                primes_i32[s][h] = static_cast<int32_t>(primes[s][h]);
        if (!pwrite_exact(out_fds[r], primes_i32, sizeof(primes_i32), layouts[r].off_of("engram.head_primes"))) {
            std::fprintf(stderr, "[hy41_pack] ERROR: writing engram.head_primes failed for rank %d\n", r);
            return 1;
        }
        if (is_jang) {
            uint8_t qk_u8[kNumLayers][2];
            for (int i = 0; i < kNumLayers; ++i) {
                qk_u8[i][0] = static_cast<uint8_t>(qkinds[i][0]);
                qk_u8[i][1] = static_cast<uint8_t>(qkinds[i][1]);
            }
            if (!pwrite_exact(out_fds[r], qk_u8, sizeof(qk_u8), layouts[r].off_of("moe.quant_kinds"))) {
                std::fprintf(stderr, "[hy41_pack] ERROR: writing moe.quant_kinds failed for rank %d\n", r);
                return 1;
            }
        }
    }
    std::fprintf(stderr, "[hy41_pack] Per-rank pack size: %.2f GiB (%zu tensors)\n",
                 layouts[0].cur_off / double(1ULL << 30), layouts[0].descs.size());

    std::atomic<size_t> next_shard{0};
    std::atomic<size_t> done_shards{0};
    std::atomic<uint64_t> tensors_packed{0};
    std::atomic<bool> failed{false};
    std::mutex err_mu;

    std::mutex hdr_cache_mu;
    auto read_companion_tensor = [&](const std::string& tname,
                                     const std::string& cur_sh, int cur_fd,
                                     const std::unordered_map<std::string, SafetensorInfo>& cur_hdr,
                                     std::vector<uint8_t>& out_buf, std::string& out_dtype) -> bool {
        auto wit = weight_map.find(tname);
        if (wit == weight_map.end()) return false;
        if (wit->second == cur_sh) {
            auto tit = cur_hdr.find(tname);
            if (tit == cur_hdr.end()) return false;
            out_dtype = tit->second.dtype;
            out_buf.resize(static_cast<size_t>(tit->second.nbytes));
            return pread_exact(cur_fd, out_buf.data(), out_buf.size(), tit->second.data_off);
        }
        SafetensorInfo ti_copy;
        {
            std::lock_guard<std::mutex> lk(hdr_cache_mu);
            auto& sh_map = shard_hdr_cache[wit->second];
            if (sh_map.empty() && !parse_safetensors_header(model_dir + "/" + wit->second, sh_map)) return false;
            auto tit = sh_map.find(tname);
            if (tit == sh_map.end()) return false;
            ti_copy = tit->second;
        }
        int sfd = ::open((model_dir + "/" + wit->second).c_str(), O_RDONLY);
        if (sfd < 0) return false;
        out_dtype = ti_copy.dtype;
        out_buf.resize(static_cast<size_t>(ti_copy.nbytes));
        bool ok = pread_exact(sfd, out_buf.data(), out_buf.size(), ti_copy.data_off);
        ::close(sfd);
        return ok;
    };

    auto worker = [&]() {
        std::vector<uint8_t> raw_buf;
        std::vector<uint8_t> sc_buf, bi_buf;
        std::vector<float> f32_buf;
        std::vector<uint16_t> bf16_buf;

        while (!failed.load(std::memory_order_relaxed)) {
            size_t si = next_shard.fetch_add(1);
            if (si >= shards.size()) break;
            const std::string& sh = shards[si];
            const std::string sh_path = model_dir + "/" + sh;

            std::unordered_map<std::string, SafetensorInfo> hdr;
            if (!parse_safetensors_header(sh_path, hdr)) {
                std::lock_guard<std::mutex> lk(err_mu);
                std::fprintf(stderr, "[hy41_pack] ERROR: failed parsing shard header %s\n", sh_path.c_str());
                failed.store(true);
                return;
            }
            int fd = ::open(sh_path.c_str(), O_RDONLY);
            if (fd < 0) {
                std::lock_guard<std::mutex> lk(err_mu);
                std::fprintf(stderr, "[hy41_pack] ERROR: open(%s)\n", sh_path.c_str());
                failed.store(true);
                return;
            }

            for (const std::string& name : shard_tensors[sh]) {
                auto it = hdr.find(name);
                if (it == hdr.end()) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    std::fprintf(stderr, "[hy41_pack] ERROR: missing indexed tensor %s in %s\n", name.c_str(), sh.c_str());
                    failed.store(true);
                    ::close(fd);
                    return;
                }
                const SafetensorInfo& ti = it->second;

                // Handle giant SSD-resident Engram tables via streaming copy!
                if (name.find(".engram_layer.multi_head_embedding.embedding.weight") != std::string::npos) {
                    int layer = std::atoi(name.c_str() + 13); // "model.layers."
                    if (!skip_engram) {
                        std::string dst = engram_dir + "/engram_L" + std::to_string(layer) + ".bin";
                        std::fprintf(stderr, "[hy41_pack] Streaming Engram L%d (%.2f GiB) -> %s\n",
                                     layer, ti.nbytes / double(1ULL << 30), dst.c_str());
                        if (!extract_engram_stream(fd, ti.data_off, ti.nbytes, dst)) {
                            std::lock_guard<std::mutex> lk(err_mu);
                            std::fprintf(stderr, "[hy41_pack] ERROR: streaming Engram L%d failed\n", layer);
                            failed.store(true);
                            ::close(fd);
                            return;
                        }
                    }
                    tensors_packed.fetch_add(1);
                    continue;
                }

                // JANG-v2: stream 3D stacked routed experts directly (bounded RAM!) and skip non-expert .scales/.biases
                if (is_jang) {
                    if (name.find(".mlp.experts.gate_up_proj.") != std::string::npos ||
                        name.find(".mlp.experts.down_proj.") != std::string::npos) {
                        size_t d1 = name.find('.', 13);
                        int layer = std::atoi(name.substr(13, d1 - 13).c_str());
                        std::string p = "L" + std::to_string(layer) + ".";
                        const bool is_gu = (name.find(".experts.gate_up_proj.") != std::string::npos);
                        const size_t last_dot = name.rfind('.');
                        const std::string field = name.substr(last_dot + 1);
                        bool ok_exp = true;
                        if (is_gu) {
                            if (field == "weight" || field == "tq2_packed") {
                                ok_exp = stream_pack_3d_gate_up(fd, ti.data_off, ti.shape[2] * 4ULL, out_fds, layouts, p + "moe.exp_gu_u32");
                            } else if (field == "scales") {
                                ok_exp = stream_pack_3d_gate_up(fd, ti.data_off, ti.shape[2] * 2ULL, out_fds, layouts, p + "moe.exp_gu_sb");
                            } else if (field == "biases") {
                                ok_exp = stream_pack_3d_gate_up(fd, ti.data_off, ti.shape[2] * 2ULL, out_fds, layouts, p + "moe.exp_gu_bias");
                            } else if (field == "tq2_scales") {
                                ok_exp = stream_pack_3d_gate_up(fd, ti.data_off, 2ULL, out_fds, layouts, p + "moe.exp_gu_sb");
                            }
                        } else {
                            if (field == "weight" || field == "tq2_packed") {
                                ok_exp = stream_pack_3d_down_col_sharded(fd, ti.data_off, ti.shape[2] * 4ULL, out_fds, layouts, p + "moe.exp_dn_u32");
                            } else if (field == "scales") {
                                ok_exp = stream_pack_3d_down_col_sharded(fd, ti.data_off, ti.shape[2] * 2ULL, out_fds, layouts, p + "moe.exp_dn_sb");
                            } else if (field == "biases") {
                                ok_exp = stream_pack_3d_down_col_sharded(fd, ti.data_off, ti.shape[2] * 2ULL, out_fds, layouts, p + "moe.exp_dn_bias");
                            } else if (field == "tq2_scales") {
                                raw_buf.resize(static_cast<size_t>(ti.nbytes));
                                ok_exp = pread_exact(fd, raw_buf.data(), raw_buf.size(), ti.data_off) &&
                                         write_all_ranks(out_fds, layouts, p + "moe.exp_dn_sb", 0, raw_buf.data(), raw_buf.size());
                            }
                        }
                        if (!ok_exp) {
                            std::lock_guard<std::mutex> lk(err_mu);
                            std::fprintf(stderr, "[hy41_pack] ERROR: failed streaming 3D expert tensor %s\n", name.c_str());
                            failed.store(true);
                            ::close(fd);
                            return;
                        }
                        tensors_packed.fetch_add(1);
                        continue;
                    }
                    // Non-expert .scales / .biases are consumed alongside their companion .weight
                    auto ends_w = [](const std::string& s, const char* suf) {
                        size_t sl = std::strlen(suf);
                        return s.size() >= sl && s.compare(s.size() - sl, sl, suf) == 0;
                    };
                    if (ends_w(name, ".scales") || ends_w(name, ".biases")) {
                        tensors_packed.fetch_add(1);
                        continue;
                    }
                }

                raw_buf.resize(static_cast<size_t>(ti.nbytes));
                if (!pread_exact(fd, raw_buf.data(), raw_buf.size(), ti.data_off)) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    std::fprintf(stderr, "[hy41_pack] ERROR: pread %s from %s\n", name.c_str(), sh.c_str());
                    failed.store(true);
                    ::close(fd);
                    return;
                }

                auto as_bf16 = [&]() -> const uint16_t* {
                    if (ti.dtype == "U32" && is_jang && name.size() > 7 &&
                        name.compare(name.size() - 7, 7, ".weight") == 0) {
                        const std::string base = name.substr(0, name.size() - 7);
                        std::string s_dt, b_dt;
                        if (!read_companion_tensor(base + ".scales", sh, fd, hdr, sc_buf, s_dt) ||
                            !read_companion_tensor(base + ".biases", sh, fd, hdr, bi_buf, b_dt)) {
                            std::lock_guard<std::mutex> lk(err_mu);
                            std::fprintf(stderr, "[hy41_pack] ERROR: missing affine scales/biases for %s\n", name.c_str());
                            failed.store(true);
                            return nullptr;
                        }
                        const size_t rows = static_cast<size_t>(ti.shape[0]);
                        const size_t K    = static_cast<size_t>(ti.shape[1]) * 4ULL;
                        bf16_buf.resize(rows * K);
                        dequant_affine8_g64_to_bf16(
                            reinterpret_cast<const uint32_t*>(raw_buf.data()),
                            reinterpret_cast<const uint16_t*>(sc_buf.data()), s_dt,
                            reinterpret_cast<const uint16_t*>(bi_buf.data()), b_dt,
                            rows, K, bf16_buf.data());
                        return bf16_buf.data();
                    }
                    size_t elems = (ti.dtype == "BF16" || ti.dtype == "F16") ? (ti.nbytes / 2) : (ti.nbytes / 4);
                    if (ti.dtype == "BF16") return reinterpret_cast<const uint16_t*>(raw_buf.data());
                    bf16_buf.resize(elems);
                    convert_to_bf16(ti.dtype, raw_buf.data(), elems, bf16_buf.data());
                    return bf16_buf.data();
                };
                auto as_f32 = [&]() -> const float* {
                    size_t elems = (ti.dtype == "F32") ? (ti.nbytes / 4) : (ti.nbytes / 2);
                    if (ti.dtype == "F32") return reinterpret_cast<const float*>(raw_buf.data());
                    f32_buf.resize(elems);
                    convert_to_f32(ti.dtype, raw_buf.data(), elems, f32_buf.data());
                    return f32_buf.data();
                };

                bool ok = true;

                // 1. Global trunk
                if (name == "model.embed_tokens.weight") {
                    ok = write_all_ranks(out_fds, layouts, "embed_tokens", 0, as_bf16(), size_t(kVocab) * kHidden * 2);
                } else if (name == "lm_head.weight") {
                    ok = write_row_sharded(out_fds, layouts, "lm_head", 0,
                                           reinterpret_cast<const uint8_t*>(as_bf16()), kVocab, kHidden * 2);
                } else if (name == "model.norm.weight") {
                    ok = write_all_ranks(out_fds, layouts, "final_norm", 0, as_bf16(), kHidden * 2);
                } else if (name == "model.hc_head.hc_head_fn") {
                    ok = write_all_ranks(out_fds, layouts, "hc_head.fn", 0, as_f32(), kHcMult * kHcMult * kHidden * 4);
                } else if (name == "model.hc_head.hc_head_base") {
                    ok = write_all_ranks(out_fds, layouts, "hc_head.base", 0, as_f32(), kHcMult * 4);
                } else if (name == "model.hc_head.hc_head_scale") {
                    ok = write_all_ranks(out_fds, layouts, "hc_head.scale", 0, as_f32(), 4);
                }
                // 2. Backbone layers 0..41
                else if (name.rfind("model.layers.", 0) == 0) {
                    size_t d1 = name.find('.', 13);
                    int layer = std::atoi(name.substr(13, d1 - 13).c_str());
                    std::string tail = name.substr(d1 + 1);
                    std::string p = "L" + std::to_string(layer) + ".";
                    const int H = num_heads_for_layer(layer);

                    // Fast path: NVFP4 routed experts (251,904 tensors!)
                    if (tail.rfind("mlp.experts.", 0) == 0) {
                        size_t d2 = tail.find('.', 12);
                        int exp = std::atoi(tail.substr(12, d2 - 12).c_str());
                        std::string et = tail.substr(d2 + 1);
                        const uint64_t inter_loc = static_cast<uint64_t>(kMoeInter / tp);

                        if (et == "gate_proj.weight_packed" || et == "up_proj.weight_packed") {
                            const bool is_up = (et[0] == 'u');
                            const uint64_t row_b = kLatentDim / 2;
                            const uint64_t exp_stride = (2 * inter_loc) * row_b;
                            const uint64_t sub = static_cast<uint64_t>(exp) * exp_stride + (is_up ? inter_loc * row_b : 0);
                            ok = write_row_sharded(out_fds, layouts, p + "moe.exp_gu_w", sub, raw_buf.data(), kMoeInter, row_b);
                        } else if (et == "gate_proj.weight_scale" || et == "up_proj.weight_scale") {
                            const bool is_up = (et[0] == 'u');
                            const uint64_t row_b = kLatentDim / 16;
                            const uint64_t exp_stride = (2 * inter_loc) * row_b;
                            const uint64_t sub = static_cast<uint64_t>(exp) * exp_stride + (is_up ? inter_loc * row_b : 0);
                            ok = write_row_sharded(out_fds, layouts, p + "moe.exp_gu_s", sub, raw_buf.data(), kMoeInter, row_b);
                        } else if (et == "gate_proj.weight_global_scale") {
                            float s2 = 1.0f / as_f32()[0];
                            ok = write_all_ranks(out_fds, layouts, p + "moe.exp_g_s2", static_cast<uint64_t>(exp) * 4, &s2, 4);
                        } else if (et == "up_proj.weight_global_scale") {
                            float s2 = 1.0f / as_f32()[0];
                            ok = write_all_ranks(out_fds, layouts, p + "moe.exp_u_s2", static_cast<uint64_t>(exp) * 4, &s2, 4);
                        } else if (et == "gate_proj.input_global_scale") {
                            float igs = as_f32()[0];
                            ok = write_all_ranks(out_fds, layouts, p + "moe.exp_gu_in_gs", static_cast<uint64_t>(exp) * 4, &igs, 4);
                        } else if (et == "down_proj.weight_packed") {
                            const uint64_t exp_stride = static_cast<uint64_t>(kLatentDim) * (inter_loc / 2);
                            ok = write_col_sharded(out_fds, layouts, p + "moe.exp_dn_w",
                                                   static_cast<uint64_t>(exp) * exp_stride,
                                                   raw_buf.data(), kLatentDim, kMoeInter / 2);
                        } else if (et == "down_proj.weight_scale") {
                            const uint64_t exp_stride = static_cast<uint64_t>(kLatentDim) * (inter_loc / 16);
                            ok = write_col_sharded(out_fds, layouts, p + "moe.exp_dn_s",
                                                   static_cast<uint64_t>(exp) * exp_stride,
                                                   raw_buf.data(), kLatentDim, kMoeInter / 16);
                        } else if (et == "down_proj.weight_global_scale") {
                            float s2 = 1.0f / as_f32()[0];
                            ok = write_all_ranks(out_fds, layouts, p + "moe.exp_dn_s2", static_cast<uint64_t>(exp) * 4, &s2, 4);
                        } else if (et == "down_proj.input_global_scale") {
                            float igs = as_f32()[0];
                            ok = write_all_ranks(out_fds, layouts, p + "moe.exp_dn_in_gs", static_cast<uint64_t>(exp) * 4, &igs, 4);
                        }
                    }
                    // iHC & norms
                    else if (tail == "hc_attn_layer.hc_pre.hc_fn")    ok = write_all_ranks(out_fds, layouts, p + "hc_attn.fn", 0, as_f32(), 8 * 4 * kHidden * 4);
                    else if (tail == "hc_attn_layer.hc_pre.hc_base")  ok = write_all_ranks(out_fds, layouts, p + "hc_attn.base", 0, as_f32(), 8 * 4);
                    else if (tail == "hc_attn_layer.hc_pre.hc_scale") ok = write_all_ranks(out_fds, layouts, p + "hc_attn.scale", 0, as_f32(), 2 * 4);
                    else if (tail == "hc_mlp_layer.hc_pre.hc_fn")     ok = write_all_ranks(out_fds, layouts, p + "hc_mlp.fn", 0, as_f32(), 8 * 4 * kHidden * 4);
                    else if (tail == "hc_mlp_layer.hc_pre.hc_base")   ok = write_all_ranks(out_fds, layouts, p + "hc_mlp.base", 0, as_f32(), 8 * 4);
                    else if (tail == "hc_mlp_layer.hc_pre.hc_scale")  ok = write_all_ranks(out_fds, layouts, p + "hc_mlp.scale", 0, as_f32(), 2 * 4);
                    else if (tail == "input_layernorm.weight")        ok = write_all_ranks(out_fds, layouts, p + "input_norm", 0, as_bf16(), kHidden * 2);
                    else if (tail == "post_attention_layernorm.weight") ok = write_all_ranks(out_fds, layouts, p + "post_attn_norm", 0, as_bf16(), kHidden * 2);
                    // Attention
                    else if (tail == "self_attn.q_a_proj.weight") {
                        ok = write_all_ranks(out_fds, layouts, p + "attn.qkvl_w", 0, as_bf16(), size_t(kQLoraRank) * kHidden * 2);
                    } else if (tail == "self_attn.kv_a_proj_with_mqa.weight") {
                        uint64_t sub = uint64_t(kQLoraRank) * kHidden * 2;
                        ok = write_all_ranks(out_fds, layouts, p + "attn.qkvl_w", sub, as_bf16(), size_t(kKvLoraRank + kQkRopeDim) * kHidden * 2);
                    } else if (tail == "self_attn.linear_gate.weight") {
                        uint64_t sub = uint64_t(kQLoraRank + kKvLoraRank + kQkRopeDim) * kHidden * 2;
                        ok = write_row_sharded(out_fds, layouts, p + "attn.qkvl_w", sub,
                                               reinterpret_cast<const uint8_t*>(as_bf16()), H * kVHeadDim, kHidden * 2);
                    } else if (tail == "self_attn.q_a_layernorm.weight") {
                        ok = write_all_ranks(out_fds, layouts, p + "attn.q_a_norm", 0, as_bf16(), kQLoraRank * 2);
                    } else if (tail == "self_attn.q_b_proj.weight") {
                        ok = write_row_sharded(out_fds, layouts, p + "attn.q_b_w", 0,
                                               reinterpret_cast<const uint8_t*>(as_bf16()), H * kQkHeadDim, kQLoraRank * 2);
                    } else if (tail == "self_attn.kv_a_layernorm.weight") {
                        ok = write_all_ranks(out_fds, layouts, p + "attn.kv_a_norm", 0, as_bf16(), kKvLoraRank * 2);
                    } else if (tail == "self_attn.kv_b_proj.weight") {
                        ok = write_kv_b_split(out_fds, layouts, p + "attn.w_uk", p + "attn.w_uv", as_bf16(), H);
                    } else if (tail == "self_attn.learnable_sink_param") {
                        ok = write_row_sharded(out_fds, layouts, p + "attn.sinks", 0,
                                               reinterpret_cast<const uint8_t*>(as_bf16()), H, 2);
                    } else if (tail == "self_attn.o_proj.weight") {
                        ok = write_col_sharded(out_fds, layouts, p + "attn.o_proj_w", 0,
                                               reinterpret_cast<const uint8_t*>(as_bf16()), kHidden, H * kVHeadDim * 2);
                    } else if (tail == "self_attn.post_proj_norm.weight") {
                        ok = write_all_ranks(out_fds, layouts, p + "attn.post_proj_norm", 0, as_bf16(), kHidden * 2);
                    }
                    // Compressed Indexer
                    else if (tail == "self_attn.compressed_indexer.query_projection.weight")
                        ok = write_all_ranks(out_fds, layouts, p + "idx.q_proj", 0, as_bf16(), size_t(kIdxNumHeads * kIdxHeadDim) * kQLoraRank * 2);
                    else if (tail == "self_attn.compressed_indexer.head_weight_projection.weight")
                        ok = write_all_ranks(out_fds, layouts, p + "idx.head_w_proj", 0, as_bf16(), size_t(kIdxNumHeads) * kHidden * 2);
                    else if (tail == "self_attn.compressed_indexer.token_key_projection.weight")
                        ok = write_all_ranks(out_fds, layouts, p + "idx.tok_k_proj", 0, as_bf16(), size_t(kIdxHeadDim) * kHidden * 2);
                    else if (tail == "self_attn.compressed_indexer.token_key_norm.weight")
                        ok = write_all_ranks(out_fds, layouts, p + "idx.tok_k_norm", 0, as_bf16(), kIdxHeadDim * 2);
                    else if (tail == "self_attn.compressed_indexer.key_value_projection.weight")
                        ok = write_all_ranks(out_fds, layouts, p + "idx.key_val_w", 0, as_f32(), kIdxHeadDim * kIdxHeadDim * 4);
                    else if (tail == "self_attn.compressed_indexer.key_gate_projection.weight")
                        ok = write_all_ranks(out_fds, layouts, p + "idx.key_gate_w", 0, as_f32(), kIdxHeadDim * kIdxHeadDim * 4);
                    else if (tail == "self_attn.compressed_indexer.key_norm.weight")
                        ok = write_all_ranks(out_fds, layouts, p + "idx.key_norm_w", 0, as_f32(), kIdxHeadDim * 4);
                    else if (tail == "self_attn.compressed_indexer.intra_group_ape")
                        ok = write_all_ranks(out_fds, layouts, p + "idx.intra_ape", 0, as_f32(), kIdxCompressRatio * kIdxHeadDim * 4);
                    // Engram small weights
                    else if (tail.rfind("engram_layer.", 0) == 0) {
                        std::string eg = tail.substr(13);
                        if (eg == "lookup_table" && layer == kEngramLayerIds[0]) {
                            size_t n_in = ti.nbytes / 4;
                            const int32_t* src_i = reinterpret_cast<const int32_t*>(raw_buf.data());
                            int32_t pad_val = (kEngramPadId < static_cast<int>(n_in)) ? src_i[kEngramPadId] : 0;
                            std::vector<int32_t> padded(kVocab, pad_val);
                            std::memcpy(padded.data(), src_i, std::min<size_t>(n_in, kVocab) * 4);
                            ok = write_all_ranks(out_fds, layouts, "engram.lookup_table", 0, padded.data(), kVocab * 4);
                        } else if (eg.rfind("lookup_per_head_norms.", 0) == 0) {
                            int h = std::atoi(eg.c_str() + 22);
                            ok = write_all_ranks(out_fds, layouts, p + "eng.head_norms", uint64_t(h) * kEngramHeadDim * 2, as_bf16(), kEngramHeadDim * 2);
                        } else if (eg == "value_proj.weight") {
                            ok = write_all_ranks(out_fds, layouts, p + "eng.val_w", 0, as_bf16(), size_t(kHidden) * kEngramDim * 2);
                        } else if (eg == "value_proj.bias") {
                            ok = write_all_ranks(out_fds, layouts, p + "eng.val_b", 0, as_bf16(), kHidden * 2);
                        } else if (eg.rfind("key_projs.", 0) == 0) {
                            int c = std::atoi(eg.c_str() + 10);
                            if (eg.find(".weight") != std::string::npos)
                                ok = write_all_ranks(out_fds, layouts, p + "eng.key_w", uint64_t(c) * kHidden * kEngramDim * 2, as_bf16(), size_t(kHidden) * kEngramDim * 2);
                            else
                                ok = write_all_ranks(out_fds, layouts, p + "eng.key_b", uint64_t(c) * kHidden * 2, as_bf16(), kHidden * 2);
                        } else if (eg.rfind("norm_key.", 0) == 0) {
                            int c = std::atoi(eg.c_str() + 9);
                            ok = write_all_ranks(out_fds, layouts, p + "eng.norm_key", uint64_t(c) * kHidden * 2, as_bf16(), kHidden * 2);
                        } else if (eg.rfind("norm_query.", 0) == 0) {
                            int c = std::atoi(eg.c_str() + 11);
                            ok = write_all_ranks(out_fds, layouts, p + "eng.norm_query", uint64_t(c) * kHidden * 2, as_bf16(), kHidden * 2);
                        } else if (eg == "unified_pre_gamma") {
                            ok = write_all_ranks(out_fds, layouts, p + "eng.pre_gamma", 0, as_bf16(), kHidden * 2);
                        } else if (eg.rfind("unified_per_hc_scales.", 0) == 0) {
                            int c = std::atoi(eg.c_str() + 22);
                            ok = write_all_ranks(out_fds, layouts, p + "eng.per_hc_scales", uint64_t(c) * kHidden * 2, as_bf16(), kHidden * 2);
                        }
                    }
                    // Dense L0 MLP
                    else if (layer == 0 && tail == "mlp.gate_proj.weight") {
                        ok = write_row_sharded(out_fds, layouts, p + "dense.gu_w", 0,
                                               reinterpret_cast<const uint8_t*>(as_bf16()), kDenseInter, kHidden * 2);
                    } else if (layer == 0 && tail == "mlp.up_proj.weight") {
                        uint64_t sub = uint64_t(kDenseInter / tp) * kHidden * 2;
                        ok = write_row_sharded(out_fds, layouts, p + "dense.gu_w", sub,
                                               reinterpret_cast<const uint8_t*>(as_bf16()), kDenseInter, kHidden * 2);
                    } else if (layer == 0 && tail == "mlp.down_proj.weight") {
                        ok = write_col_sharded(out_fds, layouts, p + "dense.dn_w", 0,
                                               reinterpret_cast<const uint8_t*>(as_bf16()), kHidden, kDenseInter * 2);
                    } else if (layer == 0 && tail == "mlp.post_fc2_norm.weight") {
                        ok = write_all_ranks(out_fds, layouts, p + "dense.post_fc2_norm", 0, as_bf16(), kHidden * 2);
                    }
                    // MoE non-expert weights
                    else if (tail == "mlp.gate.weight")
                        ok = write_all_ranks(out_fds, layouts, p + "moe.router_w", 0, as_bf16(), size_t(kNumRoutedExperts) * kHidden * 2);
                    else if (tail == "mlp.gate.e_score_correction_bias")
                        ok = write_all_ranks(out_fds, layouts, p + "moe.router_bias", 0, as_f32(), kNumRoutedExperts * 4);
                    else if (tail == "mlp.routed_expert_down_proj.weight")
                        ok = write_all_ranks(out_fds, layouts, p + "moe.lat_dn_w", 0, as_bf16(), size_t(kLatentDim) * kHidden * 2);
                    else if (tail == "mlp.routed_expert_up_proj.weight")
                        ok = write_all_ranks(out_fds, layouts, p + "moe.lat_up_w", 0, as_bf16(), size_t(kHidden) * kLatentDim * 2);
                    else if (tail == "mlp.shared_experts.gate_proj.weight")
                        ok = write_row_sharded(out_fds, layouts, p + "moe.sh_gu_w", 0,
                                               reinterpret_cast<const uint8_t*>(as_bf16()), kMoeInter, kHidden * 2);
                    else if (tail == "mlp.shared_experts.up_proj.weight") {
                        uint64_t sub = uint64_t(kMoeInter / tp) * kHidden * 2;
                        ok = write_row_sharded(out_fds, layouts, p + "moe.sh_gu_w", sub,
                                               reinterpret_cast<const uint8_t*>(as_bf16()), kMoeInter, kHidden * 2);
                    } else if (tail == "mlp.shared_experts.down_proj.weight")
                        ok = write_col_sharded(out_fds, layouts, p + "moe.sh_dn_w", 0,
                                               reinterpret_cast<const uint8_t*>(as_bf16()), kHidden, kMoeInter * 2);
                    else if (tail == "mlp.combine_output_norm.weight")
                        ok = write_all_ranks(out_fds, layouts, p + "moe.combine_norm", 0, as_bf16(), kHidden * 2);
                }
                // 3. DFly2.1 layers
                else if (has_dfly2 && name.rfind("model.dfly_layers.", 0) == 0) {
                    std::string tail = name.substr(18);
                    if (tail == "mtp_fusion.enorm.weight")        ok = write_all_ranks(out_fds, layouts, "dfly.enorm", 0, as_bf16(), kHidden * 2);
                    else if (tail == "mtp_fusion.hnorm.weight")   ok = write_all_ranks(out_fds, layouts, "dfly.hnorm", 0, as_bf16(), kHidden * 2);
                    else if (tail == "mtp_fusion.eh_proj.weight") ok = write_all_ranks(out_fds, layouts, "dfly.eh_proj", 0, as_bf16(), size_t(kHidden) * 2 * kHidden * 2);
                    else if (tail == "mtp_fusion.gate")           ok = write_all_ranks(out_fds, layouts, "dfly.gate", 0, as_bf16(), kHidden * 2);
                    else if (tail == "mtp_fusion.gate1")          ok = write_all_ranks(out_fds, layouts, "dfly.gate1", 0, as_bf16(), kHidden * 2);
                    else if (tail == "mtp_fusion.gate2")          ok = write_all_ranks(out_fds, layouts, "dfly.gate2", 0, as_bf16(), kHidden * 2);
                    else if (tail == "final_norm.weight")         ok = write_all_ranks(out_fds, layouts, "dfly.final_norm", 0, as_bf16(), kHidden * 2);
                    else if (tail == "logit_correction.hidden_norm.weight") ok = write_all_ranks(out_fds, layouts, "dfly.lc.hidden_norm", 0, as_bf16(), kHidden * 2);
                    else if (tail == "logit_correction.embed_norm.weight")  ok = write_all_ranks(out_fds, layouts, "dfly.lc.embed_norm", 0, as_bf16(), kHidden * 2);
                    else if (tail == "logit_correction.gate_proj.weight")   ok = write_all_ranks(out_fds, layouts, "dfly.lc.gu_w", 0, as_bf16(), size_t(kDflyLcInter) * 2 * kHidden * 2);
                    else if (tail == "logit_correction.up_proj.weight") {
                        uint64_t sub = uint64_t(kDflyLcInter) * 2 * kHidden * 2;
                        ok = write_all_ranks(out_fds, layouts, "dfly.lc.gu_w", sub, as_bf16(), size_t(kDflyLcInter) * 2 * kHidden * 2);
                    } else if (tail == "logit_correction.down_proj.weight") ok = write_all_ranks(out_fds, layouts, "dfly.lc.dn_w", 0, as_bf16(), size_t(kDflyLcRank) * kDflyLcInter * 2);
                    else if (tail == "logit_correction.out_proj.weight") {
                        ok = write_row_sharded(out_fds, layouts, "dfly.lc.out_w", 0,
                                               reinterpret_cast<const uint8_t*>(as_bf16()), kVocab, kDflyLcRank * 2);
                    } else if (tail == "logit_correction.slot_scale")       ok = write_all_ranks(out_fds, layouts, "dfly.lc.slot_scale", 0, as_bf16(), kDflyMaxDraft * 2);
                    else if (tail == "confidence_head.proj.weight")         ok = write_all_ranks(out_fds, layouts, "dfly.conf.w", 0, as_bf16(), (kHidden + kDflyLcRank) * 2);
                    else if (tail == "confidence_head.proj.bias")           ok = write_all_ranks(out_fds, layouts, "dfly.conf.b", 0, as_bf16(), 2);
                    else if (tail[0] >= '0' && tail[0] <= '9') {
                        size_t d1 = tail.find('.');
                        int dl = std::atoi(tail.substr(0, d1).c_str());
                        std::string dt = tail.substr(d1 + 1);
                        std::string p = "dfly.L" + std::to_string(dl) + ".";
                        if (dt == "input_layernorm.weight")          ok = write_all_ranks(out_fds, layouts, p + "input_norm", 0, as_bf16(), kHidden * 2);
                        else if (dt == "post_attention_layernorm.weight") ok = write_all_ranks(out_fds, layouts, p + "post_attn_norm", 0, as_bf16(), kHidden * 2);
                        else if (dt == "self_attn.q_a_proj.weight")  ok = write_all_ranks(out_fds, layouts, p + "qkvl_w", 0, as_bf16(), size_t(kQLoraRank) * kHidden * 2);
                        else if (dt == "self_attn.kv_a_proj_with_mqa.weight") {
                            uint64_t sub = uint64_t(kQLoraRank) * kHidden * 2;
                            ok = write_all_ranks(out_fds, layouts, p + "qkvl_w", sub, as_bf16(), size_t(kKvLoraRank + kQkRopeDim) * kHidden * 2);
                        } else if (dt == "self_attn.linear_gate.weight") {
                            uint64_t sub = uint64_t(kQLoraRank + kKvLoraRank + kQkRopeDim) * kHidden * 2;
                            ok = write_row_sharded(out_fds, layouts, p + "qkvl_w", sub,
                                                   reinterpret_cast<const uint8_t*>(as_bf16()), kDflyHeads * kVHeadDim, kHidden * 2);
                        } else if (dt == "self_attn.q_a_layernorm.weight") ok = write_all_ranks(out_fds, layouts, p + "q_a_norm", 0, as_bf16(), kQLoraRank * 2);
                        else if (dt == "self_attn.q_b_proj.weight")
                            ok = write_row_sharded(out_fds, layouts, p + "q_b_w", 0,
                                                   reinterpret_cast<const uint8_t*>(as_bf16()), kDflyHeads * kQkHeadDim, kQLoraRank * 2);
                        else if (dt == "self_attn.kv_a_layernorm.weight") ok = write_all_ranks(out_fds, layouts, p + "kv_a_norm", 0, as_bf16(), kKvLoraRank * 2);
                        else if (dt == "self_attn.kv_b_proj.weight")
                            ok = write_kv_b_split(out_fds, layouts, p + "w_uk", p + "w_uv", as_bf16(), kDflyHeads);
                        else if (dt == "self_attn.learnable_sink_param")
                            ok = write_row_sharded(out_fds, layouts, p + "sinks", 0,
                                                   reinterpret_cast<const uint8_t*>(as_bf16()), kDflyHeads, 2);
                        else if (dt == "self_attn.o_proj.weight")
                            ok = write_col_sharded(out_fds, layouts, p + "o_proj_w", 0,
                                                   reinterpret_cast<const uint8_t*>(as_bf16()), kHidden, kDflyHeads * kVHeadDim * 2);
                        else if (dt == "self_attn.post_proj_norm.weight") ok = write_all_ranks(out_fds, layouts, p + "post_proj_norm", 0, as_bf16(), kHidden * 2);
                        else if (dt == "mlp.gate_proj.weight")
                            ok = write_row_sharded(out_fds, layouts, p + "mlp_gu_w", 0,
                                                   reinterpret_cast<const uint8_t*>(as_bf16()), kDflyInter, kHidden * 2);
                        else if (dt == "mlp.up_proj.weight") {
                            uint64_t sub = uint64_t(kDflyInter / tp) * kHidden * 2;
                            ok = write_row_sharded(out_fds, layouts, p + "mlp_gu_w", sub,
                                                   reinterpret_cast<const uint8_t*>(as_bf16()), kDflyInter, kHidden * 2);
                        } else if (dt == "mlp.down_proj.weight")
                            ok = write_col_sharded(out_fds, layouts, p + "mlp_dn_w", 0,
                                                   reinterpret_cast<const uint8_t*>(as_bf16()), kHidden, kDflyInter * 2);
                    }
                }

                if (!ok) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    std::fprintf(stderr, "[hy41_pack] ERROR: failed packing tensor %s\n", name.c_str());
                    failed.store(true);
                    ::close(fd);
                    return;
                }
                tensors_packed.fetch_add(1);
            }
            ::close(fd);
            size_t d = done_shards.fetch_add(1) + 1;
            if (d % 16 == 0 || d == shards.size()) {
                double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::fprintf(stderr, "[hy41_pack] Progress: %zu / %zu shards (%.1fs, %llu tensors)\n",
                             d, shards.size(), dt, static_cast<unsigned long long>(tensors_packed.load()));
            }
        }
    };

    std::vector<std::thread> pool;
    for (int t = 0; t < std::max(1, threads); ++t) pool.emplace_back(worker);
    for (auto& th : pool) th.join();
    for (int r = 0; r < tp; ++r) {
        if (!failed.load() && !pwrite_exact(out_fds[r], &headers[r], sizeof(PackHeader), 0)) {
            std::fprintf(stderr, "[hy41_pack] ERROR: header write failed for rank %d\n", r);
            failed.store(true);
        }
        ::close(out_fds[r]);
    }

    if (failed.load()) {
        std::fprintf(stderr, "[hy41_pack] FAILED!\n");
        return 1;
    }

    // Copy tokenizer.json & config.json to out_dir for self-contained serving.
    for (const char* fname : {"tokenizer.json", "config.json", "chat_template.jinja", "tokenizer_config.json"}) {
        const std::string dst = out_dir + "/" + fname;
        std::string src = std::strcmp(fname, "tokenizer.json") == 0 ? std::move(tokenizer) : read_whole_file(model_dir + "/" + fname);
        if (src.empty()) {
            if (std::strcmp(fname, "tokenizer.json") == 0)
                std::fprintf(stderr, "[hy41_pack] WARNING: no tokenizer.json in %s: hy41_serve will need --tokenizer\n", model_dir.c_str());
            continue;
        }
        int fd = ::open(dst.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
        const bool ok = fd >= 0 && pwrite_exact(fd, src.data(), src.size(), 0);
        const int why = errno;
        if (fd >= 0) ::close(fd);
        if (!ok) {
            std::fprintf(stderr, "[hy41_pack] ERROR: cannot write %s: %s\n", dst.c_str(), std::strerror(why));
            return 1;
        }
    }

    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[hy41_pack] SUCCESS! Packed TP=%d (%llu tensors) in %.1fs -> %s\n",
                 tp, static_cast<unsigned long long>(tensors_packed.load()), elapsed, out_dir.c_str());
    return 0;
}
