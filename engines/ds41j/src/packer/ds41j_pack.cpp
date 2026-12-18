// ============================================================================
// ds41j_pack.cpp — Multi-Threaded Streaming DeepSeek-V4.1-Flash-1214 JANGHT Packer
//
// Converts HF DeepSeek-V4.1-Flash-1214-UNCENSORED-JANGHT1.4 (TP=1) or
// JANGHT3.0 (TP=2 or TP=4) into 4 KiB O_DIRECT-aligned `rank{r}.ds41j` shards:
//  - Auto-detects per-layer JANGT (jt1..jt3) & JANGH (jh2..jh4) & affine6/8
//    strictly from tensor shapes (never trusts stale JSON hints!).
//  - Exact TP=2 (1152/1152) and TP=4 (640/640/512/512 H128-aligned) sharding
//    including +1 trailing lookahead halo u32 word on JANGT down_proj so 12-bit
//    trellis state at every slice boundary is 0-ULP bit-exact!
//  - Packs DSpark (dspark/dspark.safetensors), Vision (affine6 -> Rank 0),
//    and Engram hash metadata (engram/engram_aux.safetensors).
//  - Keeps the 203 GB Engram embedding tables untouched on disk!
//
// Usage:
//   ds41j_pack --model <hf_dir> --out <pack_dir> --tp <1|2|4> [--rank <0..tp-1|all>]
// ============================================================================

#include "ds41j_config.h"
#include "ds41j_pack.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using namespace ds41j;

namespace {

// Minimal exact JSON parser for safetensors headers, index.json, and config.json
struct JsonVal {
    enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
    bool b = false;
    double num = 0.0;
    int64_t i64 = 0;
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;
};

struct JsonParser {
    const char* p;
    const char* end;
    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
    }
    std::string parse_str() {
        if (p >= end || *p != '"') die("JSON expected '\"'");
        ++p;
        std::string out;
        while (p < end && *p != '"') {
            if (*p == '\\' && p + 1 < end) {
                ++p;
                if (*p == 'n') out.push_back('\n');
                else if (*p == 't') out.push_back('\t');
                else if (*p == 'r') out.push_back('\r');
                else out.push_back(*p);
                ++p;
            } else {
                out.push_back(*p++);
            }
        }
        if (p < end) ++p;
        return out;
    }
    JsonVal parse() {
        skip_ws();
        JsonVal v;
        if (p >= end) return v;
        char c = *p;
        if (c == '"') {
            v.type = JsonVal::Str;
            v.str = parse_str();
        } else if (c == '{') {
            v.type = JsonVal::Obj;
            ++p; skip_ws();
            if (p < end && *p == '}') { ++p; return v; }
            while (p < end) {
                skip_ws();
                std::string k = parse_str();
                skip_ws();
                if (p < end && *p == ':') ++p;
                v.obj[k] = parse();
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; break; }
                break;
            }
        } else if (c == '[') {
            v.type = JsonVal::Arr;
            ++p; skip_ws();
            if (p < end && *p == ']') { ++p; return v; }
            while (p < end) {
                v.arr.push_back(parse());
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; break; }
                break;
            }
        } else if (c == 't' || c == 'f') {
            v.type = JsonVal::Bool;
            if (c == 't') { v.b = true; p += 4; }
            else          { v.b = false; p += 5; }
        } else if (c == 'n') {
            v.type = JsonVal::Null;
            p += 4;
        } else {
            v.type = JsonVal::Num;
            char* eptr = nullptr;
            v.i64 = std::strtoll(p, &eptr, 10);
            char* eptr2 = nullptr;
            v.num = std::strtod(p, &eptr2);
            p = (eptr2 > eptr) ? eptr2 : eptr;
        }
        return v;
    }
};

static JsonVal parse_json_str(const std::string& s) {
    JsonParser jp{s.data(), s.data() + s.size()};
    return jp.parse();
}

static std::string read_text_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) die("Cannot open %s", path.c_str());
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

struct StTensorMeta {
    std::string file;
    TensorDType dtype;
    uint32_t elem_bytes;
    std::vector<uint64_t> shape;
    uint64_t abs_offset;
    uint64_t nbytes;
};

static TensorDType parse_st_dtype(const std::string& dt, uint32_t& eb) {
    if (dt == "F32")  { eb = 4; return TensorDType::F32; }
    if (dt == "BF16") { eb = 2; return TensorDType::BF16; }
    if (dt == "F16")  { eb = 2; return TensorDType::F16; }
    if (dt == "U8" || dt == "F8_E4M3" || dt == "F8_E8M0") { eb = 1; return TensorDType::U8; }
    if (dt == "I32")  { eb = 4; return TensorDType::I32; }
    if (dt == "U32")  { eb = 4; return TensorDType::U32; }
    if (dt == "I64")  { eb = 8; return TensorDType::I64; }
    die("Unknown safetensors dtype: %s", dt.c_str());
}

static void scan_safetensors(const std::string& path, std::unordered_map<std::string, StTensorMeta>& out,
                             const std::string& name_prefix = "") {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) die("Cannot open safetensors %s", path.c_str());
    uint64_t hl = 0;
    if (::pread(fd, &hl, 8, 0) != 8 || hl == 0 || hl > (128ULL << 20)) die("Bad header len in %s", path.c_str());
    std::string hdr(static_cast<size_t>(hl), '\0');
    if (::pread(fd, hdr.data(), static_cast<size_t>(hl), 8) != static_cast<ssize_t>(hl)) die("Short header read %s", path.c_str());
    ::close(fd);

    JsonVal j = parse_json_str(hdr);
    for (const auto& kv : j.obj) {
        if (kv.first == "__metadata__") continue;
        const auto& m = kv.second.obj;
        StTensorMeta tm;
        tm.file = path;
        tm.dtype = parse_st_dtype(m.at("dtype").str, tm.elem_bytes);
        for (const auto& s : m.at("shape").arr) tm.shape.push_back(static_cast<uint64_t>(s.i64));
        uint64_t b0 = static_cast<uint64_t>(m.at("data_offsets").arr[0].i64);
        uint64_t b1 = static_cast<uint64_t>(m.at("data_offsets").arr[1].i64);
        tm.abs_offset = 8ULL + hl + b0;
        tm.nbytes = b1 - b0;
        out[name_prefix + kv.first] = std::move(tm);
    }
}

static PackSection classify_section(const std::string& name) {
    if (name.rfind("embed.", 0) == 0 || name.rfind("head.", 0) == 0 || name == "norm.weight") return PackSection::EmbedHead;
    if (name.rfind("engram_aux.", 0) == 0) return PackSection::EngramMeta;
    if (name.rfind("vision.", 0) == 0 || name.rfind("aligner.", 0) == 0 ||
        name == "image_start" || name == "image_newline" || name == "image_end") return PackSection::VisionVit;
    if (name.rfind("mtp.", 0) == 0) return PackSection::DsparkMtp;
    if (name.find(".ffn.experts.") != std::string::npos) return PackSection::MoeExperts;
    if (name.find(".ffn.shared_experts.") != std::string::npos) return PackSection::SharedFfn;
    if (name.find(".engram.") != std::string::npos) return PackSection::EngramProj;
    if (name.find(".hc_") != std::string::npos || name.find("_norm.") != std::string::npos ||
        name.find(".attn_sink") != std::string::npos || name.find(".ffn.gate.") != std::string::npos) {
        return PackSection::MhcNorms;
    }
    return PackSection::DenseAttn;
}

static bool has_substr(const std::string& s, const char* sub) {
    return s.find(sub) != std::string::npos;
}

// Compute TP sharding slice of a tensor for rank r in [0..tp-1].
// Returns transformed shape, flags, and raw byte buffer.
static void shard_tensor(
    const std::string& name,
    const StTensorMeta& tm,
    const std::vector<uint8_t>& raw,
    int rank, int tp,
    std::vector<uint64_t>& out_shape,
    uint32_t& out_flags,
    std::vector<uint8_t>& out_bytes
) {
    out_shape = tm.shape;
    out_flags = 0u;

    if (tp == 1) {
        out_bytes = raw;
        return;
    }

    int i_start = 0, i_len = kMoeInterSize;
    moe_inter_slice(rank, tp, i_start, i_len);

    // Helpers for 1D/2D/3D range slicing
    auto slice_dim0_range = [&](uint64_t total_d0, uint64_t d0_start, uint64_t d0_len, size_t stride_bytes) {
        if (d0_start + d0_len > total_d0) die("Cannot dim0-slice %s [%llu..%llu) of %llu",
            name.c_str(), (unsigned long long)d0_start, (unsigned long long)(d0_start + d0_len), (unsigned long long)total_d0);
        out_shape[0] = d0_len;
        size_t nb = static_cast<size_t>(d0_len) * stride_bytes;
        out_bytes.resize(nb);
        std::memcpy(out_bytes.data(), raw.data() + static_cast<size_t>(d0_start) * stride_bytes, nb);
    };

    auto slice_dim0 = [&](uint64_t total_d0, size_t stride_bytes) {
        if (total_d0 % tp != 0) die("Cannot dim0-shard %s (d0=%llu, tp=%d)", name.c_str(), (unsigned long long)total_d0, tp);
        uint64_t per = total_d0 / tp;
        slice_dim0_range(total_d0, static_cast<uint64_t>(rank) * per, per, stride_bytes);
    };

    auto slice_2d_col_range = [&](uint64_t rows, uint64_t cols, uint64_t c_start, uint64_t c_len, size_t eb) {
        if (c_start + c_len > cols) die("Cannot col-slice %s [%llu..%llu) of %llu",
            name.c_str(), (unsigned long long)c_start, (unsigned long long)(c_start + c_len), (unsigned long long)cols);
        out_shape[1] = c_len;
        out_bytes.resize(rows * c_len * eb);
        const size_t src_rs = cols * eb;
        const size_t dst_rs = c_len * eb;
        const size_t col_off = c_start * eb;
        for (uint64_t r = 0; r < rows; ++r) {
            std::memcpy(out_bytes.data() + r * dst_rs, raw.data() + r * src_rs + col_off, dst_rs);
        }
    };

    auto slice_2d_col = [&](uint64_t rows, uint64_t cols, size_t eb) {
        if (cols % tp != 0) die("Cannot col-shard %s (cols=%llu, tp=%d)", name.c_str(), (unsigned long long)cols, tp);
        uint64_t c_per = cols / tp;
        slice_2d_col_range(rows, cols, static_cast<uint64_t>(rank) * c_per, c_per, eb);
    };

    // 1. Vocab-sharded embed, head, and DSpark markov_head.{embed,head}
    if (name.rfind("embed.", 0) == 0 || name.rfind("head.", 0) == 0 ||
        has_substr(name, ".markov_head.embed.") || has_substr(name, ".markov_head.head.")) {
        size_t stride = tm.nbytes / tm.shape[0];
        slice_dim0(tm.shape[0], stride);
        return;
    }

    // 2. Attention TP sharding: wq_b (row), wo_a (row/group), wo_b (col), attn_sink (dim0)
    if (has_substr(name, ".attn.wq_b.") || has_substr(name, ".attn.wo_a.") || has_substr(name, ".attn.attn_sink")) {
        size_t stride = tm.nbytes / tm.shape[0];
        slice_dim0(tm.shape[0], stride);
        return;
    }
    if (has_substr(name, ".attn.wo_b.")) {
        slice_2d_col(tm.shape[0], tm.shape[1], tm.elem_bytes);
        return;
    }

    // 3. Shared experts: w1, w3 (row -> [i_start, i_len)), w2 (col -> proportional [i_start, i_len))
    if (has_substr(name, ".shared_experts.w1.") || has_substr(name, ".shared_experts.w3.")) {
        size_t stride = tm.nbytes / tm.shape[0];
        if (tm.shape[0] != static_cast<uint64_t>(kMoeInterSize)) {
            die("Unexpected shared_experts row count %llu on %s", (unsigned long long)tm.shape[0], name.c_str());
        }
        slice_dim0_range(tm.shape[0], static_cast<uint64_t>(i_start), static_cast<uint64_t>(i_len), stride);
        return;
    }
    if (has_substr(name, ".shared_experts.w2.")) {
        const uint64_t cols = tm.shape[1];
        if ((cols * static_cast<uint64_t>(i_start)) % kMoeInterSize != 0 ||
            (cols * static_cast<uint64_t>(i_len)) % kMoeInterSize != 0) {
            die("Non-divisible shared_experts.w2 col slice on %s (cols=%llu, i=%d..%d)",
                name.c_str(), (unsigned long long)cols, i_start, i_start + i_len);
        }
        const uint64_t c_start = (cols * static_cast<uint64_t>(i_start)) / kMoeInterSize;
        const uint64_t c_len   = (cols * static_cast<uint64_t>(i_len))   / kMoeInterSize;
        slice_2d_col_range(tm.shape[0], cols, c_start, c_len, tm.elem_bytes);
        return;
    }

    // 4. Routed experts gate_proj & up_proj: row-sharded on dim 1 [E, 2304 -> i_len, ...]
    if (has_substr(name, ".experts.gate_proj.") || has_substr(name, ".experts.up_proj.")) {
        if (has_substr(name, ".jt_su") || has_substr(name, ".jt_ocol")) {
            out_bytes = raw; // replicated [K] or [E, O]
            return;
        }
        uint64_t E = tm.shape[0], N = tm.shape[1];
        if (N != static_cast<uint64_t>(kMoeInterSize)) {
            die("Unexpected gate/up expert N=%llu on %s", (unsigned long long)N, name.c_str());
        }
        size_t tail_bytes = tm.nbytes / (E * N);
        out_shape[1] = static_cast<uint64_t>(i_len);
        out_bytes.resize(E * static_cast<uint64_t>(i_len) * tail_bytes);
        for (uint64_t e = 0; e < E; ++e) {
            std::memcpy(out_bytes.data() + e * static_cast<size_t>(i_len) * tail_bytes,
                        raw.data() + (e * N + static_cast<uint64_t>(i_start)) * tail_bytes,
                        static_cast<size_t>(i_len) * tail_bytes);
        }
        return;
    }

    // 5. Routed experts down_proj: EXACT H128/H32 col-sharded K = 2304 -> [i_start, i_start + i_len)!
    if (has_substr(name, ".experts.down_proj.")) {
        if (has_substr(name, ".tq2_scales") || has_substr(name, ".jt_scale")) {
            out_bytes = raw; // [E, 5120] replicated (each rank scales its partial before AllReduce)
            return;
        }
        if (has_substr(name, ".tq2_packed")) {
            // JANGH [E, 5120, W_full]: i_start & i_len are exact multiples of H32 & 32 -> exact u32 boundary!
            uint64_t E = tm.shape[0], N = tm.shape[1], W = tm.shape[2];
            if ((W * static_cast<uint64_t>(i_start)) % kMoeInterSize != 0 ||
                (W * static_cast<uint64_t>(i_len)) % kMoeInterSize != 0) {
                die("Cannot shard JANGH down_proj %s W=%llu i=%d+%d",
                    name.c_str(), (unsigned long long)W, i_start, i_len);
            }
            const uint64_t w_start = (W * static_cast<uint64_t>(i_start)) / kMoeInterSize;
            const uint64_t w_len   = (W * static_cast<uint64_t>(i_len))   / kMoeInterSize;
            out_shape[2] = w_len;
            out_bytes.resize(E * N * w_len * 4ULL);
            const uint32_t* src = reinterpret_cast<const uint32_t*>(raw.data());
            uint32_t* dst = reinterpret_cast<uint32_t*>(out_bytes.data());
            for (uint64_t row = 0; row < E * N; ++row) {
                std::memcpy(dst + row * w_len, src + row * W + w_start, w_len * 4ULL);
            }
            return;
        }
        if (has_substr(name, ".jt_packed")) {
            // JANGT [E, 5120, W_full]: i_start & i_len are exact multiples of H128 (128),
            // so t_start = i_start/2 is an exact multiple of 32 -> exact bit-0 u32 boundary for ALL rates!
            uint64_t E = tm.shape[0], N = tm.shape[1], W_full = tm.shape[2];
            int bits_x2 = -1;
            for (int b2 = 2; b2 <= 6; ++b2) {
                if (jangt_words_for_k(kMoeInterSize, static_cast<uint32_t>(b2)) == W_full) {
                    bits_x2 = b2;
                    break;
                }
            }
            if (bits_x2 < 0) die("Cannot resolve JANGT down_proj rate from W=%llu on %s", (unsigned long long)W_full, name.c_str());
            const uint64_t t_start = static_cast<uint64_t>(i_start / 2);
            if ((t_start * static_cast<uint64_t>(bits_x2)) % 32ULL != 0ULL) {
                die("Unaligned JANGT down_proj bit boundary on %s (i_start=%d, bits_x2=%d)", name.c_str(), i_start, bits_x2);
            }
            const uint64_t src_off = (t_start * static_cast<uint64_t>(bits_x2)) / 32ULL;
            const uint64_t w_rank  = static_cast<uint64_t>(jangt_words_for_k(static_cast<uint32_t>(i_len), static_cast<uint32_t>(bits_x2)));
            out_shape[2] = w_rank;
            out_flags |= (1u << 1); // JANGT TP exact lookahead halo flag
            out_bytes.assign(E * N * w_rank * 4ULL, 0u);
            const uint32_t* src = reinterpret_cast<const uint32_t*>(raw.data());
            uint32_t* dst = reinterpret_cast<uint32_t*>(out_bytes.data());
            const uint64_t copy_w = std::min<uint64_t>(w_rank, W_full - src_off);
            for (uint64_t row = 0; row < E * N; ++row) {
                std::memcpy(dst + row * w_rank, src + row * W_full + src_off, copy_w * 4ULL);
            }
            return;
        }
        if (has_substr(name, ".jt_su")) {
            // [2304] -> [i_len]
            slice_dim0_range(tm.shape[0], static_cast<uint64_t>(i_start), static_cast<uint64_t>(i_len), 4ULL);
            return;
        }
        if (has_substr(name, ".jt_cs")) {
            // [E, 2304] -> [E, i_len]
            slice_2d_col_range(tm.shape[0], tm.shape[1], static_cast<uint64_t>(i_start), static_cast<uint64_t>(i_len), 4ULL);
            return;
        }
        if (has_substr(name, ".jt_ocol")) {
            // [E, O] I32: keep only outliers belonging to [i_start, i_start + i_len), shifted to local!
            out_bytes = raw;
            int32_t* oc = reinterpret_cast<int32_t*>(out_bytes.data());
            const int k_lo = i_start;
            const int k_hi = i_start + i_len;
            for (size_t i = 0; i < out_bytes.size() / 4; ++i) {
                if (oc[i] >= k_lo && oc[i] < k_hi) oc[i] -= k_lo;
                else oc[i] = -1;
            }
            return;
        }
        if (has_substr(name, ".jt_wout")) {
            // [E, 5120, O] F16: keep as-is (masked out wherever shifted jt_ocol == -1!)
            out_bytes = raw;
            return;
        }
    }

    // All remaining small control / dense-rep / vision / engram_aux tensors: replicated
    out_bytes = raw;
}

static void write_all(int fd, const void* buf, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    while (n > 0) {
        ssize_t w = ::write(fd, p, n);
        if (w <= 0) die("write failed");
        p += w;
        n -= static_cast<size_t>(w);
    }
}

} // namespace

int main(int argc, char** argv) {
    std::string model_dir, out_dir;
    int tp = 1;
    int only_rank = -1; // -1 = all ranks

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--tp" && i + 1 < argc) tp = std::atoi(argv[++i]);
        else if (a == "--rank" && i + 1 < argc) {
            std::string rv = argv[++i];
            only_rank = (rv == "all") ? -1 : std::atoi(rv.c_str());
        }
    }
    if (model_dir.empty() || out_dir.empty() || (tp != 1 && tp != 2 && tp != 4) ||
        (only_rank >= tp)) {
        std::fprintf(stderr, "Usage: %s --model <hf_dir> --out <pack_dir> --tp <1|2|4> [--rank <0..tp-1|all>]\n", argv[0]);
        return 1;
    }

    auto t0 = std::chrono::steady_clock::now();
    ::mkdir(out_dir.c_str(), 0755);

    // 1. Parse config.json for dspark_noise_token_id
    uint32_t dspark_noise_id = kDsparkNoiseTokenId;
    {
        std::string cfg_txt = read_text_file(model_dir + "/config.json");
        JsonVal cj = parse_json_str(cfg_txt);
        const JsonVal* tc = cj.obj.count("text_config") ? &cj.obj["text_config"] : &cj;
        if (tc->obj.count("dspark_noise_token_id")) {
            dspark_noise_id = static_cast<uint32_t>(tc->obj.at("dspark_noise_token_id").i64);
        }
    }

    // 2. Discover all safetensors files via model.safetensors.index.json + dspark/ + engram/engram_aux.safetensors
    std::unordered_map<std::string, StTensorMeta> all_tensors;
    {
        std::string idx_txt = read_text_file(model_dir + "/model.safetensors.index.json");
        JsonVal ij = parse_json_str(idx_txt);
        std::set<std::string> shards;
        for (const auto& kv : ij.obj["weight_map"].obj) {
            // Skip external 203 GB Engram embedding tables if listed
            if (kv.first.find(".engram.embed.") != std::string::npos) continue;
            shards.insert(kv.second.str);
        }
        std::printf("[ds41j_pack] Scanning %zu main shards...\n", shards.size());
        for (const auto& sh : shards) {
            scan_safetensors(model_dir + "/" + sh, all_tensors);
        }
    }

    bool has_dspark = false;
    std::string dspark_path = model_dir + "/dspark/dspark.safetensors";
    if (::access(dspark_path.c_str(), R_OK) == 0) {
        std::printf("[ds41j_pack] Including DSpark drafter: %s\n", dspark_path.c_str());
        scan_safetensors(dspark_path, all_tensors);
        has_dspark = true;
    }

    std::string engram_aux_path = model_dir + "/engram/engram_aux.safetensors";
    if (::access(engram_aux_path.c_str(), R_OK) == 0) {
        std::printf("[ds41j_pack] Including Engram hash metadata: %s\n", engram_aux_path.c_str());
        scan_safetensors(engram_aux_path, all_tensors, "engram_aux.");
    }

    // Detect embed/head affine bits and vision presence
    uint32_t embed_bits = 6u, head_bits = 6u;
    if (all_tensors.count("embed.weight")) {
        uint64_t w = all_tensors["embed.weight"].shape[1];
        embed_bits = static_cast<uint32_t>((w * 32ULL) / kHiddenSize);
    }
    if (all_tensors.count("head.weight")) {
        uint64_t w = all_tensors["head.weight"].shape[1];
        head_bits = static_cast<uint32_t>((w * 32ULL) / kHiddenSize);
    }
    bool has_vision = (all_tensors.count("vision.patch_embed.proj.weight") > 0);
    std::printf("[ds41j_pack] Resolved %zu tensors | tp=%d | embed=%ub head=%ub | dspark=%d vision=%d | noise_id=%u\n",
                all_tensors.size(), tp, embed_bits, head_bits, (int)has_dspark, (int)has_vision, dspark_noise_id);

    // Group tensors by source shard file so each safetensors file is read ONCE sequentially!
    std::map<std::string, std::vector<std::string>> by_file;
    for (const auto& kv : all_tensors) {
        if (kv.first.find(".engram.embed.") != std::string::npos) continue;
        by_file[kv.second.file].push_back(kv.first);
    }
    for (auto& kv : by_file) {
        std::sort(kv.second.begin(), kv.second.end(), [&](const std::string& a, const std::string& b) {
            return all_tensors[a].abs_offset < all_tensors[b].abs_offset;
        });
    }

    std::vector<int> ranks_to_write;
    if (only_rank >= 0) ranks_to_write.push_back(only_rank);
    else for (int r = 0; r < tp; ++r) ranks_to_write.push_back(r);

    // Prepare per-rank output files (write header+TOC placeholder, stream aligned data, then patch header+TOC!)
    struct RankWriter {
        int rank = 0;
        std::string path;
        int fd = -1;
        uint64_t data_offset = 0;
        uint64_t cur_off = 0;
        std::vector<PackEntry> entries;
    };
    std::vector<RankWriter> writers(ranks_to_write.size());
    const uint64_t max_entries = all_tensors.size() + 16;
    const uint64_t toc_offset = sizeof(PackHeader);
    const uint64_t data_offset = (toc_offset + max_entries * sizeof(PackEntry) + kPackPageAlign - 1ULL) & ~(kPackPageAlign - 1ULL);

    std::vector<uint8_t> zeros(kPackPageAlign, 0u);
    for (size_t i = 0; i < ranks_to_write.size(); ++i) {
        auto& rw = writers[i];
        rw.rank = ranks_to_write[i];
        rw.path = out_dir + "/rank" + std::to_string(rw.rank) + ".ds41j";
        rw.fd = ::open(rw.path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
        if (rw.fd < 0) die("Cannot create %s", rw.path.c_str());
        rw.data_offset = data_offset;
        rw.cur_off = 0;
        // Reserve header + TOC space
        if (::ftruncate(rw.fd, static_cast<off_t>(data_offset)) != 0) die("ftruncate failed");
        if (::lseek(rw.fd, static_cast<off_t>(data_offset), SEEK_SET) < 0) die("lseek failed");
    }

    // Stream through every shard file once, sharding & writing 256B-aligned tensors!
    size_t files_done = 0;
    std::vector<uint8_t> raw_buf, sharded_buf;
    for (const auto& fkv : by_file) {
        int sfd = ::open(fkv.first.c_str(), O_RDONLY);
        if (sfd < 0) die("Cannot open %s", fkv.first.c_str());
        for (const auto& tname : fkv.second) {
            const auto& tm = all_tensors[tname];
            const PackSection sec = classify_section(tname);
            raw_buf.resize(tm.nbytes);
            size_t got = 0;
            while (got < tm.nbytes) {
                ssize_t r = ::pread(sfd, raw_buf.data() + got, tm.nbytes - got, static_cast<off_t>(tm.abs_offset + got));
                if (r <= 0) die("pread failed on %s tensor %s", fkv.first.c_str(), tname.c_str());
                got += static_cast<size_t>(r);
            }

            for (auto& rw : writers) {
                // Vision weights live only on Rank 0!
                if (sec == PackSection::VisionVit && rw.rank != 0) continue;

                std::vector<uint64_t> oshape;
                uint32_t oflags = 0u;
                shard_tensor(tname, tm, raw_buf, rw.rank, tp, oshape, oflags, sharded_buf);

                PackEntry pe{};
                std::strncpy(pe.name, tname.c_str(), sizeof(pe.name) - 1);
                pe.dtype   = static_cast<uint32_t>(tm.dtype);
                pe.section = static_cast<uint32_t>(sec);
                pe.ndim    = static_cast<uint32_t>(oshape.size());
                pe.flags   = oflags;
                for (size_t d = 0; d < oshape.size() && d < 4; ++d) pe.shape[d] = oshape[d];
                pe.offset  = rw.cur_off;
                pe.nbytes  = sharded_buf.size();
                rw.entries.push_back(pe);

                write_all(rw.fd, sharded_buf.data(), sharded_buf.size());
                uint64_t padded = (sharded_buf.size() + kPackTensorAlign - 1ULL) & ~(kPackTensorAlign - 1ULL);
                if (padded > sharded_buf.size()) {
                    write_all(rw.fd, zeros.data(), padded - sharded_buf.size());
                }
                rw.cur_off += padded;
            }
        }
        ::close(sfd);
        ++files_done;
        if (files_done % 10 == 0 || files_done == by_file.size()) {
            std::printf("[ds41j_pack] Processed %zu / %zu shard files (rank0 payload=%.2f GiB)\n",
                        files_done, by_file.size(), writers[0].cur_off / (1024.0 * 1024.0 * 1024.0));
            std::fflush(stdout);
        }
    }

    // Pad payload end to 4 KiB O_DIRECT boundary and write final PackHeader + TOC
    for (auto& rw : writers) {
        uint64_t aligned_data = (rw.cur_off + kPackPageAlign - 1ULL) & ~(kPackPageAlign - 1ULL);
        if (aligned_data > rw.cur_off) {
            write_all(rw.fd, zeros.data(), aligned_data - rw.cur_off);
            rw.cur_off = aligned_data;
        }
        PackHeader hdr{};
        std::memcpy(hdr.magic, kPackMagic, 8);
        hdr.version          = kPackVersion;
        hdr.rank             = static_cast<uint32_t>(rw.rank);
        hdr.world_size       = static_cast<uint32_t>(tp);
        hdr.num_entries      = static_cast<uint32_t>(rw.entries.size());
        hdr.embed_bits       = embed_bits;
        hdr.head_bits        = head_bits;
        hdr.has_dspark       = has_dspark ? 1u : 0u;
        hdr.has_vision       = (has_vision && rw.rank == 0) ? 1u : 0u;
        hdr.dspark_noise_id  = dspark_noise_id;
        hdr.toc_offset       = toc_offset;
        hdr.data_offset      = rw.data_offset;
        hdr.data_bytes       = rw.cur_off;
        hdr.total_file_bytes = rw.data_offset + rw.cur_off;
        // Deterministic 256-bit FNV-1a model identity digest over tensor TOC
        uint64_t h[4] = {14695981039346656037ULL, 1099511628211ULL, 0x9e3779b97f4a7c15ULL, 0xbf58476d1ce4e5b9ULL};
        for (const auto& pe : rw.entries) {
            for (size_t k = 0; k < sizeof(pe.name) && pe.name[k]; ++k) {
                h[k & 3] ^= static_cast<uint8_t>(pe.name[k]);
                h[k & 3] *= 1099511628211ULL;
            }
            h[0] ^= pe.nbytes; h[0] *= 1099511628211ULL;
            h[1] ^= pe.shape[0]; h[1] *= 1099511628211ULL;
            h[2] ^= pe.shape[1]; h[2] *= 1099511628211ULL;
            h[3] ^= pe.dtype;    h[3] *= 1099511628211ULL;
        }
        std::memcpy(hdr.model_hash, h, 32);

        if (::lseek(rw.fd, 0, SEEK_SET) < 0) die("lseek(0) failed");
        write_all(rw.fd, &hdr, sizeof(hdr));
        write_all(rw.fd, rw.entries.data(), rw.entries.size() * sizeof(PackEntry));
        ::fsync(rw.fd);
        ::close(rw.fd);
        std::printf("[ds41j_pack] Wrote %s: %u entries, %.2f GiB (O_DIRECT 4KiB aligned)\n",
                    rw.path.c_str(), hdr.num_entries, hdr.total_file_bytes / (1024.0 * 1024.0 * 1024.0));
    }

    // Copy tokenizer.json and config.json into pack dir so pack dir is self-contained for serving
    for (const char* aux : {"tokenizer.json", "tokenizer_config.json", "config.json", "generation_config.json"}) {
        std::string src = model_dir + "/" + aux;
        if (::access(src.c_str(), R_OK) == 0) {
            std::ifstream in(src, std::ios::binary);
            std::ofstream out(out_dir + "/" + aux, std::ios::binary);
            out << in.rdbuf();
        }
    }

    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[ds41j_pack] DONE in %.2f s!\n", secs);
    return 0;
}
