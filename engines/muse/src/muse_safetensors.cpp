#define MUSE_WITH_CUDA 1
#include "muse_safetensors.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <thread>
#include <variant>

namespace muse {

namespace {

// ============================================================================
// Minimal zero-dependency recursive-descent JSON parser (RFC 8259)
// ============================================================================
struct JVal {
    using Obj = std::map<std::string, JVal>;
    using Arr = std::vector<JVal>;
    std::variant<std::nullptr_t, bool, double, std::string, Arr, Obj> v = nullptr;

    bool is_null() const { return std::holds_alternative<std::nullptr_t>(v); }
    bool is_bool() const { return std::holds_alternative<bool>(v); }
    bool is_num()  const { return std::holds_alternative<double>(v); }
    bool is_str()  const { return std::holds_alternative<std::string>(v); }
    bool is_arr()  const { return std::holds_alternative<Arr>(v); }
    bool is_obj()  const { return std::holds_alternative<Obj>(v); }

    bool as_bool(bool def = false) const { return is_bool() ? std::get<bool>(v) : def; }
    double as_num(double def = 0.0) const { return is_num() ? std::get<double>(v) : def; }
    int64_t as_i64(int64_t def = 0) const { return is_num() ? static_cast<int64_t>(std::llround(std::get<double>(v))) : def; }
    int as_int(int def = 0) const { return static_cast<int>(as_i64(def)); }
    std::string as_str(const std::string& def = "") const { return is_str() ? std::get<std::string>(v) : def; }
    const Arr& as_arr() const { static const Arr empty; return is_arr() ? std::get<Arr>(v) : empty; }
    const Obj& as_obj() const { static const Obj empty; return is_obj() ? std::get<Obj>(v) : empty; }

    const JVal* get(const std::string& key) const {
        if (!is_obj()) return nullptr;
        const auto& m = std::get<Obj>(v);
        auto it = m.find(key);
        return (it == m.end()) ? nullptr : &it->second;
    }
};

struct JsonParser {
    const char* s;
    size_t n;
    size_t p = 0;

    void ws() { while (p < n && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) ++p; }

    bool parse_str(std::string& out) {
        if (p >= n || s[p] != '"') return false;
        ++p;
        out.clear();
        while (p < n) {
            char c = s[p++];
            if (c == '"') return true;
            if (c == '\\') {
                if (p >= n) return false;
                char e = s[p++];
                switch (e) {
                    case '"': case '\\': case '/': out.push_back(e); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (p + 4 > n) return false;
                        unsigned cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            char h = s[p++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= (h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= (h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= (h - 'A' + 10);
                            else return false;
                        }
                        if (cp < 0x80) out.push_back(static_cast<char>(cp));
                        else if (cp < 0x800) {
                            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        }
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_val(JVal& out) {
        ws();
        if (p >= n) return false;
        char c = s[p];
        if (c == '"') {
            std::string str;
            if (!parse_str(str)) return false;
            out.v = std::move(str);
            return true;
        }
        if (c == '{') {
            ++p;
            JVal::Obj obj;
            ws();
            if (p < n && s[p] == '}') { ++p; out.v = std::move(obj); return true; }
            while (p < n) {
                ws();
                std::string k;
                if (!parse_str(k)) return false;
                ws();
                if (p >= n || s[p] != ':') return false;
                ++p;
                JVal val;
                if (!parse_val(val)) return false;
                obj.emplace(std::move(k), std::move(val));
                ws();
                if (p < n && s[p] == ',') { ++p; continue; }
                if (p < n && s[p] == '}') { ++p; out.v = std::move(obj); return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            ++p;
            JVal::Arr arr;
            ws();
            if (p < n && s[p] == ']') { ++p; out.v = std::move(arr); return true; }
            while (p < n) {
                JVal val;
                if (!parse_val(val)) return false;
                arr.push_back(std::move(val));
                ws();
                if (p < n && s[p] == ',') { ++p; continue; }
                if (p < n && s[p] == ']') { ++p; out.v = std::move(arr); return true; }
                return false;
            }
            return false;
        }
        if (c == 't' && p + 4 <= n && std::memcmp(s + p, "true", 4) == 0) { p += 4; out.v = true; return true; }
        if (c == 'f' && p + 5 <= n && std::memcmp(s + p, "false", 5) == 0) { p += 5; out.v = false; return true; }
        if (c == 'n' && p + 4 <= n && std::memcmp(s + p, "null", 4) == 0) { p += 4; out.v = nullptr; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) {
            char* endp = nullptr;
            double d = std::strtod(s + p, &endp);
            if (!endp || endp == s + p) return false;
            p = static_cast<size_t>(endp - s);
            out.v = d;
            return true;
        }
        return false;
    }
};

bool parse_json_str(const std::string& text, JVal& out) {
    JsonParser jp{text.data(), text.size(), 0};
    return jp.parse_val(out);
}

bool parse_json_file(const std::string& path, JVal& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    return parse_json_str(ss.str(), out);
}

bool file_exists(const std::string& path) {
    struct stat st{};
    return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

bool dir_exists(const std::string& path) {
    struct stat st{};
    return ::stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

bool pread_all(int fd, void* dst, uint64_t nbytes, uint64_t off) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    uint64_t left = nbytes;
    while (left > 0) {
        ssize_t r = ::pread(fd, p, left, static_cast<off_t>(off));
        if (r <= 0) return false;
        p += r;
        off += static_cast<uint64_t>(r);
        left -= static_cast<uint64_t>(r);
    }
    return true;
}

float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t f32_to_bf16_bits(float f) {
    __nv_bfloat16 b = __float2bfloat16(f);
    uint16_t u;
    std::memcpy(&u, &b, 2);
    return u;
}

float f16_bits_to_f32(uint16_t b) {
    __half_raw hr;
    hr.x = b;
    return __half2float(__half(hr));
}

void free_linear(LinearWeight& w) {
    if (w.d_weight)     cudaFree(w.d_weight);
    if (w.d_scales)     cudaFree(w.d_scales);
    if (w.d_biases)     cudaFree(w.d_biases);
    if (w.d_zbias)      cudaFree(w.d_zbias);
    if (w.d_fp8_row_sw) cudaFree(w.d_fp8_row_sw);
    w = LinearWeight{};
}

// Upload 1D BF16/F16/F32 norm vector `[D]` -> GPU BF16 `[D]`, optionally adding `add_val` (e.g. 1.0f for zero-centered norms!)
bool load_norm_bf16(const SafeTensorDir& dir, const std::string& name, int expected_dim, float add_val, void*& d_out, size_t& bytes_acc, std::string* err) {
    const auto* info = dir.get(name);
    if (!info) {
        if (err) *err = "Missing norm tensor: " + name;
        return false;
    }
    if (info->shape.size() != 1 || info->shape[0] != expected_dim) {
        if (err) *err = "Norm shape mismatch for " + name;
        return false;
    }
    std::vector<uint8_t> raw;
    if (!dir.read_all(name, raw, err)) return false;
    std::vector<uint16_t> bf(expected_dim);
    if (info->dtype == "BF16") {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(raw.data());
        for (int i = 0; i < expected_dim; ++i) {
            bf[i] = (add_val != 0.0f) ? f32_to_bf16_bits(bf16_bits_to_f32(src[i]) + add_val) : src[i];
        }
    } else if (info->dtype == "F16") {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(raw.data());
        for (int i = 0; i < expected_dim; ++i) {
            bf[i] = f32_to_bf16_bits(f16_bits_to_f32(src[i]) + add_val);
        }
    } else if (info->dtype == "F32") {
        const float* src = reinterpret_cast<const float*>(raw.data());
        for (int i = 0; i < expected_dim; ++i) {
            bf[i] = f32_to_bf16_bits(src[i] + add_val);
        }
    } else {
        if (err) *err = "Unsupported norm dtype " + info->dtype + " for " + name;
        return false;
    }
    size_t nb = static_cast<size_t>(expected_dim) * 2;
    MUSE_CUDA_CHECK(cudaMalloc(&d_out, nb));
    MUSE_CUDA_CHECK(cudaMemcpy(d_out, bf.data(), nb, cudaMemcpyHostToDevice));
    bytes_acc += nb;
    return true;
}

// Upload generic BF16/F16 tensor `[total_elems]` -> GPU BF16
bool load_bf16_tensor(const SafeTensorDir& dir, const std::string& name, size_t expected_elems, void*& d_out, size_t& bytes_acc, std::string* err) {
    const auto* info = dir.get(name);
    if (!info) { if (err) *err = "Missing tensor: " + name; return false; }
    size_t tot = 1;
    for (auto d : info->shape) tot *= static_cast<size_t>(d);
    if (tot != expected_elems) { if (err) *err = "Shape mismatch for " + name; return false; }
    std::vector<uint8_t> raw;
    if (!dir.read_all(name, raw, err)) return false;
    size_t nb = tot * 2;
    MUSE_CUDA_CHECK(cudaMalloc(&d_out, nb));
    if (info->dtype == "BF16") {
        MUSE_CUDA_CHECK(cudaMemcpy(d_out, raw.data(), nb, cudaMemcpyHostToDevice));
    } else if (info->dtype == "F16") {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(raw.data());
        std::vector<uint16_t> bf(tot);
        for (size_t i = 0; i < tot; ++i) bf[i] = f32_to_bf16_bits(f16_bits_to_f32(src[i]));
        MUSE_CUDA_CHECK(cudaMemcpy(d_out, bf.data(), nb, cudaMemcpyHostToDevice));
    } else if (info->dtype == "F32") {
        const float* src = reinterpret_cast<const float*>(raw.data());
        std::vector<uint16_t> bf(tot);
        for (size_t i = 0; i < tot; ++i) bf[i] = f32_to_bf16_bits(src[i]);
        MUSE_CUDA_CHECK(cudaMemcpy(d_out, bf.data(), nb, cudaMemcpyHostToDevice));
    } else {
        if (err) *err = "Unsupported dtype " + info->dtype + " for " + name;
        return false;
    }
    bytes_acc += nb;
    return true;
}

enum class ShardMode { Replicated, ColParallel, RowParallel, ColParallelBlock16 };

// Load ANY linear projection (`jang_affine`, `jangh/tq2`, or `BF16/F16`) with exact TP=1, 2, or 4 slicing!
// Precomputes zero-centered bias `d_zbias = bias + (1 << (bits - 1)) * scale` for Affine so
// Blackwell INT8 Tensor Core (`s32.s8.s8.s32`) and DP4A kernels run with ZERO bias-shift overhead!
bool load_linear(
    const SafeTensorDir& dir,
    const std::string& prefix,
    int full_N, int full_K,
    ShardMode shard, int rank, int world_size,
    LinearWeight& out,
    size_t& total_bytes,
    std::string* err)
{
    out = LinearWeight{};
    const bool is_col = (shard == ShardMode::ColParallel || shard == ShardMode::ColParallelBlock16);
    const bool is_b16 = (shard == ShardMode::ColParallelBlock16 && world_size > 1);
    const int n0 = (shard == ShardMode::ColParallel) ? (full_N / world_size) * rank : 0;
    const int n_loc = is_col ? (full_N / world_size) : full_N;
    const int k0 = (shard == ShardMode::RowParallel) ? (full_K / world_size) * rank : 0;
    const int k_loc = (shard == ShardMode::RowParallel) ? (full_K / world_size) : full_K;

    // 1. Check JANGH v2 (`tq2_packed` + `tq2_scales`)
    //    Supports BOTH 2D `[N, words]` + `[N]` AND 3D `[1, N, words]` + `[1, N]`!
    if (dir.contains(prefix + ".tq2_packed")) {
        const auto* pw = dir.get(prefix + ".tq2_packed");
        const auto* ps = dir.get(prefix + ".tq2_scales");
        if (!pw || !ps || pw->dtype != "U32" || ps->dtype != "F16") {
            if (err) *err = "Malformed JANGH tensor dtypes: " + prefix;
            return false;
        }
        int full_words = 0;
        if (pw->shape.size() == 2 && pw->shape[0] == full_N && ps->shape.size() == 1 && ps->shape[0] == full_N) {
            full_words = static_cast<int>(pw->shape[1]);
        } else if (pw->shape.size() == 3 && pw->shape[0] == 1 && pw->shape[1] == full_N &&
                   ps->shape.size() == 2 && ps->shape[0] == 1 && ps->shape[1] == full_N) {
            full_words = static_cast<int>(pw->shape[2]);
        } else {
            if (err) *err = "Malformed JANGH tensor shape: " + prefix;
            return false;
        }
        const int bits = (full_words * 32) / full_K;
        if ((full_K * bits) != full_words * 32 || (k_loc * bits) % 32 != 0) {
            if (err) *err = "Unaligned JANGH K/bits for " + prefix;
            return false;
        }
        const int loc_words = (k_loc * bits) / 32;
        const int word_off  = (k0 * bits) / 32;

        std::vector<uint32_t> h_w(static_cast<size_t>(n_loc) * loc_words);
        if (shard == ShardMode::RowParallel && world_size > 1) {
            std::vector<uint8_t> full_buf;
            if (!dir.read_all(prefix + ".tq2_packed", full_buf, err)) return false;
            const uint32_t* src = reinterpret_cast<const uint32_t*>(full_buf.data());
            for (int r = 0; r < n_loc; ++r) {
                std::memcpy(h_w.data() + static_cast<size_t>(r) * loc_words,
                            src + static_cast<size_t>(n0 + r) * full_words + word_off,
                            static_cast<size_t>(loc_words) * 4);
            }
        } else {
            uint64_t off = static_cast<uint64_t>(n0) * full_words * 4;
            if (!dir.read_slice(prefix + ".tq2_packed", off, h_w.data(), static_cast<uint64_t>(n_loc) * loc_words * 4, err)) return false;
        }

        std::vector<uint16_t> h_sc(n_loc);
        if (!dir.read_slice(prefix + ".tq2_scales", static_cast<uint64_t>(n0) * 2, h_sc.data(), static_cast<uint64_t>(n_loc) * 2, err)) return false;

        out.kind = QuantKind::Jangh;
        out.N = n_loc;
        out.K = k_loc;
        out.bits = bits;
        out.group_size = 32;
        out.row_words = loc_words;
        out.sb_stride = 1;
        out.sb_dtype = ScalarDType::F16;
        out.hadamard32 = true;

        size_t w_nb = h_w.size() * 4;
        size_t s_nb = h_sc.size() * 2;
        MUSE_CUDA_CHECK(cudaMalloc(&out.d_weight, w_nb));
        MUSE_CUDA_CHECK(cudaMemcpy(out.d_weight, h_w.data(), w_nb, cudaMemcpyHostToDevice));
        MUSE_CUDA_CHECK(cudaMalloc(&out.d_scales, s_nb));
        MUSE_CUDA_CHECK(cudaMemcpy(out.d_scales, h_sc.data(), s_nb, cudaMemcpyHostToDevice));
        out.gpu_bytes = w_nb + s_nb;
        total_bytes += out.gpu_bytes;
        return true;
    }

    // 2. Check JANG / MLX Affine (`weight` U32 + `scales` + `biases`)
    const auto* pw = dir.get(prefix + ".weight");
    if (!pw) {
        if (err) *err = "Missing weight tensor: " + prefix + ".weight";
        return false;
    }
    if (pw->dtype == "U32" && dir.contains(prefix + ".scales") && dir.contains(prefix + ".biases")) {
        const auto* ps = dir.get(prefix + ".scales");
        const auto* pb = dir.get(prefix + ".biases");
        if (!ps || !pb || pw->shape.size() != 2 || pw->shape[0] != full_N) {
            if (err) *err = "Malformed Affine tensor: " + prefix;
            return false;
        }
        const int full_words = static_cast<int>(pw->shape[1]);
        const int full_grps  = static_cast<int>(ps->shape[1]);
        const int bits       = (full_words * 32) / full_K;
        const int gs         = full_K / full_grps;
        if ((full_K * bits) != full_words * 32 || (k_loc * bits) % 32 != 0 || (k_loc % gs) != 0) {
            if (err) *err = "Unaligned Affine geometry for " + prefix;
            return false;
        }
        const int loc_words = (k_loc * bits) / 32;
        const int word_off  = (k0 * bits) / 32;
        const int loc_grps  = k_loc / gs;
        const int grp_off   = k0 / gs;
        const bool is_f16   = (ps->dtype == "F16");

        std::vector<uint32_t> h_w(static_cast<size_t>(n_loc) * loc_words);
        std::vector<uint16_t> h_sc(static_cast<size_t>(n_loc) * loc_grps);
        std::vector<uint16_t> h_bi(static_cast<size_t>(n_loc) * loc_grps);

        if (is_b16) {
            std::vector<uint8_t> fw, fs, fb;
            if (!dir.read_all(prefix + ".weight", fw, err)) return false;
            if (!dir.read_all(prefix + ".scales", fs, err)) return false;
            if (!dir.read_all(prefix + ".biases", fb, err)) return false;
            const uint32_t* sw = reinterpret_cast<const uint32_t*>(fw.data());
            const uint16_t* ss = reinterpret_cast<const uint16_t*>(fs.data());
            const uint16_t* sb = reinterpret_cast<const uint16_t*>(fb.data());
            const int n_blks = n_loc / 16;
            for (int b = 0; b < n_blks; ++b) {
                const int src_r0 = (b * world_size + rank) * 16;
                const int dst_r0 = b * 16;
                std::memcpy(h_w.data()  + static_cast<size_t>(dst_r0) * loc_words, sw + static_cast<size_t>(src_r0) * full_words, static_cast<size_t>(16) * loc_words * 4);
                std::memcpy(h_sc.data() + static_cast<size_t>(dst_r0) * loc_grps,  ss + static_cast<size_t>(src_r0) * full_grps,  static_cast<size_t>(16) * loc_grps  * 2);
                std::memcpy(h_bi.data() + static_cast<size_t>(dst_r0) * loc_grps,  sb + static_cast<size_t>(src_r0) * full_grps,  static_cast<size_t>(16) * loc_grps  * 2);
            }
        } else if (shard == ShardMode::RowParallel && world_size > 1) {
            std::vector<uint8_t> fw, fs, fb;
            if (!dir.read_all(prefix + ".weight", fw, err)) return false;
            if (!dir.read_all(prefix + ".scales", fs, err)) return false;
            if (!dir.read_all(prefix + ".biases", fb, err)) return false;
            const uint32_t* sw = reinterpret_cast<const uint32_t*>(fw.data());
            const uint16_t* ss = reinterpret_cast<const uint16_t*>(fs.data());
            const uint16_t* sb = reinterpret_cast<const uint16_t*>(fb.data());
            for (int r = 0; r < n_loc; ++r) {
                std::memcpy(h_w.data()  + static_cast<size_t>(r) * loc_words, sw + static_cast<size_t>(n0 + r) * full_words + word_off, static_cast<size_t>(loc_words) * 4);
                std::memcpy(h_sc.data() + static_cast<size_t>(r) * loc_grps,  ss + static_cast<size_t>(n0 + r) * full_grps  + grp_off,  static_cast<size_t>(loc_grps)  * 2);
                std::memcpy(h_bi.data() + static_cast<size_t>(r) * loc_grps,  sb + static_cast<size_t>(n0 + r) * full_grps  + grp_off,  static_cast<size_t>(loc_grps)  * 2);
            }
        } else {
            if (!dir.read_slice(prefix + ".weight", static_cast<uint64_t>(n0) * full_words * 4, h_w.data(),  static_cast<uint64_t>(n_loc) * loc_words * 4, err)) return false;
            if (!dir.read_slice(prefix + ".scales", static_cast<uint64_t>(n0) * full_grps  * 2, h_sc.data(), static_cast<uint64_t>(n_loc) * loc_grps  * 2, err)) return false;
            if (!dir.read_slice(prefix + ".biases", static_cast<uint64_t>(n0) * full_grps  * 2, h_bi.data(), static_cast<uint64_t>(n_loc) * loc_grps  * 2, err)) return false;
        }

        // Normalize scales/biases to BF16 and precompute zero-centered bias `b_tilde = bias + z * scale`!
        const float z = static_cast<float>(1 << (bits - 1));
        const size_t sb_cnt = static_cast<size_t>(n_loc) * loc_grps;
        std::vector<uint16_t> h_sc_bf(sb_cnt);
        std::vector<uint16_t> h_bi_bf(sb_cnt);
        std::vector<uint16_t> h_zb_bf(sb_cnt);
        for (size_t i = 0; i < sb_cnt; ++i) {
            float sc = is_f16 ? f16_bits_to_f32(h_sc[i]) : bf16_bits_to_f32(h_sc[i]);
            float bi = is_f16 ? f16_bits_to_f32(h_bi[i]) : bf16_bits_to_f32(h_bi[i]);
            h_sc_bf[i] = f32_to_bf16_bits(sc);
            h_bi_bf[i] = f32_to_bf16_bits(bi);
            h_zb_bf[i] = f32_to_bf16_bits(bi + z * sc);
        }

        out.kind = QuantKind::Affine;
        out.N = n_loc;
        out.K = k_loc;
        out.bits = bits;
        out.group_size = gs;
        out.row_words = loc_words;
        out.sb_stride = loc_grps;
        out.sb_dtype = ScalarDType::BF16;

        size_t w_nb  = h_w.size() * 4;
        size_t sb_nb = sb_cnt * 2;
        MUSE_CUDA_CHECK(cudaMalloc(&out.d_weight, w_nb));
        MUSE_CUDA_CHECK(cudaMemcpy(out.d_weight, h_w.data(), w_nb, cudaMemcpyHostToDevice));
        MUSE_CUDA_CHECK(cudaMalloc(&out.d_scales, sb_nb));
        MUSE_CUDA_CHECK(cudaMemcpy(out.d_scales, h_sc_bf.data(), sb_nb, cudaMemcpyHostToDevice));
        MUSE_CUDA_CHECK(cudaMalloc(&out.d_biases, sb_nb));
        MUSE_CUDA_CHECK(cudaMemcpy(out.d_biases, h_bi_bf.data(), sb_nb, cudaMemcpyHostToDevice));
        MUSE_CUDA_CHECK(cudaMalloc(&out.d_zbias, sb_nb));
        MUSE_CUDA_CHECK(cudaMemcpy(out.d_zbias, h_zb_bf.data(), sb_nb, cudaMemcpyHostToDevice));
        out.gpu_bytes = w_nb + 3 * sb_nb;
        total_bytes += out.gpu_bytes;
        return true;
    }

    // 3. Dense BF16 / F16 weight
    if (pw->dtype == "BF16" || pw->dtype == "F16") {
        // All shard paths below use full_K as the row stride. Extra rows are
        // harmless, but a different stride silently selects the wrong weights.
        if ((pw->shape.size() == 2 && pw->shape[1] != full_K) ||
            pw->data_bytes < static_cast<uint64_t>(full_N) * full_K * sizeof(uint16_t)) {
            if (err) *err = "Expected at least " + std::to_string(full_N) + " rows of width " +
                            std::to_string(full_K) + " for " + prefix + ".weight in " + pw->file_path;
            return false;
        }
        std::vector<uint16_t> h_w(static_cast<size_t>(n_loc) * k_loc);
        if (is_b16) {
            std::vector<uint8_t> fw;
            if (!dir.read_all(prefix + ".weight", fw, err)) return false;
            const uint16_t* sw = reinterpret_cast<const uint16_t*>(fw.data());
            const int n_blks = n_loc / 16;
            for (int b = 0; b < n_blks; ++b) {
                const int src_r0 = (b * world_size + rank) * 16;
                const int dst_r0 = b * 16;
                std::memcpy(h_w.data() + static_cast<size_t>(dst_r0) * k_loc, sw + static_cast<size_t>(src_r0) * full_K, static_cast<size_t>(16) * k_loc * 2);
            }
        } else if (shard == ShardMode::RowParallel && world_size > 1) {
            std::vector<uint8_t> fw;
            if (!dir.read_all(prefix + ".weight", fw, err)) return false;
            const uint16_t* sw = reinterpret_cast<const uint16_t*>(fw.data());
            for (int r = 0; r < n_loc; ++r) {
                std::memcpy(h_w.data() + static_cast<size_t>(r) * k_loc, sw + static_cast<size_t>(n0 + r) * full_K + k0, static_cast<size_t>(k_loc) * 2);
            }
        } else {
            if (!dir.read_slice(prefix + ".weight", static_cast<uint64_t>(n0) * full_K * 2, h_w.data(), static_cast<uint64_t>(n_loc) * k_loc * 2, err)) return false;
        }
        if (pw->dtype == "F16") {
            for (auto& v : h_w) v = f32_to_bf16_bits(f16_bits_to_f32(v));
        }
        out.kind = QuantKind::Bf16;
        out.N = n_loc;
        out.K = k_loc;
        out.bits = 16;
        out.row_words = k_loc;
        size_t w_nb = h_w.size() * 2;
        MUSE_CUDA_CHECK(cudaMalloc(&out.d_weight, w_nb));
        MUSE_CUDA_CHECK(cudaMemcpy(out.d_weight, h_w.data(), w_nb, cudaMemcpyHostToDevice));
        out.gpu_bytes = w_nb;
        total_bytes += out.gpu_bytes;
        return true;
    }

    if (err) *err = "Unsupported weight dtype " + pw->dtype + " for " + prefix;
    return false;
}

float* make_inv_freq_gpu(int head_dim, double theta) {
    if (theta <= 0.0) return nullptr;
    int half = head_dim / 2;
    std::vector<float> freqs(half);
    for (int i = 0; i < half; ++i) {
        freqs[i] = static_cast<float>(1.0 / std::pow(theta, static_cast<double>(2 * i) / static_cast<double>(head_dim)));
    }
    float* d = nullptr;
    MUSE_CUDA_CHECK(cudaMalloc(&d, static_cast<size_t>(half) * 4));
    MUSE_CUDA_CHECK(cudaMemcpy(d, freqs.data(), static_cast<size_t>(half) * 4, cudaMemcpyHostToDevice));
    return d;
}

} // namespace

// ============================================================================
// SafeTensorDir Implementation
// ============================================================================

bool SafeTensorDir::parse_safetensors_header(const std::string& file_path, std::string* err) {
    int fd = ::open(file_path.c_str(), O_RDONLY);
    if (fd < 0) { if (err) *err = "Failed to open " + file_path; return false; }
    uint64_t hlen = 0;
    if (!pread_all(fd, &hlen, 8, 0) || hlen == 0 || hlen > (128ULL << 20)) {
        ::close(fd);
        if (err) *err = "Invalid safetensors header length in " + file_path;
        return false;
    }
    std::string hstr(hlen, '\0');
    if (!pread_all(fd, hstr.data(), hlen, 8)) {
        ::close(fd);
        if (err) *err = "Failed to read safetensors header in " + file_path;
        return false;
    }
    ::close(fd);

    JVal root;
    if (!parse_json_str(hstr, root) || !root.is_obj()) {
        if (err) *err = "Failed to parse safetensors JSON header in " + file_path;
        return false;
    }
    const uint64_t data_base = 8ULL + hlen;
    for (const auto& kv : root.as_obj()) {
        if (kv.first == "__metadata__") continue;
        const JVal& meta = kv.second;
        const JVal* dt = meta.get("dtype");
        const JVal* sh = meta.get("shape");
        const JVal* of = meta.get("data_offsets");
        if (!dt || !sh || !of || !of->is_arr() || of->as_arr().size() != 2) continue;
        SafeTensorInfo info;
        info.file_path = file_path;
        info.dtype = dt->as_str();
        for (const auto& dim : sh->as_arr()) info.shape.push_back(dim.as_i64());
        uint64_t a = static_cast<uint64_t>(of->as_arr()[0].as_i64());
        uint64_t b = static_cast<uint64_t>(of->as_arr()[1].as_i64());
        info.data_offset = data_base + a;
        info.data_bytes  = b - a;
        const auto inserted = index_.emplace(kv.first, std::move(info));
        if (!inserted.second) {
            if (err) *err = "Duplicate tensor " + kv.first + " in " + inserted.first->second.file_path + " and " + file_path;
            return false;
        }
    }
    return true;
}

bool SafeTensorDir::open_single_file(const std::string& file_path, std::string* err) {
    index_.clear();
    size_t sl = file_path.find_last_of('/');
    dir_path_ = (sl == std::string::npos) ? "." : file_path.substr(0, sl);
    return parse_safetensors_header(file_path, err);
}

bool SafeTensorDir::open(const std::string& dir_path, std::string* err) {
    index_.clear();
    dir_path_ = dir_path;
    std::vector<std::string> files;
    DIR* d = ::opendir(dir_path.c_str());
    if (!d) { if (err) *err = "Cannot open directory: " + dir_path; return false; }
    while (auto* ent = ::readdir(d)) {
        std::string name(ent->d_name);
        if (name.size() > 12 && name.substr(name.size() - 12) == ".safetensors") {
            files.push_back(dir_path + "/" + name);
        }
    }
    ::closedir(d);
    std::sort(files.begin(), files.end());
    if (files.empty()) { if (err) *err = "No .safetensors files in " + dir_path; return false; }
    for (const auto& fp : files) {
        if (!parse_safetensors_header(fp, err)) return false;
    }
    // An old shard can be the only copy of a weight during a partial update.
    const std::string index_path = dir_path + "/model.safetensors.index.json";
    if (file_exists(index_path)) {
        JVal index;
        if (!parse_json_file(index_path, index) || !index.get("weight_map") ||
            index.get("weight_map")->as_obj().empty()) {
            if (err) *err = "Invalid weight map in " + index_path;
            return false;
        }
        for (const auto& [name, shard] : index.get("weight_map")->as_obj()) {
            const auto* tensor = get(name);
            if (!tensor || tensor->file_path != dir_path + "/" + shard.as_str()) {
                if (err) *err = "Missing indexed tensor " + name + " in " + shard.as_str();
                return false;
            }
        }
    }
    return true;
}

bool SafeTensorDir::contains(const std::string& name) const { return index_.find(name) != index_.end(); }
const SafeTensorInfo* SafeTensorDir::get(const std::string& name) const {
    auto it = index_.find(name);
    return (it == index_.end()) ? nullptr : &it->second;
}

bool SafeTensorDir::read_slice(const std::string& name, uint64_t rel_off, void* dst, uint64_t nbytes, std::string* err) const {
    const auto* info = get(name);
    if (!info) { if (err) *err = "Missing tensor " + name; return false; }
    if (rel_off + nbytes > info->data_bytes) { if (err) *err = "Slice OOB for " + name; return false; }
    int fd = ::open(info->file_path.c_str(), O_RDONLY);
    if (fd < 0) { if (err) *err = "Failed to open " + info->file_path; return false; }
    bool ok = pread_all(fd, dst, nbytes, info->data_offset + rel_off);
    ::close(fd);
    if (!ok && err) *err = "pread failed for " + name;
    return ok;
}

bool SafeTensorDir::read_all(const std::string& name, std::vector<uint8_t>& out, std::string* err) const {
    const auto* info = get(name);
    if (!info) { if (err) *err = "Missing tensor " + name; return false; }
    out.resize(info->data_bytes);
    return read_slice(name, 0, out.data(), info->data_bytes, err);
}

void MuseWeights::destroy() {
    free_linear(embed_tokens);
    free_linear(lm_head);
    if (d_final_norm) { cudaFree(d_final_norm); d_final_norm = nullptr; }
    for (auto& l : layers) {
        if (l.d_in_norm)        cudaFree(l.d_in_norm);
        if (l.d_post_attn_norm) cudaFree(l.d_post_attn_norm);
        if (l.d_pre_ff_norm)    cudaFree(l.d_pre_ff_norm);
        if (l.d_post_ff_norm)   cudaFree(l.d_post_ff_norm);
        if (l.d_q_norm)         cudaFree(l.d_q_norm);
        if (l.d_k_norm)         cudaFree(l.d_k_norm);
        if (l.d_inv_freq)       cudaFree(l.d_inv_freq);
        free_linear(l.q_proj);
        free_linear(l.k_proj);
        free_linear(l.v_proj);
        free_linear(l.agate_proj);
        free_linear(l.o_proj);
        free_linear(l.gate_proj);
        free_linear(l.up_proj);
        free_linear(l.down_proj);
    }
    layers.clear();
    total_gpu_bytes = 0;
}

void DFlash2Weights::destroy() {
    free_linear(fc);
    if (d_hidden_norm) { cudaFree(d_hidden_norm); d_hidden_norm = nullptr; }
    if (d_final_norm)  { cudaFree(d_final_norm);  d_final_norm  = nullptr; }
    if (d_inv_freq)    { cudaFree(d_inv_freq);    d_inv_freq    = nullptr; }
    free_linear(sel_hidden_proj);
    if (d_pred_cb)     { cudaFree(d_pred_cb);     d_pred_cb     = nullptr; }
    if (d_succ_cb)     { cudaFree(d_succ_cb);     d_succ_cb     = nullptr; }
    for (auto& l : layers) {
        if (l.d_in_norm)        cudaFree(l.d_in_norm);
        if (l.d_post_attn_norm) cudaFree(l.d_post_attn_norm);
        if (l.d_q_norm)         cudaFree(l.d_q_norm);
        if (l.d_k_norm)         cudaFree(l.d_k_norm);
        if (l.d_attn_conv_base) cudaFree(l.d_attn_conv_base);
        if (l.d_mlp_conv_base)  cudaFree(l.d_mlp_conv_base);
        free_linear(l.attn_conv_proj);
        free_linear(l.mlp_conv_proj);
        free_linear(l.q_proj);
        free_linear(l.k_proj);
        free_linear(l.v_proj);
        free_linear(l.o_proj);
        free_linear(l.gate_proj);
        free_linear(l.up_proj);
        free_linear(l.down_proj);
    }
    layers.clear();
    total_gpu_bytes = 0;
}

// ============================================================================
// Load Muse-Glimmer Weights (All JANG profiles, TP=1 or TP=2!)
// ============================================================================

bool load_muse_weights(
    const std::string& model_dir,
    int rank,
    int world_size,
    MuseWeights& out,
    std::string* err)
{
    auto t0 = std::chrono::steady_clock::now();
    out.destroy();
    out.rank = rank;
    out.world_size = world_size;

    SafeTensorDir st;
    if (!st.open(model_dir, err)) return false;

    JVal cfg_j;
    if (!parse_json_file(model_dir + "/config.json", cfg_j)) {
        if (err) *err = "Failed to parse " + model_dir + "/config.json";
        return false;
    }
    const JVal* tc = cfg_j.get("text_config");
    if (!tc || !tc->is_obj()) tc = &cfg_j;

    auto& c = out.cfg;
    c.num_layers             = tc->get("num_hidden_layers") ? tc->get("num_hidden_layers")->as_int(52) : 52;
    c.hidden_size            = tc->get("hidden_size") ? tc->get("hidden_size")->as_int(6656) : 6656;
    c.intermediate_size      = tc->get("intermediate_size") ? tc->get("intermediate_size")->as_int(19968) : 19968;
    c.num_attention_heads    = tc->get("num_attention_heads") ? tc->get("num_attention_heads")->as_int(32) : 32;
    c.num_key_value_heads    = tc->get("num_key_value_heads") ? tc->get("num_key_value_heads")->as_int(2) : 2;
    c.head_dim               = tc->get("head_dim") ? tc->get("head_dim")->as_int(128) : 128;
    c.vocab_size             = tc->get("vocab_size") ? tc->get("vocab_size")->as_int(202048) : 202048;
    c.max_position_embeddings= tc->get("max_position_embeddings") ? tc->get("max_position_embeddings")->as_int(1048576) : 1048576;
    c.sliding_window         = tc->get("sliding_window") ? tc->get("sliding_window")->as_int(2048) : 2048;
    c.bos_token_id           = tc->get("bos_token_id") ? tc->get("bos_token_id")->as_int(200000) : 200000;
    c.pad_token_id           = tc->get("pad_token_id") ? tc->get("pad_token_id")->as_int(200018) : 200018;
    c.rms_norm_eps           = tc->get("rms_norm_eps") ? static_cast<float>(tc->get("rms_norm_eps")->as_num(1e-5)) : 1e-5f;
    c.post_norm_eps          = tc->get("post_norm_eps") ? static_cast<float>(tc->get("post_norm_eps")->as_num(c.rms_norm_eps)) : c.rms_norm_eps;
    c.qk_scale_factor        = tc->get("qk_scale_factor") ? static_cast<float>(tc->get("qk_scale_factor")->as_num(1.0)) : 1.0f;
    c.output_multiplier      = tc->get("output_multiplier") ? static_cast<float>(tc->get("output_multiplier")->as_num(1.0)) : 1.0f;
    c.final_logit_softcapping= tc->get("final_logit_softcapping") ? static_cast<float>(tc->get("final_logit_softcapping")->as_num(0.0)) : 0.0f;
    c.tie_word_embeddings    = tc->get("tie_word_embeddings") ? tc->get("tie_word_embeddings")->as_bool(false) : false;

    c.eos_token_ids.clear();
    auto add_eos = [&](const JVal* eos) {
        if (!eos) return;
        auto add = [&](const JVal& e) {
            if (e.is_num() && std::find(c.eos_token_ids.begin(), c.eos_token_ids.end(), e.as_int()) == c.eos_token_ids.end())
                c.eos_token_ids.push_back(e.as_int());
        };
        if (eos->is_arr()) for (const auto& e : eos->as_arr()) add(e);
        else add(*eos);
    };
    add_eos(tc->get("eos_token_id"));
    // Meta lists <|eot|>, which ends every answer, only in generation_config.json.
    JVal gen;
    if (parse_json_file(model_dir + "/generation_config.json", gen)) add_eos(gen.get("eos_token_id"));
    if (c.eos_token_ids.empty()) c.eos_token_ids = {200001, 200008};

    // Detect tensor prefix
    if (st.contains("language_model.model.embed_tokens.weight")) {
        c.weight_prefix = "language_model.model.";
        c.lm_head_name  = "language_model.lm_head";
    } else if (st.contains("model.language_model.embed_tokens.weight")) {
        c.weight_prefix = "model.language_model.";
        c.lm_head_name  = "lm_head";
    } else {
        c.weight_prefix = "model.";
        c.lm_head_name  = "lm_head";
    }

    auto contains_head = [&](const std::string& name) {
        return st.contains(name + ".weight") || st.contains(name + ".tq2_packed");
    };
    // Some MLX packs keep the head beside language_model instead of inside it.
    if (!contains_head(c.lm_head_name) && contains_head("lm_head")) c.lm_head_name = "lm_head";
    const bool has_head = contains_head(c.lm_head_name);
    // Only fall back to the embedding when the model allows sharing or says nothing.
    const auto* tied = tc->get("tie_word_embeddings");
    if (tied && tied->is_bool() && !c.tie_word_embeddings && !has_head) {
        if (err) *err = "Missing " + c.lm_head_name + " with tie_word_embeddings=false";
        return false;
    }

    // Check jang_config.json for norm_convention & profile
    c.zero_centered_layer_norms = true;
    c.zero_centered_final_norm  = (c.weight_prefix != "model.language_model.");
    JVal jc;
    if (parse_json_file(model_dir + "/jang_config.json", jc)) {
        if (const auto* pr = jc.get("profile")) c.quant_profile = pr->as_str("jang");
        else if (const auto* q = jc.get("quantization"); q && q->get("profile")) c.quant_profile = q->get("profile")->as_str("jang");
        if (const auto* rt = jc.get("runtime"); rt && rt->get("norm_convention")) {
            std::string nc = rt->get("norm_convention")->as_str();
            if (nc.find("zero_centered") != std::string::npos) {
                c.zero_centered_layer_norms = true;
                c.zero_centered_final_norm  = true;
            } else if (nc.find("shifted") != std::string::npos || nc.find("standard") != std::string::npos) {
                c.zero_centered_layer_norms = false;
                c.zero_centered_final_norm  = false;
            }
        }
        if (const auto* ch = jc.get("chat"); ch && ch->get("generation_defaults")) {
            if (const auto* gd = ch->get("generation_defaults")->get("eos_token_id"); gd && gd->is_arr()) {
                c.eos_token_ids.clear();
                for (const auto& e : gd->as_arr()) c.eos_token_ids.push_back(e.as_int());
            }
        }
    }

    c.is_sliding.assign(c.num_layers, false);
    if (const auto* lt = tc->get("layer_types"); lt && lt->is_arr() && static_cast<int>(lt->as_arr().size()) == c.num_layers) {
        for (int i = 0; i < c.num_layers; ++i) {
            std::string s = lt->as_arr()[i].as_str();
            c.is_sliding[i] = (s == "sliding_attention" || s == "sliding_window" || s == "window_attention");
        }
    }
    double default_theta = 500000.0;
    if (const auto* rp = tc->get("rope_parameters"); rp && rp->get("rope_theta")) default_theta = rp->get("rope_theta")->as_num(500000.0);
    else if (tc->get("rope_theta")) default_theta = tc->get("rope_theta")->as_num(500000.0);

    c.layer_rope_theta.assign(c.num_layers, default_theta);
    if (const auto* lrt = tc->get("layer_rope_theta"); lrt && lrt->is_arr() && static_cast<int>(lrt->as_arr().size()) == c.num_layers) {
        for (int i = 0; i < c.num_layers; ++i) c.layer_rope_theta[i] = lrt->as_arr()[i].as_num(0.0);
    }

    if (world_size != 1 && world_size != 2 && world_size != 4) {
        if (err) *err = "MuseEngine supports world_size in {1, 2, 4}";
        return false;
    }
    if (c.num_key_value_heads <= 0) {
        if (err) *err = "num_key_value_heads must be positive in config.json";
        return false;
    }
    if (c.num_attention_heads % world_size != 0 ||
        (c.num_key_value_heads >= world_size ? (c.num_key_value_heads % world_size != 0) : (world_size % c.num_key_value_heads != 0)) ||
        c.intermediate_size % world_size != 0 || c.vocab_size % world_size != 0) {
        if (err) *err = "Model dimensions not divisible by world_size=" + std::to_string(world_size);
        return false;
    }

    const int kv_ws   = std::min(world_size, c.num_key_value_heads);
    const int kv_rank = rank / (world_size / kv_ws); // TP=4 with 2 KV heads: r0,r1->KV0; r2,r3->KV1 (0 KV comm!)

    out.q_heads_loc   = c.num_attention_heads / world_size;
    out.kv_heads_loc  = c.num_key_value_heads / kv_ws;
    out.q_out_loc     = out.q_heads_loc * c.head_dim;
    out.kv_out_loc    = out.kv_heads_loc * c.head_dim;
    out.inter_loc     = c.intermediate_size / world_size;
    out.vocab_loc     = c.vocab_size / world_size;
    out.vocab_block16 = (world_size > 1) && ((c.vocab_size % (16 * world_size)) == 0);
    out.vocab_off     = out.vocab_block16 ? 0 : (out.vocab_loc * rank);

    const float ln_add = c.zero_centered_layer_norms ? 1.0f : 0.0f;
    const float fn_add = c.zero_centered_final_norm  ? 1.0f : 0.0f;

    // Load embedding (replicated!), lm_head (block-16 cyclic vocab-sharded for balanced DFlash2 active vocab!), and final norm
    const ShardMode head_shard = out.vocab_block16 ? ShardMode::ColParallelBlock16 : ShardMode::ColParallel;
    if (!load_linear(st, c.weight_prefix + "embed_tokens", c.vocab_size, c.hidden_size, ShardMode::Replicated, rank, world_size, out.embed_tokens, out.total_gpu_bytes, err)) return false;
    if (has_head) {
        if (!load_linear(st, c.lm_head_name, c.vocab_size, c.hidden_size, head_shard, rank, world_size, out.lm_head, out.total_gpu_bytes, err)) return false;
    } else {
        if (!load_linear(st, c.weight_prefix + "embed_tokens", c.vocab_size, c.hidden_size, head_shard, rank, world_size, out.lm_head, out.total_gpu_bytes, err)) return false;
    }
    if (!load_norm_bf16(st, c.weight_prefix + "norm.weight", c.hidden_size, fn_add, out.d_final_norm, out.total_gpu_bytes, err)) return false;

    const int q_out_full  = c.num_attention_heads * c.head_dim;
    const int kv_out_full = c.num_key_value_heads * c.head_dim;

    out.layers.resize(c.num_layers);
    int n_affine = 0, n_jangh = 0, n_bf16 = 0;
    for (int i = 0; i < c.num_layers; ++i) {
        auto& l = out.layers[i];
        l.is_sliding = c.is_sliding[i];
        l.rope_theta = c.layer_rope_theta[i];
        l.d_inv_freq = make_inv_freq_gpu(c.head_dim, l.rope_theta);

        std::string p = c.weight_prefix + "layers." + std::to_string(i);
        std::string a = p + ".self_attn";
        std::string m = p + ".mlp";

        if (!load_norm_bf16(st, p + ".input_layernorm.weight",            c.hidden_size, ln_add, l.d_in_norm,        out.total_gpu_bytes, err)) return false;
        if (!load_norm_bf16(st, p + ".post_attention_layernorm.weight",   c.hidden_size, ln_add, l.d_post_attn_norm, out.total_gpu_bytes, err)) return false;
        if (!load_norm_bf16(st, p + ".pre_feedforward_layernorm.weight",  c.hidden_size, ln_add, l.d_pre_ff_norm,    out.total_gpu_bytes, err)) return false;
        if (!load_norm_bf16(st, p + ".post_feedforward_layernorm.weight", c.hidden_size, ln_add, l.d_post_ff_norm,   out.total_gpu_bytes, err)) return false;
        if (st.contains(a + ".q_norm.weight")) {
            if (!load_norm_bf16(st, a + ".q_norm.weight", c.head_dim, ln_add, l.d_q_norm, out.total_gpu_bytes, err)) return false;
        }
        if (st.contains(a + ".k_norm.weight")) {
            if (!load_norm_bf16(st, a + ".k_norm.weight", c.head_dim, ln_add, l.d_k_norm, out.total_gpu_bytes, err)) return false;
        }

        if (!load_linear(st, a + ".q_proj",    q_out_full,  c.hidden_size, ShardMode::ColParallel, rank,    world_size, l.q_proj,     out.total_gpu_bytes, err)) return false;
        if (!load_linear(st, a + ".k_proj",    kv_out_full, c.hidden_size, ShardMode::ColParallel, kv_rank, kv_ws,      l.k_proj,     out.total_gpu_bytes, err)) return false;
        if (!load_linear(st, a + ".v_proj",    kv_out_full, c.hidden_size, ShardMode::ColParallel, kv_rank, kv_ws,      l.v_proj,     out.total_gpu_bytes, err)) return false;
        if (!load_linear(st, a + ".gate_proj", q_out_full,  c.hidden_size, ShardMode::ColParallel, rank,    world_size, l.agate_proj, out.total_gpu_bytes, err)) return false;
        if (!load_linear(st, a + ".o_proj",    c.hidden_size, q_out_full,  ShardMode::RowParallel, rank, world_size, l.o_proj,     out.total_gpu_bytes, err)) return false;
        if (!load_linear(st, m + ".gate_proj", c.intermediate_size, c.hidden_size, ShardMode::ColParallel, rank, world_size, l.gate_proj, out.total_gpu_bytes, err)) return false;
        if (!load_linear(st, m + ".up_proj",   c.intermediate_size, c.hidden_size, ShardMode::ColParallel, rank, world_size, l.up_proj,   out.total_gpu_bytes, err)) return false;
        if (!load_linear(st, m + ".down_proj", c.hidden_size, c.intermediate_size, ShardMode::RowParallel, rank, world_size, l.down_proj, out.total_gpu_bytes, err)) return false;

        for (const auto* lw : {&l.q_proj, &l.k_proj, &l.v_proj, &l.agate_proj, &l.o_proj, &l.gate_proj, &l.up_proj, &l.down_proj}) {
            if (lw->kind == QuantKind::Affine) ++n_affine;
            else if (lw->kind == QuantKind::Jangh) ++n_jangh;
            else ++n_bf16;
        }
    }

    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    size_t free_b = 0, tot_b = 0;
    cudaMemGetInfo(&free_b, &tot_b);
    std::printf("[muse_loader] Rank %d/%d loaded %s (%s) in %.2f s | %.2f GiB GPU (free=%.2f GiB) | linears: affine=%d jangh=%d bf16=%d | head=%db embed=%db\n",
                rank, world_size, model_dir.c_str(), c.quant_profile.c_str(), sec,
                out.total_gpu_bytes / (1024.0 * 1024.0 * 1024.0),
                free_b / (1024.0 * 1024.0 * 1024.0),
                n_affine, n_jangh, n_bf16, out.lm_head.bits, out.embed_tokens.bits);
    std::fflush(stdout);
    return true;
}

// ============================================================================
// Load Bundled DFlash2 Drafter Weights (TP=1 or TP=2 Sharded!)
// ============================================================================

bool load_dflash2_weights(
    const std::string& model_dir,
    const std::string& explicit_drafter_dir,
    const MuseModelConfig& target_cfg,
    int rank,
    int world_size,
    DFlash2Weights& out,
    std::string* err)
{
    out.destroy();
    out.rank = rank;
    out.world_size = world_size;

    std::string ddir = explicit_drafter_dir;
    if (ddir.empty()) {
        if (dir_exists(model_dir + "/dflash2") && file_exists(model_dir + "/dflash2/config.json")) {
            ddir = model_dir + "/dflash2";
        } else if (dir_exists(model_dir + "/dflash") && file_exists(model_dir + "/dflash/config.json")) {
            ddir = model_dir + "/dflash";
        }
    }
    if (ddir.empty() || !file_exists(ddir + "/config.json")) {
        out.cfg.present = false;
        return true; // No drafter present is non-fatal (e.g. v1 JANG_2D-CRACK)
    }

    auto t0 = std::chrono::steady_clock::now();
    SafeTensorDir st;
    if (!st.open(ddir, err)) return false;

    JVal cj;
    if (!parse_json_file(ddir + "/config.json", cj)) {
        if (err) *err = "Failed to parse " + ddir + "/config.json";
        return false;
    }

    auto& c = out.cfg;
    c.present            = true;
    c.dir_path           = ddir;
    c.num_layers         = cj.get("num_hidden_layers") ? cj.get("num_hidden_layers")->as_int(5) : 5;
    c.hidden_size        = cj.get("hidden_size") ? cj.get("hidden_size")->as_int(target_cfg.hidden_size) : target_cfg.hidden_size;
    c.intermediate_size  = cj.get("intermediate_size") ? cj.get("intermediate_size")->as_int(target_cfg.intermediate_size) : target_cfg.intermediate_size;
    c.num_attention_heads= cj.get("num_attention_heads") ? cj.get("num_attention_heads")->as_int(32) : 32;
    c.num_key_value_heads= cj.get("num_key_value_heads") ? cj.get("num_key_value_heads")->as_int(8) : 8;
    c.head_dim           = cj.get("head_dim") ? cj.get("head_dim")->as_int(128) : 128;
    c.vocab_size         = cj.get("vocab_size") ? cj.get("vocab_size")->as_int(target_cfg.vocab_size) : target_cfg.vocab_size;
    c.sliding_window     = cj.get("sliding_window") ? cj.get("sliding_window")->as_int(2048) : 2048;
    c.rms_norm_eps       = cj.get("rms_norm_eps") ? static_cast<float>(cj.get("rms_norm_eps")->as_num(1e-5)) : 1e-5f;
    c.is_causal          = cj.get("is_causal") ? cj.get("is_causal")->as_bool(false) : false;
    if (const auto* rp = cj.get("rope_parameters"); rp && rp->get("rope_theta")) c.rope_theta = rp->get("rope_theta")->as_num(500000.0);
    else if (cj.get("rope_theta")) c.rope_theta = cj.get("rope_theta")->as_num(500000.0);

    if (const auto* dc = cj.get("dflash_config"); dc && dc->is_obj()) {
        c.block_size             = dc->get("block_size") ? dc->get("block_size")->as_int(16) : 16;
        c.mask_token_id          = dc->get("mask_token_id") ? dc->get("mask_token_id")->as_int(201818) : 201818;
        c.conv_kernel_size       = dc->get("conv_kernel_size") ? dc->get("conv_kernel_size")->as_int(2) : 0;
        c.conv_group_size        = dc->get("conv_group_size") ? dc->get("conv_group_size")->as_int(16) : 16;
        c.selector_rank          = dc->get("selector_rank") ? dc->get("selector_rank")->as_int(256) : 0;
        c.selector_top_k         = dc->get("selector_top_k") ? dc->get("selector_top_k")->as_int(16) : 16;
        c.input_embedding_scale  = dc->get("input_embedding_scale") ? static_cast<float>(dc->get("input_embedding_scale")->as_num(1.0)) : 1.0f;
        c.output_multiplier      = dc->get("output_multiplier") ? static_cast<float>(dc->get("output_multiplier")->as_num(1.0)) : 1.0f;
        c.final_logit_softcapping= dc->get("final_logit_softcapping") ? static_cast<float>(dc->get("final_logit_softcapping")->as_num(0.0)) : 0.0f;
        if (const auto* sm = dc->get("selector_softcap_mode")) c.softcap_after_corr = (sm->as_str() == "after_correction");
        if (const auto* tl = dc->get("target_layer_ids"); tl && tl->is_arr()) {
            c.target_layer_ids.clear();
            for (const auto& e : tl->as_arr()) c.target_layer_ids.push_back(e.as_int());
        }
    }

    if (c.conv_kernel_size > 0 && c.conv_group_size == 0) {
        if (err) *err = "DFlash2 conv_group_size cannot be zero when convolution is enabled";
        return false;
    }

    out.q_heads_loc  = c.num_attention_heads / world_size;
    out.kv_heads_loc = c.num_key_value_heads / world_size;
    out.q_out_loc    = out.q_heads_loc * c.head_dim;
    out.kv_out_loc   = out.kv_heads_loc * c.head_dim;
    out.inter_loc    = c.intermediate_size / world_size;
    out.d_inv_freq   = make_inv_freq_gpu(c.head_dim, c.rope_theta);

    const int n_taps = static_cast<int>(c.target_layer_ids.size());
    const int tap_w_full = n_taps * c.hidden_size;
    const bool shard_fc = (world_size > 1) && ((tap_w_full % (world_size * 64)) == 0);
    out.fc_k_loc = shard_fc ? (tap_w_full / world_size) : tap_w_full;
    out.fc_k_off = shard_fc ? (out.fc_k_loc * rank) : 0;
    if (!load_linear(st, "fc", c.hidden_size, tap_w_full, shard_fc ? ShardMode::RowParallel : ShardMode::Replicated, rank, world_size, out.fc, out.total_gpu_bytes, err)) return false;
    if (!load_norm_bf16(st, "hidden_norm.weight", c.hidden_size, 0.0f, out.d_hidden_norm, out.total_gpu_bytes, err)) return false;
    if (!load_norm_bf16(st, "norm.weight",        c.hidden_size, 0.0f, out.d_final_norm,  out.total_gpu_bytes, err)) return false;

    if (c.selector_rank > 0 && st.contains("candidate_selector.predecessor_codebook")) {
        out.has_selector = true;
        if (!load_linear(st, "candidate_selector.hidden_projection", c.selector_rank, c.hidden_size, ShardMode::Replicated, rank, world_size, out.sel_hidden_proj, out.total_gpu_bytes, err)) return false;
        if (!load_bf16_tensor(st, "candidate_selector.predecessor_codebook", static_cast<size_t>(c.vocab_size) * c.selector_rank, out.d_pred_cb, out.total_gpu_bytes, err)) return false;
        if (!load_bf16_tensor(st, "candidate_selector.successor_codebook",   static_cast<size_t>(c.vocab_size) * c.selector_rank, out.d_succ_cb, out.total_gpu_bytes, err)) return false;
    }

    const int q_full  = c.num_attention_heads * c.head_dim;
    const int kv_full = c.num_key_value_heads * c.head_dim;
    const int conv_out = (c.conv_kernel_size > 0) ? (2 * c.conv_kernel_size * (c.hidden_size / c.conv_group_size)) : 0;

    out.layers.resize(c.num_layers);
    for (int i = 0; i < c.num_layers; ++i) {
        auto& l = out.layers[i];
        std::string p = "layers." + std::to_string(i);
        if (!load_norm_bf16(st, p + ".input_layernorm.weight",          c.hidden_size, 0.0f, l.d_in_norm,        out.total_gpu_bytes, err)) return false;
        if (!load_norm_bf16(st, p + ".post_attention_layernorm.weight", c.hidden_size, 0.0f, l.d_post_attn_norm, out.total_gpu_bytes, err)) return false;
        if (!load_norm_bf16(st, p + ".self_attn.q_norm.weight",         c.head_dim,    0.0f, l.d_q_norm,         out.total_gpu_bytes, err)) return false;
        if (!load_norm_bf16(st, p + ".self_attn.k_norm.weight",         c.head_dim,    0.0f, l.d_k_norm,         out.total_gpu_bytes, err)) return false;

        if (conv_out > 0 && st.contains(p + ".attention_conv.base_kernel")) {
            size_t bsz = static_cast<size_t>(2) * c.conv_kernel_size * c.hidden_size;
            if (!load_bf16_tensor(st, p + ".attention_conv.base_kernel", bsz, l.d_attn_conv_base, out.total_gpu_bytes, err)) return false;
            if (!load_linear(st, p + ".attention_conv.kernel_projection", conv_out, c.hidden_size, ShardMode::Replicated, rank, world_size, l.attn_conv_proj, out.total_gpu_bytes, err)) return false;
            if (!load_bf16_tensor(st, p + ".mlp_conv.base_kernel", bsz, l.d_mlp_conv_base, out.total_gpu_bytes, err)) return false;
            if (!load_linear(st, p + ".mlp_conv.kernel_projection", conv_out, c.hidden_size, ShardMode::Replicated, rank, world_size, l.mlp_conv_proj, out.total_gpu_bytes, err)) return false;
        }

        if (!load_linear(st, p + ".self_attn.q_proj", q_full,  c.hidden_size, ShardMode::ColParallel, rank, world_size, l.q_proj, out.total_gpu_bytes, err)) return false;
        if (!load_linear(st, p + ".self_attn.k_proj", kv_full, c.hidden_size, ShardMode::ColParallel, rank, world_size, l.k_proj, out.total_gpu_bytes, err)) return false;
        if (!load_linear(st, p + ".self_attn.v_proj", kv_full, c.hidden_size, ShardMode::ColParallel, rank, world_size, l.v_proj, out.total_gpu_bytes, err)) return false;
        if (!load_linear(st, p + ".self_attn.o_proj", c.hidden_size, q_full,  ShardMode::RowParallel, rank, world_size, l.o_proj, out.total_gpu_bytes, err)) return false;
        if (!load_linear(st, p + ".mlp.gate_proj",    c.intermediate_size, c.hidden_size, ShardMode::ColParallel, rank, world_size, l.gate_proj, out.total_gpu_bytes, err)) return false;
        if (!load_linear(st, p + ".mlp.up_proj",      c.intermediate_size, c.hidden_size, ShardMode::ColParallel, rank, world_size, l.up_proj,   out.total_gpu_bytes, err)) return false;
        if (!load_linear(st, p + ".mlp.down_proj",    c.hidden_size, c.intermediate_size, ShardMode::RowParallel, rank, world_size, l.down_proj, out.total_gpu_bytes, err)) return false;
    }

    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[muse_dflash2] Rank %d/%d loaded DFlash2 (%dL, block=%d, taps=%d, sel=%d, %db) in %.2f s | %.2f GiB GPU\n",
                rank, world_size, c.num_layers, c.block_size, n_taps, c.selector_rank, out.fc.bits, sec,
                out.total_gpu_bytes / (1024.0 * 1024.0 * 1024.0));
    std::fflush(stdout);
    return true;
}

} // namespace muse
