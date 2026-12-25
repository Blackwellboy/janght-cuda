// ============================================================================
// glm54_serve.cpp — Clean-Room Zero-Dependency OpenAI-Compatible HTTP/1.1 + SSE
//                   API Server for RadixArk/GLM-5.4-NVFP4 on 4x DGX Spark
//
// Endpoints:
//   GET  /health
//   GET  /v1/models
//   POST /v1/chat/completions  (streaming SSE & non-streaming JSON, reasoning_content, tool_calls)
//   POST /v1/completions       (streaming SSE & non-streaming JSON)
//   POST /tokenize
//   POST /detokenize
// ============================================================================

#include "glm54_capi.h"
#include "glm54_config.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace glm54::serve {
namespace {

static std::atomic<bool> g_stop{false};
static void sig_handler(int) { g_stop.store(true); }

// ============================================================================
// Minimal JSON helpers (escape/unescape + field extraction)
// ============================================================================
static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

static void skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
}

static void append_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

// Takes the finished UTF-8 characters out of `buf` and leaves a character that is still missing bytes for the next token.
// With `last`, and for bytes that are not UTF-8, U+FFFD is written instead: JSON must be valid UTF-8.
static std::string take_utf8(std::string& buf, bool last) {
    std::string out;
    size_t i = 0;
    while (i < buf.size()) {
        const unsigned char c = static_cast<unsigned char>(buf[i]);
        const size_t len = (c < 0x80) ? 1 : (c >= 0xC2 && c < 0xE0) ? 2 : (c >= 0xE0 && c < 0xF0) ? 3 : (c >= 0xF0 && c < 0xF5) ? 4 : 0;
        size_t k = 1;
        while (k < len && i + k < buf.size() && (static_cast<unsigned char>(buf[i + k]) & 0xC0) == 0x80) ++k;
        if (k < len && i + k == buf.size() && !last) break;
        if (len != 0 && k == len) out.append(buf, i, len);
        else out += "\xEF\xBF\xBD";
        i += k;
    }
    buf.erase(0, i);
    return out;
}

static uint32_t parse_hex4(const std::string& s, size_t i) {
    uint32_t v = 0;
    for (int k = 0; k < 4 && i + k < s.size(); ++k) {
        char c = s[i + k];
        v <<= 4;
        if      (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
        else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(10 + c - 'a');
        else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(10 + c - 'A');
    }
    return v;
}

static bool parse_jstr(const std::string& s, size_t& i, std::string& out) {
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    out.clear();
    while (i < s.size() && s[i] != '"') {
        if (s[i] == '\\' && i + 1 < s.size()) {
            char e = s[++i];
            ++i;
            switch (e) {
                case '"':  out.push_back('"');  break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/');  break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = parse_hex4(s, i);
                    i += 4;
                    if (cp >= 0xD800 && cp <= 0xDBFF && i + 6 <= s.size() && s[i] == '\\' && s[i + 1] == 'u') {
                        uint32_t lo = parse_hex4(s, i + 2);
                        i += 6;
                        cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: out.push_back(e); break;
            }
        } else {
            out.push_back(s[i++]);
        }
    }
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    return true;
}

static void skip_jval(const std::string& s, size_t& i) {
    skip_ws(s, i);
    if (i >= s.size()) return;
    if (s[i] == '"') { std::string tmp; parse_jstr(s, i, tmp); return; }
    if (s[i] == '{' || s[i] == '[') {
        int depth = 0;
        bool in_s = false;
        while (i < s.size()) {
            char c = s[i++];
            if (in_s) {
                if (c == '\\' && i < s.size()) ++i;
                else if (c == '"') in_s = false;
            } else {
                if (c == '"') in_s = true;
                else if (c == '{' || c == '[') ++depth;
                else if (c == '}' || c == ']') { if (--depth == 0) break; }
            }
        }
        return;
    }
    while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' && s[i] != ' ' && s[i] != '\n' && s[i] != '\r') ++i;
}

// Text given as a string, a list of strings, or a list of parts like {"type":"text","text":"..."}. Anything else is skipped.
static void parse_text(const std::string& s, size_t& i, std::string& out) {
    out.clear();
    if (i < s.size() && s[i] == '"') { parse_jstr(s, i, out); return; }
    if (i >= s.size() || s[i] != '[') { skip_jval(s, i); return; }
    const size_t beg = i;
    skip_jval(s, i); // one past the closing bracket
    size_t p = beg + 1;
    std::string k, v;
    bool in_part = false;
    while (p < i) {
        skip_ws(s, p);
        if (p >= i) break;
        if (s[p] == '{' && !in_part) { in_part = true; ++p; continue; }
        if (s[p] == '}') { in_part = false; ++p; continue; }
        if (s[p] != '"') { const size_t at = p; skip_jval(s, p); if (p == at) ++p; continue; }
        if (!parse_jstr(s, p, k)) break;
        if (!in_part) { out += k; continue; }
        skip_ws(s, p);
        if (p < i && s[p] == ':') ++p;
        skip_ws(s, p);
        if (k == "text" && p < i && s[p] == '"') { if (parse_jstr(s, p, v)) out += v; }
        else skip_jval(s, p);
    }
}

// ============================================================================
// HuggingFace tokenizer.json Byte-Level BPE Tokenizer (Zero External Deps)
// ============================================================================
class HfBpeTokenizer {
public:
    bool load(const std::string& path) {
        std::ifstream ifs(path);
        if (!ifs) return false;
        std::string s((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());

        // Build GPT-2 / HuggingFace ByteLevel unicode bijection (bytes 0..255 <-> printable UTF-8)
        init_byte_tables();

        // 1. Parse "added_tokens" (special tokens like <|system|>, <|user|>, <|assistant|>, <think>, ...)
        size_t at_pos = s.find("\"added_tokens\"");
        if (at_pos != std::string::npos) {
            size_t arr = s.find('[', at_pos);
            if (arr != std::string::npos) {
                size_t i = arr + 1;
                while (i < s.size()) {
                    skip_ws(s, i);
                    if (i >= s.size() || s[i] == ']') break;
                    if (s[i] == ',') { ++i; continue; }
                    if (s[i] != '{') { skip_jval(s, i); continue; }
                    ++i;
                    int32_t tid = -1;
                    std::string content;
                    bool special = false;
                    while (i < s.size()) {
                        skip_ws(s, i);
                        if (i >= s.size() || s[i] == '}') { ++i; break; }
                        if (s[i] == ',') { ++i; continue; }
                        std::string k;
                        if (!parse_jstr(s, i, k)) break;
                        skip_ws(s, i);
                        if (i < s.size() && s[i] == ':') ++i;
                        skip_ws(s, i);
                        if (k == "id") {
                            tid = std::atoi(s.c_str() + i);
                            skip_jval(s, i);
                        } else if (k == "content") {
                            parse_jstr(s, i, content);
                        } else if (k == "special") {
                            special = (s.compare(i, 4, "true") == 0);
                            skip_jval(s, i);
                        } else {
                            skip_jval(s, i);
                        }
                    }
                    if (tid >= 0 && !content.empty()) {
                        special_to_id_[content] = tid;
                        special_list_.push_back({content, tid});
                        if (tid >= static_cast<int32_t>(id_to_piece_.size())) {
                            id_to_piece_.resize(static_cast<size_t>(tid) + 1);
                            id_is_special_.resize(static_cast<size_t>(tid) + 1, false);
                            id_is_added_.resize(static_cast<size_t>(tid) + 1, false);
                        }
                        id_to_piece_[tid] = content;
                        id_is_special_[tid] = special;
                        id_is_added_[tid] = true;
                    }
                }
            }
        }
        // Sort specials longest-first for greedy matching
        std::sort(special_list_.begin(), special_list_.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

        // 2. Parse model.vocab
        size_t mpos = s.find("\"model\"");
        size_t vpos = (mpos != std::string::npos) ? s.find("\"vocab\"", mpos) : s.find("\"vocab\"");
        if (vpos == std::string::npos) return false;
        size_t i = s.find('{', vpos);
        if (i == std::string::npos) return false;
        ++i;
        while (i < s.size()) {
            skip_ws(s, i);
            if (i >= s.size() || s[i] == '}') { ++i; break; }
            if (s[i] == ',') { ++i; continue; }
            std::string tok;
            if (!parse_jstr(s, i, tok)) return false;
            skip_ws(s, i);
            if (i < s.size() && s[i] == ':') ++i;
            skip_ws(s, i);
            int32_t tid = std::atoi(s.c_str() + i);
            skip_jval(s, i);
            if (tid >= 0) {
                piece_to_id_[tok] = tid;
                if (tid >= static_cast<int32_t>(id_to_piece_.size())) {
                    id_to_piece_.resize(static_cast<size_t>(tid) + 1);
                    id_is_special_.resize(static_cast<size_t>(tid) + 1, false);
                    id_is_added_.resize(static_cast<size_t>(tid) + 1, false);
                }
                if (id_to_piece_[tid].empty()) id_to_piece_[tid] = tok;
            }
        }

        // 3. Parse model.merges (handles both ["a b", ...] and [["a","b"], ...] formats!)
        size_t mgpos = s.find("\"merges\"", vpos);
        if (mgpos != std::string::npos) {
            size_t mi = s.find('[', mgpos);
            if (mi != std::string::npos) {
                ++mi;
                int rank = 0;
                while (mi < s.size()) {
                    skip_ws(s, mi);
                    if (mi >= s.size() || s[mi] == ']') break;
                    if (s[mi] == ',') { ++mi; continue; }
                    std::string a, b;
                    if (s[mi] == '"') {
                        std::string pair;
                        if (!parse_jstr(s, mi, pair)) break;
                        size_t sp = pair.find(' ');
                        if (sp != std::string::npos) {
                            a = pair.substr(0, sp);
                            b = pair.substr(sp + 1);
                        }
                    } else if (s[mi] == '[') {
                        ++mi;
                        parse_jstr(s, mi, a);
                        skip_ws(s, mi);
                        if (mi < s.size() && s[mi] == ',') ++mi;
                        parse_jstr(s, mi, b);
                        skip_ws(s, mi);
                        if (mi < s.size() && s[mi] == ']') ++mi;
                    } else {
                        skip_jval(s, mi);
                        continue;
                    }
                    if (!a.empty() && !b.empty()) {
                        merge_rank_[a + '\0' + b] = rank++;
                    }
                }
            }
        }
        std::printf("[glm54_serve] Loaded tokenizer: vocab=%zu, merges=%zu, specials=%zu\n",
                    piece_to_id_.size(), merge_rank_.size(), special_list_.size());
        return !piece_to_id_.empty();
    }

    std::vector<int32_t> encode(const std::string& text) const {
        std::vector<int32_t> ids;
        size_t pos = 0;
        std::string plain;
        while (pos < text.size()) {
            bool matched = false;
            for (const auto& sp : special_list_) {
                if (pos + sp.first.size() <= text.size() &&
                    text.compare(pos, sp.first.size(), sp.first) == 0) {
                    if (!plain.empty()) { encode_plain(plain, ids); plain.clear(); }
                    ids.push_back(sp.second);
                    pos += sp.first.size();
                    matched = true;
                    break;
                }
            }
            if (!matched) plain.push_back(text[pos++]);
        }
        if (!plain.empty()) encode_plain(plain, ids);
        return ids;
    }

    std::string decode_token(int32_t id, bool skip_special = false) const {
        if (id < 0 || static_cast<size_t>(id) >= id_to_piece_.size()) return "";
        if (id_is_special_[id]) return skip_special ? "" : id_to_piece_[id];
        if (id_is_added_[id]) return id_to_piece_[id];
        return byte_level_decode(id_to_piece_[id]);
    }

    std::string decode(const std::vector<int32_t>& ids, bool skip_special = false) const {
        std::string out;
        for (int32_t id : ids) out += decode_token(id, skip_special);
        return out;
    }

private:
    void init_byte_tables() {
        std::vector<bool> keep(256, false);
        for (int b = 33;  b <= 126; ++b) keep[b] = true;
        for (int b = 161; b <= 172; ++b) keep[b] = true;
        for (int b = 174; b <= 255; ++b) keep[b] = true;
        int extra = 256;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = keep[b] ? static_cast<uint32_t>(b) : static_cast<uint32_t>(extra++);
            std::string u;
            append_utf8(u, cp);
            byte_to_utf8_[b] = u;
            utf8_to_byte_[u] = static_cast<uint8_t>(b);
        }
    }

    std::string byte_level_decode(const std::string& piece) const {
        std::string out;
        size_t i = 0;
        while (i < piece.size()) {
            unsigned char c = static_cast<unsigned char>(piece[i]);
            size_t len = (c < 0x80) ? 1 : ((c & 0xE0) == 0xC0 ? 2 : ((c & 0xF0) == 0xE0 ? 3 : 4));
            if (i + len > piece.size()) len = piece.size() - i;
            std::string ch = piece.substr(i, len);
            auto it = utf8_to_byte_.find(ch);
            if (it != utf8_to_byte_.end()) out.push_back(static_cast<char>(it->second));
            else out += ch;
            i += len;
        }
        return out;
    }

    void bpe_chunk(const std::string& chunk, std::vector<int32_t>& out) const {
        if (chunk.empty()) return;
        std::vector<std::string> syms;
        syms.reserve(chunk.size());
        for (unsigned char b : chunk) syms.push_back(byte_to_utf8_[b]);

        while (syms.size() >= 2) {
            int best_rank = 1 << 30;
            size_t best_idx = syms.size();
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                auto it = merge_rank_.find(syms[i] + '\0' + syms[i + 1]);
                if (it != merge_rank_.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx = i;
                }
            }
            if (best_idx == syms.size()) break;
            syms[best_idx] += syms[best_idx + 1];
            syms.erase(syms.begin() + static_cast<ptrdiff_t>(best_idx + 1));
        }
        for (const auto& sym : syms) {
            auto it = piece_to_id_.find(sym);
            if (it != piece_to_id_.end()) out.push_back(it->second);
        }
    }

    void encode_plain(const std::string& text, std::vector<int32_t>& out) const {
        // Exact GLM-5.4 / cl100k_base pre-tokenizer regex:
        // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
        auto is_letter = [](unsigned char c) { return std::isalpha(c) || c >= 0x80; };
        auto is_digit  = [](unsigned char c) { return std::isdigit(c) != 0; };
        auto is_ws     = [](unsigned char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f'; };
        auto is_nl     = [](unsigned char c) { return c == '\n' || c == '\r'; };
        const size_t n = text.size();
        size_t i = 0;
        while (i < n) {
            unsigned char c = static_cast<unsigned char>(text[i]);
            // 1. English contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d)
            if (c == '\'' && i + 1 < n) {
                char c1 = static_cast<char>(std::tolower(static_cast<unsigned char>(text[i + 1])));
                char c2 = (i + 2 < n) ? static_cast<char>(std::tolower(static_cast<unsigned char>(text[i + 2]))) : '\0';
                if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                    bpe_chunk(text.substr(i, 2), out); i += 2; continue;
                }
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    bpe_chunk(text.substr(i, 3), out); i += 3; continue;
                }
            }
            // 2. [^\r\n\p{L}\p{N}]?\p{L}+
            if (is_letter(c)) {
                size_t j = i + 1;
                while (j < n && is_letter(static_cast<unsigned char>(text[j]))) ++j;
                bpe_chunk(text.substr(i, j - i), out); i = j; continue;
            }
            if (!is_nl(c) && !is_digit(c) && i + 1 < n && is_letter(static_cast<unsigned char>(text[i + 1]))) {
                size_t j = i + 2;
                while (j < n && is_letter(static_cast<unsigned char>(text[j]))) ++j;
                bpe_chunk(text.substr(i, j - i), out); i = j; continue;
            }
            // 3. \p{N}{1,3} (NO leading space!)
            if (is_digit(c)) {
                size_t j = i + 1;
                while (j < n && j - i < 3 && is_digit(static_cast<unsigned char>(text[j]))) ++j;
                bpe_chunk(text.substr(i, j - i), out); i = j; continue;
            }
            // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
            if ((!is_ws(c) && !is_letter(c) && !is_digit(c)) ||
                (c == ' ' && i + 1 < n && !is_ws(static_cast<unsigned char>(text[i + 1])) &&
                 !is_letter(static_cast<unsigned char>(text[i + 1])) &&
                 !is_digit(static_cast<unsigned char>(text[i + 1])))) {
                size_t j = (c == ' ') ? (i + 1) : i;
                while (j < n) {
                    unsigned char cj = static_cast<unsigned char>(text[j]);
                    if (is_ws(cj) || is_letter(cj) || is_digit(cj)) break;
                    ++j;
                }
                while (j < n && is_nl(static_cast<unsigned char>(text[j]))) ++j;
                bpe_chunk(text.substr(i, j - i), out); i = j; continue;
            }
            // 5. \s*[\r\n]+ | \s+(?!\S) | \s+
            if (is_ws(c)) {
                size_t j = i;
                size_t last_nl = std::string::npos;
                while (j < n && is_ws(static_cast<unsigned char>(text[j]))) {
                    if (is_nl(static_cast<unsigned char>(text[j]))) last_nl = j;
                    ++j;
                }
                if (last_nl != std::string::npos) {
                    size_t end_nl = last_nl + 1;
                    bpe_chunk(text.substr(i, end_nl - i), out); i = end_nl; continue;
                }
                if (j < n && j - i > 1) {
                    // \s+(?!\S): leave last space for the next token!
                    bpe_chunk(text.substr(i, (j - 1) - i), out); i = j - 1; continue;
                }
                bpe_chunk(text.substr(i, j - i), out); i = j; continue;
            }
            bpe_chunk(text.substr(i, 1), out);
            ++i;
        }
    }

    std::string byte_to_utf8_[256];
    std::unordered_map<std::string, uint8_t> utf8_to_byte_;
    std::unordered_map<std::string, int32_t> piece_to_id_;
    std::unordered_map<std::string, int32_t> special_to_id_;
    std::vector<std::pair<std::string, int32_t>> special_list_;
    std::vector<std::string> id_to_piece_;
    std::vector<bool> id_is_special_;
    std::vector<bool> id_is_added_;
    std::unordered_map<std::string, int> merge_rank_;
};

// ============================================================================
// GLM-5.4 Chat Request Parser & Template Formatter
// ============================================================================
struct ChatMsg {
    std::string role;
    std::string content;
};

struct ParsedReq {
    std::string model = "GLM-5.4-NVFP4";
    std::vector<ChatMsg> messages;
    std::vector<std::string> tools_json;
    std::string prompt; // for /v1/completions
    std::string reasoning_effort = "max";
    bool stream = false;
    bool enable_thinking = true;
    glm54_sample_params_t sp{};
};

static ParsedReq parse_openai_req(const std::string& body) {
    ParsedReq r{};
    r.sp.temperature = 0.7f;
    r.sp.top_p = 0.95f;
    r.sp.top_k = 0;
    r.sp.repetition_penalty = 1.0f;
    r.sp.seed = 42;
    r.sp.max_tokens = 2048;

    size_t i = body.find('{');
    if (i == std::string::npos) return r;
    ++i;
    while (i < body.size()) {
        skip_ws(body, i);
        if (i >= body.size() || body[i] == '}') break;
        if (body[i] == ',') { ++i; continue; }
        std::string k;
        if (!parse_jstr(body, i, k)) break;
        skip_ws(body, i);
        if (i < body.size() && body[i] == ':') ++i;
        skip_ws(body, i);

        if (body.compare(i, 4, "null") == 0) skip_jval(body, i); // null means the default
        else if (k == "model")            parse_jstr(body, i, r.model);
        else if (k == "prompt")           parse_text(body, i, r.prompt);
        else if (k == "reasoning_effort") parse_jstr(body, i, r.reasoning_effort);
        else if (k == "stream")          { r.stream = (body.compare(i, 4, "true") == 0); skip_jval(body, i); }
        else if (k == "enable_thinking") { r.enable_thinking = (body.compare(i, 4, "true") == 0); skip_jval(body, i); }
        else if (k == "temperature")     { r.sp.temperature = std::strtof(body.c_str() + i, nullptr); skip_jval(body, i); }
        else if (k == "top_p")           { r.sp.top_p = std::strtof(body.c_str() + i, nullptr); skip_jval(body, i); }
        else if (k == "top_k")           { r.sp.top_k = std::atoi(body.c_str() + i); skip_jval(body, i); }
        else if (k == "repetition_penalty") { r.sp.repetition_penalty = std::strtof(body.c_str() + i, nullptr); skip_jval(body, i); }
        else if (k == "max_tokens" || k == "max_completion_tokens") {
            r.sp.max_tokens = std::max(1, std::atoi(body.c_str() + i));
            skip_jval(body, i);
        } else if (k == "seed")          { r.sp.seed = std::strtoull(body.c_str() + i, nullptr, 10); skip_jval(body, i); }
        else if (k == "messages" && i < body.size() && body[i] == '[') {
            ++i;
            while (i < body.size()) {
                skip_ws(body, i);
                if (i >= body.size() || body[i] == ']') { ++i; break; }
                if (body[i] == ',') { ++i; continue; }
                if (body[i] != '{') { const size_t at = i; skip_jval(body, i); if (i == at) ++i; continue; } // a stray '}' must not loop
                ++i;
                ChatMsg cm{};
                while (i < body.size()) {
                    skip_ws(body, i);
                    if (i >= body.size() || body[i] == '}') { ++i; break; }
                    if (body[i] == ',') { ++i; continue; }
                    std::string mk;
                    if (!parse_jstr(body, i, mk)) break;
                    skip_ws(body, i);
                    if (i < body.size() && body[i] == ':') ++i;
                    skip_ws(body, i);
                    if (mk == "role") parse_jstr(body, i, cm.role);
                    else if (mk == "content") parse_text(body, i, cm.content);
                    else skip_jval(body, i);
                }
                r.messages.push_back(std::move(cm));
            }
        } else if (k == "tools" && i < body.size() && body[i] == '[') {
            ++i;
            while (i < body.size()) {
                skip_ws(body, i);
                if (i >= body.size() || body[i] == ']') { ++i; break; }
                if (body[i] == ',') { ++i; continue; }
                if (body[i] != '{') { const size_t at = i; skip_jval(body, i); if (i == at) ++i; continue; } // a stray '}' must not loop
                size_t t_beg = i;
                skip_jval(body, i);
                std::string raw_obj = body.substr(t_beg, i - t_beg);
                // Extract inner "function":{...} if OpenAI wrapper format {"type":"function","function":{...}}
                size_t fk = raw_obj.find("\"function\"");
                if (fk != std::string::npos) {
                    size_t col = raw_obj.find(':', fk + 10);
                    if (col != std::string::npos) {
                        size_t fi = col + 1;
                        skip_ws(raw_obj, fi);
                        if (fi < raw_obj.size() && raw_obj[fi] == '{') {
                            size_t fb = fi;
                            skip_jval(raw_obj, fi);
                            raw_obj = raw_obj.substr(fb, fi - fb);
                        }
                    }
                }
                if (!raw_obj.empty()) r.tools_json.push_back(std::move(raw_obj));
            }
        } else {
            skip_jval(body, i);
        }
    }
    return r;
}

static std::string format_glm54_chat(const ParsedReq& req) {
    std::string out = "[gMASK]<sop>";
    std::string eff = "Max";
    if (req.reasoning_effort == "low") eff = "Low";
    else if (req.reasoning_effort == "high") eff = "High";
    out += "<|system|>Reasoning Effort: " + eff;
    if (!req.tools_json.empty()) {
        out += "<|system|>\n# Tools\n\n"
               "You may call one or more functions to assist with the user query.\n\n"
               "You are provided with function signatures within <tools></tools> XML tags:\n"
               "<tools>\n";
        for (const auto& tj : req.tools_json) out += tj + "\n";
        out += "</tools>\n\n"
               "For each function call, output the function name and arguments within the following XML format:\n"
               "<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value>"
               "<arg_key>{arg-key-2}</arg_key><arg_value>{arg-value-2}</arg_value>...</tool_call>";
    }
    for (const auto& m : req.messages) {
        if      (m.role == "system" || m.role == "developer") out += "<|system|>" + m.content;
        else if (m.role == "user")      out += "<|user|>" + m.content;
        else if (m.role == "assistant") out += "<|assistant|>" + m.content;
        else if (m.role == "tool")      out += "<|observation|><tool_response>" + m.content + "</tool_response>";
    }
    out += req.enable_thinking ? "<|assistant|><think>" : "<|assistant|><think></think>";
    return out;
}

// Parse <tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value></tool_call> blocks from assistant content
static void split_reasoning_and_tools(
    const std::string& raw, bool started_in_think,
    std::string& reasoning, std::string& content,
    std::vector<std::pair<std::string, std::string>>& tool_calls)
{
    std::string body = raw;
    if (started_in_think) {
        size_t end_th = body.find("</think>");
        if (end_th != std::string::npos) {
            reasoning = body.substr(0, end_th);
            body = body.substr(end_th + 8);
        } else {
            reasoning = body;
            body.clear();
        }
    }
    size_t pos = 0;
    while (pos < body.size()) {
        size_t tc = body.find("<tool_call>", pos);
        if (tc == std::string::npos) {
            content += body.substr(pos);
            break;
        }
        content += body.substr(pos, tc - pos);
        size_t end_tc = body.find("</tool_call>", tc + 11);
        if (end_tc == std::string::npos) { content += body.substr(tc); break; }
        std::string inner = body.substr(tc + 11, end_tc - (tc + 11));
        size_t first_key = inner.find("<arg_key>");
        std::string fname = inner.substr(0, first_key);
        while (!fname.empty() && (fname.back() == ' ' || fname.back() == '\n' || fname.back() == '\r')) fname.pop_back();
        std::string args = "{";
        size_t kp = first_key;
        bool first_arg = true;
        while (kp != std::string::npos) {
            size_t ke = inner.find("</arg_key>", kp + 9);
            if (ke == std::string::npos) break;
            std::string ak = inner.substr(kp + 9, ke - (kp + 9));
            size_t vb = inner.find("<arg_value>", ke + 10);
            if (vb == std::string::npos) break;
            size_t ve = inner.find("</arg_value>", vb + 11);
            if (ve == std::string::npos) break;
            std::string av = inner.substr(vb + 11, ve - (vb + 11));
            if (!first_arg) args += ",";
            first_arg = false;
            args += "\"" + json_escape(ak) + "\":\"" + json_escape(av) + "\"";
            kp = inner.find("<arg_key>", ve + 12);
        }
        args += "}";
        tool_calls.push_back({fname, args});
        pos = end_tc + 12;
    }
}

// The k-th tool call of reply `cid`, without the opening brace (a stream puts an "index" first).
static std::string tool_call_fields(const std::string& cid, size_t k, const std::pair<std::string, std::string>& tc) {
    return "\"id\":\"call_" + cid.substr(cid.rfind('-') + 1) + "_" + std::to_string(k) +
           "\",\"type\":\"function\",\"function\":{\"name\":\"" + json_escape(tc.first) +
           "\",\"arguments\":\"" + json_escape(tc.second) + "\"}}";
}

static bool send_all(int fd, const void* data, size_t n) {
    const auto* p = static_cast<const char*>(data);
    size_t sent = 0;
    while (sent < n) {
        ssize_t w = ::send(fd, p + sent, n - sent, MSG_NOSIGNAL);
        if (w <= 0) return false;
        sent += static_cast<size_t>(w);
    }
    return true;
}

static void send_json(int fd, int code, const char* status, const std::string& body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << code << " " << status << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    std::string resp = oss.str();
    send_all(fd, resp.data(), resp.size());
}

// The engine turned the request down (-2: prompt + max_tokens over the context) or failed.
static std::string engine_error_json(int rc, size_t prompt_len, int max_tokens) {
    const std::string msg = rc == -2
        ? "the prompt (" + std::to_string(prompt_len) + " tokens) plus max_tokens (" + std::to_string(max_tokens) + ") does not fit the context"
        : "engine error " + std::to_string(rc);
    return "{\"error\":{\"message\":\"" + msg + "\",\"type\":\"" + (rc == -2 ? "invalid_request_error" : "server_error") + "\"}}";
}

static void handle_client(int cfd, glm54_engine_t* eng, const HfBpeTokenizer& tok, std::mutex& eng_mu, const std::string& model_name) {
    std::string req;
    char buf[8192];
    size_t header_end = std::string::npos;
    size_t content_len = 0;
    while (true) {
        ssize_t r = ::recv(cfd, buf, sizeof(buf), 0);
        if (r <= 0) break;
        req.append(buf, static_cast<size_t>(r));
        if (header_end == std::string::npos) {
            header_end = req.find("\r\n\r\n");
            if (header_end != std::string::npos) {
                std::string hdrs = req.substr(0, header_end);
                size_t cl = hdrs.find("Content-Length:");
                if (cl == std::string::npos) cl = hdrs.find("content-length:");
                if (cl != std::string::npos) content_len = static_cast<size_t>(std::strtoull(hdrs.c_str() + cl + 15, nullptr, 10));
            }
        }
        if (header_end != std::string::npos && req.size() >= header_end + 4 + content_len) break;
    }
    if (header_end == std::string::npos) { ::close(cfd); return; }

    size_t sp1 = req.find(' ');
    size_t sp2 = (sp1 != std::string::npos) ? req.find(' ', sp1 + 1) : std::string::npos;
    if (sp1 == std::string::npos || sp2 == std::string::npos) { ::close(cfd); return; }
    std::string method = req.substr(0, sp1);
    std::string path   = req.substr(sp1 + 1, sp2 - sp1 - 1);
    std::string body   = req.substr(header_end + 4, content_len);

    if (method == "GET" && path == "/health") {
        send_json(cfd, 200, "OK", "{\"status\":\"ok\",\"engine\":\"janght-glm54\",\"model\":\"" + json_escape(model_name) + "\"}");
        ::close(cfd);
        return;
    }
    if (method == "GET" && path == "/v1/models") {
        send_json(cfd, 200, "OK",
                  "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(model_name) +
                  "\",\"object\":\"model\",\"owned_by\":\"jjang-ai\"}]}");
        ::close(cfd);
        return;
    }
    if (method == "POST" && path == "/tokenize") {
        ParsedReq pr = parse_openai_req(body);
        std::string txt = !pr.prompt.empty() ? pr.prompt : format_glm54_chat(pr);
        auto ids = tok.encode(txt);
        std::ostringstream oss;
        oss << "{\"tokens\":[";
        for (size_t k = 0; k < ids.size(); ++k) oss << (k ? "," : "") << ids[k];
        oss << "],\"count\":" << ids.size() << "}";
        send_json(cfd, 200, "OK", oss.str());
        ::close(cfd);
        return;
    }
    if (method == "POST" && (path == "/v1/chat/completions" || path == "/v1/completions")) {
        bool is_chat = (path == "/v1/chat/completions");
        ParsedReq pr = parse_openai_req(body);
        std::string full_prompt = is_chat ? format_glm54_chat(pr) : pr.prompt;
        std::vector<int32_t> prompt_ids = tok.encode(full_prompt);
        if (prompt_ids.empty()) {
            send_json(cfd, 400, "Bad Request", "{\"error\":\"empty prompt\"}");
            ::close(cfd);
            return;
        }

        std::lock_guard<std::mutex> lk(eng_mu);
        const std::string cid = "chatcmpl-glm54-" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count());

        if (pr.stream) {
            std::string shdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                               "Cache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\n"
                               "Connection: close\r\n\r\n";
            if (!send_all(cfd, shdr.data(), shdr.size())) { ::close(cfd); return; }

            struct StreamCtx {
                int cfd;
                const HfBpeTokenizer* tok;
                std::string cid;
                std::string model;
                bool is_chat;
                bool in_think;
                bool client_gone;
                std::string partial; // bytes of a character split across tokens
                std::string held; // answer text that may be, or is, an unfinished <tool_call> block
                size_t n_tools;
            } sctx{cfd, &tok, cid, model_name, is_chat, is_chat && pr.enable_thinking, false, {}, {}, 0};

            auto cb = [](int32_t tid, int fin, void* u) -> int {
                auto* ctx = static_cast<StreamCtx*>(u);
                if (ctx->client_gone) return 1;
                ctx->partial += ctx->tok->decode_token(tid, true);
                std::string piece = take_utf8(ctx->partial, fin != 0);
                if (!piece.empty() || (fin && !ctx->held.empty())) {
                    if (ctx->is_chat) {
                        std::string r_part, c_part;
                        if (ctx->in_think) {
                            size_t e = piece.find("</think>");
                            if (e != std::string::npos) {
                                r_part = piece.substr(0, e);
                                c_part = piece.substr(e + 8);
                                ctx->in_think = false;
                            } else {
                                r_part = piece;
                            }
                        } else {
                            c_part = piece;
                        }
                        // Hold a <tool_call> back until it is complete, then send it as tool_calls instead of text.
                        std::string calls;
                        ctx->held += c_part;
                        c_part.clear();
                        while (!ctx->held.empty()) {
                            static const std::string kOpen = "<tool_call>", kClose = "</tool_call>";
                            size_t at = ctx->held.find(kOpen);
                            if (at == std::string::npos) {
                                at = ctx->held.size();
                                for (size_t n = std::min(at, kOpen.size() - 1); n > 0 && !fin; --n) {
                                    if (ctx->held.compare(at - n, n, kOpen, 0, n) == 0) { at -= n; break; }
                                }
                                c_part += ctx->held.substr(0, at);
                                ctx->held.erase(0, at);
                                break;
                            }
                            c_part += ctx->held.substr(0, at);
                            ctx->held.erase(0, at);
                            const size_t end = ctx->held.find(kClose);
                            if (end == std::string::npos) {
                                if (fin) { c_part += ctx->held; ctx->held.clear(); }
                                break;
                            }
                            std::string reasoning, content;
                            std::vector<std::pair<std::string, std::string>> tcs;
                            split_reasoning_and_tools(ctx->held.substr(0, end + kClose.size()), false, reasoning, content, tcs);
                            ctx->held.erase(0, end + kClose.size());
                            for (const auto& tc : tcs) {
                                if (!calls.empty()) calls += ",";
                                calls += "{\"index\":" + std::to_string(ctx->n_tools) + "," + tool_call_fields(ctx->cid, ctx->n_tools, tc);
                                ++ctx->n_tools;
                            }
                        }
                        std::string delta;
                        if (!r_part.empty()) delta += "\"reasoning_content\":\"" + json_escape(r_part) + "\"";
                        if (!c_part.empty()) {
                            if (!delta.empty()) delta += ",";
                            delta += "\"content\":\"" + json_escape(c_part) + "\"";
                        }
                        if (!calls.empty()) {
                            if (!delta.empty()) delta += ",";
                            delta += "\"tool_calls\":[" + calls + "]";
                        }
                        if (!delta.empty()) {
                            std::string ev = "data: {\"id\":\"" + ctx->cid + "\",\"object\":\"chat.completion.chunk\",\"model\":\"" +
                                             json_escape(ctx->model) + "\",\"choices\":[{\"index\":0,\"delta\":{" + delta +
                                             "},\"finish_reason\":null}]}\n\n";
                            if (!send_all(ctx->cfd, ev.data(), ev.size())) { ctx->client_gone = true; return 1; }
                        }
                    } else {
                        std::string ev = "data: {\"id\":\"" + ctx->cid + "\",\"object\":\"text_completion\",\"model\":\"" +
                                         json_escape(ctx->model) + "\",\"choices\":[{\"index\":0,\"text\":\"" +
                                         json_escape(piece) + "\",\"finish_reason\":null}]}\n\n";
                        if (!send_all(ctx->cfd, ev.data(), ev.size())) { ctx->client_gone = true; return 1; }
                    }
                }
                if (fin) {
                    const std::string fr = ctx->n_tools ? "tool_calls" : (glm54::is_eos_token(tid) ? "stop" : "length");
                    std::string fin_ev = ctx->is_chat
                        ? ("data: {\"id\":\"" + ctx->cid + "\",\"object\":\"chat.completion.chunk\",\"model\":\"" +
                           json_escape(ctx->model) + "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" + fr + "\"}]}\n\ndata: [DONE]\n\n")
                        : ("data: {\"id\":\"" + ctx->cid + "\",\"object\":\"text_completion\",\"model\":\"" +
                           json_escape(ctx->model) + "\",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"" + fr + "\"}]}\n\ndata: [DONE]\n\n");
                    send_all(ctx->cfd, fin_ev.data(), fin_ev.size());
                }
                return 0;
            };
            glm54_gen_stats_t st{};
            const int rc = glm54_engine_generate(eng, prompt_ids.data(), prompt_ids.size(), &pr.sp, cb, &sctx, &st);
            if (rc < 0 && !sctx.client_gone) {
                const std::string ev = "data: " + engine_error_json(rc, prompt_ids.size(), pr.sp.max_tokens) + "\n\ndata: [DONE]\n\n";
                send_all(cfd, ev.data(), ev.size());
            }
        } else {
            std::vector<int32_t> out_ids;
            auto cb = [](int32_t tid, int, void* u) -> int {
                static_cast<std::vector<int32_t>*>(u)->push_back(tid);
                return 0;
            };
            glm54_gen_stats_t st{};
            const int rc = glm54_engine_generate(eng, prompt_ids.data(), prompt_ids.size(), &pr.sp, cb, &out_ids, &st);
            if (rc < 0) {
                send_json(cfd, rc == -2 ? 400 : 500, rc == -2 ? "Bad Request" : "Internal Server Error",
                          engine_error_json(rc, prompt_ids.size(), pr.sp.max_tokens));
                ::close(cfd);
                return;
            }
            std::string raw = tok.decode(out_ids, true);
            std::string text = take_utf8(raw, true);

            if (is_chat) {
                std::string reasoning, content;
                std::vector<std::pair<std::string, std::string>> tcs;
                split_reasoning_and_tools(text, pr.enable_thinking, reasoning, content, tcs);
                std::ostringstream oss;
                oss << "{\"id\":\"" << cid << "\",\"object\":\"chat.completion\",\"model\":\"" << json_escape(model_name)
                    << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"" << json_escape(content) << "\"";
                if (!reasoning.empty()) oss << ",\"reasoning_content\":\"" << json_escape(reasoning) << "\"";
                if (!tcs.empty()) {
                    oss << ",\"tool_calls\":[";
                    for (size_t k = 0; k < tcs.size(); ++k) {
                        if (k) oss << ",";
                        oss << "{" << tool_call_fields(cid, k, tcs[k]);
                    }
                    oss << "]";
                }
                const char* fr = !tcs.empty() ? "tool_calls"
                    : ((static_cast<int>(st.generated_tokens) >= pr.sp.max_tokens &&
                        (out_ids.empty() || !glm54::is_eos_token(out_ids.back()))) ? "length" : "stop");
                oss << "},\"finish_reason\":\"" << fr << "\"}],\"usage\":{\"prompt_tokens\":"
                    << st.prompt_tokens << ",\"completion_tokens\":" << st.generated_tokens
                    << ",\"total_tokens\":" << (st.prompt_tokens + st.generated_tokens)
                    << ",\"cached_tokens\":" << st.cached_tokens << "}}";
                send_json(cfd, 200, "OK", oss.str());
            } else {
                std::ostringstream oss;
                const char* fr = (static_cast<int>(st.generated_tokens) >= pr.sp.max_tokens &&
                    (out_ids.empty() || !glm54::is_eos_token(out_ids.back()))) ? "length" : "stop";
                oss << "{\"id\":\"" << cid << "\",\"object\":\"text_completion\",\"model\":\"" << json_escape(model_name)
                    << "\",\"choices\":[{\"index\":0,\"text\":\"" << json_escape(text)
                    << "\",\"finish_reason\":\"" << fr << "\"}],\"usage\":{\"prompt_tokens\":" << st.prompt_tokens
                    << ",\"completion_tokens\":" << st.generated_tokens
                    << ",\"total_tokens\":" << (st.prompt_tokens + st.generated_tokens) << "}}";
                send_json(cfd, 200, "OK", oss.str());
            }
        }
        ::close(cfd);
        return;
    }

    send_json(cfd, 404, "Not Found", "{\"error\":\"not found\"}");
    ::close(cfd);
}

} // namespace
} // namespace glm54::serve

int main(int argc, char** argv) {
    using namespace glm54::serve;
    signal(SIGINT, sig_handler);
    signal(SIGTERM, sig_handler);

    glm54_config_t cfg{};
    cfg.abi_version         = GLM54_CAPI_VERSION;
    cfg.rank                = 0;
    cfg.world_size          = 4;
    cfg.max_ctx_len         = 16384;
    cfg.mtp_draft_steps     = 3;
    cfg.enable_prefix_cache = 1;
    cfg.enable_vision       = 0;
    cfg.enable_cuda_graphs  = 1;
    cfg.force_w4a4_decode   = 0;
    cfg.enable_fp8_attn     = 1;
    cfg.enable_dcp          = 2;

    std::string pack_path, dflash2_path, peers, verbs, tok_path;
    std::string host = "0.0.0.0";
    std::string model_name = "RadixArk/GLM-5.4-NVFP4";
    int port = 8080;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? std::string(argv[++i]) : std::string(); };
        if      (a == "--pack")       pack_path = next();
        else if (a == "--dflash2")    dflash2_path = next();
        else if (a == "--peers")      peers = next();
        else if (a == "--verbs")      verbs = next();
        else if (a == "--tokenizer")  tok_path = next();
        else if (a == "--tp")         cfg.world_size = static_cast<uint32_t>(std::atoi(next().c_str()));
        else if (a == "--max-ctx")    cfg.max_ctx_len = static_cast<uint32_t>(std::atoi(next().c_str()));
        else if (a == "--mtp")        cfg.mtp_draft_steps = static_cast<uint32_t>(std::atoi(next().c_str()));
        else if (a == "--host")       host = next();
        else if (a == "--port")       port = std::atoi(next().c_str());
        else if (a == "--model-name") model_name = next();
        else if (a == "--vision")     cfg.enable_vision = 1;
        else if (a == "--w4a4")       cfg.force_w4a4_decode = 1;
        else if (a == "--fp8-attn")   cfg.enable_fp8_attn = 1;
        else if (a == "--bf16-attn")  cfg.enable_fp8_attn = 0;
        else if (a == "--cuda-graphs") cfg.enable_cuda_graphs = 1;
        else if (a == "--no-graphs")  cfg.enable_cuda_graphs = 0;
        else if (a == "--dcp")        cfg.enable_dcp = 1;
        else if (a == "--no-dcp")     cfg.enable_dcp = 0;
        else if (a == "-h" || a == "--help") {
            std::printf("Usage: glm54_serve --pack <rank0.glm54> --tokenizer <tokenizer.json> "
                        "[--tp 4] [--peers ip0:p,ip1:p,ip2:p,ip3:p] [--max-ctx 16384] [--mtp 0] "
                        "[--dcp|--no-dcp] [--fp8-attn|--bf16-attn] [--cuda-graphs|--no-graphs] "
                        "[--dflash2 <path>] [--host 0.0.0.0] [--port 8080]\n");
            return 0;
        }
    }
    if (pack_path.empty() || tok_path.empty()) {
        std::fprintf(stderr, "glm54_serve: --pack and --tokenizer are required\n");
        return 1;
    }
    cfg.pack_path         = pack_path.c_str();
    cfg.dflash2_pack_path = dflash2_path.empty() ? nullptr : dflash2_path.c_str();
    cfg.peers             = peers.empty() ? nullptr : peers.c_str();
    cfg.verbs             = verbs.empty() ? nullptr : verbs.c_str();

    HfBpeTokenizer tok;
    if (!tok.load(tok_path)) {
        std::fprintf(stderr, "glm54_serve: failed loading tokenizer %s\n", tok_path.c_str());
        return 1;
    }
    glm54_engine_t* eng = nullptr;
    if (glm54_engine_open(&cfg, &eng) != 0) return 1;

    int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    int yes = 1;
    ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    ::inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
    if (::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || ::listen(lfd, 64) != 0) {
        std::fprintf(stderr, "glm54_serve: bind/listen %s:%d failed\n", host.c_str(), port);
        glm54_engine_close(eng);
        return 1;
    }
    std::printf("[glm54_serve] Listening on http://%s:%d (OpenAI /v1/chat/completions, /v1/models, /health)\n",
                host.c_str(), port);
    std::fflush(stdout);

    std::mutex eng_mu;
    while (!g_stop.load()) {
        sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        int cfd = ::accept(lfd, reinterpret_cast<sockaddr*>(&cli), &clen);
        if (cfd < 0) continue;
        ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &yes, sizeof(yes));
        handle_client(cfd, eng, tok, eng_mu, model_name);
    }

    ::close(lfd);
    glm54_engine_close(eng);
    return 0;
}
