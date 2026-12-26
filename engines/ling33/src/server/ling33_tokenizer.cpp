// ============================================================================
// ling33_tokenizer.cpp — Zero-Dependency ByteLevel BPE + O(N) SpecialTokenTrie
//                        + Exact Ling-3.3 Bailing V3 Chat Template
// ============================================================================

#include "ling33_server.h"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace fs = std::filesystem;

namespace ling33 {
namespace {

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

static void skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
}

static bool parse_jstr(const std::string& s, size_t& i, std::string& out) {
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    out.clear();
    while (i < s.size() && s[i] != '"') {
        if (s[i] == '\\' && i + 1 < s.size()) {
            char e = s[++i]; ++i;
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
                    uint32_t cp = parse_hex4(s, i); i += 4;
                    if (cp >= 0xD800 && cp <= 0xDBFF && i + 6 <= s.size() && s[i] == '\\' && s[i + 1] == 'u') {
                        uint32_t lo = parse_hex4(s, i + 2);
                        if (lo >= 0xDC00 && lo <= 0xDFFF) { cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00)); i += 6; }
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
    if (i < s.size() && s[i] == '"') { ++i; return true; }
    return false;
}

static bool skip_jval(const std::string& s, size_t& i) {
    skip_ws(s, i);
    if (i >= s.size()) return false;
    if (s[i] == '"') { std::string tmp; return parse_jstr(s, i, tmp); }
    if (s[i] == '{' || s[i] == '[') {
        int d = 0; bool in_s = false;
        while (i < s.size()) {
            char c = s[i++];
            if (in_s) {
                if (c == '\\') { if (i >= s.size()) return false; ++i; }
                else if (c == '"') in_s = false;
            } else {
                if (c == '"') in_s = true;
                else if (c == '{' || c == '[') ++d;
                else if (c == '}' || c == ']') { if (--d <= 0) return true; }
            }
        }
        return false;
    }
    const size_t start = i;
    while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' && s[i] != ' ' && s[i] != '\n' && s[i] != '\r') ++i;
    return i > start;
}

struct ByteLevelTables {
    std::string byte_to_utf8[256];
    std::unordered_map<std::string, uint8_t> utf8_to_byte;
    ByteLevelTables() {
        bool pr[256]{};
        for (int b = 33; b <= 126; ++b) pr[b] = true;
        for (int b = 161; b <= 172; ++b) pr[b] = true;
        for (int b = 174; b <= 255; ++b) pr[b] = true;
        int ex = 256;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = pr[b] ? static_cast<uint32_t>(b) : static_cast<uint32_t>(ex++);
            std::string u; append_utf8(u, cp);
            byte_to_utf8[b] = u;
            utf8_to_byte[u] = static_cast<uint8_t>(b);
        }
    }
};
static const ByteLevelTables& bl_tables() { static const ByteLevelTables t; return t; }

static inline uint64_t hash_pair(int32_t a, int32_t b) noexcept {
    return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) | static_cast<uint32_t>(b);
}

static bool is_alnum_ascii(unsigned char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
}
static bool is_letter(unsigned char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }
static bool is_digit(unsigned char c)  { return (c >= '0' && c <= '9'); }
static bool is_punct(unsigned char c)  { return (c >= 33 && c <= 126) && !is_alnum_ascii(c); }

static std::vector<std::string> pretokenize_plain(const std::string& text) {
    std::vector<std::string> out;
    const size_t n = text.size();
    size_t i = 0;
    while (i < n) {
        unsigned char c = static_cast<unsigned char>(text[i]);
        if (is_digit(c)) {
            size_t j = i;
            while (j < n && j - i < 3 && is_digit(static_cast<unsigned char>(text[j]))) ++j;
            out.push_back(text.substr(i, j - i)); i = j; continue;
        }
        if (c == '\r' || c == '\n') {
            size_t j = i;
            while (j < n && (text[j] == '\r' || text[j] == '\n')) ++j;
            out.push_back(text.substr(i, j - i)); i = j; continue;
        }
        if (c == ' ' && i + 1 < n && is_letter(static_cast<unsigned char>(text[i + 1]))) {
            size_t j = i + 2;
            while (j < n && is_letter(static_cast<unsigned char>(text[j]))) ++j;
            out.push_back(text.substr(i, j - i)); i = j; continue;
        }
        if (is_letter(c)) {
            size_t j = i + 1;
            while (j < n && is_letter(static_cast<unsigned char>(text[j]))) ++j;
            out.push_back(text.substr(i, j - i)); i = j; continue;
        }
        if (c == ' ' && i + 1 < n && is_punct(static_cast<unsigned char>(text[i + 1]))) {
            size_t j = i + 2;
            while (j < n && is_punct(static_cast<unsigned char>(text[j]))) ++j;
            out.push_back(text.substr(i, j - i)); i = j; continue;
        }
        if (is_punct(c)) {
            size_t j = i + 1;
            while (j < n && is_punct(static_cast<unsigned char>(text[j]))) ++j;
            out.push_back(text.substr(i, j - i)); i = j; continue;
        }
        if (c == ' ' || c == '\t') {
            size_t j = i + 1;
            while (j < n && (text[j] == ' ' || text[j] == '\t')) ++j;
            if (j < n && j - i > 1 && text[j - 1] == ' ' &&
                (is_letter(static_cast<unsigned char>(text[j])) || is_punct(static_cast<unsigned char>(text[j])))) --j;
            out.push_back(text.substr(i, j - i)); i = j; continue;
        }
        size_t j = i;
        while (j < n && static_cast<unsigned char>(text[j]) >= 0x80) {
            unsigned char b = static_cast<unsigned char>(text[j]);
            size_t clen = (b < 0xE0) ? 2 : ((b < 0xF0) ? 3 : 4);
            j = std::min(n, j + clen);
        }
        if (j == i) ++j;
        out.push_back(text.substr(i, j - i)); i = j;
    }
    return out;
}

static std::string decode_bytelevel_piece(const std::string& p) {
    const auto& bl = bl_tables();
    std::string out;
    out.reserve(p.size());
    size_t i = 0;
    while (i < p.size()) {
        unsigned char b = static_cast<unsigned char>(p[i]);
        size_t clen = (b < 0x80) ? 1 : ((b < 0xE0) ? 2 : ((b < 0xF0) ? 3 : 4));
        if (i + clen > p.size()) clen = 1;
        std::string ch = p.substr(i, clen);
        auto it = bl.utf8_to_byte.find(ch);
        if (it != bl.utf8_to_byte.end()) out.push_back(static_cast<char>(it->second));
        else out += ch;
        i += clen;
    }
    return out;
}

} // namespace

bool Tokenizer::load(const std::string& model_or_pack_dir, std::string* err) {
    std::string path = model_or_pack_dir;
    if (fs::is_directory(path)) path += "/tokenizer.json";
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) { if (err) *err = "Cannot open " + path; return false; }
    std::ostringstream ss; ss << ifs.rdbuf();
    const std::string s = ss.str();

    // Refuse truncated / incomplete tokenizer.json (PR #159 / #162 parity)
    {
        size_t p = 0;
        skip_ws(s, p);
        if (p >= s.size() || s[p] != '{' || !skip_jval(s, p)) {
            if (err) *err = "Incomplete tokenizer.json: " + path;
            return false;
        }
        skip_ws(s, p);
        if (p != s.size()) {
            if (err) *err = "Trailing garbage in tokenizer.json: " + path;
            return false;
        }
    }

    id_to_piece_.assign(kVocab, "");
    is_special_.assign(kVocab, 0);
    piece_to_id_.clear();
    merge_ranks_.clear();
    special_trie_.clear();
    special_trie_.push_back(TrieNode{});

    auto insert_trie = [&](const std::string& tok, int32_t id) {
        int cur = 0;
        for (unsigned char b : tok) {
            auto it = special_trie_[cur].next.find(b);
            if (it == special_trie_[cur].next.end()) {
                int nxt = static_cast<int>(special_trie_.size());
                special_trie_[cur].next[b] = nxt;
                special_trie_.push_back(TrieNode{});
                cur = nxt;
            } else {
                cur = it->second;
            }
        }
        special_trie_[cur].token_id = id;
    };

    // 1. Parse added_tokens
    if (size_t ap = s.find("\"added_tokens\""); ap != std::string::npos) {
        size_t i = s.find('[', ap);
        if (i != std::string::npos) {
            ++i;
            while (i < s.size()) {
                skip_ws(s, i);
                if (i >= s.size() || s[i] == ']') break;
                if (s[i] == ',') { ++i; continue; }
                if (s[i] != '{') break;
                ++i;
                int32_t id = -1; std::string content; bool special = false;
                while (i < s.size()) {
                    skip_ws(s, i);
                    if (s[i] == '}') { ++i; break; }
                    if (s[i] == ',') { ++i; continue; }
                    std::string k; if (!parse_jstr(s, i, k)) break;
                    skip_ws(s, i); if (i < s.size() && s[i] == ':') ++i;
                    skip_ws(s, i);
                    if (k == "id") {
                        char* end = nullptr;
                        id = static_cast<int32_t>(std::strtol(s.c_str() + i, &end, 10));
                        i = static_cast<size_t>(end - s.c_str());
                    } else if (k == "content") {
                        parse_jstr(s, i, content);
                    } else if (k == "special") {
                        special = (s.compare(i, 4, "true") == 0);
                        skip_jval(s, i);
                    } else skip_jval(s, i);
                }
                if (id >= 0 && !content.empty()) {
                    if (id >= static_cast<int32_t>(id_to_piece_.size())) {
                        id_to_piece_.resize(id + 1); is_special_.resize(id + 1, 0);
                    }
                    id_to_piece_[id] = content;
                    piece_to_id_[content] = id;
                    is_special_[id] = (special || id >= 156892) ? 1 : 0;
                    insert_trie(content, id);
                }
            }
        }
    }

    // 2. Parse model.vocab
    size_t mp = s.find("\"model\"");
    size_t vp = (mp != std::string::npos) ? s.find("\"vocab\"", mp) : std::string::npos;
    if (vp == std::string::npos) { if (err) *err = "Missing model.vocab"; return false; }
    size_t i = s.find('{', vp);
    if (i == std::string::npos) return false;
    ++i;
    while (i < s.size()) {
        skip_ws(s, i);
        if (i >= s.size() || s[i] == '}') { ++i; break; }
        if (s[i] == ',') { ++i; continue; }
        std::string tok; if (!parse_jstr(s, i, tok)) break;
        skip_ws(s, i); if (i < s.size() && s[i] == ':') ++i;
        skip_ws(s, i);
        char* end = nullptr;
        int32_t id = static_cast<int32_t>(std::strtol(s.c_str() + i, &end, 10));
        i = static_cast<size_t>(end - s.c_str());
        if (id >= 0) {
            if (id >= static_cast<int32_t>(id_to_piece_.size())) {
                id_to_piece_.resize(id + 1); is_special_.resize(id + 1, 0);
            }
            piece_to_id_.emplace(tok, id);
            if (id_to_piece_[id].empty()) id_to_piece_[id] = std::move(tok);
        }
    }

    // 3. Parse model.merges (handles both ["a","b"] and "a b")
    size_t mgp = s.find("\"merges\"", i);
    if (mgp != std::string::npos) {
        size_t j = s.find('[', mgp);
        if (j != std::string::npos) {
            ++j; int rank = 0;
            merge_ranks_.reserve(200000);
            while (j < s.size()) {
                skip_ws(s, j);
                if (j >= s.size() || s[j] == ']') break;
                if (s[j] == ',') { ++j; continue; }
                std::string a, b;
                if (s[j] == '[') {
                    ++j;
                    if (!parse_jstr(s, j, a)) break;
                    skip_ws(s, j); if (j < s.size() && s[j] == ',') ++j;
                    if (!parse_jstr(s, j, b)) break;
                    skip_ws(s, j); if (j < s.size() && s[j] == ']') ++j;
                } else if (s[j] == '"') {
                    std::string pair;
                    if (!parse_jstr(s, j, pair)) break;
                    size_t sp = pair.find(' ');
                    if (sp != std::string::npos) { a = pair.substr(0, sp); b = pair.substr(sp + 1); }
                } else break;
                auto ia = piece_to_id_.find(a), ib = piece_to_id_.find(b);
                if (ia != piece_to_id_.end() && ib != piece_to_id_.end()) {
                    merge_ranks_.emplace(hash_pair(ia->second, ib->second), rank++);
                }
            }
        }
    }

    // Pre-decode non-special vocab pieces to raw UTF-8 strings for fast decode & JSON FSM!
    for (size_t id = 0; id < id_to_piece_.size(); ++id) {
        if (!is_special_[id] && !id_to_piece_[id].empty()) {
            id_to_piece_[id] = decode_bytelevel_piece(id_to_piece_[id]);
        }
    }

    return true;
}

bool Tokenizer::is_special(int32_t id) const noexcept {
    return id >= 0 && id < static_cast<int32_t>(is_special_.size()) && is_special_[id] != 0;
}

void Tokenizer::bpe_encode_chunk(const std::string& chunk, std::vector<int32_t>& out) const {
    const auto& bl = bl_tables();
    for (const auto& piece : pretokenize_plain(chunk)) {
        if (piece.empty()) continue;
        std::vector<int32_t> syms;
        syms.reserve(piece.size());
        for (unsigned char b : piece) {
            auto it = piece_to_id_.find(bl.byte_to_utf8[b]);
            if (it != piece_to_id_.end()) syms.push_back(it->second);
        }
        while (syms.size() > 1) {
            int best_rank = INT_MAX;
            size_t best_pos = std::string::npos;
            for (size_t k = 0; k + 1 < syms.size(); ++k) {
                auto it = merge_ranks_.find(hash_pair(syms[k], syms[k + 1]));
                if (it != merge_ranks_.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_pos = k;
                }
            }
            if (best_pos == std::string::npos) break;
            // Re-encode merged raw piece to byte-level string to look up merged ID
            std::string merged_raw = id_to_piece_[syms[best_pos]] + id_to_piece_[syms[best_pos + 1]];
            std::string bl_str;
            for (unsigned char b : merged_raw) bl_str += bl.byte_to_utf8[b];
            auto mit = piece_to_id_.find(bl_str);
            if (mit == piece_to_id_.end()) break;
            syms[best_pos] = mit->second;
            syms.erase(syms.begin() + static_cast<ptrdiff_t>(best_pos + 1));
        }
        out.insert(out.end(), syms.begin(), syms.end());
    }
}

std::vector<int32_t> Tokenizer::encode(const std::string& text) const {
    std::vector<int32_t> out;
    const size_t n = text.size();
    size_t plain_start = 0;
    size_t i = 0;
    // O(N) single-pass SpecialTokenTrie scan (zero BPE DoS!)
    while (i < n) {
        int cur = 0;
        int32_t best_id = -1;
        size_t best_end = i;
        size_t j = i;
        while (j < n) {
            auto it = special_trie_[cur].next.find(static_cast<unsigned char>(text[j]));
            if (it == special_trie_[cur].next.end()) break;
            cur = it->second;
            ++j;
            if (special_trie_[cur].token_id >= 0) {
                best_id = special_trie_[cur].token_id;
                best_end = j;
            }
        }
        if (best_id >= 0) {
            if (i > plain_start) bpe_encode_chunk(text.substr(plain_start, i - plain_start), out);
            out.push_back(best_id);
            i = best_end;
            plain_start = i;
        } else {
            ++i;
        }
    }
    if (n > plain_start) bpe_encode_chunk(text.substr(plain_start, n - plain_start), out);
    return out;
}

std::string Tokenizer::decode_token(int32_t id) const {
    if (id < 0 || id >= static_cast<int32_t>(id_to_piece_.size())) return "";
    return id_to_piece_[id];
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
    std::string out;
    for (int32_t id : ids) {
        if (skip_special && is_special(id)) continue;
        out += decode_token(id);
    }
    return out;
}

std::string Tokenizer::format_chat(
    const std::vector<ChatMessage>& messages,
    const std::string& tools_json,
    bool add_generation_prompt,
    bool enable_thinking) const
{
    std::string out = "<role>SYSTEM</role>";
    size_t start_idx = 0;
    bool has_think_instr = false;
    if (!messages.empty() && messages[0].role == "system") {
        const auto& sc = messages[0].content;
        if (sc.find("detailed thinking on") != std::string::npos ||
            sc.find("detailed thinking off") != std::string::npos) {
            has_think_instr = true;
        }
        out += sc;
        if ((!tools_json.empty() || !has_think_instr) && !sc.empty() && sc.back() != '\n') out.push_back('\n');
        start_idx = 1;
    }
    if (!tools_json.empty()) {
        out += "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
               "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
            + tools_json +
            "\n</tools>\n\nIf none of the functions can be used, point it out. If the given question lacks the parameters required by the function, also point it out.\n"
            "If you need to use a function, for each function call, output the function name and arguments within the following XML format:\n"
            "<tool_call>{function-name}\n<arg_key>{arg-key-1}</arg_key>\n<arg_value>{arg-value-1}</arg_value>\n...\n</tool_call>\n";
    }
    if (!has_think_instr) {
        out += enable_thinking ? "detailed thinking on" : "detailed thinking off";
    }
    out += "<|role_end|>";

    for (size_t i = start_idx; i < messages.size(); ++i) {
        const auto& m = messages[i];
        if (m.role == "user") {
            out += "<role>HUMAN</role>" + m.content + "<|role_end|>";
        } else if (m.role == "assistant") {
            out += "<role>ASSISTANT</role>\n<think>" + m.reasoning_content + "</think>" + m.content;
            if (!m.tool_calls_raw.empty()) out += "\n" + m.tool_calls_raw;
            out += "<|role_end|>";
        } else if (m.role == "tool") {
            out += "<role>OBSERVATION</role>\n<tool_response>\n" + m.content + "\n</tool_response><|role_end|>";
        } else {
            out += "<role>" + m.role + "</role>" + m.content + "<|role_end|>";
        }
    }

    if (add_generation_prompt) {
        out += enable_thinking ? "<role>ASSISTANT</role>\n<think>" : "<role>ASSISTANT</role>\n<think></think>";
    }
    return out;
}

} // namespace ling33
