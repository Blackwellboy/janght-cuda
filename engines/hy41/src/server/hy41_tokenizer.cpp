// ============================================================================
// hy41_tokenizer.cpp — Zero-Dependency HuggingFace ByteLevel BPE Tokenizer
//                      + Exact Hy4.1 Chat Template & Think/Tool-Call Parser
// ============================================================================

#include "hy41_server.h"
#include "hy41_chat_tools.h"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <queue>
#include <sstream>
#include <unordered_map>

#include "hy41_unicode.h"

namespace hy41::server {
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
                        if (lo >= 0xDC00 && lo <= 0xDFFF) {
                            cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            i += 6;
                        }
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
        int d = 0;
        bool in_s = false;
        while (i < s.size()) {
            char c = s[i++];
            if (in_s) {
                if (c == '\\') ++i;
                else if (c == '"') in_s = false;
            } else {
                if (c == '"') in_s = true;
                else if (c == '{' || c == '[') ++d;
                else if (c == '}' || c == ']') { if (--d <= 0) break; }
            }
        }
        return d == 0;
    }
    while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' && s[i] != ' ' && s[i] != '\n' && s[i] != '\r') ++i;
    return true;
}

struct ByteLevelTables {
    std::string byte_to_utf8[256];
    std::unordered_map<std::string, uint8_t> utf8_to_byte;

    ByteLevelTables() {
        bool printable[256]{};
        for (int b = 33; b <= 126; ++b) printable[b] = true;
        for (int b = 161; b <= 172; ++b) printable[b] = true;
        for (int b = 174; b <= 255; ++b) printable[b] = true;
        int extra = 256;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = printable[b] ? static_cast<uint32_t>(b) : static_cast<uint32_t>(extra++);
            std::string u;
            append_utf8(u, cp);
            byte_to_utf8[b] = u;
            utf8_to_byte[u] = static_cast<uint8_t>(b);
        }
    }
};

static const ByteLevelTables& bl_tables() {
    static const ByteLevelTables t;
    return t;
}

static uint8_t char_kind(uint32_t cp) {
    if (cp < 0x80) {
        if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return kLetter;
        if (cp >= '0' && cp <= '9') return kNumber;
        return cp > 32 && cp < 127 ? kPunct : kOther;
    }
    const auto* it = std::upper_bound(std::begin(kCharRanges), std::end(kCharRanges), cp,
                                      [](uint32_t c, const CharRange& r) { return c < r.first; });
    return it != std::begin(kCharRanges) && cp <= it[-1].last ? it[-1].kind : static_cast<uint8_t>(kOther);
}

static bool is_space(uint32_t cp) {
    return (cp >= 9 && cp <= 13) || cp == ' ' || cp == 0x85 || cp == 0xA0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) ||
           cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

// The three Split rules of Hy4.1's tokenizer.json, one after the other:
//   1. \p{N}{1,3}
//   2. [一-龥\u3040-ゟ゠-ヿ]+
//   3. [!-/:-@\[-`{-~][A-Za-z]+ | [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+ | ?[\p{P}\p{S}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
static std::vector<std::string> pretokenize_plain(const std::string& text) {
    struct Char { uint32_t cp; size_t at; uint8_t kind; };
    std::vector<Char> ch;
    ch.reserve(text.size() + 1);
    for (size_t i = 0; i < text.size();) {
        const auto b = static_cast<unsigned char>(text[i]);
        size_t len = b < 0x80 ? 1 : b >= 0xF0 ? 4 : b >= 0xE0 ? 3 : b >= 0xC0 ? 2 : 1;
        uint32_t cp = len == 1 ? b : b & (0x7F >> len);
        for (size_t k = 1; k < len; ++k) {
            const auto c = i + k < text.size() ? static_cast<unsigned char>(text[i + k]) : 0;
            if ((c & 0xC0) != 0x80) { len = 1; break; }
            cp = cp << 6 | (c & 0x3F);
        }
        if (len == 1 && b >= 0x80) cp = 0xFFFD; // a stray byte, kept as it is
        ch.push_back({cp, i, char_kind(cp)});
        i += len;
    }
    const size_t n = ch.size();
    ch.push_back({0, text.size(), kOther});

    std::vector<std::string> out;
    auto add = [&](size_t from, size_t to) {
        if (to > from) out.push_back(text.substr(ch[from].at, ch[to].at - ch[from].at));
    };
    auto cjk = [&](size_t i) {
        return (ch[i].cp >= 0x4E00 && ch[i].cp <= 0x9FA5) || (ch[i].cp >= 0x3040 && ch[i].cp <= 0x30FF);
    };
    auto newline = [&](size_t i) { return ch[i].cp == '\r' || ch[i].cp == '\n'; };
    auto word = [&](size_t i) { return ch[i].kind == kLetter || ch[i].kind == kMark; };

    // Rule 3 at position i of a stretch that ends at end. Returns where the match ends, or i.
    auto match = [&](size_t i, size_t end) {
        auto run = [&](size_t j, auto&& in) { while (j < end && in(j)) ++j; return j; };
        auto ascii_letter = [&](size_t j) { return ch[j].cp < 0x80 && ch[j].kind == kLetter; };
        auto punct = [&](size_t j) { return ch[j].kind == kPunct; };
        if (ch[i].cp < 0x80 && punct(i)) {
            const size_t j = run(i + 1, ascii_letter);
            if (j > i + 1) return j;
        }
        const bool lead = !newline(i) && ch[i].kind != kLetter && !punct(i) && i + 1 < end && word(i + 1);
        if (lead || word(i)) return run(i + lead, word);
        const size_t p = i + (ch[i].cp == ' ');
        if (p < end && punct(p)) return run(run(p, punct), newline);
        const size_t ws = run(i, [&](size_t j) { return is_space(ch[j].cp); });
        for (size_t j = ws; j > i; --j)
            if (newline(j - 1)) return j;
        return ws < end && ws - i > 1 ? ws - 1 : ws; // the last space goes with the next word
    };

    for (size_t i = 0; i < n;) {
        size_t j = i;
        if (ch[i].kind == kNumber) {
            while (j < n && j - i < 3 && ch[j].kind == kNumber) ++j;
            add(i, j);
        } else {
            const bool in_cjk = cjk(i);
            while (j < n && ch[j].kind != kNumber && cjk(j) == in_cjk) ++j;
            size_t rest = i; // characters that no rule matches stay together
            for (size_t k = i; k < j;) {
                const size_t e = match(k, j);
                if (e == k) { ++k; continue; }
                add(rest, k);
                add(k, e);
                rest = k = e;
            }
            add(rest, j);
        }
        i = j;
    }
    return out;
}

} // namespace

bool json_read_string(const std::string& s, size_t& i, std::string& out) { return parse_jstr(s, i, out); }
void json_skip_value(const std::string& s, size_t& i) { skip_jval(s, i); }

struct Hy41Tokenizer::Impl {
    std::unordered_map<std::string, int32_t> tok_to_id;
    std::vector<std::string> id_to_tok;
    std::vector<bool> id_is_special;
    SpecialTokenTrie special_trie;                             // O(L_max) flat byte trie + 256-bit start_mask
    std::unordered_map<std::string, int> merge_rank;           // "a\x01b" -> rank
};

bool Hy41Tokenizer::load(const std::string& path, std::string* err) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        if (err) *err = "Cannot open tokenizer.json: " + path;
        return false;
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    std::string s = ss.str();

    // The field readers below stop at EOF, even halfway through a vocabulary.
    size_t end = 0;
    skip_ws(s, end);
    if (end == s.size() || s[end] != '{' || !skip_jval(s, end)) {
        if (err) *err = "Incomplete tokenizer.json: " + path;
        return false;
    }

    auto im = std::make_shared<Impl>();
    im->id_to_tok.resize(kVocab);
    im->id_is_special.resize(kVocab, false);

    // JSON keys can be sorted, and merge rules can contain tokens named "vocab".
    // Look up direct members, skipping the contents of each preceding value.
    auto member = [&](size_t pos, const char* name) -> size_t {
        if (pos == std::string::npos) return pos;
        skip_ws(s, pos);
        if (pos >= s.size() || s[pos++] != '{') return std::string::npos;
        std::string key;
        while (parse_jstr(s, pos, key)) {
            skip_ws(s, pos);
            if (pos >= s.size() || s[pos++] != ':') break;
            skip_ws(s, pos);
            if (key == name && pos < s.size()) return pos;
            if (!skip_jval(s, pos)) break;
            skip_ws(s, pos);
            if (pos >= s.size() || s[pos++] != ',') break;
        }
        return std::string::npos;
    };

    // 1. Parse added_tokens
    std::vector<std::pair<std::string, int32_t>> added_tokens;
    if (size_t i = member(0, "added_tokens"); i != std::string::npos) {
        if (s[i] == '[') {
            ++i;
            while (i < s.size()) {
                skip_ws(s, i);
                if (i >= s.size() || s[i] == ']') break;
                if (s[i] == ',') { ++i; continue; }
                if (s[i] != '{') break;
                ++i;
                int32_t id = -1;
                std::string content;
                bool special = false;
                while (i < s.size()) {
                    skip_ws(s, i);
                    if (s[i] == '}') { ++i; break; }
                    if (s[i] == ',') { ++i; continue; }
                    std::string k;
                    if (!parse_jstr(s, i, k)) break;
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
                    } else {
                        skip_jval(s, i);
                    }
                }
                if (id >= 0 && !content.empty()) {
                    if (id >= static_cast<int32_t>(im->id_to_tok.size())) {
                        im->id_to_tok.resize(id + 1);
                        im->id_is_special.resize(id + 1, false);
                    }
                    im->tok_to_id[content] = id;
                    im->id_to_tok[id] = content;
                    im->id_is_special[id] = special || (id >= 120000);
                    added_tokens.emplace_back(content, id);
                }
            }
        }
    }
    im->special_trie.build(added_tokens);

    // 2. Parse model.vocab
    const size_t mp = member(0, "model");
    if (mp == std::string::npos) {
        if (err) *err = "tokenizer.json missing model section";
        return false;
    }
    size_t i = member(mp, "vocab");
    if (i == std::string::npos || s[i] != '{') {
        if (err) *err = "tokenizer.json missing model.vocab";
        return false;
    }
    ++i;
    while (i < s.size()) {
        skip_ws(s, i);
        if (i >= s.size() || s[i] == '}') { ++i; break; }
        if (s[i] == ',') { ++i; continue; }
        std::string tok;
        if (!parse_jstr(s, i, tok)) break;
        skip_ws(s, i); if (i < s.size() && s[i] == ':') ++i;
        skip_ws(s, i);
        char* end = nullptr;
        int32_t id = static_cast<int32_t>(std::strtol(s.c_str() + i, &end, 10));
        i = static_cast<size_t>(end - s.c_str());
        if (id >= 0) {
            if (id >= static_cast<int32_t>(im->id_to_tok.size())) {
                im->id_to_tok.resize(id + 1);
                im->id_is_special.resize(id + 1, false);
            }
            im->tok_to_id.emplace(tok, id);
            if (im->id_to_tok[id].empty()) im->id_to_tok[id] = std::move(tok);
        }
    }

    // 3. Parse model.merges (supports BOTH ["a", "b"] array pairs AND "a b" strings!)
    if (size_t j = member(mp, "merges"); j != std::string::npos) {
        if (s[j] == '[') {
            ++j;
            int rank = 0;
            im->merge_rank.reserve(150000);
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
                    if (sp != std::string::npos) {
                        a = pair.substr(0, sp);
                        b = pair.substr(sp + 1);
                    }
                } else {
                    break;
                }
                if (!a.empty() && !b.empty()) {
                    std::string key;
                    key.reserve(a.size() + 1 + b.size());
                    key.append(a);
                    key.push_back('\x01');
                    key.append(b);
                    im->merge_rank.emplace(std::move(key), rank++);
                }
            }
        }
    }

    impl_ = std::move(im);
    loaded_ = true;
    std::fprintf(stderr, "[hy41_tok] Loaded %zu vocab + %zu added (trie %zu nodes) + %zu merges from %s\n",
                 impl_->tok_to_id.size(), impl_->special_trie.num_tokens(), impl_->special_trie.num_nodes(),
                 impl_->merge_rank.size(), path.c_str());
    return true;
}

size_t Hy41Tokenizer::vocab_size() const noexcept {
    return loaded_ ? impl_->id_to_tok.size() : 0;
}

bool Hy41Tokenizer::is_special_token(int32_t id) const noexcept {
    if (!loaded_ || id < 0 || id >= static_cast<int32_t>(impl_->id_is_special.size())) return false;
    return impl_->id_is_special[id];
}

int32_t Hy41Tokenizer::token_to_id(const std::string& tok) const noexcept {
    if (!loaded_) return -1;
    auto it = impl_->tok_to_id.find(tok);
    return (it != impl_->tok_to_id.end()) ? it->second : -1;
}

const SpecialTokenTrie& Hy41Tokenizer::special_trie() const noexcept {
    static const SpecialTokenTrie kEmpty;
    return loaded_ ? impl_->special_trie : kEmpty;
}

std::vector<int32_t> Hy41Tokenizer::encode(const std::string& text, bool add_special) const {
    std::vector<int32_t> out;
    if (!loaded_) return out;
    if (add_special) out.push_back(kBosTokId);

    const auto& bl = bl_tables();
    auto bpe_piece = [&](const std::string& piece) {
        if (piece.empty()) return;
        std::vector<std::string> syms;
        syms.reserve(piece.size());
        for (unsigned char b : piece) syms.push_back(bl.byte_to_utf8[b]);

        // Merge the best-ranked pair first, leftmost on a tie. A queue of pairs keeps long pieces
        // (a page of Chinese is one piece) from rescanning everything after each merge.
        const int n = static_cast<int>(syms.size());
        std::vector<int> prev(n), next(n);
        for (int k = 0; k < n; ++k) { prev[k] = k - 1; next[k] = k + 1; }
        struct Pair { int rank, left; size_t len; }; // len: joined size, to notice that a side has changed
        auto later = [](const Pair& a, const Pair& b) { return a.rank != b.rank ? a.rank > b.rank : a.left > b.left; };
        std::priority_queue<Pair, std::vector<Pair>, decltype(later)> queue(later);
        std::string key;
        auto add_pair = [&](int k) {
            if (k < 0 || next[k] >= n) return;
            key.assign(syms[k]).append(1, '\x01').append(syms[next[k]]);
            auto it = impl_->merge_rank.find(key);
            if (it != impl_->merge_rank.end()) queue.push({it->second, k, key.size() - 1});
        };
        for (int k = 0; k + 1 < n; ++k) add_pair(k);
        while (!queue.empty()) {
            const Pair p = queue.top();
            queue.pop();
            const int k = p.left;
            if (syms[k].empty() || next[k] >= n || syms[k].size() + syms[next[k]].size() != p.len) continue;
            const int r = next[k];
            syms[k] += syms[r];
            syms[r].clear();
            next[k] = next[r];
            if (next[k] < n) prev[next[k]] = k;
            add_pair(prev[k]);
            add_pair(k);
        }
        for (const auto& sym : syms) {
            if (sym.empty()) continue;
            auto it = impl_->tok_to_id.find(sym);
            if (it != impl_->tok_to_id.end()) out.push_back(it->second);
        }
    };

    // Split text on added/special tokens via O(N) flat byte trie (1-cycle start_mask reject, O(L_max) longest match)
    const SpecialTokenTrie& trie = impl_->special_trie;
    const char* const text_ptr = text.data();
    const size_t text_len = text.size();
    size_t pos = 0;
    size_t plain_start = 0;
    if (!trie.empty()) {
        while (pos < text_len) {
            size_t matched_len = 0;
            const int32_t matched_id = trie.match_longest(text_ptr + pos, text_len - pos, matched_len);
            if (matched_id >= 0) {
                if (pos > plain_start) {
                    for (const auto& pc : pretokenize_plain(text.substr(plain_start, pos - plain_start)))
                        bpe_piece(pc);
                }
                out.push_back(matched_id);
                pos += matched_len;
                plain_start = pos;
            } else {
                ++pos;
            }
        }
    }
    if (plain_start < text_len) {
        for (const auto& pc : pretokenize_plain(text.substr(plain_start))) bpe_piece(pc);
    }
    return out;
}

std::string Hy41Tokenizer::decode_token(int32_t id) const {
    if (!loaded_ || id < 0 || id >= static_cast<int32_t>(impl_->id_to_tok.size())) return {};
    const std::string& raw = impl_->id_to_tok[id];
    if (impl_->id_is_special[id]) return raw;
    const auto& bl = bl_tables();
    std::string out;
    out.reserve(raw.size());
    size_t i = 0;
    while (i < raw.size()) {
        unsigned char b = static_cast<unsigned char>(raw[i]);
        size_t clen = (b < 0x80) ? 1 : ((b < 0xE0) ? 2 : ((b < 0xF0) ? 3 : 4));
        clen = std::min(clen, raw.size() - i);
        std::string ch = raw.substr(i, clen);
        auto it = bl.utf8_to_byte.find(ch);
        if (it != bl.utf8_to_byte.end()) out.push_back(static_cast<char>(it->second));
        else out.append(ch);
        i += clen;
    }
    return out;
}

std::string Hy41Tokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
    std::string out;
    for (int32_t id : ids) {
        if (skip_special && id >= 0 && id < static_cast<int32_t>(impl_->id_is_special.size()) && impl_->id_is_special[id])
            continue;
        out += decode_token(id);
    }
    return out;
}

static void render_calls(const std::string& raw, std::string& s, std::vector<std::string>& ids) {
    json_fsm::JsonValue calls;
    if (!json_fsm::parse_json(raw, calls) || calls.arr_val.empty()) return;
    s += "<tool_calls:opensource>";
    for (const auto& call : calls.arr_val) {
        const auto* fn = call.find("function");
        if (!fn) fn = &call;
        const auto* name = fn->find("name");
        if (!name || !name->is_string()) continue;
        const auto* id = call.find("call_id");
        if (!id) id = call.find("id");
        if (!id || id->str_val.empty()) id = call.find("tool_call_id");
        ids.push_back(id ? id->str_val : "");

        s += "<tool_call:opensource>" + name->str_val;
        const auto* args = fn->find("arguments");
        if (!args) args = fn->find("input");
        json_fsm::JsonValue decoded;
        if (args && args->is_string() && json_fsm::parse_json(args->str_val, decoded)) args = &decoded;
        if (args && args->is_string()) s += args->str_val;
        if (args) for (const auto& kv : args->obj_val) {
            s += "<arg_key:opensource>" + kv.first + "</arg_key:opensource><arg_value:opensource>";
            s += kv.second.is_string() ? kv.second.str_val : argument_json(kv.second);
            s += "</arg_value:opensource>";
        }
        s += "</tool_call:opensource>";
    }
    s += "</tool_calls:opensource>";
}

std::vector<size_t> tool_result_order(const std::vector<ChatMessage>& messages, size_t first, size_t end,
                                      const std::vector<std::string>& ids) {
    if (end - first < 2 || ids.size() != end - first) return {};
    std::unordered_map<std::string, size_t> by_id;
    for (size_t i = first; i < end; ++i)
        if (!by_id.emplace(messages[i].tool_call_id, i).second) return {};
    std::vector<size_t> order;
    for (const auto& id : ids) {
        auto it = by_id.find(id);
        if (id.empty() || it == by_id.end()) return {};
        order.push_back(it->second);
        by_id.erase(it);
    }
    return order;
}

std::string Hy41Tokenizer::apply_chat_template(
    const std::vector<ChatMessage>& messages,
    const std::string& reasoning_effort,
    const std::string& tools_json,
    bool add_generation_prompt,
    std::optional<bool> preserved_thinking, bool require_tool) const
{
    const std::string hy_start  = "<\xef\xbd\x9chy_start:opensource\xef\xbd\x9c>";
    const std::string hy_mid    = "<\xef\xbd\x9chy_middle:opensource\xef\xbd\x9c>";
    const std::string hy_end    = "<\xef\xbd\x9chy_end:opensource\xef\xbd\x9c>";
    const std::string r_mode    = "<\xef\xbd\x9creasoning_mode:opensource\xef\xbd\x9c>";
    const std::string think_b   = "<think:opensource>";
    const std::string think_e   = "</think:opensource>";
    const std::string tr_b      = "<tool_response:opensource>";
    const std::string tr_e      = "</tool_response:opensource>";

    const std::string effort = (reasoning_effort == "no_think") ? "no_think" : "high";
    const bool has_sys = (!messages.empty() && messages[0].role == "system");

    std::string s;
    // Hy4.1-flash chat_template.jinja, render_tools_prompt(). Tool calls use
    // a single envelope, even when several functions are requested.
    auto tools_prompt = [&] {
        if (tools_json.empty()) return;
        s += "# Tools\n\n";
        // The template has no word for a required call. This line is the one glm54 uses.
        s += require_tool ? "You MUST call at least one tool in your next response.\n\n"
                          : "You may call one or more functions to assist with the user query.\n\n";
        s += "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
             + tools_json + "\n</tools>\n\n"
             "For function call returns, you should first print <tool_calls:opensource>\n"
             "For each function call, you should return object like:\n"
             "<tool_call:opensource>{function-name}"
             "<arg_key:opensource>{arg-key-1}</arg_key:opensource>"
             "<arg_value:opensource>{arg-value-1}</arg_value:opensource>"
             "<arg_key:opensource>{arg-key-2}</arg_key:opensource>"
             "<arg_value:opensource>{arg-value-2}</arg_value:opensource>...</tool_call:opensource>\n"
             "At the end of function call returns, you should print </tool_calls:opensource>";
    };
    if (!has_sys) {
        s += hy_start + "system" + hy_mid;
        tools_prompt();
        s += r_mode + "reasoning_effort:" + effort + hy_end;
    }

    const bool keep_history = preserved_thinking.value_or(!tools_json.empty());
    size_t after_user = 0;
    for (size_t i = 0; i < messages.size(); ++i) {
        if (messages[i].role == "user") after_user = i + 1;
    }
    std::vector<std::string> ids;
    for (size_t idx = 0; idx < messages.size(); ++idx) {
        const auto& m = messages[idx];
        if (m.role != "tool" && m.role != "assistant") ids.clear();
        if (m.role == "system") {
            s += hy_start + "system" + hy_mid;
            if (idx == 0) {
                tools_prompt();
                if (!tools_json.empty() && !m.content.empty()) s += "\n\n";
                s += m.content;
                s += r_mode + "reasoning_effort:" + effort;
            } else {
                s += m.content;
            }
            s += hy_end;
        } else if (m.role == "user") {
            s += hy_start + "user" + hy_mid + m.content + hy_end;
        } else if (m.role == "assistant") {
            const bool show_thought = effort != "no_think" && !m.reasoning_content.empty() &&
                                      (keep_history || idx >= after_user);
            if (m.saved_thought_only && !show_thought) continue;
            s += hy_start + "assistant" + hy_mid;
            if (show_thought) {
                s += think_b + m.reasoning_content + think_e + m.content;
            } else {
                s += think_b + think_e + m.content;
            }
            if (!m.tool_calls_json.empty()) render_calls(m.tool_calls_json, s, ids);
            s += hy_end;
        } else if (m.role == "tool") {
            // One tool turn per run of results. Reorder only on a complete,
            // unambiguous match with the call IDs of the assistant messages before it.
            size_t end = idx + 1;
            while (end < messages.size() && messages[end].role == "tool") ++end;
            const auto order = tool_result_order(messages, idx, end, ids);
            s += hy_start + "tool" + hy_mid;
            for (size_t i = idx; i < end; ++i)
                s += tr_b + messages[order.empty() ? i : order[i - idx]].content + tr_e;
            s += hy_end;
            ids.clear();
            idx = end - 1;
        }
    }

    if (add_generation_prompt) {
        s += hy_start + "assistant" + hy_mid;
        if (effort == "no_think") {
            s += think_b + think_e;
        } else {
            s += think_b;
        }
    }
    return s;
}

ParsedOutput Hy41Tokenizer::parse_assistant_output(const std::string& text, bool thinking) {
    ParsedOutput out;
    const std::string think_b = "<think:opensource>";
    const std::string think_e = "</think:opensource>";
    std::string rest = text;

    if (rest.rfind(think_b, 0) == 0) rest = rest.substr(think_b.size());
    size_t te = rest.find(think_e);
    if (te != std::string::npos) {
        out.reasoning = rest.substr(0, te);
        rest = rest.substr(te + think_e.size());
    } else if (thinking) {
        out.reasoning = std::move(rest);
        rest.clear();
    }
    out.content = rest;
    return out;
}

} // namespace hy41::server
