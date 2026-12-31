#pragma once

// ============================================================================
// muse_json_fsm.h — Zero-Dependency Header-Only C++17 Compiled JSON Schema FSM
//                   + 256-Slot FNV-1a Bitmask LRU + Tokenizer Vocab Loader
//                   + Muse Channel-Aware Constrained Decoding Controller
//
// Features:
//   - Full JSON Schema subset:
//       * type: object, array, string, integer, number, boolean, null, and type arrays
//       * properties, required, additionalProperties
//       * enum, const, items (with optional minItems/maxItems), anyOf / oneOf, $defs/$ref
//       * plain json_object mode (any valid JSON object)
//   - Deterministic byte-by-byte FSM with inline field masks through 64 keys
//   - 256-slot FNV-1a Bitmask LRU: (schema_id, state_hash) -> bitset[(V+63)/64]
//   - Fast token bitmask computation via plain-string precomputed bitset + first-byte buckets
//   - Lazy HuggingFace tokenizer.json vocabulary & ByteLevel/Metaspace/ByteFallback decoder
//   - Muse-Glimmer channel tracker (`to=self` reasoning skipped; FSM activates on `to=user<|message|>`)
// ============================================================================

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace muse::json_fsm {

// ============================================================================
// 1. FNV-1a 64-Bit Hashing Utilities
// ============================================================================

inline constexpr uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
inline constexpr uint64_t kFnvPrime       = 1099511628211ULL;

inline uint64_t fnv1a_bytes(const void* data, size_t len, uint64_t h = kFnvOffsetBasis) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= kFnvPrime;
    }
    return h;
}

inline uint64_t fnv1a_u64(uint64_t v, uint64_t h = kFnvOffsetBasis) noexcept {
    return fnv1a_bytes(&v, sizeof(v), h);
}

inline uint64_t fnv1a_str(const std::string& s, uint64_t h = kFnvOffsetBasis) noexcept {
    return fnv1a_bytes(s.data(), s.size(), h);
}

// ============================================================================
// 2. Self-Contained Zero-Dependency RFC 8259 JSON Value & Parser
// ============================================================================

inline void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

inline std::string json_escape_inner(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

inline std::string json_quote_string(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    out.push_back('"');
    out += json_escape_inner(s);
    out.push_back('"');
    return out;
}

struct JsonValue {
    enum class Type : uint8_t { Null, Bool, Number, String, Array, Object };

    Type type = Type::Null;
    bool bool_val = false;
    double num_val = 0.0;
    std::string num_raw;
    std::string str_val;
    std::vector<JsonValue> arr_val;
    std::vector<std::pair<std::string, JsonValue>> obj_val; // preserves insertion order

    bool is_null()   const noexcept { return type == Type::Null; }
    bool is_bool()   const noexcept { return type == Type::Bool; }
    bool is_number() const noexcept { return type == Type::Number; }
    bool is_string() const noexcept { return type == Type::String; }
    bool is_array()  const noexcept { return type == Type::Array; }
    bool is_object() const noexcept { return type == Type::Object; }

    // Types an enum item can have, as bits in the order of the names below.
    static unsigned declared_types(const JsonValue* declared) {
        static const char* const names[] = {"null", "boolean", "string", "number", "integer", "array", "object"};
        if (!declared) return ~0u;
        unsigned bits = 0;
        auto add = [&](const JsonValue& t) {
            size_t i = 0;
            while (i < 7 && !(t.is_string() && t.str_val == names[i])) ++i;
            bits |= i < 7 ? 1u << i : ~0u;
        };
        if (declared->is_array()) std::for_each(declared->arr_val.begin(), declared->arr_val.end(), add);
        else add(*declared);
        return bits ? bits : ~0u;
    }

    unsigned type_bits() const {
        if (is_null())   return 1;
        if (is_bool())   return 2;
        if (is_string()) return 4;
        if (is_number()) return std::trunc(num_val) == num_val ? 8 | 16 : 8;
        return is_array() ? 32 : 64;
    }

    const JsonValue* find(const std::string& key) const noexcept {
        if (type != Type::Object) return nullptr;
        for (const auto& kv : obj_val) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }

    int64_t as_int(int64_t def = 0) const noexcept {
        return (type == Type::Number) ? static_cast<int64_t>(num_val) : def;
    }

    std::string dump_canonical() const {
        switch (type) {
            case Type::Null:   return "null";
            case Type::Bool:   return bool_val ? "true" : "false";
            case Type::Number: return num_raw.empty() ? "0" : num_raw;
            case Type::String: return json_quote_string(str_val);
            case Type::Array: {
                std::string out = "[";
                for (size_t i = 0; i < arr_val.size(); ++i) {
                    if (i) out.push_back(',');
                    out += arr_val[i].dump_canonical();
                }
                out.push_back(']');
                return out;
            }
            case Type::Object: {
                std::vector<size_t> idx(obj_val.size());
                for (size_t i = 0; i < idx.size(); ++i) idx[i] = i;
                std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) {
                    return obj_val[a].first < obj_val[b].first;
                });
                std::string out = "{";
                for (size_t i = 0; i < idx.size(); ++i) {
                    if (i) out.push_back(',');
                    out += json_quote_string(obj_val[idx[i]].first);
                    out.push_back(':');
                    out += obj_val[idx[i]].second.dump_canonical();
                }
                out.push_back('}');
                return out;
            }
        }
        return "null";
    }

    static bool parse(const std::string& text, JsonValue& out, std::string* err = nullptr) {
        Parser p{text.data(), text.size(), 0, err};
        p.skip_ws();
        if (!p.parse_value(out, 0)) return false;
        p.skip_ws();
        if (p.pos != p.len) {
            if (err) *err = "trailing characters after JSON value";
            return false;
        }
        return true;
    }

    // Single-pass top-level field span index: key -> (start_offset, end_offset) inside json_text.
    static bool scan_top_level_fields(
        const std::string& json_text,
        std::unordered_map<std::string, std::pair<size_t, size_t>>& out_spans)
    {
        out_spans.clear();
        Parser p{json_text.data(), json_text.size(), 0, nullptr};
        p.skip_ws();
        if (p.pos >= p.len || p.data[p.pos] != '{') return false;
        ++p.pos;
        p.skip_ws();
        if (p.pos < p.len && p.data[p.pos] == '}') return true;
        while (p.pos < p.len) {
            p.skip_ws();
            std::string key;
            if (!p.parse_string_raw(key)) return false;
            p.skip_ws();
            if (p.pos >= p.len || p.data[p.pos] != ':') return false;
            ++p.pos;
            p.skip_ws();
            const size_t val_start = p.pos;
            if (!p.skip_value(0)) return false;
            const size_t val_end = p.pos;
            out_spans[std::move(key)] = {val_start, val_end};
            p.skip_ws();
            if (p.pos >= p.len) return false;
            if (p.data[p.pos] == ',') { ++p.pos; continue; }
            if (p.data[p.pos] == '}') return true;
            return false;
        }
        return false;
    }

    // Extract raw JSON substring of a top-level field in a JSON object without parsing huge siblings.
    static bool extract_top_level_field(
        const std::string& json_text,
        const std::string& target_key,
        std::string& out_raw)
    {
        Parser p{json_text.data(), json_text.size(), 0, nullptr};
        p.skip_ws();
        if (p.pos >= p.len || p.data[p.pos] != '{') return false;
        ++p.pos;
        p.skip_ws();
        if (p.pos < p.len && p.data[p.pos] == '}') return false;
        while (p.pos < p.len) {
            p.skip_ws();
            std::string key;
            if (!p.parse_string_raw(key)) return false;
            p.skip_ws();
            if (p.pos >= p.len || p.data[p.pos] != ':') return false;
            ++p.pos;
            p.skip_ws();
            const size_t val_start = p.pos;
            if (!p.skip_value(0)) return false;
            const size_t val_end = p.pos;
            if (key == target_key) {
                out_raw.assign(p.data + val_start, val_end - val_start);
                return true;
            }
            p.skip_ws();
            if (p.pos >= p.len) return false;
            if (p.data[p.pos] == ',') { ++p.pos; continue; }
            if (p.data[p.pos] == '}') return false;
            return false;
        }
        return false;
    }

private:
    struct Parser {
        const char* data;
        size_t      len;
        size_t      pos;
        std::string* err;

        static constexpr int kMaxParseDepth = 128;

        void fail(const char* msg) {
            if (err && err->empty()) *err = msg;
        }

        void skip_ws() noexcept {
            while (pos < len) {
                char c = data[pos];
                if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ++pos;
                else break;
            }
        }

        static int hex_val(char c) noexcept {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
            if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
            return -1;
        }

        bool parse_hex4(uint32_t& out) {
            if (pos + 4 > len) { fail("truncated \\u escape"); return false; }
            uint32_t v = 0;
            for (int i = 0; i < 4; ++i) {
                int h = hex_val(data[pos + i]);
                if (h < 0) { fail("invalid hex digit in \\u escape"); return false; }
                v = (v << 4) | static_cast<uint32_t>(h);
            }
            pos += 4;
            out = v;
            return true;
        }

        bool parse_string_raw(std::string& out) {
            if (pos >= len || data[pos] != '"') { fail("expected '\"'"); return false; }
            ++pos;
            out.clear();
            while (pos < len) {
                unsigned char c = static_cast<unsigned char>(data[pos++]);
                if (c == '"') return true;
                if (c < 0x20u) { fail("unescaped control character in JSON string"); return false; }
                if (c != '\\') {
                    out.push_back(static_cast<char>(c));
                    continue;
                }
                if (pos >= len) { fail("unterminated escape sequence"); return false; }
                char e = data[pos++];
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) return false;
                        if (cp >= 0xD800u && cp <= 0xDBFFu && pos + 6 <= len &&
                            data[pos] == '\\' && data[pos + 1] == 'u') {
                            size_t saved = pos;
                            pos += 2;
                            uint32_t lo = 0;
                            if (parse_hex4(lo) && lo >= 0xDC00u && lo <= 0xDFFFu) {
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                            } else {
                                pos = saved;
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default:
                        fail("invalid escape sequence");
                        return false;
                }
            }
            fail("unterminated JSON string");
            return false;
        }

        bool skip_string() {
            if (pos >= len || data[pos] != '"') return false;
            ++pos;
            while (pos < len) {
                unsigned char c = static_cast<unsigned char>(data[pos++]);
                if (c == '"') return true;
                if (c == '\\') {
                    if (pos >= len) return false;
                    ++pos;
                }
            }
            return false;
        }

        bool parse_number(JsonValue& out) {
            const size_t start = pos;
            if (pos < len && data[pos] == '-') ++pos;
            if (pos >= len) { fail("invalid number"); return false; }
            if (data[pos] == '0') {
                ++pos;
            } else if (data[pos] >= '1' && data[pos] <= '9') {
                while (pos < len && data[pos] >= '0' && data[pos] <= '9') ++pos;
            } else {
                fail("invalid number");
                return false;
            }
            if (pos < len && data[pos] == '.') {
                ++pos;
                if (pos >= len || data[pos] < '0' || data[pos] > '9') { fail("invalid fraction"); return false; }
                while (pos < len && data[pos] >= '0' && data[pos] <= '9') ++pos;
            }
            if (pos < len && (data[pos] == 'e' || data[pos] == 'E')) {
                ++pos;
                if (pos < len && (data[pos] == '+' || data[pos] == '-')) ++pos;
                if (pos >= len || data[pos] < '0' || data[pos] > '9') { fail("invalid exponent"); return false; }
                while (pos < len && data[pos] >= '0' && data[pos] <= '9') ++pos;
            }
            out.type = Type::Number;
            out.num_raw.assign(data + start, pos - start);
            out.num_val = std::strtod(out.num_raw.c_str(), nullptr);
            return true;
        }

        bool skip_value(int depth) {
            if (depth > kMaxParseDepth) return false;
            skip_ws();
            if (pos >= len) return false;
            char c = data[pos];
            if (c == '"') return skip_string();
            if (c == '{') {
                ++pos;
                skip_ws();
                if (pos < len && data[pos] == '}') { ++pos; return true; }
                while (pos < len) {
                    skip_ws();
                    if (!skip_string()) return false;
                    skip_ws();
                    if (pos >= len || data[pos] != ':') return false;
                    ++pos;
                    if (!skip_value(depth + 1)) return false;
                    skip_ws();
                    if (pos >= len) return false;
                    if (data[pos] == ',') { ++pos; continue; }
                    if (data[pos] == '}') { ++pos; return true; }
                    return false;
                }
                return false;
            }
            if (c == '[') {
                ++pos;
                skip_ws();
                if (pos < len && data[pos] == ']') { ++pos; return true; }
                while (pos < len) {
                    if (!skip_value(depth + 1)) return false;
                    skip_ws();
                    if (pos >= len) return false;
                    if (data[pos] == ',') { ++pos; continue; }
                    if (data[pos] == ']') { ++pos; return true; }
                    return false;
                }
                return false;
            }
            if (c == 't' && pos + 4 <= len && std::memcmp(data + pos, "true", 4) == 0) { pos += 4; return true; }
            if (c == 'f' && pos + 5 <= len && std::memcmp(data + pos, "false", 5) == 0) { pos += 5; return true; }
            if (c == 'n' && pos + 4 <= len && std::memcmp(data + pos, "null", 4) == 0) { pos += 4; return true; }
            if (c == '-' || (c >= '0' && c <= '9')) {
                JsonValue tmp;
                return parse_number(tmp);
            }
            return false;
        }

        bool parse_value(JsonValue& out, int depth) {
            if (depth > kMaxParseDepth) { fail("JSON nesting depth exceeded"); return false; }
            skip_ws();
            if (pos >= len) { fail("unexpected end of JSON"); return false; }
            char c = data[pos];
            if (c == 'n') {
                if (pos + 4 <= len && std::memcmp(data + pos, "null", 4) == 0) {
                    pos += 4;
                    out = JsonValue{};
                    out.type = Type::Null;
                    return true;
                }
                fail("invalid literal");
                return false;
            }
            if (c == 't') {
                if (pos + 4 <= len && std::memcmp(data + pos, "true", 4) == 0) {
                    pos += 4;
                    out = JsonValue{};
                    out.type = Type::Bool;
                    out.bool_val = true;
                    return true;
                }
                fail("invalid literal");
                return false;
            }
            if (c == 'f') {
                if (pos + 5 <= len && std::memcmp(data + pos, "false", 5) == 0) {
                    pos += 5;
                    out = JsonValue{};
                    out.type = Type::Bool;
                    out.bool_val = false;
                    return true;
                }
                fail("invalid literal");
                return false;
            }
            if (c == '"') {
                out = JsonValue{};
                out.type = Type::String;
                return parse_string_raw(out.str_val);
            }
            if (c == '-' || (c >= '0' && c <= '9')) {
                out = JsonValue{};
                return parse_number(out);
            }
            if (c == '[') {
                ++pos;
                out = JsonValue{};
                out.type = Type::Array;
                skip_ws();
                if (pos < len && data[pos] == ']') { ++pos; return true; }
                while (pos < len) {
                    JsonValue elem;
                    if (!parse_value(elem, depth + 1)) return false;
                    out.arr_val.push_back(std::move(elem));
                    skip_ws();
                    if (pos >= len) { fail("unterminated array"); return false; }
                    if (data[pos] == ',') { ++pos; continue; }
                    if (data[pos] == ']') { ++pos; return true; }
                    fail("expected ',' or ']' in array");
                    return false;
                }
                fail("unterminated array");
                return false;
            }
            if (c == '{') {
                ++pos;
                out = JsonValue{};
                out.type = Type::Object;
                skip_ws();
                if (pos < len && data[pos] == '}') { ++pos; return true; }
                while (pos < len) {
                    skip_ws();
                    std::string key;
                    if (!parse_string_raw(key)) return false;
                    skip_ws();
                    if (pos >= len || data[pos] != ':') { fail("expected ':' after object key"); return false; }
                    ++pos;
                    JsonValue val;
                    if (!parse_value(val, depth + 1)) return false;
                    out.obj_val.emplace_back(std::move(key), std::move(val));
                    skip_ws();
                    if (pos >= len) { fail("unterminated object"); return false; }
                    if (data[pos] == ',') { ++pos; continue; }
                    if (data[pos] == '}') { ++pos; return true; }
                    fail("expected ',' or '}' in object");
                    return false;
                }
                fail("unterminated object");
                return false;
            }
            fail("unexpected token in JSON");
            return false;
        }
    };
};

// ============================================================================
// 3. Flat Byte Trie for Property Keys (with 64-bit Reachability Mask) & Enums
// ============================================================================

struct ByteTrie {
    struct Edge {
        uint8_t ch;
        int32_t next;
    };
    struct Node {
        int32_t  edge_off       = 0;
        uint16_t edge_cnt       = 0;
        int16_t  terminal_id    = -1;   // >=0 if this node terminates key/literal ID
        uint64_t reachable_mask = 0ULL; // union of (1ULL << id) for all terminals in subtree (for id < 64)
    };

    std::vector<Node> nodes;
    std::vector<Edge> edges;

    bool empty() const noexcept {
        // An empty property name terminates at the root without any edges.
        return nodes.empty() || (edges.empty() && nodes.front().terminal_id < 0);
    }

    int32_t step(int32_t node_idx, uint8_t ch) const noexcept {
        if (node_idx < 0 || static_cast<size_t>(node_idx) >= nodes.size()) return -1;
        const Node& n = nodes[static_cast<size_t>(node_idx)];
        const int32_t lo = n.edge_off;
        const int32_t hi = lo + static_cast<int32_t>(n.edge_cnt);
        for (int32_t i = lo; i < hi; ++i) {
            if (edges[static_cast<size_t>(i)].ch == ch) return edges[static_cast<size_t>(i)].next;
            if (edges[static_cast<size_t>(i)].ch > ch) break;
        }
        return -1;
    }

    // Build flat sorted trie from (byte_string, id) pairs.
    static ByteTrie build(const std::vector<std::pair<std::string, int16_t>>& entries, bool keys = false, bool open = false) {
        struct BuildNode {
            std::map<uint8_t, int32_t> kids;
            int16_t  terminal_id    = -1;
            uint64_t reachable_mask = 0ULL;
        };
        std::vector<BuildNode> bn(1);
        for (const auto& entry : entries) {
            const std::string& s = entry.first;
            const int16_t id = entry.second;
            const uint64_t bit = (id >= 0 && id < 64) ? (1ULL << static_cast<unsigned>(id)) : 0ULL;
            int32_t cur = 0;
            bn[0].reachable_mask |= bit;
            auto step = [&](int32_t from, uint8_t b, int32_t join = 0) {
                auto result = bn[from].kids.emplace(b, join ? join : static_cast<int32_t>(bn.size()));
                const int32_t nxt = result.first->second;
                if (result.second && !join) bn.emplace_back();
                bn[nxt].reachable_mask |= bit;
                return nxt;
            };
            if (!keys) {
                for (unsigned char b : s) cur = step(cur, b);
            } else {
                // Rejoin all spellings after each character so mixed raw and
                // escaped names need only linear space, even across token splits.
                const auto& name = s;
                for (size_t i = 0; i < name.size();) {
                    const size_t start = i;
                    uint32_t cp = static_cast<uint8_t>(name[i++]);
                    if (cp >= 0xc0) {
                        const int more = cp < 0xe0 ? 1 : cp < 0xf0 ? 2 : 3;
                        cp &= 0x7f >> (more + 1);
                        for (int j = 0; j < more && i < name.size(); ++j)
                            cp = (cp << 6) | (name[i++] & 63);
                    }
                    const auto from = cur;
                    for (unsigned char b : json_escape_inner(name.substr(start, i - start)))
                        cur = step(cur, b);

                    // In a closed object the plain spelling is always available. With
                    // more allowed, a model may pick needless escapes for part of a name.
                    if (!open) continue;
                    auto u = step(from, '\\');
                    if (cp == '/') step(u, '/', cur);
                    auto unit = [&](uint32_t value, bool last) {
                        u = step(u, 'u');
                        for (int shift = 12; shift >= 0; shift -= 4) {
                            const auto digit = (value >> shift) & 15;
                            const auto prev = u;
                            u = step(prev, "0123456789abcdef"[digit], last && !shift ? cur : 0);
                            if (digit >= 10) step(prev, 'A' + digit - 10, u);
                        }
                    };
                    if (cp >= 0x10000) {
                        unit(0xd800 + ((cp - 0x10000) >> 10), false);
                        u = step(u, '\\');
                        cp = 0xdc00 + (cp & 1023);
                    }
                    unit(cp, true);
                }
            }
            if (bn[static_cast<size_t>(cur)].terminal_id < 0) {
                bn[static_cast<size_t>(cur)].terminal_id = id;
            }
        }

        ByteTrie out;
        out.nodes.resize(bn.size());
        size_t total_edges = 0;
        for (const auto& n : bn) total_edges += n.kids.size();
        out.edges.reserve(total_edges);
        for (size_t i = 0; i < bn.size(); ++i) {
            out.nodes[i].edge_off       = static_cast<int32_t>(out.edges.size());
            out.nodes[i].edge_cnt       = static_cast<uint16_t>(bn[i].kids.size());
            out.nodes[i].terminal_id    = bn[i].terminal_id;
            out.nodes[i].reachable_mask = bn[i].reachable_mask;
            for (const auto& kv : bn[i].kids) {
                out.edges.push_back(Edge{kv.first, kv.second});
            }
        }
        return out;
    }
};

// ============================================================================
// 4. Compiled JSON Schema Graph
// ============================================================================

enum class NodeKind : uint8_t {
    AnyJson = 0,
    Null,
    Boolean,
    Integer,
    Number,
    String,
    Array,
    Object,
    Enum,
    Union,
};

struct SchemaNode {
    NodeKind kind = NodeKind::AnyJson;

    // Object fields
    std::vector<int32_t> prop_schemas;
    std::vector<uint64_t> required_choices;
    uint64_t required_mask    = 0ULL;
    uint64_t all_props_mask   = 0ULL;
    bool     allow_additional = true;
    int32_t  additional_schema= 0;
    ByteTrie key_trie;
    // Declared and required names without a place among the first 64.
    struct LateKey { size_t bit; int32_t value_schema; };
    std::unordered_map<std::string, LateKey> late_keys;
    std::vector<uint64_t> required_high;
    size_t max_late_bytes = 0;

    // Array fields
    int32_t  item_schema = 0;
    int32_t  min_items   = 0;
    int32_t  max_items   = -1; // -1 => unbounded

    // Enum / Const fields
    ByteTrie lit_trie;

    // Union (anyOf / oneOf / type array)
    std::vector<int32_t> branches;

    bool choice_met(uint64_t seen) const {
        return required_choices.empty() ||
               std::any_of(required_choices.begin(), required_choices.end(),
                           [&](uint64_t mask) { return (seen & mask) == mask; });
    }
};

struct CompiledSchema {
    uint64_t schema_id = 0;
    int32_t  root_id   = 0;
    int32_t  any_json_id = 0;
    std::vector<SchemaNode> nodes;

    static bool compile_json_object(CompiledSchema& out) {
        out = CompiledSchema{};
        out.schema_id = fnv1a_str("__json_object__");

        // Node 0: AnyJson
        SchemaNode any_n;
        any_n.kind = NodeKind::AnyJson;
        out.nodes.push_back(std::move(any_n));
        out.any_json_id = 0;

        // Node 1: Open Object (additionalProperties: true -> AnyJson)
        SchemaNode obj_n;
        obj_n.kind = NodeKind::Object;
        obj_n.allow_additional = true;
        obj_n.additional_schema = 0;
        obj_n.required_mask = 0ULL;
        obj_n.all_props_mask = 0ULL;
        out.nodes.push_back(std::move(obj_n));
        out.root_id = 1;
        return true;
    }

    static bool compile(const JsonValue& schema_json, CompiledSchema& out, std::string* err = nullptr) {
        if (!schema_json.is_object() && !schema_json.is_bool()) {
            if (err) *err = "JSON schema must be an object or boolean";
            return false;
        }
        out = CompiledSchema{};
        out.schema_id = fnv1a_str(schema_json.dump_canonical());

        // Node 0 is always AnyJson
        SchemaNode any_n;
        any_n.kind = NodeKind::AnyJson;
        out.nodes.push_back(std::move(any_n));
        out.any_json_id = 0;

        Compiler comp{&schema_json, &out, {}, err};
        int32_t rid = comp.compile_node(schema_json, 0);
        if (rid < 0) return false;
        out.root_id = rid;
        return true;
    }

    static bool compile_from_string(const std::string& schema_str, CompiledSchema& out, std::string* err = nullptr) {
        JsonValue jv;
        if (!JsonValue::parse(schema_str, jv, err)) return false;
        return compile(jv, out, err);
    }

    // Parse OpenAI `response_format` or OpenAI Responses `text.format` object.
    // Returns:
    //   out_active = false if format is "text" / unconstrained
    //   out_active = true and compiles `out` for "json_object" or "json_schema"
    //   returns false on invalid format / schema error.
    static bool compile_from_response_format(
        const std::string& rf_json_str,
        CompiledSchema& out,
        bool& out_active,
        std::string* err = nullptr)
    {
        out_active = false;
        JsonValue rf;
        if (!JsonValue::parse(rf_json_str, rf, err)) return false;
        if (rf.is_null()) return true;
        if (!rf.is_object()) {
            if (err) *err = "response_format must be a JSON object";
            return false;
        }
        const JsonValue* tv = rf.find("type");
        if (!tv || !tv->is_string()) return true;
        const std::string& kind = tv->str_val;
        if (kind == "text") {
            return true;
        }
        if (kind == "json_object") {
            out_active = true;
            return compile_json_object(out);
        }
        if (kind == "json_schema") {
            const JsonValue* schema_v = nullptr;
            if (const JsonValue* js = rf.find("json_schema"); js && js->is_object()) {
                schema_v = js->find("schema");
            }
            if (!schema_v) {
                schema_v = rf.find("schema");
            }
            if (!schema_v) {
                if (err) *err = "json_schema response_format is missing 'schema'";
                return false;
            }
            out_active = true;
            return compile(*schema_v, out, err);
        }
        if (err) *err = "unsupported response_format type: " + kind;
        return false;
    }

private:
    struct Compiler {
        const JsonValue* root_doc;
        CompiledSchema*  out;
        std::unordered_map<std::string, int32_t> ref_cache;
        std::string* err;

        static constexpr int kMaxCompileDepth = 64;

        int32_t alloc_node(NodeKind k) {
            int32_t id = static_cast<int32_t>(out->nodes.size());
            SchemaNode n;
            n.kind = k;
            out->nodes.push_back(std::move(n));
            return id;
        }

        const JsonValue* resolve_pointer(const std::string& ref) const {
            if (ref == "#") return root_doc;
            if (ref.rfind("#/", 0) != 0) return nullptr;
            const JsonValue* cur = root_doc;
            size_t i = 2;
            while (cur && i <= ref.size()) {
                size_t slash = ref.find('/', i);
                std::string seg = (slash == std::string::npos) ? ref.substr(i) : ref.substr(i, slash - i);
                // Unescape JSON Pointer ~1 -> /, ~0 -> ~
                std::string unesc;
                unesc.reserve(seg.size());
                for (size_t k = 0; k < seg.size(); ++k) {
                    if (seg[k] == '~' && k + 1 < seg.size()) {
                        if (seg[k + 1] == '1') { unesc.push_back('/'); ++k; continue; }
                        if (seg[k + 1] == '0') { unesc.push_back('~'); ++k; continue; }
                    }
                    unesc.push_back(seg[k]);
                }
                cur = cur->find(unesc);
                if (slash == std::string::npos) break;
                i = slash + 1;
            }
            return cur;
        }

        int32_t compile_primitive_type(const std::string& tname, const JsonValue& s, int depth) {
            if (tname == "null")    return alloc_node(NodeKind::Null);
            if (tname == "boolean") return alloc_node(NodeKind::Boolean);
            if (tname == "integer") return alloc_node(NodeKind::Integer);
            if (tname == "number")  return alloc_node(NodeKind::Number);
            if (tname == "string")  return alloc_node(NodeKind::String);
            if (tname == "array")   return compile_array(s, depth);
            if (tname == "object")  return compile_object(s, depth);
            if (err) *err = "unknown JSON schema type: " + tname;
            return -1;
        }

        // Fields past the 64th used to be skipped. If one has an unsupported type,
        // keep the rule for extra fields without leaving partial nodes or $ref entries.
        int32_t compile_late_property(const JsonValue& s, int depth, int32_t fallback) {
            const size_t start = out->nodes.size();
            Compiler late{root_doc, out, ref_cache, nullptr};
            const int32_t pid = late.compile_node(s, depth);
            if (pid < 0) {
                out->nodes.resize(start);
                return fallback;
            }
            ref_cache = std::move(late.ref_cache);
            return pid;
        }

        void remember_keys(int32_t id, const JsonValue& s, const std::unordered_map<std::string, int16_t>& first,
                           const std::unordered_map<std::string, int32_t>& later, int32_t fallback) {
            auto& n = out->nodes[id];
            auto remember = [&](const std::string& name, bool required) {
                if (first.count(name)) return;
                auto it = later.find(name);
                SchemaNode::LateKey key{n.late_keys.size(), it == later.end() ? fallback : it->second};
                size_t i = n.late_keys.emplace(name, key).first->second.bit;
                n.max_late_bytes = std::max(n.max_late_bytes, 6 * name.size());
                if (i / 64 >= n.required_high.size()) n.required_high.resize(i / 64 + 1);
                if (required) n.required_high[i / 64] |= 1ULL << (i % 64);
            };
            for (const auto& kv : later) remember(kv.first, false);
            if (const auto* r = s.find("required"); r && r->is_array())
                for (const auto& k : r->arr_val) if (k.is_string()) remember(k.str_val, true);
        }

        int32_t compile_array(const JsonValue& s, int depth) {
            int32_t id = alloc_node(NodeKind::Array);
            int32_t item_id = out->any_json_id;
            if (const JsonValue* items = s.find("items")) {
                if (items->is_object() || items->is_bool()) {
                    item_id = compile_node(*items, depth + 1);
                    if (item_id < 0) return -1;
                }
            }
            int32_t min_i = 0;
            int32_t max_i = -1;
            if (const JsonValue* mn = s.find("minItems"); mn && mn->is_number()) {
                min_i = std::max(0, static_cast<int32_t>(mn->as_int(0)));
            }
            if (const JsonValue* mx = s.find("maxItems"); mx && mx->is_number()) {
                max_i = std::max(0, static_cast<int32_t>(mx->as_int(-1)));
            }
            out->nodes[static_cast<size_t>(id)].item_schema = item_id;
            out->nodes[static_cast<size_t>(id)].min_items   = min_i;
            out->nodes[static_cast<size_t>(id)].max_items   = max_i;
            return id;
        }

        // In an object, anyOf can list alternative groups of required fields.
        // Only the first 64 declared fields have bits in seen_mask.
        static std::vector<uint64_t> required_choices(const JsonValue& props, const JsonValue& choices) {
            std::vector<uint64_t> masks;
            for (const auto& branch : choices.arr_val) {
                const auto* required = branch.find("required");
                if (branch.obj_val.size() != 1 || !required || !required->is_array()) return {};
                uint64_t mask = 0;
                for (const auto& key : required->arr_val) {
                    size_t i = 0;
                    while (i < props.obj_val.size() && i < 64 && props.obj_val[i].first != key.str_val) ++i;
                    if (!key.is_string() || i == props.obj_val.size() || i == 64) return {};
                    mask |= 1ULL << i;
                }
                masks.push_back(mask);
            }
            return masks;
        }

        int32_t compile_object(const JsonValue& s, int depth) {
            int32_t id = alloc_node(NodeKind::Object);

            bool allow_add = true;
            int32_t add_schema = out->any_json_id;
            if (const JsonValue* ap = s.find("additionalProperties")) {
                if (ap->is_bool()) {
                    allow_add = ap->bool_val;
                    add_schema = out->any_json_id;
                } else if (ap->is_object()) {
                    allow_add = true;
                    add_schema = compile_node(*ap, depth + 1);
                    if (add_schema < 0) return -1;
                }
            }

            std::vector<std::string> prop_names;
            std::vector<int32_t> prop_schemas;
            std::unordered_map<std::string, int16_t> name_to_idx;
            std::unordered_map<std::string, int32_t> later;

            if (const JsonValue* props = s.find("properties"); props && props->is_object()) {
                for (const auto& kv : props->obj_val) {
                    if (prop_names.size() >= 64) {
                        allow_add = true; // As before, wide objects also take other names.
                        if (!name_to_idx.count(kv.first))
                            later.emplace(kv.first, compile_late_property(kv.second, depth + 1, add_schema));
                        continue;
                    }
                    int32_t pid = compile_node(kv.second, depth + 1);
                    if (pid < 0) return -1;
                    int16_t idx = static_cast<int16_t>(prop_names.size());
                    name_to_idx[kv.first] = idx;
                    prop_names.push_back(kv.first);
                    prop_schemas.push_back(pid);
                }
            }

            uint64_t req_mask = 0ULL;
            if (const JsonValue* req = s.find("required"); req && req->is_array()) {
                for (const auto& r : req->arr_val) {
                    if (!r.is_string()) continue;
                    auto it = name_to_idx.find(r.str_val);
                    if (it != name_to_idx.end()) {
                        req_mask |= (1ULL << static_cast<unsigned>(it->second));
                    } else if (allow_add && prop_names.size() < 64) {
                        // Required key not declared in properties: synthesize entry with add_schema
                        int16_t idx = static_cast<int16_t>(prop_names.size());
                        name_to_idx[r.str_val] = idx;
                        prop_names.push_back(r.str_val);
                        prop_schemas.push_back(add_schema);
                        req_mask |= (1ULL << static_cast<unsigned>(idx));
                    } else if (!allow_add) {
                        // Unsatisfiable required key under additionalProperties: false
                        if (err) *err = "required property '" + r.str_val + "' not in properties with additionalProperties=false";
                        return -1;
                    }
                }
            }

            uint64_t all_mask = 0ULL;
            std::vector<std::pair<std::string, int16_t>> trie_entries;
            trie_entries.reserve(prop_names.size());
            for (size_t i = 0; i < prop_names.size(); ++i) {
                all_mask |= (1ULL << static_cast<unsigned>(i));
                trie_entries.emplace_back(prop_names[i], static_cast<int16_t>(i));
            }

            if (allow_add && prop_names.size() == 64)
                remember_keys(id, s, name_to_idx, later, add_schema);

            SchemaNode& node = out->nodes[static_cast<size_t>(id)];
            node.prop_schemas      = std::move(prop_schemas);
            node.required_mask     = req_mask;
            node.all_props_mask    = all_mask;
            node.allow_additional  = allow_add;
            node.additional_schema = add_schema;
            node.key_trie          = ByteTrie::build(trie_entries, true, allow_add);
            return id;
        }

        int32_t compile_enum_values(const std::vector<JsonValue>& vals, unsigned types = ~0u) {
            int32_t id = alloc_node(NodeKind::Enum);
            std::vector<std::pair<std::string, int16_t>> entries;
            entries.reserve(vals.size());
            // A schema whose type matches no choice still gets an answer from the list.
            if (std::none_of(vals.begin(), vals.end(),
                             [&](const JsonValue& v) { return v.type_bits() & types; })) types = ~0u;
            for (size_t i = 0; i < vals.size(); ++i) {
                if (!(vals[i].type_bits() & types)) continue;
                entries.emplace_back(vals[i].dump_canonical(), static_cast<int16_t>(std::min<size_t>(i, 32766)));
            }
            out->nodes[static_cast<size_t>(id)].lit_trie = ByteTrie::build(entries);
            return id;
        }

        int32_t compile_node(const JsonValue& s, int depth) {
            if (depth > kMaxCompileDepth) {
                if (err) *err = "schema compilation depth exceeded";
                return -1;
            }
            if (s.is_bool()) {
                return s.bool_val ? out->any_json_id : alloc_node(NodeKind::Enum); // empty enum rejects all
            }
            if (!s.is_object()) {
                if (err) *err = "subschema must be an object or boolean";
                return -1;
            }

            // 1. Local $ref resolution (with memoization for recursive schemas!)
            if (const JsonValue* refv = s.find("$ref"); refv && refv->is_string()) {
                auto it = ref_cache.find(refv->str_val);
                if (it != ref_cache.end()) return it->second;
                const JsonValue* target = resolve_pointer(refv->str_val);
                if (!target) {
                    if (err) *err = "unresolved $ref: " + refv->str_val;
                    return -1;
                }
                // Allocate placeholder Union node so recursive self-references resolve cleanly
                int32_t placeholder = alloc_node(NodeKind::Union);
                ref_cache[refv->str_val] = placeholder;
                int32_t real_id = compile_node(*target, depth + 1);
                if (real_id < 0) return -1;
                out->nodes[static_cast<size_t>(placeholder)].branches.push_back(real_id);
                return placeholder;
            }

            // 2. const (exact single literal)
            if (const JsonValue* cv = s.find("const")) {
                std::vector<JsonValue> one;
                one.push_back(*cv);
                return compile_enum_values(one);
            }

            // 3. enum (exact literal set)
            if (const JsonValue* ev = s.find("enum"); ev && ev->is_array()) {
                return compile_enum_values(ev->arr_val, JsonValue::declared_types(s.find("type")));
            }

            // 4. anyOf / oneOf
            const JsonValue* union_arr = s.find("anyOf");
            if (union_arr && !union_arr->arr_val.empty() && s.find("type") &&
                s.find("type")->str_val == "object" && s.find("properties")) {
                auto choices = required_choices(*s.find("properties"), *union_arr);
                if (!choices.empty()) {
                    // Keep the old union path if a previously ignored field cannot compile.
                    const size_t start = out->nodes.size();
                    Compiler trial{root_doc, out, ref_cache, nullptr};
                    const int32_t id = trial.compile_object(s, depth);
                    if (id >= 0) {
                        out->nodes[id].required_choices = std::move(choices);
                        ref_cache = std::move(trial.ref_cache);
                        return id;
                    }
                    out->nodes.resize(start);
                }
            }
            if (!union_arr) union_arr = s.find("oneOf");
            if (union_arr && union_arr->is_array() && !union_arr->arr_val.empty()) {
                int32_t id = alloc_node(NodeKind::Union);
                std::vector<int32_t> brs;
                brs.reserve(union_arr->arr_val.size());
                for (const auto& sub : union_arr->arr_val) {
                    int32_t bid = compile_node(sub, depth + 1);
                    if (bid < 0) return -1;
                    brs.push_back(bid);
                }
                out->nodes[static_cast<size_t>(id)].branches = std::move(brs);
                return id;
            }

            // 5. Explicit `type` (string or array of strings)
            if (const JsonValue* tv = s.find("type")) {
                if (tv->is_string()) {
                    return compile_primitive_type(tv->str_val, s, depth);
                }
                if (tv->is_array() && !tv->arr_val.empty()) {
                    if (tv->arr_val.size() == 1 && tv->arr_val[0].is_string()) {
                        return compile_primitive_type(tv->arr_val[0].str_val, s, depth);
                    }
                    int32_t id = alloc_node(NodeKind::Union);
                    std::vector<int32_t> brs;
                    brs.reserve(tv->arr_val.size());
                    for (const auto& titem : tv->arr_val) {
                        if (!titem.is_string()) continue;
                        int32_t bid = compile_primitive_type(titem.str_val, s, depth);
                        if (bid < 0) return -1;
                        brs.push_back(bid);
                    }
                    out->nodes[static_cast<size_t>(id)].branches = std::move(brs);
                    return id;
                }
            }

            // 6. Implicit object / array inference when `type` is omitted
            if (s.find("properties") || s.find("required") || s.find("additionalProperties")) {
                return compile_object(s, depth);
            }
            if (s.find("items") || s.find("minItems") || s.find("maxItems")) {
                return compile_array(s, depth);
            }

            // 7. Completely unconstrained `{}` -> AnyJson
            return out->any_json_id;
        }
    };
};

// ============================================================================
// 5. Deterministic Byte-Level JSON Schema FSM (Zero-Alloc POD Stack Branches)
// ============================================================================

enum class FramePhase : uint8_t {
    ValueStart = 0,
    // Object
    ObjOpen,
    ObjKeyStrict,
    ObjKeyFree,
    ObjKeyFreeEsc,
    ObjKeyFreeU1,
    ObjKeyFreeU2,
    ObjKeyFreeU3,
    ObjKeyFreeU4,
    ObjAfterKey,
    ObjAfterVal,
    ObjAfterComma,
    // Array
    ArrOpen,
    ArrAfterVal,
    ArrAfterComma,
    // String
    StrBody,
    StrEsc,
    StrU1,
    StrU2,
    StrU3,
    StrU4,
    // Number / Integer
    NumSign,
    NumZero,
    NumInt,
    NumDot,
    NumFrac,
    NumExp,
    NumExpSign,
    NumExpDigit,
    // Literal / Enum
    LitMatch,
};

struct Frame {
    int32_t    node_id;
    FramePhase phase;
    uint8_t    sub_kind; // Num: 0=integer, 1=number; Lit: 0=node lit_trie, 1="true", 2="false", 3="null"
    int16_t    aux; // trie node, prop_idx, literal pos, or array item count
    uint64_t   seen_mask;

    // Escape paths can take the key trie beyond 16 bits. While matching
    // keys the literal kind is unused, so keep the high bits there.
    int32_t key_pos() const noexcept {
        if (sub_kind == 255 && aux == -1) return -1;
        return (static_cast<int32_t>(sub_kind) << 16) | static_cast<uint16_t>(aux);
    }
    void set_key_pos(int32_t pos) noexcept {
        sub_kind = static_cast<uint8_t>(static_cast<uint32_t>(pos) >> 16);
        aux = static_cast<int16_t>(pos);
    }

    bool operator==(const Frame& o) const noexcept {
        return node_id == o.node_id && phase == o.phase && sub_kind == o.sub_kind &&
               aux == o.aux && seen_mask == o.seen_mask;
    }
    bool operator<(const Frame& o) const noexcept {
        if (node_id != o.node_id) return node_id < o.node_id;
        if (phase != o.phase) return phase < o.phase;
        if (sub_kind != o.sub_kind) return sub_kind < o.sub_kind;
        if (aux != o.aux) return aux < o.aux;
        return seen_mask < o.seen_mask;
    }
};
static_assert(sizeof(Frame) == 16, "Frame must be 16 bytes with zero padding");

// Only wide objects need storage outside the compact frame array.
struct WideObject {
    std::vector<uint64_t> seen;
    std::string key;
    int32_t value_schema = -1;

    bool operator==(const WideObject& o) const {
        return seen == o.seen && key == o.key && value_schema == o.value_schema;
    }
    bool operator<(const WideObject& o) const {
        if (value_schema != o.value_schema) return value_schema < o.value_schema;
        return seen != o.seen ? seen < o.seen : key < o.key;
    }

    bool complete(const SchemaNode& node) const {
        for (size_t i = 0; i < seen.size(); ++i)
            if (node.required_high[i] & ~seen[i]) return false;
        return true;
    }

    bool key_byte(const SchemaNode& node, uint8_t ch, bool closing) {
        // One byte beyond the longest escaped name distinguishes a longer key.
        if (!closing) {
            if (key.size() <= node.max_late_bytes) key.push_back(static_cast<char>(ch));
            return true;
        }
        std::string name;
        name.swap(key);
        if (name.size() > node.max_late_bytes) return true;
        if (name.find('\\') != std::string::npos) {
            JsonValue decoded;
            if (!JsonValue::parse('"' + name + '"', decoded)) return true;
            name = std::move(decoded.str_val);
        }
        auto it = node.late_keys.find(name);
        if (it == node.late_keys.end()) return true;
        value_schema = it->second.value_schema;
        uint64_t& word = seen[it->second.bit / 64];
        const uint64_t bit = 1ULL << (it->second.bit % 64);
        if (word & bit) return false;
        word |= bit;
        return true;
    }
};

struct Branch {
    static constexpr int kMaxDepth = 32;
    uint8_t depth = 0;
    Frame   frames[kMaxDepth];
    std::vector<WideObject> wide;

    // Only active frames are initialized. Each push writes a complete Frame.
    Branch() = default;
    Branch(const Branch& b) : depth(b.depth), wide(b.wide) {
        std::copy_n(b.frames, depth, frames);
    }
    Branch& operator=(const Branch& b) {
        if (this != &b) {
            depth = b.depth;
            wide = b.wide;
            std::copy_n(b.frames, depth, frames);
        }
        return *this;
    }

    bool operator==(const Branch& o) const noexcept {
        if (depth != o.depth) return false;
        for (uint8_t i = 0; i < depth; ++i) {
            if (!(frames[i] == o.frames[i])) return false;
        }
        return wide == o.wide;
    }
    bool operator<(const Branch& o) const noexcept {
        if (depth != o.depth) return depth < o.depth;
        for (uint8_t i = 0; i < depth; ++i) {
            if (!(frames[i] == o.frames[i])) return frames[i] < o.frames[i];
        }
        return wide < o.wide;
    }
};

// Formatting belongs to the byte stream, even when a token crosses a
// quote or a number ends on the first space. Count CRLF as one break.
struct JsonWhitespace {
    unsigned length = 0, lines = 0, indent = 0, depth = 0;
    bool quoted = false, escaped = false, cr = false;

    static bool is_space(uint8_t c) {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r';
    }

    bool advance(uint8_t c) {
        if (quoted) {
            if (!escaped && c == '"') quoted = false;
            escaped = !escaped && c == '\\';
        } else if (is_space(c)) {
            const bool new_line = c == '\r' || (c == '\n' && !cr);
            if (length == 256) return false;
            // After a blank line only the next line's indentation may follow.
            if (lines == 2 && !(cr && c == '\n') && (new_line || indent++ == 8 * depth)) return false;
            ++length;
            lines += new_line;
            cr = c == '\r';
        } else {
            restart();
            quoted = c == '"';
            if (c == '{' || c == '[') ++depth;
            if (c == '}' || c == ']') --depth;
        }
        return true;
    }

    void restart() {
        length = lines = indent = 0;
        cr = false;
    }

    // The cache holds a mask starting with a fresh run. Only the leading
    // whitespace of an allowed token can extend the current run.
    void filter(std::vector<uint64_t>& bits, const std::vector<std::string>& tokens) const {
        if (!length) return;
        for (size_t w = 0; w < bits.size(); ++w) {
            for (uint64_t set = bits[w]; set; set &= set - 1) {
                unsigned b = __builtin_ctzll(set);
                auto run = *this;
                for (uint8_t c : tokens[64 * w + b]) {
                    if (!is_space(c)) break;
                    if (!run.advance(c)) {
                        bits[w] &= ~(1ULL << b);
                        break;
                    }
                }
            }
        }
    }
};

struct FsmState {
    JsonWhitespace whitespace;
    static constexpr size_t kMaxBranches = 64;
    std::vector<Branch> branches;

    bool empty() const noexcept { return branches.empty(); }

    void canonicalize() {
        if (branches.size() > 1) {
            std::sort(branches.begin(), branches.end());
            branches.erase(std::unique(branches.begin(), branches.end()), branches.end());
            if (branches.size() > kMaxBranches) branches.resize(kMaxBranches);
        }
    }

    uint64_t hash() const noexcept {
        uint64_t h = kFnvOffsetBasis;
        const uint64_t nb = static_cast<uint64_t>(branches.size());
        h = fnv1a_u64(nb, h);
        for (const auto& br : branches) {
            h = fnv1a_bytes(&br.depth, 1, h);
            if (br.depth > 0) {
                h = fnv1a_bytes(br.frames, static_cast<size_t>(br.depth) * sizeof(Frame), h);
            }
            for (const auto& w : br.wide) {
                h = fnv1a_u64(w.seen.size(), h);
                h = fnv1a_bytes(w.seen.data(), w.seen.size() * sizeof(uint64_t), h);
                h = fnv1a_u64(w.value_schema, h);
                h = fnv1a_u64(w.key.size(), h);
                h = fnv1a_bytes(w.key.data(), w.key.size(), h);
            }
        }
        return h;
    }
};

class JsonSchemaFsm {
public:
    JsonSchemaFsm() = default;
    explicit JsonSchemaFsm(std::shared_ptr<const CompiledSchema> schema)
        : schema_(std::move(schema)) { reset(); }

    void reset() {
        state_.whitespace = {};
        state_.branches.clear();
        if (!schema_ || schema_->nodes.empty()) return;
        Branch b;
        b.depth = 1;
        b.frames[0] = Frame{schema_->root_id, FramePhase::ValueStart, 0, 0, 0ULL};
        state_.branches.push_back(b);
    }

    bool valid() const noexcept { return schema_ != nullptr && !state_.empty(); }
    uint64_t schema_id() const noexcept { return schema_ ? schema_->schema_id : 0ULL; }
    uint64_t state_hash() const noexcept { return state_.hash(); }
    const FsmState& state() const noexcept { return state_; }
    const CompiledSchema* schema() const noexcept { return schema_.get(); }

    bool is_accepting() const noexcept { return is_accepting_state(state_); }

    bool is_accepting_state(const FsmState& st) const noexcept {
        if (!schema_) return false;
        for (const auto& br : st.branches) {
            if (br.depth == 0) return true;
            if (br.depth == 1 && can_complete_frame(br.frames[0])) return true;
        }
        return false;
    }

    // Fast-path check: is state a single unescaped string body or open object key?
    bool is_plain_str_state() const noexcept {
        if (state_.branches.size() != 1) return false;
        const Branch& br = state_.branches[0];
        if (br.depth == 0) return false;
        const FramePhase ph = br.frames[br.depth - 1].phase;
        return ph == FramePhase::StrBody || ph == FramePhase::ObjKeyFree;
    }

    // Advance internal FSM state by a single byte; returns false if rejected (state becomes empty).
    bool feed_byte(uint8_t ch) {
        FsmState next;
        step_state_byte(state_, ch, next);
        state_ = std::move(next);
        return !state_.empty();
    }

    // Advance internal FSM state by a byte span; returns false if rejected.
    bool feed_bytes(const char* data, size_t len) {
        // A failed feed already discards the state. Avoid copying every open object.
        FsmState cur = std::move(state_);
        FsmState nxt;
        for (size_t i = 0; i < len; ++i) {
            nxt.branches.clear();
            step_state_byte(cur, static_cast<uint8_t>(data[i]), nxt);
            if (nxt.empty()) {
                state_.branches.clear();
                return false;
            }
            std::swap(cur, nxt);
        }
        state_ = std::move(cur);
        return true;
    }

    bool feed_string(const std::string& s) {
        return feed_bytes(s.data(), s.size());
    }

    // Pure speculative check: does `st` survive feeding `data[0..len-1]`?
    bool can_accept_bytes(const FsmState& st, const char* data, size_t len) const {
        if (len == 0) return !st.empty();
        FsmState cur;
        step_state_byte(st, static_cast<uint8_t>(data[0]), cur);
        if (cur.empty()) return false;
        FsmState nxt;
        for (size_t i = 1; i < len; ++i) {
            nxt.branches.clear();
            step_state_byte(cur, static_cast<uint8_t>(data[i]), nxt);
            if (nxt.empty()) return false;
            std::swap(cur, nxt);
        }
        return true;
    }

    void step_state_byte(const FsmState& in, uint8_t ch, FsmState& out) const {
        out.branches.clear();
        if (!schema_ || in.empty()) return;
        out.whitespace = in.whitespace;
        if (!out.whitespace.advance(ch)) return;
        for (const auto& br : in.branches) {
            const size_t start = out.branches.size();
            step_branch(br, ch, out.branches, 0);
            if (br.wide.empty() || out.branches.size() == start) continue;
            const auto& f = br.frames[br.depth - 1];
            if (f.phase < FramePhase::ObjKeyFree || f.phase > FramePhase::ObjKeyFreeU4) continue;
            const auto& node = schema_->nodes[f.node_id];
            // A free-key byte produces at most one successor. Keep the raw prefix
            // only after the normal string decoder has accepted the byte.
            if (!node.late_keys.empty() &&
                !out.branches.back().wide.back().key_byte(node, ch, f.phase == FramePhase::ObjKeyFree && ch == '"'))
                out.branches.pop_back();
        }
        out.canonicalize();
    }

private:
    static inline bool is_ws(uint8_t ch) noexcept {
        return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r';
    }

    static inline bool is_hex(uint8_t ch) noexcept {
        return (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f') || (ch >= 'A' && ch <= 'F');
    }

    bool can_complete_frame(const Frame& f) const noexcept {
        switch (f.phase) {
            case FramePhase::NumZero:
            case FramePhase::NumInt:
            case FramePhase::NumFrac:
            case FramePhase::NumExpDigit:
                return true;
            case FramePhase::LitMatch:
                if (f.sub_kind == 0 && f.node_id >= 0 &&
                    static_cast<size_t>(f.node_id) < schema_->nodes.size()) {
                    const auto& trie = schema_->nodes[static_cast<size_t>(f.node_id)].lit_trie;
                    if (f.aux >= 0 && static_cast<size_t>(f.aux) < trie.nodes.size()) {
                        return trie.nodes[static_cast<size_t>(f.aux)].terminal_id >= 0;
                    }
                }
                return false;
            default:
                return false;
        }
    }

    static void push_branch(std::vector<Branch>& out, const Branch& b) {
        if (out.size() < FsmState::kMaxBranches * 2) {
            out.push_back(b);
        }
    }

    void step_value_start(const Branch& br, int32_t node_id, uint8_t ch,
                          std::vector<Branch>& out, int rec) const {
        if (rec > 16 || node_id < 0 || static_cast<size_t>(node_id) >= schema_->nodes.size()) return;
        const SchemaNode& node = schema_->nodes[static_cast<size_t>(node_id)];
        const uint8_t top = static_cast<uint8_t>(br.depth - 1);

        auto emit_lit_char = [&](uint8_t lit_kind, uint8_t first_ch) {
            if (ch != first_ch) return;
            Branch nb = br;
            nb.frames[top] = Frame{node_id, FramePhase::LitMatch, lit_kind, 1, 0ULL};
            push_branch(out, nb);
        };

        auto emit_num_start = [&](uint8_t is_float) {
            if (ch == '-') {
                Branch nb = br;
                nb.frames[top] = Frame{node_id, FramePhase::NumSign, is_float, 0, 0ULL};
                push_branch(out, nb);
            } else if (ch == '0') {
                Branch nb = br;
                nb.frames[top] = Frame{node_id, FramePhase::NumZero, is_float, 0, 0ULL};
                push_branch(out, nb);
            } else if (ch >= '1' && ch <= '9') {
                Branch nb = br;
                nb.frames[top] = Frame{node_id, FramePhase::NumInt, is_float, 0, 0ULL};
                push_branch(out, nb);
            }
        };

        switch (node.kind) {
            case NodeKind::AnyJson:
                if (ch == '{') {
                    Branch nb = br;
                    if (!node.late_keys.empty()) {
                        nb.wide.emplace_back();
                        nb.wide.back().seen.resize(node.required_high.size());
                    }
                    nb.frames[top] = Frame{node_id, FramePhase::ObjOpen, 0, 0, 0ULL};
                    push_branch(out, nb);
                } else if (ch == '[') {
                    Branch nb = br;
                    nb.frames[top] = Frame{node_id, FramePhase::ArrOpen, 0, 0, 0ULL};
                    push_branch(out, nb);
                } else if (ch == '"') {
                    Branch nb = br;
                    nb.frames[top] = Frame{node_id, FramePhase::StrBody, 0, 0, 0ULL};
                    push_branch(out, nb);
                } else if (ch == 't') {
                    emit_lit_char(1, 't');
                } else if (ch == 'f') {
                    emit_lit_char(2, 'f');
                } else if (ch == 'n') {
                    emit_lit_char(3, 'n');
                } else {
                    emit_num_start(1);
                }
                return;

            case NodeKind::Null:
                emit_lit_char(3, 'n');
                return;

            case NodeKind::Boolean:
                if (ch == 't') emit_lit_char(1, 't');
                else if (ch == 'f') emit_lit_char(2, 'f');
                return;

            case NodeKind::Integer:
                emit_num_start(0);
                return;

            case NodeKind::Number:
                emit_num_start(1);
                return;

            case NodeKind::String:
                if (ch == '"') {
                    Branch nb = br;
                    nb.frames[top] = Frame{node_id, FramePhase::StrBody, 0, 0, 0ULL};
                    push_branch(out, nb);
                }
                return;

            case NodeKind::Array:
                if (ch == '[') {
                    Branch nb = br;
                    nb.frames[top] = Frame{node_id, FramePhase::ArrOpen, 0, 0, 0ULL};
                    push_branch(out, nb);
                }
                return;

            case NodeKind::Object:
                if (ch == '{') {
                    Branch nb = br;
                    if (!node.late_keys.empty()) {
                        nb.wide.emplace_back();
                        nb.wide.back().seen.resize(node.required_high.size());
                    }
                    nb.frames[top] = Frame{node_id, FramePhase::ObjOpen, 0, 0, 0ULL};
                    push_branch(out, nb);
                }
                return;

            case NodeKind::Enum: {
                if (node.lit_trie.empty()) return;
                int32_t nxt = node.lit_trie.step(0, ch);
                if (nxt < 0) return;
                const auto& tn = node.lit_trie.nodes[static_cast<size_t>(nxt)];
                Branch nb = br;
                if (tn.terminal_id >= 0 && tn.edge_cnt == 0) {
                    // Single-byte complete literal (e.g. enum [0, 1]) -> pop immediately
                    nb.depth = static_cast<uint8_t>(nb.depth - 1);
                } else {
                    nb.frames[top] = Frame{node_id, FramePhase::LitMatch, 0, static_cast<int16_t>(nxt), 0ULL};
                }
                push_branch(out, nb);
                return;
            }

            case NodeKind::Union:
                for (int32_t sub_id : node.branches) {
                    step_value_start(br, sub_id, ch, out, rec + 1);
                }
                return;
        }
    }

    void step_branch(const Branch& br, uint8_t ch, std::vector<Branch>& out, int rec) const {
        if (rec > 16) return;

        // Root completed: only trailing whitespace allowed
        if (br.depth == 0) {
            if (is_ws(ch)) push_branch(out, br);
            return;
        }

        const uint8_t top = static_cast<uint8_t>(br.depth - 1);
        const Frame& f = br.frames[top];
        const SchemaNode& node = schema_->nodes[static_cast<size_t>(f.node_id)];

        switch (f.phase) {
            case FramePhase::ValueStart:
                if (is_ws(ch)) {
                    push_branch(out, br);
                    return;
                }
                step_value_start(br, f.node_id, ch, out, rec + 1);
                return;

            // ---------------- Object ----------------
            case FramePhase::ObjOpen: {
                if (is_ws(ch)) { push_branch(out, br); return; }
                const bool is_any = (node.kind == NodeKind::AnyJson);
                const uint64_t req_mask = is_any ? 0ULL : node.required_mask;
                const bool allow_add = is_any ? true : node.allow_additional;
                const uint64_t all_mask = is_any ? 0ULL : node.all_props_mask;
                if (ch == '}') {
                    if ((f.seen_mask & req_mask) == req_mask && node.choice_met(f.seen_mask)) {
                        if (!node.late_keys.empty() && !br.wide.back().complete(node)) return;
                        Branch nb = br;
                        if (!node.late_keys.empty()) nb.wide.pop_back();
                        nb.depth = static_cast<uint8_t>(nb.depth - 1);
                        push_branch(out, nb);
                    }
                    return;
                }
                if (ch == '"') {
                    if (!allow_add && (all_mask & ~f.seen_mask) == 0ULL) return;
                    Branch nb = br;
                    nb.frames[top].phase = allow_add ? FramePhase::ObjKeyFree : FramePhase::ObjKeyStrict;
                    nb.frames[top].set_key_pos(!is_any && !node.key_trie.empty() ? 0 : -1);
                    push_branch(out, nb);
                }
                return;
            }

            case FramePhase::ObjAfterComma: {
                if (is_ws(ch)) { push_branch(out, br); return; }
                const bool is_any = (node.kind == NodeKind::AnyJson);
                const bool allow_add = is_any ? true : node.allow_additional;
                const uint64_t all_mask = is_any ? 0ULL : node.all_props_mask;
                if (ch == '"') {
                    if (!allow_add && (all_mask & ~f.seen_mask) == 0ULL) return;
                    Branch nb = br;
                    nb.frames[top].phase = allow_add ? FramePhase::ObjKeyFree : FramePhase::ObjKeyStrict;
                    nb.frames[top].set_key_pos(!is_any && !node.key_trie.empty() ? 0 : -1);
                    push_branch(out, nb);
                }
                return;
            }

            case FramePhase::ObjKeyStrict: {
                if (static_cast<size_t>(f.key_pos()) >= node.key_trie.nodes.size()) return;
                // The trie stores escaped names, so a quote can be part of the key.
                const int32_t nxt = node.key_trie.step(f.key_pos(), ch);
                if (ch == '"' && nxt < 0) {
                    const int16_t pid = node.key_trie.nodes[static_cast<size_t>(f.key_pos())].terminal_id;
                    if (pid >= 0 && ((f.seen_mask >> static_cast<unsigned>(pid)) & 1ULL) == 0ULL) {
                        Branch nb = br;
                        nb.frames[top].phase = FramePhase::ObjAfterKey;
                        nb.frames[top].set_key_pos(pid);
                        nb.frames[top].seen_mask |= (1ULL << static_cast<unsigned>(pid));
                        push_branch(out, nb);
                    }
                    return;
                }
                if (nxt >= 0) {
                    const uint64_t reach = node.key_trie.nodes[static_cast<size_t>(nxt)].reachable_mask;
                    if ((reach & ~f.seen_mask) != 0ULL) {
                        Branch nb = br;
                        nb.frames[top].set_key_pos(nxt);
                        push_branch(out, nb);
                    }
                }
                return;
            }

            case FramePhase::ObjKeyFree: {
                if (ch < 0x20u) return;
                if (ch == '"') {
                    int16_t matched_pid = -1;
                    if (node.kind == NodeKind::Object &&
                        static_cast<size_t>(f.key_pos()) < node.key_trie.nodes.size()) {
                        matched_pid = node.key_trie.nodes[static_cast<size_t>(f.key_pos())].terminal_id;
                    }
                    Branch nb = br;
                    nb.frames[top].phase = FramePhase::ObjAfterKey;
                    nb.frames[top].sub_kind = 0;
                    nb.frames[top].aux   = matched_pid;
                    if (matched_pid >= 0 && matched_pid < 64) {
                        if (f.seen_mask & (1ULL << static_cast<unsigned>(matched_pid))) return;
                        nb.frames[top].seen_mask |= (1ULL << static_cast<unsigned>(matched_pid));
                    }
                    push_branch(out, nb);
                    return;
                }
                Branch nb = br;
                if (ch == '\\') nb.frames[top].phase = FramePhase::ObjKeyFreeEsc;
                nb.frames[top].set_key_pos(node.key_trie.step(f.key_pos(), ch));
                push_branch(out, nb);
                return;
            }

            case FramePhase::ObjKeyFreeEsc: {
                if (ch == '"' || ch == '\\' || ch == '/' || ch == 'b' ||
                    ch == 'f' || ch == 'n' || ch == 'r' || ch == 't') {
                    Branch nb = br;
                    nb.frames[top].phase = FramePhase::ObjKeyFree;
                    nb.frames[top].set_key_pos(node.key_trie.step(f.key_pos(), ch));
                    push_branch(out, nb);
                } else if (ch == 'u') {
                    Branch nb = br;
                    nb.frames[top].phase = FramePhase::ObjKeyFreeU1;
                    nb.frames[top].set_key_pos(node.key_trie.step(f.key_pos(), ch));
                    push_branch(out, nb);
                }
                return;
            }
            case FramePhase::ObjKeyFreeU1:
            case FramePhase::ObjKeyFreeU2:
            case FramePhase::ObjKeyFreeU3:
            case FramePhase::ObjKeyFreeU4: {
                if (!is_hex(ch)) return;
                Branch nb = br;
                nb.frames[top].set_key_pos(node.key_trie.step(f.key_pos(), ch));
                if (f.phase == FramePhase::ObjKeyFreeU1) nb.frames[top].phase = FramePhase::ObjKeyFreeU2;
                else if (f.phase == FramePhase::ObjKeyFreeU2) nb.frames[top].phase = FramePhase::ObjKeyFreeU3;
                else if (f.phase == FramePhase::ObjKeyFreeU3) nb.frames[top].phase = FramePhase::ObjKeyFreeU4;
                else nb.frames[top].phase = FramePhase::ObjKeyFree;
                push_branch(out, nb);
                return;
            }

            case FramePhase::ObjAfterKey: {
                if (is_ws(ch)) { push_branch(out, br); return; }
                if (ch == ':') {
                    if (br.depth >= Branch::kMaxDepth) return;
                    int32_t val_schema = schema_->any_json_id;
                    if (node.kind == NodeKind::Object) {
                        if (f.aux >= 0 && static_cast<size_t>(f.aux) < node.prop_schemas.size()) {
                            val_schema = node.prop_schemas[static_cast<size_t>(f.aux)];
                        } else {
                            val_schema = node.additional_schema;
                        }
                    }
                    Branch nb = br;
                    if (!node.late_keys.empty() && nb.wide.back().value_schema >= 0) {
                        val_schema = nb.wide.back().value_schema;
                        nb.wide.back().value_schema = -1;
                    }
                    nb.frames[top].phase = FramePhase::ObjAfterVal;
                    nb.frames[top].aux   = 0;
                    nb.frames[nb.depth]  = Frame{val_schema, FramePhase::ValueStart, 0, 0, 0ULL};
                    nb.depth = static_cast<uint8_t>(nb.depth + 1);
                    push_branch(out, nb);
                }
                return;
            }

            case FramePhase::ObjAfterVal: {
                if (is_ws(ch)) { push_branch(out, br); return; }
                const bool is_any = (node.kind == NodeKind::AnyJson);
                const uint64_t req_mask = is_any ? 0ULL : node.required_mask;
                const bool allow_add = is_any ? true : node.allow_additional;
                const uint64_t all_mask = is_any ? 0ULL : node.all_props_mask;
                if (ch == '}') {
                    if ((f.seen_mask & req_mask) == req_mask && node.choice_met(f.seen_mask)) {
                        if (!node.late_keys.empty() && !br.wide.back().complete(node)) return;
                        Branch nb = br;
                        if (!node.late_keys.empty()) nb.wide.pop_back();
                        nb.depth = static_cast<uint8_t>(nb.depth - 1);
                        push_branch(out, nb);
                    }
                    return;
                }
                if (ch == ',') {
                    if (!allow_add && (all_mask & ~f.seen_mask) == 0ULL) return;
                    Branch nb = br;
                    nb.frames[top].phase = FramePhase::ObjAfterComma;
                    nb.frames[top].aux   = 0;
                    push_branch(out, nb);
                }
                return;
            }

            // ---------------- Array ----------------
            case FramePhase::ArrOpen: {
                if (is_ws(ch)) { push_branch(out, br); return; }
                const bool is_any = (node.kind == NodeKind::AnyJson);
                const int32_t min_i = is_any ? 0 : node.min_items;
                const int32_t max_i = is_any ? -1 : node.max_items;
                const int32_t item_s = node.item_schema;
                if (ch == ']') {
                    if (min_i <= 0) {
                        Branch nb = br;
                        nb.depth = static_cast<uint8_t>(nb.depth - 1);
                        push_branch(out, nb);
                    }
                    return;
                }
                if (max_i >= 0 && f.aux >= max_i) return;
                if (br.depth >= Branch::kMaxDepth) return;
                Branch nb = br;
                nb.frames[top].phase = FramePhase::ArrAfterVal;
                if (min_i > 0 || max_i >= 0) {
                    int32_t next_cnt = static_cast<int32_t>(f.aux) + 1;
                    if (max_i < 0 && next_cnt > min_i) next_cnt = min_i; // clamp for LRU state reuse!
                    nb.frames[top].aux = static_cast<int16_t>(std::min<int32_t>(next_cnt, 32766));
                }
                nb.frames[nb.depth] = Frame{item_s, FramePhase::ValueStart, 0, 0, 0ULL};
                nb.depth = static_cast<uint8_t>(nb.depth + 1);
                step_branch(nb, ch, out, rec + 1);
                return;
            }

            case FramePhase::ArrAfterComma: {
                if (is_ws(ch)) { push_branch(out, br); return; }
                const bool is_any = (node.kind == NodeKind::AnyJson);
                const int32_t min_i = is_any ? 0 : node.min_items;
                const int32_t max_i = is_any ? -1 : node.max_items;
                const int32_t item_s = node.item_schema;
                if (max_i >= 0 && f.aux >= max_i) return;
                if (br.depth >= Branch::kMaxDepth) return;
                Branch nb = br;
                nb.frames[top].phase = FramePhase::ArrAfterVal;
                if (min_i > 0 || max_i >= 0) {
                    int32_t next_cnt = static_cast<int32_t>(f.aux) + 1;
                    if (max_i < 0 && next_cnt > min_i) next_cnt = min_i;
                    nb.frames[top].aux = static_cast<int16_t>(std::min<int32_t>(next_cnt, 32766));
                }
                nb.frames[nb.depth] = Frame{item_s, FramePhase::ValueStart, 0, 0, 0ULL};
                nb.depth = static_cast<uint8_t>(nb.depth + 1);
                step_branch(nb, ch, out, rec + 1);
                return;
            }

            case FramePhase::ArrAfterVal: {
                if (is_ws(ch)) { push_branch(out, br); return; }
                const bool is_any = (node.kind == NodeKind::AnyJson);
                const int32_t min_i = is_any ? 0 : node.min_items;
                const int32_t max_i = is_any ? -1 : node.max_items;
                if (ch == ']') {
                    if (f.aux >= min_i) {
                        Branch nb = br;
                        nb.depth = static_cast<uint8_t>(nb.depth - 1);
                        push_branch(out, nb);
                    }
                    return;
                }
                if (ch == ',') {
                    if (max_i >= 0 && f.aux >= max_i) return;
                    Branch nb = br;
                    nb.frames[top].phase = FramePhase::ArrAfterComma;
                    push_branch(out, nb);
                }
                return;
            }

            // ---------------- String ----------------
            case FramePhase::StrBody: {
                if (ch < 0x20u) return;
                if (ch == '"') {
                    Branch nb = br;
                    nb.depth = static_cast<uint8_t>(nb.depth - 1);
                    push_branch(out, nb);
                } else if (ch == '\\') {
                    Branch nb = br;
                    nb.frames[top].phase = FramePhase::StrEsc;
                    push_branch(out, nb);
                } else {
                    push_branch(out, br);
                }
                return;
            }
            case FramePhase::StrEsc: {
                if (ch == '"' || ch == '\\' || ch == '/' || ch == 'b' ||
                    ch == 'f' || ch == 'n' || ch == 'r' || ch == 't') {
                    Branch nb = br;
                    nb.frames[top].phase = FramePhase::StrBody;
                    push_branch(out, nb);
                } else if (ch == 'u') {
                    Branch nb = br;
                    nb.frames[top].phase = FramePhase::StrU1;
                    push_branch(out, nb);
                }
                return;
            }
            case FramePhase::StrU1:
            case FramePhase::StrU2:
            case FramePhase::StrU3:
            case FramePhase::StrU4: {
                if (!is_hex(ch)) return;
                Branch nb = br;
                if (f.phase == FramePhase::StrU1) nb.frames[top].phase = FramePhase::StrU2;
                else if (f.phase == FramePhase::StrU2) nb.frames[top].phase = FramePhase::StrU3;
                else if (f.phase == FramePhase::StrU3) nb.frames[top].phase = FramePhase::StrU4;
                else nb.frames[top].phase = FramePhase::StrBody;
                push_branch(out, nb);
                return;
            }

            // ---------------- Number / Integer ----------------
            case FramePhase::NumSign: {
                if (ch == '0') {
                    Branch nb = br;
                    nb.frames[top].phase = FramePhase::NumZero;
                    push_branch(out, nb);
                } else if (ch >= '1' && ch <= '9') {
                    Branch nb = br;
                    nb.frames[top].phase = FramePhase::NumInt;
                    push_branch(out, nb);
                }
                return;
            }
            case FramePhase::NumZero: {
                if (f.sub_kind == 1 && ch == '.') {
                    Branch nb = br;
                    nb.frames[top].phase = FramePhase::NumDot;
                    push_branch(out, nb);
                    return;
                }
                if (f.sub_kind == 1 && (ch == 'e' || ch == 'E')) {
                    Branch nb = br;
                    nb.frames[top].phase = FramePhase::NumExp;
                    push_branch(out, nb);
                    return;
                }
                if (ch >= '0' && ch <= '9') return; // leading zeros forbidden!
                // Pop completed number and dispatch delimiter to parent
                Branch popped = br;
                popped.depth = static_cast<uint8_t>(popped.depth - 1);
                step_branch(popped, ch, out, rec + 1);
                return;
            }
            case FramePhase::NumInt: {
                if (ch >= '0' && ch <= '9') {
                    push_branch(out, br);
                    return;
                }
                if (f.sub_kind == 1 && ch == '.') {
                    Branch nb = br;
                    nb.frames[top].phase = FramePhase::NumDot;
                    push_branch(out, nb);
                    return;
                }
                if (f.sub_kind == 1 && (ch == 'e' || ch == 'E')) {
                    Branch nb = br;
                    nb.frames[top].phase = FramePhase::NumExp;
                    push_branch(out, nb);
                    return;
                }
                Branch popped = br;
                popped.depth = static_cast<uint8_t>(popped.depth - 1);
                step_branch(popped, ch, out, rec + 1);
                return;
            }
            case FramePhase::NumDot: {
                if (ch >= '0' && ch <= '9') {
                    Branch nb = br;
                    nb.frames[top].phase = FramePhase::NumFrac;
                    push_branch(out, nb);
                }
                return;
            }
            case FramePhase::NumFrac: {
                if (ch >= '0' && ch <= '9') {
                    push_branch(out, br);
                    return;
                }
                if (ch == 'e' || ch == 'E') {
                    Branch nb = br;
                    nb.frames[top].phase = FramePhase::NumExp;
                    push_branch(out, nb);
                    return;
                }
                Branch popped = br;
                popped.depth = static_cast<uint8_t>(popped.depth - 1);
                step_branch(popped, ch, out, rec + 1);
                return;
            }
            case FramePhase::NumExp: {
                if (ch == '+' || ch == '-') {
                    Branch nb = br;
                    nb.frames[top].phase = FramePhase::NumExpSign;
                    push_branch(out, nb);
                } else if (ch >= '0' && ch <= '9') {
                    Branch nb = br;
                    nb.frames[top].phase = FramePhase::NumExpDigit;
                    push_branch(out, nb);
                }
                return;
            }
            case FramePhase::NumExpSign: {
                if (ch >= '0' && ch <= '9') {
                    Branch nb = br;
                    nb.frames[top].phase = FramePhase::NumExpDigit;
                    push_branch(out, nb);
                }
                return;
            }
            case FramePhase::NumExpDigit: {
                if (ch >= '0' && ch <= '9') {
                    push_branch(out, br);
                    return;
                }
                Branch popped = br;
                popped.depth = static_cast<uint8_t>(popped.depth - 1);
                step_branch(popped, ch, out, rec + 1);
                return;
            }

            // ---------------- Literals / Enum ----------------
            case FramePhase::LitMatch: {
                if (f.sub_kind == 1) { // "true"
                    static constexpr char kTrue[4] = {'t', 'r', 'u', 'e'};
                    if (f.aux >= 1 && f.aux < 4 && ch == static_cast<uint8_t>(kTrue[f.aux])) {
                        Branch nb = br;
                        if (f.aux == 3) nb.depth = static_cast<uint8_t>(nb.depth - 1);
                        else nb.frames[top].aux = static_cast<int16_t>(f.aux + 1);
                        push_branch(out, nb);
                    }
                    return;
                }
                if (f.sub_kind == 2) { // "false"
                    static constexpr char kFalse[5] = {'f', 'a', 'l', 's', 'e'};
                    if (f.aux >= 1 && f.aux < 5 && ch == static_cast<uint8_t>(kFalse[f.aux])) {
                        Branch nb = br;
                        if (f.aux == 4) nb.depth = static_cast<uint8_t>(nb.depth - 1);
                        else nb.frames[top].aux = static_cast<int16_t>(f.aux + 1);
                        push_branch(out, nb);
                    }
                    return;
                }
                if (f.sub_kind == 3) { // "null"
                    static constexpr char kNull[4] = {'n', 'u', 'l', 'l'};
                    if (f.aux >= 1 && f.aux < 4 && ch == static_cast<uint8_t>(kNull[f.aux])) {
                        Branch nb = br;
                        if (f.aux == 3) nb.depth = static_cast<uint8_t>(nb.depth - 1);
                        else nb.frames[top].aux = static_cast<int16_t>(f.aux + 1);
                        push_branch(out, nb);
                    }
                    return;
                }
                // Enum trie
                const auto& trie = node.lit_trie;
                if (f.aux < 0 || static_cast<size_t>(f.aux) >= trie.nodes.size()) return;
                const auto& cur_tn = trie.nodes[static_cast<size_t>(f.aux)];
                const int32_t nxt = trie.step(f.aux, ch);
                if (nxt >= 0) {
                    const auto& nxt_tn = trie.nodes[static_cast<size_t>(nxt)];
                    Branch nb = br;
                    if (nxt_tn.terminal_id >= 0 && nxt_tn.edge_cnt == 0) {
                        nb.depth = static_cast<uint8_t>(nb.depth - 1);
                    } else {
                        nb.frames[top].aux = static_cast<int16_t>(nxt);
                    }
                    push_branch(out, nb);
                }
                if (cur_tn.terminal_id >= 0) {
                    Branch popped = br;
                    popped.depth = static_cast<uint8_t>(popped.depth - 1);
                    step_branch(popped, ch, out, rec + 1);
                }
                return;
            }
        }
    }

    std::shared_ptr<const CompiledSchema> schema_;
    FsmState state_;
};

// ============================================================================
// 6. 256-Slot FNV-1a Bitmask LRU Cache
// ============================================================================

class BitmaskLruCache {
public:
    static constexpr size_t kMaxSlots = 256;

    struct Key {
        uint64_t schema_id  = 0ULL;
        uint64_t state_hash = 0ULL;
        bool operator==(const Key& o) const noexcept {
            return schema_id == o.schema_id && state_hash == o.state_hash;
        }
    };

    struct KeyHash {
        size_t operator()(const Key& k) const noexcept {
            uint64_t h = fnv1a_u64(k.schema_id);
            h = fnv1a_u64(k.state_hash, h);
            return static_cast<size_t>(h);
        }
    };

    BitmaskLruCache() {
        index_.reserve(kMaxSlots * 2);
    }

    bool get(uint64_t schema_id, uint64_t state_hash, std::vector<uint64_t>& out_bitset) {
        const Key k{schema_id, state_hash};
        auto it = index_.find(k);
        if (it == index_.end()) {
            ++misses_;
            return false;
        }
        Slot& sl = slots_[it->second];
        sl.last_tick = ++tick_;
        out_bitset = sl.bitset;
        ++hits_;
        return true;
    }

    void put(uint64_t schema_id, uint64_t state_hash, const std::vector<uint64_t>& bitset) {
        const Key k{schema_id, state_hash};
        auto it = index_.find(k);
        if (it != index_.end()) {
            Slot& sl = slots_[it->second];
            sl.bitset = bitset;
            sl.last_tick = ++tick_;
            return;
        }
        size_t target = 0;
        if (used_ < kMaxSlots) {
            target = used_++;
        } else {
            uint64_t oldest = slots_[0].last_tick;
            target = 0;
            for (size_t i = 1; i < kMaxSlots; ++i) {
                if (slots_[i].last_tick < oldest) {
                    oldest = slots_[i].last_tick;
                    target = i;
                }
            }
            index_.erase(slots_[target].key);
        }
        slots_[target].key       = k;
        slots_[target].last_tick = ++tick_;
        slots_[target].bitset    = bitset;
        index_[k]                = target;
    }

    void clear() {
        index_.clear();
        for (size_t i = 0; i < used_; ++i) slots_[i].bitset.clear();
        used_ = 0;
        tick_ = 0;
        hits_ = 0;
        misses_ = 0;
    }

    size_t   size()   const noexcept { return used_; }
    uint64_t hits()   const noexcept { return hits_; }
    uint64_t misses() const noexcept { return misses_; }

private:
    struct Slot {
        Key                   key;
        uint64_t              last_tick = 0;
        std::vector<uint64_t> bitset;
    };

    std::array<Slot, kMaxSlots>      slots_{};
    std::unordered_map<Key, size_t, KeyHash> index_;
    size_t   used_   = 0;
    uint64_t tick_   = 0;
    uint64_t hits_   = 0;
    uint64_t misses_ = 0;
};

// ============================================================================
// 7. Compiled Vocabulary & Token-Level Bitmask Computation
// ============================================================================

struct SpecialTokenIds {
    int32_t start   = -1; // <|start|>
    int32_t message = -1; // <|message|>
    int32_t eom     = -1; // <|eom|>
    int32_t eot     = -1; // <|eot|>
    int32_t eos     = -1; // <|end_of_text|>
};

class CompiledVocab {
public:
    int vocab_size() const noexcept { return vocab_size_; }
    size_t bitset_words() const noexcept { return static_cast<size_t>((vocab_size_ + 63) / 64); }
    bool empty() const noexcept { return vocab_size_ <= 0; }

    const std::string& token_bytes(int32_t tid) const noexcept {
        static const std::string kEmpty;
        if (tid < 0 || tid >= vocab_size_) return kEmpty;
        return tokens_[static_cast<size_t>(tid)];
    }

    bool is_special(int32_t tid) const noexcept {
        if (tid < 0 || tid >= vocab_size_) return false;
        return is_special_[static_cast<size_t>(tid)] != 0;
    }

    const SpecialTokenIds& special_ids() const noexcept { return special_ids_; }

    // Build from explicit token byte strings (for tests or direct construction).
    void build(
        std::vector<std::string> token_bytes_vec,
        std::vector<uint8_t> special_flags = {},
        SpecialTokenIds sids = {})
    {
        vocab_size_ = static_cast<int>(token_bytes_vec.size());
        tokens_ = std::move(token_bytes_vec);
        is_special_ = std::move(special_flags);
        if (static_cast<int>(is_special_.size()) != vocab_size_) {
            is_special_.assign(static_cast<size_t>(vocab_size_), 0);
        }
        special_ids_ = sids;
        rebuild_indices();
    }

    // Compute allowed token bitset for the current FSM state, with 256-slot FNV-1a LRU caching.
    void compute_allowed_bitset(
        const JsonSchemaFsm& fsm,
        const std::vector<int32_t>& stop_token_ids,
        BitmaskLruCache* cache,
        std::vector<uint64_t>& out_bitset) const
    {
        const size_t nwords = bitset_words();
        if (vocab_size_ <= 0 || !fsm.valid()) {
            out_bitset.clear();
            return;
        }

        const bool accepting = fsm.is_accepting();
        uint64_t eff_schema_id = fsm.schema_id();
        if (!stop_token_ids.empty()) {
            eff_schema_id = fnv1a_bytes(stop_token_ids.data(), stop_token_ids.size() * sizeof(int32_t), eff_schema_id);
        }
        const uint64_t st_hash = fsm.state_hash();

        if (cache && cache->get(eff_schema_id, st_hash, out_bitset)) {
            fsm.state().whitespace.filter(out_bitset, tokens_);
            return;
        }

        out_bitset.assign(nwords, 0ULL);

        if (fsm.is_plain_str_state()) {
            // Fast Path A: memcpy precomputed plain-string tokens (~2 us), test only '"'/'\\' candidates!
            out_bitset = plain_str_bitset_;
            const FsmState& cur = fsm.state();
            for (int32_t tid : str_candidate_tokens_) {
                const std::string& tb = tokens_[static_cast<size_t>(tid)];
                if (fsm.can_accept_bytes(cur, tb.data(), tb.size())) {
                    out_bitset[static_cast<size_t>(tid) >> 6] |= (1ULL << (static_cast<unsigned>(tid) & 63u));
                }
            }
        } else {
            // Fast Path B: step first byte once (<=256 steps), only inspect matching buckets!
            FsmState cur = fsm.state();
            if (cur.whitespace.length) cur.whitespace.restart();
            FsmState after_b;
            for (int b = 0; b < 256; ++b) {
                const auto& bucket = first_byte_buckets_[static_cast<size_t>(b)];
                if (bucket.empty()) continue;
                fsm.step_state_byte(cur, static_cast<uint8_t>(b), after_b);
                if (after_b.empty()) continue;
                for (int32_t tid : bucket) {
                    const std::string& tb = tokens_[static_cast<size_t>(tid)];
                    if (tb.size() == 1 || fsm.can_accept_bytes(after_b, tb.data() + 1, tb.size() - 1)) {
                        out_bitset[static_cast<size_t>(tid) >> 6] |= (1ULL << (static_cast<unsigned>(tid) & 63u));
                    }
                }
            }
        }

        if (accepting) {
            for (int32_t sid : stop_token_ids) {
                if (sid >= 0 && sid < vocab_size_) {
                    out_bitset[static_cast<size_t>(sid) >> 6] |= (1ULL << (static_cast<unsigned>(sid) & 63u));
                }
            }
        }

        if (cache) {
            cache->put(eff_schema_id, st_hash, out_bitset);
        }
        fsm.state().whitespace.filter(out_bitset, tokens_);
    }

    // Fast targeted loader for HuggingFace `tokenizer.json` (lazy-loaded on first constrained request).
    bool load_tokenizer_json(const std::string& path, int expected_vocab_size, std::string* err = nullptr) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) {
            if (err) *err = "cannot open tokenizer.json: " + path;
            return false;
        }
        std::string raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        if (raw.empty()) {
            if (err) *err = "empty tokenizer.json";
            return false;
        }

        // Detect decoder flavor (ByteLevel, Metaspace, ByteFallback)
        std::string decoder_raw, pretok_raw;
        JsonValue::extract_top_level_field(raw, "decoder", decoder_raw);
        JsonValue::extract_top_level_field(raw, "pre_tokenizer", pretok_raw);
        const bool is_byte_level = (decoder_raw.find("\"ByteLevel\"") != std::string::npos) ||
                                   (pretok_raw.find("\"ByteLevel\"") != std::string::npos);
        const bool is_metaspace  = (decoder_raw.find("\"Metaspace\"") != std::string::npos);
        const bool is_byte_fb    = (decoder_raw.find("\"ByteFallback\"") != std::string::npos);

        // Build GPT-2 ByteLevel unicode-to-byte reverse table if needed
        std::array<int16_t, 512> b2u_rev;
        b2u_rev.fill(-1);
        if (is_byte_level) {
            std::array<bool, 256> direct{};
            for (int b = 33; b <= 126; ++b) direct[static_cast<size_t>(b)] = true;
            for (int b = 161; b <= 172; ++b) direct[static_cast<size_t>(b)] = true;
            for (int b = 174; b <= 255; ++b) direct[static_cast<size_t>(b)] = true;
            int extra = 0;
            for (int b = 0; b < 256; ++b) {
                int cp = direct[static_cast<size_t>(b)] ? b : (256 + extra++);
                if (cp < 512) b2u_rev[static_cast<size_t>(cp)] = static_cast<int16_t>(b);
            }
        }

        auto decode_piece = [&](const std::string& piece) -> std::string {
            if (is_byte_fb && piece.size() == 6 &&
                piece[0] == '<' && piece[1] == '0' && piece[2] == 'x' && piece[5] == '>') {
                auto hv = [](char c) -> int {
                    if (c >= '0' && c <= '9') return c - '0';
                    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
                    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
                    return -1;
                };
                int h1 = hv(piece[3]), h2 = hv(piece[4]);
                if (h1 >= 0 && h2 >= 0) {
                    return std::string(1, static_cast<char>((h1 << 4) | h2));
                }
            }
            if (is_byte_level) {
                std::string out;
                out.reserve(piece.size());
                size_t i = 0;
                while (i < piece.size()) {
                    unsigned char c0 = static_cast<unsigned char>(piece[i]);
                    uint32_t cp = 0;
                    size_t adv = 1;
                    if (c0 < 0x80u) {
                        cp = c0;
                    } else if ((c0 & 0xE0u) == 0xC0u && i + 1 < piece.size()) {
                        cp = ((c0 & 0x1Fu) << 6) | (static_cast<unsigned char>(piece[i + 1]) & 0x3Fu);
                        adv = 2;
                    } else if ((c0 & 0xF0u) == 0xE0u && i + 2 < piece.size()) {
                        cp = ((c0 & 0x0Fu) << 12) |
                             ((static_cast<unsigned char>(piece[i + 1]) & 0x3Fu) << 6) |
                             (static_cast<unsigned char>(piece[i + 2]) & 0x3Fu);
                        adv = 3;
                    } else if ((c0 & 0xF8u) == 0xF0u && i + 3 < piece.size()) {
                        cp = ((c0 & 0x07u) << 18) |
                             ((static_cast<unsigned char>(piece[i + 1]) & 0x3Fu) << 12) |
                             ((static_cast<unsigned char>(piece[i + 2]) & 0x3Fu) << 6) |
                             (static_cast<unsigned char>(piece[i + 3]) & 0x3Fu);
                        adv = 4;
                    } else {
                        out.push_back(static_cast<char>(c0));
                        ++i;
                        continue;
                    }
                    if (cp < 512 && b2u_rev[cp] >= 0) {
                        out.push_back(static_cast<char>(b2u_rev[cp]));
                    } else {
                        out.append(piece, i, adv);
                    }
                    i += adv;
                }
                return out;
            }
            if (is_metaspace) {
                // Replace U+2581 (0xE2 0x96 0x81) with space
                std::string out;
                out.reserve(piece.size());
                for (size_t i = 0; i < piece.size();) {
                    if (i + 2 < piece.size() &&
                        static_cast<unsigned char>(piece[i]) == 0xE2u &&
                        static_cast<unsigned char>(piece[i + 1]) == 0x96u &&
                        static_cast<unsigned char>(piece[i + 2]) == 0x81u) {
                        out.push_back(' ');
                        i += 3;
                    } else {
                        out.push_back(piece[i++]);
                    }
                }
                return out;
            }
            return piece;
        };

        int max_id = expected_vocab_size - 1;
        std::vector<std::pair<int32_t, std::string>> entries;
        entries.reserve(expected_vocab_size > 0 ? static_cast<size_t>(expected_vocab_size) : 65536u);

        // Stream-parse `model.vocab` directly without building a huge JsonValue AST
        std::string model_raw;
        if (JsonValue::extract_top_level_field(raw, "model", model_raw)) {
            std::string vocab_raw;
            if (JsonValue::extract_top_level_field(model_raw, "vocab", vocab_raw)) {
                size_t p = 0;
                const size_t n = vocab_raw.size();
                auto skip_ws = [&]() {
                    while (p < n && (vocab_raw[p] == ' ' || vocab_raw[p] == '\t' || vocab_raw[p] == '\n' || vocab_raw[p] == '\r')) ++p;
                };
                auto parse_str = [&](std::string& s) -> bool {
                    if (p >= n || vocab_raw[p] != '"') return false;
                    ++p;
                    s.clear();
                    while (p < n) {
                        unsigned char c = static_cast<unsigned char>(vocab_raw[p++]);
                        if (c == '"') return true;
                        if (c != '\\') { s.push_back(static_cast<char>(c)); continue; }
                        if (p >= n) return false;
                        char e = vocab_raw[p++];
                        switch (e) {
                            case '"':  s.push_back('"'); break;
                            case '\\': s.push_back('\\'); break;
                            case '/':  s.push_back('/'); break;
                            case 'b':  s.push_back('\b'); break;
                            case 'f':  s.push_back('\f'); break;
                            case 'n':  s.push_back('\n'); break;
                            case 'r':  s.push_back('\r'); break;
                            case 't':  s.push_back('\t'); break;
                            case 'u': {
                                if (p + 4 > n) return false;
                                uint32_t cp = 0;
                                for (int k = 0; k < 4; ++k) {
                                    char hc = vocab_raw[p++];
                                    int hv = (hc >= '0' && hc <= '9') ? (hc - '0')
                                           : (hc >= 'a' && hc <= 'f') ? (10 + hc - 'a')
                                           : (hc >= 'A' && hc <= 'F') ? (10 + hc - 'A') : -1;
                                    if (hv < 0) return false;
                                    cp = (cp << 4) | static_cast<uint32_t>(hv);
                                }
                                if (cp >= 0xD800u && cp <= 0xDBFFu && p + 6 <= n &&
                                    vocab_raw[p] == '\\' && vocab_raw[p + 1] == 'u') {
                                    uint32_t lo = 0;
                                    bool ok_lo = true;
                                    for (int k = 0; k < 4; ++k) {
                                        char hc = vocab_raw[p + 2 + k];
                                        int hv = (hc >= '0' && hc <= '9') ? (hc - '0')
                                               : (hc >= 'a' && hc <= 'f') ? (10 + hc - 'a')
                                               : (hc >= 'A' && hc <= 'F') ? (10 + hc - 'A') : -1;
                                        if (hv < 0) { ok_lo = false; break; }
                                        lo = (lo << 4) | static_cast<uint32_t>(hv);
                                    }
                                    if (ok_lo && lo >= 0xDC00u && lo <= 0xDFFFu) {
                                        p += 6;
                                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                                    }
                                }
                                append_utf8(s, cp);
                                break;
                            }
                            default: s.push_back(e); break;
                        }
                    }
                    return false;
                };

                skip_ws();
                if (p < n && vocab_raw[p] == '{') {
                    ++p;
                    std::string tok;
                    while (p < n) {
                        skip_ws();
                        if (p < n && vocab_raw[p] == '}') break;
                        if (!parse_str(tok)) break;
                        skip_ws();
                        if (p >= n || vocab_raw[p] != ':') break;
                        ++p;
                        skip_ws();
                        char* ep = nullptr;
                        long tid = std::strtol(vocab_raw.c_str() + p, &ep, 10);
                        if (ep == vocab_raw.c_str() + p) break;
                        p = static_cast<size_t>(ep - vocab_raw.c_str());
                        if (tid >= 0) {
                            if (tid > max_id) max_id = static_cast<int>(tid);
                            entries.emplace_back(static_cast<int32_t>(tid), decode_piece(tok));
                        }
                        skip_ws();
                        if (p < n && vocab_raw[p] == ',') ++p;
                    }
                } else if (p < n && vocab_raw[p] == '[') {
                    // Unigram tokenizer.json format: [["piece", score], ...]
                    ++p;
                    int32_t tid = 0;
                    std::string tok;
                    while (p < n) {
                        skip_ws();
                        if (p < n && vocab_raw[p] == ']') break;
                        if (vocab_raw[p] != '[') break;
                        ++p;
                        skip_ws();
                        if (!parse_str(tok)) break;
                        // Skip until matching ']'
                        while (p < n && vocab_raw[p] != ']') ++p;
                        if (p < n && vocab_raw[p] == ']') ++p;
                        if (tid > max_id) max_id = tid;
                        entries.emplace_back(tid, decode_piece(tok));
                        ++tid;
                        skip_ws();
                        if (p < n && vocab_raw[p] == ',') ++p;
                    }
                }
            }
        }

        // Parse `added_tokens` (small array) for special tokens & Muse channel markers
        SpecialTokenIds sids;
        std::vector<std::tuple<int32_t, std::string, bool>> added;
        std::string added_raw;
        if (JsonValue::extract_top_level_field(raw, "added_tokens", added_raw)) {
            JsonValue arr;
            if (JsonValue::parse(added_raw, arr) && arr.is_array()) {
                for (const auto& item : arr.arr_val) {
                    if (!item.is_object()) continue;
                    const JsonValue* idv = item.find("id");
                    const JsonValue* cv  = item.find("content");
                    const JsonValue* spv = item.find("special");
                    if (!idv || !idv->is_number() || !cv || !cv->is_string()) continue;
                    int32_t tid = static_cast<int32_t>(idv->as_int(-1));
                    if (tid < 0) continue;
                    if (tid > max_id) max_id = tid;
                    bool is_sp = spv && spv->is_bool() && spv->bool_val;
                    const std::string& content = cv->str_val;
                    if (content == "<|start|>")       sids.start   = tid;
                    else if (content == "<|message|>") sids.message = tid;
                    else if (content == "<|eom|>")     sids.eom     = tid;
                    else if (content == "<|eot|>")     sids.eot     = tid;
                    else if (content == "<|end_of_text|>") sids.eos = tid;
                    added.emplace_back(tid, content, is_sp);
                }
            }
        }

        const int final_v = std::max(expected_vocab_size, max_id + 1);
        if (final_v <= 0) {
            if (err) *err = "no vocabulary entries found in tokenizer.json";
            return false;
        }
        std::vector<std::string> tok_vec(static_cast<size_t>(final_v));
        std::vector<uint8_t> sp_vec(static_cast<size_t>(final_v), 0);
        for (auto& kv : entries) {
            if (kv.first >= 0 && kv.first < final_v) {
                tok_vec[static_cast<size_t>(kv.first)] = std::move(kv.second);
            }
        }
        for (const auto& at : added) {
            int32_t tid = std::get<0>(at);
            const std::string& content = std::get<1>(at);
            bool is_sp = std::get<2>(at);
            if (tid >= 0 && tid < final_v) {
                if (is_sp) {
                    sp_vec[static_cast<size_t>(tid)] = 1;
                    tok_vec[static_cast<size_t>(tid)].clear();
                } else if (tok_vec[static_cast<size_t>(tid)].empty()) {
                    tok_vec[static_cast<size_t>(tid)] = content;
                }
            }
        }
        build(std::move(tok_vec), std::move(sp_vec), sids);
        return true;
    }

private:
    void rebuild_indices() {
        for (auto& b : first_byte_buckets_) b.clear();
        plain_str_bitset_.assign(bitset_words(), 0ULL);
        str_candidate_tokens_.clear();

        for (int32_t tid = 0; tid < vocab_size_; ++tid) {
            if (is_special_[static_cast<size_t>(tid)]) continue;
            const std::string& tb = tokens_[static_cast<size_t>(tid)];
            if (tb.empty()) continue;
            const uint8_t fb = static_cast<uint8_t>(tb[0]);
            first_byte_buckets_[fb].push_back(tid);

            bool has_ctrl = false;
            bool has_quote_or_bs = false;
            for (unsigned char c : tb) {
                if (c < 0x20u) { has_ctrl = true; break; }
                // A quote can end the string before a newline. Let the
                // parser check the rest, including escapes and field names.
                if (c == '"' || c == '\\') { has_quote_or_bs = true; break; }
            }
            if (!has_ctrl) {
                if (!has_quote_or_bs) {
                    plain_str_bitset_[static_cast<size_t>(tid) >> 6] |= (1ULL << (static_cast<unsigned>(tid) & 63u));
                } else {
                    str_candidate_tokens_.push_back(tid);
                }
            }
        }
    }

    int vocab_size_ = 0;
    std::vector<std::string> tokens_;
    std::vector<uint8_t>     is_special_;
    SpecialTokenIds          special_ids_;
    std::array<std::vector<int32_t>, 256> first_byte_buckets_;
    std::vector<uint64_t>    plain_str_bitset_;
    std::vector<int32_t>     str_candidate_tokens_;
};

// ============================================================================
// 8. Muse Channel-Aware Constrained Decoding Session
//    Skips Muse's `to=self` reasoning channel & header tokens cleanly, and
//    activates the compiled JSON Schema FSM as soon as `to=user<|message|>`
//    (or a direct non-channel body) begins!
// ============================================================================

class MuseConstrainedSession {
public:
    enum class ChannelPhase : uint8_t {
        Header = 0,     // reading `to=self` / `to=user` before `<|message|>`
        SkipChannel,    // inside `to=self` reasoning or tool channel until `<|eom|>` / `<|start|>`
        JsonActive,     // inside `to=user` body: JSON Schema FSM actively masks every token!
        Done,           // end of turn reached
    };

    MuseConstrainedSession(
        const CompiledVocab& vocab,
        std::shared_ptr<const CompiledSchema> schema,
        BitmaskLruCache* cache,
        const std::vector<int32_t>& prompt_tokens,
        const std::vector<int32_t>& eos_and_stop_ids,
        bool allow_tool_calls = false)
        : vocab_(vocab),
          fsm_(std::move(schema)),
          cache_(cache),
          sids_(vocab.special_ids()),
          stop_ids_(eos_and_stop_ids)
    {
        auto add_stop = [&](int32_t tid) {
            if (tid >= 0 && tid < vocab_.vocab_size() &&
                std::find(stop_ids_.begin(), stop_ids_.end(), tid) == stop_ids_.end()) {
                stop_ids_.push_back(tid);
            }
        };
        // EOM separates messages. A tool call can follow a complete JSON value.
        if (allow_tool_calls) add_stop(sids_.eom);
        add_stop(sids_.eot);
        add_stop(sids_.eos);
        std::sort(stop_ids_.begin(), stop_ids_.end());

        // Determine initial channel phase from prompt tail:
        // If tokenizer has Muse channel tokens AND prompt has an unclosed `<|start|>`
        // near the end (e.g., `<|start|>assistant`), wait for `to=user<|message|>`.
        // Otherwise activate JSON FSM immediately!
        phase_ = ChannelPhase::JsonActive;
        if (sids_.start >= 0 && sids_.message >= 0 && !prompt_tokens.empty()) {
            const size_t scan_lo = (prompt_tokens.size() > 16) ? (prompt_tokens.size() - 16) : 0;
            for (size_t i = prompt_tokens.size(); i > scan_lo; --i) {
                const int32_t t = prompt_tokens[i - 1];
                if (t == sids_.message) {
                    phase_ = ChannelPhase::JsonActive;
                    break;
                }
                if (t == sids_.start) {
                    phase_ = ChannelPhase::Header;
                    // Collect any header bytes already present after <|start|> in the prompt
                    for (size_t j = i; j < prompt_tokens.size(); ++j) {
                        header_buf_ += vocab_.token_bytes(prompt_tokens[j]);
                    }
                    break;
                }
            }
        }
    }

    ChannelPhase phase() const noexcept { return phase_; }
    const JsonSchemaFsm& fsm() const noexcept { return fsm_; }

    // Called by MuseEngine::generate before sampling each token with `generated` = tokens emitted so far.
    // Fills `allowed_bitset` (or clears it when no constraint applies on this step, e.g. `to=self`).
    void next_mask(const std::vector<int32_t>& generated, std::vector<uint64_t>& allowed_bitset) {
        while (consumed_ < generated.size()) {
            observe_token(generated[consumed_++]);
        }
        if (phase_ != ChannelPhase::JsonActive || !fsm_.valid()) {
            allowed_bitset.clear();
            return;
        }
        vocab_.compute_allowed_bitset(fsm_, stop_ids_, cache_, allowed_bitset);
    }

private:
    static std::string parse_recipient(const std::string& hdr) {
        size_t pos = hdr.find("to=");
        if (pos == std::string::npos) return "user";
        pos += 3;
        size_t end = pos;
        while (end < hdr.size()) {
            unsigned char c = static_cast<unsigned char>(hdr[end]);
            if (c <= ' ' || c == '<') break;
            ++end;
        }
        return hdr.substr(pos, end - pos);
    }

    void observe_token(int32_t tid) {
        if (tid == sids_.eot || tid == sids_.eos) {
            phase_ = ChannelPhase::Done;
            return;
        }
        if (phase_ == ChannelPhase::Header) {
            if (tid == sids_.message) {
                const std::string rec = parse_recipient(header_buf_);
                header_buf_.clear();
                if (rec == "self") {
                    phase_ = ChannelPhase::SkipChannel;
                } else if (rec == "user" || rec == "commentary" || rec.empty()) {
                    // All visible messages contribute to one JSON value, even
                    // when a tool or reasoning channel comes between them.
                    phase_ = ChannelPhase::JsonActive;
                } else {
                    phase_ = ChannelPhase::SkipChannel;
                }
                return;
            }
            if (tid == sids_.start || tid == sids_.eom) {
                header_buf_.clear();
                return;
            }
            header_buf_ += vocab_.token_bytes(tid);
            return;
        }

        if (phase_ == ChannelPhase::SkipChannel) {
            if (tid == sids_.eom || tid == sids_.start) {
                header_buf_.clear();
                phase_ = ChannelPhase::Header;
            }
            return;
        }

        if (phase_ == ChannelPhase::JsonActive) {
            if (tid == sids_.eom || tid == sids_.start) {
                header_buf_.clear();
                phase_ = ChannelPhase::Header;
                return;
            }
            if (!vocab_.is_special(tid)) {
                const std::string& tb = vocab_.token_bytes(tid);
                if (!tb.empty()) {
                    fsm_.feed_bytes(tb.data(), tb.size());
                }
            }
        }
    }

    const CompiledVocab& vocab_;
    JsonSchemaFsm        fsm_;
    BitmaskLruCache*     cache_ = nullptr;
    SpecialTokenIds      sids_;
    std::vector<int32_t> stop_ids_;
    ChannelPhase         phase_ = ChannelPhase::JsonActive;
    std::string          header_buf_;
    size_t               consumed_ = 0;
};

} // namespace muse::json_fsm
