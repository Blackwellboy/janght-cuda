#pragma once

#include "hy41_engine.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <optional>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace hy41::server {

// ============================================================================
// O(N) Flat Byte Trie for Special/Added Token Matching
// - 256-bit start_mask[4]: 1-cycle reject on non-start bytes
// - Compact sorted edges in a contiguous vector: cache-friendly O(L_max) lookup
// - Strict O(N) worst-case runtime (immune to O(N^2) special-token DoS)
// ============================================================================
class SpecialTokenTrie {
public:
    struct TrieEdge {
        uint8_t  byte = 0;
        uint32_t next = 0;
    };

    struct TrieNode {
        int32_t  token_id   = -1;
        uint32_t edge_begin = 0;
        uint16_t edge_count = 0;
    };

    void clear() noexcept {
        nodes_.clear();
        edges_.clear();
        start_mask_[0] = start_mask_[1] = start_mask_[2] = start_mask_[3] = 0ULL;
        max_len_ = 0;
        num_tokens_ = 0;
    }

    void build(const std::vector<std::pair<std::string, int32_t>>& tokens) {
        clear();
        if (tokens.empty()) return;

        struct BuildNode {
            int32_t token_id = -1;
            std::vector<TrieEdge> edges;
        };
        std::vector<BuildNode> bnodes(1);

        for (const auto& kv : tokens) {
            const std::string& tok = kv.first;
            const int32_t id = kv.second;
            if (tok.empty() || id < 0) continue;
            const uint8_t b0 = static_cast<uint8_t>(tok[0]);
            start_mask_[b0 >> 6] |= (1ULL << (b0 & 63));
            if (tok.size() > max_len_) max_len_ = tok.size();

            uint32_t cur = 0;
            for (unsigned char ch : tok) {
                const uint8_t b = static_cast<uint8_t>(ch);
                uint32_t nxt = 0;
                bool found = false;
                for (const auto& e : bnodes[cur].edges) {
                    if (e.byte == b) { nxt = e.next; found = true; break; }
                }
                if (!found) {
                    nxt = static_cast<uint32_t>(bnodes.size());
                    bnodes[cur].edges.push_back(TrieEdge{b, nxt});
                    bnodes.emplace_back();
                }
                cur = nxt;
            }
            if (bnodes[cur].token_id < 0) {
                bnodes[cur].token_id = id;
                ++num_tokens_;
            }
        }

        nodes_.resize(bnodes.size());
        size_t total_edges = 0;
        for (const auto& bn : bnodes) total_edges += bn.edges.size();
        edges_.reserve(total_edges);

        for (size_t u = 0; u < bnodes.size(); ++u) {
            auto& be = bnodes[u].edges;
            std::sort(be.begin(), be.end(),
                      [](const TrieEdge& a, const TrieEdge& b) { return a.byte < b.byte; });
            nodes_[u].token_id   = bnodes[u].token_id;
            nodes_[u].edge_begin = static_cast<uint32_t>(edges_.size());
            nodes_[u].edge_count = static_cast<uint16_t>(be.size());
            edges_.insert(edges_.end(), be.begin(), be.end());
        }
    }

    inline bool can_start(uint8_t b) const noexcept {
        return (start_mask_[b >> 6] & (1ULL << (b & 63))) != 0ULL;
    }

    // Returns longest matching token_id >= 0 (setting matched_len), or -1 if no match.
    inline int32_t match_longest(const char* data, size_t len, size_t& matched_len) const noexcept {
        if (len == 0 || nodes_.empty()) return -1;
        const uint8_t b0 = static_cast<uint8_t>(data[0]);
        if ((start_mask_[b0 >> 6] & (1ULL << (b0 & 63))) == 0ULL) return -1;

        uint32_t node = 0;
        int32_t best_id = -1;
        size_t best_len = 0;
        const size_t lim = (len < max_len_) ? len : max_len_;

        for (size_t k = 0; k < lim; ++k) {
            const uint8_t b = static_cast<uint8_t>(data[k]);
            const TrieNode& nd = nodes_[node];
            const uint32_t beg = nd.edge_begin;
            const uint32_t cnt = nd.edge_count;
            if (cnt == 0) break;

            uint32_t next_node = 0;
            bool found = false;
            if (cnt <= 8u) {
                for (uint32_t e = beg; e < beg + cnt; ++e) {
                    const uint8_t eb = edges_[e].byte;
                    if (eb == b) { next_node = edges_[e].next; found = true; break; }
                    if (eb > b) break;
                }
            } else {
                uint32_t lo = beg;
                uint32_t hi = beg + cnt;
                while (lo < hi) {
                    const uint32_t mid = lo + ((hi - lo) >> 1);
                    const uint8_t mb = edges_[mid].byte;
                    if (mb == b) { next_node = edges_[mid].next; found = true; break; }
                    if (mb < b) lo = mid + 1;
                    else hi = mid;
                }
            }
            if (!found) break;
            node = next_node;
            if (nodes_[node].token_id >= 0) {
                best_id = nodes_[node].token_id;
                best_len = k + 1;
            }
        }
        if (best_id >= 0) matched_len = best_len;
        return best_id;
    }

    size_t num_nodes() const noexcept { return nodes_.size(); }
    size_t num_tokens() const noexcept { return num_tokens_; }
    size_t max_len() const noexcept { return max_len_; }
    bool empty() const noexcept { return num_tokens_ == 0; }

private:
    std::vector<TrieNode> nodes_;
    std::vector<TrieEdge> edges_;
    uint64_t start_mask_[4] = {0ULL, 0ULL, 0ULL, 0ULL};
    size_t max_len_ = 0;
    size_t num_tokens_ = 0;
};

// ============================================================================
// 4 ms Zero-Overhead Smooth SSE Token Pacer
// - Zero overhead (0 ns, no clock_gettime, no sleep) when active_prefills == 0
//   or when pace_ms <= 0.
// - Immediate Token 0 emission (0 ms added to TTFT).
// - When active_prefills > 0 and bursts arrive, drips at pace_ms.
// - Terminal/done events flush immediately via emit_terminal().
// ============================================================================
class SsePacer {
public:
    SsePacer(const std::atomic<int>& active_prefills, int pace_ms) noexcept
        : active_prefills_(active_prefills), pace_ms_(pace_ms) {}

    template <typename SendFn>
    bool emit(const std::string& sse_chunk, SendFn&& send_fn) {
        const uint64_t idx = emitted_++;
        if (pace_ms_ <= 0 || active_prefills_.load(std::memory_order_relaxed) <= 0) {
            return send_fn(sse_chunk);
        }
        if (idx == 0) {
            // Immediate TTFT: send Token 0 before recording timestamp
            const bool ok = send_fn(sse_chunk);
            last_emit_ = std::chrono::steady_clock::now();
            has_last_ = true;
            return ok;
        }
        const auto now = std::chrono::steady_clock::now();
        if (has_last_) {
            const auto target = last_emit_ + std::chrono::milliseconds(pace_ms_);
            if (now < target) {
                std::this_thread::sleep_until(target);
            }
        }
        const bool ok = send_fn(sse_chunk);
        last_emit_ = std::chrono::steady_clock::now();
        has_last_ = true;
        return ok;
    }

    template <typename SendFn>
    bool emit_terminal(const std::string& sse_chunk, SendFn&& send_fn) {
        if constexpr (std::is_invocable_v<SendFn, const std::string&, bool>)
            return send_fn(sse_chunk, true);
        else
            return send_fn(sse_chunk);
    }

    uint64_t emitted_count() const noexcept { return emitted_; }

private:
    const std::atomic<int>& active_prefills_;
    int pace_ms_ = 4;
    uint64_t emitted_ = 0;
    bool has_last_ = false;
    std::chrono::steady_clock::time_point last_emit_{};
};

// ============================================================================
// Native HuggingFace tokenizer.json BPE Tokenizer + Hy4.1 Chat Template
// + Thinking (<think:opensource>...</think:opensource>) & Tool-Call Parser
// ============================================================================

struct ChatMessage {
    std::string role;
    std::string content;
    std::string reasoning_content;
    std::string tool_call_id;
    std::string tool_calls_json;
    bool saved_thought_only = false;
};

// Indices for a run of parallel results. Empty means keep the input order.
std::vector<size_t> tool_result_order(const std::vector<ChatMessage>& messages, size_t first, size_t end,
                                      const std::vector<std::string>& ids);

struct ParsedOutput {
    std::string reasoning;
    std::string content;
    std::string tool_calls_json; // JSON array if tool calls present
};

class Hy41Tokenizer {
public:
    bool load(const std::string& tokenizer_json_path, std::string* err = nullptr);
    bool loaded() const noexcept { return loaded_; }

    std::vector<int32_t> encode(const std::string& text, bool add_special = false) const;
    std::string decode(const std::vector<int32_t>& ids, bool skip_special = false) const;
    std::string decode_token(int32_t id) const;

    size_t vocab_size() const noexcept;
    bool is_special_token(int32_t id) const noexcept;
    int32_t token_to_id(const std::string& tok) const noexcept;
    const SpecialTokenTrie& special_trie() const noexcept;

    // Exact Hy4.1 chat_template.jinja renderer (`reasoning_effort`: "high" or "no_think")
    std::string apply_chat_template(
        const std::vector<ChatMessage>& messages,
        const std::string& reasoning_effort = "high",
        const std::string& tools_json = "",
        bool add_generation_prompt = true,
        std::optional<bool> preserved_thinking = std::nullopt, bool require_tool = false) const;

    // Parse <think:opensource>...</think:opensource> and <tool_calls:opensource>...</tool_calls:opensource>
    // `thinking`: the prompt already opened the think block, so text with no closing tag is all reasoning.
    static ParsedOutput parse_assistant_output(const std::string& text, bool thinking = false);

    int32_t bos_id() const noexcept { return kBosTokId; }
    int32_t eos_id() const noexcept { return kEosTokId; }

private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
    bool loaded_ = false;
};

// JSON helpers shared by the tokenizer and the server. `i` moves past what was read.
bool json_read_string(const std::string& s, size_t& i, std::string& out);
void json_skip_value(const std::string& s, size_t& i);

struct ServerConfig {
    std::string host            = "0.0.0.0";
    int         port            = 8000;
    std::string served_name     = "hy4.1-flash";
    std::string tokenizer_path;
};

// Blocking HTTP/1.1 + SSE server supporting:
//  - GET    /health
//  - GET    /v1/models
//  - POST   /v1/chat/completions  (OpenAI streaming & non-streaming, reasoning_content, tool_calls, response_format)
//  - POST   /v1/completions       (OpenAI streaming & non-streaming)
//  - POST   /v1/messages          (Anthropic streaming & non-streaming, exact stop_sequence)
//  - POST   /v1/responses         (OpenAI Stateful Responses API, streaming & non-streaming, text.format)
//  - GET    /v1/responses/{id}
//  - DELETE /v1/responses/{id}
int run_http_server(Hy41Engine& engine, const Hy41Tokenizer& tok, const ServerConfig& cfg);

} // namespace hy41::server
