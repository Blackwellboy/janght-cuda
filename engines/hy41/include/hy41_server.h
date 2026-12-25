#pragma once

#include "hy41_engine.h"

#include <cstdint>
#include <string>
#include <vector>

namespace hy41::server {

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
};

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

    // Exact Hy4.1 chat_template.jinja renderer (`reasoning_effort`: "high" or "no_think")
    std::string apply_chat_template(
        const std::vector<ChatMessage>& messages,
        const std::string& reasoning_effort = "high",
        const std::string& tools_json = "",
        bool add_generation_prompt = true) const;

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
//  - GET  /health
//  - GET  /v1/models
//  - POST /v1/chat/completions  (OpenAI streaming & non-streaming, reasoning_content, tool_calls)
//  - POST /v1/completions       (OpenAI streaming & non-streaming)
//  - POST /v1/messages          (Anthropic streaming & non-streaming)
int run_http_server(Hy41Engine& engine, const Hy41Tokenizer& tok, const ServerConfig& cfg);

} // namespace hy41::server
