// ============================================================================
// hy41_server.cpp — Zero-Dependency OpenAI + Anthropic HTTP/1.1 + SSE Server
//                   for Hy4.1-flash on 2x / 4x DGX Spark
//
// Endpoints:
//   GET  /health
//   GET  /v1/models
//   POST /v1/chat/completions  (streaming SSE & non-streaming, reasoning_content)
//   POST /v1/completions       (streaming SSE & non-streaming)
//   POST /v1/messages          (Anthropic Messages API, streaming & non-streaming)
// ============================================================================

#include "hy41_server.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace hy41::server {
namespace {

static std::atomic<bool> g_stop{false};
static void sig_handler(int) { g_stop.store(true); }

// Length of the UTF-8 character at s[i]: 0 if it is not valid, -1 if the text ends inside it.
static int utf8_len(const std::string& s, size_t i) {
    const auto at = [&](size_t k) { return static_cast<unsigned char>(s[k]); };
    const unsigned char c = at(i);
    const int len = c < 0x80 ? 1 : (c >= 0xC2 && c < 0xE0) ? 2 : (c >= 0xE0 && c < 0xF0) ? 3 : (c >= 0xF0 && c < 0xF5) ? 4 : 0;
    for (int k = 1; k < len; ++k) {
        if (i + k >= s.size()) return -1;
        const unsigned char d = at(i + k);
        if ((d & 0xC0) != 0x80) return 0;
        if (k == 1 && ((c == 0xE0 && d < 0xA0) || (c == 0xED && d >= 0xA0) || (c == 0xF0 && d < 0x90) || (c == 0xF4 && d >= 0x90))) return 0;
    }
    return len;
}

// Moves the finished characters out of `pending`. One token can end in the middle of a character;
// those bytes stay for the next token.
static std::string take_finished_utf8(std::string& pending) {
    size_t end = pending.size();
    for (size_t i = pending.size() > 3 ? pending.size() - 3 : 0; i < pending.size(); ++i) {
        if (utf8_len(pending, i) == -1) { end = i; break; }
    }
    std::string out = pending.substr(0, end);
    pending.erase(0, end);
    return out;
}

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (size_t i = 0; i < s.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c >= 0x80) {
            const int len = utf8_len(s, i);
            if (len <= 0) { out += "\xEF\xBF\xBD"; continue; } // not UTF-8: U+FFFD keeps the JSON valid
            out.append(s, i, static_cast<size_t>(len));
            i += static_cast<size_t>(len) - 1;
            continue;
        }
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

static bool send_all(int fd, const void* buf, size_t n) {
    const char* p = static_cast<const char*>(buf);
    while (n > 0) {
        ssize_t r = ::send(fd, p, n, MSG_NOSIGNAL);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return false;
        }
        p += r;
        n -= static_cast<size_t>(r);
    }
    return true;
}

static void send_http(int fd, int status, const char* ctype, const std::string& body) {
    char hdr[512];
    int n = std::snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d OK\r\nContent-Type: %s\r\nContent-Length: %zu\r\n"
        "Access-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
        status, ctype, body.size());
    send_all(fd, hdr, static_cast<size_t>(n));
    if (!body.empty()) send_all(fd, body.data(), body.size());
}

static void send_sse_headers(int fd) {
    const char* hdr =
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
    send_all(fd, hdr, std::strlen(hdr));
}

static void skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
}

// Finds `key` among the top-level keys of the object starting at body[i], leaving `i` at its value.
static bool find_json_key(const std::string& body, const std::string& key, size_t& i) {
    skip_ws(body, i);
    if (i >= body.size() || body[i] != '{') return false;
    ++i;
    std::string k;
    while (json_read_string(body, i, k)) {
        skip_ws(body, i);
        if (i >= body.size() || body[i] != ':') return false;
        ++i;
        skip_ws(body, i);
        if (k == key) return i < body.size();
        json_skip_value(body, i);
        skip_ws(body, i);
        if (i >= body.size() || body[i] != ',') return false;
        ++i;
    }
    return false;
}

// Calls fn(pos) at the start of each element of the array starting at body[i].
template <class Fn>
static void for_json_array(const std::string& body, size_t i, Fn fn) {
    ++i;
    while (true) {
        skip_ws(body, i);
        if (i >= body.size() || body[i] == ']') return;
        const size_t start = i;
        fn(start);
        json_skip_value(body, i);
        skip_ws(body, i);
        if (i <= start || i >= body.size() || body[i] != ',') return;
        ++i;
    }
}

static bool extract_json_string(const std::string& body, const std::string& key, std::string& out, size_t p = 0) {
    std::string v;
    if (!find_json_key(body, key, p) || !json_read_string(body, p, v)) return false;
    out = std::move(v);
    return true;
}

// Text given either as a string or as a list of strings or {"type":"text","text":...} parts.
static bool extract_json_text(const std::string& body, const std::string& key, std::string& out,
                              size_t p = 0, const char* sep = "") {
    if (extract_json_string(body, key, out, p)) return true;
    if (!find_json_key(body, key, p) || body[p] != '[') return false;
    out.clear();
    for_json_array(body, p, [&](size_t part) {
        std::string text;
        if (!json_read_string(body, part, text) && !extract_json_string(body, "text", text, part)) return;
        if (!out.empty()) out += sep;
        out += text;
    });
    return true;
}

static bool extract_json_bool(const std::string& body, const std::string& key, bool def) {
    size_t p = 0;
    if (!find_json_key(body, key, p)) return def;
    if (body.compare(p, 4, "true") == 0) return true;
    if (body.compare(p, 5, "false") == 0) return false;
    return def;
}

static double extract_json_num(const std::string& body, const std::string& key, double def) {
    size_t p = 0;
    if (!find_json_key(body, key, p)) return def;
    char* end = nullptr;
    double v = std::strtod(body.c_str() + p, &end);
    return (end != body.c_str() + p) ? v : def;
}

static std::vector<ChatMessage> extract_messages(const std::string& body) {
    std::vector<ChatMessage> msgs;
    size_t p = 0;
    if (!find_json_key(body, "messages", p) || body[p] != '[') return msgs;
    for_json_array(body, p, [&](size_t obj) {
        ChatMessage m;
        extract_json_string(body, "role", m.role, obj);
        extract_json_text(body, "content", m.content, obj);
        extract_json_string(body, "reasoning_content", m.reasoning_content, obj);
        if (m.role == "developer") m.role = "system"; // OpenAI's newer name for it
        if (!m.role.empty()) msgs.push_back(std::move(m));
    });
    return msgs;
}

} // namespace

int run_http_server(Hy41Engine& engine, const Hy41Tokenizer& tok, const ServerConfig& cfg) {
    ::signal(SIGINT, sig_handler);
    ::signal(SIGTERM, sig_handler);
    ::signal(SIGPIPE, SIG_IGN);

    int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) { std::perror("socket"); return 1; }
    int one = 1;
    ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(cfg.port));
    if (cfg.host == "0.0.0.0" || cfg.host.empty()) addr.sin_addr.s_addr = INADDR_ANY;
    else if (::inet_pton(AF_INET, cfg.host == "localhost" ? "127.0.0.1" : cfg.host.c_str(), &addr.sin_addr) != 1) {
        // Going on would leave the address at 0.0.0.0, open to the whole network.
        std::fprintf(stderr, "[hy41_serve] --host needs an IPv4 address or localhost, not \"%s\"\n", cfg.host.c_str());
        ::close(lfd);
        engine.stop_workers();
        return 1;
    }

    if (::bind(lfd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0 || ::listen(lfd, 16) != 0) {
        std::perror("bind/listen");
        ::close(lfd);
        return 1;
    }

    std::fprintf(stderr, "[hy41_serve] Listening on http://%s:%d (model=%s, TP=%d, DFly2.1=%s)\n",
                 cfg.host.c_str(), cfg.port, cfg.served_name.c_str(),
                 engine.world_size(), engine.has_dfly2() ? "ON" : "OFF");

    std::mutex eng_mu;
    uint64_t req_counter = 1;

    while (!g_stop.load()) {
        struct timeval tv{1, 0};
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(lfd, &rfds);
        if (::select(lfd + 1, &rfds, nullptr, nullptr, &tv) <= 0) continue;

        int cfd = ::accept(lfd, nullptr, nullptr);
        if (cfd < 0) continue;
        ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

        // Read HTTP request headers + body
        std::string req;
        req.reserve(8192);
        char buf[4096];
        size_t hdr_end = std::string::npos;
        size_t content_len = 0;
        while (true) {
            ssize_t r = ::recv(cfd, buf, sizeof(buf), 0);
            if (r <= 0) break;
            req.append(buf, static_cast<size_t>(r));
            if (hdr_end == std::string::npos) {
                hdr_end = req.find("\r\n\r\n");
                if (hdr_end != std::string::npos) {
                    size_t cl = req.find("Content-Length:");
                    if (cl == std::string::npos) cl = req.find("content-length:");
                    if (cl != std::string::npos && cl < hdr_end) {
                        content_len = std::strtoull(req.c_str() + cl + 15, nullptr, 10);
                    }
                }
            }
            if (hdr_end != std::string::npos && req.size() >= hdr_end + 4 + content_len) break;
        }

        if (hdr_end == std::string::npos) { ::close(cfd); continue; }
        std::string head = req.substr(0, hdr_end);
        std::string body = req.substr(hdr_end + 4, content_len);

        size_t sp1 = head.find(' ');
        size_t sp2 = (sp1 != std::string::npos) ? head.find(' ', sp1 + 1) : std::string::npos;
        std::string method = (sp1 != std::string::npos) ? head.substr(0, sp1) : "";
        std::string path   = (sp2 != std::string::npos) ? head.substr(sp1 + 1, sp2 - sp1 - 1) : "";

        if (method == "OPTIONS") {
            const char* resp = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\n"
                               "Access-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n\r\n";
            send_all(cfd, resp, std::strlen(resp));
            ::close(cfd);
            continue;
        }
        if (path == "/health") {
            send_http(cfd, 200, "application/json", "{\"status\":\"ok\"}");
            ::close(cfd);
            continue;
        }
        if (path == "/v1/models") {
            std::string m = "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(cfg.served_name) +
                            "\",\"object\":\"model\",\"owned_by\":\"janght-cuda\"}]}";
            send_http(cfd, 200, "application/json", m);
            ::close(cfd);
            continue;
        }

        const bool is_chat = (path == "/v1/chat/completions");
        const bool is_comp = (path == "/v1/completions");
        const bool is_anth = (path == "/v1/messages");
        if (!is_chat && !is_comp && !is_anth) {
            send_http(cfd, 404, "application/json", "{\"error\":\"not found\"}");
            ::close(cfd);
            continue;
        }

        SamplingParams sp;
        sp.max_tokens  = static_cast<int>(extract_json_num(body, "max_completion_tokens",
                                                           extract_json_num(body, "max_tokens", 512)));
        sp.temperature = static_cast<float>(extract_json_num(body, "temperature", 0.0));
        sp.top_p       = static_cast<float>(extract_json_num(body, "top_p", 1.0));
        sp.seed        = static_cast<uint64_t>(extract_json_num(body, "seed", 42));
        sp.use_dfly2   = extract_json_bool(body, "use_dfly2", true);
        const bool stream = extract_json_bool(body, "stream", false);

        std::string reasoning_effort = "high";
        extract_json_string(body, "reasoning_effort", reasoning_effort);

        std::string prompt_str;
        if (is_comp) {
            extract_json_text(body, "prompt", prompt_str);
        } else {
            auto msgs = extract_messages(body);
            std::string sys_top;
            if (is_anth && extract_json_text(body, "system", sys_top, 0, "\n") && !sys_top.empty()) {
                msgs.insert(msgs.begin(), ChatMessage{"system", sys_top, "", "", ""});
            }
            prompt_str = tok.apply_chat_template(msgs, reasoning_effort, "", true);
        }

        auto prompt_ids = tok.encode(prompt_str, false);
        if (prompt_ids.empty()) prompt_ids.push_back(kBosTokId);
        if (prompt_ids.size() > static_cast<size_t>(engine.max_seq_len())) {
            send_http(cfd, 400, "application/json",
                      "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"code\":\"context_length_exceeded\",\"message\":\"The prompt has " +
                      std::to_string(prompt_ids.size()) + " tokens, the limit is " + std::to_string(engine.max_seq_len()) + " (--max-seq)\"}}");
            ::close(cfd);
            continue;
        }

        std::string rid = "hy41-" + std::to_string(req_counter++);
        std::vector<int32_t> out_ids;
        StepTiming tm{};

        const bool thinking = !is_comp && reasoning_effort != "no_think"; // the prompt ends in <think:opensource>

        std::lock_guard<std::mutex> lk(eng_mu);
        if (stream) {
            send_sse_headers(cfd);
            bool in_think = thinking;
            std::string think_end_tag = "</think:opensource>";
            std::string pending;

            // Anthropic: thinking goes in its own block, followed by the text block.
            int block = 0;
            auto block_start = [&]() {
                return "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":" + std::to_string(block) +
                       ",\"content_block\":" + (in_think ? "{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}"
                                                        : "{\"type\":\"text\",\"text\":\"\"}") + "}\n\n";
            };
            auto block_stop = [&]() {
                return "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":" + std::to_string(block) + "}\n\n";
            };

            if (is_anth) {
                std::string ev = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"" + rid +
                                 "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" + json_escape(cfg.served_name) +
                                 "\",\"content\":[],\"usage\":{\"input_tokens\":" + std::to_string(prompt_ids.size()) +
                                 ",\"output_tokens\":0}}}\n\n" + block_start();
                send_all(cfd, ev.data(), ev.size());
            }

            auto send_piece = [&](const std::string& piece) -> bool {
                if (is_chat) {
                    bool is_think_piece = in_think;
                    if (in_think && piece == think_end_tag) {
                        in_think = false;
                        return true;
                    }
                    const char* field = is_think_piece ? "reasoning_content" : "content";
                    std::string chunk = "data: {\"id\":\"" + rid + "\",\"object\":\"chat.completion.chunk\",\"model\":\"" +
                                        json_escape(cfg.served_name) + "\",\"choices\":[{\"index\":0,\"delta\":{\"" +
                                        field + "\":\"" + json_escape(piece) + "\"},\"finish_reason\":null}]}\n\n";
                    return send_all(cfd, chunk.data(), chunk.size());
                } else if (is_comp) {
                    std::string chunk = "data: {\"id\":\"" + rid + "\",\"object\":\"text_completion\",\"model\":\"" +
                                        json_escape(cfg.served_name) + "\",\"choices\":[{\"index\":0,\"text\":\"" +
                                        json_escape(piece) + "\",\"finish_reason\":null}]}\n\n";
                    return send_all(cfd, chunk.data(), chunk.size());
                } else {
                    if (in_think && piece == think_end_tag) {
                        std::string ev = block_stop();
                        in_think = false;
                        ++block;
                        ev += block_start();
                        return send_all(cfd, ev.data(), ev.size());
                    }
                    std::string chunk = "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":" + std::to_string(block) +
                                        ",\"delta\":" + (in_think ? "{\"type\":\"thinking_delta\",\"thinking\":\"" : "{\"type\":\"text_delta\",\"text\":\"") +
                                        json_escape(piece) + "\"}}\n\n";
                    return send_all(cfd, chunk.data(), chunk.size());
                }
            };

            engine.generate(prompt_ids, sp, out_ids, &tm, [&](int32_t tid) -> bool {
                if (tid == kEosTokId) return true;
                std::string piece = tok.decode_token(tid);
                if (!pending.empty() && piece == think_end_tag) { send_piece(pending); pending.clear(); }
                pending += piece;
                piece = take_finished_utf8(pending);
                if (piece.empty()) return true;
                return send_piece(piece);
            });
            if (!pending.empty()) send_piece(pending); // cut off inside a character

            const bool cut = !out_ids.empty() && out_ids.back() != kEosTokId;
            if (is_anth) {
                std::string end_ev = block_stop() +
                                     "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"" +
                                     std::string(cut ? "max_tokens" : "end_turn") + "\"},\"usage\":{\"output_tokens\":" +
                                     std::to_string(out_ids.size()) + "}}\n\n"
                                     "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
                send_all(cfd, end_ev.data(), end_ev.size());
            } else {
                std::string done = "data: {\"id\":\"" + rid + "\",\"choices\":[{\"index\":0," + (is_comp ? "\"text\":\"\"" : "\"delta\":{}") +
                                   ",\"finish_reason\":\"" + (cut ? "length" : "stop") + "\"}],"
                                   "\"usage\":{\"prompt_tokens\":" + std::to_string(tm.prompt_tokens) +
                                   ",\"completion_tokens\":" + std::to_string(tm.generated_tokens) +
                                   ",\"total_tokens\":" + std::to_string(tm.prompt_tokens + tm.generated_tokens) + "}}\n\n"
                                   "data: [DONE]\n\n";
                send_all(cfd, done.data(), done.size());
            }
        } else {
            engine.generate(prompt_ids, sp, out_ids, &tm);
            const bool cut = !out_ids.empty() && out_ids.back() != kEosTokId; // max_tokens or context limit
            const std::string finish = cut ? "length" : "stop";
            if (!out_ids.empty() && !cut) out_ids.pop_back();
            std::string raw_text = tok.decode(out_ids, false);
            if (is_comp) {
                std::string resp = "{\"id\":\"" + rid + "\",\"object\":\"text_completion\",\"model\":\"" +
                                   json_escape(cfg.served_name) + "\",\"choices\":[{\"index\":0,\"text\":\"" +
                                   json_escape(raw_text) + "\",\"finish_reason\":\"" + finish + "\"}],"
                                   "\"usage\":{\"prompt_tokens\":" + std::to_string(tm.prompt_tokens) +
                                   ",\"completion_tokens\":" + std::to_string(tm.generated_tokens) +
                                   ",\"total_tokens\":" + std::to_string(tm.prompt_tokens + tm.generated_tokens) + "}}";
                send_http(cfd, 200, "application/json", resp);
            } else if (is_anth) {
                auto parsed = Hy41Tokenizer::parse_assistant_output(raw_text, thinking);
                std::string resp = "{\"id\":\"" + rid + "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" +
                                   json_escape(cfg.served_name) + "\",\"content\":[{\"type\":\"text\",\"text\":\"" +
                                   json_escape(parsed.content) + "\"}],\"stop_reason\":\"" + (cut ? "max_tokens" : "end_turn") + "\","
                                   "\"usage\":{\"input_tokens\":" + std::to_string(tm.prompt_tokens) +
                                   ",\"output_tokens\":" + std::to_string(tm.generated_tokens) + "}}";
                send_http(cfd, 200, "application/json", resp);
            } else {
                auto parsed = Hy41Tokenizer::parse_assistant_output(raw_text, thinking);
                std::string resp = "{\"id\":\"" + rid + "\",\"object\":\"chat.completion\",\"model\":\"" +
                                   json_escape(cfg.served_name) + "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\","
                                   "\"content\":\"" + json_escape(parsed.content) + "\",\"reasoning_content\":\"" +
                                   json_escape(parsed.reasoning) + "\"},\"finish_reason\":\"" + finish + "\"}],"
                                   "\"usage\":{\"prompt_tokens\":" + std::to_string(tm.prompt_tokens) +
                                   ",\"completion_tokens\":" + std::to_string(tm.generated_tokens) +
                                   ",\"total_tokens\":" + std::to_string(tm.prompt_tokens + tm.generated_tokens) + "}}";
                send_http(cfd, 200, "application/json", resp);
            }
        }
        ::close(cfd);
    }

    ::close(lfd);
    engine.stop_workers();
    return 0;
}

} // namespace hy41::server

// ============================================================================
// Standalone hy41_serve Binary Entry Point (Rank 0)
// ============================================================================
int main(int argc, char** argv) {
    hy41::EngineConfig ecfg;
    hy41::server::ServerConfig scfg;
    ecfg.rank = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if      (a == "--pack" && i + 1 < argc)        ecfg.pack_dir = argv[++i];
        else if (a == "--engram-dir" && i + 1 < argc)  ecfg.engram_dir = argv[++i];
        else if (a == "--tp" && i + 1 < argc)          ecfg.world_size = std::atoi(argv[++i]);
        else if (a == "--peer-ip" && i + 1 < argc)     ecfg.comm_cfg.peer_ip = argv[++i];
        else if (a == "--peers" && i + 1 < argc) {
            std::string list = argv[++i];
            size_t p = 0;
            while (p < list.size()) {
                size_t c = list.find(',', p);
                if (c == std::string::npos) c = list.size();
                ecfg.comm_cfg.all_peer_ips.push_back(list.substr(p, c - p));
                p = c + 1;
            }
        }
        else if (a == "--tcp-port" && i + 1 < argc)    ecfg.comm_cfg.tcp_port = std::atoi(argv[++i]);
        else if (a == "--max-seq" && i + 1 < argc)     ecfg.max_seq_len = std::atoi(argv[++i]);
        else if (a == "--draft-k" && i + 1 < argc)     ecfg.dfly_draft_k = std::atoi(argv[++i]);
        else if (a == "--conf-stop" && i + 1 < argc)   ecfg.dfly_conf_stop = std::strtof(argv[++i], nullptr);
        else if (a == "--no-dfly2")                    ecfg.enable_dfly2 = false;
        else if (a == "--no-engram")                   ecfg.enable_engram = false;
        else if (a == "--no-fuse012")                  ecfg.dfly_fuse012 = false;
        else if (a == "--host" && i + 1 < argc)        scfg.host = argv[++i];
        else if (a == "--port" && i + 1 < argc)        scfg.port = std::atoi(argv[++i]);
        else if (a == "--model-name" && i + 1 < argc)  scfg.served_name = argv[++i];
        else if (a == "--tokenizer" && i + 1 < argc)   scfg.tokenizer_path = argv[++i];
    }
    if (ecfg.pack_dir.empty()) {
        std::fprintf(stderr, "Usage: %s --pack <dir> --tp <1|2|4> [--peers r0,r1,...] [--port 8000]\n", argv[0]);
        return 1;
    }
    if (scfg.tokenizer_path.empty()) scfg.tokenizer_path = ecfg.pack_dir + "/tokenizer.json";

    hy41::server::Hy41Tokenizer tok;
    std::string err;
    if (!tok.load(scfg.tokenizer_path, &err)) {
        std::fprintf(stderr, "[hy41_serve] Tokenizer error: %s\n", err.c_str());
        return 1;
    }
    hy41::Hy41Engine engine;
    if (!engine.init(ecfg, &err)) {
        std::fprintf(stderr, "[hy41_serve] Engine init error: %s\n", err.c_str());
        return 1;
    }
    return hy41::server::run_http_server(engine, tok, scfg);
}
