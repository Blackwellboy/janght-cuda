// ============================================================================
// hy41_server.cpp — Zero-Dependency OpenAI + Anthropic HTTP/1.1 + SSE Server
//                   for Hy4.1-flash on 2x / 4x DGX Spark
//
// Endpoints:
//   GET    /health
//   GET    /v1/models
//   POST   /v1/chat/completions  (streaming SSE & non-streaming, reasoning_content, response_format)
//   POST   /v1/completions       (streaming SSE & non-streaming)
//   POST   /v1/messages          (Anthropic Messages API, streaming & non-streaming, exact stop_sequence)
//   POST   /v1/responses         (Stateful OpenAI Responses API, streaming & non-streaming, text.format)
//   GET    /v1/responses/{id}
//   DELETE /v1/responses/{id}
// ============================================================================

#include "hy41_chat_tools.h"
#include "hy41_sampling.h"
#include "hy41_server.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <list>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace hy41::server {
namespace {

static std::atomic<bool> g_stop{false};
static constexpr int kClientTimeoutSec = 30; // no bytes read or accepted by the client for this long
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

// JSON that goes into a reply as it is: the same U+FFFD for bytes that are not UTF-8.
static std::string valid_utf8(const std::string& s) {
    std::string out;
    for (size_t i = 0; i < s.size(); ++i) {
        const int len = utf8_len(s, i);
        if (len <= 0) { out += "\xEF\xBF\xBD"; continue; }
        out.append(s, i, static_cast<size_t>(len));
        i += static_cast<size_t>(len) - 1;
    }
    return out;
}

static bool send_all(int fd, const void* buf, size_t n) {
    const char* p = static_cast<const char*>(buf);
    while (n > 0) {
        ssize_t r = ::send(fd, p, n, MSG_NOSIGNAL);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            ::shutdown(fd, SHUT_RDWR); // so later sends do not wait for this client again
            return false;
        }
        p += r;
        n -= static_cast<size_t>(r);
    }
    return true;
}

static bool client_gone(int fd) {
    char c;
    const ssize_t r = ::recv(fd, &c, 1, MSG_PEEK | MSG_DONTWAIT);
    return r == 0 || (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR);
}

static const char* http_status_text(int status) noexcept {
    switch (status) {
        case 200: return "OK";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 413: return "Payload Too Large";
        case 500: return "Internal Server Error";
        case 503: return "Service Unavailable";
        default:  return "OK";
    }
}

static void send_http(int fd, int status, const char* ctype, const std::string& body) {
    char hdr[512];
    int n = std::snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\n"
        "Access-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
        status, http_status_text(status), ctype, body.size());
    send_all(fd, hdr, static_cast<size_t>(n));
    if (!body.empty()) send_all(fd, body.data(), body.size());
}

static constexpr size_t kMaxRequestBytes = 32u << 20; // as in janght-serve

// Answers 413, then reads on for a moment: closing with unread data would reset the connection before the client has the answer.
static void refuse_large_request(int fd) {
    send_http(fd, 413, "application/json", "{\"error\":{\"message\":\"request larger than 32 MiB\",\"type\":\"invalid_request_error\"}}");
    ::shutdown(fd, SHUT_WR);
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    const timeval tv{1, 0};
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    char buf[65536];
    while (std::chrono::steady_clock::now() < end && ::recv(fd, buf, sizeof(buf), 0) > 0) {}
}

// EOF alone cannot tell a complete stream from a shutdown mid-reply.
static bool send_sse_headers(int fd, bool http11) {
    std::string hdr =
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\nConnection: close\r\n";
    if (http11) hdr += "Transfer-Encoding: chunked\r\n";
    hdr += "\r\n";
    return send_all(fd, hdr.data(), hdr.size());
}

static bool send_sse(int fd, bool http11, std::string_view data, bool last = false) {
    if (!http11) return send_all(fd, data.data(), data.size());
    if (data.empty()) return true; // An empty chunk would end the stream.
    char size[32];
    std::snprintf(size, sizeof(size), "%zx\r\n", data.size());
    std::string chunk;
    chunk.reserve(data.size() + sizeof(size));
    chunk.append(size).append(data).append(last ? "\r\n0\r\n\r\n" : "\r\n");
    return send_all(fd, chunk.data(), chunk.size());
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

static bool extract_json_raw(const std::string& body, const std::string& key, std::string& out, size_t p = 0) {
    if (!find_json_key(body, key, p)) return false;
    const size_t start = p;
    json_skip_value(body, p);
    if (p <= start) return false;
    out = body.substr(start, p - start);
    return true;
}

// Text given either as a string or as a list of strings or {"type":"text"|"input_text"|"output_text","text":...} parts.
static bool extract_json_text(const std::string& body, const std::string& key, std::string& out,
                              size_t p = 0, const char* sep = "", bool tool_result = false) {
    if (extract_json_string(body, key, out, p)) return true;
    if (!find_json_key(body, key, p) || body[p] != '[') return false;
    out.clear();
    for_json_array(body, p, [&](size_t part) {
        std::string text;
        if (!json_read_string(body, part, text) &&
            !(tool_result && extract_json_text(body, "output", text, part)) &&
            !extract_json_string(body, "text", text, part)) return;
        if (!out.empty()) out += sep;
        out += text;
    });
    return true;
}

// Save the original image files so later turns can rebuild the vision inputs.
using ImageFiles = std::vector<std::vector<uint8_t>>;

static bool prepare_image(const std::vector<uint8_t>& file, vision::PreprocessedImage& image, std::string& err) {
    int w = 0, h = 0;
    std::vector<uint8_t> rgb;
    return vision::decode_image_bytes_to_rgb(file.data(), file.size(), w, h, rgb, &err) &&
           vision::preprocess_image_rgb(rgb.data(), w, h, image, &err);
}

// Text (and optional vision images) given as a string or array of content blocks.
static bool extract_json_content_vl(
    const std::string& body, const std::string& key, std::string& out,
    std::vector<vision::PreprocessedImage>* out_images, int& img_counter, std::string& img_err,
    size_t p = 0, const char* sep = "", bool tool_result = false, ImageFiles* files = nullptr)
{
    if (extract_json_string(body, key, out, p)) return true;
    if (!find_json_key(body, key, p) || body[p] != '[') return false;
    out.clear();
    for_json_array(body, p, [&](size_t part) {
        if (!img_err.empty()) return;
        std::string text;
        if (json_read_string(body, part, text)) {
            if (!out.empty()) out += sep;
            out += text;
            return;
        }
        std::string type;
        extract_json_string(body, "type", type, part);
        if (out_images && (type == "image_url" || type == "image" || type == "input_image")) {
            std::string url_or_b64;
            if (type == "image") {
                std::string src_raw;
                if (extract_json_raw(body, "source", src_raw, part)) {
                    std::string stype;
                    extract_json_string(src_raw, "type", stype);
                    if (stype == "url") {
                        extract_json_string(src_raw, "url", url_or_b64);
                    } else {
                        extract_json_string(src_raw, "data", url_or_b64);
                    }
                } else {
                    extract_json_string(body, "image", url_or_b64, part);
                }
            } else {
                std::string iu_raw;
                if (extract_json_string(body, "image_url", url_or_b64, part)) {
                } else if (extract_json_raw(body, "image_url", iu_raw, part)) {
                    extract_json_string(iu_raw, "url", url_or_b64);
                } else {
                    extract_json_string(body, "url", url_or_b64, part);
                }
            }
            if (url_or_b64.empty()) {
                img_err = "Image content block missing base64 data or data:image/... URI";
                return;
            }
            std::vector<uint8_t> raw_bytes;
            vision::PreprocessedImage pimg;
            if (!vision::decode_base64_image_url(url_or_b64, raw_bytes, &img_err) ||
                !prepare_image(raw_bytes, pimg, img_err)) return;
            if (files) files->push_back(std::move(raw_bytes));
            ++img_counter;
            std::string marker = "Picture " + std::to_string(img_counter) +
                                 ": <\xef\xbd\x9c" "hy_image\xe2\x96\x81" "start:opensource\xef\xbd\x9c>";
            marker.reserve(marker.size() + static_cast<size_t>(pimg.num_tokens()) * 32 + 40);
            for (int t = 0; t < pimg.num_tokens(); ++t) {
                marker += "<\xef\xbd\x9c" "hy_image\xe2\x96\x81" "pad:opensource\xef\xbd\x9c>";
            }
            marker += "<\xef\xbd\x9c" "hy_image\xe2\x96\x81" "end:opensource\xef\xbd\x9c>";
            if (!out.empty()) out += sep;
            out += marker;
            out_images->push_back(std::move(pimg));
            return;
        }
        if (!(tool_result && extract_json_text(body, "output", text, part)) &&
            !extract_json_string(body, "text", text, part)) return;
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

// A JSON number within [lo, hi], compared before it is rounded to float. False for anything else, a number in quotes included.
static bool read_num_in(const std::string& s, size_t i, double lo, double hi, float& out) {
    const size_t end = std::min(s.find_first_not_of("0123456789+-.eE", i), s.size());
    if (i >= end || (s[i] != '-' && (s[i] < '0' || s[i] > '9'))) return false;
    char* stop = nullptr;
    const double v = std::strtod(s.c_str() + i, &stop);
    if (stop != s.c_str() + end || (v != 0.0 && !(v >= lo && v <= hi))) return false; // 0 = off
    out = static_cast<float>(v);
    return true;
}

static void extract_json_string_list(const std::string& body, const std::string& key,
                                     std::vector<std::string>& out, size_t p = 0) {
    std::string single;
    if (extract_json_string(body, key, single, p)) {
        if (!single.empty()) out.push_back(std::move(single));
        return;
    }
    if (!find_json_key(body, key, p) || body[p] != '[') return;
    for_json_array(body, p, [&](size_t elem) {
        std::string s;
        if (json_read_string(body, elem, s) && !s.empty()) {
            out.push_back(std::move(s));
        }
    });
}

// Keep the original call objects together on the assistant turn, including
// their IDs. A Responses continuation needs them when it rebuilds the prompt.
static void append_call(ChatMessage& m, const std::string& body, size_t pos) {
    size_t end = pos;
    json_skip_value(body, end);
    auto& calls = m.tool_calls_json;
    if (calls.empty()) calls = "[";
    else calls.back() = ',';
    calls.append(body, pos, end - pos);
    calls += ']';
}

// The reader maps developer to system before the template sees the messages.
static bool has_unknown_role(const std::vector<ChatMessage>& msgs) {
    for (const auto& m : msgs)
        if (m.role != "system" && m.role != "user" && m.role != "assistant" && m.role != "tool") return true;
    return false;
}

// True for "<think>...</think>" or "<think:opensource>...</think:opensource>" at the start, after any blank space.
static bool starts_with_thought(const std::string& text) {
    const size_t open = text.find_first_not_of(" \t\r\n");
    if (open == std::string::npos) return false;
    for (const std::string tag : {"think>", "think:opensource>"}) {
        const size_t end = text.find("</" + tag, open);
        // An empty pair holds no thought.
        if (text.compare(open, tag.size() + 1, "<" + tag) == 0 && end != std::string::npos &&
            text.find_first_not_of(" \t\r\n", open + tag.size() + 1) != end)
            return true;
    }
    return false;
}

static std::vector<ChatMessage> extract_messages(
    const std::string& body,
    std::vector<vision::PreprocessedImage>* out_images = nullptr,
    std::string* out_img_err = nullptr)
{
    std::vector<ChatMessage> msgs;
    size_t p = 0;
    if (!find_json_key(body, "messages", p) || body[p] != '[') return msgs;
    int img_counter = 0;
    std::string img_err;
    // Decode pictures only once the template order of the results is known.
    std::vector<size_t> results;
    std::vector<std::string> ids;
    auto finish_results = [&] {
        if (results.empty()) return;
        const size_t first = msgs.size() - results.size();
        const auto order = tool_result_order(msgs, first, msgs.size(), ids);
        for (size_t i = first; i < msgs.size(); ++i) {
            const size_t j = order.empty() ? i : order[i - first];
            extract_json_content_vl(body, "content", msgs[j].content, out_images, img_counter,
                                    img_err, results[j - first], "", true);
        }
        results.clear();
        ids.clear();
    };
    for_json_array(body, p, [&](size_t obj) {
        if (!img_err.empty()) return;
        ChatMessage m;
        extract_json_string(body, "role", m.role, obj);
        if (m.role == "tool") {
            if (!extract_json_string(body, "tool_call_id", m.tool_call_id, obj))
                extract_json_string(body, "id", m.tool_call_id, obj);
            msgs.push_back(std::move(m));
            results.push_back(obj);
            return;
        }
        auto add_call = [&](size_t call) {
            append_call(m, body, call);
            std::string id;
            if (!extract_json_string(body, "call_id", id, call)) extract_json_string(body, "id", id, call);
            if (id.empty()) extract_json_string(body, "tool_call_id", id, call);
            ids.push_back(std::move(id));
        };
        if (m.role == "assistant") finish_results();
        size_t calls = obj;
        if (m.role == "assistant" && find_json_key(body, "tool_calls", calls) && body[calls] == '[')
            for_json_array(body, calls, add_call);

        // Messages can mix tool blocks with text. Keep the user's text after
        // the results, without inventing an empty user turn for results alone.
        std::string reasoning;
        bool only_results = false, other = false;
        size_t parts = obj;
        if (find_json_key(body, "content", parts) && body[parts] == '[') {
            for_json_array(body, parts, [&](size_t part) {
                std::string type;
                extract_json_string(body, "type", type, part);
                if (m.role == "assistant" && type == "thinking") {
                    std::string text;
                    if (extract_json_string(body, "thinking", text, part)) reasoning += text;
                }
                if (m.role == "assistant" && type == "tool_use") add_call(part);
                if (m.role == "user" && type == "tool_result") {
                    ChatMessage result;
                    result.role = "tool";
                    extract_json_string(body, "tool_use_id", result.tool_call_id, part);
                    results.push_back(part);
                    msgs.push_back(std::move(result));
                    only_results = true;
                    return;
                }
                std::string text;
                if (!json_read_string(body, part, text)) extract_json_string(body, "text", text, part);
                other |= !text.empty() || (out_images && (type == "image" || type == "image_url" || type == "input_image"));
            });
        }
        // The template orders all results up to the next visible turn together.
        if (only_results && !other) return;
        finish_results();
        if (m.role != "assistant") ids.clear();
        const size_t imgs_before = out_images ? out_images->size() : 0;
        extract_json_content_vl(body, "content", m.content, out_images, img_counter, img_err, obj);
        if (img_err.empty() && out_images && out_images->size() > imgs_before &&
            (m.role == "system" || m.role == "developer")) {
            img_err = "System message cannot contain images.";
            return;
        }
        // Text that starts with its own thought keeps it there, or a client that sends the thought in "thinking"
        // or "reasoning" too would get it into the prompt twice.
        const bool given = extract_json_string(body, "reasoning_content", m.reasoning_content, obj);
        if (!given && m.role == "assistant" && !starts_with_thought(m.content)) {
            extract_json_string(body, "thinking", m.reasoning_content, obj);
            if (m.reasoning_content.empty()) extract_json_string(body, "reasoning", m.reasoning_content, obj);
        }
        if (!given && !reasoning.empty()) m.reasoning_content = std::move(reasoning);
        if (m.role == "developer") m.role = "system"; // OpenAI's newer name for it
        if (!m.role.empty()) msgs.push_back(std::move(m));
    });
    finish_results();
    if (out_img_err && !img_err.empty()) *out_img_err = std::move(img_err);
    return msgs;
}

static std::vector<ChatMessage> extract_responses_input(
    const std::string& body,
    std::vector<vision::PreprocessedImage>* out_images = nullptr,
    std::string* out_img_err = nullptr, ImageFiles* files = nullptr)
{
    std::vector<ChatMessage> msgs;
    std::string single;
    if (extract_json_string(body, "input", single)) {
        msgs.push_back(ChatMessage{"user", std::move(single), "", "", ""});
        return msgs;
    }
    size_t p = 0;
    if (!find_json_key(body, "input", p) || body[p] != '[') return msgs;
    int img_counter = out_images ? static_cast<int>(out_images->size()) : 0;
    std::string img_err;
    std::unordered_set<std::string> answered;
    for_json_array(body, p, [&](size_t elem) {
        std::string type, id;
        if (extract_json_string(body, "type", type, elem) && type == "function_call_output" &&
            extract_json_string(body, "call_id", id, elem) && !id.empty())
            answered.insert(id);
    });
    for_json_array(body, p, [&](size_t elem) {
        if (!img_err.empty()) return;
        std::string s;
        if (json_read_string(body, elem, s)) {
            msgs.push_back(ChatMessage{"user", std::move(s), "", "", ""});
            return;
        }
        ChatMessage m;
        std::string type;
        extract_json_string(body, "type", type, elem);
        if (type == "function_call" || type == "reasoning") {
            // A thought between calls belongs to the assistant. A new user turn
            // here would also break the match between call IDs and results.
            if (type == "reasoning") {
                if (!extract_json_text(body, "content", m.reasoning_content, elem))
                    extract_json_string(body, "text", m.reasoning_content, elem);
                if (m.reasoning_content.empty()) return;
            }
            if (type == "function_call") {
                // Keep a cut call only if the client sent a result for it.
                std::string status, id;
                if (extract_json_string(body, "status", status, elem) && status == "incomplete" &&
                    (!extract_json_string(body, "call_id", id, elem) || !answered.count(id))) return;
            }
            if (msgs.empty() || msgs.back().role != "assistant")
                msgs.push_back(ChatMessage{"assistant", "", "", "", ""});
            if (type == "function_call") append_call(msgs.back(), body, elem);
            else msgs.back().reasoning_content += m.reasoning_content;
            return;
        }
        if (type == "function_call_output") {
            m.role = "tool";
            extract_json_string(body, "call_id", m.tool_call_id, elem);
            extract_json_text(body, "output", m.content, elem, "", true);
            msgs.push_back(std::move(m));
            return;
        }
        extract_json_string(body, "role", m.role, elem);
        const size_t imgs_before = out_images ? out_images->size() : 0;
        if (!extract_json_content_vl(body, "content", m.content, out_images, img_counter, img_err, elem, "", false, files)) {
            extract_json_string(body, "text", m.content, elem);
        }
        if (img_err.empty() && out_images && out_images->size() > imgs_before &&
            (m.role == "system" || m.role == "developer")) {
            img_err = "System message cannot contain images.";
            return;
        }
        if (m.role == "developer") m.role = "system";
        if (m.role.empty() && !m.content.empty()) m.role = "user";
        // Text following a call or a thought is part of the same assistant turn.
        if (m.role == "assistant" && !msgs.empty() &&
            (!msgs.back().tool_calls_json.empty() ||
             (msgs.back().content.empty() && !msgs.back().reasoning_content.empty())))
            msgs.back().content += m.content;
        else if (!m.role.empty()) msgs.push_back(std::move(m));
    });
    if (out_img_err && !img_err.empty()) *out_img_err = std::move(img_err);
    return msgs;
}

// ============================================================================
// Exact Cross-Token-Boundary Stop Sequence Matcher
// Holds back the longest suffix matching any proper prefix of a stop sequence
// so stop strings split across arbitrary token boundaries are detected cleanly
// and stripped completely before reaching the client.
// ============================================================================
struct StopSequenceFilter {
    std::vector<std::string> stops;
    std::string buf;
    std::string matched;
    bool triggered = false;

    bool active() const noexcept { return !stops.empty(); }

    bool feed(const std::string& chunk, std::string& safe_out) {
        if (triggered) return false;
        if (stops.empty()) {
            safe_out += chunk;
            return true;
        }
        buf += chunk;
        size_t best_pos = std::string::npos;
        size_t best_idx = 0;
        for (size_t idx = 0; idx < stops.size(); ++idx) {
            const size_t p = buf.find(stops[idx]);
            if (p != std::string::npos && p < best_pos) {
                best_pos = p;
                best_idx = idx;
            }
        }
        if (best_pos != std::string::npos) {
            safe_out.append(buf, 0, best_pos);
            matched = stops[best_idx];
            buf.clear();
            triggered = true;
            return false;
        }
        size_t hold = 0;
        for (const auto& s : stops) {
            const size_t max_k = std::min(buf.size(), s.size() - 1);
            for (size_t k = max_k; k > hold; --k) {
                if (std::memcmp(buf.data() + buf.size() - k, s.data(), k) == 0) {
                    hold = k;
                    break;
                }
            }
        }
        const size_t emit_len = buf.size() - hold;
        if (emit_len > 0) {
            safe_out.append(buf, 0, emit_len);
            buf.erase(0, emit_len);
        }
        return true;
    }

    void flush(std::string& safe_out) {
        if (!triggered && !buf.empty()) {
            safe_out += buf;
            buf.clear();
        }
    }
};

// ============================================================================
// Bounded Thread-Safe ResponseStore LRU for Stateful /v1/responses
//   max_entries = 256, max_bytes = 32 MiB
// ============================================================================
struct StoredResponse {
    std::string id;
    std::string response_json;
    std::vector<ChatMessage> clean_messages;
    std::string instructions;
    int64_t created_at = 0;
    size_t approx_bytes = 0;
    ImageFiles images;
};

class ResponseStore {
public:
    static constexpr size_t kMaxEntries = 256;
    static constexpr size_t kMaxBytes   = 32ULL * 1024ULL * 1024ULL;

    void put(StoredResponse entry) {
        size_t bytes = entry.id.size() + entry.response_json.size() + entry.instructions.size() + 256;
        for (const auto& m : entry.clean_messages) {
            bytes += m.role.size() + m.content.size() + m.reasoning_content.size() +
                     m.tool_call_id.size() + m.tool_calls_json.size() + 64;
        }
        bytes += entry.images.capacity() * sizeof(ImageFiles::value_type);
        for (const auto& file : entry.images) bytes += file.capacity();
        entry.approx_bytes = bytes;
        if (entry.approx_bytes > kMaxBytes) return;

        std::lock_guard<std::mutex> lk(mu_);
        auto it = index_.find(entry.id);
        if (it != index_.end()) {
            total_bytes_ -= it->second->approx_bytes;
            lru_.erase(it->second);
            index_.erase(it);
        }
        while (!lru_.empty() &&
               (lru_.size() >= kMaxEntries || total_bytes_ + entry.approx_bytes > kMaxBytes)) {
            total_bytes_ -= lru_.back().approx_bytes;
            index_.erase(lru_.back().id);
            lru_.pop_back();
        }
        total_bytes_ += entry.approx_bytes;
        lru_.push_front(std::move(entry));
        index_[lru_.front().id] = lru_.begin();
    }

    bool get(const std::string& id, StoredResponse& out) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = index_.find(id);
        if (it == index_.end()) return false;
        lru_.splice(lru_.begin(), lru_, it->second);
        out = *(it->second);
        return true;
    }

    bool erase(const std::string& id) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = index_.find(id);
        if (it == index_.end()) return false;
        total_bytes_ -= it->second->approx_bytes;
        lru_.erase(it->second);
        index_.erase(it);
        return true;
    }

private:
    std::mutex mu_;
    std::list<StoredResponse> lru_;
    std::unordered_map<std::string, std::list<StoredResponse>::iterator> index_;
    size_t total_bytes_ = 0;
};

// Parse `response_format` (/v1/chat/completions) or `text.format` (/v1/responses)
// Returns: 0 = unconstrained, 1 = compiled schema ready in `out_schema`, -1 = invalid schema (`err` set)
static int parse_schema_format_obj(const std::string& fmt_raw,
                                   json_fsm::CompiledSchema& out_schema,
                                   std::string& err) {
    std::string ftype;
    if (!extract_json_string(fmt_raw, "type", ftype)) return 0;
    if (ftype == "text" || ftype.empty()) return 0;
    if (ftype == "json_object") {
        out_schema = json_fsm::CompiledSchema::make_json_object();
        return 1;
    }
    if (ftype == "json_schema") {
        std::string schema_raw;
        // Support both OpenAI chat (`json_schema.schema`) and OpenAI responses (`schema`)
        std::string nested;
        if (extract_json_raw(fmt_raw, "json_schema", nested)) {
            if (!extract_json_raw(nested, "schema", schema_raw)) {
                err = "json_schema.schema is required";
                return -1;
            }
        } else if (!extract_json_raw(fmt_raw, "schema", schema_raw)) {
            err = "schema is required for type=json_schema";
            return -1;
        }
        if (!json_fsm::CompiledSchema::compile(schema_raw, out_schema, &err)) {
            return -1;
        }
        return 1;
    }
    return 0;
}

// For Messages with functions, start blocks lazily. A tool-only reply
// needs no text placeholder, even when it follows a thinking block.
struct MessageBlocks {
    const std::string& rid;
    bool stream;
    size_t index = 0, sent = 0;
    std::string data;

    MessageBlocks(const std::string& id, bool streaming) : rid(id), stream(streaming) {}

    void event(const std::string& kind, const std::string& fields = {}) {
        const auto type = "content_block_" + kind;
        data += "event: " + type + "\ndata: {\"type\":\"" + type + "\",\"index\":" +
                std::to_string(index) + fields + "}\n\n";
        if (kind == "stop") ++index;
    }
    void append(const std::string& block) {
        if (index) data += ',';
        data += block;
        ++index;
    }
    void delta(const std::string& text, bool thinking) {
        if (text.empty()) return;
        if (!sent) event("start", thinking ?
            ",\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}" :
            ",\"content_block\":{\"type\":\"text\",\"text\":\"\"}");
        event("delta", std::string(thinking ? ",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"" :
                                             ",\"delta\":{\"type\":\"text_delta\",\"text\":\"") +
                       json_escape(text) + "\"}");
        sent += text.size();
    }
    void close_text() {
        if (sent) event("stop");
        sent = 0;
    }
    void text(const std::string& value, bool thinking = false) {
        if (stream) {
            delta(value.substr(sent), thinking);
            close_text();
        } else if (!value.empty()) {
            append(std::string(thinking ? "{\"type\":\"thinking\",\"signature\":\"\",\"thinking\":\"" :
                                          "{\"type\":\"text\",\"text\":\"") + json_escape(value) + "\"}");
        }
    }
    void tool(const ChatTools::Call& call) {
        const auto head = "{\"type\":\"tool_use\",\"id\":\"toolu_" + rid + "_" + std::to_string(index) +
                          "\",\"name\":\"" + json_escape(call.name) + "\",\"input\":";
        if (!stream) return append(head + call.arguments + "}");
        event("start", ",\"content_block\":" + head + "{}}");
        event("delta", ",\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"" +
                       json_escape(call.arguments) + "\"}");
        event("stop");
    }
};

// Responses items have the same IDs and order on the wire, in the final
// object and in storage. A message starts only when there is visible text.
struct ResponseItems {
    ResponseItems(const std::string& id, bool streaming) : rid(id), stream(streaming) {}
    const std::string& rid;
    bool stream;
    size_t index = 0, sequence = 0, sent = 0;
    std::string output, events;

    std::string sequence_field() {
        return "\"sequence_number\":" + std::to_string(sequence++) + ",";
    }

    void event(const std::string& type, const std::string& fields) {
        if (!stream) return;
        events += "event: response." + type + "\ndata: {\"type\":\"response." + type +
                  "\"," + sequence_field() + fields + "}\n\n";
    }

    std::string position() const { return "\"output_index\":" + std::to_string(index); }
    std::string message_id() const { return "msg_" + rid + "_" + std::to_string(index); }
    std::string text_ref() const {
        return position() + ",\"item_id\":\"" + message_id() + "\",\"content_index\":0";
    }
    void done(const std::string& item) {
        event("output_item.done", position() + ",\"item\":" + item);
        if (index) output += ',';
        ++index;
        output += item;
    }

    void delta(const std::string& text) {
        if (!stream || text.empty()) return;
        if (!sent) {
            event("output_item.added", position() + ",\"item\":{\"type\":\"message\",\"id\":\"" +
                  message_id() + "\",\"status\":\"in_progress\",\"role\":\"assistant\",\"content\":[]}");
            event("content_part.added", text_ref() +
                  ",\"part\":{\"type\":\"output_text\",\"text\":\"\",\"annotations\":[]}");
        }
        event("output_text.delta", text_ref() + ",\"logprobs\":[],\"delta\":\"" + json_escape(text) + "\"");
        sent += text.size();
    }

    void message(const std::string& text, bool cut) {
        if (text.empty()) return;
        if (stream) delta(text.substr(sent));
        const auto escaped = json_escape(text);
        const auto part = "{\"type\":\"output_text\",\"text\":\"" + escaped + "\",\"annotations\":[]}";
        event("output_text.done", text_ref() + ",\"logprobs\":[],\"text\":\"" + escaped + "\"");
        event("content_part.done", text_ref() + ",\"part\":" + part);
        done("{\"id\":\"" + message_id() + "\",\"type\":\"message\",\"status\":\"" +
             (cut ? "incomplete" : "completed") + "\",\"role\":\"assistant\",\"content\":[" + part + "]}");
        sent = 0;
    }

    void function(const ChatTools::Call& call, ChatMessage& history) {
        const auto key = rid + "_" + std::to_string(index);
        const auto name = "\"name\":\"" + json_escape(call.name) + "\"";
        const auto args = "\"" + json_escape(call.arguments) + "\"";
        const auto head = "{\"type\":\"function_call\",\"id\":\"fc_" + key +
                          "\",\"call_id\":\"call_" + key + "\"," + name;
        const auto ref = position() + ",\"item_id\":\"fc_" + key + "\",";
        event("output_item.added", position() + ",\"item\":" + head +
              ",\"status\":\"in_progress\",\"arguments\":\"\"}");
        event("function_call_arguments.delta", ref + "\"delta\":" + args);
        event("function_call_arguments.done", ref + name + ",\"arguments\":" + args);
        const auto item = head + ",\"status\":\"completed\",\"arguments\":" + args + "}";
        append_call(history, item, 0);
        done(item);
    }
};

// The prompt count includes the reused tokens in the OpenAI APIs, but not in Messages. A streamed
// message gives its prompt count before the reuse is known, so there it stays the whole prompt.
static std::string completion_usage(const StepTiming& tm) {
    return "\"usage\":{\"prompt_tokens\":" + std::to_string(tm.prompt_tokens) +
           ",\"completion_tokens\":" + std::to_string(tm.generated_tokens) +
           ",\"total_tokens\":" + std::to_string(tm.prompt_tokens + tm.generated_tokens) +
           ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(tm.cached_tokens) + "}}";
}

static std::string message_usage(const StepTiming& tm) {
    return "\"usage\":{\"input_tokens\":" + std::to_string(tm.prompt_tokens - tm.cached_tokens) +
           (tm.cached_tokens ? ",\"cache_read_input_tokens\":" + std::to_string(tm.cached_tokens) : "") +
           ",\"output_tokens\":" + std::to_string(tm.generated_tokens) + "}";
}

static std::string build_responses_json(const std::string& rid, int64_t created_at,
                                        const std::string& model,
                                        const std::string& instructions,
                                        const std::string& prev_id,
                                        const std::string& output_text,
                                        bool cut, const StepTiming& tm,
                                        const std::string* items = nullptr,
                                        const std::string& options = {}, int reasoning_tokens = 0) {
    const std::string status = cut ? "incomplete" : "completed";
    const std::string instr_json = instructions.empty() ? "null" : ("\"" + json_escape(instructions) + "\"");
    const std::string prev_json  = prev_id.empty() ? "null" : ("\"" + json_escape(prev_id) + "\"");
    const std::string incomp_json = cut ? "{\"reason\":\"max_output_tokens\"}" : "null";
    const std::string esc_text = json_escape(output_text);
    const std::string details = ",\"input_tokens_details\":{\"cached_tokens\":" + std::to_string(tm.cached_tokens) + "}" +
        (items ? ",\"output_tokens_details\":{\"reasoning_tokens\":" + std::to_string(reasoning_tokens) + "}" : "");
    const auto output = items ? *items : "{\"id\":\"msg_" + rid + "\",\"type\":\"message\",\"status\":\"" + status +
           "\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"" + esc_text +
           "\",\"annotations\":[]}]}";
    return "{\"id\":\"" + rid + "\",\"object\":\"response\",\"created_at\":" + std::to_string(created_at) +
           ",\"status\":\"" + status + "\",\"incomplete_details\":" + incomp_json +
           ",\"model\":\"" + json_escape(model) + "\",\"instructions\":" + instr_json +
           ",\"previous_response_id\":" + prev_json +
           options + ",\"output\":[" + output + "],\"output_text\":\"" + esc_text +
           "\",\"usage\":{\"input_tokens\":" + std::to_string(tm.prompt_tokens) +
           ",\"output_tokens\":" + std::to_string(tm.generated_tokens) +
           ",\"total_tokens\":" + std::to_string(tm.prompt_tokens + tm.generated_tokens) + details + "}}";
}

// Clients keep these ids and send them back later. A plain count would start over with the server,
// and an old id would then open someone else's conversation.
static std::string new_response_id() {
    std::random_device rd;
    char buf[40];
    std::snprintf(buf, sizeof(buf), "resp_%08x%08x%08x%08x", rd(), rd(), rd(), rd());
    return buf;
}

struct PrefillGuard {
    std::atomic<int>& cnt;
    bool active = true;
    explicit PrefillGuard(std::atomic<int>& c) noexcept : cnt(c) {
        cnt.fetch_add(1, std::memory_order_relaxed);
    }
    void mark_done() noexcept {
        if (active) {
            active = false;
            cnt.fetch_sub(1, std::memory_order_relaxed);
        }
    }
    ~PrefillGuard() { mark_done(); }
};

// ============================================================================
// Wave H4.2: True Continuous Batching Scheduler (C=1 DFly2.1+SAM + C=2..16 Parallel!)
//
// - C = 1 solo request: runs full Hy41Engine::generate() with DFly2.1+SAM + <0.5 ms Replay
//   + SavedChat, yielding cleanly at a verify boundary (<0.5 ms) if a 2nd client arrives!
// - C = 2..max_batch concurrent requests: admits queued prompts via prefill_prompt_into_active
//   -> batch_copy_from_active -> immediate first-token SSE emission, then runs 0-ULP CUDA-Graphed
//   forward_batch_step() across all active slots with per-slot sampling, penalties, logit_mask_fn,
//   thought_end, stop_tokens, and non-blocking per-job token pipes (a slow TCP client never blocks GPU!).
// ============================================================================
class ContinuousBatchScheduler {
public:
    explicit ContinuousBatchScheduler(Hy41Engine& eng) : engine_(eng) {
        slot_used_.assign(static_cast<size_t>(std::max(1, eng.max_batch())), false);
        worker_ = std::thread([this]() { loop(); });
    }

    ~ContinuousBatchScheduler() { stop(); }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            if (stopped_) return;
            stopped_ = true;
        }
        q_cv_.notify_all();
        if (worker_.joinable()) worker_.join();
    }

    template <typename OnTokenFn>
    bool run(
        const std::vector<int32_t>& prompt_ids,
        const SamplingParams& sp,
        std::vector<int32_t>& out_ids,
        StepTiming& tm,
        int cfd,
        bool stream,
        bool& interrupted,
        bool& cancelled,
        OnTokenFn&& on_token,
        const std::vector<vision::PreprocessedImage>* images = nullptr)
    {
        auto job = std::make_shared<BatchJob>();
        job->prompt_ids = &prompt_ids;
        job->images     = images;
        job->sp         = sp;
        job->cfd        = cfd;
        job->stream     = stream;
        job->t_enqueue  = std::chrono::steady_clock::now();
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            if (stopped_ || g_stop.load()) {
                interrupted = true;
                return false;
            }
            queue_.push_back(job);
        }
        q_cv_.notify_one();

        out_ids.clear();
        bool client_stopped = false;
        std::unique_lock<std::mutex> lk(job->mu);
        for (;;) {
            job->cv.wait(lk, [&]() { return !job->pending_toks.empty() || job->check_stream || job->done; });
            while (!job->pending_toks.empty()) {
                int32_t tid = job->pending_toks.front();
                job->pending_toks.pop_front();
                if (client_stopped) continue;
                lk.unlock();
                out_ids.push_back(tid);
                const bool keep = on_token(tid);
                const bool reached_end = (tid == kEosTokId) ||
                                         (sp.max_tokens > 0 && static_cast<int>(out_ids.size()) >= sp.max_tokens);
                if (!keep || (!reached_end && g_stop.load())) {
                    client_stopped = true;
                    job->cancel_req.store(true, std::memory_order_release);
                    if (!reached_end && g_stop.load()) interrupted = true;
                }
                lk.lock();
            }
            if (job->check_stream) {
                // The probe sends, and a slow reader can block it: never hold the lock meanwhile.
                lk.unlock();
                if (!client_stopped && sp.cancel_prefill()) job->cancel_req.store(true, std::memory_order_release);
                lk.lock();
                job->check_stream = false;
                job->cv.notify_one();
                continue; // tokens may have arrived
            }
            if (job->done) break;
        }
        tm = job->tm;
        tm.generated_tokens = static_cast<int>(out_ids.size());
        if (job->interrupted) interrupted = true;
        // A stop text ends the job in the same way as a client that left. on_token knows which it was.
        if (job->cancelled && !interrupted && !client_stopped) cancelled = true;
        return job->engine_ok;
    }

private:
    struct BatchJob {
        const std::vector<int32_t>* prompt_ids = nullptr;
        const std::vector<vision::PreprocessedImage>* images = nullptr;
        SamplingParams sp;
        int cfd = -1;
        bool stream = false;
        std::chrono::steady_clock::time_point t_enqueue;

        std::mutex mu;
        std::condition_variable cv;
        std::deque<int32_t> pending_toks;
        bool check_stream = false;
        bool done = false;
        bool engine_ok = true;
        bool interrupted = false;
        bool cancelled = false;
        std::atomic<bool> cancel_req{false};
        StepTiming tm{};
    };

    struct ActiveSlot {
        int sid = -1;
        std::shared_ptr<BatchJob> job;
        std::vector<int32_t> generated;
        int32_t next_input_tok = 0;
        int seq_len = 0;
        uint64_t rng = 42;
        bool in_thought = false;
        bool need_logits = false;
        bool has_pen = false;
        bool has_mask = false;
        TokenPenalties penalties;
        double prefill_ms = 0.0;
        int cached_tokens = 0;
        std::chrono::steady_clock::time_point t_pf1;
        std::chrono::steady_clock::time_point t_dec0;

        ActiveSlot(int s, std::shared_ptr<BatchJob> j)
            : sid(s), job(std::move(j)),
              rng(job->sp.seed),
              in_thought(job->sp.thought_end >= 0),
              has_pen(job->sp.repetition_penalty != 1.0f || job->sp.presence_penalty != 0.0f || job->sp.frequency_penalty != 0.0f),
              has_mask(static_cast<bool>(job->sp.logit_mask_fn)),
              penalties(job->sp.repetition_penalty, job->sp.presence_penalty, job->sp.frequency_penalty, *job->prompt_ids)
        {
            const bool greedy = (job->sp.temperature <= 1e-6f);
            need_logits = !greedy || has_mask || has_pen;
        }
    };

    static bool sock_gone_readonly(int fd) {
        if (fd < 0) return false;
        pollfd p{fd, POLLIN, 0};
        if (::poll(&p, 1, 0) <= 0) return false;
        if (p.revents & (POLLERR | POLLHUP | POLLNVAL)) return true;
        if (p.revents & POLLIN) {
            char b = 0;
            return ::recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT) == 0;
        }
        return false;
    }

    static bool cancelled_before_resume(BatchJob& job) {
        if (job.cancel_req.load(std::memory_order_acquire)) return true;
        if (sock_gone_readonly(job.cfd)) {
            if (!job.stream || !job.sp.cancel_prefill) return true;
            // A stream reader may have closed only its writing side. Have the
            // HTTP thread probe it so the probe cannot split an SSE chunk.
            // That thread may be stuck sending to a slow reader: the others don't
            // wait for it, and a late answer still ends the reply.
            std::unique_lock<std::mutex> lk(job.mu);
            job.check_stream = true;
            job.cv.notify_one();
            job.cv.wait_for(lk, std::chrono::milliseconds(200), [&] { return !job.check_stream; });
        }
        return job.cancel_req.load(std::memory_order_acquire);
    }

    // The same question while other chats are writing: ask the HTTP thread, but
    // don't wait. Its answer is seen at the next look.
    static bool left_while_waiting(BatchJob& job) {
        if (job.cancel_req.load(std::memory_order_acquire)) return true;
        if (!sock_gone_readonly(job.cfd)) return false;
        if (!job.stream || !job.sp.cancel_prefill) return true;
        std::lock_guard<std::mutex> lk(job.mu);
        job.check_stream = true;
        job.cv.notify_one();
        return false;
    }

    static bool is_stop_tok(const SamplingParams& sp, int32_t tok) {
        if (tok == kEosTokId) return true;
        for (int32_t s : sp.stop_tokens) if (s == tok) return true;
        return false;
    }

    static int32_t apply_thought_guard(bool& in_thought, int32_t thought_end, int32_t tok) {
        if (in_thought && tok == kEosTokId) {
            in_thought = false;
            return thought_end;
        }
        if (tok == thought_end) in_thought = false;
        return tok;
    }

    static void apply_mask(const SamplingParams& sp, const std::vector<int32_t>& gen,
                           std::vector<uint64_t>& bitset, float* logits) {
        if (!sp.logit_mask_fn) return;
        bitset.assign((kVocab + 63) / 64, 0ULL);
        sp.logit_mask_fn(gen, bitset);
        const size_t n_words = bitset.size();
        const size_t full_words = static_cast<size_t>(kVocab) >> 6;
        bool any_allowed = false;
        for (size_t w = 0; w < std::min(n_words, full_words); ++w) {
            if (bitset[w] != 0ULL) { any_allowed = true; break; }
        }
        if (!any_allowed && n_words > full_words && (kVocab & 63) != 0) {
            const uint64_t tail_mask = (1ULL << (kVocab & 63)) - 1ULL;
            if ((bitset[full_words] & tail_mask) != 0ULL) any_allowed = true;
        }
        if (!any_allowed) return;
        for (int v = 0; v < kVocab; ++v) {
            const size_t w = static_cast<size_t>(v) >> 6;
            const bool ok = (w < n_words) && (((bitset[w] >> (v & 63)) & 1ULL) != 0ULL);
            if (!ok) logits[v] = -1e30f;
        }
    }

    static int32_t draw_from_row(float* logits, const SamplingParams& sp, uint64_t& rng, std::vector<float>& probs) {
        if (sp.temperature <= 1e-6f) {
            return static_cast<int32_t>(std::max_element(logits, logits + kVocab) - logits);
        }
        if (static_cast<int>(probs.size()) < kVocab) probs.resize(kVocab);
        sampling_probs(logits, kVocab, sp.temperature, sp.top_k, sp.top_p, probs.data());
        return draw_token(probs.data(), kVocab, rng);
    }

    static void push_token(const std::shared_ptr<BatchJob>& job, int32_t tid) {
        {
            std::lock_guard<std::mutex> lk(job->mu);
            job->pending_toks.push_back(tid);
        }
        job->cv.notify_one();
    }

    static void finish_job(const std::shared_ptr<BatchJob>& job, bool ok, bool intr, bool canc, const StepTiming& tm) {
        {
            std::lock_guard<std::mutex> lk(job->mu);
            job->tm          = tm;
            job->engine_ok   = ok;
            job->interrupted = intr;
            job->cancelled   = canc;
            job->done        = true;
        }
        job->cv.notify_one();
    }

    int alloc_slot() {
        for (int i = 0; i < static_cast<int>(slot_used_.size()); ++i) {
            if (!slot_used_[i]) { slot_used_[i] = true; return i; }
        }
        return -1;
    }

    void loop() {
        const int max_b    = std::max(2, engine_.max_batch());
        const int slot_ctx = engine_.batch_slot_ctx();
        std::vector<float> pf_logits(kVocab);
        std::vector<float> batch_logits(static_cast<size_t>(max_b) * kVocab);
        std::vector<float> sample_probs;
        std::vector<uint64_t> mask_bitset;
        std::vector<int32_t> step_sids(max_b), step_in(max_b), step_greedy(max_b);

        // Full slots keep their cache and sampling state. Drain their peers, then
        // finish them in the order they filled before admitting new work.
        std::deque<ActiveSlot> overflow;
        bool full_context = false;
        auto next_look = std::chrono::steady_clock::now();
        auto drop_waiting = [&](ActiveSlot& sl, bool canc) {
            slot_used_[sl.sid] = false;
            StepTiming tm{};
            tm.prompt_tokens = static_cast<int>(sl.job->prompt_ids->size());
            tm.cached_tokens = sl.cached_tokens;
            finish_job(sl.job, canc, g_stop.load() || stopped_, canc, tm);
        };
        for (;;) {
            // Wait for work when idle
            if (active_.empty() && overflow.empty()) {
                std::unique_lock<std::mutex> lk(q_mu_);
                q_cv_.wait(lk, [&]() { return !queue_.empty() || stopped_ || g_stop.load(); });
                if ((stopped_ || g_stop.load()) && queue_.empty()) break;
            }

            if (stopped_ || g_stop.load()) {
                // Drain remaining active & queued jobs cleanly on shutdown
                for (auto& sl : overflow) active_.push_back(std::move(sl));
                for (auto& sl : active_) {
                    StepTiming tm{};
                    tm.prompt_tokens    = static_cast<int>(sl.job->prompt_ids->size());
                    tm.cached_tokens    = sl.cached_tokens;
                    tm.generated_tokens = static_cast<int>(sl.generated.size());
                    finish_job(sl.job, false, true, false, tm);
                    slot_used_[sl.sid] = false;
                }
                active_.clear();
                std::deque<std::shared_ptr<BatchJob>> rem;
                {
                    std::lock_guard<std::mutex> lk(q_mu_);
                    rem.swap(queue_);
                }
                for (auto& j : rem) {
                    StepTiming tm{};
                    tm.prompt_tokens = static_cast<int>(j->prompt_ids->size());
                    finish_job(j, false, true, false, tm);
                }
                break;
            }

            // New chats wait for full slots, so a client that has left must not keep its place.
            if (!overflow.empty() && std::chrono::steady_clock::now() >= next_look) {
                next_look = std::chrono::steady_clock::now() + std::chrono::milliseconds(250);
                for (auto it = overflow.begin(); it != overflow.end();) {
                    if (left_while_waiting(*it->job)) {
                        drop_waiting(*it, true);
                        it = overflow.erase(it);
                    } else {
                        ++it;
                    }
                }
            }

            if (active_.empty() && !overflow.empty()) {
                ActiveSlot sl = std::move(overflow.front());
                overflow.pop_front();
                const bool canc = cancelled_before_resume(*sl.job);
                if (canc || !engine_.batch_copy_to_active(sl.sid)) {
                    drop_waiting(sl, canc);
                    continue;
                }
                active_.push_back(std::move(sl));
                full_context = true;
            } else if (active_.empty()) {
                full_context = false;
            }

            // Determine whether to run Mode A (Solo DFly2.1+SAM fast path or VL) or Mode B (Continuous Batching)
            std::shared_ptr<BatchJob> solo_job;
            if (active_.empty()) {
                std::lock_guard<std::mutex> lk(q_mu_);
                const bool front_is_vl = !queue_.empty() && queue_.front()->images && !queue_.front()->images->empty();
                if (queue_.size() == 1 || front_is_vl ||
                    (!queue_.empty() && static_cast<int>(queue_.front()->prompt_ids->size()) + 2 >= slot_ctx)) {
                    solo_job = std::move(queue_.front());
                    queue_.pop_front();
                }
            }

            if (solo_job) {
                if (solo_job->cancel_req.load(std::memory_order_acquire) ||
                    (!solo_job->stream && sock_gone_readonly(solo_job->cfd))) {
                    StepTiming tm{};
                    tm.prompt_tokens = static_cast<int>(solo_job->prompt_ids->size());
                    finish_job(solo_job, true, false, true, tm);
                    continue;
                }
                const bool is_vl = (solo_job->images != nullptr && !solo_job->images->empty());
                SamplingParams run_sp = solo_job->sp;
                bool pf_cancelled = false;
                run_sp.cancel_prefill = [&]() {
                    if (g_stop.load() || stopped_) return true;
                    if (solo_job->cancel_req.load(std::memory_order_acquire) || sock_gone_readonly(solo_job->cfd)) {
                        engine_.discard_incomplete_replay();
                        pf_cancelled = true;
                        return true;
                    }
                    return false;
                };
                if (!is_vl && static_cast<int>(solo_job->prompt_ids->size()) + 2 < slot_ctx) {
                    run_sp.should_yield = [&]() {
                        std::lock_guard<std::mutex> lk(q_mu_);
                        return !queue_.empty();
                    };
                }
                std::vector<int32_t> solo_out;
                StepTiming solo_tm{};
                auto solo_cb = [&](int32_t tid) {
                    push_token(solo_job, tid);
                    return !g_stop.load() && !stopped_ && !solo_job->cancel_req.load(std::memory_order_acquire);
                };
                bool ok = is_vl
                    ? engine_.generate_vl(*solo_job->prompt_ids, *solo_job->images, run_sp, solo_out, &solo_tm, solo_cb)
                    : engine_.generate(*solo_job->prompt_ids, run_sp, solo_out, &solo_tm, solo_cb);
                if (!is_vl && ok && solo_tm.yielded && !solo_out.empty() && !g_stop.load() && !stopped_ &&
                    !solo_job->cancel_req.load(std::memory_order_acquire)) {
                    const int sid = alloc_slot();
                    if (sid >= 0 && engine_.batch_copy_from_active(sid)) {
                        ActiveSlot sl(sid, solo_job);
                        sl.generated      = std::move(solo_out);
                        sl.next_input_tok = sl.generated.back();
                        sl.seq_len        = static_cast<int>(solo_job->prompt_ids->size() + sl.generated.size()) - 1;
                        sl.prefill_ms     = solo_tm.prefill_ms;
                        sl.cached_tokens  = solo_tm.cached_tokens;
                        sl.t_pf1          = std::chrono::steady_clock::now();
                        sl.t_dec0         = sl.t_pf1;
                        for (int32_t t : sl.generated) {
                            if (sl.has_pen) sl.penalties.note(t);
                            if (t == solo_job->sp.thought_end) sl.in_thought = false;
                        }
                        if (solo_job->sp.temperature > 1e-6f) {
                            sl.rng ^= static_cast<uint64_t>(sl.generated.size()) * 0x9E3779B97F4A7C15ULL;
                        }
                        active_.push_back(std::move(sl));
                        continue;
                    }
                    if (sid >= 0) slot_used_[sid] = false;
                }
                finish_job(solo_job, ok, g_stop.load() || stopped_,
                           pf_cancelled || solo_job->cancel_req.load(std::memory_order_acquire), solo_tm);
                continue;
            }

            // Mode B — Step 1: Admit queued requests up to max_batch slots!
            while (!full_context && overflow.empty() &&
                   static_cast<int>(active_.size()) < max_b && !stopped_ && !g_stop.load()) {
                std::shared_ptr<BatchJob> next_job;
                {
                    std::lock_guard<std::mutex> lk(q_mu_);
                    if (queue_.empty()) break;
                    // Oversized or VL prompt waits until active batch drains, then runs solo!
                    if ((queue_.front()->images && !queue_.front()->images->empty()) ||
                        static_cast<int>(queue_.front()->prompt_ids->size()) + 2 >= slot_ctx) break;
                    next_job = std::move(queue_.front());
                    queue_.pop_front();
                }
                if (next_job->cancel_req.load(std::memory_order_acquire) ||
                    (!next_job->stream && sock_gone_readonly(next_job->cfd))) {
                    StepTiming tm{};
                    tm.prompt_tokens = static_cast<int>(next_job->prompt_ids->size());
                    finish_job(next_job, true, false, true, tm);
                    continue;
                }
                const int sid = alloc_slot();
                if (sid < 0) break;
                ActiveSlot sl(sid, next_job);
                bool pf_cancelled = false;
                int32_t first_tok = 0;
                bool ok = engine_.prefill_prompt_into_active(
                    *next_job->prompt_ids, sl.need_logits,
                    sl.need_logits ? pf_logits.data() : nullptr,
                    &first_tok, &sl.cached_tokens, &sl.prefill_ms,
                    [&]() {
                        if (g_stop.load() || stopped_) return true;
                        if (next_job->cancel_req.load(std::memory_order_acquire) || sock_gone_readonly(next_job->cfd)) {
                            engine_.discard_incomplete_replay();
                            pf_cancelled = true;
                            return true;
                        }
                        return false;
                    });
                if (!ok) {
                    slot_used_[sid] = false;
                    StepTiming tm{};
                    tm.prompt_tokens = static_cast<int>(next_job->prompt_ids->size());
                    finish_job(next_job, false, g_stop.load() || stopped_, pf_cancelled, tm);
                    continue;
                }
                if (sl.need_logits) {
                    if (sl.has_pen) sl.penalties.apply(pf_logits.data(), kVocab);
                    if (sl.has_mask) apply_mask(next_job->sp, sl.generated, mask_bitset, pf_logits.data());
                    first_tok = draw_from_row(pf_logits.data(), next_job->sp, sl.rng, sample_probs);
                }
                first_tok = apply_thought_guard(sl.in_thought, next_job->sp.thought_end, first_tok);
                if (sl.has_pen) sl.penalties.note(first_tok);
                sl.t_pf1 = std::chrono::steady_clock::now();
                sl.t_dec0 = sl.t_pf1;
                sl.generated.push_back(first_tok);
                push_token(next_job, first_tok);

                const int n_prompt = static_cast<int>(next_job->prompt_ids->size());
                const bool done_now = is_stop_tok(next_job->sp, first_tok) ||
                                      static_cast<int>(sl.generated.size()) >= next_job->sp.max_tokens ||
                                      next_job->cancel_req.load(std::memory_order_acquire) ||
                                      (n_prompt + 1 >= slot_ctx);
                if (done_now) {
                    slot_used_[sid] = false;
                    StepTiming tm{};
                    tm.prompt_tokens    = n_prompt;
                    tm.cached_tokens    = sl.cached_tokens;
                    tm.generated_tokens = 1;
                    tm.prefill_ms       = sl.prefill_ms;
                    tm.ttft_ms          = std::chrono::duration<double, std::milli>(sl.t_pf1 - next_job->t_enqueue).count();
                    tm.prefill_tps      = (n_prompt > sl.cached_tokens && sl.prefill_ms > 0.0)
                                          ? ((n_prompt - sl.cached_tokens) * 1000.0 / sl.prefill_ms) : 0.0;
                    finish_job(next_job, true, false, next_job->cancel_req.load(std::memory_order_acquire), tm);
                    continue;
                }
                if (!engine_.batch_copy_from_active(sid)) {
                    slot_used_[sid] = false;
                    StepTiming tm{};
                    tm.prompt_tokens = n_prompt;
                    finish_job(next_job, false, false, false, tm);
                    continue;
                }
                sl.next_input_tok = first_tok;
                sl.seq_len        = n_prompt;
                active_.push_back(std::move(sl));
            }

            if (active_.empty()) continue;

            // The slot holds every input except the last token sent to the
            // client. Feed it exactly once after restoring the full context.
            const int B = static_cast<int>(active_.size());
            bool any_need_logits = false;
            for (int b = 0; b < B; ++b) {
                step_sids[b] = active_[b].sid;
                step_in[b]   = active_[b].next_input_tok;
                if (active_[b].need_logits) any_need_logits = true;
            }
            float* logits = any_need_logits ? batch_logits.data() : nullptr;
            int32_t* greedy = any_need_logits ? nullptr : step_greedy.data();
            const bool ok = full_context
                ? engine_.forward_tokens(step_in.data(), 1, 1, logits, false, greedy)
                : engine_.forward_batch_step(step_sids.data(), step_in.data(), B, logits, greedy);
            if (!ok) {
                for (auto& sl : active_) {
                    StepTiming tm{};
                    tm.prompt_tokens    = static_cast<int>(sl.job->prompt_ids->size());
                    tm.cached_tokens    = sl.cached_tokens;
                    tm.generated_tokens = static_cast<int>(sl.generated.size());
                    finish_job(sl.job, false, false, false, tm);
                    slot_used_[sl.sid] = false;
                }
                active_.clear();
                continue;
            }

            const auto now = std::chrono::steady_clock::now();
            std::vector<ActiveSlot> survivors;
            survivors.reserve(active_.size());
            for (int b = 0; b < B; ++b) {
                ActiveSlot& sl = active_[b];
                int32_t tok = 0;
                if (!any_need_logits) {
                    tok = step_greedy[b];
                } else {
                    float* row = batch_logits.data() + static_cast<size_t>(b) * kVocab;
                    if (!sl.need_logits) {
                        tok = static_cast<int32_t>(std::max_element(row, row + kVocab) - row);
                    } else {
                        if (sl.has_pen) sl.penalties.apply(row, kVocab);
                        if (sl.has_mask) apply_mask(sl.job->sp, sl.generated, mask_bitset, row);
                        tok = draw_from_row(row, sl.job->sp, sl.rng, sample_probs);
                    }
                }
                tok = apply_thought_guard(sl.in_thought, sl.job->sp.thought_end, tok);
                if (sl.has_pen) sl.penalties.note(tok);
                sl.generated.push_back(tok);
                sl.next_input_tok = tok;
                sl.seq_len += 1;
                push_token(sl.job, tok);

                const bool canc = sl.job->cancel_req.load(std::memory_order_acquire) ||
                                  (!sl.job->stream && sock_gone_readonly(sl.job->cfd));
                const bool slot_full = sl.seq_len + 1 >= slot_ctx;
                // Keep the same context reserve as generate() for solo decode.
                const bool done = is_stop_tok(sl.job->sp, tok) ||
                                  static_cast<int>(sl.generated.size()) >= sl.job->sp.max_tokens ||
                                  (slot_full && sl.seq_len + 16 >= engine_.max_seq_len()) ||
                                  canc || g_stop.load() || stopped_;
                if (done) {
                    const int n_prompt = static_cast<int>(sl.job->prompt_ids->size());
                    const int n_gen    = static_cast<int>(sl.generated.size());
                    StepTiming tm{};
                    tm.prompt_tokens    = n_prompt;
                    tm.cached_tokens    = sl.cached_tokens;
                    tm.generated_tokens = n_gen;
                    tm.prefill_ms       = sl.prefill_ms;
                    tm.ttft_ms          = std::chrono::duration<double, std::milli>(sl.t_pf1 - sl.job->t_enqueue).count();
                    tm.decode_ms        = std::chrono::duration<double, std::milli>(now - sl.t_dec0).count();
                    tm.prefill_tps      = (n_prompt > sl.cached_tokens && sl.prefill_ms > 0.0)
                                          ? ((n_prompt - sl.cached_tokens) * 1000.0 / sl.prefill_ms) : 0.0;
                    tm.decode_tps       = (n_gen > 1 && tm.decode_ms > 0.0) ? ((n_gen - 1) * 1000.0 / tm.decode_ms) : 0.0;
                    finish_job(sl.job, true, g_stop.load() || stopped_, canc && !g_stop.load() && !stopped_, tm);
                    slot_used_[sl.sid] = false;
                } else if (slot_full && !full_context) {
                    overflow.push_back(std::move(sl));
                } else {
                    survivors.push_back(std::move(sl));
                }
            }
            active_.swap(survivors);
        }
    }

    Hy41Engine& engine_;
    std::mutex q_mu_;
    std::condition_variable q_cv_;
    std::deque<std::shared_ptr<BatchJob>> queue_;
    std::vector<ActiveSlot> active_;
    std::vector<bool> slot_used_;
    bool stopped_ = false;
    std::thread worker_;
};

struct ServerState {
    Hy41Engine& engine;
    const Hy41Tokenizer& tok;
    const ServerConfig& cfg;

    std::mutex eng_mu;
    std::atomic<int> eng_fd{-1}; // the client whose reply holds eng_mu
    std::unique_ptr<ContinuousBatchScheduler> scheduler; // non-null when engine.max_batch() >= 2
    std::atomic<uint64_t> req_counter{1};
    std::atomic<int> active_prefills{0};
    std::atomic<int> active_conns{0};
    int sse_pace_ms = 0; // HY41_SSE_PACE_MS: least time between two streamed words while another request waits. The model waits too.

    ResponseStore response_store;

    // Lazily built once on first JSON-schema constrained request (0 ns / 0 bytes when unused)
    std::once_flag vocab_once;
    json_fsm::VocabIndex vocab_index;
    json_fsm::BitmaskLruCache bitmask_cache;

    ServerState(Hy41Engine& e, const Hy41Tokenizer& t, const ServerConfig& c)
        : engine(e), tok(t), cfg(c) {}

    const json_fsm::VocabIndex& get_vocab_index() {
        std::call_once(vocab_once, [&]() {
            const int32_t vs = static_cast<int32_t>(std::max<size_t>(tok.vocab_size(), static_cast<size_t>(kVocab)));
            const int32_t think_end_id = tok.token_to_id("</think:opensource>");
            vocab_index.build(
                vs,
                [&](int32_t id) { return tok.decode_token(id); },
                [&](int32_t id) { return tok.is_special_token(id); },
                tok.eos_id(),
                // When there is a closing token, its spelling in ordinary tokens is just text.
                think_end_id,
                think_end_id < 0 ? std::vector<std::string>{"</think:opensource>"} : std::vector<std::string>{});
        });
        return vocab_index;
    }
};

// False if the body isn't one whole JSON object, for example because Content-Length is too short or missing.
// Looks at brackets and strings only: the fields are read later.
static bool is_whole_object(const std::string& s) {
    std::string open; // closing brackets still to come
    bool in_string = false, ended = false;
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (in_string) {
            if (c == '\\') ++i;
            else if (c == '"') in_string = false;
        } else if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
        } else if (ended || (open.empty() && c != '{')) {
            return false;
        } else if (c == '"') {
            in_string = true;
        } else if (c == '{' || c == '[') {
            open += c == '{' ? '}' : ']';
        } else if (c == '}' || c == ']') {
            if (open.back() != c) return false;
            open.pop_back();
            ended = open.empty();
        }
    }
    return ended;
}

static size_t parse_content_length(const std::string& req, size_t hdr_end) {
    size_t pos = 0;
    while (pos < hdr_end) {
        size_t eol = req.find("\r\n", pos);
        if (eol == std::string::npos || eol > hdr_end) eol = hdr_end;
        if (eol - pos >= 15) {
            static constexpr const char kHdr[] = "content-length:";
            bool match = true;
            for (size_t k = 0; k < 15; ++k) {
                if (std::tolower(static_cast<unsigned char>(req[pos + k])) != kHdr[k]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                return std::strtoull(req.c_str() + pos + 15, nullptr, 10);
            }
        }
        pos = eol + 2;
    }
    return 0;
}

static bool is_chunked(const std::string& req, size_t hdr_end) {
    std::string head = req.substr(0, hdr_end);
    std::transform(head.begin(), head.end(), head.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    const size_t p = head.find("\r\ntransfer-encoding:");
    return p != std::string::npos && head.substr(p, head.find("\r\n", p + 2) - p).find("chunked") != std::string::npos;
}

// Moves the chunks that have arrived whole from req[pos..] to `body`.
// Returns 1 after the last one, 0 when more has to be read, -1 if it is not chunked data.
static int take_chunks(const std::string& req, size_t& pos, std::string& body) {
    while (true) {
        const size_t eol = req.find("\r\n", pos);
        if (eol == std::string::npos) return req.size() - pos > 4096 ? -1 : 0;
        if (!std::isxdigit(static_cast<unsigned char>(req[pos]))) return -1;
        const size_t len = std::strtoull(req.c_str() + pos, nullptr, 16);
        if (len > (1ULL << 32)) return -1;
        if (len == 0) { // trailer lines, then an empty one
            return req.find("\r\n\r\n", eol) != std::string::npos ? 1 : 0;
        }
        const size_t data = eol + 2;
        if (req.size() < data + len + 2) return 0;
        if (req.compare(data + len, 2, "\r\n") != 0) return -1;
        body.append(req, data, len);
        pos = data + len + 2;
    }
}

static void handle_client(int cfd, ServerState& st) {
    struct ConnGuard {
        std::atomic<int>& c;
        int fd;
        ~ConnGuard() { ::close(fd); c.fetch_sub(1, std::memory_order_relaxed); }
    } cg{st.active_conns, cfd};

    // Read HTTP request headers + body
    std::string req;
    req.reserve(8192);
    char buf[4096];
    size_t hdr_end = std::string::npos;
    size_t content_len = 0;
    bool chunked = false;
    int chunks_done = 0;
    size_t chunk_pos = 0;
    std::string body;
    while (true) {
        ssize_t r = ::recv(cfd, buf, sizeof(buf), 0);
        if (r <= 0) break;
        req.append(buf, static_cast<size_t>(r));
        if (req.size() > kMaxRequestBytes) { refuse_large_request(cfd); return; }
        if (hdr_end == std::string::npos) {
            hdr_end = req.find("\r\n\r\n");
            if (hdr_end != std::string::npos) {
                content_len = parse_content_length(req, hdr_end);
                chunked = is_chunked(req, hdr_end);
                chunk_pos = hdr_end + 4;
            }
        }
        if (chunked) {
            chunks_done = take_chunks(req, chunk_pos, body);
            if (chunks_done != 0) break;
            continue;
        }
        if (hdr_end != std::string::npos && req.size() >= hdr_end + 4 + content_len) break;
    }

    if (chunks_done < 0) {
        send_http(cfd, 400, "application/json", "{\"error\":{\"type\":\"invalid_request_error\",\"message\":\"bad chunked request body\"}}");
        return;
    }
    if (hdr_end == std::string::npos || (chunked ? chunks_done == 0 : req.size() < hdr_end + 4 + content_len)) return; // gone, or silent for too long
    std::string head = req.substr(0, hdr_end);
    if (!chunked) body = req.substr(hdr_end + 4, content_len);

    size_t sp1 = head.find(' ');
    size_t sp2 = (sp1 != std::string::npos) ? head.find(' ', sp1 + 1) : std::string::npos;
    const bool http11 = sp2 != std::string::npos && head.compare(sp2 + 1, 8, "HTTP/1.1") == 0;
    std::string method = (sp1 != std::string::npos) ? head.substr(0, sp1) : "";
    std::string path   = (sp2 != std::string::npos) ? head.substr(sp1 + 1, sp2 - sp1 - 1) : "";
    if (size_t q = path.find('?'); q != std::string::npos) path.resize(q);

    if (method == "OPTIONS") {
        const char* resp = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\n"
                           "Access-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n\r\n";
        send_all(cfd, resp, std::strlen(resp));
        return;
    }
    if (path == "/health") {
        send_http(cfd, 200, "application/json", "{\"status\":\"ok\"}");
        return;
    }
    if (path == "/v1/models") {
        std::string m = "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(st.cfg.served_name) +
                        "\",\"object\":\"model\",\"owned_by\":\"janght-cuda\"}]}";
        send_http(cfd, 200, "application/json", m);
        return;
    }

    // GET / DELETE /v1/responses/{id}
    if (path.rfind("/v1/responses/", 0) == 0 && path.size() > 14 && path.find('/', 14) == std::string::npos) {
        const std::string target_id = path.substr(14);
        if (method == "GET") {
            StoredResponse sr;
            if (!st.response_store.get(target_id, sr)) {
                send_http(cfd, 404, "application/json",
                          "{\"error\":{\"type\":\"invalid_request_error\",\"code\":\"response_not_found\","
                          "\"message\":\"Response '" + json_escape(target_id) + "' not found\"}}");
                return;
            }
            send_http(cfd, 200, "application/json", sr.response_json);
            return;
        }
        if (method == "DELETE") {
            if (!st.response_store.erase(target_id)) {
                send_http(cfd, 404, "application/json",
                          "{\"error\":{\"type\":\"invalid_request_error\",\"code\":\"response_not_found\","
                          "\"message\":\"Response '" + json_escape(target_id) + "' not found\"}}");
                return;
            }
            send_http(cfd, 200, "application/json",
                      "{\"id\":\"" + json_escape(target_id) + "\",\"object\":\"response.deleted\",\"deleted\":true}");
            return;
        }
        send_http(cfd, 405, "application/json", "{\"error\":{\"type\":\"invalid_request_error\",\"message\":\"method not allowed\"}}");
        return;
    }

    const bool is_chat = (method == "POST" && path == "/v1/chat/completions");
    const bool is_comp = (method == "POST" && path == "/v1/completions");
    const bool is_anth = (method == "POST" && path == "/v1/messages");
    const bool is_resp = (method == "POST" && path == "/v1/responses");
    if (!is_chat && !is_comp && !is_anth && !is_resp) {
        send_http(cfd, 404, "application/json", "{\"error\":\"not found\"}");
        return;
    }
    if (!is_whole_object(body)) {
        send_http(cfd, 400, "application/json",
                  "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"the request body is not a complete JSON object\"}}");
        return;
    }

    auto refuse = [&](const std::string& why) {
        send_http(cfd, 400, "application/json",
                  "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"" + json_escape(why) + "\"}}");
    };

    size_t n_pos = 0;
    if ((is_chat || is_comp) && find_json_key(body, "n", n_pos) && body.compare(n_pos, 4, "null") != 0) {
        float n;
        if (!read_num_in(body, n_pos, 1, 1, n) || n != 1) return refuse("Only n=1 is supported");
    }

    // A wrong value is refused, not replaced by the default in silence. null means the default.
    auto bad_number = [&](const char* key, double lo, double hi, bool whole) {
        size_t p = 0;
        float unused;
        if (!find_json_key(body, key, p) || body.compare(p, 4, "null") == 0) return false;
        if (read_num_in(body, p, lo, hi, unused)) {
            const double v = std::strtod(body.c_str() + p, nullptr);
            if (!whole || v == std::floor(v)) return false;
        }
        char msg[96];
        std::snprintf(msg, sizeof(msg), hi < 1e9 ? "%s must be a%s number from %g to %g" : "%s must be a%s number of at least %g",
                      key, whole ? " whole" : "", lo, hi);
        refuse(msg);
        return true;
    };
    if (bad_number("temperature", 0, 1e18, false) || bad_number("top_p", 0, 1, false) || bad_number("top_k", -1, 1e18, true) ||
        bad_number("max_tokens", -1, 1e18, true) || bad_number("max_completion_tokens", -1, 1e18, true) ||
        (is_resp && bad_number("max_output_tokens", -1, 1e18, true))) return;

    SamplingParams sp;
    if (!is_resp) {
        sp.max_tokens = static_cast<int>(extract_json_num(body, "max_completion_tokens",
                                                          extract_json_num(body, "max_tokens", 512)));
    }
    if (is_chat && sp.max_tokens == 0) return refuse("max_tokens or max_completion_tokens must not be 0");
    if ((is_chat || is_comp) && sp.max_tokens < 0) sp.max_tokens = st.engine.max_seq_len(); // -1 = no limit, as in ling33
    sp.temperature = static_cast<float>(extract_json_num(body, "temperature", 0.0));
    sp.top_p       = static_cast<float>(extract_json_num(body, "top_p", 1.0));
    sp.top_k       = static_cast<int>(extract_json_num(body, "top_k", -1));
    // A double loses low bits of integer seeds above 2^53.
    size_t seed_pos = 0;
    if (find_json_key(body, "seed", seed_pos)) {
        const char* start = body.c_str() + seed_pos;
        char* end = nullptr;
        const auto value = std::strtoull(start, &end, 10);
        if (end != start) sp.seed = (*end == '.' || *end == 'e' || *end == 'E')
            ? static_cast<uint64_t>(std::strtod(start, nullptr)) : value;
    }
    // null means the default. Below 0.01 a repetition penalty can overflow the scores.
    auto bad_penalty = [&](const char* key, double lo, double hi, float& v) {
        size_t p = 0;
        if (!find_json_key(body, key, p) || body.compare(p, 4, "null") == 0 || read_num_in(body, p, lo, hi, v)) return false;
        char msg[160];
        std::snprintf(msg, sizeof(msg), "{\"error\":{\"type\":\"invalid_request_error\",\"message\":\"%s must be a number from %g to %g%s\"}}", key, lo, hi, lo > 0 ? ", or 0 for off" : "");
        send_http(cfd, 400, "application/json", msg);
        return true;
    };
    if (bad_penalty("repetition_penalty", 0.01, 100, sp.repetition_penalty) || bad_penalty("presence_penalty", -2, 2, sp.presence_penalty) ||
        bad_penalty("frequency_penalty", -2, 2, sp.frequency_penalty)) return;
    if (sp.repetition_penalty == 0.0f) sp.repetition_penalty = 1.0f;
    sp.use_dfly2   = extract_json_bool(body, "use_dfly2", true);
    const bool stream = extract_json_bool(body, "stream", false);

    std::string kwargs;
    std::optional<bool> preserved_thinking;
    extract_json_raw(body, "chat_template_kwargs", kwargs);
    // Anything but true or false returns the default, so it gives two different answers.
    const bool keep = extract_json_bool(kwargs, "preserved_thinking", true);
    if (keep == extract_json_bool(kwargs, "preserved_thinking", false)) preserved_thinking = keep;

    std::string reasoning_effort = "high";
    if (!extract_json_string(body, "reasoning_effort", reasoning_effort)) {
        // An empty options object (or null) supplies no override.
        std::string r_raw, eff, flag;
        if (extract_json_raw(body, "reasoning", r_raw) && extract_json_string(r_raw, "effort", eff)) {
            reasoning_effort = (eff == "none" || eff == "no_think") ? "no_think" : "high";
        } else if ((extract_json_raw(kwargs, "enable_thinking", flag) && flag != "null") ||
                   extract_json_string(kwargs, "reasoning_effort", eff)) {
            if (!extract_json_bool(kwargs, "enable_thinking", true)) {
                reasoning_effort = "no_think";
            } else {
                extract_json_string(kwargs, "reasoning_effort", reasoning_effort); // the template's own name for it
            }
        } else if (extract_json_raw(body, "thinking", r_raw)) {
            std::string ttype;
            if (extract_json_string(r_raw, "type", ttype) && ttype == "disabled") {
                reasoning_effort = "no_think";
            }
        }
    }

    if (reasoning_effort == "none") reasoning_effort = "no_think"; // OpenAI's name for it

    // Parse stop sequences (`stop_sequences` on Anthropic, `stop` on OpenAI endpoints)
    StopSequenceFilter stop_filter;
    if (is_anth) {
        extract_json_string_list(body, "stop_sequences", stop_filter.stops);
    } else {
        extract_json_string_list(body, "stop", stop_filter.stops);
    }

    // Parse optional JSON Schema constraint (`response_format` on chat, `text.format` on responses)
    json_fsm::CompiledSchema compiled_schema;
    bool has_schema = false;
    if (is_chat) {
        std::string rf_raw;
        if (extract_json_raw(body, "response_format", rf_raw)) {
            std::string serr;
            int rc = parse_schema_format_obj(rf_raw, compiled_schema, serr);
            if (rc < 0) {
                send_http(cfd, 400, "application/json",
                          "{\"error\":{\"type\":\"invalid_request_error\",\"code\":\"invalid_schema\",\"message\":\"" +
                          json_escape(serr) + "\"}}");
                return;
            }
            has_schema = (rc == 1);
        }
    } else if (is_resp) {
        std::string text_raw, fmt_raw;
        if (extract_json_raw(body, "text", text_raw) && extract_json_raw(text_raw, "format", fmt_raw)) {
            std::string serr;
            int rc = parse_schema_format_obj(fmt_raw, compiled_schema, serr);
            if (rc < 0) {
                send_http(cfd, 400, "application/json",
                          "{\"error\":{\"type\":\"invalid_request_error\",\"code\":\"invalid_schema\",\"message\":\"" +
                          json_escape(serr) + "\"}}");
                return;
            }
            has_schema = (rc == 1);
        }
    }

    ChatTools tools;
    // A JSON answer format keeps the existing constrained answer path.
    if ((is_chat || is_resp || is_anth) && !has_schema) {
        std::string functions, choice;
        extract_json_raw(body, "tools", functions);
        extract_json_raw(body, "tool_choice", choice);
        const auto error = is_anth ? tools.prepare_messages(functions, choice)
                                   : tools.prepare(functions, choice, is_resp);
        if (!error.empty()) return refuse(error);
        if (!is_anth) tools.parallel = extract_json_bool(body, "parallel_tool_calls", true);
    }

    // Responses API state preparation
    std::string resp_instructions;
    std::string prev_resp_id;
    bool resp_store = true;
    std::vector<ChatMessage> resp_clean_msgs, prompt_msgs;
    std::vector<vision::PreprocessedImage> req_images;
    ImageFiles resp_images;
    std::string img_err;

    std::string prompt_str;
    if (is_comp) {
        size_t p = 0;
        bool ok = extract_json_string(body, "prompt", prompt_str);
        if (!ok && find_json_key(body, "prompt", p) && body[p] == '[') {
            int n = 0;
            for_json_array(body, p, [&](size_t elem) { ok = n++ == 0 && json_read_string(body, elem, prompt_str); });
        }
        if (!ok) return refuse("prompt must be one text (several prompts or token ids in one request are not supported)");
    } else if (is_resp) {
        resp_store = extract_json_bool(body, "store", true);
        extract_json_string(body, "instructions", resp_instructions);
        extract_json_string(body, "previous_response_id", prev_resp_id);

        if (!prev_resp_id.empty()) {
            StoredResponse prev;
            if (!st.response_store.get(prev_resp_id, prev)) {
                send_http(cfd, 404, "application/json",
                          "{\"error\":{\"type\":\"invalid_request_error\",\"code\":\"response_not_found\","
                          "\"message\":\"Previous response '" + json_escape(prev_resp_id) + "' not found\"}}");
                return;
            }
            resp_clean_msgs = std::move(prev.clean_messages);
            resp_images = std::move(prev.images);
            for (const auto& file : resp_images) {
                if (!prepare_image(file, req_images.emplace_back(), img_err)) return refuse(img_err);
            }
        }

        auto input_msgs = extract_responses_input(body, &req_images, &img_err, resp_store ? &resp_images : nullptr);
        if (!img_err.empty()) return refuse(img_err);
        if (has_unknown_role(input_msgs)) return refuse("Unsupported message role. Use system, developer, user, assistant or tool");
        if (input_msgs.empty()) return refuse("input has no message, or the request is not valid JSON");
        for (auto& m : input_msgs) resp_clean_msgs.push_back(std::move(m));

        if (!resp_instructions.empty()) {
            prompt_msgs.push_back(ChatMessage{"system", resp_instructions, "", "", ""});
        }
        prompt_msgs.insert(prompt_msgs.end(), resp_clean_msgs.begin(), resp_clean_msgs.end());
        prompt_str = st.tok.apply_chat_template(prompt_msgs, reasoning_effort, tools.signatures, true, preserved_thinking, tools.required);
    } else {
        auto msgs = extract_messages(body, &req_images, &img_err);
        if (!img_err.empty()) return refuse(img_err);
        if (has_unknown_role(msgs)) return refuse("Unsupported message role. Use system, developer, user, assistant or tool");
        if (msgs.empty()) return refuse("messages has no message, or the request is not valid JSON");
        std::string sys_top;
        if (is_anth && extract_json_text(body, "system", sys_top, 0, "\n") && !sys_top.empty()) {
            msgs.insert(msgs.begin(), ChatMessage{"system", sys_top, "", "", ""});
        }
        prompt_str = st.tok.apply_chat_template(msgs, reasoning_effort, tools.signatures, true, preserved_thinking, tools.required);
    }
    if (!req_images.empty() && !st.engine.has_vision()) {
        return refuse("Vision is not enabled (vision.hy41 not loaded or --no-vision set).");
    }

    auto prompt_ids = st.tok.encode(prompt_str, false);
    std::string output_limit;
    double requested = 512;
    bool limited = false;
    if (is_resp) {
        if (!extract_json_raw(body, "max_output_tokens", output_limit) || output_limit == "null")
            extract_json_raw(body, "max_tokens", output_limit);
        char* end = nullptr;
        const double limit = std::strtod(output_limit.c_str(), &end);
        limited = end != output_limit.c_str();
        if (limited) requested = std::max(1.0, limit);
    }
    // The client never saw the saved thinking, so it must not take the room of the answer: what it may use, up to
    // a quarter of the context. The engine stops 16 tokens before the end, but one token always fits.
    const double answer = requested > 1 ? 15 + std::min<double>(requested, st.engine.max_seq_len() / 4) : 0;
    if (is_resp && prompt_ids.size() + answer > st.engine.max_seq_len()) {
        for (auto& m : prompt_msgs) m.reasoning_content.clear();
        prompt_str = st.tok.apply_chat_template(prompt_msgs, reasoning_effort, tools.signatures, true, preserved_thinking, tools.required);
        prompt_ids = st.tok.encode(prompt_str, false);
    }
    if (prompt_ids.empty()) prompt_ids.push_back(kBosTokId);
    if (prompt_ids.size() > static_cast<size_t>(st.engine.max_seq_len())) {
        send_http(cfd, 400, "application/json",
                  "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"code\":\"context_length_exceeded\",\"message\":\"The prompt has " +
                  std::to_string(prompt_ids.size()) + " tokens, the limit is " + std::to_string(st.engine.max_seq_len()) + " (--max-seq)\"}}");
        return;
    }

    if (is_resp) {
        // Bound the request before converting to int. Prefill can always return the first token.
        const int room = std::max(1, st.engine.max_seq_len() - static_cast<int>(prompt_ids.size()));
        sp.max_tokens = limited ? static_cast<int>(std::min<double>(room, requested)) : 512;
    }

    const uint64_t req_num = st.req_counter.fetch_add(1, std::memory_order_relaxed);
    const std::string rid = is_resp ? new_response_id() : "hy41-" + std::to_string(req_num);
    const int64_t created_at = static_cast<int64_t>(std::time(nullptr));
    std::vector<int32_t> out_ids;
    StepTiming tm{};

    const bool echo = is_comp && extract_json_bool(body, "echo", false);
    // A zero-token text completion needs the prompt count but no generation.
    if (is_comp && sp.max_tokens == 0) {
        const auto count = std::to_string(prompt_ids.size());
        const auto text = echo ? json_escape(prompt_str) : "";
        const std::string reply = "{\"id\":\"" + rid + "\",\"object\":\"text_completion\",\"model\":\"" +
            json_escape(st.cfg.served_name) + "\",\"choices\":[{\"index\":0,\"text\":\"" + text +
            "\",\"finish_reason\":\"length\"}],\"usage\":{\"prompt_tokens\":" + count +
            ",\"completion_tokens\":0,\"total_tokens\":" + count + "}}";
        if (stream) {
            if (!send_sse_headers(cfd, http11)) return;
            const auto frames = "data: " + reply + "\n\ndata: [DONE]\n\n";
            send_sse(cfd, http11, frames, true);
        } else {
            send_http(cfd, 200, "application/json", reply);
        }
        return;
    }

    const bool thinking = !is_comp && reasoning_effort != "no_think"; // prompt ends in <think:opensource>
    if (thinking) sp.thought_end = st.tok.token_to_id("</think:opensource>");

    // Attach JSON Schema FSM logit mask only when requested (0 ns overhead otherwise!)
    std::shared_ptr<json_fsm::JsonSchemaConstrainedSession> fsm_session;
    if (has_schema) {
        const auto& vidx = st.get_vocab_index();
        fsm_session = std::make_shared<json_fsm::JsonSchemaConstrainedSession>(
            compiled_schema, vidx, &st.bitmask_cache, thinking);
        sp.logit_mask_fn = [fsm_session](const std::vector<int32_t>& generated,
                                         std::vector<uint64_t>& allowed_bitset) {
            (*fsm_session)(generated, allowed_bitset);
        };
    }

    // A stream whose client only closed its writing side can still be read. A client that is really gone
    // answers the SSE comment with a reset.
    auto stream_client_gone = [http11](int fd) {
        if (!client_gone(fd)) return false;
        if (!send_sse(fd, http11, ":\n\n")) return true;
        pollfd p{fd, 0, 0};
        return ::poll(&p, 1, 100) > 0 && (p.revents & (POLLERR | POLLHUP)) != 0;
    };

    // Track active/queued prefill for the Smooth SSE Token Pacer (HY41_SSE_PACE_MS)
    PrefillGuard pf_guard(st.active_prefills);
    const bool use_batch_sched = (st.scheduler != nullptr);
    std::unique_lock<std::mutex> lk(st.eng_mu, std::defer_lock);
    if (!use_batch_sched) lk.lock();
    static const std::string kShutdown =
        R"({"type":"error","error":{"type":"api_error","code":"server_shutdown","message":"Server is shutting down. Please retry."}})";
    if (g_stop.load()) {
        send_http(cfd, 503, "application/json", kShutdown);
        return;
    }
    if (!stream && client_gone(cfd)) return; // left while waiting for its turn
    struct FdGuard {
        std::atomic<int>& f;
        bool active;
        ~FdGuard() { if (active) f.store(-1); }
    } fg{st.eng_fd, !use_batch_sched};
    if (!use_batch_sched) st.eng_fd.store(cfd);
    bool interrupted = false, cancelled = false;
    sp.cancel_prefill = [&] {
        interrupted = g_stop.load();
        if (interrupted) return true;
        cancelled = stream ? stream_client_gone(cfd) : client_gone(cfd);
        // The batch thread asks between steps. It has no unfinished prompt, and the engine is its own.
        if (cancelled && !use_batch_sched) st.engine.discard_incomplete_replay();
        return cancelled;
    };

    std::vector<ChatTools::Call> calls;
    auto finish_tools = [&](std::string& text, bool interrupted) {
        tools.finish(interrupted, text, calls);
        for (auto& call : calls) call.arguments = valid_utf8(call.arguments);
    };
    const bool message_tools = is_anth && tools.active();
    MessageBlocks blocks(rid, stream);
    auto finish_blocks = [&](std::string& text, bool cut, bool stopped) {
        finish_tools(text, cut || stopped);
        size_t pos = 0;
        for (const auto& call : calls) {
            blocks.text(text.substr(pos, call.offset - pos));
            blocks.tool(call);
            pos = call.offset;
        }
        blocks.text(text.substr(pos));
    };

    const bool response_tools = is_resp && tools.active();
    ResponseItems items{rid, stream};
    int reasoning_tokens = 0;
    std::string saved_thinking;  // for the next turn only, not in the reply
    std::string options;
    if (response_tools) {
        options = ",\"tools\":[" + tools.response_functions + "],\"tool_choice\":" + tools.response_choice +
                  ",\"parallel_tool_calls\":" + (tools.parallel ? "true" : "false");
    }
    // Echo the requested integer, even when the cache limits generation.
    if (!output_limit.empty() && output_limit.front() != '0' &&
        output_limit.find_first_not_of("0123456789") == std::string::npos)
        options += ",\"max_output_tokens\":" + output_limit;
    auto tool_response = [&](std::string& text, bool cut, bool stopped) {
        finish_tools(text, cut || stopped);
        ChatMessage assistant{"assistant", text, saved_thinking, "", ""};
        size_t pos = 0;
        for (const auto& call : calls) {
            items.message(text.substr(pos, call.offset - pos), cut);
            items.function(call, assistant);
            pos = call.offset;
        }
        items.message(text.substr(pos), cut);
        auto json = build_responses_json(rid, created_at, st.cfg.served_name, resp_instructions,
                                         prev_resp_id, text, cut, tm,
                                         &items.output, options, reasoning_tokens);
        if (resp_store) {
            resp_clean_msgs.push_back(std::move(assistant));
            st.response_store.put(StoredResponse{
                rid, json, std::move(resp_clean_msgs), resp_instructions, created_at, 0, std::move(resp_images)});
        }
        return json;
    };

    auto call_json = [&](size_t i) {
        const auto& c = calls[i];
        return "{" + (stream ? "\"index\":" + std::to_string(i) + "," : "") +
               "\"id\":\"call_" + rid + "_" + std::to_string(i) +
               "\",\"type\":\"function\",\"function\":{\"name\":\"" + json_escape(c.name) +
               "\",\"arguments\":\"" + json_escape(c.arguments) + "\"}}";
    };

    const std::string think_end_tag = "</think:opensource>";
    static const std::string kEngineError =
        "{\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"code\":\"engine_error\",\"message\":\"The engine failed, see the server log\"}}";
    bool engine_ok = true;
    // generate() can succeed even when our callback stops it. Keep a real
    // end token, token limit or stop sequence distinct from a shutdown.
    auto generate = [&](auto on_token) {
        if (use_batch_sched) {
            return st.scheduler->run(prompt_ids, sp, out_ids, tm, cfd, stream, interrupted, cancelled, [&](int32_t tid) {
                pf_guard.mark_done();
                return on_token(tid);
            }, req_images.empty() ? nullptr : &req_images);
        }
        auto cb = [&](int32_t tid) {
            pf_guard.mark_done();
            if (!on_token(tid)) return false;
            if (tid == kEosTokId || (sp.max_tokens > 0 && static_cast<int>(out_ids.size()) >= sp.max_tokens))
                return true;
            interrupted = g_stop.load();
            return !interrupted;
        };
        return req_images.empty()
            ? st.engine.generate(prompt_ids, sp, out_ids, &tm, cb)
            : st.engine.generate_vl(prompt_ids, req_images, sp, out_ids, &tm, cb);
    };

    if (stream) {
        if (!send_sse_headers(cfd, http11)) return;
        if (stream_client_gone(cfd)) return; // the same for a stream, which can be asked now
        SsePacer pacer(st.active_prefills, st.sse_pace_ms);
        bool stream_lost = false;
        auto raw_send = [&](const std::string& chunk, bool last = false) -> bool {
            if (!stream_lost && !send_sse(cfd, http11, chunk, last)) stream_lost = true;
            return !stream_lost;
        };

        auto stream_error = [&](std::string body) {
            if (is_resp) body.insert(1, items.sequence_field());
            pacer.emit_terminal("event: error\ndata: " + body + "\n\n", raw_send);
        };

        std::string plain_text_ref;
        bool in_think = thinking;
        std::string pending;
        std::string resp_acc_text; // text split into items once tool calls are safe to dispatch
        size_t chat_sent = 0;      // how much of it a Chat client has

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
                             "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" + json_escape(st.cfg.served_name) +
                             "\",\"content\":[],\"usage\":{\"input_tokens\":" + std::to_string(prompt_ids.size()) +
                             ",\"output_tokens\":0}}}\n\n" + (message_tools ? "" : block_start());
            raw_send(ev);
        } else if (is_resp) {
            items.event("created", "\"response\":{\"id\":\"" + rid + "\",\"object\":\"response\",\"created_at\":" +
                        std::to_string(created_at) + ",\"status\":\"in_progress\",\"model\":\"" +
                        json_escape(st.cfg.served_name) + "\",\"output\":[]" + options + "}");
            if (!response_tools) {
                plain_text_ref = "\"item_id\":\"msg_" + rid + "\",\"output_index\":0,\"content_index\":0";
                items.event("output_item.added", "\"output_index\":0,\"item\":{\"id\":\"msg_" + rid +
                            "\",\"type\":\"message\",\"status\":\"in_progress\",\"role\":\"assistant\",\"content\":[]}");
                items.event("content_part.added", plain_text_ref +
                            ",\"part\":{\"type\":\"output_text\",\"text\":\"\",\"annotations\":[]}");
            }
            if (!raw_send(items.events)) return;
            items.events.clear();
        }

        auto chat_delta = [&](const std::string& fields) {
            return pacer.emit("data: {\"id\":\"" + rid + "\",\"object\":\"chat.completion.chunk\",\"model\":\"" +
                              json_escape(st.cfg.served_name) + "\",\"choices\":[{\"index\":0,\"delta\":{" +
                              fields + "},\"finish_reason\":null}]}\n\n", raw_send);
        };
        if (is_chat && !chat_delta("\"role\":\"assistant\"")) return;

        auto emit_piece = [&](const std::string& piece, bool is_think_piece) -> bool {
            if (piece.empty()) return true;
            if (is_chat) {
                // Stream normal text immediately once it cannot be a call.
                // Never leak a partial call or execute one from reasoning.
                if (tools.active() && !is_think_piece) {
                    const auto text = tools.take_text(piece);
                    resp_acc_text += text;
                    // Text after a call waits for the end: a stop or length limit puts that call's text before it.
                    if (text.empty() || !tools.blocks.empty()) return out_ids.size() % 8 != 1 || !client_gone(cfd) || raw_send(":\n\n");
                    chat_sent = resp_acc_text.size();
                    return chat_delta("\"content\":\"" + json_escape(text) + "\"");
                }
                return chat_delta(std::string(is_think_piece ? "\"reasoning_content\":\"" : "\"content\":\"") +
                                  json_escape(piece) + "\"");
            } else if (is_comp) {
                std::string chunk = "data: {\"id\":\"" + rid + "\",\"object\":\"text_completion\",\"model\":\"" +
                                    json_escape(st.cfg.served_name) + "\",\"choices\":[{\"index\":0,\"text\":\"" +
                                    json_escape(piece) + "\",\"finish_reason\":null}]}\n\n";
                return pacer.emit(chunk, raw_send);
            } else if (message_tools) {
                if (is_think_piece) {
                    blocks.delta(piece, true);
                } else {
                    const auto text = tools.take_text(piece);
                    resp_acc_text += text;
                    if (text.empty() || !tools.blocks.empty())
                        return out_ids.size() % 8 != 1 || !client_gone(cfd) || raw_send(":\n\n");
                    blocks.delta(text, false);
                }
                const bool ok = pacer.emit(blocks.data, raw_send);
                blocks.data.clear();
                return ok;
            } else if (is_resp) {
                if (is_think_piece) { // Keep reasoning out of output_text deltas
                    saved_thinking += piece;
                    return true;
                }
                if (response_tools) {
                    const auto text = tools.take_text(piece);
                    resp_acc_text += text;
                    // No item can overtake a pending call. Wait for EOS to
                    // know if a stop or length limit suppresses those calls.
                    if (text.empty() || !tools.blocks.empty())
                        return out_ids.size() % 8 != 1 || !client_gone(cfd) || raw_send(":\n\n");
                    items.delta(text);
                } else {
                    resp_acc_text += piece;
                    items.event("output_text.delta", plain_text_ref + ",\"delta\":\"" + json_escape(piece) + "\"");
                }
                const bool ok = pacer.emit(items.events, raw_send);
                items.events.clear();
                return ok;
            } else {
                std::string chunk = "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":" + std::to_string(block) +
                                    ",\"delta\":" + (is_think_piece ? "{\"type\":\"thinking_delta\",\"thinking\":\"" : "{\"type\":\"text_delta\",\"text\":\"") +
                                    json_escape(piece) + "\"}}\n\n";
                return pacer.emit(chunk, raw_send);
            }
        };

        // Stop strings apply only to generated text.
        if (echo && !emit_piece(prompt_str, false)) return;

        auto flush_utf8 = [&](bool is_think_piece) -> bool {
            if (pending.empty()) return true;
            std::string finished = take_finished_utf8(pending);
            if (finished.empty()) return true;
            return emit_piece(finished, is_think_piece);
        };

        engine_ok = generate([&](int32_t tid) -> bool {
            if (stream_lost) return false;
            // Responses sends no reasoning deltas. On EOF, confirm with an SSE comment
            // so a client that closed only its writing side can still read the answer.
            if (is_resp && in_think && out_ids.size() % 8 == 1 && client_gone(cfd) &&
                !raw_send(":\n\n")) return false;
            if (tid == kEosTokId) return true;
            std::string piece = st.tok.decode_token(tid);

            if (in_think && piece == think_end_tag) {
                if (!pending.empty()) {
                    if (!emit_piece(pending, true)) return false;
                    pending.clear();
                }
                in_think = false;
                if (message_tools) {
                    blocks.close_text();
                    if (!blocks.data.empty() && !raw_send(blocks.data)) return false;
                    blocks.data.clear();
                } else if (is_anth) {
                    std::string ev = block_stop();
                    ++block;
                    ev += block_start();
                    if (!raw_send(ev)) return false;
                }
                return true;
            }

            if (in_think) {
                ++reasoning_tokens;
                pending += piece;
                return flush_utf8(true);
            }

            // Not in think: apply exact cross-boundary stop sequence filter
            std::string safe;
            const bool keep_going = stop_filter.feed(piece, safe);
            if (!safe.empty()) {
                pending += safe;
                if (!flush_utf8(false)) return false;
            }
            if (!keep_going) {
                if (!pending.empty()) {
                    emit_piece(pending, false);
                    pending.clear();
                }
                return false;
            }
            return true;
        });
        pf_guard.mark_done();
        if (stream_lost || cancelled) return; // Do not save a partial answer for the next turn.
        if (interrupted) {
            stream_error(kShutdown);
            return;
        }

        if (!stop_filter.triggered) {
            std::string tail;
            stop_filter.flush(tail);
            if (!tail.empty()) pending += tail;
        }
        if (!pending.empty()) {
            emit_piece(pending, in_think);
            pending.clear();
        }
        if (!engine_ok) {
            stream_error(kEngineError);
            return;
        }

        const bool stopped_by_seq = stop_filter.triggered;
        const bool cut = !stopped_by_seq && !out_ids.empty() && out_ids.back() != kEosTokId;

        if (is_chat && tools.active()) {
            finish_tools(resp_acc_text, cut || stopped_by_seq);
            const auto rest = resp_acc_text.substr(chat_sent);
            if (!rest.empty() && !chat_delta("\"content\":\"" + json_escape(rest) + "\"")) return;
            for (size_t i = 0; i < calls.size(); ++i)
                if (!chat_delta("\"tool_calls\":[" + call_json(i) + "]")) return;
        }

        if (is_anth) {
            if (message_tools) {
                if (in_think) blocks.close_text();
                finish_blocks(resp_acc_text, cut, stopped_by_seq);
            }
            const std::string stop_reason = !calls.empty() ? "tool_use" :
                                            stopped_by_seq ? "stop_sequence" : (cut ? "max_tokens" : "end_turn");
            const std::string stop_seq_json = stopped_by_seq ? ("\"" + json_escape(stop_filter.matched) + "\"") : "null";
            std::string end_ev = (message_tools ? blocks.data : block_stop()) +
                                 "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"" +
                                 stop_reason + "\",\"stop_sequence\":" + stop_seq_json + "},\"usage\":{\"input_tokens\":" +
                                 std::to_string(prompt_ids.size()) + ",\"output_tokens\":" + std::to_string(out_ids.size()) + "}}\n\n"
                                 "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
            pacer.emit_terminal(end_ev, raw_send);
        } else if (response_tools) {
            const auto json = tool_response(resp_acc_text, cut, stopped_by_seq);
            items.event(cut ? "incomplete" : "completed", "\"response\":" + json);
            pacer.emit_terminal(items.events, raw_send);
        } else if (is_resp) {
            const std::string resp_json = build_responses_json(
                rid, created_at, st.cfg.served_name, resp_instructions, prev_resp_id,
                resp_acc_text, cut, tm, nullptr, options);
            if (resp_store) {
                resp_clean_msgs.push_back(ChatMessage{"assistant", resp_acc_text, saved_thinking, "", ""});
                st.response_store.put(StoredResponse{
                    rid, resp_json, std::move(resp_clean_msgs), resp_instructions, created_at, 0, std::move(resp_images)});
            }
            const std::string part = "{\"type\":\"output_text\",\"text\":\"" + json_escape(resp_acc_text) + "\",\"annotations\":[]}";
            items.event("output_text.done", plain_text_ref + ",\"text\":\"" + json_escape(resp_acc_text) + "\"");
            items.event("content_part.done", plain_text_ref + ",\"part\":" + part);
            items.event("output_item.done", "\"output_index\":0,\"item\":{\"id\":\"msg_" + rid +
                        "\",\"type\":\"message\",\"status\":\"" + (cut ? "incomplete" : "completed") +
                        "\",\"role\":\"assistant\",\"content\":[" + part + "]}");
            items.event(cut ? "incomplete" : "completed", "\"response\":" + resp_json);
            pacer.emit_terminal(items.events, raw_send);
        } else {
            const std::string finish = stopped_by_seq ? "stop" : (cut ? "length" : "stop");
            std::string done = "data: {\"id\":\"" + rid + "\",";
            if (is_chat) done += "\"object\":\"chat.completion.chunk\",\"model\":\"" + json_escape(st.cfg.served_name) + "\",";
            done += std::string("\"choices\":[{\"index\":0,") + (is_comp ? "\"text\":\"\"" : "\"delta\":{}") +
                               ",\"finish_reason\":\"" + (calls.empty() ? finish : "tool_calls") + "\"}]";
            std::string options;
            if (is_comp || !extract_json_raw(body, "stream_options", options) || extract_json_bool(options, "include_usage", true)) {
                done += "," + completion_usage(tm);
            }
            done += "}\n\ndata: [DONE]\n\n";
            pacer.emit_terminal(done, raw_send);
        }
    } else {
        // Use the same token boundary as streaming. Searching the decoded
        // reply for a tag would split quoted text, even with thinking off.
        ParsedOutput parsed;
        bool in_think = thinking;
        engine_ok = generate([&](int32_t tid) -> bool {
            if (client_gone(cfd)) { cancelled = true; return false; }
            if (tid == kEosTokId) return true;
            const auto piece = st.tok.decode_token(tid);
            if (!in_think) return stop_filter.feed(piece, parsed.content);
            if (piece == think_end_tag) {
                in_think = false;
            } else {
                ++reasoning_tokens;
                parsed.reasoning += piece;
            }
            return true;
        });
        stop_filter.flush(parsed.content);
        pf_guard.mark_done();
        if (cancelled) return;
        if (interrupted) {
            send_http(cfd, 503, "application/json", kShutdown);
            return;
        }
        if (!engine_ok) {
            send_http(cfd, 500, "application/json", kEngineError);
            return;
        }

        const bool stopped_by_seq = stop_filter.triggered;
        const bool cut = !stopped_by_seq && !out_ids.empty() && out_ids.back() != kEosTokId;
        std::string finish = cut ? "length" : "stop";

        if (is_comp) {
            if (echo) parsed.content.insert(0, prompt_str);
            std::string resp = "{\"id\":\"" + rid + "\",\"object\":\"text_completion\",\"model\":\"" +
                               json_escape(st.cfg.served_name) + "\",\"choices\":[{\"index\":0,\"text\":\"" +
                               json_escape(parsed.content) + "\",\"finish_reason\":\"" + finish + "\"}]," + completion_usage(tm) + "}";
            send_http(cfd, 200, "application/json", resp);
        } else if (is_anth) {
            if (thinking) blocks.text(parsed.reasoning, true);
            if (message_tools) {
                auto text = tools.take_text(parsed.content);
                finish_blocks(text, cut, stopped_by_seq);
            } else if (!parsed.content.empty() || blocks.index == 0) {
                blocks.append("{\"type\":\"text\",\"text\":\"" + json_escape(parsed.content) + "\"}");
            }
            const std::string stop_reason = !calls.empty() ? "tool_use" :
                                            stopped_by_seq ? "stop_sequence" : (cut ? "max_tokens" : "end_turn");
            const std::string stop_seq_json = stopped_by_seq ? ("\"" + json_escape(stop_filter.matched) + "\"") : "null";
            std::string resp = "{\"id\":\"" + rid + "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" +
                               json_escape(st.cfg.served_name) + "\",\"content\":[" + blocks.data +
                               "],\"stop_reason\":\"" + stop_reason +
                               "\",\"stop_sequence\":" + stop_seq_json + "," + message_usage(tm) + "}";
            send_http(cfd, 200, "application/json", resp);
        } else if (response_tools) {
            auto text = tools.take_text(parsed.content);
            saved_thinking = parsed.reasoning;
            send_http(cfd, 200, "application/json", tool_response(text, cut, stopped_by_seq));
        } else if (is_resp) {
            const std::string resp_json = build_responses_json(
                rid, created_at, st.cfg.served_name, resp_instructions, prev_resp_id,
                parsed.content, cut, tm, nullptr, options);
            if (resp_store) {
                resp_clean_msgs.push_back(ChatMessage{"assistant", parsed.content, parsed.reasoning, "", ""});
                st.response_store.put(StoredResponse{
                    rid, resp_json, std::move(resp_clean_msgs), resp_instructions, created_at, 0, std::move(resp_images)});
            }
            send_http(cfd, 200, "application/json", resp_json);
        } else {
            if (tools.active()) {
                parsed.content = tools.take_text(parsed.content);
                finish_tools(parsed.content, cut || stopped_by_seq);
            }
            std::string fields = !calls.empty() && parsed.content.empty()
                ? "\"content\":null" : "\"content\":\"" + json_escape(parsed.content) + "\"";
            if (!calls.empty()) {
                finish = "tool_calls";
                fields += ",\"tool_calls\":[";
                for (size_t i = 0; i < calls.size(); ++i) fields += (i ? "," : "") + call_json(i);
                fields += "]";
            }
            std::string resp = "{\"id\":\"" + rid + "\",\"object\":\"chat.completion\",\"model\":\"" +
                               json_escape(st.cfg.served_name) + "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\"," +
                               fields + ",\"reasoning_content\":\"" + json_escape(parsed.reasoning) + "\"},\"finish_reason\":\"" + finish + "\"}]," + completion_usage(tm) + "}";
            send_http(cfd, 200, "application/json", resp);
        }
    }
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

    if (::bind(lfd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0 || ::listen(lfd, 64) != 0) {
        std::perror("bind/listen");
        ::close(lfd);
        return 1;
    }

    ServerState state(engine, tok, cfg);
    if (engine.max_batch() >= 2) {
        state.scheduler = std::make_unique<ContinuousBatchScheduler>(engine);
    }
    if (const char* env_pace = std::getenv("HY41_SSE_PACE_MS")) {
        int v = std::atoi(env_pace);
        state.sse_pace_ms = (v > 0) ? v : 0;
    }

    std::fprintf(stderr, "[hy41_serve] Listening on http://%s:%d (model=%s, TP=%d, DFly2.1=%s, Vision=%s, batch=%d ctx=%d, pace=%dms)\n",
                 cfg.host.c_str(), cfg.port, cfg.served_name.c_str(),
                 engine.world_size(), engine.has_dfly2() ? "ON" : "OFF",
                 engine.has_vision() ? "ON" : "OFF",
                 engine.max_batch(), engine.batch_slot_ctx(), state.sse_pace_ms);

    while (!g_stop.load()) {
        struct timeval tv{1, 0};
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(lfd, &rfds);
        if (::select(lfd + 1, &rfds, nullptr, nullptr, &tv) <= 0) continue;

        int cfd = ::accept(lfd, nullptr, nullptr);
        if (cfd < 0) continue;
        ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        // A client that stops reading its stream would otherwise keep the engine from everyone else.
        const struct timeval io_timeout{kClientTimeoutSec, 0};
        ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &io_timeout, sizeof(io_timeout));
        ::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &io_timeout, sizeof(io_timeout));

        state.active_conns.fetch_add(1, std::memory_order_relaxed);
        std::thread([cfd, &state]() { handle_client(cfd, state); }).detach();
    }

    ::close(lfd);
    if (state.scheduler) {
        state.scheduler->stop();
    } else {
        // A request that is reading a long prompt only notices the stop at its next token. The engine must outlive it.
        // If that takes over 2 s, the reply may be stuck in send() to a client that stopped reading: end that connection.
        for (int w = 0; !state.eng_mu.try_lock(); ++w) {
            const int fd = w >= 200 ? state.eng_fd.load() : -1;
            if (fd >= 0) {
                // A slow prefill still needs its socket to report the interruption.
                pollfd p{fd, POLLOUT, 0};
                if (::poll(&p, 1, 0) == 0) ::shutdown(fd, SHUT_RDWR);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        state.eng_mu.unlock();
    }
    for (int w = 0; w < 200 && state.active_conns.load(std::memory_order_relaxed) > 0; ++w) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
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
    ecfg.chat_cache_mb = -1;
    ecfg.max_batch = -1;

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
        else if (a == "--max-batch" && i + 1 < argc)   ecfg.max_batch = std::atoi(argv[++i]);
        else if (a == "--batch-ctx" && i + 1 < argc)   ecfg.batch_slot_ctx = std::atoi(argv[++i]);
        else if (a == "--chat-cache-mb" && i + 1 < argc) ecfg.chat_cache_mb = std::atoi(argv[++i]);
        else if (a == "--draft-k" && i + 1 < argc)     ecfg.dfly_draft_k = std::atoi(argv[++i]);
        else if (a == "--conf-stop" && i + 1 < argc)   ecfg.dfly_conf_stop = std::strtof(argv[++i], nullptr);
        else if (a == "--no-dfly2")                    ecfg.enable_dfly2 = false;
        else if (a == "--no-engram")                   ecfg.enable_engram = false;
        else if (a == "--no-vision")                   ecfg.enable_vision = false;
        else if (a == "--no-fuse012")                  ecfg.dfly_fuse012 = false;
        else if (a == "--host" && i + 1 < argc)        scfg.host = argv[++i];
        else if (a == "--port" && i + 1 < argc)        scfg.port = std::atoi(argv[++i]);
        else if (a == "--model-name" && i + 1 < argc)  scfg.served_name = argv[++i];
        else if (a == "--tokenizer" && i + 1 < argc)   scfg.tokenizer_path = argv[++i];
    }
    if (ecfg.pack_dir.empty()) {
        std::fprintf(stderr, "Usage: %s --pack <dir> --tp <1|2|4> [--peers r0,r1,...] [--port 8000] [--max-batch N]\n", argv[0]);
        return 1;
    }
    if (ecfg.chat_cache_mb < 0) ecfg.chat_cache_mb = (ecfg.world_size <= 2) ? 4096 : 0; // ~8 chats of 32K tokens on 1x & 2x DGX Spark (TP=2 full SWA scatter!)
    if (ecfg.max_batch < 0)     ecfg.max_batch     = (ecfg.world_size >= 2) ? 16 : 8;   // Wave H4 auto-clamped continuous batching!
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
