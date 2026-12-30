"""Run the server with the same socket and fake engine as the request field tests."""
import os
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent


def test_chat_options():
    server = (HERE / "test_serve_request_fields.cpp").read_text().split("int main() {")[0]
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "options.cpp"
        src.write_text(server + r'''
int main() {
    load_tokenizer();
    const std::string chat = "/v1/chat/completions";
    const std::string msg = R"("messages":[{"role":"user","content":"go"}]})";
    const std::string tools = R"("tools":[{"type":"function","function":{"name":"read","parameters":{"type":"object"}}}],)";
    for (bool stream : {false, true}) {
        std::string start = stream ? R"({"stream":true,)" : "{";
        reply("ok");
        for (const char* limits : {R"("max_completion_tokens":7,"max_tokens":2,)",
                                   R"("max_tokens":2,"max_completion_tokens":7,)",
                                   R"("max_tokens":7,"max_completion_tokens":null,)",
                                   R"("max_tokens":7,)", R"("max_completion_tokens":7,)"}) {
            auto r = post(chat, start + limits + msg);
            CHECK(has(r, "200 OK") && g_sp.max_tokens == 7, "wrong limit for %s: %d", limits, g_sp.max_tokens);
        }
        for (auto bad : {R"("messages":[]})", R"("messages":null})", R"("model":"m"})"}) {
            g_prompt.clear();
            auto r = post(chat, start + bad);
            CHECK(has(r, "400 Bad Request") && has(r, "messages") && g_prompt.empty(), "empty chat reached generation");
            for (const char* system : {"", R"("system":"Keep it short",)"}) {
                g_prompt.clear();
                const auto body = start + system + R"("max_tokens":32,)" + bad;
                r = post("/v1/messages", body);
                CHECK(has(r, "400 Bad Request") && has(r, "invalid_request_error") && has(r, "messages") &&
                      g_prompt.empty(), "expected a Messages error for %s", body.c_str());
            }
        }
        CHECK(has(post("/v1/messages", start + R"("system":"Keep it short","max_tokens":32,)" + msg), "200 OK"),
              "valid Messages request with a system prompt");
        CHECK(has(post(chat, start + R"("messages":[{"role":"user","content":""}]})"), "200 OK"), "empty text");
        CHECK(has(post("/v1/completions", start + R"("prompt":"hello"})"), "200 OK"), "plain completion");
        const std::string text = "/v1/completions";
        for (auto fields : {"", R"("max_tokens":null,)", R"("max_completion_tokens":null,)", R"("max_tokens":2048,)"}) {
            g_sp.max_tokens = 0;
            post(text, start + fields + R"("prompt":"hello"})");
            CHECK(g_sp.max_tokens == 2048, "text default changed for %s", fields);
            g_sp.max_tokens = 0;
            post(chat, start + fields + msg);
            CHECK(g_sp.max_tokens == 2048, "chat default changed for %s", fields);
        }
        for (auto fields : {R"("max_tokens":0,)", R"("max_completion_tokens":0,"max_tokens":7,)",
                            R"("max_completion_tokens":null,"max_tokens":0,)", R"("max_tokens":-1,)"}) {
            g_prompt.clear();
            auto r = post(chat, start + fields + msg);
            CHECK(has(r, "400 Bad Request") && has(r, "max_tokens") && g_prompt.empty(), "accepted %s in chat", fields);
        }
        CHECK(has(post(text, start + R"("prompt":"hello","max_tokens":-1})"), "400 Bad Request"), "negative text limit");
        for (auto echo : {"", R"("echo":null,)", R"("echo":false,)", R"("echo":true,)"}) {
            g_prompt.clear();
            auto r = post(text, start + echo + R"("prompt":"Say \"ok\"","max_tokens":0})");
            CHECK(has(r, "200 OK") && g_prompt.empty(), "zero limit reached engine");
            CHECK(joined(r, "text") == (has(echo, "true") ? "Say \"ok\"" : "") && has(r, R"("finish_reason":"length")"),
                  "wrong text for %s", echo);
            CHECK(has(r, R"("prompt_tokens":8,"completion_tokens":0,"total_tokens":8)") &&
                  has(r, "data: [DONE]\n\n") == stream, "wrong counts or stream ending");
        }
        for (auto echo : {"", R"("echo":false,)", R"("echo":true,)"}) {
            auto r = post(text, start + echo + R"("prompt":"Say \"ok\" ","stop":"k"})");
            CHECK(joined(r, "text") == (has(echo, "true") ? "Say \"ok\" o" : "o"),
                  "wrong echo during generation: %s", r.c_str());
            CHECK(has(r, R"("finish_reason":"stop")") && has(r, "data: [DONE]") == stream, "wrong finish");
            if (!stream) CHECK(has(r, R"("prompt_tokens":9,"completion_tokens":2,"total_tokens":11)"), "wrong counts");
        }
        auto one = post(text, start + R"("prompt":"hello","max_tokens":0,"max_completion_tokens":1})");
        CHECK(joined(one, "text") == "o" && g_sp.max_tokens == 1, "one token after zero");
        const std::string must = "You MUST call at least one tool";
        const std::string required = R"("tool_choice":"required",)";
        for (auto extra : {tools + required, required + tools}) {
            auto r = post(chat, start + extra + msg);
            CHECK(has(r, "200 OK") && has(tok.decode(g_prompt), must), "required omitted");
        }
        CHECK(has(post(chat, start + required + msg), "400 Bad Request"), "required without any tool");
        post(chat, start + tools + R"("tool_choice":"auto",)" + msg);
        CHECK(has(tok.decode(g_prompt), "You may call") && !has(tok.decode(g_prompt), must), "auto changed");
        auto r = post("/v1/responses", start + required + R"("tools":[{"type":"function","name":"read"}],"input":"go"})");
        CHECK(has(r, "200 OK") && has(tok.decode(g_prompt), must), "responses required omitted");
    }
    return fails != 0;
}
''')
        exe = Path(tmp) / "options"
        subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-pthread", "-I", HERE,
                        "-I", HERE.parent / "include", src, "-o", exe], check=True)
        subprocess.run([exe], check=True, timeout=20)


if __name__ == "__main__":
    test_chat_options()
