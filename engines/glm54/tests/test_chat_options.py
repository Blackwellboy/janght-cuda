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
        }
        CHECK(has(post(chat, start + R"("messages":[{"role":"user","content":""}]})"), "200 OK"), "empty text");
        CHECK(has(post("/v1/completions", start + R"("prompt":"hello"})"), "200 OK"), "plain completion");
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
