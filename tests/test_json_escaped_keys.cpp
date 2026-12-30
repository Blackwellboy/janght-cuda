// CPU only. Build with c++ -std=c++17 tests/test_json_escaped_keys.cpp
#include "../engines/glm54/include/glm54_json_fsm.h"
#include "../engines/hy41/include/hy41_json_fsm.h"
#include "../engines/ling33/include/ling33_json_fsm.h"
#include "../engines/muse/include/muse_json_fsm.h"
#include <cstdio>

int main() {
    int failures = 0;
    auto run = [&](const std::string& extra, bool required) {
        // Escapes add trie nodes. A long spelling must keep its field index.
        const std::string prefix(5500, 'z');
        std::string schema = R"({"type":"object","properties":{
            "café":{"type":"integer"},"cafe":{"type":"string"},
            ")" + prefix + R"(x":{"type":"integer"},
            "a/b🧩":{"type":"boolean"},"a\nb":{"type":"null"}},
            "additionalProperties":)" + extra;
        schema += required ? R"(,"required":["caf\u00e9"]})" : "}";
        ling33::json_fsm::CompiledSchema ling;
        hy41::json_fsm::CompiledSchema hy;
        auto muse = std::make_shared<muse::json_fsm::CompiledSchema>();
        auto glm = glm54::json_fsm::CompiledSchema::compile(schema);
        if (!ling.compile(schema, ling) || !hy.compile(schema, hy) || !glm ||
            !muse->compile_from_string(schema, *muse)) {
            std::fprintf(stderr, "Cannot compile %s\n", schema.c_str());
            ++failures;
            return;
        }

        auto check = [&](const std::string& answer, bool want, bool prefix = false) {
            auto result = [&](const char* engine, bool got) {
                if (got == want) return;
                std::fprintf(stderr, "%s additional=%s %s %s\n", engine, extra.c_str(),
                             got ? "accepted" : "blocked", answer.c_str());
                ++failures;
            };
            auto l = ling33::json_fsm::FsmState::initial(ling);
            auto h = hy41::json_fsm::FsmState::initial(hy);
            auto g = glm54::json_fsm::FsmState::initial(*glm);
            muse::json_fsm::JsonSchemaFsm m(muse);
            result("ling33", l.advance_bytes(ling, answer.data(), answer.size()) && (prefix || l.is_accepting(ling)));
            result("hy41", h.advance_bytes(hy, answer.data(), answer.size()) && (prefix || h.is_accepting(hy)));
            g = g.advance_bytes(*glm, answer.data(), answer.size());
            result("glm54", !g.is_dead() && (prefix || g.is_accepting(*glm)));
            result("muse", m.feed_string(answer) && (prefix || m.is_accepting()));
        };
        // Closed objects keep the plain spelling, so the model can't add needless escapes.
        const bool open = extra != "false";
        for (std::string name : {"café", R"(caf\u00e9)", R"(\u0063af\u00E9)"}) {
            check("{\"" + name + "\":7}", open || name == "café");
            check("{\"" + name + "\":\"7\"}", false);
        }
        if (required) {
            check(R"({"cafe":"tea"})", false);
            check(R"({"cafe":"tea","caf\u00e9":4})", open);
            check(R"({"cafe":"tea","café":4})", true);
            return;
        }
        check("{\"" + prefix + R"(\u0078":7})", open);
        check("{\"" + prefix + R"(x":7})", true);
        check(R"({"cafe":"tea","a/b🧩":true,"a\nb":null})", true);
        check("{\"" + prefix + R"(\u0078":"7"})", false);
        check(R"({"caf\u0065":"tea","a\/b\uD83e\uDDE9":true,"a\u000Ab":null})", open);
        check(R"({"a\/b\uD83E\uDDE9":0})", false);
        check(R"({"other":"ok"})", open);
        check(R"({"other":1})", extra == "true");
        check(R"({"caf\u00g9":7})", false);
        // A token can stop halfway through an escape. Keep only possible continuations.
        check(R"({"caf\u00)", open, true);
        check(R"({"caf\)", open, true);
        check(R"({"caf\u00f)", open, true);
    };
    for (const char* extra : {"true", "false", R"({"type":"string"})"}) {
        run(extra, false);
        run(extra, true);
    }
    return failures != 0;
}
