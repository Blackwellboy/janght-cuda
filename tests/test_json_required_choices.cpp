// CPU only. Build with c++ -std=c++17 tests/test_json_required_choices.cpp
#include "../engines/hy41/include/hy41_json_fsm.h"
#include "../engines/ling33/include/ling33_json_fsm.h"
#include "../engines/muse/include/muse_json_fsm.h"
#include <cstdio>

int main() {
    int failures = 0;
    auto check = [&](const std::string& schema, const std::string& answer, bool want) {
        auto result = [&](const char* engine, bool accepted) {
            if (accepted == want) return;
            std::fprintf(stderr, "%s unexpectedly %s %s\n", engine,
                         accepted ? "allowed" : "blocked", answer.c_str());
            ++failures;
        };
        hy41::json_fsm::CompiledSchema h;
        ling33::json_fsm::CompiledSchema l;
        auto m = std::make_shared<muse::json_fsm::CompiledSchema>();
        if (!h.compile(schema, h) || !l.compile(schema, l) || !m->compile_from_string(schema, *m)) {
            std::fprintf(stderr, "Compilation failed for %s\n", schema.c_str());
            ++failures;
            return;
        }
        auto hs = hy41::json_fsm::FsmState::initial(h);
        auto ls = ling33::json_fsm::FsmState::initial(l);
        muse::json_fsm::JsonSchemaFsm ms(m);
        result("hy41", hs.advance_bytes(h, answer.data(), answer.size()) && hs.is_accepting(h));
        result("ling33", ls.advance_bytes(l, answer.data(), answer.size()) && ls.is_accepting(l));
        result("muse", ms.feed_string(answer) && ms.is_accepting());
    };

    const std::string row = R"({
        "type":"object",
        "properties":{"code":{"type":"integer"},"names":{"type":"array","items":{"type":"string"},
                      "minItems":1,"maxItems":2},"status":{"enum":["ok","retry"]}},
        "additionalProperties":false,"required":["status"],
        "anyOf":[{"required":["code"]},{"required":["names"]}]
    })";
    check(row, R"({"code":5,"status":"ok"})", true);
    check(row, R"({"status":"retry","names":["first","second"]})", true);
    check(row, R"({"names":["first"],"code":0,"status":"ok"})", true);
    check(row, R"({"status":"ok"})", false);
    check(row, R"({"code":5})", false);
    check(row, R"({"code":"five","status":"ok"})", false);
    check(row, R"({"code":5,"status":"done"})", false);
    check(row, R"({"code":5,"status":"ok","extra":1})", false);
    check(row, R"({"status":"ok","names":[]})", false);
    const auto list = R"({"type":"array","items":)" + row + "}";
    check(list, R"([{"code":1,"status":"ok"},{"names":["a"],"status":"retry"}])", true);
    check(list, R"([{"code":1,"status":"ok"},{"status":"retry"}])", false);
    const std::string point = R"({"type":"object","properties":{"x":{"type":"number"},"y":{"type":"number"},
        "label":{"type":"string"}},"anyOf":[{"required":["x","y"]},{"required":["label"]}]})";
    check(point, R"({})", false);
    check(point, R"({"x":5})", false);
    check(point, R"({"x":5,"y":3.5,"extra":true})", true);
    check(point, R"({"label":"A"})", true);
    // A previously ignored field with an unknown type must not turn a request into an error.
    check(R"({"type":"object","properties":{"x":{"type":"custom"}},"anyOf":[{"required":["x"]}]})",
          R"({"x":1})", true);
    return failures != 0;
}
