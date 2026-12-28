// CPU only. Build with c++ -std=c++17 tests/test_json_schema_typed_enum.cpp
#include "../engines/glm54/include/glm54_json_fsm.h"
#include "../engines/hy41/include/hy41_json_fsm.h"
#include "../engines/ling33/include/ling33_json_fsm.h"
#include "../engines/muse/include/muse_json_fsm.h"
#include <chrono>
#include <cstdio>

int main() {
    int failures = 0;
    auto check = [&](const std::string& field, const std::string& answer, bool expected) {
        std::string schema = R"({"type":"object","properties":{"x":)" + field + R"(},"additionalProperties":false})";
        auto result = [&](const char* engine, bool accepted) {
            if (accepted != expected) {
                std::fprintf(stderr, "%s %s %s for %s\n", engine, accepted ? "accepted" : "blocked",
                             answer.c_str(), field.c_str());
                ++failures;
            }
        };

        ling33::json_fsm::CompiledSchema ling;
        hy41::json_fsm::CompiledSchema hy;
        auto muse_schema = std::make_shared<muse::json_fsm::CompiledSchema>();
        auto glm = glm54::json_fsm::CompiledSchema::compile(schema);
        if (!ling.compile(schema, ling) || !hy.compile(schema, hy) || !glm ||
            !muse_schema->compile_from_string(schema, *muse_schema)) {
            std::fprintf(stderr, "Failed to compile %s\n", schema.c_str());
            ++failures;
            return;
        }
        auto l = ling33::json_fsm::FsmState::initial(ling);
        auto h = hy41::json_fsm::FsmState::initial(hy);
        muse::json_fsm::JsonSchemaFsm m(muse_schema);
        result("ling33", l.advance_bytes(ling, answer.data(), answer.size()) && l.is_accepting(ling));
        result("hy41", h.advance_bytes(hy, answer.data(), answer.size()) && h.is_accepting(hy));
        result("glm54", glm54::json_fsm::JsonFsmSession::validate_json(*glm, answer));
        result("muse", m.feed_string(answer) && m.is_accepting());
    };

    const std::string counts = R"({"type":"integer","enum":["a",1,1.5,2.0,true]})";
    check(counts, R"({"x":1})", true);
    check(counts, R"({"x":2.0})", true);
    check(counts, R"({"x":"a"})", false);
    check(counts, R"({"x":1.5})", false);
    check(counts, R"({"x":true})", false);
    check(counts, R"({"x":3})", false);

    const std::string label = R"({"type":["string","null"],"enum":[null,"red",1]})";
    check(label, R"({"x":null})", true);
    check(label, R"({"x":"red"})", true);
    check(label, R"({"x":1})", false);
    check(R"({"type":"number","enum":[1,1.5]})", R"({"x":1})", true);
    check(R"({"enum":["a",1]})", R"({"x":"a"})", true);
    // If no choice has the declared type, the list still decides.
    check(R"({"type":"integer","enum":["1","2"]})", R"({"x":"1"})", true);
    check(R"({"type":"integer","enum":["1","2"]})", R"({"x":1})", false);

    // Long lists of types and choices must not multiply.
    std::string types, choices;
    for (int i = 0; i < 50000; ++i) {
        types += "\"null\",";
        choices += std::to_string(i) + ",";
    }
    const auto start = std::chrono::steady_clock::now();
    check(R"({"type":[)" + types + R"("integer"],"enum":[)" + choices + "50000]}", R"({"x":49999})", true);
    if (std::chrono::steady_clock::now() - start > std::chrono::seconds(10)) {
        std::fprintf(stderr, "Long lists of types and choices take too long\n");
        ++failures;
    }
    return failures != 0;
}
