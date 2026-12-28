// CPU only. Build with c++ -std=c++17 tests/test_json_schema_property_limit.cpp
#include "../engines/glm54/include/glm54_json_fsm.h"
#include "../engines/hy41/include/hy41_json_fsm.h"
#include "../engines/ling33/include/ling33_json_fsm.h"
#include "../engines/muse/include/muse_json_fsm.h"
#include <cassert>
#include <cstdio>
#include <unistd.h>

using std::string;

// Exercise the same byte decoders used to mask tokens, including the closing brace.
template<class State, class Schema>
bool accepts(const Schema& schema, const string& text) {
    auto state = State::initial(schema);
    return state.advance_bytes(schema, text.data(), text.size()) && state.is_accepting(schema);
}

static int failures = 0;

static void check(const string& schema, const std::vector<string>& good,
                  const std::vector<string>& bad, bool overflow = false) {
    auto run = [&](const char* engine, auto compile, auto validate) {
        // A request can have several over-limit objects, but only one fixed warning.
        FILE* log = std::tmpfile();
        int saved = dup(STDERR_FILENO);
        assert(log && saved >= 0);
        dup2(fileno(log), STDERR_FILENO);
        string err;
        bool ok = compile(err);
        std::fflush(stderr);
        dup2(saved, STDERR_FILENO);
        close(saved);
        std::rewind(log);
        char buf[512];
        string warning(buf, std::fread(buf, 1, sizeof(buf), log));
        std::fclose(log);
        if (!ok || warning != (overflow ? "[warning] JSON object has more than 64 required fields. Only 64 are checked.\n" : "")) {
            std::fprintf(stderr, "%s: compile=%d, error='%s', warning='%s'\n", engine, ok, err.c_str(), warning.c_str());
            ++failures;
        }
        if (!ok) return;
        for (bool expected : {true, false}) {
            for (const auto& text : expected ? good : bad) {
                if (validate(text) != expected) {
                    std::fprintf(stderr, "%s: unexpectedly %s %.90s\n", engine, expected ? "rejected" : "accepted", text.c_str());
                    ++failures;
                }
            }
        }
    };
    ling33::json_fsm::CompiledSchema ling;
    run("ling33", [&](string& err) { return ling.compile(schema, ling, &err); },
        [&](const string& s) { return accepts<ling33::json_fsm::FsmState>(ling, s); });
    hy41::json_fsm::CompiledSchema hy;
    run("hy41", [&](string& err) { return hy.compile(schema, hy, &err); },
        [&](const string& s) { return accepts<hy41::json_fsm::FsmState>(hy, s); });
    std::shared_ptr<glm54::json_fsm::CompiledSchema> glm;
    run("glm54", [&](string& err) { return (glm = glm54::json_fsm::CompiledSchema::compile(schema, &err)) != nullptr; },
        [&](const string& s) { return glm54::json_fsm::JsonFsmSession::validate_json(*glm, s); });
    auto muse_schema = std::make_shared<muse::json_fsm::CompiledSchema>();
    run("muse", [&](string& err) { return muse_schema->compile_from_string(schema, *muse_schema, &err); },
        [&](const string& s) {
            muse::json_fsm::JsonSchemaFsm fsm(muse_schema);
            return fsm.feed_string(s) && fsm.is_accepting();
        });
}

static string key(int i) {
    char name[16];
    std::snprintf(name, sizeof(name), "\"col%03d\"", i);
    return name;
}

static string row(int count, const string& required, const string& extra = "true") {
    string schema = R"({"type":"object","properties":{)";
    for (int i = 0; i < count; ++i) {
        if (i) schema += ",";
        schema += key(i) + (i == 0 ? R"(:{"type":"string"})" : R"(:{"type":"integer"})");
    }
    return schema + R"(},"required":[)" + required + R"(],"additionalProperties":)" + extra + "}";
}

int main() {
    for (int count : {64, 65, 200}) {
        string last = key(count - 1);
        for (string extra : {"true", "false"}) {
            check(row(count, last, extra),
                  {"{" + last + R"(:1,"col000":"x"})", R"({"col000":"x",)" + last + ":1}"},
                  {"{}", R"({"col000":"x"})", "{" + last + ":false}", R"({"col000":1,)" + last + ":1}"});
        }
    }
    check(row(200, R"("total")"), {R"({"total":7})"}, {R"({"col001":7})"});
    check(row(64, key(63), "false"), {R"({"col063":1})"}, {R"({"extra":1,"col063":1})"});
    // A late optional field still uses its declared type, or the fallback type in Muse.
    check(row(200, key(1), R"({"type":"integer"})"),
          {R"({"col199":2,"col001":1})"}, {R"({"col199":false,"col001":1})"});

    string required, values;
    for (int i = 136; i < 200; ++i) {
        if (!required.empty()) required += ",";
        required += key(i);
        values = key(i) + ":1" + (values.empty() ? "" : "," + values);
    }
    // After all 64 are seen a declared optional field can still follow.
    for (string extra : {"true", "false"}) {
        check(row(200, required, extra),
              {"{" + values + "}", "{" + values + R"(,"col000":"x"})"},
              {"{" + values.substr(values.find(',') + 1) + "}"});
    }
    check(row(200, required + "," + key(199)), {"{" + values + "}"}, {"{}"}); // No extra bit or warning.
    check(row(200, "", "false"), {"{}", R"({"col199":1})"}, {R"({"col000":1})"});

    string wide = row(200, key(135) + "," + required);
    string nested = R"({"type":"object","properties":{"row":)" + wide + R"(,"other":)" + wide + R"(},"required":["row"]})";
    for (int request = 0; request < 2; ++request) {
        check(nested, {R"({"row":{"col135":1,)" + values + "}}"},
              {R"({"row":{}})", R"({"row":{)" + values + "}}"}, true);
    }
    // Muse used to skip subschemas after the first 64, even unsupported ones.
    auto schema = row(65, key(64));
    schema.replace(schema.rfind("integer"), 7, "unsupported");
    muse::json_fsm::CompiledSchema muse_schema;
    if (!muse_schema.compile_from_string(schema, muse_schema)) ++failures;
    // The pre-existing error for a forbidden required key still applies.
    if (muse_schema.compile_from_string(row(64, R"("total")", "false"), muse_schema)) ++failures;
    // A name listed twice in properties still needs just one value in GLM.
    auto glm = glm54::json_fsm::CompiledSchema::compile(
        R"({"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"integer"},"a":{"type":"integer"}},"required":["a"]})");
    for (const char* text : {R"({"a":1})", R"({"b":2})"}) {
        if (!glm || glm54::json_fsm::JsonFsmSession::validate_json(*glm, text) != (text[2] == 'a')) ++failures;
    }
    return failures != 0;
}
