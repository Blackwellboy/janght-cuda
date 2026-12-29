// CPU only. Build with c++ -std=c++17 tests/test_json_schema_property_limit.cpp
#include "../engines/hy41/include/hy41_json_fsm.h"
#include "../engines/ling33/include/ling33_json_fsm.h"
#include <cstdio>

using std::string;

// Exercise the same byte decoders used to mask tokens, including the closing brace.
template<class State, class Schema>
bool accepts(const Schema& schema, const string& text) {
    auto state = State::initial(schema);
    return state.advance_bytes(schema, text.data(), text.size()) && state.is_accepting(schema);
}

static int failures = 0;

static void check(const string& schema, const std::vector<string>& good,
                  const std::vector<string>& bad) {
    auto run = [&](const char* engine, auto compile, auto validate) {
        string err;
        const bool ok = compile(err);
        if (!ok) {
            std::fprintf(stderr, "%s: %s\n", engine, err.c_str());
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
    // A late optional field still uses its declared type.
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
    check(row(200, required + "," + key(199)), {"{" + values + "}"}, {"{}"}); // Listed twice.
    check(row(200, "", "false"), {"{}", R"({"col199":1})"}, {R"({"col000":1})"});

    string wide = row(200, key(135) + "," + required);
    string nested = R"({"type":"object","properties":{"row":)" + wide + R"(,"other":)" + wide + R"(},"required":["row"]})";
    check(nested, {R"({"row":{"col135":1,)" + values + "}}"},
          {R"({"row":{}})", R"({"row":{)" + values + "}}"});
    // A repeated declaration still needs just one value, even with other keys in between.
    for (string extra : {"", R"(,"additionalProperties":false)"}) {
        check(R"({"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"integer"},"a":{"type":"integer"}},"required":["a"])" + extra + "}",
              {R"({"a":1})", R"({"b":2,"a":1})"}, {R"({})", R"({"b":2})", R"({"a":false})"});
    }
    return failures != 0;
}
