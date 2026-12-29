#pragma once

#include "hy41_json_fsm.h"
#include <cmath>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

namespace hy41::server {

// The template uses tojson(ensure_ascii=False) for non-string arguments.
inline std::string argument_json(const json_fsm::JsonValue& v) {
    if (!v.is_object() && !v.is_array()) return v.to_json_literal();
    std::string s = v.is_object() ? "{" : "[";
    for (const auto& kv : v.obj_val) {
        if (s.size() > 1) s += ", ";
        s += "\"" + json_fsm::json_escape_str(kv.first) + "\": " + argument_json(kv.second);
    }
    for (const auto& item : v.arr_val) {
        if (s.size() > 1) s += ", ";
        s += argument_json(item);
    }
    return s + (v.is_object() ? "}" : "]");
}

// Request-local. The application decides which returned calls to run.
struct ChatTools {
    using Value = json_fsm::JsonValue;
    std::unordered_map<std::string, Value> offered;
    std::string signatures, response_functions, response_choice;
    bool parallel = true;
    bool required = false; // the next reply must call a tool
    bool restrict_names = false;

    bool active() const { return !offered.empty(); }

    std::string prepare(const std::string& raw, const std::string& choice, bool responses = false) {
        Value mode;
        if (!choice.empty() && !json_fsm::parse_json(choice, mode)) return "Invalid tool_choice";
        if (responses) response_choice = mode.is_null() ? "\"auto\"" : mode.to_json_literal();
        bool skipped = false;
        std::string named;
        std::unordered_set<std::string> allowed;
        const auto* kind = mode.find("type");
        if (kind && kind->str_val == "allowed_tools") {
            // Chat wraps the list in allowed_tools and each name in function.
            const auto* selection = responses ? &mode : mode.find("allowed_tools");
            const auto* subset = selection ? selection->find("tools") : nullptr;
            if (!subset || !subset->is_array()) return "allowed_tools needs a tools list";
            for (const auto& item : subset->arr_val) {
                const auto* type = item.find("type");
                const auto* fn = responses ? &item : item.find("function");
                const auto* name = fn ? fn->find("name") : nullptr;
                if (type && type->str_val == "function" && name && name->is_string()) allowed.insert(name->str_val);
            }
            if (allowed.empty()) return {}; // only built-in or custom tools
            const auto* how = selection->find("mode");
            required = how && how->str_val == "required";
        } else if (mode.is_object()) {
            const auto* type = mode.find("type");
            if (responses && type && type->str_val != "function") return {}; // hosted or custom tool
            const auto* fn = responses ? &mode : mode.find("function");
            const auto* name = fn ? fn->find("name") : nullptr;
            if (!type || type->str_val != "function" || !name || !name->is_string() || name->str_val.empty())
                return "A named tool_choice needs type function and function.name";
            named = name->str_val;
            required = true;
        } else if (!mode.is_null()) {
            if (mode.str_val == "none") return {};
            if (mode.str_val == "required") required = true;
            else if (mode.str_val != "auto") return "Expected tool_choice none, auto, required or a named function";
        }

        restrict_names = !named.empty() || !allowed.empty();
        Value list;
        if (!raw.empty() && (!json_fsm::parse_json(raw, list) || !(list.is_array() || list.is_null())))
            return "tools must be an array";
        for (const auto& tool : list.arr_val) {
            const auto* type = tool.find("type");
            // Like Muse, offer only functions. Responses puts the fields on the tool itself.
            if (responses && (!type || type->str_val != "function")) { skipped = true; continue; }
            const auto* fn = tool.find("function");
            if (responses && !fn) fn = &tool;
            const auto* name = fn ? fn->find("name") : nullptr;
            if ((type && type->str_val != "function") || !name || !name->is_string() || name->str_val.empty())
                return "Only tools with a function.name are supported";
            if (!named.empty() && name->str_val != named) continue;
            if (!allowed.empty() && !allowed.count(name->str_val)) continue;
            if (const auto* d = fn->find("defer_loading"); d && d->bool_val) continue;
            // The template drops strict. It does not constrain generation.
            auto entry = offered.emplace(name->str_val, *fn);
            if (!entry.second) continue;
            auto& fields = entry.first->second.obj_val;
            fields.erase(std::remove_if(fields.begin(), fields.end(), [responses](const auto& field) {
                return field.first == "strict" || field.first == "defer_loading" ||
                       (responses && field.first == "type");
            }), fields.end());
            if (!signatures.empty()) signatures += '\n';
            signatures += argument_json(entry.first->second);
            if (responses) {
                if (!response_functions.empty()) response_functions += ',';
                // The Responses envelope belongs on the wire, outside the prompt.
                response_functions += "{\"type\":\"function\"," + entry.first->second.to_json_literal().substr(1);
            }
        }
        if (!named.empty() && !active()) return "The named function is not available in tools";
        if (required && !active() && !skipped) return "tool_choice required needs an available function";
        return {};
    }

    // Messages tools describe the same functions using input_schema. Hosted
    // tools have no local schema and are not functions this server can offer.
    std::string prepare_messages(const std::string& raw, const std::string& choice) {
        if (raw.empty() || raw == "null") return {};
        Value mode, list;
        if (!choice.empty() && !json_fsm::parse_json(choice, mode)) return "Invalid tool_choice";
        const auto* type = mode.find("type");
        const std::string kind = type ? type->str_val : mode.str_val;
        if (kind == "none") return {};
        if (const auto* single = mode.find("disable_parallel_tool_use")) parallel = !single->bool_val;
        std::string named;
        if (kind == "tool") {
            const auto* name = mode.find("name");
            if (!name || !name->is_string() || name->str_val.empty()) return "tool_choice tool needs a name";
            named = name->str_val;
        } else if (!kind.empty() && kind != "auto" && kind != "any") {
            return "Expected tool_choice auto, any, tool or none";
        }
        required = !named.empty() || kind == "any";
        restrict_names = !named.empty();
        if (!json_fsm::parse_json(raw, list)) return "Invalid tools";
        for (const auto& tool : list.arr_val) {
            const auto* name = tool.find("name");
            if (!name || !name->is_string() || name->str_val.empty()) continue;
            if (!named.empty() && name->str_val != named) continue;
            const auto* schema = tool.find("input_schema");
            const auto* tool_type = tool.find("type");
            if (!schema || !schema->is_object() || (tool_type && tool_type->str_val != "custom")) {
                if (!named.empty()) return {}; // explicitly selected a server tool
                continue;
            }
            Value fn;
            fn.type = Value::Type::Object;
            fn.obj_val.emplace_back("name", *name);
            if (const auto* desc = tool.find("description")) fn.obj_val.emplace_back("description", *desc);
            fn.obj_val.emplace_back("parameters", *schema);
            const auto entry = offered.emplace(name->str_val, std::move(fn));
            if (!entry.second) continue;
            if (!signatures.empty()) signatures += '\n';
            signatures += argument_json(entry.first->second);
        }
        if (!named.empty() && !active()) return "The named tool is not available in tools";
        return {};
    }

    // As in glm54_serve, use the schema to recover types, not to validate
    // the model's choice of function, required fields or argument values.
    using Types = std::unordered_set<std::string>;
    static void schema_types(const Value& s, const Value& root, Types& types,
                             std::unordered_set<const Value*>& visited) {
        if (!visited.insert(&s).second) return;
        if (visited.size() > 64) { types.insert("string"); return; }
        if (const auto* ref = s.find("$ref")) {
            const auto* at = json_fsm::CompiledSchema::resolve_ref(root, ref->str_val);
            if (at) schema_types(*at, root, types, visited);
            else types.insert("string");
            return;
        }
        if (const auto* t = s.find("type")) {
            if (t->is_string()) types.insert(t->str_val);
            for (const auto& item : t->arr_val) types.insert(item.str_val);
            return;
        }
        auto literal = [&](const Value& v) {
            types.insert(v.is_number() ? "number" : v.is_bool() ? "boolean" : v.is_null() ? "null" :
                         v.is_array() ? "array" : v.is_object() ? "object" : "string");
        };
        if (const auto* c = s.find("const")) literal(*c);
        if (const auto* en = s.find("enum")) for (const auto& x : en->arr_val) literal(x);
        for (const char* key : {"anyOf", "oneOf", "allOf"})
            if (const auto* opts = s.find(key))
                for (const auto& x : opts->arr_val) schema_types(x, root, types, visited);
    }

    // A function can reference its entire argument object. Nested references
    // are still relative to the original parameters, even after several hops.
    static const Value* declared_property(const Value* root, const std::string& key) {
        const auto* schema = root;
        for (int depth = 0; schema && depth < 64; ++depth) {
            const auto* props = schema->find("properties");
            if (const auto* p = props ? props->find(key) : nullptr) return p;
            const auto* ref = schema->find("$ref");
            if (!ref) break;
            schema = json_fsm::CompiledSchema::resolve_ref(*root, ref->str_val);
        }
        return nullptr;
    }

    // A map can declare one type for all keys outside properties.
    // With patterns we cannot tell which keys are additional, so the first
    // object on the way that has either one decides.
    static const Value* additional_properties(const Value* root) {
        const auto* schema = root;
        for (int depth = 0; schema && depth < 64; ++depth) {
            if (schema->find("patternProperties")) break;
            if (const auto* extra = schema->find("additionalProperties")) return extra;
            const auto* ref = schema->find("$ref");
            if (!ref) break;
            schema = json_fsm::CompiledSchema::resolve_ref(*root, ref->str_val);
        }
        return nullptr;
    }

    static std::string arg_json(const Value* params, const std::string& key, const std::string& raw) {
        Value v;
        if (json_fsm::parse_json(raw, v) && !v.is_string()) {
            Types types;
            std::unordered_set<const Value*> visited;
            const auto* p = declared_property(params, key);
            if (!p) p = additional_properties(params);
            if (p) {
                schema_types(*p, *params, types, visited);
                if (types.empty() && p->find("$ref")) types.insert("string");
            }
            // An unconstrained argument can carry any JSON value. Preserve
            // ambiguous strings such as a digit-only account number.
            if (types.empty() || (v.is_null() && types.count("null"))) return raw;
            if (!types.count("string")) {
                if (v.is_bool() && types.count("boolean")) return raw;
                if (v.is_array() && types.count("array")) return raw;
                if (v.is_object() && types.count("object")) return raw;
                if (v.is_number() && types.count("number")) return raw;
                if (v.is_number() && types.count("integer") && std::isfinite(v.double_val) &&
                    std::trunc(v.double_val) == v.double_val) return raw;
            }
        }
        return "\"" + json_fsm::json_escape_str(raw) + "\"";
    }

    struct Call { std::string name, arguments; size_t offset = 0; };
    static constexpr std::string_view open = "<tool_calls:opensource>";
    static constexpr std::string_view close = "</tool_calls:opensource>";
    static constexpr std::string_view first = "<tool_call:opensource>";
    static constexpr std::string_view last = "</tool_call:opensource>";
    // The model often writes these, in ordinary letters, after it has thought about the format.
    static constexpr std::string_view plain_open = "<tool_calls>";
    static constexpr std::string_view plain_close = "</tool_calls>";
    static constexpr std::string_view plain_first = "<tool_call>";
    static constexpr std::string_view plain_last = "</tool_call>";
    static constexpr std::string_view space = " \t\r\n";

    static void trim(std::string_view& s) { s.remove_prefix(std::min(s.size(), s.find_first_not_of(space))); }

    // Whether plain tags can still become a call: a JSON object or the name of an offered function has to follow.
    // Anything else is text about tags and streams on.
    bool plain_call(std::string_view s) const {
        if (s.substr(0, plain_open.size()) == plain_open) { s.remove_prefix(plain_open.size()); trim(s); }
        if (s.size() < plain_first.size()) return s == plain_first.substr(0, s.size());
        if (s.substr(0, plain_first.size()) != plain_first) return false;
        s.remove_prefix(plain_first.size());
        trim(s);
        if (s.empty() || s[0] == '{') return true;
        for (const auto& fn : offered) if (s.substr(0, fn.first.size()) == std::string_view(fn.first).substr(0, s.size())) return true;
        return false;
    }

    // Both grouped and bare calls may occur between pieces of ordinary
    // text. Hold the markup until it closes. Without a readable call it is text and goes on in its place.
    // Calls keep their visible byte offset, so Responses can interleave message and call items.
    struct Block { std::string raw; size_t offset; };
    std::vector<Block> blocks;
    size_t visible = 0;
    std::string held;
    std::string_view closing;
    bool after_block = false;
    size_t gap = 0;
    std::string take_text(std::string_view piece) {
        std::string text;
        for (char c : piece) {
            if (held.empty() && !after_block && c != '<') { text += c; continue; }
            held += c;
            if (!closing.empty()) {
                if ((closing == plain_close || closing == plain_last) && !plain_call(std::string_view(held).substr(gap))) {
                    closing = {};
                    gap = 0;
                    text.append(held, 0, held.size() - (c == '<'));
                    held = c == '<' ? "<" : "";
                    continue;
                }
                if (c == '>' && held.size() >= closing.size() &&
                    held.compare(held.size() - closing.size(), closing.size(), closing) == 0) {
                    std::vector<Call> found;
                    parse_block(held, found);
                    after_block = !found.empty();
                    if (after_block) blocks.push_back({std::move(held), visible + text.size()});
                    else text += held;
                    held.clear();
                    closing = {};
                    gap = 0;
                }
                continue;
            }
            // Ignore whitespace between adjacent groups, keep it before prose.
            if (after_block && space.find(c) != space.npos) {
                ++gap;
                continue;
            }
            after_block = false;
            const auto tag = std::string_view(held).substr(gap);
            const auto starts = [&](std::string_view whole) { return tag == whole.substr(0, tag.size()); };
            if (tag == open || tag == first || tag == plain_open || tag == plain_first) {
                closing = tag == open ? close : tag == first ? last : tag == plain_open ? plain_close : plain_last;
                continue; // the gap goes with the tag, in case this turns out to be text
            } else if (starts(open) || starts(first) || starts(plain_open) || starts(plain_first)) {
                continue;
            } else {
                text.append(held, 0, held.size() - (c == '<'));
                held = c == '<' ? "<" : "";
            }
            gap = 0;
        }
        visible += text.size();
        return text;
    }

    // Commit each complete inner call independently. A missing outer
    // close or a broken later call does not invalidate the earlier ones.
    void parse_block(std::string_view rest, std::vector<Call>& calls) const {
        trim(rest);
        auto eat = [&](std::string_view tag) {
            trim(rest);
            if (rest.substr(0, tag.size()) != tag) return false;
            rest.remove_prefix(tag.size());
            return true;
        };
        auto take = [&](std::string_view end, std::string& text) {
            auto pos = rest.find(end);
            if (pos == rest.npos) return false;
            text = std::string(rest.substr(0, pos));
            rest.remove_prefix(pos + end.size());
            return true;
        };
        if (rest.substr(0, plain_open.size()) == plain_open || rest.substr(0, plain_first.size()) == plain_first) {
            eat(plain_open);
            for (std::string inner; eat(plain_first) && take(plain_last, inner);) {
                Call call;
                if (!parse_plain(inner, call)) return;
                calls.push_back(std::move(call));
            }
            return;
        }
        eat(open);
        while (eat(first)) {
            trim(rest);
            const auto end = rest.find('<');
            if (end == rest.npos) return;
            std::string name(rest.substr(0, end));
            name.erase(name.find_last_not_of(space) + 1);
            if (name.empty()) return;
            rest.remove_prefix(end);
            const auto fn = offered.find(name);
            const auto* params = fn == offered.end() ? nullptr : fn->second.find("parameters");
            std::string args = "{";
            while (eat("<arg_key:opensource>")) {
                std::string key, value;
                if (!take("</arg_key:opensource>", key) || !eat("<arg_value:opensource>") ||
                    !take("</arg_value:opensource>", value)) return;
                if (args.size() > 1) args += ",";
                args += "\"" + json_fsm::json_escape_str(key) + "\":" + arg_json(params, key, value);
            }
            if (!eat(last)) return;
            // Read past an unselected call so a later selected one still reaches the client.
            if (restrict_names && fn == offered.end()) continue;
            calls.push_back({name, args + "}"});
        }
    }

    // The inside of <tool_call> in plain letters. Seen from the model: {"name": .., "arguments": {..}}, or the name
    // followed by {..}, by <arg_key>k</arg_key><arg_value>v</arg_value> or by <k>v</k>, at times without the </k>.
    // Only an offered function with arguments that its schema names is a call.
    bool parse_plain(std::string_view s, Call& call) const {
        trim(s);
        Value v;
        const auto object = [&](const Value* args) {
            if (!args || !args->is_object()) return false;
            call.arguments = args->to_json_literal();
            return true;
        };
        if (!s.empty() && s[0] == '{') {
            if (!json_fsm::parse_json(std::string(s), v)) return false;
            const auto* name = v.find("name");
            if (!name || !offered.count(name->str_val)) return false;
            call.name = name->str_val;
            return object(v.find("arguments"));
        }
        const auto end = std::min(s.size(), s.find_first_of(" \t\r\n<{"));
        const auto fn = offered.find(std::string(s.substr(0, end)));
        if (fn == offered.end()) return false;
        call.name = fn->first;
        s.remove_prefix(end);
        trim(s);
        if (!s.empty() && s[0] == '{') return json_fsm::parse_json(std::string(s), v) && object(&v);

        const auto* params = fn->second.find("parameters");
        std::unordered_set<std::string> seen;
        const auto key_at = [&](std::string_view t) -> std::string {      // the argument that a <k> here opens
            const auto gt = t.find('>');
            if (t.empty() || t[0] != '<' || gt == t.npos) return {};
            std::string key(t.substr(1, gt - 1));
            return declared_property(params, key) && !seen.count(key) ? key : std::string();
        };
        std::string args = "{";
        for (; !s.empty(); trim(s)) {
            constexpr std::string_view k0 = "<arg_key>", k1 = "</arg_key>", v0 = "<arg_value>", v1 = "</arg_value>";
            std::string key = key_at(s), value;
            size_t stop;
            if (!key.empty()) {
                seen.insert(key);
                s.remove_prefix(key.size() + 2);
                const auto shut = "</" + key + ">";
                stop = s.find(shut);
                if (stop != s.npos) {
                    value = std::string(s.substr(0, stop));
                    stop += shut.size();
                } else {
                    for (stop = 0; stop < s.size() && key_at(s.substr(stop)).empty(); ++stop) {}
                    value = std::string(s.substr(0, stop));
                    value.erase(value.find_last_not_of(space) + 1);
                }
            } else {
                stop = s.find(k1);
                if (s.substr(0, k0.size()) != k0 || stop == s.npos) return false;
                key = std::string(s.substr(k0.size(), stop - k0.size()));
                if (!declared_property(params, key) || !seen.insert(key).second) return false;
                s.remove_prefix(stop + k1.size());
                trim(s);
                stop = s.find(v1);
                if (s.substr(0, v0.size()) != v0 || stop == s.npos) return false;
                value = std::string(s.substr(v0.size(), stop - v0.size()));
                stop += v1.size();
            }
            s.remove_prefix(stop);
            if (args.size() > 1) args += ",";
            args += "\"" + json_fsm::json_escape_str(key) + "\":" + arg_json(params, key, value);
        }
        call.arguments = args + "}";
        return true;
    }

    // text is everything take_text() returned. A length limit or a stop word makes no calls, even if it lands on a
    // closing tag: the client gets their text, in its place. Only recover incomplete groups at normal EOS.
    void finish(bool interrupted, std::string& text, std::vector<Call>& calls) {
        if (interrupted || held.size() > gap) blocks.push_back({std::move(held), visible});
        size_t added = 0;
        for (const auto& block : blocks) {
            const auto before = calls.size();
            if (!interrupted) parse_block(block.raw, calls);
            for (size_t i = before; i < calls.size(); ++i) calls[i].offset = block.offset + added;
            if (calls.size() > before) continue;
            text.insert(block.offset + added, block.raw);
            added += block.raw.size();
        }
        if (!parallel && calls.size() > 1) calls.resize(1);
    }
};

} // namespace hy41::server
