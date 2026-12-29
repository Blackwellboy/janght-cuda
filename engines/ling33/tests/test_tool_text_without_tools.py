"""Without tools, text that looks like a tool call is part of the answer."""
from cpu_server import EOS, SPECIAL, server
from test_call_stream import ROUTES
from test_chat_tool_tokens import THINK_END
from test_named_tool import names
from test_truncated_utf8 import text


def with_tag_tokens(said):
    """The model writes the delimiters as single tokens."""
    out = []
    while said:
        tag = next((t for t in ("<tool_call>", "</tool_call>") if said.startswith(t)), None)
        out += [SPECIAL[tag]] if tag else said[0].encode()
        said = said[len(tag or said[0]):]
    return out


def test_tool_text_without_tools():
    said = 'Write <tool_call>weather\n</tool_call> or <tool_call>{"name":"clock","arguments":{}}</tool_call>.'
    for words in (said.encode(), with_tag_tokens(said)):
        check(said, [THINK_END, *words, EOS])


def check(said, reply):
    wrong = []
    with server(*([reply] * 6)) as srv:
        for route, base in ROUTES.items():
            for stream in (False, True):
                body = {k: v for k, v in base.items() if k not in ("tools", "tool_choice")}
                got = srv.request("/v1/" + route, dict(body, stream=stream))
                if text(route, got) != said or names(route, got, stream):
                    wrong.append((route, stream))
                if route == "responses" and stream:
                    whole = got[-1]["response"]["output"][0]["content"][0]["text"]
                    if whole != said:
                        wrong.append((route, "completed"))
                if not stream and route != "responses":
                    end = got["stop_reason"] if route == "messages" else got["choices"][0]["finish_reason"]
                    if end not in ("end_turn", "stop"):
                        wrong.append((route, end))
    assert not wrong, wrong


if __name__ == "__main__":
    test_tool_text_without_tools()
