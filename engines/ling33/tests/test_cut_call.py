"""A call that the token limit cuts off comes back as text, not as a call and not as nothing."""
import json
from cpu_server import EOS, server
from test_call_stream import ROUTES
from test_chat_tool_tokens import weather


def test_cut_call():
    first, second = weather("Oslo"), weather("a long unfinished value")
    limit = 2 + len(first) + len(second) - 20
    with server(*([[*b"Hi", *first, *second, EOS]] * 6)) as srv:
        for route in ROUTES:
            for stream in (False, True):
                body = dict(ROUTES[route], stream=stream, enable_thinking=False)
                body["max_output_tokens" if route == "responses" else "max_tokens"] = limit
                got = srv.request("/v1/" + route, body)
                last = got[-1] if stream else got
                if route == "responses":
                    done = last["response"] if stream else last
                    parts = [i["content"][0]["text"] for i in done["output"] if i["type"] == "message"]
                    calls = [i["arguments"] for i in done["output"] if i["type"] == "function_call"]
                    assert done["status"] == "incomplete", done
                elif not stream and route == "messages":
                    parts = [b["text"] for b in got["content"] if b["type"] == "text"]
                    calls = [json.dumps(b["input"]) for b in got["content"] if b["type"] == "tool_use"]
                    assert got["stop_reason"] == "max_tokens", got
                elif route == "messages":
                    deltas = [e["delta"] for e in got if e["type"] == "content_block_delta"]
                    parts = ["".join(d.get("text", "") for d in deltas)]
                    calls = [d["partial_json"] for d in deltas if "partial_json" in d]
                    assert got[-2]["delta"]["stop_reason"] == "max_tokens", got
                else:
                    assert last["choices"][0]["finish_reason"] == "length", last
                    rows = [e["choices"][0]["delta"] for e in got] if stream else [got["choices"][0]["message"]]
                    parts = ["".join(r.get("content", "") for r in rows)]
                    calls = [c["function"]["arguments"] for r in rows for c in r.get("tool_calls", [])]
                text = "".join(parts)
                assert text.startswith("Hi<tool_call>weather\n<arg_key>city") and "a long unf" in text, (route, stream, text)
                assert [json.loads(c) for c in calls] == [{"city": "Oslo"}], (route, stream, calls)


if __name__ == "__main__":
    test_cut_call()
