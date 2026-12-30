"""Replies with slots for several requests at once: stop texts end them, and clients can leave. CPU only."""
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import os
from unittest import mock

from cpu_server import EOS, THINK_END, Server, run

LOOK = {"type": "object", "properties": {}}
ROUTES = {
    "/v1/chat/completions": ({"messages": [{"role": "user", "content": "Count."}]}, {"type": "function", "function": {"name": "look", "parameters": LOOK}}),
    "/v1/completions": ({"prompt": "Count."}, None),
    "/v1/messages": ({"messages": [{"role": "user", "content": "Count."}]}, {"name": "look", "input_schema": LOOK}),
    "/v1/responses": ({"input": "Count."}, {"type": "function", "name": "look", "parameters": LOOK}),
}
COUNT = b"one two three four five six"


def text_of(path, value):
    """The answer in a whole reply or in the events of a stream."""
    if isinstance(value, list):
        if "chat" in path:
            return "".join(c["delta"].get("content") or "" for e in value for c in e["choices"])
        if "responses" in path:
            return value[-1]["response"]["output_text"]
        if "messages" in path:
            return "".join(e["delta"].get("text", "") for e in value if e["type"] == "content_block_delta")
        return "".join(c["text"] for e in value for c in e["choices"])
    if "messages" in path:
        return "".join(b.get("text", "") for b in value["content"])
    return value["output_text"] if "responses" in path else (
        value["choices"][0]["message"]["content"] if "chat" in path else value["choices"][0]["text"])


def slots(*replies, **kw):
    with mock.patch.dict(os.environ, FAKE_SLOTS="4"):
        return Server(*replies, **kw)


def test_stop_text():
    stop = {"stop": [" five"], "stop_sequences": [" five"], "max_tokens": 100, "temperature": 0}
    for path, (ask, tool) in ROUTES.items():
        for body in [dict(ask, **stop)] + ([dict(ask, tools=[tool], **stop)] if tool else []):
            reply = [*([] if "/completions" in path and "chat" not in path else [THINK_END]), *COUNT, EOS]
            with slots(reply, delay_ms=3) as s, ThreadPoolExecutor(3) as pool:
                for stream in False, True:
                    send = s.stream if stream else s.post
                    # Alone, then three at once.
                    replies = [send(path, body), *pool.map(lambda _: send(path, body), range(3))]
                    for r in replies:
                        assert text_of(path, r) == "one two three four", (path, stream, "tools" in body, r)


def test_whole_reply_the_client_left():
    with slots([THINK_END, *b"slow" * 100, EOS], [THINK_END, *b"next", EOS], delay_ms=5) as s:
        c = http.client.HTTPConnection("127.0.0.1", s.port, timeout=10)
        c.request("POST", "/v1/responses", json.dumps({"input": "Go.", "temperature": 0}))
        while not s.prompts():
            pass
        c.close()
        r = s.post("/v1/responses", {"input": "Go.", "temperature": 0})
        assert r["output_text"] == "next"


if __name__ == "__main__":
    run(globals())
