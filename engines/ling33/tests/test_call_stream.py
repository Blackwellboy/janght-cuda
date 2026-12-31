"""While a call is collected, stop strings, a client that leaves and quiet streams still count."""
import http.client
import json
import socket
import time
from cpu_server import EOS, SPECIAL, server
from test_chat_tool_tokens import OPEN, weather

THINK_END = SPECIAL["</think>"]
MSG = {"messages": [{"role": "user", "content": "Hi"}]}
FN = {"name": "weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}
CHAT = dict(MSG, tools=[{"type": "function", "function": FN}])
ROUTES = {
    "chat/completions": CHAT,
    "responses": {"input": "Hi", "tools": [{"type": "function", **FN}]},
    "messages": dict(MSG, tools=[{"name": "weather", "input_schema": FN["parameters"]}]),
}


def post(srv, route, body):
    sock = socket.create_connection(("localhost", srv.port), 5)
    data = json.dumps(body).encode()
    sock.sendall(f"POST /v1/{route} HTTP/1.1\r\nContent-Length: {len(data)}\r\n\r\n".encode() + data)
    return sock


def generated(srv, count):
    for _ in range(100):
        path = srv.path / "generated"
        rows = path.read_text().split() if path.exists() else []
        if len(rows) == count:
            return int(rows[-1])
        time.sleep(.03)
    raise AssertionError("generation did not end")


def test_stop_in_call():
    first = weather("Oslo")
    prefix = "Montr\u00e9al \U0001f30e"
    second = weather(prefix + "STOPafter")
    expected = "Hi<tool_call>" + bytes(second[1:-1]).decode().split("STOP")[0]
    reply = [*b"Hi", *first, *second, *b"more", EOS]
    until = 2 + len(first) + bytes(second[1:-1]).index(b"STOP") + 1 + 4
    with server(*([reply] * 6)) as srv:
        for n, (route, stream) in enumerate(((r, s) for r in ROUTES for s in (False, True)), 1):
            body = dict(ROUTES[route], stream=stream, enable_thinking=False)
            body["stop_sequences" if route == "messages" else "stop"] = ["STOP"]
            got = srv.request("/v1/" + route, body)
            text = json.dumps(got)
            assert generated(srv, n) == until, (route, stream, "went on after the stop string")
            assert "Oslo" in text and "STOPafter" not in text and "more" not in text, (route, stream, text)
            if route == "chat/completions":
                rows = [e["choices"][0]["delta"] for e in got] if stream else [got["choices"][0]["message"]]
                visible = "".join(row.get("content") or "" for row in rows)
                assert sum(len(row.get("tool_calls", [])) for row in rows) == 1
            elif route == "messages":
                blocks = [e["delta"] for e in got if e["type"] == "content_block_delta"] if stream else got["content"]
                visible = "".join(b.get("text", "") for b in blocks)
                assert sum("partial_json" in b or "input" in b for b in blocks) == 1
            else:
                items = (got[-1]["response"] if stream else got)["output"]
                visible = "".join(i["content"][0]["text"] for i in items if i["type"] == "message")
                assert sum(i["type"] == "function_call" for i in items) == 1
                if stream:
                    assert "".join(e["delta"] for e in got if e["type"] == "response.output_text.delta") == visible
            assert visible == expected, (route, stream, visible)


def test_client_leaves_during_call():
    call = [OPEN, *b"weather\n", -1000, *b"a" * 500]
    with server(*([call] * 3)) as srv:
        for n, route in enumerate(ROUTES, 1):
            sock = post(srv, route, dict(ROUTES[route], stream=True, enable_thinking=False))
            for _ in range(100):  # leave during the pause, not before the reply is begun
                if (srv.path / "prompts").exists() and len(srv.prompts()) == n:
                    break
                time.sleep(.03)
            sock.close()
            assert generated(srv, n) < 100, (route, "kept generating for a client that has left")


def test_quiet_stream():
    think = [*b"a" * 64, THINK_END, *b"ok", EOS]
    call = [THINK_END, OPEN, *b"weather\n", *b"a" * 64, EOS]
    cases = [("responses", think), ("responses", call), ("messages", call), ("chat/completions", call)]
    with server(*(ids for _, ids in cases)) as srv:
        for route, _ in cases:
            with post(srv, route, dict(ROUTES[route], stream=True, enable_thinking=True)) as sock:
                with http.client.HTTPResponse(sock) as r:
                    r.begin()
                    data = r.read()
            assert data.split(b"\n\n").count(b":") >= 6, (route, "sent nothing for 64 tokens", data)


def test_shutdown_mid_stream():
    cases = {"completions": {"prompt": "Hi"}, "chat/completions": MSG, "messages": MSG, "responses": {"input": "Hi"}}
    for route, body in [*cases.items(), *ROUTES.items()]:
        with server([*b"Hi", -3000, *b" there", EOS]) as srv:
            with post(srv, route, dict(body, stream=True, enable_thinking=False)) as sock, http.client.HTTPResponse(sock) as r:
                r.begin()
                assert r.status == 200
                while True:
                    line = r.readline()
                    assert line, route
                    if b'"H"' in line:
                        break
                srv.proc.terminate()
                try:
                    r.read()
                except http.client.IncompleteRead:
                    continue
                raise AssertionError(f"{route} accepted a partial reply")


if __name__ == "__main__":
    test_shutdown_mid_stream()
    test_stop_in_call()
    test_client_leaves_during_call()
    test_quiet_stream()
