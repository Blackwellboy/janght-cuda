"""A complete body reaches the real server exactly once, regardless of transport."""
from cpu_server import EOS, server
import http.client
import json
import socket
import time


def test_http_body():
    body = json.dumps({"prompt": "hello\n世界", "max_tokens": 4}, ensure_ascii=False).encode()
    plain = f"Content-Length: {len(body)}"
    encoded = b"".join(b"1;type=test\r\n" + bytes([b]) + b"\r\n" for b in body) + b"0\r\nX-End: yes\r\n\r\n"
    chunked = "tRAnsfer-EnCoding: chunked"
    cases = [(plain, body, 200), (chunked, encoded, 200), (plain, body[:-1], 400),
             (chunked, encoded[:-1], 400), (chunked, b"12\r\nshort", 400),
             (chunked, b"2000001\r\n", 413), ("Content-Length: 33554433", b"", 413),
             (plain + "\r\nContent-Length: 1", body, 400),
             ("Content-Length: nope", body, 400),
             (plain, body + b"\r\n", 200),
             (plain, body, 200)]
    with server(*([79, 75, EOS] for _ in cases)) as srv:
        for header, wire, expected in cases:
            with socket.create_connection(("localhost", srv.port), 5) as sock:
                start = "POST /v1/completions HTTP/1.1\r\n" + header + "\r\n\r\n"
                if expected == 200:
                    sock.sendall(start.encode())
                    for i in range(0, len(wire), 17):
                        time.sleep(.001)
                        sock.sendall(wire[i:i+17])
                else:
                    sock.sendall(start.encode() + wire)
                    sock.shutdown(socket.SHUT_WR)
                with http.client.HTTPResponse(sock) as r:
                    r.begin()
                    data = r.read()
                    assert r.status == expected, (header, expected, r.status, data)
                    if expected == 200:
                        assert json.loads(data)["choices"][0]["text"] == "OK"
                    else:
                        assert json.loads(data)["error"]
        assert srv.prompts() == ["hello\n世界"] * 4
        assert srv.request("/health")["status"] == "ok"


def test_one_choice_per_prompt():
    for path, body in (("/v1/completions", {"prompt": "hi"}),
                       ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]})):
        with server(*[[*b"ok", EOS]] * 6) as srv:
            for stream in (False, True):
                for n in (2, 0, "1", True, 1.5):
                    c = http.client.HTTPConnection("localhost", srv.port, timeout=5)
                    c.request("POST", path, json.dumps(dict(body, n=n, stream=stream)))
                    r = c.getresponse()
                    raw = r.read()
                    c.close()
                    assert r.status == 400 and json.loads(raw)["error"]["message"] == "Only n=1 is supported", (r.status, raw)
                for opts in ({}, {"n": 1}, {"n": None}):
                    r = srv.request(path, dict(body, stream=stream, **opts))
                    choice, = (r[-1] if isinstance(r, list) else r)["choices"]
                    assert choice["index"] == 0 and choice["finish_reason"] == "stop", choice
            assert len(srv.prompts()) == 6


if __name__ == "__main__":
    test_http_body()
    test_one_choice_per_prompt()
