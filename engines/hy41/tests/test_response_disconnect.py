"""A Responses stream sends no text while thinking. A lost client should still free the engine."""
import http.client
import json
import socket

from cpu_server import EOS, THINK_END, Server, run


def begin(s):
    c = http.client.HTTPConnection("localhost", s.port, timeout=5)
    c.request("POST", "/v1/responses", json.dumps({"input": "question", "stream": True}))
    sock = c.sock
    r = c.getresponse()
    while True:
        line = r.readline()
        assert line
        if line.startswith(b"data: "):
            event = json.loads(line[6:])
            if event["type"] == "response.created":
                return c, sock, r, event["response"]["id"]


def test_disconnect_while_thinking():
    with Server([*b"x" * 240, THINK_END, *b"first", EOS], [THINK_END, *b"next", EOS], delay_ms=10) as s:
        c, _, r, rid = begin(s)
        r.close()
        c.close()
        code, raw = s.request("/v1/responses", {"input": "question"}, timeout=1.5)
        assert code == 200 and json.loads(raw)["output_text"] == "next"
        assert s.request("/v1/responses/" + rid)[0] == 404


def test_reader_still_waiting():
    with Server([*b"x" * 32, THINK_END, *b"answer", EOS], delay_ms=5) as s:
        c, sock, r, rid = begin(s)
        try:
            sock.shutdown(socket.SHUT_WR)
            data = r.read()
            assert b"response.completed" in data
            code, raw = s.request("/v1/responses/" + rid)
            assert code == 200 and json.loads(raw)["output_text"] == "answer"
        finally:
            r.close()
            c.close()


ROUTES = {
    "/v1/chat/completions": b"[DONE]",
    "/v1/completions": b"[DONE]",
    "/v1/messages": b"message_stop",
    "/v1/responses": b"response.completed",
}


def send_stream(port, path, version=b"1.1"):
    body = {"messages": [{"role": "user", "content": "q"}]}
    if path == "/v1/responses":
        body = {"input": "q"}
    if path == "/v1/completions":
        body = {"prompt": "q"}
    raw = json.dumps(dict(body, stream=True, max_tokens=512)).encode()
    c = socket.create_connection(("127.0.0.1", port), 10)
    c.sendall(b"POST %s HTTP/%s\r\nContent-Length: %d\r\n\r\n%s" % (path.encode(), version, len(raw), raw))
    return c


def test_killed_mid_stream():
    for path in ROUTES:
        with Server([THINK_END, *b"Hello" * 100, EOS], delay_ms=60) as s, send_stream(s.port, path) as c:
            with http.client.HTTPResponse(c) as r:
                r.begin()
                assert r.status == 200
                while True:
                    line = r.readline()
                    assert line, path
                    if b'"H"' in line:
                        break
                s.proc.kill()
                try:
                    r.read()
                except http.client.IncompleteRead:
                    continue
                raise AssertionError(f"{path} accepted a partial reply")


def test_done_sending_right_after_the_request():
    for path, end in ROUTES.items():
        with Server([THINK_END, *b"answer", EOS]) as s:
            for version in b"1.1", b"1.0":
                with send_stream(s.port, path, version) as c, http.client.HTTPResponse(c) as r:
                    c.shutdown(socket.SHUT_WR)
                    r.begin()
                    assert r.status == 200 and r.chunked == (version == b"1.1")
                    got = r.read()
                    assert end in got, (path, got)


def test_streams_that_left_the_queue_are_not_read():
    path = "/v1/chat/completions"
    with Server([*b"x" * 100, EOS], [THINK_END, *b"next", EOS], delay_ms=10) as s:
        with send_stream(s.port, path) as first:
            assert first.recv(4096)
            for _ in range(5):
                send_stream(s.port, path).close()
            code, _ = s.request(path, {"messages": [{"role": "user", "content": "last"}]}, timeout=5)
            assert code == 200
        assert len(s.prompts()) == 2, s.prompts()


if __name__ == "__main__":
    run(globals())
