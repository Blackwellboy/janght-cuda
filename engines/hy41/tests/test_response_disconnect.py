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


def send_stream(port, path):
    body = {"input": "q"} if path.endswith("responses") else {"messages": [{"role": "user", "content": "q"}], "max_tokens": 50}
    raw = json.dumps(dict(body, stream=True)).encode()
    c = socket.create_connection(("127.0.0.1", port), 10)
    c.sendall(b"POST %s HTTP/1.1\r\nContent-Length: %d\r\n\r\n%s" % (path.encode(), len(raw), raw))
    return c


def test_done_sending_right_after_the_request():
    for path, end in (("/v1/chat/completions", b"[DONE]"), ("/v1/messages", b"message_stop"), ("/v1/responses", b"response.completed")):
        with Server([THINK_END, *b"answer", EOS]) as s, send_stream(s.port, path) as c:
            c.shutdown(socket.SHUT_WR)
            got = b""
            while part := c.recv(4096):
                got += part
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
