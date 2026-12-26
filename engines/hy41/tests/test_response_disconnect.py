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


if __name__ == "__main__":
    run(globals())
