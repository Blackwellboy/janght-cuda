"""A half-closed request socket can still receive the entire reply."""
import http.client
import json
import socket
import time

from cpu_server import EOS, server


def wait_for(path):
    until = time.monotonic() + 5
    while not path.exists() or not path.stat().st_size:
        assert time.monotonic() < until, path
        time.sleep(0.01)


def test_prefill_disconnect():
    for stream in (False, True):
        body = json.dumps(dict(stream=stream, messages=[dict(role="user", content="Hi")],
                               enable_thinking=False, max_tokens=2)).encode()
        request = b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body)
        with server([-200, -100, 97, EOS], [-30, 98, EOS]) as srv:
            with socket.create_connection(("127.0.0.1", srv.port), 5) as c:
                c.sendall(request)
                wait_for(srv.path / "prompts")
            wait_for(srv.path / "generated")
            assert (srv.path / "generated").read_text().strip() == "0"
            with socket.create_connection(("127.0.0.1", srv.port), 5) as c:
                c.sendall(request)
                c.shutdown(socket.SHUT_WR)
                resp = http.client.HTTPResponse(c)
                resp.begin()
                raw = resp.read()
                assert resp.status == 200
                if stream:
                    assert b'"content":"b"' in raw and b"[DONE]" in raw
                else:
                    assert json.loads(raw)["choices"][0]["message"]["content"] == "b"


if __name__ == "__main__":
    test_prefill_disconnect()
