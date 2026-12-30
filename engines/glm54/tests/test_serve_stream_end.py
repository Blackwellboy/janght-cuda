"""Read the real HTTP handler's replies over TCP with a scripted engine."""
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
CHAT = {"messages": [{"role": "user", "content": "Hi"}]}
ROUTES = {
    "chat/completions": (CHAT, b"[DONE]"),
    "completions": ({"prompt": "Hi"}, b"[DONE]"),
    "messages": (CHAT, b"message_stop"),
    "responses": ({"input": "Hi"}, b"response.completed"),
}


def build(exe):
    server = (HERE / "test_serve_request_fields.cpp").read_text().split("int main() {")[0]
    server += r'''
int main(int, char** argv) {
    load_tokenizer();
    const std::string mode = argv[1];
    if (mode == "error") g_rc = -1;
    if (mode == "kill" || mode == "leave") g_token_ms = 60;
    reply(g_token_ms ? "Hello" + std::string(500, 'x') : "Hello");
    handle_client(STDIN_FILENO, nullptr, tok, eng_mu, "m");
    return fails != 0;
}
'''
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-pthread", "-I", HERE,
                    "-I", HERE.parent / "include", "-x", "c++", "-", "-o", exe], input=server, text=True, check=True)


def check(exe, route, mode, version=b"1.1"):
    body, end = ROUTES[route]
    raw = json.dumps(dict(body, stream=True, enable_thinking=False)).encode()
    with socket.socket() as listener:
        listener.bind(("localhost", 0))
        listener.listen()
        c = socket.create_connection(listener.getsockname(), 30)
        peer, _ = listener.accept()
    with c, peer, subprocess.Popen([exe, mode], stdin=peer) as proc:
        peer.close()  # Only the server should hold the other end.
        c.sendall(b"POST /v1/%s HTTP/%s\r\nContent-Length: %d\r\n\r\n%s" % (route.encode(), version, len(raw), raw))
        if mode == "whole":
            c.shutdown(socket.SHUT_WR)  # The server can probe the reader with a comment.
        with http.client.HTTPResponse(c) as r:
            r.begin()
            assert r.status == 200
            if mode in ("whole", "error"):
                assert r.chunked == (version == b"1.1")
                data = r.read()
                if mode == "error":
                    assert b'"error"' in data, (route, data)
                else:
                    assert b'"H"' in data and end in data, (route, data)
                assert proc.wait() == 0
                return
            while True:
                line = r.readline()
                assert line, route
                if b'"H"' in line:
                    break
            if mode == "leave":
                r.close()
                c.close()
                assert proc.wait(timeout=20) == 0
                return
            proc.kill()
            try:
                r.read()
            except http.client.IncompleteRead:
                return
            raise AssertionError(f"{route} accepted a partial reply")


def test_serve_stream_end():
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "serve"
        build(exe)
        for route in ROUTES:
            for mode in ("kill", "whole", "leave", "error"):
                check(exe, route, mode)
            check(exe, route, "whole", b"1.0")


if __name__ == "__main__":
    test_serve_stream_end()
