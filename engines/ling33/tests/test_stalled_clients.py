"""A client that stops reading, or never asks anything, must not take the server away from everyone else."""
import json
import resource
import socket
import time

from cpu_server import EOS, server

ASK = {"messages": [{"role": "user", "content": "Hi"}], "enable_thinking": False}


def test_client_that_stops_reading():
    """It is given up after a send that got nothing through in 30 seconds. The kernel can take two parts of a
    message before that, so the next request may wait about 90 seconds, not for ever."""
    with server([97] * 50000 + [EOS], [98, EOS]) as srv, socket.socket() as c:
        c.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        c.connect(("127.0.0.1", srv.port))
        body = json.dumps(dict(ASK, stream=True, max_tokens=60000)).encode()
        c.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body))
        time.sleep(1)
        with socket.create_connection(("127.0.0.1", srv.port), 150) as d:
            body = json.dumps(dict(ASK, max_tokens=2)).encode()
            d.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body))
            assert b"200 OK" in d.recv(4096)


def test_more_connections_than_open_files():
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (64, hard))  # inherited by the server
    try:
        with server([98, EOS]) as srv:
            resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
            idle = [socket.create_connection(("127.0.0.1", srv.port), 5) for _ in range(80)]
            time.sleep(0.5)
            for s in idle:
                s.close()
            time.sleep(0.5)
            assert srv.request("/health")
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


if __name__ == "__main__":
    test_client_that_stops_reading()
    test_more_connections_than_open_files()
