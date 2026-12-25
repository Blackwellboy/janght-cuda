"""--host must never quietly open the server to the whole network."""
import socket

from cpu_server import EOS, Server, run


def reachable(host, port):
    try:
        socket.create_connection((host, port), 1).close()
        return True
    except OSError:
        return False


def test_localhost_is_only_local():
    with Server([EOS], args=["--host", "localhost"]) as s:
        assert reachable("127.0.0.1", s.port)
        assert not reachable("127.0.0.2", s.port)  # stands for any other address of this machine


def test_unknown_name_is_refused():
    s = Server([EOS], args=["--host", "no-such-address"])
    try:
        assert s.proc.wait(timeout=5) == 1
    finally:
        s.proc.kill()


if __name__ == "__main__":
    run(globals())
