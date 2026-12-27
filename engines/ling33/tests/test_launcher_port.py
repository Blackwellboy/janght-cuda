"""Only temporary state, a stand-in server and local sockets. Never contact a peer."""
from http.server import BaseHTTPRequestHandler, HTTPServer
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import threading


class Healthy(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"status":"ok","engine":"ling33"}')

    def log_message(self, *_):
        pass


def test_occupied_port():
    launcher = Path(__file__).resolve().parents[1] / "scripts/ling33spark"
    with tempfile.TemporaryDirectory() as tmp, HTTPServer(("localhost", 0), Healthy) as other:
        directory = Path(tmp)
        binary = directory / "ling33_serve"
        binary.write_text("#!/usr/bin/env python3\n" + Path(__file__).read_text())
        binary.chmod(0o755)
        (directory / "tokenizer.json").write_text("{}")
        header = struct.pack("<Q6I3Q", 0x3333474E494C4A47, 1, 0, 1, 0, 1, 0, 4096, 0, 4096)
        (directory / "rank0.ling33").write_bytes(header.ljust(4096, b"\0"))
        env = dict(os.environ, LING33_BIN_DIR=tmp, LING33_STATE_DIR=tmp)
        threading.Thread(target=other.serve_forever, daemon=True).start()

        def run(*args):
            return subprocess.run(["bash", launcher, *args], env=env, capture_output=True,
                                  text=True, timeout=15)

        port = str(other.server_port)
        start = ("start", "--pack", tmp, "--port")
        refused = run(*start, port)
        assert refused.returncode != 0, refused.stdout
        assert port in refused.stderr
        (directory / "port").write_text(port)
        assert run("status").returncode != 0
        with socket.socket() as s:
            s.bind(("localhost", 0))
            free = str(s.getsockname()[1])
        try:
            assert run(*start, free).returncode == 0
            (directory / "port").write_text(port)
            assert run("status").returncode != 0
            (directory / "port").write_text(free)
            assert run("status").returncode == 0
            assert run(*start, port).returncode != 0
            assert run("status").returncode == 0
            assert run("restart").returncode == 0
            assert run("status").returncode == 0
        finally:
            run("stop")
            other.shutdown()
        assert run("status").returncode != 0


if __name__ == "__main__":
    if "--port" in sys.argv:
        import signal
        import time

        def stop(*_):
            time.sleep(1.1)
            sys.exit(0)

        signal.signal(signal.SIGTERM, stop)
        HTTPServer(("localhost", int(sys.argv[sys.argv.index("--port") + 1])), Healthy).serve_forever()
    else:
        test_occupied_port()
