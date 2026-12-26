"""A pack that needs more than two minutes to load is not stopped halfway. The seconds here are made up."""
import os
from pathlib import Path
import socket
import struct
import subprocess
import tempfile

LAUNCHER = Path(__file__).resolve().parents[1] / "scripts/ling33spark"
# Listens only after the launcher has waited 200 times.
SERVER = """#!/usr/bin/env python3
from http.server import BaseHTTPRequestHandler, HTTPServer
import os, sys, time
waits = os.environ["LING33_STATE_DIR"] + "/waits"
while not os.path.exists(waits) or os.path.getsize(waits) < 200:
    time.sleep(.005)
class Healthy(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"status":"ok"}')
HTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), Healthy).serve_forever()
"""


def test_slow_load():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name, text in {"ling33_serve": SERVER,
                           "sleep": '#!/bin/sh\nprintf . >> "$LING33_STATE_DIR/waits"\nexec /bin/sleep .01\n'}.items():
            (root / name).write_text(text)
            (root / name).chmod(0o755)
        (root / "tokenizer.json").write_text("{}")
        header = struct.pack("<Q6I3Q", 0x3333474E494C4A47, 1, 0, 1, 0, 1, 0, 4096, 0, 4096)
        (root / "rank0.ling33").write_bytes(header.ljust(4096, b"\0"))
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = str(s.getsockname()[1])
        env = dict(os.environ, PATH=tmp + os.pathsep + os.environ["PATH"], LING33_BIN_DIR=tmp, LING33_STATE_DIR=tmp)
        try:
            run = subprocess.run(["bash", LAUNCHER, "start", "--pack", tmp, "--port", port],
                                 env=env, capture_output=True, text=True, timeout=60)
            assert run.returncode == 0, run.stdout + run.stderr
        finally:
            subprocess.run(["bash", LAUNCHER, "stop"], env=env, capture_output=True, timeout=30)


if __name__ == "__main__":
    test_slow_load()
