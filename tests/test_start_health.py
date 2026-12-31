"""An existing API must not make a failed launch look ready."""
from http.server import BaseHTTPRequestHandler, HTTPServer
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading


class Health(BaseHTTPRequestHandler):
    def do_GET(self):
        started = launched.exists()
        probes.append((self.path, started))
        self.send_response(200 if busy or started else 503)
        self.end_headers()

    def log_message(self, *_):
        pass


engines = Path(__file__).resolve().parents[1] / "engines"
with tempfile.TemporaryDirectory() as folder, HTTPServer(("localhost", 0), Health) as server:
    root = Path(folder)
    launched = root / "launched"
    (root / "scripts").mkdir()
    (root / "fleet.conf").write_text("WORLD_SIZE=4\nBIN_DIR=bin\nLOG_DIR=log\nSERVICE_DIR=run\n" +
        "".join(f"RANK{i}_SSH=localhost\nRANK{i}_WEIGHTS=w{i}\n" for i in range(4)))
    for name, body in {
        "ssh": r'''case "${!#}" in
    *setsid*|*nohup*) touch "$HOME/launched" ;;
    *"IPC server listening"*) echo 1 ;;
    curl*) eval "${!#}" ;;
esac''',
        "scp": "exit 0", "sleep": "exit 0",
    }.items():
        (root / name).write_text("#!/bin/bash\n" + body + "\n")
        (root / name).chmod(0o700)

    port = str(server.server_port)
    worker = threading.Thread(target=server.serve_forever)
    worker.start()
    try:
        for family, cli in (("kimi", "k3spark"), ("ergo", "ergospark"), ("muse", "musespark")):
            shutil.copy(engines / family / cli, root)
            shutil.copy(engines / family / "scripts/start_cluster.sh", root / "scripts")
            listens = [None] if family == "muse" else [None, "127.0.0.1", "127.0.0.2"]
            cases = [(listen, busy, wait) for listen in listens for busy in (True, False) for wait in (True, False)]
            for listen, busy, wait in cases:
                # The server is on 127.0.0.1, so a start on 127.0.0.2 must ignore it.
                other = listen == "127.0.0.2"
                if other and (wait or not busy):
                    continue
                launched.unlink(missing_ok=True)
                probes = []
                args = ["bash", cli, "start", "--model", "model", "--port", port]
                if listen:
                    args[-2:] = ["--listen", f"{listen}:{port}"]
                if not wait:
                    args.append("--no-wait")
                run = subprocess.run(args, cwd=root, text=True, capture_output=True, timeout=10,
                                     env=dict(HOME=folder, PATH=folder + os.pathsep + os.defpath))
                expected = [] if other else [("/health", False)]
                if wait and not busy:
                    expected.append(("/health", True))
                details = (family, listen, busy, wait, probes, run.stderr)
                assert probes == expected, details
                if busy and not other:
                    assert run.returncode and not launched.exists(), details
                    assert port in run.stderr and "/health" in run.stderr, details
                else:
                    assert run.returncode == 0 and launched.exists(), details
                assert ("READY" in run.stdout) == (wait and not busy), details
    finally:
        server.shutdown()
        worker.join()
    print("All three launchers checked health before launch with and without waiting")
