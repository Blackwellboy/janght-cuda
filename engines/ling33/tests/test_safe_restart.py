"""A second start cannot stop a running server. Only the test's own processes are used."""
import os
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import tempfile
import time
import threading

launcher = Path(__file__).resolve().parents[1] / "scripts/ling33spark"
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    state = root / "state"
    other = root / "other"
    pack = root / "a pack"
    for d in (state, other, pack):
        d.mkdir()
    shutil.copy(launcher, root / "launch")
    (pack / "tokenizer.json").write_text('{"model":{}}')
    rank = pack / "rank0.ling33"
    header = struct.pack("<Q6I3Q", 0x3333474E494C4A47, 1, 0, 1, 0, 1, 0, 8192, 4096, 12288)
    rank.write_bytes(header.ljust(12288, b"\0"))
    for cmd, script in {
        "ling33_serve": 'echo "$@" >> "$LING33_STATE_DIR/runs"; exec python3 "$LING33_STATE_DIR/healthy.py" "$@"',
        "ssh": "exit 1",
    }.items():
        f = root / cmd
        f.write_text("#!/bin/sh\n" + script + "\n")
        f.chmod(0o755)
    serve = (root / "ling33_serve").read_text()
    # Owns its port and answers /health until it is stopped.
    (state / "healthy.py").write_text("""import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
class Healthy(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"status":"ok"}')
HTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), Healthy).serve_forever()
""")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = str(s.getsockname()[1])
    env = dict(os.environ, PATH=str(root)+os.pathsep+os.environ["PATH"],
               LING33_STATE_DIR=str(state), LING33_BIN_DIR=tmp)

    def run(*args, cwd=root):
        return subprocess.run(["bash", os.path.relpath(root/"launch", cwd), *args],
                              env=env, cwd=cwd, capture_output=True, timeout=90)

    # The existing server needs more than a second to drain on TERM.
    old = subprocess.Popen(["sh", "-c", 'trap "sleep 1.1; exit" TERM; echo ready; while :; do sleep .05; done'],
                           stdout=subprocess.PIPE)
    old.stdout.readline()
    pid = state / "server.pid"
    pid.write_text(str(old.pid))
    (state/"cwd").write_text(str(root)+"\n")
    (state/"args").write_text(f"--pack\na pack\n--port\n{port}\n")
    try:
        for args in (("--pack","missing"), ("--pack",pack,"--tp","2"), ("--pack",pack)):
            result = run("start", *args)
            assert result.returncode and old.poll() is None, "second start replaced the running server"
            assert (state/"args").read_text() == f"--pack\na pack\n--port\n{port}\n"
        rank.rename(pack / "saved")
        assert run("restart", cwd=other).returncode and old.poll() is None
        (pack / "saved").rename(rank)
        rank.write_bytes(header)
        assert run("restart", cwd=other).returncode and old.poll() is None
        # A good pack behind a link, and a program folder relative to the first start.
        (pack / "real").write_bytes(header.ljust(12288, b"\0"))
        rank.unlink()
        rank.symlink_to("real")
        env["LING33_BIN_DIR"] = "."
        waiter = threading.Thread(target=old.wait)
        waiter.start()
        start = time.monotonic()
        result = run("restart", cwd=other)
        waiter.join(3)
        assert result.returncode == 0 and old.returncode == 0, result.stderr
        assert time.monotonic()-start >= 1
        for _ in range(100):
            if (state/"runs").exists():
                break
            time.sleep(.01)
        assert str(pack) in (state/"runs").read_text()

        # A pack that never gets ready is stopped, and a restart means the last one that worked.
        slow = root / "slow pack"
        shutil.copytree(pack, slow)
        assert run("stop").returncode == 0
        (root/"ling33_serve").write_text('#!/bin/sh\nexec /bin/sleep 120\n')
        (root/"curl").write_text("#!/bin/sh\nexit 1\n")
        (root/"curl").chmod(0o755)
        (root/"sleep").write_text("#!/bin/sh\n")
        (root/"sleep").chmod(0o755)
        result = run("start", "--pack", "slow pack", "--port", port)
        assert result.returncode and b"timed out" in result.stderr, result.stderr
        assert (state/"args").read_text() == f"--pack\na pack\n--port\n{port}\n"
        assert not pid.exists()
        assert run("stop").returncode == 0

        # After a reboot the saved number can belong to another program. It must live, and a start must work.
        (root/"sleep").unlink()
        (root/"curl").unlink()
        (root/"ling33_serve").write_text(serve)
        assert run("start", "--pack", "a pack", "--port", port).returncode == 0
        assert run("start", "--pack", "a pack", "--port", port).returncode, "the running server was not found"
        server = int(pid.read_text())
        # An older ling33spark leaves the record of an earlier start behind.
        record = (state/"server.start").read_text()
        (state/"server.start").write_text("1 1\n")
        assert run("start", "--pack", "a pack", "--port", port).returncode, "the running server was not found"
        os.kill(server, 9)
        other_program = subprocess.Popen(["sleep", "90"])
        try:
            pid.write_text(str(other_program.pid))
            (state/"server.start").write_text(record.replace(str(server), str(other_program.pid)))
            assert run("start", "--pack", "a pack", "--port", port).returncode == 0
            assert run("stop").returncode == 0 and not pid.exists()
            pid.write_text(str(other_program.pid))
            (state/"server.start").write_text(f"{other_program.pid} 1\n")
            assert run("stop").returncode == 0
            assert other_program.poll() is None, "stop ended another program"
        finally:
            other_program.kill()
            other_program.wait()
    finally:
        if old.poll() is None:
            old.kill()
            old.wait()
        run("stop")
    print("ok: failed start preserves the service and restart uses the original directory")
