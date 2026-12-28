"""CPU test for a two-rank start with separate local and peer home folders."""
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import time


if "--port" in sys.argv:  # Stand-in server. Wait for the worker before listening.
    log = Path.home() / "peer/.ling33spark/rank1.log"
    for _ in range(80):
        if log.is_file() and "ready" in log.read_text():
            break
        time.sleep(0.05)
    else:
        sys.exit("worker did not start")
    with socket.socket() as sock:
        sock.bind(("localhost", int(sys.argv[sys.argv.index("--port") + 1])))
        sock.listen()
        time.sleep(60)
    sys.exit()


launcher = Path(__file__).resolve().parents[1] / "scripts/ling33spark"
with tempfile.TemporaryDirectory() as tmp:
    home = Path(tmp)
    state = home / ".ling33spark"
    (home / "peer").mkdir()
    pack = home / "my pack"
    (pack / "peer").mkdir(parents=True)

    def write_rank(rank, draft):
        header = struct.pack("<Q6I3Q", 0x3333474E494C4A47, 1, rank, 2, draft, 1, 0, 4096, 0, 4096)
        folder = pack / "peer" if rank else pack
        (folder / f"rank{rank}.ling33").write_bytes(header.ljust(4096, b"\0"))

    write_rank(0, True)
    write_rank(1, True)
    (pack / "tokenizer.json").write_text("{}")
    for name, body in {
        "ssh": r'''[[ ! -e "$HOME/offline" ]] || exit 255
echo "Welcome back"
cmd=${!#}
cmd=${cmd//rank1.ling33/peer\/rank1.ling33}
exec bash -c "${cmd//.ling33spark/peer\/.ling33spark}"''',
        "pkill": "exit 0",
        "ling33_worker": "echo ready",
        "ling33_serve": 'exec "$PYTHON" "$SERVER" "$@"',
        "curl": """echo '{"status":"ok"}'""",
    }.items():
        tool = home / name
        tool.write_text("#!/bin/bash\n" + body + "\n")
        tool.chmod(0o700)
    env = dict(HOME=tmp, PATH=f"{tmp}:/usr/bin:/bin", LING33_BIN_DIR=tmp,
               PYTHON=sys.executable, SERVER=str(Path(__file__).resolve()))

    def run(*args, ok=True):
        result = subprocess.run(["bash", launcher, *args], env=env, cwd=tmp,
                                timeout=20, capture_output=True, text=True)
        assert (result.returncode == 0) == ok, (args, result.stdout, result.stderr)
        return result.stderr

    with socket.socket() as spare:
        spare.bind(("localhost", 0))
        port = str(spare.getsockname()[1])
    start = ("start", "--tp", "2", "--peer-host", "1", "--peer-ip", "0",
             "--pack", pack, "--port", port)
    offline = home / "offline"
    pid = state / "server.pid"
    try:
        run(*start)
        old = pid.read_text()
        # Only the first half has had the drafter added. Keep the old server up.
        write_rank(1, False)
        assert "rank1.ling33" in run("restart", ok=False)
        assert pid.read_text() == old
        run("status")
        write_rank(1, True)
        offline.touch()
        assert "peer" in run("restart", ok=False)
        assert pid.read_text() == old
        run("status")
        offline.unlink()
        run("stop")
        offline.touch()
        assert "peer" in run(*start, ok=False)
        assert not pid.exists() and not (state / "peer_host").exists()
        offline.unlink()
        log = home / "peer/.ling33spark/rank1.log"
        log.unlink()
        log.mkdir()  # The directory exists, but the log cannot be opened.
        assert "rank1.log" in run(*start, ok=False)
        assert not pid.exists()
        log.rmdir()
        write_rank(1, False)
        assert "rank1.ling33" in run(*start, ok=False)
        assert not pid.exists()
        for flags in (("--no-dspark",), ("--draft-k", "0")):
            run(*start, *flags)
            run("stop")
        write_rank(0, False)
        run(*start)
    finally:
        offline.unlink(missing_ok=True)
        run("stop")
print("fresh peer, unavailable peer and retry passed")
