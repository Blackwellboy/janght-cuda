"""A failed two-rank stop must keep the worker in reach for the next stop."""
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile

if "--port" in sys.argv:  # Local stand-in for rank zero.
    import time
    with socket.socket() as server:
        server.bind(("localhost", int(sys.argv[sys.argv.index("--port") + 1])))
        server.listen()
        time.sleep(60)
    sys.exit()

launcher = Path(__file__).resolve().parents[1] / "scripts/ling33spark"
with tempfile.TemporaryDirectory() as folder:
    home = Path(folder)
    state = home / ".ling33spark"
    peer = state / "peer_host"
    attempts = home / "attempts"
    offline = home / "offline"
    header = struct.pack("<Q6I3Q", 0x3333474E494C4A47, 1, 0, 2, 0, 1, 0, 4096, 0, 4096)
    (home / "rank0.ling33").write_bytes(header.ljust(4096, b"\0"))
    (home / "tokenizer.json").write_text("{}")
    for name, body in {
        "ling33_serve": 'exec "$PYTHON" "$SERVER" "$@"',
        "curl": """echo '{"status":"ok"}'""",
        "ssh": r'''case ${!#} in
    *pkill*)
        echo "${@: -2:1}" >> "$HOME/attempts"
        [[ ! -f "$HOME/offline" ]] || exit 255
        exec bash -c "${!#}" ;;
    *ling33_worker*) touch "$HOME/worker" ;;
esac''',
        "pkill": '[[ $* == *ling33_worker* && -f "$HOME/worker" ]] || exit 1\nrm "$HOME/worker"',
    }.items():
        tool = home / name
        tool.write_text("#!/bin/bash\n" + body + "\n")
        tool.chmod(0o700)
    env = dict(HOME=folder, PATH=f"{folder}:/usr/bin:/bin", LING33_BIN_DIR=folder,
               SERVER=str(Path(__file__).resolve()), PYTHON=sys.executable)

    def run(*args):
        return subprocess.run(["bash", launcher, *args], cwd=home, env=env, timeout=15,
                              text=True, capture_output=True)

    with socket.socket() as spare:
        spare.bind(("localhost", 0))
        port = str(spare.getsockname()[1])
    try:
        start = run("start", "--pack", home, "--tp", "2", "--peer-host", "1", "--peer-ip", "0", "--port", port)
        assert start.returncode == 0 and (home / "worker").exists(), start.stderr
        offline.touch()
        failed = run("stop")
        assert failed.returncode and "stopped" not in failed.stdout, (failed.stdout, failed.stderr)
        assert str(peer) in failed.stderr and peer.read_text().strip() == "1"
        assert not (state / "server.pid").exists() and (home / "worker").exists()
        offline.unlink()
        retry = run("stop")
        assert retry.returncode == 0 and "stopped" in retry.stdout, retry.stderr
        assert not peer.exists() and not (home / "worker").exists()
        assert run("stop").returncode == 0
        assert attempts.read_text().splitlines() == ["1", "1"]

        # A restart also uses stop. The worker may exit before contact returns.
        assert run("restart").returncode == 0
        offline.touch()
        assert run("restart").returncode != 0
        assert peer.exists() and not (state / "server.pid").exists()
        (home / "worker").unlink()
        offline.unlink()
        assert run("stop").returncode == 0 and not peer.exists()
        assert attempts.read_text().splitlines() == ["1"] * 4
    finally:
        offline.unlink(missing_ok=True)
        run("stop")
    print("Two-rank stop, SSH failure, retry and empty stop passed")
