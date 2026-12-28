"""A rejected restart must leave the current server and saved start intact."""
from pathlib import Path
import re
import shutil
import socket
import subprocess
import tempfile

repo = Path(__file__).resolve().parents[3]


def listener(listen=True):
    """A socket on a port of its own. Without listen it only finds a free one."""
    s = socket.socket()
    s.bind(("localhost", 0))
    if listen:
        s.listen()
    return s, str(s.getsockname()[1])


for launcher in ("janght-spark", "janght-rtxpro"):
    with tempfile.TemporaryDirectory() as folder:
        home = Path(folder)
        pack = home / "my pack"
        pack.mkdir()
        rank = pack / "rank0.ds41j"
        rank.touch()
        (pack / "tokenizer.json").write_text("{}")
        (home / "libds41j.so").touch()
        server = home / "cargo-target/release/janght-serve"
        server.parent.mkdir(parents=True)
        subprocess.run(["cc", "-x", "c", "-", "-o", server], check=True, input=b"""
#include <netinet/in.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
int main(int argc, char **argv) {
    struct sockaddr_in addr = {.sin_family = AF_INET, .sin_addr.s_addr = htonl(INADDR_LOOPBACK)};
    for (int i = 1; i + 1 < argc; ++i)
        if (!strcmp(argv[i], "--bind")) addr.sin_port = htons(atoi(strrchr(argv[i + 1], ':') + 1));
    int fd = socket(AF_INET, SOCK_STREAM, 0), on = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &on, sizeof(on));
    if (!addr.sin_port || bind(fd, (void *)&addr, sizeof(addr)) || listen(fd, 8)) return 1;
    puts("loaded"); fflush(stdout);
    for (;;) pause();
}
""")
        for tool, body in {
            "nvidia-smi": "echo 0",
            "ssh": "exit 1",
            "curl": 'grep -q loaded "$HOME/janght-serve.log"',
        }.items():
            path = home / tool
            path.write_text("#!/bin/sh\n" + body + "\n")
            path.chmod(0o700)
        env = dict(HOME=folder, PATH=f"{folder}:/usr/bin:/bin", DS41J_STATE_DIR=folder,
                   DS41J_BUILD_DIR=folder, DS41J_MODELS_ROOT=folder)

        def run(*args, ok=True):
            r = subprocess.run(["bash", repo / launcher, *args], cwd=home, env=env,
                               text=True, capture_output=True, timeout=25)
            assert (r.returncode == 0) == ok, (launcher, args, r.stdout, r.stderr)
            return r.stdout if ok else r.stderr

        def current_pid():
            status = run("status")
            match = re.search(r"RUNNING \(PID (\d+)", status)
            assert match, (launcher, status)
            return match[1]

        try:
            spare, port = listener(listen=False)
            spare.close()
            run("start", "--profile", "1x-1.4", "--model", pack.name, "--port", port)
            old = current_pid()
            # Another program holds the new port, so the old server must stay.
            busy, taken = listener()
            opts = ("--profile", "1x-1.4", "--pack", rank)
            for more in (("--port", taken), ("--bind", f"localhost:{taken}"),
                         ("--port", taken, "--pid-file", home / "other.pid")):
                assert "already listens" in run("restart", *opts, *more, ok=False)
                assert current_pid() == old, "a taken port cost us the running server"
            busy.close()
            assert "--model" in run("restart", "--model", "missing", ok=False)
            assert current_pid() == old
            run("reload", "--help")
            assert current_pid() == old
            rank.rename(pack / "away")
            run("restart", ok=False)
            assert current_pid() == old
            (pack / "away").rename(rank)
            run("restart")
            assert current_pid() != old and not Path("/proc", old, "exe").exists()
            old = current_pid()
            run("restart", "--profile", "1x-1.4", "--pack", rank, "--pid-file", home / "other.pid", "--port", port)
            assert not Path("/proc", old, "exe").exists(), "a new PID file left the old server running"
            run("restart", *opts, "--pid-file", home / "other.pid", "--port", port)
            run("stop", "--pid-file", home / "other.pid")
            run("start", *opts, "--port", port)
            # Any free port is fine too.
            spare, port = listener(listen=False)
            spare.close()
            run("restart", *opts, "--port", port)
            if launcher == "janght-spark":
                # A change to one of the bundled engines still ends this server first.
                old = current_pid()
                scripts = shutil.copytree(repo / "engines/ds41j/scripts", home / "engines/ds41j/scripts")
                other = home / "engines/ergo/ergospark"
                other.parent.mkdir()
                other.write_text(f'#!/bin/sh\ntest ! -e /proc/{old}/exe && echo "ergo $1"\n')
                other.chmod(0o700)
                r = subprocess.run(["bash", scripts / launcher, "restart", "--profile", "4x-ergo"], cwd=home,
                                   env=env, text=True, capture_output=True, timeout=25)
                assert r.returncode == 0 and "ergo up" in r.stdout, ("both engines running", r.stdout, r.stderr)
        finally:
            run("stop")
        print(launcher, "rejected and successful restarts passed")
