"""A fleet stop must finish checking the other ranks and report any that stayed up."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

engines = Path(__file__).resolve().parents[1] / "engines"
with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    (root / "fleet.conf").write_text("RUN_DIR=run\n" + "".join(f"RANK{i}_SSH={i}\n" for i in range(4)))
    for name, body in {
        "ssh": r'''export RANK=${@: -2:1}
echo "$RANK" >> targets
exec bash -c "${!#}"''',
        "pkill": "exit 0",
        "pgrep": '''[[ $RANK == "$SLOW" && $2 == "$PROCESS" ]] || exit 1
(( $(wc -l < ticks) < EXIT_AFTER ))''',
        "sleep": "echo tick >> ticks",
    }.items():
        (root / name).write_text("#!/bin/bash\n" + body + "\n")
        (root / name).chmod(0o700)

    failures = []
    for family, limit, processes, local in (
        ("muse", 30, ("muse_server", "muse_worker"), False),
        ("muse", 30, ("muse_server", "muse_worker"), True),
        ("ergo", 40, ("ergofront", "ergo_rank"), False),
    ):
        for rank, process in enumerate(processes):
            for delay in (0, 2, limit, limit + 1):
                (root / "ticks").write_text("")
                (root / "targets").write_text("")
                env = dict(HOME=folder, PATH=f"{folder}:/usr/bin:/bin", FLEET_CONF=str(root / "fleet.conf"),
                           SLOW=str(rank), PROCESS=process, EXIT_AFTER=str(delay))
                if local:
                    env.update(FLEET_CONF="/dev/null", RANK=str(rank))
                result = subprocess.run(["bash", engines / family / (family + "spark"), "stop"],
                                        cwd=root, env=env, text=True, capture_output=True, timeout=5)
                assert (root / "targets").read_text().splitlines() == ([] if local else list("0123"))
                ticks = len((root / "ticks").read_text().splitlines())
                stopped = delay <= limit
                if (ticks != min(delay, limit) or (result.returncode == 0) != stopped
                        or ("Stopped" in result.stdout) != stopped or (not stopped and not local and str(rank) not in result.stderr)):
                    failures.append((process, local, delay, ticks, result.returncode, result.stdout))

    # Muse tracks the web server by PID. Keep the record for a retry if it ignores TERM.
    engine = root / "muse"
    (engine / "scripts").mkdir(parents=True)
    shutil.copy(engines / "muse/musespark", engine)
    shutil.copy(engines / "muse/scripts/stop_cluster.sh", engine / "scripts")
    web = engine / "scripts/muse_http_server.py"
    web.write_text("import signal\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                   "print('up', flush=True)\nsignal.pause()\n")
    run = root / "run"
    run.mkdir()
    record = run / "http.pid"
    (root / "one").write_text("RUN_DIR=run\nRANK0_SSH=0\n")
    for options in ([], ["--fleet", "one"]):
        env = dict(HOME=folder, PATH=f"{folder}:/usr/bin:/bin", RUN_DIR=str(run), SLOW="none")
        with subprocess.Popen([sys.executable, web, "--model-dir", folder], stdout=subprocess.PIPE) as server:
            try:
                assert server.stdout.readline() == b"up\n"
                record.write_text(str(server.pid))
                result = subprocess.run(["bash", engine / "musespark", "stop", *options],
                                        cwd=root, env=env, text=True, capture_output=True, timeout=5)
                if not result.returncode or "Stopped" in result.stdout or not record.exists():
                    failures.append(("http", options, result.returncode, result.stdout))
            finally:
                server.kill()
                record.unlink(missing_ok=True)
    # The recorded number can belong to another program by now. Leave that alone and forget the record.
    stubborn = "import signal\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\nprint('up', flush=True)\nsignal.pause()\n"
    for other, code in (("ignores", stubborn), ("ends", stubborn.replace("SIG_IGN", "SIG_DFL"))):
        with subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE) as program:
            try:
                assert program.stdout.readline() == b"up\n"
                record.write_text(str(program.pid))
                result = subprocess.run(["bash", engine / "musespark", "stop", "--fleet", "one"],
                                        cwd=root, env=env, text=True, capture_output=True, timeout=5)
                if result.returncode or record.exists() or program.poll() is not None:
                    failures.append((other, result.returncode, record.exists(), program.poll(), result.stderr))
            finally:
                program.kill()
                record.unlink(missing_ok=True)
    assert not failures, failures
    print("Empty stop, delayed exit, last sleep and timeout passed for both fleets")
