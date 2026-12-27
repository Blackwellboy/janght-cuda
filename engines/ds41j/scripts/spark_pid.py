"""Short-lived Linux helper for janght-spark, also sent over SSH on stdin."""
import json
import os
from pathlib import Path
import re
import select
import signal
import stat
import sys
import tempfile


def record(pid, rank, exe):
    # stat field 22. The parenthesised command can itself contain ')'.
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return {"pid": pid, "rank": rank, "exe": exe, "start": int(fields[19]),
            "boot": Path("/proc/sys/kernel/random/boot_id").read_text().strip()}


def identity(pid, rank, binary, legacy_time=None):
    proc = Path("/proc") / str(pid)
    # A rebuild or git pull replaces the file of a running engine. The kernel
    # then adds " (deleted)" to the old path. It is still the same engine.
    exe = os.readlink(proc / "exe").removesuffix(" (deleted)")
    if not binary or exe != os.path.realpath(binary) or proc.stat().st_uid != os.getuid():
        raise ValueError
    args = (proc / "cmdline").read_bytes().split(b"\0")
    if b"--pack" not in args or args[args.index(b"--rank") + 1] != rank.encode():
        raise ValueError
    current = record(pid, rank, exe)
    if legacy_time is not None:
        boot = int(Path("/proc/stat").read_text().split("\nbtime ")[1].split()[0])
        if legacy_time < boot + current["start"] / os.sysconf("SC_CLK_TCK"):
            raise ValueError
    return current


def ending(pid, saved):
    # The kernel drops the program path first, then frees the memory, which can
    # take seconds for a loaded model. Start time and boot still identify it.
    if record(pid, saved["rank"], saved["exe"]) != saved:
        return False
    try:
        os.readlink(f"/proc/{pid}/exe")
    except FileNotFoundError:
        return True
    return False


def launch(path, rank, log, binary, *args):
    # Only publish a complete record. The child writes its own identity before
    # exec, so even a failed write cannot leave an unrecorded engine running.
    read_end, write_end = os.pipe()  # closed on exec
    pid = os.fork()
    if pid:
        os.close(write_end)
        if os.read(read_end, 1):
            sys.exit("Could not start rank " + rank + ". Check its log.")
        print(pid)
        return
    os.close(read_end)
    try:
        os.setsid()
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
        os.dup2(os.open(log, os.O_WRONLY | os.O_TRUNC | os.O_CREAT | os.O_NOFOLLOW, 0o644), 1)
        os.dup2(1, 2)
        pid = os.getpid()
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = f.name
            try:
                f.write(json.dumps(record(pid, rank, os.path.realpath(binary))).encode())
                f.flush()
                os.replace(tmp, path)
            finally:
                Path(tmp).unlink(missing_ok=True)
        os.execv(binary, [binary, *args])
    except BaseException:
        os.write(write_end, b"!")
        raise


def check(action, path, rank, binary):
    try:
        st = path.lstat()
    except FileNotFoundError:
        return False
    except OSError:
        print(f"Cannot check rank {rank} PID file, no signal sent.", file=sys.stderr)
        return False
    if stat.S_ISLNK(st.st_mode) and st.st_uid == os.getuid():
        print(f"Rank {rank} PID file is a link, no signal sent.", file=sys.stderr)
        path.unlink(missing_ok=True)
        return False
    if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid():
        print(f"Rank {rank} has an unsafe PID file, no signal sent.", file=sys.stderr)
        return False

    def unchanged():
        now = path.lstat()
        return (os.path.samestat(st, now) and st.st_ctime_ns == now.st_ctime_ns
                and st.st_size == now.st_size)

    try:
        if st.st_size > 8192:
            raise ValueError
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as f:
            if not os.path.samestat(st, os.fstat(f.fileno())):
                raise ValueError
            original = f.read(8193)
            if len(original) != st.st_size:
                raise ValueError
        legacy = re.fullmatch(rb"[1-9][0-9]*\n?", original)
        saved = {"pid": int(original)} if legacy else json.loads(original)
        pid = saved["pid"]
        if type(pid) is not int or pid <= 1:
            raise ValueError
        if not legacy:
            # The engine this record started, also when the launcher now finds
            # its binary somewhere else (prebuilt first, then installed).
            binary = saved["exe"]
        # Hold the same process handle across both checks. A recycled number
        # can never redirect either signal to the new owner.
        fd = os.pidfd_open(pid)
        poll = select.poll()
        poll.register(fd, select.POLLIN)
        # A worker ends by itself when rank 0 stops, so it may be on its way out.
        if not legacy and ending(pid, saved):
            if action == "stop":
                print(f"[janght-spark] Rank {rank} (PID {pid}) is already stopping...")
            elif not poll.poll(0):
                # Not gone yet, so its record stays and a start still stops it first.
                print(pid)
                return True
        else:
            current = identity(pid, rank, binary, st.st_mtime if legacy else None)
            if not unchanged() or (not legacy and saved != current) or poll.poll(0):
                raise ValueError
            if action == "status":
                print(pid)
                return True
            print(f"[janght-spark] Stopping rank {rank} (PID {pid}) gracefully...")
            signal.pidfd_send_signal(fd, signal.SIGTERM)
            if not poll.poll(15000 if rank == "0" else 5000) and not ending(pid, current):
                if not unchanged() or identity(pid, rank, binary) != current:
                    raise ValueError
                signal.pidfd_send_signal(fd, signal.SIGKILL)
        # Its memory is free only once it is gone. Keep the record until then.
        if not poll.poll(30000):
            sys.exit(f"Rank {rank} (PID {pid}) is still shutting down. Run stop again before starting.")
    except ProcessLookupError:
        print(f"[janght-spark] Rank {rank} had already stopped.", file=sys.stderr)
    except (OSError, ValueError, KeyError, OverflowError, TypeError, IndexError, RecursionError):
        print(f"Cannot verify rank {rank}. Sending no signal.", file=sys.stderr)
    try:
        if unchanged():
            path.unlink()
    except FileNotFoundError:
        pass
    except OSError:
        print(f"Cannot remove rank {rank} PID file.", file=sys.stderr)
    return False


if __name__ == "__main__":
    action, filename, rank, *args = sys.argv[1:]
    if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
        sys.exit("Linux and Python 3.9+ with pidfd support required, no signal sent.")
    if action == "start":
        # Fail before starting a process if the kernel lacks pidfd support.
        os.close(os.pidfd_open(os.getpid()))
        launch(Path(filename), rank, *args)
    elif action in ("stop", "status"):
        found = check(action, Path(filename), rank, *args)
        sys.exit(int(action == "status" and not found))
    else:
        sys.exit("Unknown operation")
