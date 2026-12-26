"""CPU only. `stop` without a fleet file also stops the web server of `start --local`, and nothing else."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest

SERVER = """import socket, time
s = socket.socket(); s.bind(("127.0.0.1", 0)); s.listen()
print("up", flush=True)
time.sleep(60)
"""


class LocalStop(unittest.TestCase):
    def test_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "muse engine"
            (root / "scripts").mkdir(parents=True)
            shutil.copy(Path(__file__).resolve().parents[1] / "scripts/stop_cluster.sh", root / "scripts")
            (root / "scripts/muse_http_server.py").write_text(SERVER)
            (Path(tmp) / "other.py").write_text(SERVER)
            (Path(tmp) / "pkill").write_text("#!/bin/sh\nexit 0\n")
            (Path(tmp) / "pkill").chmod(0o755)
            run_dir = Path(tmp) / "musespark/run"
            run_dir.mkdir(parents=True)
            env = dict(HOME=tmp, COLUMNS="40", PATH=tmp + os.pathsep + os.environ["PATH"])

            # PYTHON_BIN may have any name.
            python = Path(tmp) / "python3.12-dbg"
            python.symlink_to(sys.executable)

            def launch(*args):
                p = subprocess.Popen([python, *map(str, args), "--model-dir", "m"], stdout=subprocess.PIPE, text=True)
                self.addCleanup(p.kill)
                self.assertEqual(p.stdout.readline(), "up\n")
                threading.Thread(target=p.wait, daemon=True).start()
                return p

            def stop():
                run = subprocess.run(["bash", str(root / "scripts/stop_cluster.sh")], env=env, timeout=10,
                                     capture_output=True, text=True)
                self.assertEqual(run.returncode, 0, run.stderr)

            stop()  # nothing was started
            ours, other = launch(root / "scripts/muse_http_server.py"), launch(Path(tmp) / "other.py")
            # The number in the file was given to another program after a crash.
            (run_dir / "http.pid").write_text(f"{other.pid}\n")
            stop()
            self.assertIsNone(other.poll(), "stopped another program")
            self.assertIsNone(ours.poll())
            # Neither is a program that only names our server, or the server of another copy, whose record stays.
            names = launch(Path(tmp) / "other.py", root / "scripts/muse_http_server.py")
            editor = subprocess.Popen(["vi", str(root / "scripts/muse_http_server.py")], executable=sys.executable,
                                      env=env, stdout=subprocess.DEVNULL)
            self.addCleanup(editor.kill)
            (Path(tmp) / "copy/scripts").mkdir(parents=True)
            shutil.copy(root / "scripts/muse_http_server.py", Path(tmp) / "copy/scripts")
            copy = launch(Path(tmp) / "copy/scripts/muse_http_server.py")
            for p, kept in ((names, False), (editor, False), (copy, True)):
                (run_dir / "http.pid").write_text(f"{p.pid}\n")
                stop()
                self.assertIsNone(p.poll(), f"stopped {p.args}")
                self.assertEqual((run_dir / "http.pid").exists(), kept)
            (run_dir / "http.pid").write_text(f"{ours.pid}\n")
            stop()
            self.assertFalse(Path(f"/proc/{ours.pid}/cwd").exists(), "the web server still runs")
            self.assertIsNone(other.poll())
            self.assertFalse((run_dir / "http.pid").exists())


if __name__ == "__main__":
    unittest.main()
