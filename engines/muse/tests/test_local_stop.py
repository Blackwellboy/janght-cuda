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
            env = dict(HOME=tmp, PATH=tmp + os.pathsep + os.environ["PATH"])

            def launch(script):
                p = subprocess.Popen([sys.executable, str(script)], stdout=subprocess.PIPE, text=True)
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
            (run_dir / "http.pid").write_text(f"{ours.pid}\n")
            stop()
            self.assertFalse(Path(f"/proc/{ours.pid}/cwd").exists(), "the web server still runs")
            self.assertIsNone(other.poll())
            self.assertFalse((run_dir / "http.pid").exists())


if __name__ == "__main__":
    unittest.main()
