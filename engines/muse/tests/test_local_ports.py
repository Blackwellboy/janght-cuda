"""Exercise the local launcher with real occupied sockets and stand-in children."""
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest


class LocalPorts(unittest.TestCase):
    def test_local_ports(self):
        with tempfile.TemporaryDirectory() as tmp, socket.socket() as busy, socket.socket() as spare:
            root = Path(tmp)
            scripts = root / "scripts"
            scripts.mkdir()
            shutil.copy(Path(__file__).resolve().parents[1] / "scripts/start_cluster.sh", scripts)
            (root / "build").mkdir()
            launched = root / "children"
            for name in ("pkill", "sleep", "curl", "setsid", "build/muse_server"):
                f = root / name
                f.write_text('#!/bin/sh\n' + ('echo start >> "$HOME/children"\n' if name == "setsid" else "exit 0\n"))
                f.chmod(0o755)
            env = dict(HOME=tmp, PATH=tmp + os.pathsep + os.environ["PATH"], PYTHON_BIN=sys.executable)
            busy.bind(("", 0))
            busy.listen()
            spare.bind(("", 0))
            taken, free = str(busy.getsockname()[1]), str(spare.getsockname()[1])
            spare.close()

            def start(front, back):
                return subprocess.run(["bash", str(scripts / "start_cluster.sh"), "--local", "--model", tmp,
                                       "--port", front, "--backend-port", back], env=env, timeout=10,
                                      capture_output=True, text=True)

            for front, back in [(taken, free), (free, taken), (free, free)]:
                with self.subTest(front=front, back=back):
                    p = start(front, back)
                    self.assertNotEqual(p.returncode, 0, p.stdout)
                    self.assertIn(taken if taken in (front, back) else free, p.stderr)
                    self.assertFalse(launched.exists())
            busy.close()
            p = start(taken, free)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertIn("API READY", p.stdout)
            for _ in range(100):
                if launched.exists() and len(launched.read_text().splitlines()) == 2:
                    break
                time.sleep(0.01)
            self.assertEqual(launched.read_text().splitlines(), ["start", "start"])

    def test_restart_waits_for_the_old_server(self):
        for known in (True, False):  # `musespark restart` has already removed the old http.pid.
            with self.subTest(known=known):
                self.restart(known)

    def restart(self, known):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "scripts").mkdir()
            shutil.copy(Path(__file__).resolve().parents[1] / "scripts/start_cluster.sh", root / "scripts")
            (root / "build").mkdir()
            for name in ("pkill", "pgrep", "curl", "setsid", "build/muse_server"):
                (root / name).write_text("#!/bin/sh\nexit " + ("1" if name == "pgrep" else "0") + "\n")
                (root / name).chmod(0o755)
            # The old HTTP server lets go of its port one second after it is told to stop.
            old = subprocess.Popen([sys.executable, "-c", """import signal, socket, sys, time
s = socket.socket(); s.bind(("", 0)); s.listen()
signal.signal(signal.SIGTERM, lambda *_: (time.sleep(1), sys.exit()))
print(s.getsockname()[1], flush=True)
while True: signal.pause()"""], stdout=subprocess.PIPE, text=True)
            port = old.stdout.readline().strip()
            threading.Thread(target=old.wait, daemon=True).start()
            (root / "musespark/run").mkdir(parents=True)
            if known:
                (root / "musespark/run/http.pid").write_text(str(old.pid))
            else:
                old.terminate()
            with socket.socket() as spare:
                spare.bind(("", 0))
                free = str(spare.getsockname()[1])
            p = subprocess.run(["bash", str(root / "scripts/start_cluster.sh"), "--local", "--model", tmp,
                                "--port", port, "--backend-port", free], timeout=20, capture_output=True, text=True,
                               env=dict(HOME=tmp, PATH=tmp + os.pathsep + os.environ["PATH"], PYTHON_BIN=sys.executable))
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertIn("API READY", p.stdout)


if __name__ == "__main__":
    unittest.main()
