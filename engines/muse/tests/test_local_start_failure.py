"""The local readiness wait must report either child exiting."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


class LocalStart(unittest.TestCase):
    def test_start(self):
        for failed, engine in (("rank0", "exit 1"), ("http", "exec /bin/sleep 20"),
                               ("http", "trap '' TERM; exec /bin/sleep 20"), ("neither", "exec /bin/sleep 2")):
            with self.subTest(failed=failed, engine=engine), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "scripts").mkdir()
                (root / "build").mkdir()
                launcher = root / "scripts/start_cluster.sh"
                shutil.copy(Path(__file__).resolve().parents[1] / "scripts/start_cluster.sh", launcher)

                def script(name, contents):
                    path = root / name
                    path.write_text("#!/bin/sh\n" + contents + "\n")
                    path.chmod(0o755)

                script("pkill", "exit 0")
                script("sleep", "exec /bin/sleep 0.03")
                script("seq", "echo 1 2 3 4 5 6 7 8 9 10")
                script("curl", 'test -f "$HOME/ready"')
                script("build/muse_server", 'echo $$ > "$HOME/engine"; ' + engine)
                (root / "scripts/muse_http_server.py").write_text(
                    "raise SystemExit(1)" if failed == "http" else
                    "from pathlib import Path\nimport time\ntime.sleep(.05)\n"
                    + ("Path.home().joinpath('ready').touch()\n" if failed == "neither" else "")
                    + "time.sleep(2)\n")
                env = dict(HOME=tmp, PATH=tmp + os.pathsep + os.environ["PATH"], PYTHON_BIN=sys.executable)
                result = subprocess.run(["bash", str(launcher), "--local", "--model", tmp],
                                        env=env, capture_output=True, text=True, timeout=5)
                if failed == "neither":
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("API READY", result.stdout)
                else:
                    self.assertNotEqual(result.returncode, 0, result.stderr)
                    self.assertIn(failed + ".log", result.stderr)
                    self.assertFalse(list((root / "musespark/run").glob("*.pid")))
                    # Also an engine that doesn't react to TERM is gone by now.
                    self.assertFalse(Path("/proc", (root / "engine").read_text().strip()).exists())


if __name__ == "__main__":
    unittest.main()
