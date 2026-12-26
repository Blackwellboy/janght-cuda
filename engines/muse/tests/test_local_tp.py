"""Local mode starts one rank only. Reject a larger fleet before stopping anything."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class LocalTP(unittest.TestCase):
    def test_local_tp(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            src = Path(__file__).resolve().parents[1]
            for name in ("musespark", "scripts/start_cluster.sh"):
                (root / name).parent.mkdir(exist_ok=True)
                shutil.copy(src / name, root / name)

            def fake(name, body):
                p = root / name
                p.parent.mkdir(exist_ok=True)
                p.write_text("#!/bin/sh\n" + body + "\n")
                p.chmod(0o755)

            for name in ("scripts/stop_cluster.sh", "pkill", "setsid", "ssh"):
                fake(name, 'echo called >> "$HOME/actions"')
            fake("pgrep", "exit 1")
            fake("build/muse_server", "exit 0")
            fake("python", "exit 0")
            env = dict(HOME=tmp, PATH=tmp + os.pathsep + os.environ["PATH"],
                       PYTHON_BIN=str(root / "python"))
            saved, actions = root / ".last_start_args", root / "actions"

            def run(*args):
                with tempfile.TemporaryDirectory(dir=tmp, ignore_cleanup_errors=True) as run_dir:
                    return subprocess.run(["bash", *args], cwd=root, env=dict(env, RUN_DIR=run_dir, LOG_DIR=run_dir),
                                          timeout=5, capture_output=True, text=True)

            valid = ["--model", tmp, "--no-wait", "--local"]
            saved.write_text("previous")
            for prefix in (["musespark", "start"], ["musespark", "restart"], ["scripts/start_cluster.sh"]):
                for args in (valid + ["--tp", "2"], ["--world-size", "4"] + valid):
                    r = run(*prefix, *args)
                    self.assertNotEqual(r.returncode, 0, args)
                    self.assertIn("--local", r.stderr)
                    self.assertFalse(actions.exists())
                    self.assertEqual(saved.read_text(), "previous")
            saved.write_text("--local --model example --tp 2 --no-wait")
            self.assertNotEqual(run("musespark", "restart").returncode, 0)
            self.assertFalse(actions.exists())

            for args in (valid, valid + ["--tp", "1"]):
                for cmd in (["start", *args], ["restart"]):
                    r = run("musespark", *cmd)
                    self.assertEqual(r.returncode, 0, r.stderr)
                    self.assertTrue(actions.exists())


if __name__ == "__main__":
    unittest.main()
