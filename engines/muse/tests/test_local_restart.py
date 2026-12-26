"""Restart must keep using the local model selected at start, from any working directory."""
from pathlib import Path
import os
import shutil
import subprocess
import tempfile
import unittest


class LocalRestart(unittest.TestCase):
    def test_remember_local_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cli = root / "musespark"
            shutil.copy(Path(__file__).resolve().parents[1] / "musespark", cli)
            scripts = root / "scripts"
            scripts.mkdir()
            (scripts / "stop_cluster.sh").write_text("exit 0\n")
            (scripts / "start_cluster.sh").write_text('''
while [[ $# -gt 0 ]]; do
    case "$1" in
        --model|--model-dir) cat "$2/label"; exit ;;
    esac
    shift
done
exit 1
''')
            for name in ("first", "other"):
                model = root / name / "my model"
                model.mkdir(parents=True)
                (model / "label").write_text(name)

            def run(where, *args):
                return subprocess.check_output(["bash", str(cli), *args], cwd=root / where, text=True,
                                               env=dict(HOME=tmp, PATH=os.environ["PATH"]))

            for cmd, option in (("start", "--model"), ("restart", "--model-dir")):
                with self.subTest(cmd=cmd):
                    self.assertEqual(run("first", cmd, option, "my model", "--local"), "first")
                    self.assertEqual(run("other", "restart"), "first")
            self.assertEqual(run("first", "start", "--local", "--model", str(root / "other/my model")), "other")
            self.assertEqual(run("first", "restart"), "other")
            # A relative path for a remote launch still belongs to the remote machine.
            self.assertEqual(run("first", "start", "--model", "my model"), "first")
            self.assertEqual(run("other", "restart"), "other")


if __name__ == "__main__":
    unittest.main()
