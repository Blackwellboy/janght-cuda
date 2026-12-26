"""Run the real HTTP queue regression against the CPU backend."""
from pathlib import Path
import subprocess


def test_queued_disconnect():
    run = subprocess.run(
        ["cargo", "test", "--locked", "--test", "integration_http_ffi",
         "test_queued_disconnect_skips_submit", "--", "--exact"],
        cwd=Path(__file__).resolve().parents[1] / "serve",
        stdout=subprocess.PIPE, text=True,
    )
    print(run.stdout)
    run.check_returncode()
    assert "1 passed" in run.stdout


if __name__ == "__main__":
    test_queued_disconnect()
