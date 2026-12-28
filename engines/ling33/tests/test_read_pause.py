"""Chats go on while a long prompt is read, on one Spark and on two."""
from cpu_engine import run_check


def test_read_pause():
    run_check("read-pause")


if __name__ == "__main__":
    test_read_pause()
