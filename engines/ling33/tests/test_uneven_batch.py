"""LING33_MAX_BATCH set on only one of two Sparks: both start with the same number of chats."""
from cpu_engine import run_check


def test_uneven_batch():
    run_check("uneven-batch")


if __name__ == "__main__":
    test_uneven_batch()
