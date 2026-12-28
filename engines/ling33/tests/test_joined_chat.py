"""A chat that started alone stays right when a second one joins, on one Spark and on two."""
from cpu_engine import run_check


def test_joined_chat():
    run_check("joined-chat")


if __name__ == "__main__":
    test_joined_chat()
