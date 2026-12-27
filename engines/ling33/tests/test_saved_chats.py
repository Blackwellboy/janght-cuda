"""Going back to a chat finds it saved, on one Spark and on two, also when most free memory is page cache."""
from cpu_engine import run_check


def test_saved_chats():
    run_check("saved-chats")


if __name__ == "__main__":
    test_saved_chats()
