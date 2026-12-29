"""Two servers answering at the same time must give different chats different ids."""
from cpu_server import EOS, SPECIAL, server


def test_saved_response_ids():
    path = "/v1/responses"
    reply = [SPECIAL["</think>"], *b"OK", EOS]
    with server(reply, reply) as first, server(reply, reply) as second:
        left = first.request(path, {"input": "Use metres."})
        right = second.request(path, {"input": "Use feet.", "stream": True})[-1]["response"]
        for local, own, other in ((first, left, right), (second, right, left)):
            assert local.request(path + "/" + own["id"])["id"] == own["id"]
            body = {"input": "How far?", "previous_response_id": other["id"]}
            error = local.request(path, body, expected_status=404)
            assert error["error"]["code"] == "response_not_found"
            local.request(path, dict(body, previous_response_id=own["id"]))
            assert len(local.prompts()) == 2


if __name__ == "__main__":
    test_saved_response_ids()
