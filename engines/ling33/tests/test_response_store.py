"""Saved Responses stay bounded while a server keeps answering."""
import http.client

from cpu_server import EOS, SPECIAL, server

ROUTE = "/v1/responses"


def status(s, method, rid):
    c = http.client.HTTPConnection("localhost", s.port, timeout=5)
    try:
        c.request(method, ROUTE + "/" + rid)
        r = c.getresponse()
        r.read()
        return r.status
    finally:
        c.close()


def test_response_store():
    reply = [SPECIAL["</think>"], *b"ok", EOS]
    with server(*([reply] * 260)) as s:
        ids = []
        for i in range(256):
            body = dict(input=f"question {i}", stream=bool(i % 2))
            if i % 3 == 0:
                body["tools"] = [{"type": "function", "name": "ping", "parameters": {"type": "object"}}]
            result = s.request(ROUTE, body)
            ids.append((result[-1]["response"] if body["stream"] else result)["id"])

        # Reading or continuing an old chat keeps it ahead of idle ones.
        assert s.request(ROUTE + "/" + ids[0])["id"] == ids[0]
        unsaved = s.request(ROUTE, dict(input="again", previous_response_id=ids[1], store=False))
        assert status(s, "GET", unsaved["id"]) == 404
        assert "question 1" in s.prompts()[-1]
        latest = s.request(ROUTE, {"input": "new"})
        assert status(s, "GET", ids[2]) == 404
        assert s.request(ROUTE + "/" + latest["id"]) == latest
        assert status(s, "GET", ids[0]) == status(s, "GET", ids[1]) == 200

        assert status(s, "DELETE", latest["id"]) == 200
        assert status(s, "GET", latest["id"]) == 404
        s.request(ROUTE, {"input": "another"})
        assert status(s, "GET", ids[3]) == 200


if __name__ == "__main__":
    test_response_store()
