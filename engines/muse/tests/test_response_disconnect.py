"""A Responses stream is saved only if the whole answer reached the client, and before its last event."""
import http.client
import json
import select
import socket
import struct
import threading
import unittest

from test_agent_apis import AgentApiTestCase, RecordingByteTokenizer, chat_tokens, front


class TestResponseDisconnect(AgentApiTestCase):
    def test_failed_write(self):
        for target in ("response.output_text.delta", "response.output_item.done"):
            with self.subTest(target=target):
                self.check_reset(target)

    def check_reset(self, target):
        ready = threading.Event()
        finished = threading.Event()
        attempts = []

        class Handler(front.MuseHTTPHandler):
            def _write_sse(self, data_obj, event=None):
                attempts.append(event)
                if event == target:
                    # Let the reset reach the socket between the reader check and the write.
                    ready.set()
                    select.select([self.connection], [], [], 5)
                return super()._write_sse(data_obj, event)

            def do_POST(self):
                try:
                    super().do_POST()
                finally:
                    finished.set()

        self.front.RequestHandlerClass = Handler
        self.TOKENS = chat_tokens("A full answer")
        body = {"input": "Hello", "stream": True}
        conn = http.client.HTTPConnection(*self.front.server_address, timeout=5)
        self.addCleanup(conn.close)
        conn.request("POST", "/v1/responses", json.dumps(body))
        conn.sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        with conn.getresponse() as reply:
            self.assertEqual(reply.readline(), b"event: response.created\n")
            rid = json.loads(reply.readline()[6:])["response"]["id"]
            self.assertTrue(ready.wait(3))
        self.assertTrue(finished.wait(3))
        self.assertEqual(self.request("GET", "/v1/responses/" + rid)[0], 404)
        self.assertEqual(attempts[-1], target)

    def test_saved_before_last_event(self):
        seen = {}

        class Handler(front.MuseHTTPHandler):
            def _write_sse(self, data_obj, event=None):
                if event in ("response.completed", "response.incomplete"):
                    seen[event] = self.state.response_store.get(data_obj["response"]["id"]) is not None
                return super()._write_sse(data_obj, event)

        self.front.RequestHandlerClass = Handler
        for target in ("response.completed", "response.incomplete"):
            with self.subTest(target=target):
                self.TOKENS = chat_tokens("A full answer")
                body = {"input": "Hello", "stream": True}
                if target == "response.incomplete":
                    self.TOKENS.pop()  # no end token
                    body["max_output_tokens"] = len(self.TOKENS)
                self.assertEqual(self.request("POST", "/v1/responses", body)[0], 200)
                self.assertTrue(seen.get(target))

    def test_continue_stream(self):
        self.TOKENS = chat_tokens("A full answer")
        status, raw = self.request("POST", "/v1/responses", {"input": "Hello", "stream": True})
        self.assertEqual(status, 200)
        event, data = self.sse_events(raw)[-1]
        self.assertEqual(event, "response.completed")
        rid = data["response"]["id"]
        status, saved = self.request("GET", "/v1/responses/" + rid)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(saved), data["response"])
        self.TOKENS = chat_tokens("Next")
        follow = {"input": "More", "previous_response_id": rid}
        self.assertEqual(self.request("POST", "/v1/responses", follow)[0], 200)
        self.assertEqual(RecordingByteTokenizer.last_messages[-2],
                         {"role": "assistant", "content": "A full answer"})


if __name__ == "__main__":
    unittest.main()
