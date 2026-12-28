"""Exercise the HTTP front end against a serial token server on loopback."""
import http.client
import json
import socket
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from test_agent_apis import RecordingByteTokenizer, chat_tokens, front


ROUTES = {
    "completions": {"prompt": "test"},
    "chat/completions": {"messages": [{"role": "user", "content": "test"}]},
    "responses": {"input": "test"},
    "messages": {"messages": [{"role": "user", "content": "test"}]},
}
TEXT = "hello" * 16


class DisconnectTest(unittest.TestCase):
    def setUp(self):
        class Backend(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"status":"ok"}')

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                job = self.server.jobs.pop(0)
                job.arrived.set()
                with self.server.engine:
                    try:
                        # Like muse_server, skip a reset at dequeue, not a half-close.
                        try:
                            self.connection.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT)
                        except BlockingIOError:
                            pass
                        job.started.set()
                        self.send_response(200)
                        self.send_header("Connection", "close")
                        self.end_headers()
                        job.prompt.set()
                        job.proceed.wait(4)
                        for t in chat_tokens(job.text):
                            self.wfile.write(b'data: {"t":%d}\n\n' % t)
                            job.sent += 1
                            job.answer.set()
                            time.sleep(0.002)
                        self.wfile.write(b'data: {"done":true}\n\ndata: [DONE]\n\n')
                    except OSError:
                        pass
                    finally:
                        job.finished.set()

        backend = self.backend = ThreadingHTTPServer(("localhost", 0), Backend)
        backend.jobs = []
        backend.engine = threading.Lock()
        server = self.server = ThreadingHTTPServer(("localhost", 0), front.MuseHTTPHandler)
        server.muse_state = front.MuseFrontendState(
            "", "muse", "localhost", backend.server_port, "", "medium", 0.0
        )
        server.muse_state.tokenizer = RecordingByteTokenizer()
        for s in (backend, server):
            threading.Thread(target=s.serve_forever, args=(0.01,), daemon=True).start()
            self.addCleanup(s.server_close)
            self.addCleanup(s.shutdown)

    def submit(self, path, text=TEXT, stream=False):
        job = http.client.HTTPConnection("localhost", self.server.server_port, timeout=5)
        self.addCleanup(job.close)
        job.text = text
        job.sent = 0
        for name in ("arrived", "started", "prompt", "proceed", "answer", "finished"):
            setattr(job, name, threading.Event())
        self.addCleanup(job.proceed.set)
        self.backend.jobs.append(job)
        job.request("POST", "/v1/" + path, json.dumps(dict(ROUTES[path], stream=stream, max_tokens=128)))
        self.assertTrue(job.arrived.wait(2))
        return job

    def complete(self, job):
        reply = job.getresponse()
        self.assertEqual(reply.status, 200)
        self.assertIn(job.text, json.dumps(json.loads(reply.read())))
        self.assertTrue(job.finished.wait(2))

    def test_queued_streams(self):
        for path in ROUTES:
            with self.subTest(path=path):
                busy = self.submit("completions", "busy")
                self.assertTrue(busy.prompt.wait(2))
                gone = self.submit(path, stream=True)
                reply = gone.getresponse()
                self.assertEqual(reply.status, 200)
                reply.close()

                # A client that only finished writing should still get the stream.
                live = self.submit(path, stream=True)
                live.sock.shutdown(socket.SHUT_WR)
                gone.proceed.set()
                live.proceed.set()
                deadline = time.monotonic() + 1
                while self.server.muse_state.backend.active_prefills > 2 and time.monotonic() < deadline:
                    time.sleep(0.01)
                busy.proceed.set()
                self.complete(busy)
                data = live.getresponse().read()
                self.assertTrue(gone.finished.wait(2))
                self.assertFalse(gone.started.is_set())
                self.assertTrue(live.started.is_set())
                end = {"messages": b"message_stop", "responses": b"response.completed"}.get(path, b"[DONE]")
                self.assertIn(end, data)
                for line in data.splitlines():
                    self.assertTrue(not line or line.startswith((b":", b"event: ", b"data: ")), line)
                self.assertEqual(self.server.muse_state.backend.active_prefills, 0)

    def test_reader(self):
        for path in ROUTES:
            for phase in ("queued", "prompt", "answer"):
                for keep_reading in (False, True):
                    with self.subTest(path=path, phase=phase, keep_reading=keep_reading):
                        if phase == "queued":
                            other = self.submit("completions", "second reply" * 2)
                            self.assertTrue(other.prompt.wait(2))
                        job = self.submit(path)
                        if phase != "queued":
                            self.assertTrue(job.prompt.wait(2))
                            other = self.submit("completions", "second reply" * 2)
                        if phase == "answer":
                            job.proceed.set()
                            self.assertTrue(job.answer.wait(2))
                        if keep_reading:
                            job.sock.shutdown(socket.SHUT_WR)
                        else:
                            job.close()
                        health = http.client.HTTPConnection("localhost", self.server.server_port, timeout=1)
                        self.addCleanup(health.close)
                        health.request("GET", "/health")
                        self.assertEqual(json.loads(health.getresponse().read())["status"], "ok")
                        job.proceed.set()
                        other.proceed.set()
                        self.complete(other)
                        if keep_reading:
                            self.complete(job)
                        else:
                            self.assertTrue(job.finished.wait(2))
                            if phase == "queued":
                                self.assertFalse(job.started.is_set())
                            self.assertLess(job.sent, len(chat_tokens(TEXT)))
                        self.assertEqual(self.server.muse_state.backend.active_prefills, 0)


if __name__ == "__main__":
    unittest.main()
