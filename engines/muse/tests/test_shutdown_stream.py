"""Stop the real front end while its scripted backend is still producing text."""
import http.client
import json
from pathlib import Path
import socket
import subprocess
import sys
import unittest

FRONT = """
from test_agent_apis import front, chat_tokens
import time

def slow_answer(*args):
    for token in chat_tokens("Hi there"):
        yield "token", token
        if token == ord("i"):
            time.sleep(5)

front.MuseBackendClient.stream_tokens = slow_answer
front.main()
"""


class ShutdownTest(unittest.TestCase):
    def test_shutdown_mid_stream(self):
        chat = {"messages": [{"role": "user", "content": "Hi"}]}
        for route, body in (("chat/completions", chat), ("completions", {"prompt": "Hi"}),
                            ("messages", chat), ("responses", {"input": "Hi"})):
            with self.subTest(route=route):
                with socket.socket() as s:
                    s.bind(("localhost", 0))
                    port = s.getsockname()[1]
                args = [sys.executable, "-c", FRONT, "--model-dir", "tiny", "--host", "localhost",
                        "--port", str(port), "--api-key", ""]
                with subprocess.Popen(args, cwd=Path(__file__).parent, stdout=subprocess.PIPE) as proc:
                    c = http.client.HTTPConnection("localhost", port, timeout=5)
                    try:
                        self.assertIn(b"Ready", proc.stdout.readline())
                        c.request("POST", "/v1/" + route, json.dumps(dict(body, stream=True, max_tokens=16)))
                        with c.getresponse() as r:
                            self.assertEqual(r.status, 200)
                            while True:
                                line = r.readline()
                                self.assertTrue(line)
                                if b'"H"' in line:
                                    break
                            proc.terminate()
                            with self.assertRaises(http.client.IncompleteRead):
                                r.read()
                            self.assertEqual(proc.wait(timeout=3), 0)
                    finally:
                        c.close()
                        if proc.poll() is None:
                            proc.kill()


if __name__ == "__main__":
    unittest.main()
