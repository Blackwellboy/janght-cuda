"""An automation must be able to rely on hy41spark status after stop or a crash."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import socket
import subprocess
import threading
import unittest


class TestLocalStatus(unittest.TestCase):
    def test_status(self):
        script = Path(__file__).resolve().parents[1] / "scripts/hy41spark"

        def check(port):
            return subprocess.run(["bash", str(script), "status", "--port", str(port)],
                                  capture_output=True, text=True, timeout=8)

        with socket.socket() as missing:
            missing.bind(("localhost", 0))
            with self.subTest(case="not listening"):
                self.assertNotEqual(check(missing.getsockname()[1]).returncode, 0)

        class Health(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(self.server.code if self.path == "/health" else 404)
                self.end_headers()
                self.wfile.write(self.server.body)

            def log_message(self, *_):
                pass

        with ThreadingHTTPServer(("localhost", 0), Health) as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            try:
                for code, body, ok in [(200, b'{"status":"ok"}', True),
                                       (503, b'{"status":"error"}', False),
                                       (200, b"other service", False)]:
                    with self.subTest(code=code, body=body):
                        server.code, server.body = code, body
                        r = check(server.server_port)
                        self.assertEqual(r.returncode == 0, ok)
                        if ok:
                            self.assertEqual(r.stdout.strip(), body.decode())
            finally:
                server.shutdown()
                thread.join()


if __name__ == "__main__":
    unittest.main()
