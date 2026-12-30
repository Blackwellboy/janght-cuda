"""Build the real hy41 server and tokenizer against fake_engine.cpp and talk to them. No GPU needed."""
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
BOS, EOS = 120000, 120025
SPECIAL = {
    "<\uff5chy_start:opensource\uff5c>": 120001,
    "<\uff5chy_middle:opensource\uff5c>": 120003,
    "<\uff5chy_end:opensource\uff5c>": EOS,
    "<\uff5creasoning_mode:opensource\uff5c>": 120004,
    "<think:opensource>": 120005,
    "</think:opensource>": 120006,
}
THINK_END = SPECIAL["</think:opensource>"]
_dir = tempfile.TemporaryDirectory()
TMP = Path(_dir.name)


def byte_chars():
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    extra = iter(range(256, 512))
    return [chr(b) if b in keep else chr(next(extra)) for b in range(256)]


def write_tokenizer(path, merges=()):
    """Token id == byte value for 0..255, then one id for each merge."""
    vocab = {c: b for b, c in enumerate(byte_chars())}
    for a, b in merges:
        vocab.setdefault(a + b, len(vocab))
    added = [{"id": i, "content": t, "special": True} for t, i in SPECIAL.items()]
    path.write_text(json.dumps({"added_tokens": added, "model": {"vocab": vocab, "merges": [list(m) for m in merges]}}))
    return vocab


def compile_cpp(out, *sources):
    stub = TMP / "stub"
    stub.mkdir(exist_ok=True)
    (stub / "cuda_runtime.h").write_text("#pragma once\ntypedef struct CUstream_st* cudaStream_t;\ntypedef struct CUevent_st* cudaEvent_t;\nstruct float2 { float x, y; };\n")
    (stub / "cuda_bf16.h").write_text("#pragma once\nstruct __nv_bfloat16 { unsigned short x; };\n")
    (stub / "cublas_v2.h").write_text("#pragma once\ntypedef struct cublasContext* cublasHandle_t;\n")
    (stub / "cublasLt.h").write_text("#pragma once\n#include \"cublas_v2.h\"\ntypedef struct cublasLtContext* cublasLtHandle_t;\n")
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-O2", "-DHY41_WITH_CUDA=1", f"-I{ROOT / 'include'}",
                    f"-I{stub}", *map(str, sources), "-o", str(out), "-pthread"], check=True)
    return out


class Server:
    """replies: one list of token ids per request (the last one repeats)."""
    binary = None

    def __init__(self, *replies, args=(), delay_ms=0):
        if Server.binary is None:
            Server.binary = compile_cpp(TMP / "serve", ROOT / "src/server/hy41_server.cpp",
                                        ROOT / "src/server/hy41_tokenizer.cpp", ROOT / "src/server/hy41_image.cpp",
                                        ROOT / "tests/fake_engine.cpp")
        write_tokenizer(TMP / "tokenizer.json")
        self.prompts_file = TMP / "prompts"
        self.prompts_file.write_text("")
        (TMP / "reply").write_text("\n".join(" ".join(map(str, r)) for r in replies) + "\n")
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        env = dict(os.environ, FAKE_REPLY=str(TMP / "reply"), FAKE_PROMPTS=str(self.prompts_file))
        if delay_ms:
            env["FAKE_DELAY_MS"] = str(delay_ms)
        self.proc = subprocess.Popen([str(Server.binary), "--pack", str(TMP), "--port", str(self.port), *args],
                                     env=env, stderr=subprocess.DEVNULL)

    def __enter__(self):
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", self.port), 1).close()
                return self
            except OSError:
                time.sleep(0.05)
        raise RuntimeError("server did not start")

    def __exit__(self, *_):
        self.proc.kill()
        self.proc.wait()

    def request(self, path, body=None, timeout=10):
        """Returns (status, raw bytes). body: dict, or bytes sent as they are."""
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            if isinstance(body, dict):
                body = json.dumps(body).encode()
            c.request("GET" if body is None else "POST", path, body, {"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, r.read()
        finally:
            c.close()

    def post(self, path, body):
        status, raw = self.request(path, body)
        assert status == 200, (status, raw)
        return json.loads(raw)

    def stream(self, path, body):
        """The JSON of every SSE data line."""
        status, raw = self.request(path, dict(body, stream=True))
        assert status == 200, (status, raw)
        lines = [l[6:] for l in raw.split(b"\n") if l.startswith(b"data: ")]
        return [json.loads(l) for l in lines if l != b"[DONE]"]

    def prompts(self):
        """The text of every prompt the engine was given."""
        names = {i: t.encode() for t, i in SPECIAL.items()}
        return [b"".join(names.get(i) or (bytes([i]) if i < 256 else b"?") for i in map(int, line.split())).decode()
                for line in self.prompts_file.read_text().splitlines()]


def run(module):
    for name, fn in list(module.items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
