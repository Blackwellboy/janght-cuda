"""Exercise the real Ling HTTP server and tokenizer with scripted tokens on CPU."""
from contextlib import contextmanager
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
EOS = 156895
SPECIAL = {"<|role_end|>": EOS, "<tool_call>": 156896, "</tool_call>": 156897,
           "<think>": 156903, "</think>": 156904}
_tmp = tempfile.TemporaryDirectory()
TMP = Path(_tmp.name)


def compile_cpp(exe, *sources):
    for name, decl in {"cuda_runtime": "using cudaStream_t = void*;",
                       "cuda_bf16": "struct __nv_bfloat16 {};",
                       "cuda_fp16": "", "cublas_v2": "using cublasHandle_t = void*;",
                       "cublasLt": "using cublasLtHandle_t = void*;"}.items():
        (TMP / (name + ".h")).write_text("#pragma once\n" + decl + "\n")
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-pthread", "-DLING33_WITH_CUDA=1",
                    "-I", TMP, "-I", ROOT / "include", *sources, "-o", exe], check=True)


def build():
    exe = TMP / "serve"
    if not exe.exists():
        compile_cpp(exe, ROOT / "src/server/ling33_server.cpp",
                    ROOT / "src/server/ling33_tokenizer.cpp", ROOT / "tests/fake_engine.cpp")
    return exe


class Server:
    def __init__(self, path, port):
        self.path, self.port = path, port

    def request(self, route, body=None, *, expected_status=200):
        c = http.client.HTTPConnection("localhost", self.port, timeout=5)
        try:
            c.request("GET" if body is None else "POST", route, None if body is None else json.dumps(body))
            r = c.getresponse()
            raw = r.read()
            assert r.status == expected_status, (r.status, raw)
            if r.getheader("Content-Type") == "text/event-stream":
                return [json.loads(s[6:]) for s in raw.splitlines()
                        if s.startswith(b"data: ") and s != b"data: [DONE]"]
            return json.loads(raw)
        finally:
            c.close()

    def prompts(self):
        special = {v: k.encode() for k, v in SPECIAL.items()}
        return [b"".join(special[i] if i in special else bytes([i]) for i in map(int, row.split())).decode()
                for row in (self.path / "prompts").read_text().splitlines()]


@contextmanager
def server(*replies, merges=(), generation=None, separate_tokenizer=False, options=()):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        keep = {*range(33, 127), *range(161, 173), *range(174, 256)}
        extra = iter(range(256, 512))
        vocab = {chr(b if b in keep else next(extra)): b for b in range(256)}
        for a, b in merges:
            vocab[a + b] = len(vocab)
        added = [dict(id=i, content=t, special=True) for t, i in SPECIAL.items()]
        (path / "tokenizer.json").write_text(json.dumps(dict(added_tokens=added, model=dict(vocab=vocab, merges=merges))))
        (path / "replies").write_text("".join(" ".join(map(str, row)) + "\n" for row in replies))
        if generation is not None:
            (path / "generation_config.json").write_text(json.dumps(generation))
        args = []
        if separate_tokenizer:
            tok = path / "tokens"
            tok.mkdir()
            (path / "tokenizer.json").rename(tok / "tokenizer.json")
            (tok / "generation_config.json").write_text('{"temperature": 0.125}')
            args = ["--tokenizer", tok]
        host = socket.gethostbyname("localhost")
        with socket.socket() as s:
            s.bind((host, 0))
            port = s.getsockname()[1]
        proc = subprocess.Popen([build(), "--pack", path, *args, "--host", host, "--port", str(port), "--sse-pace-ms", "0", *options])
        try:
            srv = Server(path, port)
            srv.proc = proc
            for _ in range(100):
                try:
                    srv.request("/health")
                    break
                except ConnectionRefusedError:
                    assert proc.poll() is None
                    time.sleep(0.03)
            else:
                raise RuntimeError("server did not start")
            yield srv
        finally:
            proc.terminate()
            proc.wait(timeout=5)
