"""Send seeds through both HTTP servers to a CPU engine that spells out the seed."""
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import unittest

import test_request_params

ROOT = Path(__file__).resolve().parents[1]
STUB = r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "muse_server.cpp"
namespace muse {
MuseEngine::~MuseEngine() { std::_Exit(0); }
bool MuseEngine::init(const EngineOptions&, std::string*) { return true; }
void MuseEngine::clear_kv_cache() {}
bool comm::DirectComm::alive() const { return true; }
bool MuseEngine::generate(const std::vector<int32_t>&, const SamplingParams& sp, GenerateResult& r,
                          TokenCallback cb, std::string*) {
    for (char c : std::to_string(sp.seed)) {
        r.tokens.push_back(c);
        if (cb && !cb(c, false)) break;
    }
    return true;
}
}
"""


class SamplingSeed(test_request_params.FrontEndCase):
    def test_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "server"
            subprocess.run(["g++", "-std=c++17", "-pthread", "-I", ROOT / "src", "-I", ROOT / "include",
                            "-I", Path(os.getenv("CUDA_HOME", "/usr/local/cuda")) / "include",
                            "-x", "c++", "-", "-o", exe], text=True, input=STUB, check=True)
            backend = self.front.muse_state.backend
            with socket.socket() as sock:
                sock.bind((backend.host, 0))
                backend.port = sock.getsockname()[1]
            with subprocess.Popen([exe, "--model", tmp, "--port", str(backend.port)],
                                  text=True, stdout=subprocess.PIPE) as proc:
                try:
                    self.assertIn("Listening", proc.stdout.readline())
                    for seed in (17, 0, 2**53, 2**53 + 1, -1, 2**64 - 1, 2**53 + 1):
                        body = dict(prompt="hi", temperature=0.8, seed=seed)
                        status, raw = self.post("/v1/completions", body)
                        self.assertEqual(status, 200, raw)
                        self.assertEqual(json.loads(raw)["choices"][0]["text"], str(seed % 2**64))
                finally:
                    proc.terminate()


if __name__ == "__main__":
    unittest.main()
