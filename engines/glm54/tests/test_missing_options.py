"""Run both command lines on the CPU. Stop at engine open or bind."""
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def test_missing_options():
    with tempfile.TemporaryDirectory() as tmp:
        tok = Path(tmp) / "tokenizer.json"
        tok.write_text('{"model":{"vocab":{"a":0},"merges":[]}}')
        mock = Path(tmp) / "mock.cpp"
        mock.write_text(r'''
#include "glm54_capi.h"
#include <cstdio>
#include <netinet/in.h>
int glm54_engine_open(const glm54_config_t* c, glm54_engine_t**) {
    std::printf("rank=%u world=%u ctx=%u\n", c->rank, c->world_size, c->max_ctx_len);
    return 0;
}
void glm54_engine_close(glm54_engine_t*) {}
int glm54_engine_worker_loop(glm54_engine_t*) { return 0; }
int glm54_engine_generate(glm54_engine_t*, const int32_t*, size_t, const glm54_sample_params_t*,
                          glm54_token_cb_t, void*, glm54_gen_stats_t*) { return 0; }
int glm54_engine_generate_constrained(glm54_engine_t*, const int32_t*, size_t, const glm54_sample_params_t*,
    glm54_token_cb_t, void*, glm54_logit_mask_cb_t, void*, glm54_gen_stats_t*) { return 0; }
extern "C" int __wrap_bind(int, const sockaddr* a, socklen_t) {
    std::printf("port=%u\n", ntohs(reinterpret_cast<const sockaddr_in*>(a)->sin_port));
    return -1;
}
''')
        for source, args, options, expected in (
            ("serve/glm54_serve.cpp", ["--tokenizer", tok, "--host", "localhost"],
             ["--port", "--host", "--tokenizer", "--model-name"], "rank=0 world=4 ctx=16384\nport=8080"),
            ("src/worker/glm54_worker.cpp", ["--peers", "mock"],
             ["--rank", "--world-size"], "rank=1 world=4 ctx=16384"),
        ):
            exe = Path(tmp) / "command"
            subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-pthread", "-I", ROOT / "include",
                            ROOT / source, mock, "-Wl,--wrap=bind", "-o", exe], check=True)

            def run(*extra):
                return subprocess.run([exe, "--pack", "tiny", *args, *extra], capture_output=True, text=True, timeout=5)

            assert expected in run().stdout
            assert "ctx=512" in run("--max-ctx", "512", "--mtp", "0", "--no-graphs").stdout
            if "--port" in options:
                assert "port=8123" in run("--port", "8123").stdout
            else:
                assert "rank=2 world=4" in run("--world-size", "4", "--rank", "2").stdout
            for option in options + ["--pack", "--peers", "--tp", "--max-ctx", "--mtp", "--verbs", "--dflash2"]:
                r = run(option)
                assert r.returncode == 1 and option in r.stderr and "rank=" not in r.stdout, (option, r)


if __name__ == "__main__":
    test_missing_options()
