"""CPU only: when the first GPU can't load its part of the model, a PCIe start on 2 or 4 GPUs ends with the error and doesn't hang.

Runs the real janght_engine_open() from ds41j_engine.cu and the real barrier from ds41j_comm.cpp, with stand-ins for the engine."""
import os, re, subprocess, tempfile

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../src")
ENGINE = open(os.path.join(SRC, "model/ds41j_engine.cu")).read()
COMM = open(os.path.join(SRC, "comm/ds41j_comm.cpp")).read()


def cut(text, first):
    start = text.index(first)
    return text[start:text.index("\n}", start) + 2] + "\n"


CODE = r"""
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
enum janght_rc_t { JANGHT_OK, JANGHT_ERR_BAD_ARG, JANGHT_ERR_INTERNAL };
struct janght_config_t { uint32_t world_size, rank, enable_vision; const char *peers, *pack_path; };
static int bad_rank;
namespace ds41j {
namespace comm {
static void cpu_relax() { std::this_thread::yield(); }
struct PcieCommGroup {
    int world_size = 1;
    std::atomic<bool> ctrl_aborted{false};
    std::atomic<uint64_t> bar_epoch{0}, bar_arrival{0};
    std::mutex ctrl_mu; std::condition_variable ctrl_cv;
    bool init(int w, const int*, std::string*) { world_size = w; return true; }
    void destroy() {}
    void abort();
    bool host_barrier();
};
BARRIER
}
struct Engine {
    comm::PcieCommGroup* group = nullptr;
    janght_rc_t init(const janght_config_t& cfg, int, comm::PcieCommGroup* g) {
        group = g;
        if (static_cast<int>(cfg.rank) == bad_rank) return JANGHT_ERR_INTERNAL;   // e.g. not enough memory for the pack
        if (g) g->host_barrier();                                                // register_kv_pool() waits here for all GPUs
        return JANGHT_OK;
    }
    void run_worker_loop() { while (!group->ctrl_aborted) std::this_thread::yield(); }
    void destroy() {}
};
static bool is_local_pcie_peers(const char*) { return true; }
static std::vector<int> parse_pcie_device_ids(const char*, int w) { return std::vector<int>(w); }
static std::string resolve_rank_pack_path(const std::string& p, int) { return p; }
static bool file_readable(const std::string&) { return true; }
}
OPEN
int main(int, char** argv) {
    bad_rank = std::atoi(argv[2]);
    janght_config_t cfg{static_cast<uint32_t>(std::atoi(argv[1])), 0, 0, "local", "pack"};
    janght_engine_t* e = nullptr;
    const janght_rc_t rc = janght_engine_open(&cfg, &e);
    if (bad_rank < 0) {
        const bool ok = rc == JANGHT_OK && e;
        if (e) { e->pcie_group->abort(); for (auto& t : e->worker_threads) t.join(); delete e; }
        return !ok;
    }
    return rc != JANGHT_ERR_INTERNAL || e;
}
""".replace("BARRIER", cut(COMM, "void PcieCommGroup::abort()") + cut(COMM, "bool PcieCommGroup::host_barrier()")).replace(
    "OPEN", "using janght_engine_t = struct janght_engine;\n" + cut(ENGINE, "struct janght_engine {")[:-1] + ";\n" + cut(ENGINE, "janght_rc_t janght_engine_open("))

with tempfile.TemporaryDirectory() as d:
    src, exe = os.path.join(d, "t.cpp"), os.path.join(d, "t")
    open(src, "w").write(CODE)
    subprocess.run(["g++", "-std=c++17", "-O1", "-w", "-pthread", src, "-o", exe], check=True)
    failed = 0
    for gpus in (2, 4):
        for bad in (-1, 0, 1):
            try: ok = subprocess.run([exe, str(gpus), str(bad)], timeout=10).returncode == 0; what = "ended"
            except subprocess.TimeoutExpired: ok, what = False, "hung"
            print(f"{'ok' if ok else 'FAIL'}: {gpus} GPUs, {'all load' if bad < 0 else f'GPU {bad} fails to load'}: {what}")
            failed += not ok
    raise SystemExit(failed != 0)
