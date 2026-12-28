"""The in-place 16x16 inverse in the KDA prefill: no lane may write its number before the others have read the old one.

Runs that loop from the real kernel with one CPU thread per lane and checks the inverse. Between two syncs the lanes
take turns, first in rising and then in falling order, so a missing sync gives wrong numbers every time.
"""
import pathlib
import subprocess
import tempfile

SRC = (pathlib.Path(__file__).parents[1] / "src/kernels/ling33_kda.cu").read_text()
MAIN = r"""
#include <pthread.h>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>
constexpr int kKdaBT = 16;
static float s_T[256], A[256];
static pthread_barrier_t bar;
static std::atomic<int> turn;
static thread_local int place;
static void wait_turn() { while (turn != place) std::this_thread::yield(); }
static void __syncwarp(uint32_t) {
    ++turn;
    if (pthread_barrier_wait(&bar)) turn = 0;
    pthread_barrier_wait(&bar);
    wait_turn();
}
static void lane(int d, int bt) {
%s
}
int main() {
    int bad = 0;
    for (bool falling : {false, true}) for (int bt : {3, 16}) {
        for (int r = 0; r < 16; ++r)
            for (int c = 0; c < 16; ++c) A[r * 16 + c] = s_T[r * 16 + c] = r == c ? 1.0f : (c < r ? 0.01f * ((r * 7 + c * 3) %% 11 - 5) : 0.0f);
        pthread_barrier_init(&bar, nullptr, 16);
        turn = 0;
        std::vector<std::thread> t;
        for (int d = 0; d < 16; ++d) t.emplace_back([=] {
            place = falling ? 15 - d : d;
            wait_turn();
            lane(d, bt);
            ++turn;
        });
        for (auto& x : t) x.join();
        // The kernel keeps A's sign: A holds minus the lower part of the matrix it inverts.
        for (int r = 0; r < bt; ++r)
            for (int c = 0; c <= r; ++c) {
                float sum = s_T[r * 16 + c];
                for (int m = c; m < r; ++m) sum -= A[r * 16 + m] * s_T[m * 16 + c];
                if (std::fabs(sum - (r == c ? 1.0f : 0.0f)) > 1e-5f) ++bad;
            }
    }
    std::printf("wrong numbers: %%d\n", bad);
    return bad ? 1 : 0;
}
"""


def test_kda_inverse_order():
    step = SRC[SRC.index("// Step 3: Invert 16x16"):]
    step = step[:step.index("__syncthreads();")]
    with tempfile.TemporaryDirectory() as tmp:
        cpp, exe = pathlib.Path(tmp, "t.cpp"), pathlib.Path(tmp, "t")
        cpp.write_text(MAIN % step)
        subprocess.run(["g++", "-std=c++17", "-O1", "-pthread", cpp, "-o", exe], check=True)
        run = subprocess.run([exe], capture_output=True, text=True, timeout=60)
        assert run.returncode == 0, run.stdout + run.stderr[:2000]


if __name__ == "__main__":
    test_kda_inverse_order()
