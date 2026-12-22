# Fail together on a broken four-rank transport

CPU-only checks of how the four Sparks stop together when one of them fails. No GPU, NIC or network is needed.

## Failure contract from source

* Four-process RoCE only. Before TCP bootstrap each rank starts a monotonic watchdog. It spans the hello and rail negotiation (240 s). There is a separate 30 min limit after communications setup through weight loading and the engine's last startup barrier. Workers have 1 s grace. The pending bit mask identifies missing hello ranks and incomplete contributions. The gather polls all peers and never consumes bytes of a later operation. A local stall outside a gather may have an empty mask.
* The first opcode byte may wait indefinitely while healthy and idle. A partial opcode or payload gets a 60 s deadline, the same as the mesh wait per active TCP transfer. Lost links break the group even during compute. Four-rank monitoring is mandatory. The existing optional pair watcher remains in place. The watchdog polls every 50 ms with twenty closed observations (1 s) for normal shutdown to drain. Linux keepalive and TCP_USER_TIMEOUT request detection of a vanished host in roughly 13 s. Scheduling, network loss or uninterruptible I/O preclude a hard wall guarantee. The mesh wait limit is 60 s. A stalled process whose OS still acknowledges TCP on an idle link is distinct from a dropped link.
* On terminal errors each surviving rank shuts down its own connected sockets first, then exits 70 as in the existing fault watcher. Rank zero propagates a lost worker to its siblings. Emergency exit skips destructors and cannot flush pending replies or guarantee completion of already issued GPU work. No stale process IDs, signals to unrelated jobs or background restarts. Ordinary shutdown disarms monitoring and follows the original path.
* A distributed operation may already have reached one worker. Failed control transfers, gather, proxy and RDMA errors terminate the group, including formerly unchecked callers. This does not implement atomic delivery. TP4 suppresses the raw peer copy on failure and the head checks the ring fault before returning a step. Failed runtime refill poisons the mesh. Opening a candidate rail can still fail before consensus without poisoning the fallback.
* Inspect `src/comm/ds41j_tp4_guard.h`, `ds41j_comm.cpp` at `tcp_star_connect`, `tcp_allgather`, `bcast_ctrl`, `recv_op` and proxy completion, `ds41j_comm_mesh.h` at `wait_rails`, `ds41j_comm_kernels.cu` at the raw exchange and `src/model/ds41j_engine.cu` at load and step return. The two-rank raw kernel uses a separate template instantiation with the original barrier. No new thread, protocol or deadline for TP1, TP2 or PCIe.

## Local Linux validation

From `engines/ds41j` with Python 3, g++ and CUDA headers. To also compare against the transport before this change, set `DS41J_GUARD_BASE` to a git ref of it (for example the commit before this one); without it, `check.py` tests only the current source.

```bash
set -e
timeout 85 python3 tests/tp4_guard/check.py
timeout 60 python3 tests/tp4_guard/refill.py
timeout 30 python3 tests/tp4_guard/copy.py
d=$(mktemp -d)
for n in order divergence; do
  timeout 45 g++ -std=c++20 -O2 -pthread -Itests/mock_verbs -Iinclude -Isrc/comm \
    -I/usr/local/cuda/include tests/test_mesh_$n.cpp -o "$d/$n"
  timeout 70 "$d/$n"
done
```

**Measured.** Four separate CPU processes, inherited local socketpairs and real host communication methods. No listener. The injected rank exits 17. Every survivor must exit 70 within the 4.5 s test budget. The 600 ms test startup clock identified worker 1 after its one-byte contribution. A closed rank 3 behind that partial worker was reported separately. The 400 ms partial-operation clock did not fire on an idle 950 ms connection. All four simulated NICs returned unhealthy on forced runtime refill failure in three repeats. Scalar emulation checked the successful and faulted raw copy. TP1 local calls and TP2 4,096 ordered messages with 64 barriers passed on both versions.

**Limits.** The mocks do not validate TCP keepalive negotiation, NIC timing, GPU ordering, actual load duration, GPU resource reclamation or TP1/TP2 inference parity. Three changed translation units cross-compiled for ARM64 with CUDA 13.2 and sm_121a. No linking or device runs. Before unattended operation check a disposable group with an external deadline. Require the silent worker ID, no surviving processes after worker loss and no completed response from a failed collective. Separately compare healthy and graceful shutdown against the version before this change.
