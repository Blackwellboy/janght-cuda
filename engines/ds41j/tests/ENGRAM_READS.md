# Engram read failures

Run `python3 -B tests/test_engram_reads.py` in the engine directory on Linux with g++, Python 3 and the build headers. Set CUDA_HOME if needed. This runs the host reader on synthetic tables with injected pread results and simulated ring completions. The rank test compiles the actual five packet checks, the sampler layouts and the publication guard against a mock transport.

## Read and publication rules

* A missed row needs 256 weight bytes and eight scale bytes unless scales are resident. Missing alignment padding is harmless. A shared block must reach the end of the last requested row. Complete short reads on the buffered descriptor, bound retries after interruptions and handle partial submissions. Retire a failed ring rather than reuse buffers that may still be in flight.
* A selected table with a short declared payload blocks startup. The existing table negotiation rejects older reader protocols. Deploy the matching launcher, server, library and workers together. File length alone does not verify content.
* Generation reuses the first actual sample message after the required layer 1 and layer 14 reads. The first word ID is nonnegative. A filter list length is nonnegative or -1. Prompt scoring initializes its padding to zero. On failure alone, put INT32_MIN in the corresponding field of row zero after the existing GPU fence. Every rank checks it before using any words, choosing a fallback path or accepting scores. This covers ordinary and filtered sampling, the small-gather fallback and scoring. A filtered fallback after a checked packet uses the same logits. There is no table fetch between these passes.
* No added bytes, network exchanges or device waits. There is a local flag read and a check of one field per rank. A CPU simulation cannot price these branches on a Spark. Each simulated exchange checks the original width and healthy contents.
* A prompt chunk without logits has no sample message. A failed required read then stops the reader before host-to-device copy or checkpointing. Its peers see loss of the reader. An exchange failure also stops the engine. Neither path waits for a new status message. A read ahead for a later chunk is never evidence against an already completed earlier answer. A fault stays latched for the next use. A single rank rejects locally.
* A detected error invalidates the entire batch. Discard partial streamed text, inspect storage and restart every rank together. A disconnected peer may need operator cleanup. This does not bound a storage call that never returns or guarantee a particular peer timeout.

## Before use

Use a separate approved test installation. Compare ordinary and cached generation, a filtered request and prompt scores against a healthy reference. Verify that an intentionally truncated **disposable** test file prevents startup. For runtime failure use a scratch-only injector on one reader at a time. Reject a completed answer or score from the affected request. Check the rank log and that a clean restart restores correct output. Never alter live or shared tables. No device or live transport was used for the host tests.
