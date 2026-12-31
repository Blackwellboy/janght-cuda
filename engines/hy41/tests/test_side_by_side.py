"""Replies with slots for several requests at once: stop texts end them, and clients can leave. CPU only."""
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import os
import socket
import time
from unittest import mock

from cpu_server import EOS, ROOT, THINK_END, TMP, Server, compile_cpp, run
from test_concurrent_clients import send_only

LOOK = {"type": "object", "properties": {}}
ROUTES = {
    "/v1/chat/completions": ({"messages": [{"role": "user", "content": "Count."}]}, {"type": "function", "function": {"name": "look", "parameters": LOOK}}),
    "/v1/completions": ({"prompt": "Count."}, None),
    "/v1/messages": ({"messages": [{"role": "user", "content": "Count."}]}, {"name": "look", "input_schema": LOOK}),
    "/v1/responses": ({"input": "Count."}, {"type": "function", "name": "look", "parameters": LOOK}),
}
COUNT = b"one two three four five six"
CHAT = "/v1/chat/completions"
SHORT = dict(messages=[dict(role="user", content="Briefly.")], reasoning_effort="no_think")
LONG = dict(SHORT, messages=[dict(role="user", content="x" * 16250)])  # 79 tokens left
STEPS = TMP / "steps"


def text_of(path, value):
    """The answer in a whole reply or in the events of a stream."""
    if isinstance(value, list):
        if "chat" in path:
            return "".join(c["delta"].get("content") or "" for e in value for c in e["choices"])
        if "responses" in path:
            return value[-1]["response"]["output_text"]
        if "messages" in path:
            return "".join(e["delta"].get("text", "") for e in value if e["type"] == "content_block_delta")
        return "".join(c["text"] for e in value for c in e["choices"])
    if "messages" in path:
        return "".join(b.get("text", "") for b in value["content"])
    return value["output_text"] if "responses" in path else (
        value["choices"][0]["message"]["content"] if "chat" in path else value["choices"][0]["text"])


def slots(*replies, **kw):
    with mock.patch.dict(os.environ, FAKE_SLOTS="4"):
        return Server(*replies, **kw)


def test_stop_text():
    stop = {"stop": [" five"], "stop_sequences": [" five"], "max_tokens": 100, "temperature": 0}
    for path, (ask, tool) in ROUTES.items():
        for body in [dict(ask, **stop)] + ([dict(ask, tools=[tool], **stop)] if tool else []):
            reply = [*([] if "/completions" in path and "chat" not in path else [THINK_END]), *COUNT, EOS]
            with slots(reply, delay_ms=3) as s, ThreadPoolExecutor(3) as pool:
                for stream in False, True:
                    send = s.stream if stream else s.post
                    # Alone, then three at once.
                    replies = [send(path, body), *pool.map(lambda _: send(path, body), range(3))]
                    for r in replies:
                        assert text_of(path, r) == "one two three four", (path, stream, "tools" in body, r)


def wait_for(check):
    for _ in range(1000):
        if check():
            return
        time.sleep(.002)
    raise AssertionError("request did not reach the expected step")


def test_prompt_fits_but_reply_needs_more_room():
    answer = COUNT * 6
    with slots([*answer, EOS], delay_ms=2) as s, ThreadPoolExecutor(2) as pool:
        solo = s.post(CHAT, LONG)
        n = solo["usage"]["prompt_tokens"]
        assert n + 2 < 16384 < n + len(answer)
        assert text_of(CHAT, solo) == answer.decode()
        for first, second in [(LONG, SHORT), (SHORT, LONG)]:
            s.prompts_file.write_text("")
            pending = pool.submit(s.stream, CHAT, first)
            wait_for(lambda: s.prompts_file.stat().st_size)
            assert not pending.done()
            whole = s.post(CHAT, second)
            events = pending.result()
            prompts = s.prompts_file.read_text().splitlines()
            assert len(prompts) == 2
            for reply, prompt in zip((events, whole), prompts):
                text = text_of(CHAT, reply)
                assert text == answer.decode(), (len(text), len(answer))
                last = reply[-1] if isinstance(reply, list) else reply
                assert last["choices"][0]["finish_reason"] == "stop"
                assert last["usage"]["prompt_tokens"] == len(prompt.split())
                assert last["usage"]["completion_tokens"] == len(answer) + 1


def test_shared_steps_and_two_full_slots():
    # Widths of real batch steps, with a zero for each restore into the full context.
    for ask in (dict(SHORT, max_tokens=32000), dict(SHORT, max_tokens=-1), LONG):
        STEPS.write_text("")
        first, second = b"a" * 120, b"b" * 99
        with mock.patch.dict(os.environ, FAKE_STEPS=str(STEPS)), \
                slots([*first, EOS], [*second, EOS], delay_ms=3) as s, ThreadPoolExecutor(1) as pool:
            pending = pool.submit(s.stream, CHAT, ask)
            wait_for(lambda: s.prompts_file.stat().st_size)
            whole = s.post(CHAT, ask)
            assert text_of(CHAT, whole) == second.decode()
            assert text_of(CHAT, pending.result()) == first.decode()
            steps = STEPS.read_text().split()
            assert steps.count("2") > 0, "the replies never shared a batch step"
            assert steps.count("0") == (2 if ask is LONG else 0)


def test_thought_and_stop_across_slot_limit():
    # Both slots fill. The first end token should close the thought. In the
    # other reply, EN fits in the slot, and D is the first token after it.
    thought = [*b"r" * 100, EOS, *b"ok", EOS]
    stopped = [*b"x" * 77, *b"ENDignored", EOS]
    with slots(thought, stopped, delay_ms=3) as s, ThreadPoolExecutor(1) as pool:
        pending = pool.submit(s.stream, CHAT, dict(LONG, reasoning_effort="high"))
        wait_for(lambda: s.prompts_file.stat().st_size)
        whole = s.post(CHAT, dict(LONG, stop=["END"]))
        events = pending.result()
        assert "".join(e["choices"][0]["delta"].get("reasoning_content", "") for e in events) == "r" * 100
        assert text_of(CHAT, events) == "ok"
        assert text_of(CHAT, whole) == "x" * 77
        for last, count in ((events[-1], 104), (whole, 80)):
            assert last["choices"][0]["finish_reason"] == "stop"
            assert last["usage"]["completion_tokens"] == count


def test_disconnect_at_slot_limit():
    # The other chat keeps decoding while the reader closes at the last slot token.
    STEPS.write_text("")
    peer = b"p" * 240
    with mock.patch.dict(os.environ, FAKE_STEPS=str(STEPS), HY41_SSE_PACE_MS="0"), \
            slots([*peer, EOS], [*b"x" * 160, EOS], [*b"ok", EOS], delay_ms=2) as s, ThreadPoolExecutor(1) as pool:
        pending = pool.submit(s.post, CHAT, SHORT)
        wait_for(lambda: s.prompts_file.stat().st_size)
        with send_only(s.port, dict(LONG, stream=True)) as client, http.client.HTTPResponse(client) as response:
            client.settimeout(10)
            response.begin()
            text = ""
            for line in response:
                if line.startswith(b"data: {"):
                    text += json.loads(line[6:])["choices"][0]["delta"].get("content", "")
                    if len(text) == 79:
                        break
            assert text == "x" * 79 and not pending.done()
        assert text_of(CHAT, pending.result()) == peer.decode()
        assert text_of(CHAT, s.post(CHAT, SHORT)) == "ok"
        steps = STEPS.read_text().split()
        assert steps.count("2") == 78 and "1" in steps
        assert "0" not in steps


def test_new_chats_after_a_waiting_client_left():
    # The full chat waits for its peer. Once its reader is gone, a new chat may join the peer.
    peer = b"p" * 1000
    for stream in (True, False):
        with mock.patch.dict(os.environ, HY41_SSE_PACE_MS="0"), \
                slots([*peer, EOS], [*b"x" * 160, EOS], [*b"ok", EOS], delay_ms=2) as s, ThreadPoolExecutor(1) as pool:
            pending = pool.submit(s.post, CHAT, dict(SHORT, max_tokens=1200))
            wait_for(lambda: s.prompts_file.stat().st_size)
            with send_only(s.port, dict(LONG, stream=stream)):
                wait_for(lambda: len(s.prompts_file.read_text().splitlines()) == 2)
                time.sleep(.5)  # 79 steps fill the slot
            assert text_of(CHAT, s.post(CHAT, SHORT)) == "ok"
            assert not pending.done(), "the new chat waited for the peer"
            assert text_of(CHAT, pending.result()) == peer.decode()


def test_reader_that_stops_reading_at_the_slot_limit():
    # Its HTTP thread is stuck sending, so it can't say whether the client is still there. Nobody may wait for it.
    ask = dict(LONG, messages=[dict(role="user", content="x" * 12000)], stream=True, max_tokens=16000)
    with mock.patch.dict(os.environ, HY41_SSE_PACE_MS="0"), \
            slots([*b"x" * 8000, EOS], [*b"p" * 6000, EOS], [*b"ok", EOS]) as s, socket.socket() as client:
        client.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        client.setsockopt(socket.IPPROTO_TCP, socket.TCP_MAXSEG, 536)  # keeps the server's send buffer small too
        client.connect(("127.0.0.1", s.port))
        raw = json.dumps(ask).encode()
        client.sendall(b"POST %s HTTP/1.1\r\nContent-Length: %d\r\n\r\n%s" % (CHAT.encode(), len(raw), raw))
        client.shutdown(socket.SHUT_WR)
        wait_for(lambda: s.prompts_file.stat().st_size)
        assert len(text_of(CHAT, s.post(CHAT, dict(SHORT, max_tokens=7000)))) == 6000
        start = time.time()
        assert text_of(CHAT, s.post(CHAT, SHORT)) == "ok"
        assert time.time() - start < 10


def test_slow_probe_of_a_waiting_reader():
    # Asking whether the reader is still there may block for seconds. The others keep writing.
    src = ROOT / "src/server"
    probe = 'if (!send_sse(fd, http11, ":\\n\\n")) return true;'
    server = (src / "hy41_server.cpp").read_text()
    assert server.count(probe) == 1
    slow = TMP / "slow_probe.cpp"
    slow.write_text(server.replace(probe, "::sleep(5); " + probe))
    binary = compile_cpp(TMP / "serve_slow_probe", "-I" + str(src), slow, src / "hy41_tokenizer.cpp",
                         src / "hy41_image.cpp", ROOT / "tests/fake_engine.cpp")
    with mock.patch.object(Server, "binary", binary), mock.patch.dict(os.environ, HY41_SSE_PACE_MS="0"), \
            slots([*b"p" * 1000, EOS], [*b"x" * 160, EOS], delay_ms=2) as s, ThreadPoolExecutor(1) as pool:
        pending = pool.submit(s.post, CHAT, dict(SHORT, max_tokens=1200))
        wait_for(lambda: s.prompts_file.stat().st_size)
        with send_only(s.port, dict(LONG, stream=True)) as client, http.client.HTTPResponse(client) as response:
            client.settimeout(20)
            response.begin()
            lines = [next(x for x in response if b'"content":"x' in x)]
            client.shutdown(socket.SHUT_WR)
            start = time.time()
            assert text_of(CHAT, pending.result()) == "p" * 1000
            assert time.time() - start < 4.5
            lines += [x for x in response if x.startswith(b"data: {")]
        assert text_of(CHAT, [json.loads(x[6:]) for x in lines]) == "x" * 160


def test_whole_reply_the_client_left():
    with slots([THINK_END, *b"slow" * 100, EOS], [THINK_END, *b"next", EOS], delay_ms=5) as s:
        c = http.client.HTTPConnection("127.0.0.1", s.port, timeout=10)
        c.request("POST", "/v1/responses", json.dumps({"input": "Go.", "temperature": 0}))
        while not s.prompts():
            pass
        c.close()
        r = s.post("/v1/responses", {"input": "Go.", "temperature": 0})
        assert r["output_text"] == "next"


if __name__ == "__main__":
    run(globals())
