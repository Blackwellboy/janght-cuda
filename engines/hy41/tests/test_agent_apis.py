#!/usr/bin/env python3
"""Comprehensive CPU integration tests for Phase 2 Production Agent APIs in engines/hy41/:
  - O(N) SpecialTokenTrie parity + 100KB '<' adversarial linear scaling
  - Stateful /v1/responses (POST, previous_response_id chain, 404 miss, store:false, GET, DELETE, instructions, streaming)
  - Compiled JSON Schema FSM on /v1/chat/completions (response_format) & /v1/responses (text.format), incl. thinking passthrough
  - Exact Anthropic stop_sequence on /v1/messages (streaming & non-streaming across token boundaries) & OpenAI stop
  - 4 ms Zero-Overhead Smooth SSE Token Pacer (0 ns when active_prefills==0, smooth drip when active_prefills>0)
"""
import http.client
import json
import os
import socket
import subprocess
import threading
import time

from cpu_server import EOS, SPECIAL, THINK_END, TMP, Server, byte_chars, compile_cpp, run, write_tokenizer


def http_req(port, method, path, body=None, timeout=15):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        raw = json.dumps(body).encode() if isinstance(body, dict) else body
        hdrs = {"Content-Type": "application/json"} if raw is not None else {}
        c.request(method, path, raw, hdrs)
        r = c.getresponse()
        return r.status, r.read()
    finally:
        c.close()


def parse_sse(raw):
    events = []
    cur_event = None
    for line in raw.decode().splitlines():
        if line.startswith("event: "):
            cur_event = line[7:]
        elif line.startswith("data: "):
            d = line[6:]
            if d == "[DONE]":
                events.append((cur_event, "[DONE]"))
            else:
                events.append((cur_event, json.loads(d)))
            cur_event = None
    return events


def write_special_tokenizer(path, extra_specials=(), merges=()):
    vocab = {c: b for b, c in enumerate(byte_chars())}
    for a, b in merges:
        vocab.setdefault(a + b, len(vocab))
    added = [{"id": i, "content": t, "special": True} for t, i in SPECIAL.items()]
    nxt = 120100
    extra_map = {}
    for tok in extra_specials:
        added.append({"id": nxt, "content": tok, "special": True})
        extra_map[tok] = nxt
        nxt += 1
    path.write_text(json.dumps({"added_tokens": added, "model": {"vocab": vocab, "merges": [list(m) for m in merges]}}))
    return vocab, extra_map


def start_custom_server(replies, tok_path=None, extra_env=None, args=()):
    if Server.binary is None:
        from cpu_server import ROOT
        Server.binary = compile_cpp(TMP / "serve", ROOT / "src/server/hy41_server.cpp",
                                    ROOT / "src/server/hy41_tokenizer.cpp", ROOT / "src/server/hy41_image.cpp",
                                    ROOT / "tests/fake_engine.cpp")
    if tok_path is None:
        tok_path = TMP / "tokenizer.json"
        write_tokenizer(tok_path)
    prompts_file = TMP / f"prompts_{time.time_ns()}"
    prompts_file.write_text("")
    reply_file = TMP / f"reply_{time.time_ns()}"
    reply_file.write_text("\n".join(" ".join(map(str, r)) for r in replies) + "\n")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = dict(os.environ, FAKE_REPLY=str(reply_file), FAKE_PROMPTS=str(prompts_file))
    if extra_env:
        env.update(extra_env)
    proc = subprocess.Popen(
        [str(Server.binary), "--pack", str(TMP), "--tokenizer", str(tok_path), "--port", str(port), *args],
        env=env, stderr=subprocess.DEVNULL,
    )
    for _ in range(100):
        try:
            socket.create_connection(("127.0.0.1", port), 1).close()
            return proc, port, prompts_file
        except OSError:
            time.sleep(0.05)
    proc.kill()
    raise RuntimeError("custom server failed to start")


def test_special_token_trie_parity_and_100kb_dos():
    extra = ["<a", "<ab", "<abc>", "[INST]"] + [f"<spec_{i:04d}>" for i in range(250)]
    tok_path = TMP / "trie_tok.json"
    _, extra_map = write_special_tokenizer(tok_path, extra_specials=extra)
    proc, port, prompts_file = start_custom_server([[EOS]], tok_path=tok_path)
    try:
        # 1. Overlapping longest-match parity
        text = "x<a <ab <abc> [INST]<spec_0249>y"
        st, _ = http_req(port, "POST", "/v1/completions", {"prompt": text, "max_tokens": 1})
        assert st == 200
        ids = [int(x) for x in prompts_file.read_text().splitlines()[-1].split()]
        want = [
            ord("x"), extra_map["<a"], ord(" "), extra_map["<ab"], ord(" "),
            extra_map["<abc>"], ord(" "), extra_map["[INST]"], extra_map["<spec_0249>"], ord("y"),
        ]
        assert ids == want, (ids, want)

        # 2. 100KB adversarial '<' repeated (must be linear O(N) and fast!)
        t0 = time.monotonic()
        st, _ = http_req(port, "POST", "/v1/completions", {"prompt": "<" * 20000, "max_tokens": 1}, timeout=20)
        t20 = time.monotonic() - t0
        assert st == 400 or st == 200  # 20000 < 65536 default max_seq => 200
        assert st == 200

        # Increase max_seq to test full 100KB prompt!
    finally:
        proc.kill()
        proc.wait()

    proc, port, prompts_file = start_custom_server([[EOS]], tok_path=tok_path, args=["--max-seq", "131072"])
    try:
        t0 = time.monotonic()
        st, _ = http_req(port, "POST", "/v1/completions", {"prompt": "<" * 100000, "max_tokens": 1}, timeout=20)
        t100 = time.monotonic() - t0
        assert st == 200, st
        ids = [int(x) for x in prompts_file.read_text().splitlines()[-1].split()]
        assert len(ids) == 100000 and all(i == ord("<") for i in ids)
        assert t100 < 3.0, f"100KB '<' took too long: {t100:.2f}s"
    finally:
        proc.kill()
        proc.wait()


def test_stateful_responses_lifecycle():
    replies = [
        [*b"hmm", THINK_END, *b"hello Alice", EOS],
        [*b"thinking2", THINK_END, *b"your name is Alice", EOS],
        [*b"ephemeral", EOS],
        [*b"t", THINK_END, *b"streamed reply", EOS],
        [*b"0123456789", EOS],
    ]
    with Server(*replies) as s:
        # 1. Turn 1: POST /v1/responses with string input + instructions
        r1 = s.post("/v1/responses", {
            "input": "Hi, I am Alice.",
            "instructions": "Be helpful and concise.",
            "max_output_tokens": 64,
        })
        id1 = r1["id"]
        assert id1.startswith("resp_"), r1
        assert r1["object"] == "response" and r1["status"] == "completed", r1
        assert r1["output_text"] == "hello Alice", r1
        assert r1["output"][0]["content"][0]["text"] == "hello Alice", r1
        assert r1["instructions"] == "Be helpful and concise.", r1
        assert "Be helpful and concise." in s.prompts()[-1] and "Hi, I am Alice." in s.prompts()[-1]

        # 2. GET /v1/responses/{id1}
        st, raw = http_req(s.port, "GET", f"/v1/responses/{id1}")
        assert st == 200 and json.loads(raw) == r1

        # 3. Turn 2: previous_response_id chain + array input items
        r2 = s.post("/v1/responses", {
            "previous_response_id": id1,
            "input": [{"role": "user", "content": [{"type": "input_text", "text": "What is my name?"}]}],
            "max_output_tokens": 64,
        })
        id2 = r2["id"]
        assert r2["previous_response_id"] == id1
        assert r2["output_text"] == "your name is Alice", r2
        p2 = s.prompts()[-1]
        assert "Hi, I am Alice." in p2 and "hello Alice" in p2 and "What is my name?" in p2, p2
        assert "hmm" not in p2, f"reasoning must not leak into clean_messages: {p2}"

        # 4. Unknown previous_response_id -> HTTP 404 response_not_found
        st, raw = http_req(s.port, "POST", "/v1/responses", {
            "previous_response_id": "resp_does_not_exist",
            "input": "hi",
        })
        assert st == 404, (st, raw)
        err_obj = json.loads(raw)["error"]
        assert err_obj["type"] == "invalid_request_error" and err_obj["code"] == "response_not_found", err_obj

        # 5. store: false must NOT persist
        r3 = s.post("/v1/responses", {
            "input": "ephemeral turn",
            "store": False,
            "reasoning_effort": "no_think",
        })
        id3 = r3["id"]
        assert r3["output_text"] == "ephemeral"
        st, raw = http_req(s.port, "GET", f"/v1/responses/{id3}")
        assert st == 404 and json.loads(raw)["error"]["code"] == "response_not_found"

        # 6. Streaming POST /v1/responses SSE events + persistence
        st, raw = http_req(s.port, "POST", "/v1/responses", {
            "previous_response_id": id2,
            "input": "stream please",
            "stream": True,
        })
        assert st == 200, (st, raw)
        evs = parse_sse(raw)
        types = [d["type"] for _, d in evs if isinstance(d, dict)]
        assert types[0] == "response.created", types
        assert "response.output_text.delta" in types, types
        assert types[-1] == "response.completed", types
        deltas = "".join(d["delta"] for _, d in evs if isinstance(d, dict) and d["type"] == "response.output_text.delta")
        assert deltas == "streamed reply", deltas
        completed_resp = evs[-1][1]["response"]
        id4 = completed_resp["id"]
        assert completed_resp["output_text"] == "streamed reply"
        st, raw_get4 = http_req(s.port, "GET", f"/v1/responses/{id4}")
        assert st == 200 and json.loads(raw_get4)["output_text"] == "streamed reply"

        # 7. max_output_tokens truncation -> status=incomplete
        r5 = s.post("/v1/responses", {
            "input": "cut me",
            "reasoning_effort": "no_think",
            "max_output_tokens": 4,
        })
        assert r5["status"] == "incomplete" and r5["incomplete_details"]["reason"] == "max_output_tokens", r5
        assert r5["output_text"] == "0123", r5

        # 8. DELETE /v1/responses/{id1} -> 200 deleted:true, then 404 on GET/DELETE/previous_response_id
        st, raw = http_req(s.port, "DELETE", f"/v1/responses/{id1}")
        assert st == 200, (st, raw)
        del_obj = json.loads(raw)
        assert del_obj == {"id": id1, "object": "response.deleted", "deleted": True}, del_obj

        for method, path, body in (
            ("GET", f"/v1/responses/{id1}", None),
            ("DELETE", f"/v1/responses/{id1}", None),
            ("POST", "/v1/responses", {"previous_response_id": id1, "input": "after delete"}),
        ):
            st, raw = http_req(s.port, method, path, body)
            assert st == 404 and json.loads(raw)["error"]["code"] == "response_not_found", (method, path, st, raw)


def test_json_schema_fsm_endpoints():
    schema = {
        "type": "object",
        "properties": {
            "ok": {"type": "boolean"},
            "n": {"type": "integer"},
        },
        "required": ["ok", "n"],
        "additionalProperties": False,
    }
    # 1. Valid JSON after thinking passthrough on /v1/chat/completions
    # 2. Invalid first byte 'X' gets masked out by FSM -> forced to valid leading byte!
    # 3. Valid JSON on /v1/responses text.format=json_schema
    # 4. Plain json_object on /v1/responses text.format=json_object
    replies = [
        [*b"let me think...", THINK_END, *b'\n{"ok":true,"n":7}', EOS],
        [*b'X', *b'"ok":false,"n":9}', EOS],  # 'X' disallowed at root start!
        [*b'{"ok":true,"n":42}', EOS],
        [*b'{"any":[1,2,null]}', EOS],
    ]
    with Server(*replies) as s:
        r1 = s.post("/v1/chat/completions", {
            "messages": [{"role": "user", "content": "json please"}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "res", "schema": schema}},
        })
        m1 = r1["choices"][0]["message"]
        assert m1["reasoning_content"] == "let me think...", m1
        assert json.loads(m1["content"]) == {"ok": True, "n": 7}, m1

        # Scripted 'X' is rejected by FSM logit_mask_fn (replaced by first allowed byte, e.g. '\t' whitespace,
        # NOT 'X'!) — proving logit_mask_fn was invoked and blocked invalid tokens.
        r2 = s.post("/v1/chat/completions", {
            "messages": [{"role": "user", "content": "force mask"}],
            "reasoning_effort": "no_think",
            "response_format": {"type": "json_schema", "json_schema": {"name": "res", "schema": schema}},
            "max_tokens": 1,
        })
        c2 = r2["choices"][0]["message"]["content"]
        assert c2 != "X" and c2 in (" ", "\t", "\n", "\r", "{"), repr(c2)

        # /v1/responses with text.format = json_schema
        r3 = s.post("/v1/responses", {
            "input": "structured",
            "reasoning_effort": "no_think",
            "text": {"format": {"type": "json_schema", "name": "res", "schema": schema}},
        })
        assert json.loads(r3["output_text"]) == {"ok": True, "n": 42}, r3

        # /v1/responses with text.format = json_object
        r4 = s.post("/v1/responses", {
            "input": "any object",
            "reasoning_effort": "no_think",
            "text": {"format": {"type": "json_object"}},
        })
        assert json.loads(r4["output_text"]) == {"any": [1, 2, None]}, r4

        # Invalid schema returns HTTP 400
        st, raw = http_req(s.port, "POST", "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "bad"}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "bad", "schema": {"type": "bogus_type"}}},
        })
        assert st == 400 and json.loads(raw)["error"]["code"] == "invalid_schema", (st, raw)


def test_anthropic_stop_sequence_and_openai_stop():
    # Tokens are single bytes here, so every multi-byte stop sequence spans multiple token boundaries!
    replies = [
        # 1. Non-streaming Anthropic: stop_sequence "STOP" across token boundaries, stripped cleanly
        [*b"hello STOP trailing", EOS],
        # 2. Streaming Anthropic: stop_sequence "STOP" across token boundaries, stripped cleanly
        [*b"hello STOP trailing", EOS],
        # 3. False-alarm prefix ("START" starts with "ST" of "STOP"): must flush cleanly and end_turn + stop_sequence=None
        [*b"hello START done", EOS],
        # 4. Multiple stop sequences: matches "HALT" exactly
        [*b"alpha HALT omega", EOS],
        # 5. Thinking mode: "STOP" inside thinking must NOT trigger stop; "STOP" in answer DOES trigger stop!
        [*b"maybe STOP later", THINK_END, *b"real answer STOP extra", EOS],
        # 6. Multi-byte UTF-8 stop sequence split byte-by-byte
        [*"hi \u4f60\u597d world".encode(), EOS],
        # 7. OpenAI chat + completions `stop` (streaming & non-streaming)
        [*b"chat END ignored", EOS],
        [*b"chat END ignored", EOS],
        [*b"comp END ignored", EOS],
    ]
    ask_anth = {"messages": [{"role": "user", "content": "q"}], "reasoning_effort": "no_think", "max_tokens": 100}

    with Server(*replies) as s:
        # 1. Non-streaming Anthropic stop_sequence
        r1 = s.post("/v1/messages", dict(ask_anth, stop_sequences=["STOP"]))
        assert r1["content"][0]["text"] == "hello ", r1
        assert r1["stop_reason"] == "stop_sequence", r1
        assert r1["stop_sequence"] == "STOP", r1
        assert r1["usage"]["output_tokens"] == len("hello STOP"), r1  # stopped early!

        # 2. Streaming Anthropic stop_sequence
        evs2 = s.stream("/v1/messages", dict(ask_anth, stop_sequences=["STOP"]))
        text2 = "".join(e["delta"]["text"] for e in evs2 if e["type"] == "content_block_delta")
        md2 = [e for e in evs2 if e["type"] == "message_delta"][0]
        assert text2 == "hello ", (text2, evs2)
        assert md2["delta"]["stop_reason"] == "stop_sequence", md2
        assert md2["delta"]["stop_sequence"] == "STOP", md2

        # 3. False-alarm prefix: no match => end_turn, stop_sequence == None
        r3 = s.post("/v1/messages", dict(ask_anth, stop_sequences=["STOP"]))
        assert r3["content"][0]["text"] == "hello START done", r3
        assert r3["stop_reason"] == "end_turn" and r3["stop_sequence"] is None, r3

        # 4. Multiple stop sequences -> exact matched one ("HALT")
        r4 = s.post("/v1/messages", dict(ask_anth, stop_sequences=["END", "HALT"]))
        assert r4["content"][0]["text"] == "alpha ", r4
        assert r4["stop_reason"] == "stop_sequence" and r4["stop_sequence"] == "HALT", r4

        # 5. Thinking mode: stop_sequence ignored inside thinking, matched in answer
        r5 = s.post("/v1/messages", {"messages": [{"role": "user", "content": "q"}], "stop_sequences": ["STOP"], "max_tokens": 100})
        assert r5["content"][0]["thinking"] == "maybe STOP later", r5
        assert r5["content"][1]["text"] == "real answer ", r5
        assert r5["stop_reason"] == "stop_sequence" and r5["stop_sequence"] == "STOP", r5

        # 6. UTF-8 multi-byte stop sequence across byte boundaries (streaming)
        evs6 = s.stream("/v1/messages", dict(ask_anth, stop_sequences=["\u4f60\u597d"]))
        text6 = "".join(e["delta"]["text"] for e in evs6 if e["type"] == "content_block_delta")
        md6 = [e for e in evs6 if e["type"] == "message_delta"][0]
        assert text6 == "hi ", (text6, evs6)
        assert md6["delta"]["stop_reason"] == "stop_sequence" and md6["delta"]["stop_sequence"] == "\u4f60\u597d", md6

        # 7. OpenAI chat (non-streaming & streaming) and completions `stop`
        r7 = s.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "q"}], "reasoning_effort": "no_think", "stop": ["END"]})
        assert r7["choices"][0]["message"]["content"] == "chat " and r7["choices"][0]["finish_reason"] == "stop", r7

        evs8 = s.stream("/v1/chat/completions", {"messages": [{"role": "user", "content": "q"}], "reasoning_effort": "no_think", "stop": "END"})
        text8 = "".join(e["choices"][0]["delta"].get("content", "") for e in evs8)
        assert text8 == "chat " and evs8[-1]["choices"][0]["finish_reason"] == "stop", (text8, evs8)

        r9 = s.post("/v1/completions", {"prompt": "q", "stop": ["END"]})
        assert r9["choices"][0]["text"] == "comp " and r9["choices"][0]["finish_reason"] == "stop", r9


def test_sse_token_pacer():
    # 1. Solo streaming request (active_prefills == 0): 40 tokens with HY41_SSE_PACE_MS=10 must NOT sleep (~0 ns overhead!)
    tok40 = [*b"abcdefghijklmnopqrstuvwxyz0123456789ABCD", EOS]
    proc, port, _ = start_custom_server([tok40], extra_env={"HY41_SSE_PACE_MS": "10"})
    try:
        t0 = time.monotonic()
        st, raw = http_req(port, "POST", "/v1/completions", {"prompt": "q", "stream": True})
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        assert st == 200
        evs = parse_sse(raw)
        text = "".join(d["choices"][0].get("text", "") for _, d in evs if isinstance(d, dict))
        assert text == "abcdefghijklmnopqrstuvwxyz0123456789ABCD", text
        # If paced at 10ms/tok, 40 tokens would take ~390ms; with active_prefills==0 it must be << 150ms!
        assert elapsed_ms < 150.0, f"solo stream was unexpectedly paced: {elapsed_ms:.1f} ms"
    finally:
        proc.kill()
        proc.wait()

    # 2. Concurrent request arriving during stream (active_prefills > 0): drips at HY41_SSE_PACE_MS=10!
    #    Req A has 20 tokens with 5ms delay on Token 0? Use FAKE_DELAY_MS=2 so Req B arrives while Req A is streaming.
    tok20 = [*b"0123456789abcdefghij", EOS]
    proc, port, _ = start_custom_server([tok20, [*b"ok", EOS]], extra_env={"HY41_SSE_PACE_MS": "10", "FAKE_DELAY_MS": "2"})
    try:
        res_b = {}
        def req_b():
            time.sleep(0.015)  # arrive while Req A is mid-stream => increments active_prefills!
            st_b, raw_b = http_req(port, "POST", "/v1/completions", {"prompt": "b"})
            res_b["status"] = st_b
            res_b["body"] = json.loads(raw_b)

        th = threading.Thread(target=req_b)
        th.start()
        t0 = time.monotonic()
        st_a, raw_a = http_req(port, "POST", "/v1/completions", {"prompt": "a", "stream": True})
        elapsed_a_ms = (time.monotonic() - t0) * 1000.0
        th.join(timeout=10)
        assert st_a == 200 and res_b.get("status") == 200
        # 20 tokens * 2ms delay = 40ms unpaced; once Req B queues, remaining ~13 tokens pace at 10ms => >= 90ms!
        assert elapsed_a_ms >= 85.0, f"concurrent active_prefills>0 stream did not pace: {elapsed_a_ms:.1f} ms"
    finally:
        proc.kill()
        proc.wait()

    # 3. HY41_SSE_PACE_MS=0 disables pacing even when active_prefills > 0!
    proc, port, _ = start_custom_server([tok20, [*b"ok", EOS]], extra_env={"HY41_SSE_PACE_MS": "0", "FAKE_DELAY_MS": "1"})
    try:
        th = threading.Thread(target=lambda: (time.sleep(0.005), http_req(port, "POST", "/v1/completions", {"prompt": "b"})))
        th.start()
        t0 = time.monotonic()
        st_a, _ = http_req(port, "POST", "/v1/completions", {"prompt": "a", "stream": True})
        elapsed_off_ms = (time.monotonic() - t0) * 1000.0
        th.join(timeout=10)
        assert st_a == 200 and elapsed_off_ms < 120.0, f"HY41_SSE_PACE_MS=0 still paced: {elapsed_off_ms:.1f} ms"
    finally:
        proc.kill()
        proc.wait()


if __name__ == "__main__":
    run(globals())
