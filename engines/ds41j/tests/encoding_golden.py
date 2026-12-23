#!/usr/bin/env python3
"""Write prompts made by DeepSeek's reference encoding.py for `official_encoding_golden` in serve/ (PR #40, credit @Blackwellboy).

  python3 tests/encoding_golden.py <model folder>/encoding /tmp/golden.json
  cd serve && DS41_GOLDEN=/tmp/golden.json cargo test --release official_encoding_golden -- --nocapture
"""
import inspect, itertools, json, sys

sys.path.insert(0, sys.argv[1])
import encoding  # DeepSeek's reference file

TOOL = {"type": "function", "function": {"name": "find", "description": "Find", "parameters": {"type": "object"}}}
CALL = [{"id": "c1", "type": "function", "function": {"name": "find", "arguments": "{\"q\": \"x\"}"}}]
U, S = (lambda t: {"role": "user", "content": t}), {"role": "system", "content": "Be brief."}
A = lambda t, r=None: {"role": "assistant", "content": t, **({"reasoning_content": r} if r else {})}
CHATS = {
    "one": [U("Q1")],
    "past reasoning": [U("Q1"), A("A1", "R1"), U("Q2")],
    "past without reasoning": [U("Q1"), A("A1"), U("Q2")],
    "three turns": [S, U("Q1"), A("A1", "R1"), U("Q2"), A("A2", "R2"), U("Q3")],
    "system later": [S, U("Q1"), A("A1", "R1"), {"role": "system", "content": "Now in French."}, U("Q2")],
    "tool result last": [S, U("Q1"), {**A("", "R1"), "tool_calls": CALL}, {"role": "tool", "tool_call_id": "c1", "content": "T1"}],
    "tool result, then a question": [S, U("Q1"), {**A("", "R1"), "tool_calls": CALL}, {"role": "tool", "tool_call_id": "c1", "content": "T1"},
                                     A("A1", "R2"), U("Q2")],
}
params = inspect.signature(encoding.encode_messages).parameters
print("encode_messages" + str(inspect.signature(encoding.encode_messages)))
out = []
for (name, chat), think, tools in itertools.product(CHATS.items(), (True, False), (False, True)):
    if tools and chat[0]["role"] != "system":
        continue  # where the tools go without a system message is the server's choice, not the encoder's
    msgs = json.loads(json.dumps(chat))
    if tools:
        msgs[0]["tools"] = [TOOL]
    kw = {"thinking_mode": "thinking" if think else "chat"}
    if "reasoning_effort" in params:
        kw["reasoning_effort"] = 75
    body = {"messages": chat, "enable_thinking": think, **({"tools": [TOOL]} if tools else {})}
    out.append({"name": f"{name}, thinking {think}, tools {tools}", "body": json.dumps(body), "text": encoding.encode_messages(msgs, **kw)})
json.dump(out, open(sys.argv[2], "w"), ensure_ascii=False)
print(len(out), "prompts")
