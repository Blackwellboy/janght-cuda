#!/usr/bin/env python3
"""
muse_http_server.py — Zero-Framework OpenAI & Anthropic Streaming SSE Frontend
                      for Muse-Glimmer-1.5-30B (1x & 2x NVIDIA DGX Spark)

Bridges:
  - GET  /health
  - GET  /v1/models
  - POST /v1/chat/completions   (OpenAI Chat Completions, stream=true/false)
  - POST /v1/completions        (OpenAI Legacy Completions, stream=true/false)
  - POST /v1/messages           (Anthropic Messages API, stream=true/false)

Talks directly to the native C++/CUDA `muse_server` token-ID SSE backend
(`POST /v1/token_completions` with `"stream": true`) over loopback HTTP/1.1.

Supports Muse-Glimmer's exact protocol:
  - `chat_template.jinja` with `reasoning_effort` (`low`, `medium`, `high`, `xhigh`)
  - `to=self` reasoning channel -> OpenAI `reasoning_content` / Anthropic `thinking`
  - `to=user` / `to=commentary` -> OpenAI `content` / Anthropic `text`
  - `to=<fn>` / `<atem:function_calls>` -> OpenAI `tool_calls` / Anthropic `tool_use`
  - Prefix-cache usage reporting (`cached_tokens` / `cache_read_input_tokens`)
"""

from __future__ import annotations

import argparse
import html
import http.client
import json
import os
import re
import signal
import sys
import threading
import time
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Generator, List, Optional, Tuple

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from transformers import AutoTokenizer  # noqa: E402


# ----------------------------------------------------------------------------
# Incremental UTF-8 safe token decoder & Muse-Glimmer Channel / ATEM Parser
# ----------------------------------------------------------------------------

_RE_INVOKE = re.compile(
    r'<atem:invoke\s+name="([^"]+)"[^>]*>(.*?)</atem:invoke>',
    re.DOTALL,
)
_RE_PARAM = re.compile(
    r'<atem:parameter\s+name="([^"]+)"[^>]*>(.*?)</atem:parameter>',
    re.DOTALL,
)
_RE_TO_HDR = re.compile(r"(?:^|\s)to=([^\s<]+)")


def _schema_types(schema: Any) -> set:
    """JSON types a parameter schema allows, also for `"type": [..]` and `anyOf` / `oneOf` (optional fields)."""
    if not isinstance(schema, dict):
        return set()
    t = schema.get("type")
    types = {t} if isinstance(t, str) else set(t) if isinstance(t, list) else set()
    for sub in (schema.get("anyOf") or []) + (schema.get("oneOf") or []):
        types |= _schema_types(sub) or {"any"}
    return types


def _coerce_atem_value(raw: str, schema: Optional[Dict[str, Any]] = None) -> Any:
    val = raw
    types = _schema_types(schema)
    if "null" in types and raw.strip() == "null":
        return None
    types.discard("null")
    expected_type = types.pop() if len(types) == 1 else None
    if expected_type == "string":
        return val
    stripped = val.strip()
    if expected_type == "boolean":
        if stripped.lower() == "true":
            return True
        if stripped.lower() == "false":
            return False
        return val
    if expected_type == "integer":
        try:
            return int(stripped)
        except ValueError:
            return val
    if expected_type == "number":
        try:
            f = float(stripped)
            return int(f) if f.is_integer() and "." not in stripped and "e" not in stripped.lower() else f
        except ValueError:
            return val
    if expected_type in ("object", "array"):
        try:
            return json.loads(stripped)
        except Exception:
            return val

    # Untyped / schema-less smart coercion matching Muse's render_atem()
    if stripped == "true":
        return True
    if stripped == "false":
        return False
    if stripped == "null":
        return None
    if (stripped.startswith("{") and stripped.endswith("}")) or (
        stripped.startswith("[") and stripped.endswith("]")
    ):
        try:
            return json.loads(stripped)
        except Exception:
            pass
    if re.fullmatch(r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?", stripped):
        try:
            return int(stripped) if ("." not in stripped and "e" not in stripped.lower()) else float(stripped)
        except ValueError:
            pass
    return val


def parse_atem_calls(
    body: str,
    fallback_name: str = "",
    tool_schemas: Optional[Dict[str, Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    calls: List[Dict[str, Any]] = []
    for m in _RE_INVOKE.finditer(body):
        fn_name = html.unescape(m.group(1)).strip() or fallback_name
        inner = m.group(2)
        props = {}
        if tool_schemas and fn_name in tool_schemas:
            props = tool_schemas[fn_name].get("properties", {}) or {}
        args: Dict[str, Any] = {}
        for pm in _RE_PARAM.finditer(inner):
            pname = html.unescape(pm.group(1))
            pval = pm.group(2)
            args[pname] = _coerce_atem_value(pval, props.get(pname))
        calls.append({"name": fn_name, "arguments": args})
    if not calls and fallback_name and body.strip():
        # Graceful fallback if model emitted raw JSON body under `to=<fn>`
        try:
            parsed = json.loads(body.strip())
            if isinstance(parsed, dict):
                calls.append({"name": fallback_name, "arguments": parsed})
        except Exception:
            pass
    return calls


class IncrementalTextDecoder:
    """Decodes token IDs incrementally without splitting multi-byte UTF-8 sequences."""

    def __init__(self, tokenizer: Any) -> None:
        self._tok = tokenizer
        self.reset()

    def _delta(self) -> str:
        """Text after `_sent`. Decodes only the last sent piece (as context) and what follows, not the whole answer."""
        window = self._ids[self._ctx :]
        full = self._tok.decode(window, skip_special_tokens=False)
        return full[len(self._ctx_text) :]

    def _advance(self) -> None:
        self._ctx, self._sent = self._sent, len(self._ids)
        self._ctx_text = self._tok.decode(self._ids[self._ctx :], skip_special_tokens=False)

    def push(self, token_id: int) -> str:
        self._ids.append(token_id)
        delta = self._delta()
        if not delta or delta.endswith("\ufffd"):
            return ""
        self._advance()
        return delta

    def flush(self) -> str:
        if self._sent == len(self._ids):
            return ""
        delta = self._delta()
        self._advance()
        return delta

    def reset(self) -> None:
        self._ids: List[int] = []
        self._ctx = 0  # start of the last sent piece
        self._sent = 0  # tokens sent so far
        self._ctx_text = ""


class MuseChannelParser:
    """
    Zero-latency token-ID-driven state machine for Muse-Glimmer output streams.

    Emits structured events:
      - ("thinking", text_delta)
      - ("text",     text_delta)
      - ("tool_call", {"id": ..., "name": ..., "arguments": dict})
    """

    def __init__(
        self,
        tokenizer: Any,
        special_ids: Dict[str, Optional[int]],
        tool_schemas: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> None:
        self._tok = tokenizer
        self._id_start = special_ids.get("start")
        self._id_message = special_ids.get("message")
        self._id_eom = special_ids.get("eom")
        self._id_eot = special_ids.get("eot")
        self._id_eos = special_ids.get("eos")
        self._tool_schemas = tool_schemas or {}

        # Generation starts right after `<|start|>assistant`
        self._state = "HEADER"
        self._channel = "text"  # "thinking" | "text" | "tool"
        self._recipient = "user"
        self._hdr_ids: List[int] = []
        self._tool_buf: List[str] = []
        self._dec = IncrementalTextDecoder(tokenizer)
        self._in_inline_atem = False
        self._inline_atem_buf = ""

    def _emit_body_text(self, chunk: str) -> List[Tuple[str, Any]]:
        if not chunk:
            return []
        if self._channel == "tool":
            self._tool_buf.append(chunk)
            return []
        if self._channel == "thinking":
            return [("thinking", chunk)]

        # Guard against rare inline `<atem:function_calls>` inside `user` channel
        events: List[Tuple[str, Any]] = []
        if self._in_inline_atem:
            self._inline_atem_buf += chunk
            end_tag = "</atem:function_calls>"
            end_idx = self._inline_atem_buf.find(end_tag)
            if end_idx != -1:
                block = self._inline_atem_buf[: end_idx + len(end_tag)]
                rest = self._inline_atem_buf[end_idx + len(end_tag) :]
                self._in_inline_atem = False
                self._inline_atem_buf = ""
                for tc in parse_atem_calls(block, "", self._tool_schemas):
                    events.append(
                        (
                            "tool_call",
                            {
                                "id": f"call_{uuid.uuid4().hex[:12]}",
                                "name": tc["name"],
                                "arguments": tc["arguments"],
                            },
                        )
                    )
                if rest:
                    events.append(("text", rest))
            return events

        if "<atem:function_calls>" in chunk:
            pre, post = chunk.split("<atem:function_calls>", 1)
            if pre:
                events.append(("text", pre))
            self._in_inline_atem = True
            self._inline_atem_buf = "<atem:function_calls>" + post
            return events + self._emit_body_text("")
        return [("text", chunk)]

    def _finalize_segment(self) -> List[Tuple[str, Any]]:
        events: List[Tuple[str, Any]] = []
        tail = self._dec.flush()
        if tail:
            events.extend(self._emit_body_text(tail))
        self._dec.reset()

        if self._channel == "tool" and self._tool_buf:
            raw = "".join(self._tool_buf)
            self._tool_buf.clear()
            for tc in parse_atem_calls(raw, self._recipient, self._tool_schemas):
                events.append(
                    (
                        "tool_call",
                        {
                            "id": f"call_{uuid.uuid4().hex[:12]}",
                            "name": tc["name"],
                            "arguments": tc["arguments"],
                        },
                    )
                )
        if self._in_inline_atem and self._inline_atem_buf:
            raw = self._inline_atem_buf
            self._in_inline_atem = False
            self._inline_atem_buf = ""
            parsed = parse_atem_calls(raw, "", self._tool_schemas)
            if parsed:
                for tc in parsed:
                    events.append(
                        (
                            "tool_call",
                            {
                                "id": f"call_{uuid.uuid4().hex[:12]}",
                                "name": tc["name"],
                                "arguments": tc["arguments"],
                            },
                        )
                    )
            else:
                events.append(("text", raw))
        return events

    def feed(self, token_id: int) -> List[Tuple[str, Any]]:
        if token_id in (self._id_eot, self._id_eos):
            events = self._finalize_segment()
            self._state = "DONE"
            return events

        if token_id == self._id_eom:
            events = self._finalize_segment()
            self._state = "HEADER"
            self._hdr_ids.clear()
            return events

        if token_id == self._id_start:
            events = self._finalize_segment() if self._state == "BODY" else []
            self._state = "HEADER"
            self._hdr_ids.clear()
            return events

        if token_id == self._id_message:
            hdr_text = self._tok.decode(self._hdr_ids, skip_special_tokens=True) if self._hdr_ids else ""
            self._hdr_ids.clear()
            m = _RE_TO_HDR.search(hdr_text)
            rec = m.group(1).strip() if m else "user"
            self._recipient = rec
            if rec == "self":
                self._channel = "thinking"
            elif rec in ("user", "commentary", ""):
                self._channel = "text"
            else:
                self._channel = "tool"
                self._tool_buf.clear()
            self._dec.reset()
            self._state = "BODY"
            return []

        if self._state == "HEADER":
            self._hdr_ids.append(token_id)
            # Fallback if a non-template model or completion emits raw text without `<|message|>`
            if len(self._hdr_ids) > 12:
                hdr_text = self._tok.decode(self._hdr_ids, skip_special_tokens=False)
                if "to=" not in hdr_text and "assistant" not in hdr_text:
                    self._state = "BODY"
                    self._channel = "text"
                    self._recipient = "user"
                    self._hdr_ids.clear()
                    return [("text", hdr_text)]
            return []

        if self._state == "BODY":
            delta = self._dec.push(token_id)
            return self._emit_body_text(delta)

        return []

    def finish(self) -> List[Tuple[str, Any]]:
        events: List[Tuple[str, Any]] = []
        if self._state == "HEADER" and self._hdr_ids:
            hdr_text = self._tok.decode(self._hdr_ids, skip_special_tokens=True)
            self._hdr_ids.clear()
            if hdr_text and "to=" not in hdr_text:
                events.append(("text", hdr_text))
        elif self._state == "BODY":
            events.extend(self._finalize_segment())
        self._state = "DONE"
        return events


# ----------------------------------------------------------------------------
# Request / Message Normalization Helpers
# ----------------------------------------------------------------------------


def _normalize_openai_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    norm: List[Dict[str, Any]] = []
    for m in messages:
        nm = dict(m)
        if nm.get("role") == "assistant" and nm.get("tool_calls"):
            tcs = []
            for tc in nm["tool_calls"]:
                tc_copy = dict(tc)
                fn = dict(tc_copy.get("function") or {})
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        parsed = json.loads(args)
                        args = parsed if isinstance(parsed, dict) else {"value": parsed}
                    except Exception:
                        args = {}
                elif not isinstance(args, dict):
                    args = {}
                fn["arguments"] = args
                tc_copy["function"] = fn
                tcs.append(tc_copy)
            nm["tool_calls"] = tcs
        norm.append(nm)
    return norm


def _extract_tool_schemas(tools: Optional[List[Dict[str, Any]]]) -> Dict[str, Dict[str, Any]]:
    schemas: Dict[str, Dict[str, Any]] = {}
    if not tools:
        return schemas
    for t in tools:
        if not isinstance(t, dict):
            continue
        if t.get("type") == "function" and isinstance(t.get("function"), dict):
            fn = t["function"]
            name = fn.get("name")
            if name:
                schemas[name] = fn.get("parameters") or {}
        elif "name" in t:
            schemas[t["name"]] = t.get("input_schema") or t.get("parameters") or {}
    return schemas


def _anthropic_to_openai(body: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Optional[List[Dict[str, Any]]], str]:
    messages: List[Dict[str, Any]] = []
    sys_val = body.get("system")
    if isinstance(sys_val, str) and sys_val:
        messages.append({"role": "system", "content": sys_val})
    elif isinstance(sys_val, list):
        parts = [p.get("text", "") for p in sys_val if isinstance(p, dict) and p.get("type") == "text"]
        if parts:
            messages.append({"role": "system", "content": "\n".join(parts)})

    for m in body.get("messages") or []:
        role = m.get("role", "user")
        content = m.get("content")
        if isinstance(content, str):
            messages.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            messages.append({"role": role, "content": ""})
            continue

        if role == "assistant":
            text_parts: List[str] = []
            think_parts: List[str] = []
            tool_calls: List[Dict[str, Any]] = []
            for blk in content:
                btype = blk.get("type")
                if btype == "text":
                    text_parts.append(blk.get("text", ""))
                elif btype == "thinking":
                    think_parts.append(blk.get("thinking", ""))
                elif btype == "tool_use":
                    inp = blk.get("input")
                    if not isinstance(inp, dict):
                        inp = {}
                    tool_calls.append(
                        {
                            "id": blk.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                            "type": "function",
                            "function": {"name": blk.get("name", ""), "arguments": inp},
                        }
                    )
            amsg: Dict[str, Any] = {"role": "assistant", "content": "".join(text_parts) or None}
            if think_parts:
                amsg["reasoning_content"] = "".join(think_parts)
            if tool_calls:
                amsg["tool_calls"] = tool_calls
            messages.append(amsg)
        else:
            user_parts: List[str] = []
            tool_msgs: List[Dict[str, Any]] = []
            for blk in content:
                btype = blk.get("type")
                if btype == "text":
                    user_parts.append(blk.get("text", ""))
                elif btype == "tool_result":
                    tcontent = blk.get("content", "")
                    if isinstance(tcontent, list):
                        tcontent = "\n".join(
                            p.get("text", "") for p in tcontent if isinstance(p, dict) and p.get("type") == "text"
                        )
                    tool_msgs.append(
                        {
                            "role": "tool",
                            "tool_call_id": blk.get("tool_use_id", ""),
                            "content": str(tcontent),
                        }
                    )
            for tm in tool_msgs:
                messages.append(tm)
            if user_parts or not tool_msgs:
                messages.append({"role": "user", "content": "".join(user_parts)})

    oai_tools: Optional[List[Dict[str, Any]]] = None
    if body.get("tools"):
        oai_tools = []
        for t in body["tools"]:
            oai_tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": t.get("name", ""),
                        "description": t.get("description", ""),
                        "parameters": t.get("input_schema") or {"type": "object", "properties": {}},
                    },
                }
            )

    # Map Anthropic `thinking` parameter -> Muse `reasoning_effort`
    effort = body.get("reasoning_effort") or "medium"
    thinking = body.get("thinking")
    if isinstance(thinking, dict):
        ttype = thinking.get("type")
        if ttype == "disabled":
            effort = "low"
        elif ttype == "enabled":
            budget = int(thinking.get("budget_tokens") or 1024)
            if budget <= 128:
                effort = "low"
            elif budget <= 512:
                effort = "medium"
            elif budget <= 2048:
                effort = "high"
            else:
                effort = "xhigh"
    return messages, oai_tools, effort


# ----------------------------------------------------------------------------
# Backend Client (Streams tokens directly from native C++/CUDA `muse_server`)
# ----------------------------------------------------------------------------


class MuseBackendClient:
    def __init__(self, host: str, port: int) -> None:
        self.host = host
        self.port = port

    def health(self) -> Dict[str, Any]:
        conn = http.client.HTTPConnection(self.host, self.port, timeout=10)
        try:
            conn.request("GET", "/health")
            resp = conn.getresponse()
            data = resp.read().decode("utf-8", errors="replace")
            return json.loads(data) if resp.status == 200 else {"status": "error", "code": resp.status, "detail": data}
        finally:
            conn.close()

    def stream_tokens(
        self, payload: Dict[str, Any]
    ) -> Generator[Tuple[str, Any], None, None]:
        """Yields ("token", int_id) for each token, then ("stats", dict) or ("error", str)."""
        req_payload = dict(payload)
        req_payload["stream"] = True
        body = json.dumps(req_payload, separators=(",", ":")).encode("utf-8")

        conn = http.client.HTTPConnection(self.host, self.port, timeout=3600)
        try:
            conn.request(
                "POST",
                "/v1/token_completions",
                body=body,
                headers={"Content-Type": "application/json", "Content-Length": str(len(body))},
            )
            resp = conn.getresponse()
            if resp.status != 200:
                err_txt = resp.read().decode("utf-8", errors="replace")
                yield ("error", f"Backend HTTP {resp.status}: {err_txt}")
                return

            while True:
                line_b = resp.readline()
                if not line_b:
                    break
                line = line_b.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    return
                try:
                    ev = json.loads(data_str)
                except Exception:
                    continue
                if "t" in ev:
                    yield ("token", int(ev["t"]))
                elif ev.get("done"):
                    yield ("stats", ev)
                elif "error" in ev:
                    yield ("error", str(ev["error"]))
            yield ("error", "Backend closed the stream before the answer was finished")
        except (OSError, http.client.HTTPException) as exc:
            yield ("error", f"Backend unavailable: {exc}")
        finally:
            conn.close()


# ----------------------------------------------------------------------------
# HTTP Server & Handlers
# ----------------------------------------------------------------------------


class MuseFrontendState:
    def __init__(
        self,
        model_dir: str,
        model_name: str,
        backend_host: str,
        backend_port: int,
        api_key: str,
        default_effort: str,
        default_temp: float,
    ) -> None:
        self.model_dir = model_dir
        self.model_name = model_name
        self.api_key = api_key
        self.default_effort = default_effort
        self.default_temp = default_temp
        self.backend = MuseBackendClient(backend_host, backend_port)
        self.tok_lock = threading.Lock()
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.special_ids: Dict[str, Optional[int]] = {
            "bos": self._find_tok("<|begin_of_text|>", self.tokenizer.bos_token_id),
            "eos": self._find_tok("<|end_of_text|>", self.tokenizer.eos_token_id),
            "start": self._find_tok("<|start|>", None),
            "message": self._find_tok("<|message|>", None),
            "eom": self._find_tok("<|eom|>", None),
            "eot": self._find_tok("<|eot|>", None),
        }

    def _find_tok(self, text: str, fallback: Optional[int]) -> Optional[int]:
        try:
            tid = self.tokenizer.convert_tokens_to_ids(text)
            if isinstance(tid, int) and tid >= 0 and tid != self.tokenizer.unk_token_id:
                return tid
        except Exception:
            pass
        return fallback

    def render_chat_prompt(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        reasoning_effort: Optional[str] = None,
        response_format: Optional[Dict[str, Any]] = None,
    ) -> List[int]:
        norm_msgs = _normalize_openai_messages(messages)
        effort = reasoning_effort or self.default_effort
        if effort not in ("low", "medium", "high", "xhigh"):
            effort = self.default_effort

        kwargs: Dict[str, Any] = {
            "add_generation_prompt": True,
            "tokenize": False,
            "reasoning_effort": effort,
        }
        if tools:
            kwargs["tools"] = tools
        if response_format:
            kwargs["response_format"] = response_format

        with self.tok_lock:
            try:
                rendered = self.tokenizer.apply_chat_template(norm_msgs, **kwargs)
            except TypeError:
                # Fallback for models without custom template kwargs
                kwargs.pop("reasoning_effort", None)
                kwargs.pop("response_format", None)
                rendered = self.tokenizer.apply_chat_template(norm_msgs, **kwargs)
            # Muse `chat_template.jinja` already prepends `<|begin_of_text|>`; avoid double BOS.
            ids = self.tokenizer.encode(rendered, add_special_tokens=False)
            bos = self.special_ids.get("bos")
            if bos is not None and (not ids or ids[0] != bos):
                ids = [bos] + ids
            return ids

    def encode_raw(self, prompt: str) -> List[int]:
        with self.tok_lock:
            return self.tokenizer.encode(prompt, add_special_tokens=True)


def _trim_stop_sequence(text: str, stops: List[str]) -> Tuple[str, bool]:
    if not stops:
        return text, False
    best_idx = -1
    for s in stops:
        if not s:
            continue
        idx = text.find(s)
        if idx != -1 and (best_idx == -1 or idx < best_idx):
            best_idx = idx
    if best_idx != -1:
        return text[:best_idx], True
    return text, False


class StopStringFilter:
    """Streaming stop strings: text that may be the start of one waits until the next tokens decide."""

    def __init__(self, stops: List[str]) -> None:
        self._stops = [s for s in stops if s]
        self._held = ""

    def push(self, delta: str) -> Tuple[str, bool]:
        """Returns (text that is safe to send, stop string found)."""
        text, hit = _trim_stop_sequence(self._held + delta, self._stops)
        self._held = ""
        if hit:
            return text, True
        for n in range(min(len(text), max(map(len, self._stops), default=0) - 1), 0, -1):
            if any(s.startswith(text[-n:]) for s in self._stops):
                text, self._held = text[:-n], text[-n:]
                break
        return text, False

    def flush(self) -> str:
        held, self._held = self._held, ""
        return held


class MuseHTTPHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "musej-http/1.0"

    @property
    def state(self) -> MuseFrontendState:
        return self.server.muse_state  # type: ignore[attr-defined]

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write(f"[muse_http] {self.address_string()} - {fmt % args}\n")
        sys.stderr.flush()

    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, x-api-key, anthropic-version")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def _send_json(self, code: int, obj: Dict[str, Any], extra_headers: Optional[Dict[str, str]] = None) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self._send_cors_headers()
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(raw)

    def _begin_sse(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        self._send_cors_headers()
        self.end_headers()

    def _write_sse(self, data_obj: Any, event: Optional[str] = None) -> bool:
        try:
            out = ""
            if event:
                out += f"event: {event}\n"
            if isinstance(data_obj, str):
                out += f"data: {data_obj}\n\n"
            else:
                out += f"data: {json.dumps(data_obj, ensure_ascii=False, separators=(',', ':'))}\n\n"
            self.wfile.write(out.encode("utf-8"))
            self.wfile.flush()
            return True
        except (BrokenPipeError, ConnectionResetError, OSError):
            return False

    def _check_auth(self) -> bool:
        key = self.state.api_key
        if not key:
            return True
        auth = self.headers.get("Authorization", "")
        xkey = self.headers.get("x-api-key", "")
        if auth == f"Bearer {key}" or xkey == key:
            return True
        self._send_json(401, {"error": {"message": "Invalid API key", "type": "authentication_error"}})
        return False

    _NUMERIC_PARAMS = {
        "max_tokens": int, "max_completion_tokens": int, "top_k": int, "seed": int,
        "temperature": float, "top_p": float, "min_p": float,
    }

    def _read_json_body(self) -> Optional[Dict[str, Any]]:
        cl = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(cl) if cl > 0 else b"{}"
        try:
            obj = json.loads(raw.decode("utf-8"))
            if not isinstance(obj, dict):
                raise ValueError("expected a JSON object")
            obj = {k: v for k, v in obj.items() if v is not None}  # null means "use the default"
            for key, cast in self._NUMERIC_PARAMS.items():
                if key in obj:
                    try:
                        obj[key] = cast(obj[key])
                    except (TypeError, ValueError, OverflowError):
                        raise ValueError(f"{key} must be a number") from None
            return obj
        except Exception as exc:
            self._send_json(400, {"error": {"message": f"Invalid JSON body: {exc}", "type": "invalid_request_error"}})
            return None

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._send_cors_headers()
        self.send_header("Content-Length", "0")
        self.send_header("Connection", "close")
        self.end_headers()

    def do_GET(self) -> None:
        path = urllib.parse.urlsplit(self.path).path
        if path == "/health":
            try:
                bh = self.state.backend.health()
                ok = bh.get("status") == "ok"
                bh["frontend"] = "muse_http_server"
                bh["model"] = self.state.model_name
                self._send_json(200 if ok else 503, bh)
            except Exception as exc:
                self._send_json(503, {"status": "unavailable", "error": str(exc)})
            return

        if path == "/v1/models":
            if not self._check_auth():
                return
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": self.state.model_name,
                            "object": "model",
                            "created": int(time.time()),
                            "owned_by": "musej",
                        }
                    ],
                },
            )
            return

        self._send_json(404, {"error": {"message": f"Unknown path: {path}", "type": "not_found"}})

    def do_POST(self) -> None:
        if not self._check_auth():
            return
        path = urllib.parse.urlsplit(self.path).path
        body = self._read_json_body()
        if body is None:
            return

        if path == "/v1/chat/completions":
            self._handle_openai_chat(body)
        elif path == "/v1/completions":
            self._handle_openai_completions(body)
        elif path == "/v1/messages":
            self._handle_anthropic_messages(body)
        else:
            self._send_json(404, {"error": {"message": f"Unknown path: {path}", "type": "not_found"}})

    def _build_backend_payload(self, prompt_ids: List[int], body: Dict[str, Any], default_max: int) -> Dict[str, Any]:
        max_tokens = body.get("max_completion_tokens") or body.get("max_tokens") or default_max
        temp = body.get("temperature")
        if temp is None:
            temp = self.state.default_temp
        seed = body.get("seed")
        if seed is None:
            seed = int(time.time_ns() & 0x7FFFFFFF) if float(temp) > 0 else 42
        payload: Dict[str, Any] = {
            "prompt_tokens": prompt_ids,
            "max_tokens": int(max_tokens),
            "temperature": float(temp),
            "top_k": int(body.get("top_k", 64)),
            "top_p": float(body.get("top_p", 0.95)),
            "min_p": float(body.get("min_p", 0.0)),
            "seed": int(seed),
            "ignore_eos": bool(body.get("ignore_eos", False)),
        }
        if "clear_cache" in body:
            payload["clear_cache"] = bool(body["clear_cache"])
        if "enable_dflash2" in body:
            payload["enable_dflash2"] = bool(body["enable_dflash2"])
        return payload

    # ------------------------------------------------------------------------
    # OpenAI /v1/chat/completions
    # ------------------------------------------------------------------------
    def _handle_openai_chat(self, body: Dict[str, Any]) -> None:
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            self._send_json(400, {"error": {"message": "messages must be a non-empty list", "type": "invalid_request_error"}})
            return

        tools = body.get("tools")
        tool_schemas = _extract_tool_schemas(tools)
        effort = body.get("reasoning_effort")
        resp_fmt = body.get("response_format")

        try:
            prompt_ids = self.state.render_chat_prompt(messages, tools=tools, reasoning_effort=effort, response_format=resp_fmt)
        except Exception as exc:
            self._send_json(400, {"error": {"message": f"Chat template error: {exc}", "type": "invalid_request_error"}})
            return

        stops_raw = body.get("stop")
        stops = [stops_raw] if isinstance(stops_raw, str) else (list(stops_raw) if isinstance(stops_raw, list) else [])
        stream = bool(body.get("stream", False))
        include_usage = bool((body.get("stream_options") or {}).get("include_usage", False))
        model_id = body.get("model") or self.state.model_name
        req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        max_tokens = int(body.get("max_completion_tokens") or body.get("max_tokens") or 4096)

        payload = self._build_backend_payload(prompt_ids, body, default_max=4096)
        parser = MuseChannelParser(self.state.tokenizer, self.state.special_ids, tool_schemas)

        if not stream:
            content_parts: List[str] = []
            reason_parts: List[str] = []
            tool_calls: List[Dict[str, Any]] = []
            stats: Dict[str, Any] = {}
            tok_count = 0
            stopped_by_seq = False

            gen = self.state.backend.stream_tokens(payload)
            for kind, val in gen:
                if kind == "error":
                    self._send_json(502, {"error": {"message": val, "type": "server_error"}})
                    return
                if kind == "stats":
                    stats = val
                    continue
                tok_count += 1
                for ev_type, ev_val in parser.feed(val):
                    if ev_type == "thinking":
                        reason_parts.append(ev_val)
                    elif ev_type == "text":
                        content_parts.append(ev_val)
                        if stops:
                            joined = "".join(content_parts)
                            trimmed, hit = _trim_stop_sequence(joined, stops)
                            if hit:
                                content_parts = [trimmed]
                                stopped_by_seq = True
                                break
                    elif ev_type == "tool_call":
                        tool_calls.append(ev_val)
                if stopped_by_seq:
                    gen.close()
                    break

            for ev_type, ev_val in parser.finish():
                if ev_type == "thinking":
                    reason_parts.append(ev_val)
                elif ev_type == "text" and not stopped_by_seq:
                    content_parts.append(ev_val)
                elif ev_type == "tool_call":
                    tool_calls.append(ev_val)

            full_content = "".join(content_parts)
            if stops:
                full_content, _ = _trim_stop_sequence(full_content, stops)
            full_reason = "".join(reason_parts)

            msg_obj: Dict[str, Any] = {"role": "assistant", "content": full_content if (full_content or not tool_calls) else None}
            if full_reason:
                msg_obj["reasoning_content"] = full_reason
            if tool_calls:
                msg_obj["tool_calls"] = [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {"name": tc["name"], "arguments": json.dumps(tc["arguments"], ensure_ascii=False)},
                    }
                    for tc in tool_calls
                ]
            finish_reason = "tool_calls" if tool_calls else ("length" if (tok_count >= max_tokens or stats.get("context_full")) and not stopped_by_seq else "stop")

            prompt_n = int(stats.get("prompt_tokens", len(prompt_ids)))
            cached_n = int(stats.get("cached_tokens", 0))
            comp_n = int(stats.get("completion_tokens", tok_count))
            extra_hdrs = {
                "x-muse-ttft-ms": f"{stats.get('ttft_ms', 0.0):.2f}",
                "x-muse-decode-tps": f"{stats.get('decode_tps', 0.0):.2f}",
                "x-muse-accept-len": f"{stats.get('avg_accept_len', 0.0):.2f}",
            }
            self._send_json(
                200,
                {
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "message": msg_obj, "finish_reason": finish_reason}],
                    "usage": {
                        "prompt_tokens": prompt_n,
                        "completion_tokens": comp_n,
                        "total_tokens": prompt_n + comp_n,
                        "prompt_tokens_details": {"cached_tokens": cached_n},
                    },
                },
                extra_headers=extra_hdrs,
            )
            return

        # Streaming SSE mode
        self._begin_sse()
        first_chunk = {
            "id": req_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_id,
            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
        }
        if not self._write_sse(first_chunk):
            return

        stats = {}
        tok_count = 0
        tc_index = 0
        has_tool_calls = False
        stopped_by_seq = False
        stop_filter = StopStringFilter(stops)

        def emit_text(text: str) -> bool:
            return not text or self._write_sse(
                {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}],
                }
            )

        def emit_held() -> bool:
            return emit_text(stop_filter.flush())

        def emit_events(events: List[Tuple[str, Any]]) -> bool:
            nonlocal tc_index, has_tool_calls, stopped_by_seq
            for ev_type, ev_val in events:
                if ev_type != "text" and not emit_held():
                    return False
                if ev_type == "thinking":
                    chunk = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{"index": 0, "delta": {"reasoning_content": ev_val}, "finish_reason": None}],
                    }
                    if not self._write_sse(chunk):
                        return False
                elif ev_type == "text":
                    to_send, stopped_by_seq = stop_filter.push(ev_val)
                    if not emit_text(to_send):
                        return False
                    if stopped_by_seq:
                        return False
                elif ev_type == "tool_call":
                    has_tool_calls = True
                    chunk = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": tc_index,
                                            "id": ev_val["id"],
                                            "type": "function",
                                            "function": {
                                                "name": ev_val["name"],
                                                "arguments": json.dumps(ev_val["arguments"], ensure_ascii=False),
                                            },
                                        }
                                    ]
                                },
                                "finish_reason": None,
                            }
                        ],
                    }
                    tc_index += 1
                    if not self._write_sse(chunk):
                        return False
            return True

        gen = self.state.backend.stream_tokens(payload)
        client_ok = True
        for kind, val in gen:
            if kind == "error":
                self._write_sse({"error": {"message": val, "type": "server_error"}})
                self._write_sse("[DONE]")
                return
            if kind == "stats":
                stats = val
                continue
            tok_count += 1
            if not emit_events(parser.feed(val)):
                client_ok = not stopped_by_seq
                gen.close()
                break

        if not stopped_by_seq and client_ok:
            if emit_events(parser.finish()):
                emit_held()

        finish_reason = "tool_calls" if has_tool_calls else ("length" if (tok_count >= max_tokens or stats.get("context_full")) and not stopped_by_seq else "stop")
        final_chunk: Dict[str, Any] = {
            "id": req_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_id,
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
        }
        self._write_sse(final_chunk)
        if include_usage:
            prompt_n = int(stats.get("prompt_tokens", len(prompt_ids)))
            cached_n = int(stats.get("cached_tokens", 0))
            comp_n = int(stats.get("completion_tokens", tok_count))
            self._write_sse(
                {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [],
                    "usage": {
                        "prompt_tokens": prompt_n,
                        "completion_tokens": comp_n,
                        "total_tokens": prompt_n + comp_n,
                        "prompt_tokens_details": {"cached_tokens": cached_n},
                    },
                }
            )
        self._write_sse("[DONE]")

    # ------------------------------------------------------------------------
    # OpenAI Legacy /v1/completions
    # ------------------------------------------------------------------------
    def _handle_openai_completions(self, body: Dict[str, Any]) -> None:
        prompt = body.get("prompt", "")
        if isinstance(prompt, list):
            if prompt and isinstance(prompt[0], int):
                prompt_ids = [int(x) for x in prompt]
            else:
                prompt_ids = self.state.encode_raw(str(prompt[0]) if prompt else "")
        else:
            prompt_ids = self.state.encode_raw(str(prompt))

        if not prompt_ids:
            self._send_json(400, {"error": {"message": "Empty prompt", "type": "invalid_request_error"}})
            return

        stops_raw = body.get("stop")
        stops = [stops_raw] if isinstance(stops_raw, str) else (list(stops_raw) if isinstance(stops_raw, list) else [])
        stream = bool(body.get("stream", False))
        model_id = body.get("model") or self.state.model_name
        req_id = f"cmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        max_tokens = int(body.get("max_tokens") or 512)
        payload = self._build_backend_payload(prompt_ids, body, default_max=512)
        eos_set = {x for x in (self.state.special_ids.get("eot"), self.state.special_ids.get("eos")) if x is not None}

        dec = IncrementalTextDecoder(self.state.tokenizer)
        stats: Dict[str, Any] = {}
        tok_count = 0

        if not stream:
            pieces: List[str] = []
            stopped_by_seq = False
            gen = self.state.backend.stream_tokens(payload)
            for kind, val in gen:
                if kind == "error":
                    self._send_json(502, {"error": {"message": val, "type": "server_error"}})
                    return
                if kind == "stats":
                    stats = val
                    continue
                if val in eos_set:
                    break
                tok_count += 1
                delta = dec.push(val)
                if delta:
                    pieces.append(delta)
                    if stops:
                        joined = "".join(pieces)
                        trimmed, hit = _trim_stop_sequence(joined, stops)
                        if hit:
                            pieces = [trimmed]
                            stopped_by_seq = True
                            gen.close()
                            break
            if not stopped_by_seq:
                tail = dec.flush()
                if tail:
                    pieces.append(tail)
            full_text = "".join(pieces)
            if stops:
                full_text, _ = _trim_stop_sequence(full_text, stops)
            prompt_n = int(stats.get("prompt_tokens", len(prompt_ids)))
            cached_n = int(stats.get("cached_tokens", 0))
            comp_n = int(stats.get("completion_tokens", tok_count))
            self._send_json(
                200,
                {
                    "id": req_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_id,
                    "choices": [
                        {
                            "text": full_text,
                            "index": 0,
                            "logprobs": None,
                            "finish_reason": "length" if (tok_count >= max_tokens or stats.get("context_full")) and not stopped_by_seq else "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": prompt_n,
                        "completion_tokens": comp_n,
                        "total_tokens": prompt_n + comp_n,
                        "prompt_tokens_details": {"cached_tokens": cached_n},
                    },
                },
            )
            return

        self._begin_sse()
        stop_filter = StopStringFilter(stops)
        stopped_by_seq = False
        gen = self.state.backend.stream_tokens(payload)
        for kind, val in gen:
            if kind == "error":
                self._write_sse({"error": {"message": val}})
                self._write_sse("[DONE]")
                return
            if kind == "stats":
                stats = val
                continue
            if val in eos_set:
                break
            tok_count += 1
            delta = dec.push(val)
            if delta:
                to_send, stopped_by_seq = stop_filter.push(delta)
                if to_send:
                    if not self._write_sse(
                        {
                            "id": req_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_id,
                            "choices": [{"text": to_send, "index": 0, "finish_reason": None}],
                        }
                    ):
                        gen.close()
                        return
                if stopped_by_seq:
                    gen.close()
                    break
        if not stopped_by_seq:
            tail, stopped_by_seq = stop_filter.push(dec.flush())
            if not stopped_by_seq:
                tail += stop_filter.flush()
            if tail:
                self._write_sse(
                    {
                        "id": req_id,
                        "object": "text_completion",
                        "created": created,
                        "model": model_id,
                        "choices": [{"text": tail, "index": 0, "finish_reason": None}],
                    }
                )
        self._write_sse(
            {
                "id": req_id,
                "object": "text_completion",
                "created": created,
                "model": model_id,
                "choices": [{"text": "", "index": 0, "finish_reason": "length" if (tok_count >= max_tokens or stats.get("context_full")) and not stopped_by_seq else "stop"}],
            }
        )
        self._write_sse("[DONE]")

    # ------------------------------------------------------------------------
    # Anthropic /v1/messages
    # ------------------------------------------------------------------------
    def _handle_anthropic_messages(self, body: Dict[str, Any]) -> None:
        if not body.get("messages"):
            self._send_json(400, {"type": "error", "error": {"type": "invalid_request_error", "message": "messages is required"}})
            return

        oai_msgs, oai_tools, effort = _anthropic_to_openai(body)
        tool_schemas = _extract_tool_schemas(oai_tools)
        try:
            prompt_ids = self.state.render_chat_prompt(oai_msgs, tools=oai_tools, reasoning_effort=effort)
        except Exception as exc:
            self._send_json(400, {"type": "error", "error": {"type": "invalid_request_error", "message": str(exc)}})
            return

        stops = list(body.get("stop_sequences") or [])
        stream = bool(body.get("stream", False))
        model_id = body.get("model") or self.state.model_name
        msg_id = f"msg_{uuid.uuid4().hex[:20]}"
        max_tokens = int(body.get("max_tokens") or 4096)

        payload = self._build_backend_payload(prompt_ids, body, default_max=4096)
        parser = MuseChannelParser(self.state.tokenizer, self.state.special_ids, tool_schemas)

        if not stream:
            think_parts: List[str] = []
            text_parts: List[str] = []
            tool_calls: List[Dict[str, Any]] = []
            stats: Dict[str, Any] = {}
            tok_count = 0
            stopped_by_seq = False

            gen = self.state.backend.stream_tokens(payload)
            for kind, val in gen:
                if kind == "error":
                    self._send_json(502, {"type": "error", "error": {"type": "api_error", "message": val}})
                    return
                if kind == "stats":
                    stats = val
                    continue
                tok_count += 1
                for ev_type, ev_val in parser.feed(val):
                    if ev_type == "thinking":
                        think_parts.append(ev_val)
                    elif ev_type == "text":
                        text_parts.append(ev_val)
                        if stops:
                            joined = "".join(text_parts)
                            trimmed, hit = _trim_stop_sequence(joined, stops)
                            if hit:
                                text_parts = [trimmed]
                                stopped_by_seq = True
                                break
                    elif ev_type == "tool_call":
                        tool_calls.append(ev_val)
                if stopped_by_seq:
                    gen.close()
                    break

            for ev_type, ev_val in parser.finish():
                if ev_type == "thinking":
                    think_parts.append(ev_val)
                elif ev_type == "text" and not stopped_by_seq:
                    text_parts.append(ev_val)
                elif ev_type == "tool_call":
                    tool_calls.append(ev_val)

            blocks: List[Dict[str, Any]] = []
            if think_parts:
                blocks.append({"type": "thinking", "thinking": "".join(think_parts)})
            txt = "".join(text_parts)
            if stops:
                txt, _ = _trim_stop_sequence(txt, stops)
            if txt or (not blocks and not tool_calls):
                blocks.append({"type": "text", "text": txt})
            for tc in tool_calls:
                blocks.append({"type": "tool_use", "id": tc["id"], "name": tc["name"], "input": tc["arguments"]})

            stop_reason = "tool_use" if tool_calls else ("stop_sequence" if stopped_by_seq else ("max_tokens" if (tok_count >= max_tokens or stats.get("context_full")) else "end_turn"))
            prompt_n = int(stats.get("prompt_tokens", len(prompt_ids)))
            cached_n = int(stats.get("cached_tokens", 0))
            comp_n = int(stats.get("completion_tokens", tok_count))
            self._send_json(
                200,
                {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": model_id,
                    "content": blocks,
                    "stop_reason": stop_reason,
                    "stop_sequence": None,
                    "usage": {
                        "input_tokens": max(0, prompt_n - cached_n),
                        "cache_read_input_tokens": cached_n,
                        "output_tokens": comp_n,
                    },
                },
            )
            return

        # Streaming Anthropic SSE mode
        self._begin_sse()
        if not self._write_sse(
            {
                "type": "message_start",
                "message": {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": model_id,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": len(prompt_ids), "output_tokens": 0},
                },
            },
            event="message_start",
        ):
            return

        blk_idx = -1
        cur_blk_type: Optional[str] = None
        has_tools = False
        stopped_by_seq = False
        stop_filter = StopStringFilter(stops)
        stats = {}
        tok_count = 0

        def close_block() -> bool:
            nonlocal cur_blk_type
            if cur_blk_type is not None:
                ok = self._write_sse({"type": "content_block_stop", "index": blk_idx}, event="content_block_stop")
                cur_blk_type = None
                return ok
            return True

        def open_block(btype: str, header: Dict[str, Any]) -> bool:
            nonlocal blk_idx, cur_blk_type
            if not close_block():
                return False
            blk_idx += 1
            cur_blk_type = btype
            return self._write_sse(
                {"type": "content_block_start", "index": blk_idx, "content_block": header},
                event="content_block_start",
            )

        def emit_text(text: str) -> bool:
            if not text:
                return True
            if cur_blk_type != "text" and not open_block("text", {"type": "text", "text": ""}):
                return False
            return self._write_sse(
                {"type": "content_block_delta", "index": blk_idx, "delta": {"type": "text_delta", "text": text}},
                event="content_block_delta",
            )

        def emit_held() -> bool:
            return emit_text(stop_filter.flush())

        def emit_events(events: List[Tuple[str, Any]]) -> bool:
            nonlocal has_tools, stopped_by_seq
            for ev_type, ev_val in events:
                if ev_type != "text" and not emit_held():
                    return False
                if ev_type == "thinking":
                    if cur_blk_type != "thinking":
                        if not open_block("thinking", {"type": "thinking", "thinking": ""}):
                            return False
                    if not self._write_sse(
                        {"type": "content_block_delta", "index": blk_idx, "delta": {"type": "thinking_delta", "thinking": ev_val}},
                        event="content_block_delta",
                    ):
                        return False
                elif ev_type == "text":
                    to_send, stopped_by_seq = stop_filter.push(ev_val)
                    if not emit_text(to_send):
                        return False
                    if stopped_by_seq:
                        return False
                elif ev_type == "tool_call":
                    has_tools = True
                    if not open_block("tool_use", {"type": "tool_use", "id": ev_val["id"], "name": ev_val["name"], "input": {}}):
                        return False
                    if not self._write_sse(
                        {
                            "type": "content_block_delta",
                            "index": blk_idx,
                            "delta": {"type": "input_json_delta", "partial_json": json.dumps(ev_val["arguments"], ensure_ascii=False)},
                        },
                        event="content_block_delta",
                    ):
                        return False
                    if not close_block():
                        return False
            return True

        gen = self.state.backend.stream_tokens(payload)
        client_ok = True
        for kind, val in gen:
            if kind == "error":
                self._write_sse({"type": "error", "error": {"type": "api_error", "message": val}}, event="error")
                return
            if kind == "stats":
                stats = val
                continue
            tok_count += 1
            if not emit_events(parser.feed(val)):
                client_ok = not stopped_by_seq
                gen.close()
                break

        if not stopped_by_seq and client_ok:
            if emit_events(parser.finish()):
                emit_held()
        close_block()

        stop_reason = "tool_use" if has_tools else ("stop_sequence" if stopped_by_seq else ("max_tokens" if (tok_count >= max_tokens or stats.get("context_full")) else "end_turn"))
        prompt_n = int(stats.get("prompt_tokens", len(prompt_ids)))
        cached_n = int(stats.get("cached_tokens", 0))
        comp_n = int(stats.get("completion_tokens", tok_count))
        self._write_sse(
            {
                "type": "message_delta",
                "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                "usage": {
                    "input_tokens": max(0, prompt_n - cached_n),
                    "cache_read_input_tokens": cached_n,
                    "output_tokens": comp_n,
                },
            },
            event="message_delta",
        )
        self._write_sse({"type": "message_stop"}, event="message_stop")


def main() -> None:
    ap = argparse.ArgumentParser(description="OpenAI & Anthropic Streaming SSE Frontend for Muse-Glimmer-1.5-30B")
    ap.add_argument("--model-dir", required=True, help="Path to Muse-Glimmer HF directory (with tokenizer.json & chat_template.jinja)")
    ap.add_argument("--model-name", default="muse-glimmer-1.5-30b", help="Exposed API model ID")
    ap.add_argument("--backend-host", default="127.0.0.1", help="muse_server host")
    ap.add_argument("--backend-port", type=int, default=8090, help="muse_server port")
    ap.add_argument("--host", default="0.0.0.0", help="HTTP bind address")
    ap.add_argument("--port", type=int, default=8000, help="HTTP bind port")
    ap.add_argument("--api-key", default=os.environ.get("MUSE_API_KEY", ""), help="Optional API key")
    ap.add_argument("--default-reasoning-effort", default="medium", choices=["low", "medium", "high", "xhigh"])
    ap.add_argument("--default-temperature", type=float, default=0.0)
    args = ap.parse_args()

    state = MuseFrontendState(
        model_dir=args.model_dir,
        model_name=args.model_name,
        backend_host=args.backend_host,
        backend_port=args.backend_port,
        api_key=args.api_key,
        default_effort=args.default_reasoning_effort,
        default_temp=args.default_temperature,
    )

    class _Server(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    srv = _Server((args.host, args.port), MuseHTTPHandler)
    srv.muse_state = state  # type: ignore[attr-defined]

    def _sig(_signum: int, _frame: Any) -> None:
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)

    print(
        f"[muse_http] Ready on http://{args.host}:{args.port} "
        f"(model={args.model_name}, backend=http://{args.backend_host}:{args.backend_port}, "
        f"special={state.special_ids})",
        flush=True,
    )
    srv.serve_forever()


if __name__ == "__main__":
    main()
