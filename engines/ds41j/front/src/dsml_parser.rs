//! Streaming & Non-Streaming Parallel DSML Tool-Call Parser.
//!
//! Invariants:
//!  1. NEVER scans for `<｜DSML｜ invoke>` inside `<think>...</think>` or outside
//!     `<｜DSML｜ calls>...</｜DSML｜ calls>` (eliminates phantom tool calls!).
//!  2. NEVER emits truncated/unclosed `<｜DSML｜ invoke>` in either full or streaming
//!     mode -> 100% exact parity on both valid and truncated completions!

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolParam {
    pub name: String,
    pub is_string: bool,
    pub value: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCall {
    pub name: String,
    pub params: Vec<ToolParam>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ContentSegment {
    Text(String),
    ToolUse(usize),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedCompletion {
    pub reasoning: String,
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
    pub segments: Vec<ContentSegment>,
    pub truncated_tool_call: bool,
}

const DSML_OPEN_PREFIX: &str = "<｜DSML｜";
const CALLS_OPEN: &str = "<｜DSML｜ calls>";
const CALLS_CLOSE: &str = "</｜DSML｜ calls>";
const INVOKE_OPEN_MARKER: &str = "<｜DSML｜ invoke";
const INVOKE_PREFIX: &str = "<｜DSML｜ invoke name=\"";
const INVOKE_CLOSE: &str = "</｜DSML｜ invoke>";
const PARAM_OPEN_MARKER: &str = "<｜DSML｜ parameter";
const PARAM_PREFIX: &str = "<｜DSML｜ parameter name=\"";
const PARAM_CLOSE: &str = "</｜DSML｜ parameter>";

fn split_thinking(raw: &str, thinking_prefilled: bool) -> (&str, &str) {
    if !thinking_prefilled {
        return ("", raw);
    }
    if let Some(end_t) = raw.find("</think>") {
        (raw[..end_t].trim_start_matches('\n'), &raw[end_t + "</think>".len()..])
    } else {
        (raw.trim_start_matches('\n'), "")
    }
}

#[allow(dead_code)]
pub fn parse_dsml_completion(raw: &str) -> ParsedCompletion {
    parse_dsml_completion_with_think(raw, false)
}

pub fn parse_completion_with_think(raw: &str, thinking_prefilled: bool, parse_tools: bool) -> ParsedCompletion {
    if parse_tools {
        return parse_dsml_completion_with_think(raw, thinking_prefilled);
    }
    let (reasoning_slice, rest) = split_thinking(raw, thinking_prefilled);
    let content = rest.trim().to_string();
    let segments = if content.is_empty() {
        Vec::new()
    } else {
        vec![ContentSegment::Text(content.clone())]
    };
    ParsedCompletion {
        reasoning: reasoning_slice.to_string(),
        content,
        tool_calls: Vec::new(),
        segments,
        truncated_tool_call: false,
    }
}

fn push_full_prose_segment(
    text: &str,
    emitted_prose: &mut bool,
    pending_ws: &mut String,
    content: &mut String,
    segments: &mut Vec<ContentSegment>,
) {
    if text.is_empty() {
        return;
    }
    let emit = if !*emitted_prose {
        let s = text.trim_start();
        let core = s.trim_end();
        if core.is_empty() {
            return;
        }
        *emitted_prose = true;
        pending_ws.push_str(&s[core.len()..]);
        core.to_string()
    } else {
        let core = text.trim_end();
        if core.is_empty() {
            pending_ws.push_str(text);
            return;
        }
        let mut s = std::mem::take(pending_ws);
        s.push_str(core);
        pending_ws.push_str(&text[core.len()..]);
        s
    };
    content.push_str(&emit);
    if let Some(ContentSegment::Text(prev)) = segments.last_mut() {
        prev.push_str(&emit);
    } else {
        segments.push(ContentSegment::Text(emit));
    }
}

pub fn parse_dsml_completion_with_think(raw: &str, thinking_prefilled: bool) -> ParsedCompletion {
    let (reasoning_slice, rest) = split_thinking(raw, thinking_prefilled);
    let mut content = String::new();
    let mut tool_calls = Vec::new();
    let mut segments = Vec::new();
    let mut emitted_prose = false;
    let mut pending_ws = String::new();
    let mut truncated_tool_call = false;
    let mut cur = 0usize;

    while let Some(rel_open) = rest[cur..].find(CALLS_OPEN) {
        let open_pos = cur + rel_open;
        push_full_prose_segment(
            &rest[cur..open_pos],
            &mut emitted_prose,
            &mut pending_ws,
            &mut content,
            &mut segments,
        );
        let body_start = open_pos + CALLS_OPEN.len();
        let (block, next_cur) = match rest[body_start..].find(CALLS_CLOSE) {
            Some(rel_close) => (&rest[body_start..body_start + rel_close], body_start + rel_close + CALLS_CLOSE.len()),
            None => (&rest[body_start..], rest.len()),
        };
        parse_complete_invokes_in_block(block, &mut tool_calls, &mut segments, &mut truncated_tool_call);
        cur = next_cur;
    }
    push_full_prose_segment(
        &rest[cur..],
        &mut emitted_prose,
        &mut pending_ws,
        &mut content,
        &mut segments,
    );

    ParsedCompletion {
        reasoning: reasoning_slice.to_string(),
        content,
        tool_calls,
        segments,
        truncated_tool_call,
    }
}

/// Strictly parses ONLY properly closed `<｜DSML｜ invoke ...>...</｜DSML｜ invoke>` entries,
/// flagging `truncated_tool_call` on any incomplete invoke opener/header, unclosed invoke
/// (including before a subsequent invoke opener), incomplete parameter opener/header, or
/// unclosed parameter before `</｜DSML｜ invoke>` / `</｜DSML｜ calls>` / EOS.
fn parse_complete_invokes_in_block(
    block: &str,
    out: &mut Vec<ToolCall>,
    segments: &mut Vec<ContentSegment>,
    truncated_tool_call: &mut bool,
) {
    let mut cur = 0usize;
    while let Some(rel) = block[cur..].find(INVOKE_OPEN_MARKER) {
        let inv_start = cur + rel;
        if !block[inv_start..].starts_with(INVOKE_PREFIX) {
            *truncated_tool_call = true;
            cur = inv_start + INVOKE_OPEN_MARKER.len();
            continue;
        }
        let name_start = inv_start + INVOKE_PREFIX.len();
        let next_inv_after_name = block[name_start..].find(INVOKE_OPEN_MARKER);
        let name_end_rel = block[name_start..].find("\">");
        let Some(name_end_rel) = name_end_rel else {
            *truncated_tool_call = true;
            if let Some(ni) = next_inv_after_name {
                cur = name_start + ni;
                continue;
            }
            break;
        };
        if let Some(ni) = next_inv_after_name {
            if ni < name_end_rel + 2 {
                *truncated_tool_call = true;
                cur = name_start + ni;
                continue;
            }
        }
        let name = block[name_start..name_start + name_end_rel].to_string();
        let body_start = name_start + name_end_rel + 2;
        let inv_close_rel = block[body_start..].find(INVOKE_CLOSE);
        let next_inv_rel = block[body_start..].find(INVOKE_OPEN_MARKER);
        if let Some(ni) = next_inv_rel {
            if inv_close_rel.is_none_or(|ic| ni < ic) {
                // Unclosed invoke terminated by a new invoke opener: resume at the new opener.
                *truncated_tool_call = true;
                cur = body_start + ni;
                continue;
            }
        }
        // Strict: ignore truncated/unclosed invoke!
        let Some(body_end_rel) = inv_close_rel else {
            *truncated_tool_call = true;
            break;
        };
        let body_end = body_start + body_end_rel;
        let inv_body = &block[body_start..body_end];
        let mut params = Vec::new();
        let mut pc = 0usize;
        let mut invoke_truncated = false;
        while let Some(prel) = inv_body[pc..].find(DSML_OPEN_PREFIX) {
            let p_start = pc + prel;
            if !inv_body[p_start..].starts_with(PARAM_PREFIX) {
                invoke_truncated = true;
                break;
            }
            let pns = p_start + PARAM_PREFIX.len();
            let Some(pne_rel) = inv_body[pns..].find("\" string=\"") else {
                invoke_truncated = true;
                break;
            };
            let pname = inv_body[pns..pns + pne_rel].to_string();
            let flag_start = pns + pne_rel + "\" string=\"".len();
            let Some(flag_end_rel) = inv_body[flag_start..].find("\">") else {
                invoke_truncated = true;
                break;
            };
            let is_string = match &inv_body[flag_start..flag_start + flag_end_rel] {
                "true" => true,
                "false" => false,
                _ => {
                    invoke_truncated = true;
                    break;
                }
            };
            if pname.contains(DSML_OPEN_PREFIX) {
                invoke_truncated = true;
                break;
            }
            let val_start = flag_start + flag_end_rel + 2;
            let Some(val_end_rel) = inv_body[val_start..].find(PARAM_CLOSE) else {
                invoke_truncated = true;
                break;
            };
            // An unclosed parameter followed by another parameter opener must never
            // consume the later parameter's closing tag.
            if let Some(next_param_rel) = inv_body[val_start..val_start + val_end_rel].find(PARAM_OPEN_MARKER) {
                let _ = next_param_rel;
                invoke_truncated = true;
                break;
            }
            let val_end = val_start + val_end_rel;
            params.push(ToolParam {
                name: pname,
                is_string,
                value: inv_body[val_start..val_end].to_string(),
            });
            pc = val_end + PARAM_CLOSE.len();
        }
        cur = body_end + INVOKE_CLOSE.len();
        if invoke_truncated {
            *truncated_tool_call = true;
            continue;
        }
        let idx = out.len();
        out.push(ToolCall { name, params });
        segments.push(ContentSegment::ToolUse(idx));
    }
}

/// Streaming events emitted incrementally by [`StreamingDsmlSseState`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamEvent {
    ReasoningDelta(String),
    TextDelta(String),
    ToolStart { index: usize, name: String },
    ToolArgsDelta { index: usize, json_delta: String },
    ToolEnd { index: usize },
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum DsmlStreamPhase {
    Thinking,
    Prose,
    InCalls,
    InInvoke { index: usize, param_count: usize },
    InStringParam { index: usize, param_count: usize },
    InRawParam {
        index: usize,
        param_count: usize,
        key_prefix: String,
        raw_value: String,
    },
}

fn suffix_prefix_holdback(s: &str, needle: &str) -> usize {
    let sb = s.as_bytes();
    let nb = needle.as_bytes();
    let max_len = sb.len().min(nb.len().saturating_sub(1));
    for len in (1..=max_len).rev() {
        if sb.ends_with(&nb[..len]) {
            return len;
        }
    }
    0
}

fn char_boundary_floor(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ParamBoundary {
    ParamClose,
    InvokeClose,
    CallsClose,
    InvokeOpen,
    ParamOpen,
}

fn find_earliest_param_boundary(s: &str) -> Option<(usize, usize, ParamBoundary)> {
    let mut best: Option<(usize, usize, ParamBoundary)> = None;
    for (needle, kind) in [
        (PARAM_CLOSE, ParamBoundary::ParamClose),
        (INVOKE_CLOSE, ParamBoundary::InvokeClose),
        (CALLS_CLOSE, ParamBoundary::CallsClose),
        (INVOKE_OPEN_MARKER, ParamBoundary::InvokeOpen),
        (PARAM_OPEN_MARKER, ParamBoundary::ParamOpen),
    ] {
        if let Some(pos) = s.find(needle) {
            if best.is_none_or(|(bpos, _, _)| pos < bpos) {
                best = Some((pos, needle.len(), kind));
            }
        }
    }
    best
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum InvokeBoundary {
    InvokeClose,
    CallsClose,
    InvokeOpen,
}

fn find_earliest_invoke_boundary(s: &str) -> Option<(usize, usize, InvokeBoundary)> {
    let mut best: Option<(usize, usize, InvokeBoundary)> = None;
    for (needle, kind) in [
        (INVOKE_CLOSE, InvokeBoundary::InvokeClose),
        (CALLS_CLOSE, InvokeBoundary::CallsClose),
        (INVOKE_OPEN_MARKER, InvokeBoundary::InvokeOpen),
    ] {
        if let Some(pos) = s.find(needle) {
            if best.is_none_or(|(bpos, _, _)| pos < bpos) {
                best = Some((pos, needle.len(), kind));
            }
        }
    }
    best
}

fn push_coalesced_event(out: &mut Vec<StreamEvent>, ev: StreamEvent) {
    match (out.last_mut(), ev) {
        (Some(StreamEvent::ReasoningDelta(prev)), StreamEvent::ReasoningDelta(next)) => {
            prev.push_str(&next);
        }
        (Some(StreamEvent::TextDelta(prev)), StreamEvent::TextDelta(next)) => {
            prev.push_str(&next);
        }
        (
            Some(StreamEvent::ToolArgsDelta { index: prev_idx, json_delta: prev }),
            StreamEvent::ToolArgsDelta { index, json_delta },
        ) if *prev_idx == index => {
            prev.push_str(&json_delta);
        }
        (_, ev) => out.push(ev),
    }
}

/// Deterministic incremental SSE state machine shared by OpenAI `/v1/chat/completions`
/// (with or without `tools`) and Anthropic `/v1/messages` (`stream: true`).
///
/// Streams thinking (`</think>`), prose (`<｜DSML｜ calls>` holdback), and live tool-call
/// headers + incremental JSON argument deltas (`string="true"` streamed live; `string="false"`
/// formatted via `format_non_string` on `</｜DSML｜ parameter>`).
pub struct StreamingDsmlSseState {
    parse_tools: bool,
    phase: DsmlStreamPhase,
    buf: String,
    seen_reasoning_non_nl: bool,
    emitted_prose: bool,
    pending_ws: String,
    next_tool_index: usize,
    completed_tool_calls: usize,
    truncated_tool_call: bool,
}

impl StreamingDsmlSseState {
    pub fn new(thinking_prefilled: bool, parse_tools: bool) -> Self {
        Self {
            parse_tools,
            phase: if thinking_prefilled {
                DsmlStreamPhase::Thinking
            } else {
                DsmlStreamPhase::Prose
            },
            buf: String::with_capacity(128),
            seen_reasoning_non_nl: false,
            emitted_prose: false,
            pending_ws: String::new(),
            next_tool_index: 0,
            completed_tool_calls: 0,
            truncated_tool_call: false,
        }
    }

    pub fn completed_tool_calls(&self) -> usize {
        self.completed_tool_calls
    }

    pub fn had_truncated_tool_call(&self) -> bool {
        self.truncated_tool_call
    }

    fn emit_prose_segment(&mut self, text: &str, out: &mut Vec<StreamEvent>) {
        if text.is_empty() {
            return;
        }
        if !self.emitted_prose {
            let s = text.trim_start();
            let core = s.trim_end();
            if !core.is_empty() {
                self.emitted_prose = true;
                push_coalesced_event(out, StreamEvent::TextDelta(core.to_string()));
                self.pending_ws.push_str(&s[core.len()..]);
            }
        } else {
            let core = text.trim_end();
            if !core.is_empty() {
                let mut s = std::mem::take(&mut self.pending_ws);
                s.push_str(core);
                push_coalesced_event(out, StreamEvent::TextDelta(s));
                self.pending_ws.push_str(&text[core.len()..]);
            } else {
                self.pending_ws.push_str(text);
            }
        }
    }

    pub fn push_str<F>(
        &mut self,
        delta: &str,
        is_done: bool,
        format_non_string: &F,
        out: &mut Vec<StreamEvent>,
    ) where
        F: Fn(&str) -> String,
    {
        self.buf.push_str(delta);

        loop {
            match self.phase {
                DsmlStreamPhase::Thinking => {
                    if let Some(pos) = self.buf.find("</think>") {
                        let raw_r = &self.buf[..pos];
                        let emit = if self.seen_reasoning_non_nl {
                            raw_r
                        } else {
                            raw_r.trim_start_matches('\n')
                        };
                        if !emit.is_empty() {
                            self.seen_reasoning_non_nl = true;
                            push_coalesced_event(out, StreamEvent::ReasoningDelta(emit.to_string()));
                        }
                        self.buf.drain(..pos + "</think>".len());
                        self.phase = DsmlStreamPhase::Prose;
                        continue;
                    }
                    if is_done {
                        let raw_r = self.buf.as_str();
                        let emit = if self.seen_reasoning_non_nl {
                            raw_r
                        } else {
                            raw_r.trim_start_matches('\n')
                        };
                        if !emit.is_empty() {
                            self.seen_reasoning_non_nl = true;
                            push_coalesced_event(out, StreamEvent::ReasoningDelta(emit.to_string()));
                        }
                        self.buf.clear();
                        break;
                    }
                    let hb = suffix_prefix_holdback(&self.buf, "</think>");
                    let cut = char_boundary_floor(&self.buf, self.buf.len().saturating_sub(hb));
                    if cut > 0 {
                        let chunk = &self.buf[..cut];
                        let emit = if self.seen_reasoning_non_nl {
                            chunk
                        } else {
                            chunk.trim_start_matches('\n')
                        };
                        if !emit.is_empty() {
                            self.seen_reasoning_non_nl = true;
                            push_coalesced_event(out, StreamEvent::ReasoningDelta(emit.to_string()));
                        }
                        self.buf.drain(..cut);
                    }
                    break;
                }

                DsmlStreamPhase::Prose if !self.parse_tools => {
                    if !self.buf.is_empty() {
                        let text = std::mem::take(&mut self.buf);
                        self.emit_prose_segment(&text, out);
                    }
                    if is_done {
                        self.pending_ws.clear();
                    }
                    break;
                }

                DsmlStreamPhase::Prose => {
                    if let Some(open_pos) = self.buf.find(CALLS_OPEN) {
                        let before = self.buf[..open_pos].to_string();
                        self.buf.drain(..open_pos + CALLS_OPEN.len());
                        self.emit_prose_segment(&before, out);
                        self.phase = DsmlStreamPhase::InCalls;
                        continue;
                    }
                    if is_done {
                        if !self.buf.is_empty() {
                            let tail = std::mem::take(&mut self.buf);
                            self.emit_prose_segment(&tail, out);
                        }
                        self.pending_ws.clear();
                        break;
                    }
                    let hb = suffix_prefix_holdback(&self.buf, CALLS_OPEN);
                    let safe_end = char_boundary_floor(&self.buf, self.buf.len().saturating_sub(hb));
                    if safe_end > 0 {
                        let safe = self.buf[..safe_end].to_string();
                        self.buf.drain(..safe_end);
                        self.emit_prose_segment(&safe, out);
                    }
                    break;
                }

                DsmlStreamPhase::InCalls => {
                    let inv_marker_pos = self.buf.find(INVOKE_OPEN_MARKER);
                    let close_pos = self.buf.find(CALLS_CLOSE);
                    match (inv_marker_pos, close_pos) {
                        (None, Some(cp)) => {
                            self.buf.drain(..cp + CALLS_CLOSE.len());
                            self.phase = DsmlStreamPhase::Prose;
                            continue;
                        }
                        (Some(ip), Some(cp)) if cp < ip => {
                            self.buf.drain(..cp + CALLS_CLOSE.len());
                            self.phase = DsmlStreamPhase::Prose;
                            continue;
                        }
                        (Some(ip), maybe_cp) => {
                            let rest_from_ip = &self.buf[ip..];
                            if !rest_from_ip.starts_with(INVOKE_PREFIX) {
                                // Still waiting for the rest of `INVOKE_PREFIX` unless a later
                                // boundary or non-prefix character or EOS proves truncation.
                                if !is_done
                                    && maybe_cp.is_none()
                                    && INVOKE_PREFIX.starts_with(rest_from_ip)
                                {
                                    if ip > 0 {
                                        self.buf.drain(..ip);
                                    }
                                    break;
                                }
                                self.truncated_tool_call = true;
                                if let Some(cp) = maybe_cp {
                                    // Check if another invoke opener appears before CALLS_CLOSE.
                                    if let Some(next_rel) =
                                        self.buf[ip + INVOKE_OPEN_MARKER.len()..cp]
                                            .find(INVOKE_OPEN_MARKER)
                                    {
                                        self.buf.drain(..ip + INVOKE_OPEN_MARKER.len() + next_rel);
                                    } else {
                                        self.buf.drain(..cp + CALLS_CLOSE.len());
                                        self.phase = DsmlStreamPhase::Prose;
                                    }
                                    continue;
                                }
                                self.buf.drain(..ip + INVOKE_OPEN_MARKER.len());
                                if is_done && self.buf.is_empty() {
                                    break;
                                }
                                continue;
                            }
                            let name_start = ip + INVOKE_PREFIX.len();
                            let next_inv_after = self.buf[name_start..].find(INVOKE_OPEN_MARKER);
                            if let Some(name_end_rel) = self.buf[name_start..].find("\">") {
                                let header_end = name_start + name_end_rel + 2;
                                if let Some(ni_rel) = next_inv_after {
                                    let ni = name_start + ni_rel;
                                    if ni < header_end && maybe_cp.is_none_or(|cp| ni < cp) {
                                        self.buf.drain(..ni);
                                        self.truncated_tool_call = true;
                                        continue;
                                    }
                                }
                                if let Some(cp) = maybe_cp {
                                    if cp < header_end {
                                        self.buf.drain(..cp + CALLS_CLOSE.len());
                                        self.truncated_tool_call = true;
                                        self.phase = DsmlStreamPhase::Prose;
                                        continue;
                                    }
                                }
                                let name = self.buf[name_start..name_start + name_end_rel].to_string();
                                self.buf.drain(..header_end);
                                let index = self.next_tool_index;
                                self.next_tool_index += 1;
                                out.push(StreamEvent::ToolStart { index, name });
                                push_coalesced_event(
                                    out,
                                    StreamEvent::ToolArgsDelta {
                                        index,
                                        json_delta: "{".to_string(),
                                    },
                                );
                                self.phase = DsmlStreamPhase::InInvoke {
                                    index,
                                    param_count: 0,
                                };
                                continue;
                            }
                            if let Some(ni_rel) = next_inv_after {
                                let ni = name_start + ni_rel;
                                if maybe_cp.is_none_or(|cp| ni < cp) {
                                    self.buf.drain(..ni);
                                    self.truncated_tool_call = true;
                                    continue;
                                }
                            }
                            if let Some(cp) = maybe_cp {
                                self.buf.drain(..cp + CALLS_CLOSE.len());
                                self.truncated_tool_call = true;
                                self.phase = DsmlStreamPhase::Prose;
                                continue;
                            }
                            if is_done {
                                self.truncated_tool_call = true;
                                self.buf.clear();
                                break;
                            }
                            if ip > 0 {
                                self.buf.drain(..ip);
                            }
                            break;
                        }
                        (None, None) => {
                            if is_done {
                                self.buf.clear();
                                break;
                            }
                            let hb = suffix_prefix_holdback(&self.buf, INVOKE_OPEN_MARKER)
                                .max(suffix_prefix_holdback(&self.buf, CALLS_CLOSE));
                            let drop_len =
                                char_boundary_floor(&self.buf, self.buf.len().saturating_sub(hb));
                            if drop_len > 0 {
                                self.buf.drain(..drop_len);
                            }
                            break;
                        }
                    }
                }

                DsmlStreamPhase::InInvoke { index, param_count } => {
                    let dsml_marker_pos = self.buf.find(DSML_OPEN_PREFIX);
                    let earliest_boundary = find_earliest_invoke_boundary(&self.buf);

                    if let Some((bpos, blen, bkind)) = earliest_boundary {
                        if dsml_marker_pos.is_none_or(|pp| bpos <= pp) {
                            match bkind {
                                InvokeBoundary::InvokeClose => {
                                    self.buf.drain(..bpos + blen);
                                    push_coalesced_event(
                                        out,
                                        StreamEvent::ToolArgsDelta {
                                            index,
                                            json_delta: "}".to_string(),
                                        },
                                    );
                                    out.push(StreamEvent::ToolEnd { index });
                                    self.completed_tool_calls += 1;
                                    self.phase = DsmlStreamPhase::InCalls;
                                }
                                InvokeBoundary::CallsClose => {
                                    self.buf.drain(..bpos + blen);
                                    out.push(StreamEvent::ToolEnd { index });
                                    self.truncated_tool_call = true;
                                    self.phase = DsmlStreamPhase::Prose;
                                }
                                InvokeBoundary::InvokeOpen => {
                                    // Unclosed invoke followed by another invoke opener: leave JSON
                                    // unclosed, mark truncated, and preserve the next opener for InCalls.
                                    self.buf.drain(..bpos);
                                    out.push(StreamEvent::ToolEnd { index });
                                    self.truncated_tool_call = true;
                                    self.phase = DsmlStreamPhase::InCalls;
                                }
                            }
                            continue;
                        }
                    }

                    if let Some(pp) = dsml_marker_pos {
                        let rest_from_pp = &self.buf[pp..];
                        if !rest_from_pp.starts_with(PARAM_PREFIX) {
                            if !is_done
                                && earliest_boundary.is_none()
                                && (PARAM_PREFIX.starts_with(rest_from_pp)
                                    || INVOKE_OPEN_MARKER.starts_with(rest_from_pp))
                            {
                                if pp > 0 {
                                    self.buf.drain(..pp);
                                }
                                break;
                            }
                            // Malformed or partial DSML opener (e.g. `<｜DSML｜ param`) before
                            // close/next-invoke/EOS: treat as truncated and leave JSON unclosed.
                            if let Some((bpos, blen, bkind)) = earliest_boundary {
                                match bkind {
                                    InvokeBoundary::InvokeOpen => self.buf.drain(..bpos),
                                    InvokeBoundary::InvokeClose | InvokeBoundary::CallsClose => {
                                        self.buf.drain(..bpos + blen)
                                    }
                                };
                                out.push(StreamEvent::ToolEnd { index });
                                self.truncated_tool_call = true;
                                self.phase = if bkind == InvokeBoundary::CallsClose {
                                    DsmlStreamPhase::Prose
                                } else {
                                    DsmlStreamPhase::InCalls
                                };
                                continue;
                            }
                            if is_done {
                                out.push(StreamEvent::ToolEnd { index });
                                self.truncated_tool_call = true;
                                self.buf.clear();
                                self.phase = DsmlStreamPhase::Prose;
                                break;
                            }
                            if pp > 0 {
                                self.buf.drain(..pp);
                            }
                            break;
                        }
                        let pns = pp + PARAM_PREFIX.len();
                        let header_parsed = self.buf[pns..].find("\" string=\"").and_then(|pne_rel| {
                            let flag_start = pns + pne_rel + "\" string=\"".len();
                            self.buf[flag_start..].find("\">").map(|flag_end_rel| {
                                (pne_rel, flag_start, flag_end_rel, flag_start + flag_end_rel + 2)
                            })
                        });
                        if let Some((pne_rel, flag_start, flag_end_rel, header_end)) = header_parsed {
                            if let Some((bpos, blen, bkind)) = earliest_boundary {
                                if bpos < header_end {
                                    match bkind {
                                        InvokeBoundary::InvokeOpen => self.buf.drain(..bpos),
                                        InvokeBoundary::InvokeClose | InvokeBoundary::CallsClose => {
                                            self.buf.drain(..bpos + blen)
                                        }
                                    };
                                    out.push(StreamEvent::ToolEnd { index });
                                    self.truncated_tool_call = true;
                                    self.phase = if bkind == InvokeBoundary::CallsClose {
                                        DsmlStreamPhase::Prose
                                    } else {
                                        DsmlStreamPhase::InCalls
                                    };
                                    continue;
                                }
                            }
                            let pname_slice = &self.buf[pns..pns + pne_rel];
                            let flag_slice = &self.buf[flag_start..flag_start + flag_end_rel];
                            let valid_flag = matches!(flag_slice, "true" | "false");
                            if !valid_flag || pname_slice.contains(DSML_OPEN_PREFIX) {
                                // Incomplete parameter header containing a nested DSML opener or
                                // invalid `string="..."` value: mark truncated and leave JSON unclosed.
                                if let Some((bpos, blen, bkind)) = earliest_boundary {
                                    match bkind {
                                        InvokeBoundary::InvokeOpen => self.buf.drain(..bpos),
                                        InvokeBoundary::InvokeClose | InvokeBoundary::CallsClose => {
                                            self.buf.drain(..bpos + blen)
                                        }
                                    };
                                    out.push(StreamEvent::ToolEnd { index });
                                    self.truncated_tool_call = true;
                                    self.phase = if bkind == InvokeBoundary::CallsClose {
                                        DsmlStreamPhase::Prose
                                    } else {
                                        DsmlStreamPhase::InCalls
                                    };
                                } else {
                                    self.buf.drain(..header_end);
                                    out.push(StreamEvent::ToolEnd { index });
                                    self.truncated_tool_call = true;
                                    self.phase = DsmlStreamPhase::InCalls;
                                }
                                continue;
                            }
                            let pname = pname_slice.to_string();
                            let is_string = flag_slice == "true";
                            self.buf.drain(..header_end);
                            let mut key_prefix = String::with_capacity(pname.len() + 8);
                            if param_count > 0 {
                                key_prefix.push(',');
                            }
                            key_prefix.push('"');
                            crate::push_json_escaped(&mut key_prefix, &pname);
                            key_prefix.push_str("\":");
                            if is_string {
                                key_prefix.push('"');
                                push_coalesced_event(
                                    out,
                                    StreamEvent::ToolArgsDelta {
                                        index,
                                        json_delta: key_prefix,
                                    },
                                );
                                self.phase = DsmlStreamPhase::InStringParam {
                                    index,
                                    param_count: param_count + 1,
                                };
                            } else {
                                self.phase = DsmlStreamPhase::InRawParam {
                                    index,
                                    param_count: param_count + 1,
                                    key_prefix,
                                    raw_value: String::new(),
                                };
                            }
                            continue;
                        }
                        if let Some((bpos, blen, bkind)) = earliest_boundary {
                            match bkind {
                                InvokeBoundary::InvokeOpen => self.buf.drain(..bpos),
                                InvokeBoundary::InvokeClose | InvokeBoundary::CallsClose => {
                                    self.buf.drain(..bpos + blen)
                                }
                            };
                            out.push(StreamEvent::ToolEnd { index });
                            self.truncated_tool_call = true;
                            self.phase = if bkind == InvokeBoundary::CallsClose {
                                DsmlStreamPhase::Prose
                            } else {
                                DsmlStreamPhase::InCalls
                            };
                            continue;
                        }
                        if is_done {
                            // Never synthesize closing "}" on truncated invoke: leave JSON
                            // unparseable so clients never execute partial tool arguments.
                            out.push(StreamEvent::ToolEnd { index });
                            self.truncated_tool_call = true;
                            self.buf.clear();
                            self.phase = DsmlStreamPhase::Prose;
                            break;
                        }
                        if pp > 0 {
                            self.buf.drain(..pp);
                        }
                        break;
                    }

                    if is_done {
                        out.push(StreamEvent::ToolEnd { index });
                        self.truncated_tool_call = true;
                        self.buf.clear();
                        self.phase = DsmlStreamPhase::Prose;
                        break;
                    }
                    let hb = suffix_prefix_holdback(&self.buf, DSML_OPEN_PREFIX)
                        .max(suffix_prefix_holdback(&self.buf, INVOKE_CLOSE))
                        .max(suffix_prefix_holdback(&self.buf, CALLS_CLOSE));
                    let drop_len =
                        char_boundary_floor(&self.buf, self.buf.len().saturating_sub(hb));
                    if drop_len > 0 {
                        self.buf.drain(..drop_len);
                    }
                    break;
                }

                DsmlStreamPhase::InStringParam { index, param_count } => {
                    if let Some((pos, blen, kind)) = find_earliest_param_boundary(&self.buf) {
                        match kind {
                            ParamBoundary::ParamClose => {
                                let mut delta = String::with_capacity(pos + 8);
                                crate::push_json_escaped(&mut delta, &self.buf[..pos]);
                                delta.push('"');
                                push_coalesced_event(
                                    out,
                                    StreamEvent::ToolArgsDelta {
                                        index,
                                        json_delta: delta,
                                    },
                                );
                                self.buf.drain(..pos + blen);
                                self.phase = DsmlStreamPhase::InInvoke { index, param_count };
                            }
                            ParamBoundary::InvokeClose
                            | ParamBoundary::CallsClose
                            | ParamBoundary::InvokeOpen
                            | ParamBoundary::ParamOpen => {
                                if pos > 0 {
                                    let mut delta = String::with_capacity(pos + 8);
                                    crate::push_json_escaped(&mut delta, &self.buf[..pos]);
                                    push_coalesced_event(
                                        out,
                                        StreamEvent::ToolArgsDelta {
                                            index,
                                            json_delta: delta,
                                        },
                                    );
                                }
                                if kind == ParamBoundary::InvokeOpen {
                                    self.buf.drain(..pos);
                                } else {
                                    self.buf.drain(..pos + blen);
                                }
                                out.push(StreamEvent::ToolEnd { index });
                                self.truncated_tool_call = true;
                                self.phase = if kind == ParamBoundary::CallsClose {
                                    DsmlStreamPhase::Prose
                                } else {
                                    DsmlStreamPhase::InCalls
                                };
                            }
                        }
                        continue;
                    }
                    if is_done {
                        // Escape and emit remaining bytes of the unterminated string parameter
                        // without appending a closing quote or brace so clients never execute it.
                        if !self.buf.is_empty() {
                            let mut delta = String::with_capacity(self.buf.len() + 8);
                            crate::push_json_escaped(&mut delta, &self.buf);
                            push_coalesced_event(
                                out,
                                StreamEvent::ToolArgsDelta {
                                    index,
                                    json_delta: delta,
                                },
                            );
                        }
                        out.push(StreamEvent::ToolEnd { index });
                        self.truncated_tool_call = true;
                        self.buf.clear();
                        self.phase = DsmlStreamPhase::Prose;
                        break;
                    }
                    let hb = suffix_prefix_holdback(&self.buf, PARAM_CLOSE)
                        .max(suffix_prefix_holdback(&self.buf, INVOKE_CLOSE))
                        .max(suffix_prefix_holdback(&self.buf, CALLS_CLOSE))
                        .max(suffix_prefix_holdback(&self.buf, INVOKE_OPEN_MARKER))
                        .max(suffix_prefix_holdback(&self.buf, PARAM_OPEN_MARKER));
                    let cut = char_boundary_floor(&self.buf, self.buf.len().saturating_sub(hb));
                    if cut > 0 {
                        let mut delta = String::with_capacity(cut + 8);
                        crate::push_json_escaped(&mut delta, &self.buf[..cut]);
                        push_coalesced_event(
                            out,
                            StreamEvent::ToolArgsDelta {
                                index,
                                json_delta: delta,
                            },
                        );
                        self.buf.drain(..cut);
                    }
                    break;
                }

                DsmlStreamPhase::InRawParam { .. } => {
                    let DsmlStreamPhase::InRawParam {
                        index,
                        param_count,
                        mut key_prefix,
                        mut raw_value,
                    } = std::mem::replace(&mut self.phase, DsmlStreamPhase::Prose)
                    else {
                        unreachable!()
                    };

                    if let Some((pos, blen, kind)) = find_earliest_param_boundary(&self.buf) {
                        match kind {
                            ParamBoundary::ParamClose => {
                                raw_value.push_str(&self.buf[..pos]);
                                self.buf.drain(..pos + blen);
                                key_prefix.push_str(&format_non_string(&raw_value));
                                push_coalesced_event(
                                    out,
                                    StreamEvent::ToolArgsDelta {
                                        index,
                                        json_delta: key_prefix,
                                    },
                                );
                                self.phase = DsmlStreamPhase::InInvoke { index, param_count };
                            }
                            ParamBoundary::InvokeClose
                            | ParamBoundary::CallsClose
                            | ParamBoundary::InvokeOpen
                            | ParamBoundary::ParamOpen => {
                                // Premature closure of non-string parameter: do not synthesize
                                // JSON or count invocation as complete.
                                if kind == ParamBoundary::InvokeOpen {
                                    self.buf.drain(..pos);
                                } else {
                                    self.buf.drain(..pos + blen);
                                }
                                out.push(StreamEvent::ToolEnd { index });
                                self.truncated_tool_call = true;
                                self.phase = if kind == ParamBoundary::CallsClose {
                                    DsmlStreamPhase::Prose
                                } else {
                                    DsmlStreamPhase::InCalls
                                };
                            }
                        }
                        continue;
                    }
                    if is_done {
                        // Do not flush a partial raw value or synthesize "}": keep JSON
                        // unparseable so clients never execute a truncated tool call.
                        self.buf.clear();
                        out.push(StreamEvent::ToolEnd { index });
                        self.truncated_tool_call = true;
                        self.phase = DsmlStreamPhase::Prose;
                        break;
                    }
                    let hb = suffix_prefix_holdback(&self.buf, PARAM_CLOSE)
                        .max(suffix_prefix_holdback(&self.buf, INVOKE_CLOSE))
                        .max(suffix_prefix_holdback(&self.buf, CALLS_CLOSE))
                        .max(suffix_prefix_holdback(&self.buf, INVOKE_OPEN_MARKER))
                        .max(suffix_prefix_holdback(&self.buf, PARAM_OPEN_MARKER));
                    let cut = char_boundary_floor(&self.buf, self.buf.len().saturating_sub(hb));
                    if cut > 0 {
                        raw_value.push_str(&self.buf[..cut]);
                        self.buf.drain(..cut);
                    }
                    self.phase = DsmlStreamPhase::InRawParam {
                        index,
                        param_count,
                        key_prefix,
                        raw_value,
                    };
                    break;
                }
            }
        }
    }
}

/// Incremental streaming parser using the exact same `<think>` + `<｜DSML｜ calls>` scope rules.
#[derive(Default)]
#[allow(dead_code)]
pub struct StreamingDsmlParser {
    buf: String,
    emitted_calls: usize,
    thinking_prefilled: bool,
}

#[allow(dead_code)]
impl StreamingDsmlParser {
    pub fn with_thinking(thinking_prefilled: bool) -> Self {
        Self {
            buf: String::new(),
            emitted_calls: 0,
            thinking_prefilled,
        }
    }

    pub fn push_chunk(&mut self, delta: &str) -> Vec<ToolCall> {
        self.buf.push_str(delta);
        let parsed = parse_dsml_completion_with_think(&self.buf, self.thinking_prefilled);
        if parsed.tool_calls.len() > self.emitted_calls {
            let newly_closed = parsed.tool_calls[self.emitted_calls..].to_vec();
            self.emitted_calls = parsed.tool_calls.len();
            newly_closed
        } else {
            Vec::new()
        }
    }

    pub fn finish(&self) -> ParsedCompletion {
        parse_dsml_completion_with_think(&self.buf, self.thinking_prefilled)
    }
}

fn find_earliest_stop(haystack: &str, stops: &[String]) -> Option<(usize, String)> {
    let mut best: Option<(usize, &str)> = None;
    for seq in stops {
        if seq.is_empty() {
            continue;
        }
        if let Some(pos) = haystack.find(seq.as_str()) {
            if best.is_none_or(|(bpos, _)| pos < bpos) {
                best = Some((pos, seq.as_str()));
            }
        }
    }
    best.map(|(pos, seq)| (pos, seq.to_string()))
}

/// Truncate a completed raw decode at the earliest post-thinking stop sequence (if any).
pub fn truncate_at_stop_sequence<'a>(
    raw: &'a str,
    thinking_prefilled: bool,
    stops: &[String],
) -> (&'a str, Option<String>) {
    if stops.is_empty() {
        return (raw, None);
    }
    let post_start = if !thinking_prefilled {
        0
    } else if let Some(pos) = raw.find("</think>") {
        pos + "</think>".len()
    } else {
        return (raw, None);
    };
    if let Some((rel, seq)) = find_earliest_stop(&raw[post_start..], stops) {
        (&raw[..post_start + rel], Some(seq))
    } else {
        (raw, None)
    }
}

/// Streaming post-thinking stop-sequence filter with exact cross-chunk holdback.
/// Zero-cost pass-through when `stops` is empty.
pub struct PostThinkStopFilter {
    in_thinking: bool,
    stops: Vec<String>,
    buf: String,
    matched: Option<String>,
}

fn earliest_pending_stop_start(buf: &str, match_pos: usize, stops: &[String]) -> Option<usize> {
    let bb = buf.as_bytes();
    let mut best: Option<usize> = None;
    for s in stops {
        let sb = s.as_bytes();
        let max_len = bb.len().min(sb.len().saturating_sub(1));
        for len in 1..=max_len {
            let start = bb.len() - len;
            if start < match_pos && bb.ends_with(&sb[..len]) {
                best = Some(best.map_or(start, |b| b.min(start)));
            }
        }
    }
    best
}

impl PostThinkStopFilter {
    pub fn new(thinking_prefilled: bool, stops: Vec<String>) -> Self {
        Self {
            in_thinking: thinking_prefilled,
            stops,
            buf: String::new(),
            matched: None,
        }
    }

    pub fn is_active(&self) -> bool {
        !self.stops.is_empty()
    }

    pub fn matched(&self) -> Option<&str> {
        self.matched.as_deref()
    }

    pub fn push_str(&mut self, delta: &str, is_done: bool, out: &mut String) -> bool {
        if self.matched.is_some() {
            return true;
        }
        if self.stops.is_empty() {
            out.push_str(delta);
            return false;
        }
        self.buf.push_str(delta);
        loop {
            if self.in_thinking {
                if let Some(pos) = self.buf.find("</think>") {
                    let end = pos + "</think>".len();
                    out.push_str(&self.buf[..end]);
                    self.buf.drain(..end);
                    self.in_thinking = false;
                    continue;
                }
                if is_done {
                    out.push_str(&self.buf);
                    self.buf.clear();
                    break;
                }
                let hb = suffix_prefix_holdback(&self.buf, "</think>");
                let cut = char_boundary_floor(&self.buf, self.buf.len().saturating_sub(hb));
                if cut > 0 {
                    out.push_str(&self.buf[..cut]);
                    self.buf.drain(..cut);
                }
                break;
            }
            if let Some((pos, seq)) = find_earliest_stop(&self.buf, &self.stops) {
                if !is_done {
                    if let Some(pending_start) =
                        earliest_pending_stop_start(&self.buf, pos, &self.stops)
                    {
                        let cut = char_boundary_floor(&self.buf, pending_start);
                        if cut > 0 {
                            out.push_str(&self.buf[..cut]);
                            self.buf.drain(..cut);
                        }
                        break;
                    }
                }
                out.push_str(&self.buf[..pos]);
                self.buf.clear();
                self.matched = Some(seq);
                return true;
            }
            if is_done {
                out.push_str(&self.buf);
                self.buf.clear();
                break;
            }
            let hb = self
                .stops
                .iter()
                .map(|s| suffix_prefix_holdback(&self.buf, s))
                .max()
                .unwrap_or(0);
            let cut = char_boundary_floor(&self.buf, self.buf.len().saturating_sub(hb));
            if cut > 0 {
                out.push_str(&self.buf[..cut]);
                self.buf.drain(..cut);
            }
            break;
        }
        self.matched.is_some()
    }
}
