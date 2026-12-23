//! Clean-room DeepSeek-V4.1 DSML tool-call & thinking parser (both full and live streaming)
//! plus batch-invariant post-think stop-sequence filter.
//!
//! Guarantees exact parity between full buffered parsing and arbitrary 1-byte/random-split
//! live SSE streaming across all normal and truncated/malformed DSML cases.

use crate::template::{DSML_TOKEN, THINK_CLOSE};

pub const DSML_CALLS_OPEN: &str = "<｜DSML｜ calls>";
pub const DSML_CALLS_CLOSE: &str = "</｜DSML｜ calls>";
pub const DSML_INVOKE_PREFIX: &str = "<｜DSML｜ invoke";
pub const DSML_INVOKE_CLOSE: &str = "</｜DSML｜ invoke>";
pub const DSML_PARAM_PREFIX: &str = "<｜DSML｜ parameter";
pub const DSML_PARAM_CLOSE: &str = "</｜DSML｜ parameter>";
pub const DSML_ANY_OPEN: &str = "<｜DSML｜";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub name: String,
    pub arguments_json: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OrderedSegment {
    Text(String),
    ToolCall(ParsedToolCall),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedAssistantOutput {
    pub reasoning: String,
    pub content: String,
    pub tool_calls: Vec<ParsedToolCall>,
    pub segments: Vec<OrderedSegment>,
    pub truncated_tool_call: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StreamEvent {
    ReasoningDelta(String),
    TextDelta(String),
    ToolStart { index: usize, name: String },
    ToolArgsDelta { index: usize, json_delta: String },
    ToolEnd { index: usize },
}

/// Returns the length of the longest proper suffix of `buf` that is a prefix of any tag
/// in `tags`, clamped down to a valid UTF-8 char boundary.
pub fn suffix_prefix_holdback(buf: &str, tags: &[&str]) -> usize {
    let mut max_keep = 0usize;
    for &tag in tags {
        let cap = buf.len().min(tag.len().saturating_sub(1));
        for len in (1..=cap).rev() {
            if len <= max_keep {
                break;
            }
            if buf.is_char_boundary(buf.len() - len) && tag.as_bytes().starts_with(&buf.as_bytes()[buf.len() - len..]) {
                max_keep = len;
                break;
            }
        }
    }
    max_keep
}

/// Escape string content for embedding inside an already-open JSON string (`"..."`).
pub fn escape_json_str_body(s: &str, out: &mut String) {
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
}

/// Parse `<｜DSML｜ invoke name="...">` header; returns `Some((name, end_offset))` if complete,
/// `None` if more bytes are needed, or `Err(())` if malformed.
fn parse_invoke_header(s: &str) -> Result<Option<(String, usize)>, ()> {
    if !s.starts_with(DSML_INVOKE_PREFIX) {
        return Err(());
    }
    let after_prefix = &s[DSML_INVOKE_PREFIX.len()..];
    let Some(gt_rel) = after_prefix.find('>') else {
        // Check if another DSML tag opened inside the unfinished header
        if after_prefix.contains(DSML_ANY_OPEN) || after_prefix.contains("</｜DSML｜") {
            return Err(());
        }
        return Ok(None);
    };
    let attr = &after_prefix[..gt_rel];
    let end_off = DSML_INVOKE_PREFIX.len() + gt_rel + 1;
    let trimmed = attr.trim();
    let Some(rest) = trimmed.strip_prefix("name=\"") else {
        return Err(());
    };
    let Some(name) = rest.strip_suffix('"') else {
        return Err(());
    };
    if name.is_empty() || name.contains('"') || name.contains(DSML_TOKEN) {
        return Err(());
    }
    Ok(Some((name.to_string(), end_off)))
}

/// Parse `<｜DSML｜ parameter name="..." string="true|false">` header.
fn parse_param_header(s: &str) -> Result<Option<(String, bool, usize)>, ()> {
    if !s.starts_with(DSML_PARAM_PREFIX) {
        return Err(());
    }
    let after_prefix = &s[DSML_PARAM_PREFIX.len()..];
    let Some(gt_rel) = after_prefix.find('>') else {
        if after_prefix.contains(DSML_ANY_OPEN) || after_prefix.contains("</｜DSML｜") {
            return Err(());
        }
        return Ok(None);
    };
    let attr = &after_prefix[..gt_rel];
    let end_off = DSML_PARAM_PREFIX.len() + gt_rel + 1;
    let trimmed = attr.trim();
    let Some(after_name_kw) = trimmed.strip_prefix("name=\"") else {
        return Err(());
    };
    let Some(name_end) = after_name_kw.find('"') else {
        return Err(());
    };
    let param_name = &after_name_kw[..name_end];
    if param_name.is_empty() || param_name.contains(DSML_TOKEN) {
        return Err(());
    }
    let after_name = after_name_kw[name_end + 1..].trim();
    let is_str = match after_name {
        "string=\"true\"" => true,
        "string=\"false\"" => false,
        _ => return Err(()),
    };
    Ok(Some((param_name.to_string(), is_str, end_off)))
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum ParserMode {
    Thinking,
    Prose,
    InCalls,
    InInvoke {
        index: usize,
        has_param: bool,
    },
    InParamString {
        index: usize,
        has_param: bool,
    },
    InParamRaw {
        index: usize,
        has_param: bool,
        raw_buf: String,
    },
}

/// Unified live streaming DSML & thinking parser.
/// Full buffered parsing (`parse_full`) drives this exact state machine so streaming
/// and non-streaming outputs are mathematically guaranteed 100% identical.
pub struct StreamingDsmlParser {
    parse_tools: bool,
    mode: ParserMode,
    buf: String,
    reasoning_started: bool,
    prose_started: bool,
    pending_prose_ws: String,
    next_tool_index: usize,
    completed_tool_calls: usize,
    truncated_tool_call: bool,
}

impl StreamingDsmlParser {
    pub fn new(thinking_prefilled: bool, parse_tools: bool) -> Self {
        Self {
            parse_tools,
            mode: if thinking_prefilled {
                ParserMode::Thinking
            } else {
                ParserMode::Prose
            },
            buf: String::new(),
            reasoning_started: false,
            prose_started: false,
            pending_prose_ws: String::new(),
            next_tool_index: 0,
            completed_tool_calls: 0,
            truncated_tool_call: false,
        }
    }

    pub fn completed_tool_calls(&self) -> usize {
        self.completed_tool_calls
    }

    pub fn truncated_tool_call(&self) -> bool {
        self.truncated_tool_call
    }

    pub fn push(&mut self, delta: &str, out: &mut Vec<StreamEvent>) {
        if !delta.is_empty() {
            self.buf.push_str(delta);
        }
        self.advance(false, out);
    }

    pub fn finish(&mut self, out: &mut Vec<StreamEvent>) {
        self.advance(true, out);
    }

    fn emit_reasoning(&mut self, s: &str, out: &mut Vec<StreamEvent>) {
        if s.is_empty() {
            return;
        }
        let slice = if !self.reasoning_started {
            let trimmed = s.strip_prefix('\n').unwrap_or(s);
            if !trimmed.is_empty() {
                self.reasoning_started = true;
            }
            trimmed
        } else {
            s
        };
        if !slice.is_empty() {
            out.push(StreamEvent::ReasoningDelta(slice.to_string()));
        }
    }

    /// Emit prose while trimming leading whitespace before the first visible prose char
    /// and holding back trailing whitespace until non-whitespace arrives (so EOS trims
    /// trailing whitespace identically in streaming and non-streaming modes).
    fn emit_prose(&mut self, s: &str, out: &mut Vec<StreamEvent>) {
        if s.is_empty() {
            return;
        }
        let mut slice = s;
        if !self.prose_started {
            slice = slice.trim_start();
            if slice.is_empty() {
                return;
            }
            self.prose_started = true;
        }
        // Split trailing whitespace off `slice`
        let trimmed_end = slice.trim_end();
        let trailing_ws = &slice[trimmed_end.len()..];
        if trimmed_end.is_empty() {
            // Entire chunk is whitespace -> hold in pending_prose_ws (supports >64B runs!)
            self.pending_prose_ws.push_str(slice);
        } else {
            let mut combined = String::with_capacity(self.pending_prose_ws.len() + trimmed_end.len());
            if !self.pending_prose_ws.is_empty() {
                combined.push_str(&self.pending_prose_ws);
                self.pending_prose_ws.clear();
            }
            combined.push_str(trimmed_end);
            out.push(StreamEvent::TextDelta(combined));
            if !trailing_ws.is_empty() {
                self.pending_prose_ws.push_str(trailing_ws);
            }
        }
    }

    fn emit_param_prefix(index: usize, has_param: bool, param_name: &str, is_str: bool, out: &mut Vec<StreamEvent>) {
        let mut s = String::new();
        if has_param {
            s.push(',');
        }
        s.push('"');
        escape_json_str_body(param_name, &mut s);
        s.push_str("\":");
        if is_str {
            s.push('"');
        }
        out.push(StreamEvent::ToolArgsDelta {
            index,
            json_delta: s,
        });
    }

    fn advance(&mut self, eof: bool, out: &mut Vec<StreamEvent>) {
        loop {
            match std::mem::replace(&mut self.mode, ParserMode::Prose) {
                ParserMode::Thinking => {
                    if let Some(pos) = self.buf.find(THINK_CLOSE) {
                        let before = self.buf[..pos].to_string();
                        self.buf.drain(..pos + THINK_CLOSE.len());
                        self.emit_reasoning(&before, out);
                        self.mode = ParserMode::Prose;
                        continue;
                    }
                    if eof {
                        let rest = std::mem::take(&mut self.buf);
                        self.emit_reasoning(&rest, out);
                        self.mode = ParserMode::Thinking;
                        break;
                    }
                    let keep = suffix_prefix_holdback(&self.buf, &[THINK_CLOSE]);
                    let emit_len = self.buf.len() - keep;
                    if emit_len > 0 {
                        let chunk = self.buf[..emit_len].to_string();
                        self.buf.drain(..emit_len);
                        self.emit_reasoning(&chunk, out);
                    }
                    self.mode = ParserMode::Thinking;
                    break;
                }

                ParserMode::Prose => {
                    if !self.parse_tools {
                        if !self.buf.is_empty() {
                            let chunk = std::mem::take(&mut self.buf);
                            self.emit_prose(&chunk, out);
                        }
                        if eof {
                            // Drop pending trailing whitespace at EOS
                            self.pending_prose_ws.clear();
                        }
                        self.mode = ParserMode::Prose;
                        break;
                    }

                    if let Some(pos) = self.buf.find(DSML_CALLS_OPEN) {
                        let before = self.buf[..pos].to_string();
                        self.buf.drain(..pos + DSML_CALLS_OPEN.len());
                        self.emit_prose(&before, out);
                        self.mode = ParserMode::InCalls;
                        continue;
                    }

                    if eof {
                        // Detect truncated/malformed DSML opener right at EOF (e.g. `<｜DSML｜ cal` or `<｜DSML｜ invoke`)
                        if let Some(pos) = self.buf.find(DSML_ANY_OPEN) {
                            let before = self.buf[..pos].to_string();
                            self.emit_prose(&before, out);
                            self.truncated_tool_call = true;
                            self.buf.clear();
                        } else if suffix_prefix_holdback(&self.buf, &[DSML_CALLS_OPEN])
                            >= DSML_ANY_OPEN.len()
                        {
                            self.truncated_tool_call = true;
                            self.buf.clear();
                        } else {
                            let rest = std::mem::take(&mut self.buf);
                            self.emit_prose(&rest, out);
                        }
                        self.pending_prose_ws.clear();
                        self.mode = ParserMode::Prose;
                        break;
                    }

                    // Hold back potential `<｜DSML｜ calls>` prefix
                    let keep = suffix_prefix_holdback(&self.buf, &[DSML_CALLS_OPEN]);
                    let emit_len = self.buf.len() - keep;
                    if emit_len > 0 {
                        let chunk = self.buf[..emit_len].to_string();
                        self.buf.drain(..emit_len);
                        self.emit_prose(&chunk, out);
                    }
                    self.mode = ParserMode::Prose;
                    break;
                }

                ParserMode::InCalls => {
                    // Trim inter-tag whitespace
                    let ws_len = self.buf.len() - self.buf.trim_start().len();
                    if ws_len > 0 {
                        self.buf.drain(..ws_len);
                    }
                    if self.buf.is_empty() {
                        if eof {
                            self.truncated_tool_call = true;
                        }
                        self.mode = ParserMode::InCalls;
                        break;
                    }
                    if self.buf.starts_with(DSML_CALLS_CLOSE) {
                        self.buf.drain(..DSML_CALLS_CLOSE.len());
                        self.mode = ParserMode::Prose;
                        continue;
                    }
                    if self.buf.starts_with(DSML_INVOKE_PREFIX) {
                        match parse_invoke_header(&self.buf) {
                            Ok(Some((name, end_off))) => {
                                self.buf.drain(..end_off);
                                let idx = self.next_tool_index;
                                self.next_tool_index += 1;
                                out.push(StreamEvent::ToolStart { index: idx, name });
                                out.push(StreamEvent::ToolArgsDelta {
                                    index: idx,
                                    json_delta: "{".to_string(),
                                });
                                self.mode = ParserMode::InInvoke {
                                    index: idx,
                                    has_param: false,
                                };
                                continue;
                            }
                            Ok(None) => {
                                if eof {
                                    self.truncated_tool_call = true;
                                    self.buf.clear();
                                }
                                self.mode = ParserMode::InCalls;
                                break;
                            }
                            Err(()) => {
                                self.truncated_tool_call = true;
                                // Skip past bad opener to try to recover next invoke or close
                                self.buf.drain(..DSML_INVOKE_PREFIX.len());
                                if let Some(next_tag) = find_earliest(&self.buf, &[DSML_INVOKE_PREFIX, DSML_CALLS_CLOSE]) {
                                    self.buf.drain(..next_tag);
                                    self.mode = ParserMode::InCalls;
                                    continue;
                                }
                                if eof {
                                    self.buf.clear();
                                }
                                self.mode = ParserMode::InCalls;
                                break;
                            }
                        }
                    }

                    // Could this still become DSML_CALLS_CLOSE or DSML_INVOKE_PREFIX?
                    if !eof
                        && (DSML_CALLS_CLOSE.starts_with(&self.buf)
                            || DSML_INVOKE_PREFIX.starts_with(&self.buf))
                    {
                        self.mode = ParserMode::InCalls;
                        break;
                    }

                    // Unexpected content inside <｜DSML｜ calls> -> mark truncated, skip to next tag
                    self.truncated_tool_call = true;
                    if let Some(pos) = find_earliest(&self.buf[1..], &[DSML_INVOKE_PREFIX, DSML_CALLS_CLOSE]) {
                        self.buf.drain(..1 + pos);
                        self.mode = ParserMode::InCalls;
                        continue;
                    }
                    if eof {
                        self.buf.clear();
                    }
                    self.mode = ParserMode::InCalls;
                    break;
                }

                ParserMode::InInvoke { index, has_param } => {
                    let ws_len = self.buf.len() - self.buf.trim_start().len();
                    if ws_len > 0 {
                        self.buf.drain(..ws_len);
                    }
                    if self.buf.is_empty() {
                        if eof {
                            self.truncated_tool_call = true;
                            out.push(StreamEvent::ToolEnd { index });
                        }
                        self.mode = ParserMode::InInvoke { index, has_param };
                        break;
                    }
                    if self.buf.starts_with(DSML_INVOKE_CLOSE) {
                        self.buf.drain(..DSML_INVOKE_CLOSE.len());
                        out.push(StreamEvent::ToolArgsDelta {
                            index,
                            json_delta: "}".to_string(),
                        });
                        out.push(StreamEvent::ToolEnd { index });
                        self.completed_tool_calls += 1;
                        self.mode = ParserMode::InCalls;
                        continue;
                    }
                    if self.buf.starts_with(DSML_CALLS_CLOSE) || self.buf.starts_with(DSML_INVOKE_PREFIX) {
                        // Unclosed invoke terminated by </calls> or a new <invoke> -> close without `}`!
                        self.truncated_tool_call = true;
                        out.push(StreamEvent::ToolEnd { index });
                        self.mode = ParserMode::InCalls;
                        continue;
                    }
                    if self.buf.starts_with(DSML_PARAM_PREFIX) {
                        match parse_param_header(&self.buf) {
                            Ok(Some((pname, is_str, end_off))) => {
                                self.buf.drain(..end_off);
                                Self::emit_param_prefix(index, has_param, &pname, is_str, out);
                                if is_str {
                                    self.mode = ParserMode::InParamString {
                                        index,
                                        has_param: true,
                                    };
                                } else {
                                    self.mode = ParserMode::InParamRaw {
                                        index,
                                        has_param: true,
                                        raw_buf: String::new(),
                                    };
                                }
                                continue;
                            }
                            Ok(None) => {
                                if eof {
                                    self.truncated_tool_call = true;
                                    out.push(StreamEvent::ToolEnd { index });
                                    self.buf.clear();
                                }
                                self.mode = ParserMode::InInvoke { index, has_param };
                                break;
                            }
                            Err(()) => {
                                self.truncated_tool_call = true;
                                out.push(StreamEvent::ToolEnd { index });
                                self.buf.drain(..DSML_PARAM_PREFIX.len());
                                if let Some(pos) = find_earliest(&self.buf, &[DSML_INVOKE_PREFIX, DSML_CALLS_CLOSE]) {
                                    self.buf.drain(..pos);
                                    self.mode = ParserMode::InCalls;
                                    continue;
                                }
                                if eof {
                                    self.buf.clear();
                                }
                                self.mode = ParserMode::InCalls;
                                break;
                            }
                        }
                    }

                    if !eof
                        && (DSML_INVOKE_CLOSE.starts_with(&self.buf)
                            || DSML_PARAM_PREFIX.starts_with(&self.buf)
                            || DSML_CALLS_CLOSE.starts_with(&self.buf)
                            || DSML_INVOKE_PREFIX.starts_with(&self.buf))
                    {
                        self.mode = ParserMode::InInvoke { index, has_param };
                        break;
                    }

                    // Malformed token/tag inside invoke -> abort this invoke without synthesizing `}`
                    self.truncated_tool_call = true;
                    out.push(StreamEvent::ToolEnd { index });
                    if let Some(pos) = find_earliest(&self.buf[1..], &[DSML_INVOKE_PREFIX, DSML_CALLS_CLOSE]) {
                        self.buf.drain(..1 + pos);
                        self.mode = ParserMode::InCalls;
                        continue;
                    }
                    if eof {
                        self.buf.clear();
                    }
                    self.mode = ParserMode::InCalls;
                    break;
                }

                ParserMode::InParamString { index, has_param } => {
                    let terminators = [
                        DSML_PARAM_CLOSE,
                        DSML_INVOKE_CLOSE,
                        DSML_CALLS_CLOSE,
                        DSML_INVOKE_PREFIX,
                        DSML_PARAM_PREFIX,
                    ];
                    if let Some((pos, which)) = find_earliest_with_tag(&self.buf, &terminators) {
                        let body = self.buf[..pos].to_string();
                        if !body.is_empty() {
                            let mut esc = String::with_capacity(body.len());
                            escape_json_str_body(&body, &mut esc);
                            out.push(StreamEvent::ToolArgsDelta {
                                index,
                                json_delta: esc,
                            });
                        }
                        if which == DSML_PARAM_CLOSE {
                            self.buf.drain(..pos + DSML_PARAM_CLOSE.len());
                            out.push(StreamEvent::ToolArgsDelta {
                                index,
                                json_delta: "\"".to_string(),
                            });
                            self.mode = ParserMode::InInvoke { index, has_param };
                            continue;
                        } else {
                            // Unclosed string parameter terminated by another DSML tag!
                            // Do NOT synthesize closing `"` or `}`!
                            self.truncated_tool_call = true;
                            self.buf.drain(..pos);
                            out.push(StreamEvent::ToolEnd { index });
                            if which == DSML_INVOKE_CLOSE {
                                self.buf.drain(..DSML_INVOKE_CLOSE.len());
                            }
                            self.mode = ParserMode::InCalls;
                            continue;
                        }
                    }

                    if eof {
                        let rest = std::mem::take(&mut self.buf);
                        if !rest.is_empty() {
                            let mut esc = String::with_capacity(rest.len());
                            escape_json_str_body(&rest, &mut esc);
                            out.push(StreamEvent::ToolArgsDelta {
                                index,
                                json_delta: esc,
                            });
                        }
                        self.truncated_tool_call = true;
                        out.push(StreamEvent::ToolEnd { index });
                        self.mode = ParserMode::InCalls;
                        break;
                    }

                    let keep = suffix_prefix_holdback(&self.buf, &terminators);
                    let emit_len = self.buf.len() - keep;
                    if emit_len > 0 {
                        let chunk = self.buf[..emit_len].to_string();
                        self.buf.drain(..emit_len);
                        let mut esc = String::with_capacity(chunk.len());
                        escape_json_str_body(&chunk, &mut esc);
                        out.push(StreamEvent::ToolArgsDelta {
                            index,
                            json_delta: esc,
                        });
                    }
                    self.mode = ParserMode::InParamString { index, has_param };
                    break;
                }

                ParserMode::InParamRaw {
                    index,
                    has_param,
                    mut raw_buf,
                } => {
                    let terminators = [
                        DSML_PARAM_CLOSE,
                        DSML_INVOKE_CLOSE,
                        DSML_CALLS_CLOSE,
                        DSML_INVOKE_PREFIX,
                        DSML_PARAM_PREFIX,
                    ];
                    if let Some((pos, which)) = find_earliest_with_tag(&self.buf, &terminators) {
                        raw_buf.push_str(&self.buf[..pos]);
                        if which == DSML_PARAM_CLOSE {
                            self.buf.drain(..pos + DSML_PARAM_CLOSE.len());
                            let trimmed = raw_buf.trim();
                            let compact = match serde_json::from_str::<serde_json::Value>(trimmed) {
                                Ok(v) => serde_json::to_string(&v).unwrap_or_else(|_| "null".to_string()),
                                Err(_) => serde_json::to_string(trimmed).unwrap_or_else(|_| "\"\"".to_string()),
                            };
                            out.push(StreamEvent::ToolArgsDelta {
                                index,
                                json_delta: compact,
                            });
                            self.mode = ParserMode::InInvoke { index, has_param };
                            continue;
                        } else {
                            self.truncated_tool_call = true;
                            self.buf.drain(..pos);
                            out.push(StreamEvent::ToolEnd { index });
                            if which == DSML_INVOKE_CLOSE {
                                self.buf.drain(..DSML_INVOKE_CLOSE.len());
                            }
                            self.mode = ParserMode::InCalls;
                            continue;
                        }
                    }

                    if eof {
                        self.truncated_tool_call = true;
                        self.buf.clear();
                        out.push(StreamEvent::ToolEnd { index });
                        self.mode = ParserMode::InCalls;
                        break;
                    }

                    let keep = suffix_prefix_holdback(&self.buf, &terminators);
                    let move_len = self.buf.len() - keep;
                    if move_len > 0 {
                        raw_buf.push_str(&self.buf[..move_len]);
                        self.buf.drain(..move_len);
                    }
                    self.mode = ParserMode::InParamRaw {
                        index,
                        has_param,
                        raw_buf,
                    };
                    break;
                }
            }
        }
    }
}

fn find_earliest(hay: &str, needles: &[&str]) -> Option<usize> {
    needles.iter().filter_map(|&n| hay.find(n)).min()
}

fn find_earliest_with_tag<'a>(hay: &str, needles: &[&'a str]) -> Option<(usize, &'a str)> {
    let mut best: Option<(usize, &'a str)> = None;
    for &n in needles {
        if let Some(pos) = hay.find(n) {
            if best.map_or(true, |(bpos, _)| pos < bpos) {
                best = Some((pos, n));
            }
        }
    }
    best
}

/// Full buffered parse driven by the exact same streaming state machine, guaranteeing
/// 100% parity between streaming and non-streaming responses.
pub fn parse_assistant_output(
    raw: &str,
    thinking_prefilled: bool,
    parse_tools: bool,
) -> ParsedAssistantOutput {
    let mut parser = StreamingDsmlParser::new(thinking_prefilled, parse_tools);
    let mut events = Vec::new();
    parser.push(raw, &mut events);
    parser.finish(&mut events);

    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tool_calls: Vec<ParsedToolCall> = Vec::new();
    let mut segments: Vec<OrderedSegment> = Vec::new();

    let mut cur_tool_name: Option<String> = None;
    let mut cur_tool_args = String::new();

    for ev in events {
        match ev {
            StreamEvent::ReasoningDelta(d) => reasoning.push_str(&d),
            StreamEvent::TextDelta(d) => {
                content.push_str(&d);
                if let Some(OrderedSegment::Text(last)) = segments.last_mut() {
                    last.push_str(&d);
                } else {
                    segments.push(OrderedSegment::Text(d));
                }
            }
            StreamEvent::ToolStart { name, .. } => {
                cur_tool_name = Some(name);
                cur_tool_args.clear();
            }
            StreamEvent::ToolArgsDelta { json_delta, .. } => {
                cur_tool_args.push_str(&json_delta);
            }
            StreamEvent::ToolEnd { .. } => {
                if let Some(name) = cur_tool_name.take() {
                    // Only include complete tool calls whose JSON object closed cleanly.
                    if cur_tool_args.starts_with('{')
                        && cur_tool_args.ends_with('}')
                        && serde_json::from_str::<serde_json::Value>(&cur_tool_args).is_ok()
                    {
                        let tc = ParsedToolCall {
                            name,
                            arguments_json: cur_tool_args.clone(),
                        };
                        tool_calls.push(tc.clone());
                        segments.push(OrderedSegment::ToolCall(tc));
                    }
                    cur_tool_args.clear();
                }
            }
        }
    }

    ParsedAssistantOutput {
        reasoning,
        content,
        tool_calls,
        segments,
        truncated_tool_call: parser.truncated_tool_call(),
    }
}

/// Batch-invariant post-think stop-sequence filter.
///
/// Never matches inside `<think>...</think>` when `thinking_prefilled == true`.
/// Handles overlapping stop sets (e.g. `["abcd", "b"]`) identically regardless of how
/// tokens are batched or split: commits the earliest-starting match (`start_pos`),
/// delaying a later-starting match while an earlier-starting prefix is still alive.
pub struct PostThinkStopFilter {
    stops: Vec<String>,
    in_thinking: bool,
    think_buf: String,
    post_buf: String,
    matched: Option<String>,
}

impl PostThinkStopFilter {
    pub fn new(stops: Vec<String>, thinking_prefilled: bool) -> Self {
        let filtered: Vec<String> = stops.into_iter().filter(|s| !s.is_empty()).collect();
        Self {
            stops: filtered,
            in_thinking: thinking_prefilled,
            think_buf: String::new(),
            post_buf: String::new(),
            matched: None,
        }
    }

    pub fn is_active(&self) -> bool {
        !self.stops.is_empty()
    }

    pub fn matched_stop(&self) -> Option<&str> {
        self.matched.as_deref()
    }

    pub fn push(&mut self, delta: &str) -> String {
        if self.matched.is_some() || delta.is_empty() {
            return String::new();
        }
        if self.stops.is_empty() {
            return delta.to_string();
        }

        let mut emitted = String::new();
        if self.in_thinking {
            self.think_buf.push_str(delta);
            if let Some(pos) = self.think_buf.find(THINK_CLOSE) {
                let end = pos + THINK_CLOSE.len();
                emitted.push_str(&self.think_buf[..end]);
                let rem = self.think_buf[end..].to_string();
                self.think_buf.clear();
                self.in_thinking = false;
                if !rem.is_empty() {
                    self.post_buf.push_str(&rem);
                    emitted.push_str(&self.drain_post(false));
                }
            } else {
                let keep = suffix_prefix_holdback(&self.think_buf, &[THINK_CLOSE]);
                let flush_len = self.think_buf.len() - keep;
                if flush_len > 0 {
                    emitted.push_str(&self.think_buf[..flush_len]);
                    self.think_buf.drain(..flush_len);
                }
            }
        } else {
            self.post_buf.push_str(delta);
            emitted.push_str(&self.drain_post(false));
        }
        emitted
    }

    pub fn finish(&mut self) -> String {
        if self.matched.is_some() {
            return String::new();
        }
        let mut emitted = String::new();
        if !self.think_buf.is_empty() {
            emitted.push_str(&std::mem::take(&mut self.think_buf));
        }
        if !self.post_buf.is_empty() {
            emitted.push_str(&self.drain_post(true));
        }
        emitted
    }

    fn drain_post(&mut self, eof: bool) -> String {
        // Find earliest full match by starting position (tie-break: earliest stop index in list)
        let mut best_full: Option<(usize, usize)> = None;
        for (idx, stop) in self.stops.iter().enumerate() {
            if let Some(pos) = self.post_buf.find(stop.as_str()) {
                if best_full.map_or(true, |(bpos, _)| pos < bpos) {
                    best_full = Some((pos, idx));
                }
            }
        }

        // Find earliest live suffix-prefix that could still match starting earlier than `best_full`
        let earliest_partial = if eof {
            None
        } else {
            let mut min_start: Option<usize> = None;
            let stop_refs: Vec<&str> = self.stops.iter().map(|s| s.as_str()).collect();
            for &stop in &stop_refs {
                let cap = self.post_buf.len().min(stop.len().saturating_sub(1));
                for len in 1..=cap {
                    let start = self.post_buf.len() - len;
                    if self.post_buf.is_char_boundary(start)
                        && stop.as_bytes().starts_with(&self.post_buf.as_bytes()[start..])
                    {
                        min_start = Some(min_start.map_or(start, |m| m.min(start)));
                    }
                }
            }
            min_start
        };

        if let Some((full_pos, stop_idx)) = best_full {
            // Only commit this full match if no earlier-starting partial prefix is still alive!
            if earliest_partial.map_or(true, |p| full_pos <= p) {
                let before = self.post_buf[..full_pos].to_string();
                self.matched = Some(self.stops[stop_idx].clone());
                self.post_buf.clear();
                return before;
            }
            // Wait for more bytes to see if the earlier-starting prefix completes
            let safe_emit = earliest_partial.unwrap_or(0);
            if safe_emit > 0 {
                let out = self.post_buf[..safe_emit].to_string();
                self.post_buf.drain(..safe_emit);
                return out;
            }
            return String::new();
        }

        if eof {
            return std::mem::take(&mut self.post_buf);
        }

        let safe_emit = earliest_partial.unwrap_or(self.post_buf.len());
        if safe_emit > 0 {
            let out = self.post_buf[..safe_emit].to_string();
            self.post_buf.drain(..safe_emit);
            out
        } else {
            String::new()
        }
    }
}

/// Non-streaming helper matching `PostThinkStopFilter` identically.
pub fn truncate_post_think_stops(
    raw: &str,
    stops: &[String],
    thinking_prefilled: bool,
) -> (String, Option<String>) {
    let mut f = PostThinkStopFilter::new(stops.to_vec(), thinking_prefilled);
    let mut out = f.push(raw);
    out.push_str(&f.finish());
    (out, f.matched_stop().map(|s| s.to_string()))
}
