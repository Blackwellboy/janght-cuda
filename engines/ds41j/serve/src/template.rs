//! DeepSeek-V4.1-1214 chat, tool, thinking, grounding, and vision prompt encoder.
//!
//! Implemented directly from DeepSeek AI's official MIT-licensed `encoding/encoding.py`
//! specification with exact control-token span tracking (`special_spans`) so untrusted
//! user/tool text can never inject special tokens.

use serde_json::Value;

pub const BOS_TOKEN: &str = "<｜begin▁of▁sentence｜>";
pub const EOS_TOKEN: &str = "<｜end▁of▁sentence｜>";
pub const SYSTEM_TOKEN: &str = "<｜System｜>";
pub const USER_TOKEN: &str = "<｜User｜>";
pub const ASSISTANT_TOKEN: &str = "<｜Assistant｜>";
pub const THINK_OPEN: &str = "<think>";
pub const THINK_CLOSE: &str = "</think>";
pub const DSML_TOKEN: &str = "｜DSML｜";
pub const IMAGE_PLACEHOLDER: &str = "<｜deepseek_image｜>";

pub const GROUNDING_TOKENS: &[&str] = &[
    "<｜/polygon｜>",
    "<｜polygon｜>",
    "<｜/point｜>",
    "<｜point｜>",
    "<｜/box｜>",
    "<｜box｜>",
    "<｜/ref｜>",
    "<｜ref｜>",
];

const GROUNDING_SCAN: &[&str] = &[
    "<｜/polygon｜>",
    "<｜polygon｜>",
    "<｜/point｜>",
    "<｜point｜>",
    "<｜/box｜>",
    "<｜box｜>",
    "<｜/ref｜>",
    "<｜ref｜>",
];

#[derive(Clone, Debug, Default)]
pub struct EncodedPrompt {
    pub text: String,
    pub special_spans: Vec<(usize, usize)>,
}

impl EncodedPrompt {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_literal(&mut self, s: &str) {
        self.text.push_str(s);
    }

    pub fn push_special(&mut self, tok: &str) {
        if tok.is_empty() {
            return;
        }
        let start = self.text.len();
        self.text.push_str(tok);
        let end = self.text.len();
        self.special_spans.push((start, end));
    }

    /// Push assistant-authored text, marking ONLY the 8 official DeepSeek grounding
    /// tokens as special spans while leaving all other text literal.
    pub fn push_assistant_text(&mut self, s: &str) {
        let mut cursor = 0usize;
        while cursor < s.len() {
            let mut best: Option<(usize, usize)> = None;
            for &gtok in GROUNDING_SCAN {
                if let Some(rel) = s[cursor..].find(gtok) {
                    let abs = cursor + rel;
                    if best.map_or(true, |(b_pos, _)| abs < b_pos) {
                        best = Some((abs, abs + gtok.len()));
                    }
                }
            }
            match best {
                Some((start, end)) => {
                    if start > cursor {
                        self.push_literal(&s[cursor..start]);
                    }
                    self.push_special(&s[start..end]);
                    cursor = end;
                }
                None => {
                    self.push_literal(&s[cursor..]);
                    break;
                }
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ChatRole {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Clone, Debug)]
pub enum ContentBlock {
    Text(String),
    ImagePlaceholder,
    ToolResult(Vec<ContentBlock>),
}

#[derive(Clone, Debug)]
pub struct ToolCallSpec {
    pub name: String,
    pub arguments: Value, // Object or JSON string
}

#[derive(Clone, Debug)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub blocks: Vec<ContentBlock>,
    pub reasoning: Option<String>,
    pub tool_calls: Vec<ToolCallSpec>,
}

#[derive(Clone, Debug)]
pub struct ToolDef {
    pub name: String,
    pub schema_obj: Value, // OpenAI `function` object (with name, description, parameters)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ToolChoiceMode {
    Auto,
    None,
    Required,
    Specific(String),
}

/// Serialize a `serde_json::Value` with Python `json.dumps(val, ensure_ascii=False)`
/// spacing (`": "` and `", "`), preserving key order via `serde_json/preserve_order`.
pub fn to_python_json(val: &Value) -> String {
    let mut out = String::new();
    write_python_json(val, &mut out);
    out
}

fn write_python_json(val: &Value, out: &mut String) {
    match val {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => {
            out.push_str(&serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_string()));
        }
        Value::Array(arr) => {
            out.push('[');
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_python_json(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (i, (k, v)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&serde_json::to_string(k).unwrap_or_else(|_| "\"\"".to_string()));
                out.push_str(": ");
                write_python_json(v, out);
            }
            out.push('}');
        }
    }
}

/// Strip lines whose trimmed prefix starts with `x-anthropic-billing-header`.
/// Preserves exact CRLF/LF line endings when no billing header line is present.
/// Returns `None` if a non-empty input becomes empty after stripping.
pub fn strip_billing_headers(input: &str) -> Option<String> {
    if !input.contains("x-anthropic-billing-header") {
        return Some(input.to_string());
    }
    let mut out = String::with_capacity(input.len());
    let mut any_removed = false;
    let mut start = 0usize;
    let bytes = input.as_bytes();
    while start < bytes.len() {
        let mut end = start;
        while end < bytes.len() && bytes[end] != b'\n' {
            end += 1;
        }
        let line_end_with_nl = if end < bytes.len() { end + 1 } else { end };
        let line_no_nl = &input[start..end];
        let trimmed = line_no_nl.trim_start();
        if trimmed.starts_with("x-anthropic-billing-header") {
            any_removed = true;
        } else {
            out.push_str(&input[start..line_end_with_nl]);
        }
        start = line_end_with_nl;
    }
    if !any_removed {
        return Some(input.to_string());
    }
    let trimmed = out.trim();
    if trimmed.is_empty() && !input.is_empty() {
        None
    } else {
        Some(out.trim_start_matches(['\r', '\n']).to_string())
    }
}

/// Render the official DeepSeek-V4.1 tools documentation block + schemas.
fn append_tools_section(
    out: &mut EncodedPrompt,
    tools: &[ToolDef],
    tool_choice: &ToolChoiceMode,
) -> Result<(), String> {
    let selected: Vec<&ToolDef> = match tool_choice {
        ToolChoiceMode::None => return Ok(()),
        ToolChoiceMode::Auto => tools.iter().collect(),
        ToolChoiceMode::Required => {
            if tools.is_empty() {
                return Err("tool_choice 'required'/'any' requires at least one tool".to_string());
            }
            tools.iter().collect()
        }
        ToolChoiceMode::Specific(target) => {
            let found: Vec<&ToolDef> = tools.iter().filter(|t| &t.name == target).collect();
            if found.is_empty() {
                return Err(format!("tool_choice references unknown tool '{target}'"));
            }
            found
        }
    };

    if selected.is_empty() {
        return Ok(());
    }

    out.push_literal("## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<");
    out.push_special(DSML_TOKEN);
    out.push_literal(" calls>\" block like the following:\n\n<");
    out.push_special(DSML_TOKEN);
    out.push_literal(" calls>\n<");
    out.push_special(DSML_TOKEN);
    out.push_literal(" invoke name=\"$TOOL_NAME\">\n<");
    out.push_special(DSML_TOKEN);
    out.push_literal(" parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</");
    out.push_special(DSML_TOKEN);
    out.push_literal(" parameter>\n...\n</");
    out.push_special(DSML_TOKEN);
    out.push_literal(" invoke>\n<");
    out.push_special(DSML_TOKEN);
    out.push_literal(" invoke name=\"$TOOL_NAME2\">\n...\n</");
    out.push_special(DSML_TOKEN);
    out.push_literal(" invoke>\n</");
    out.push_special(DSML_TOKEN);
    out.push_literal(" calls>\n\nString parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\nIf thinking_mode is enabled (triggered by ");
    out.push_special(THINK_OPEN);
    out.push_literal("), you MUST output your complete reasoning inside ");
    out.push_special(THINK_OPEN);
    out.push_literal("...");
    out.push_special(THINK_CLOSE);
    out.push_literal(" BEFORE any tool calls or final response.\n\nOtherwise, output directly after ");
    out.push_special(THINK_CLOSE);
    out.push_literal(" with tool calls or final response.\n\n### Available Tool Schemas\n\n");

    for (idx, td) in selected.iter().enumerate() {
        if idx > 0 {
            out.push_literal("\n");
        }
        out.push_literal(&to_python_json(&td.schema_obj));
    }

    out.push_literal("\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n");

    match tool_choice {
        ToolChoiceMode::Required => {
            out.push_literal("You MUST call at least one tool in your next response.\n");
        }
        ToolChoiceMode::Specific(name) => {
            let escaped = serde_json::to_string(name).unwrap_or_else(|_| format!("\"{name}\""));
            out.push_literal(&format!(
                "You MUST call the tool {escaped} in your next response.\n"
            ));
        }
        _ => {}
    }

    Ok(())
}

fn append_blocks(out: &mut EncodedPrompt, blocks: &[ContentBlock], as_assistant: bool) {
    let mut emitted = false;
    for block in blocks {
        match block {
            ContentBlock::Text(t) => {
                if t.is_empty() {
                    continue;
                }
                if emitted {
                    out.push_literal("\n\n");
                }
                if as_assistant {
                    out.push_assistant_text(t);
                } else {
                    out.push_literal(t);
                }
                emitted = true;
            }
            ContentBlock::ImagePlaceholder => {
                if emitted {
                    out.push_literal("\n\n");
                }
                out.push_special(IMAGE_PLACEHOLDER);
                emitted = true;
            }
            ContentBlock::ToolResult(inner) => {
                if emitted {
                    out.push_literal("\n\n");
                }
                out.push_literal("<tool_result>");
                append_blocks(out, inner, false);
                out.push_literal("</tool_result>");
                emitted = true;
            }
        }
    }
}

fn append_assistant_tool_calls(out: &mut EncodedPrompt, tool_calls: &[ToolCallSpec]) {
    if tool_calls.is_empty() {
        return;
    }
    out.push_literal("\n\n<");
    out.push_special(DSML_TOKEN);
    out.push_literal(" calls>\n");
    for (idx, tc) in tool_calls.iter().enumerate() {
        if idx > 0 {
            out.push_literal("\n");
        }
        out.push_literal("<");
        out.push_special(DSML_TOKEN);
        out.push_literal(" invoke name=\"");
        out.push_literal(&tc.name);
        out.push_literal("\">\n");

        // Resolve arguments JSON object (tolerate single or double-encoded JSON strings)
        let mut val = tc.arguments.clone();
        for _ in 0..2 {
            if let Value::String(s) = &val {
                if let Ok(parsed) = serde_json::from_str::<Value>(s) {
                    val = parsed;
                    continue;
                }
            }
            break;
        }
        if let Value::Object(map) = &val {
            for (pidx, (k, v)) in map.iter().enumerate() {
                if pidx > 0 {
                    out.push_literal("\n");
                }
                let (is_str, rendered) = match v {
                    Value::String(sv) => ("true", sv.clone()),
                    other => ("false", to_python_json(other)),
                };
                out.push_literal("<");
                out.push_special(DSML_TOKEN);
                out.push_literal(" parameter name=\"");
                out.push_assistant_text(k);
                out.push_literal("\" string=\"");
                out.push_literal(is_str);
                out.push_literal("\">");
                out.push_assistant_text(&rendered);
                out.push_literal("</");
                out.push_special(DSML_TOKEN);
                out.push_literal(" parameter>");
            }
        } else {
            // Non-object fallback matching DeepSeek official encoding.py
            let (is_str, rendered) = match &tc.arguments {
                Value::String(sv) => ("true", sv.clone()),
                other => ("false", to_python_json(other)),
            };
            out.push_literal("<");
            out.push_special(DSML_TOKEN);
            out.push_literal(" parameter name=\"arguments\" string=\"");
            out.push_literal(is_str);
            out.push_literal("\">");
            out.push_assistant_text(&rendered);
            out.push_literal("</");
            out.push_special(DSML_TOKEN);
            out.push_literal(" parameter>");
        }
        out.push_literal("\n</");
        out.push_special(DSML_TOKEN);
        out.push_literal(" invoke>");
    }
    out.push_literal("\n</");
    out.push_special(DSML_TOKEN);
    out.push_literal(" calls>");
}

/// Normalize leading consecutive system messages and merge tool messages into user turns
/// per DeepSeek-V4.1 official encoding rules.
fn normalize_messages(raw: &[ChatMessage]) -> Vec<ChatMessage> {
    let mut merged: Vec<ChatMessage> = Vec::with_capacity(raw.len());
    for msg in raw {
        match msg.role {
            ChatRole::System => {
                // Merge consecutive leading system/developer messages into one leading system msg
                if merged.len() == 1 && merged[0].role == ChatRole::System {
                    merged[0].blocks.extend(msg.blocks.iter().cloned());
                } else {
                    merged.push(msg.clone());
                }
            }
            ChatRole::Tool => {
                let tr_block = ContentBlock::ToolResult(msg.blocks.clone());
                if let Some(last) = merged.last_mut() {
                    if last.role == ChatRole::User {
                        last.blocks.push(tr_block);
                        continue;
                    }
                }
                merged.push(ChatMessage {
                    role: ChatRole::User,
                    blocks: vec![tr_block],
                    reasoning: None,
                    tool_calls: Vec::new(),
                });
            }
            ChatRole::User => {
                if let Some(last) = merged.last_mut() {
                    if last.role == ChatRole::User {
                        last.blocks.extend(msg.blocks.iter().cloned());
                        continue;
                    }
                }
                merged.push(msg.clone());
            }
            ChatRole::Assistant => {
                merged.push(msg.clone());
            }
        }
    }
    merged
}

/// PR #40 (credit @Blackwellboy): Controls how past reasoning turns are rendered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RenderOpts {
    /// When true (and no tools are active), drops `<think>...</think>` reasoning of turns before the latest user turn.
    pub drop_thinking: bool,
    /// Optional explicit index of the latest user turn when rendering a prefix slice for breakpoint calculation.
    pub last_user: Option<isize>,
}

fn last_user_of(normalized: &[ChatMessage]) -> isize {
    normalized
        .iter()
        .enumerate()
        .rposition(|(i, m)| match m.role {
            ChatRole::User => {
                m.blocks.is_empty()
                    || m.blocks
                        .iter()
                        .any(|b| !matches!(b, ContentBlock::ToolResult(_)))
            }
            ChatRole::System => i > 0,
            _ => false,
        })
        .map_or(-1, |i| i as isize)
}

pub fn last_user_index(messages: &[ChatMessage]) -> isize {
    last_user_of(&normalize_messages(messages))
}

pub struct EncodeOutcome {
    pub prompt: EncodedPrompt,
    pub output_starts_in_thinking: bool,
    pub continuing_assistant: bool,
    pub tools_active: bool,
}

/// Encode messages into a DeepSeek-V4.1-1214 prompt with optional tools, thinking mode,
/// reasoning effort (1..=100), and trailing assistant prefill.
pub fn encode_messages_1214(
    messages: &[ChatMessage],
    tools: &[ToolDef],
    tool_choice: &ToolChoiceMode,
    thinking_mode: bool,
    reasoning_effort: i32,
    allow_assistant_prefill: bool,
) -> Result<EncodeOutcome, String> {
    encode_messages_1214_with_opts(
        messages,
        tools,
        tool_choice,
        thinking_mode,
        reasoning_effort,
        allow_assistant_prefill,
        RenderOpts::default(),
    )
}

pub fn encode_messages_1214_with_opts(
    messages: &[ChatMessage],
    tools: &[ToolDef],
    tool_choice: &ToolChoiceMode,
    thinking_mode: bool,
    reasoning_effort: i32,
    allow_assistant_prefill: bool,
    opts: RenderOpts,
) -> Result<EncodeOutcome, String> {
    if messages.is_empty() {
        return Err("messages must not be empty".to_string());
    }

    // Validate tool_choice upfront
    let tools_active = match tool_choice {
        ToolChoiceMode::None => false,
        ToolChoiceMode::Auto => !tools.is_empty(),
        ToolChoiceMode::Required => {
            if tools.is_empty() {
                return Err("tool_choice 'required'/'any' requires non-empty tools".to_string());
            }
            true
        }
        ToolChoiceMode::Specific(name) => {
            if !tools.iter().any(|t| &t.name == name) {
                return Err(format!("tool_choice references unknown tool '{name}'"));
            }
            true
        }
    };

    let mut msgs = normalize_messages(messages);
    let last_user = opts.last_user.unwrap_or_else(|| last_user_of(&msgs));
    let drop_old = opts.drop_thinking && !tools_active;

    // If tools are active and message 0 is not System, prepend a synthetic leading System message
    if tools_active && msgs.first().map(|m| &m.role) != Some(&ChatRole::System) {
        msgs.insert(
            0,
            ChatMessage {
                role: ChatRole::System,
                blocks: Vec::new(),
                reasoning: None,
                tool_calls: Vec::new(),
            },
        );
    }

    let trailing_prefill =
        allow_assistant_prefill && msgs.last().map(|m| &m.role) == Some(&ChatRole::Assistant);

    let mut out = EncodedPrompt::new();
    out.push_special(BOS_TOKEN);

    let effort_budget = reasoning_effort.clamp(1, 100);
    let effort_prefix = if thinking_mode {
        Some(format!(
            "Reasoning Effort: {effort_budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
        ))
    } else {
        None
    };

    // Determine whether message 0 needs a leading <｜System｜> header
    let leading_is_system = msgs[0].role == ChatRole::System;
    if effort_prefix.is_some() || leading_is_system {
        out.push_special(SYSTEM_TOKEN);
    }
    if let Some(ep) = &effort_prefix {
        out.push_literal(ep);
    }

    let mut output_starts_in_thinking = thinking_mode;
    let mut continuing_assistant = false;

    for (idx, msg) in msgs.iter().enumerate() {
        let is_last = idx + 1 == msgs.len();
        match msg.role {
            ChatRole::System => {
                if idx > 0 {
                    out.push_special(SYSTEM_TOKEN);
                }
                let has_sys_text = msg.blocks.iter().any(|b| match b {
                    ContentBlock::Text(t) => !t.is_empty(),
                    _ => true,
                });
                append_blocks(&mut out, &msg.blocks, false);
                if idx == 0 && tools_active {
                    if has_sys_text {
                        out.push_literal("\n\n");
                    }
                    append_tools_section(&mut out, tools, tool_choice)?;
                }
            }
            ChatRole::User => {
                out.push_special(USER_TOKEN);
                append_blocks(&mut out, &msg.blocks, false);
            }
            ChatRole::Assistant => {
                let has_text = msg.blocks.iter().any(|b| match b {
                    ContentBlock::Text(t) => !t.is_empty(),
                    _ => true,
                });
                let has_reasoning = msg
                    .reasoning
                    .as_deref()
                    .map(|r| !r.is_empty())
                    .unwrap_or(false);

                out.push_special(ASSISTANT_TOKEN);

                if is_last && trailing_prefill {
                    if thinking_mode && has_reasoning && !has_text && msg.tool_calls.is_empty() {
                        out.push_special(THINK_OPEN);
                        out.push_assistant_text(msg.reasoning.as_deref().unwrap_or(""));
                        output_starts_in_thinking = true;
                        continuing_assistant = true;
                    } else {
                        if thinking_mode && has_reasoning {
                            out.push_special(THINK_OPEN);
                            out.push_assistant_text(msg.reasoning.as_deref().unwrap_or(""));
                        }
                        out.push_special(THINK_CLOSE);
                        append_blocks(&mut out, &msg.blocks, true);
                        append_assistant_tool_calls(&mut out, &msg.tool_calls);
                        output_starts_in_thinking = false;
                        continuing_assistant = has_text && msg.tool_calls.is_empty();
                    }
                } else {
                    if thinking_mode && (!drop_old || (idx as isize) > last_user) {
                        out.push_special(THINK_OPEN);
                        if let Some(rc) = &msg.reasoning {
                            out.push_assistant_text(rc);
                        }
                    }
                    out.push_special(THINK_CLOSE);
                    append_blocks(&mut out, &msg.blocks, true);
                    append_assistant_tool_calls(&mut out, &msg.tool_calls);
                    out.push_special(EOS_TOKEN);
                }
            }
            ChatRole::Tool => unreachable!("tool messages normalized into user"),
        }
    }

    if !trailing_prefill {
        out.push_special(ASSISTANT_TOKEN);
        if thinking_mode {
            out.push_special(THINK_OPEN);
            output_starts_in_thinking = true;
        } else {
            out.push_special(THINK_CLOSE);
            output_starts_in_thinking = false;
        }
    }

    Ok(EncodeOutcome {
        prompt: out,
        output_starts_in_thinking,
        continuing_assistant,
        tools_active,
    })
}
