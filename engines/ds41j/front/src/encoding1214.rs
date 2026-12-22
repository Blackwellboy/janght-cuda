//! Exact Rust port of DeepSeek-V4.1-Flash-1214 control-token-safe prompt encoding.
//!
//! Includes full multi-turn `tool` role merging and assistant `tool_calls` DSML history rendering
//! alongside anti-injection `special_spans`, 8 grounding tokens, and image blocks in `tool_result`.

use crate::dsml_parser::ToolCall;

pub const BOS_TOKEN: &str = "<｜begin▁of▁sentence｜>";
pub const EOS_TOKEN: &str = "<｜end▁of▁sentence｜>";
pub const SYSTEM_TOKEN: &str = "<｜System｜>";
pub const USER_TOKEN: &str = "<｜User｜>";
pub const ASSISTANT_TOKEN: &str = "<｜Assistant｜>";
pub const THINK_START: &str = "<think>";
pub const THINK_END: &str = "</think>";
pub const IMAGE_TOKEN: &str = "<｜deepseek_image｜>";
pub const IMAGE_TOKEN_ID: i32 = 129264;
pub const DSML_TOKEN: &str = "｜DSML｜";

pub const GROUNDING_TOKENS: [&str; 8] = [
    "<｜/polygon｜>",
    "<｜polygon｜>",
    "<｜/point｜>",
    "<｜point｜>",
    "<｜/box｜>",
    "<｜box｜>",
    "<｜/ref｜>",
    "<｜ref｜>",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedPrompt {
    pub text: String,
    pub special_spans: Vec<(usize, usize)>,
}

impl EncodedPrompt {
    pub fn new() -> Self {
        Self { text: String::new(), special_spans: Vec::new() }
    }

    pub fn push_literal(&mut self, s: &str) {
        self.text.push_str(s);
    }

    pub fn push_special(&mut self, tok: &str) {
        if tok.is_empty() { return; }
        let start = self.text.len();
        self.text.push_str(tok);
        let end = self.text.len();
        self.special_spans.push((start, end));
    }

    pub fn push_assistant_content(&mut self, s: &str) {
        let base = self.text.len();
        self.text.push_str(s);
        let mut cursor = 0usize;
        while cursor < s.len() {
            let mut best: Option<(usize, usize)> = None;
            for &gtok in &GROUNDING_TOKENS {
                if let Some(pos) = s[cursor..].find(gtok) {
                    let abs = cursor + pos;
                    if best.map_or(true, |(b_pos, _)| abs < b_pos) {
                        best = Some((abs, abs + gtok.len()));
                    }
                }
            }
            match best {
                Some((st, en)) => {
                    self.special_spans.push((base + st, base + en));
                    cursor = en;
                }
                None => break,
            }
        }
    }

    pub fn segments(&self) -> Vec<(bool, &str)> {
        let mut out = Vec::new();
        let mut cur = 0usize;
        for &(s, e) in &self.special_spans {
            if s > cur { out.push((false, &self.text[cur..s])); }
            out.push((true, &self.text[s..e]));
            cur = e;
        }
        if cur < self.text.len() { out.push((false, &self.text[cur..])); }
        out
    }
}

#[derive(Debug, Clone)]
pub enum ContentBlock {
    Text(String),
    Tools { schemas: String, instruction: String },
    ImagePlaceholder,
    ToolResult { blocks: Vec<ContentBlock> },
}

// 1214 render_tools. Only the fixed example contains trusted DSML markers.
fn render_tools(p: &mut EncodedPrompt, schemas: &str, instruction: &str) {
    const EXAMPLE: &str = r#"

## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<｜DSML｜ calls>" block like the following:

<｜DSML｜ calls>
<｜DSML｜ invoke name="$TOOL_NAME">
<｜DSML｜ parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</｜DSML｜ parameter>
...
</｜DSML｜ invoke>
<｜DSML｜ invoke name="$TOOL_NAME2">
...
</｜DSML｜ invoke>
</｜DSML｜ calls>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by "#;
    for (i, part) in EXAMPLE.split(DSML_TOKEN).enumerate() {
        if i > 0 { p.push_special(DSML_TOKEN); }
        p.push_literal(part);
    }
    p.push_special(THINK_START);
    p.push_literal("), you MUST output your complete reasoning inside ");
    p.push_special(THINK_START);
    p.push_literal("...");
    p.push_special(THINK_END);
    p.push_literal(" BEFORE any tool calls or final response.\n\nOtherwise, output directly after ");
    p.push_special(THINK_END);
    p.push_literal(" with tool calls or final response.\n\n### Available Tool Schemas\n\n");
    p.push_literal(schemas);
    p.push_literal("\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n");
    p.push_literal(instruction);
}

#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: String, // "system" | "developer" | "user" | "assistant" | "tool"
    pub blocks: Vec<ContentBlock>,
    pub reasoning: Option<String>,
    pub tool_calls: Vec<ToolCall>,
}

#[allow(dead_code)]
pub fn encode_messages_1214(
    messages: &[ChatMessage],
    thinking_mode: bool,
    reasoning_effort: u32,
) -> Result<EncodedPrompt, String> {
    encode_messages_1214_with_prefill(messages, thinking_mode, reasoning_effort, false, RenderOpts::default())
        .map(|(p, _)| p)
}

/// How the past is written into the prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RenderOpts {
    /// As DeepSeek's encoder does by default: a conversation without tools forgets the reasoning of turns before the latest
    /// user request. With tools declared everything is kept, whatever this says. Off here by default (see DS41_DROP_THINKING).
    pub drop_thinking: bool,
    /// Position of the latest user request, when `messages` is only the start of a longer conversation.
    pub last_user: Option<isize>,
}

impl Default for RenderOpts {
    fn default() -> Self {
        Self { drop_thinking: false, last_user: None }
    }
}

fn normalize(messages: &[ChatMessage]) -> Vec<ChatMessage> {
    // Merge consecutive leading `system`/`developer` messages into one leading `system`
    // message (avoiding duplicate `<｜System｜>`), and merge consecutive `tool` messages
    // into a `user` message containing ToolResult blocks (1214 spec).
    let mut normalized: Vec<ChatMessage> = Vec::new();
    let mut leading_system = true;
    for m in messages {
        if leading_system && matches!(m.role.as_str(), "system" | "developer") {
            if let Some(first) = normalized.first_mut() {
                first.blocks.extend(m.blocks.clone());
                continue;
            }
            normalized.push(ChatMessage {
                role: "system".to_string(),
                blocks: m.blocks.clone(),
                reasoning: None,
                tool_calls: Vec::new(),
            });
            continue;
        }
        leading_system = false;
        if m.role == "tool" {
            let tb = ContentBlock::ToolResult { blocks: m.blocks.clone() };
            if let Some(last) = normalized.last_mut() {
                if last.role == "user" {
                    last.blocks.push(tb);
                    continue;
                }
            }
            normalized.push(ChatMessage {
                role: "user".to_string(),
                blocks: vec![tb],
                reasoning: None,
                tool_calls: Vec::new(),
            });
        } else {
            normalized.push(m.clone());
        }
    }
    normalized
}

/// The latest message that starts a turn: a user message with more than tool results, or a system message after the start.
fn last_user_of(normalized: &[ChatMessage]) -> isize {
    normalized
        .iter()
        .enumerate()
        .rposition(|(i, m)| match m.role.as_str() {
            "user" => m.blocks.is_empty() || m.blocks.iter().any(|b| !matches!(b, ContentBlock::ToolResult { .. })),
            "system" | "developer" => i > 0,
            _ => false,
        })
        .map_or(-1, |i| i as isize)
}

pub fn last_user_index(messages: &[ChatMessage]) -> isize {
    last_user_of(&normalize(messages))
}

/// Encode 1214 messages with optional trailing assistant prefill (`prefix: true` / Anthropic assistant prefill).
/// Returns `(encoded_prompt, output_starts_in_thinking)` where `output_starts_in_thinking` is `true` iff
/// the prompt ends inside an open `<think>` block (so the response parser knows whether to expect `</think>`).
pub fn encode_messages_1214_with_prefill(
    messages: &[ChatMessage],
    thinking_mode: bool,
    reasoning_effort: u32,
    trailing_assistant_prefill: bool,
    opts: RenderOpts,
) -> Result<(EncodedPrompt, bool), String> {
    let normalized = normalize(messages);
    let has_tools = normalized.iter().any(|m| m.blocks.iter().any(|b| matches!(b, ContentBlock::Tools { .. })));
    let last_user = opts.last_user.unwrap_or_else(|| last_user_of(&normalized));
    let drop_old = opts.drop_thinking && !has_tools;

    let mut p = EncodedPrompt::new();
    p.push_special(BOS_TOKEN);

    let effort_str = if thinking_mode {
        format!(
            "Reasoning Effort: {} (range 1-100, the higher the value, the more thorough the reasoning)\n\n",
            reasoning_effort.clamp(1, 100)
        )
    } else {
        String::new()
    };

    let total_msgs = normalized.len();
    let mut ended_with_prefill = false;
    let mut output_in_thinking = thinking_mode;

    for (idx, m) in normalized.iter().enumerate() {
        let is_last = idx + 1 == total_msgs;
        let role = match m.role.as_str() {
            "developer" => "system",
            role => role,
        };
        if idx == 0 && (!effort_str.is_empty() || role == "system") {
            p.push_special(SYSTEM_TOKEN);
            if !effort_str.is_empty() { p.push_literal(&effort_str); }
        }
        match role {
            "system" => {
                if idx > 0 { p.push_special(SYSTEM_TOKEN); }
                let mut prev_text = false;
                for b in &m.blocks {
                    match b {
                        ContentBlock::Text(t) => {
                            if t.is_empty() { continue; }
                            if prev_text { p.push_literal("\n\n"); }
                            p.push_literal(t);
                            prev_text = true;
                        }
                        ContentBlock::Tools { schemas, instruction } => {
                            render_tools(&mut p, schemas, instruction);
                            prev_text = true;
                        }
                        _ => {}
                    }
                }
            }
            "user" => {
                p.push_special(USER_TOKEN);
                for (bi, b) in m.blocks.iter().enumerate() {
                    if bi > 0 { p.push_literal("\n\n"); }
                    encode_user_block(&mut p, b)?;
                }
            }
            "assistant" => {
                let is_prefill = is_last && trailing_assistant_prefill;
                if is_prefill {
                    p.push_special(ASSISTANT_TOKEN);
                    let has_text = m.blocks.iter().any(|b| matches!(b, ContentBlock::Text(t) if !t.is_empty()));
                    let has_reasoning = m.reasoning.as_ref().is_some_and(|r| !r.is_empty());
                    if thinking_mode && has_reasoning && !has_text && m.tool_calls.is_empty() {
                        // Prefilling inside <think>...</think>: keep <think> open for continuation!
                        p.push_special(THINK_START);
                        if let Some(rc) = &m.reasoning { p.push_assistant_content(rc); }
                        output_in_thinking = true;
                    } else {
                        // Prefilling final answer text (e.g. "{" or "Sure, here is..."): close </think>
                        // and emit partial assistant text WITHOUT <｜end▁of▁sentence｜><｜Assistant｜>!
                        if thinking_mode && has_reasoning {
                            p.push_special(THINK_START);
                            if let Some(rc) = &m.reasoning { p.push_assistant_content(rc); }
                        }
                        p.push_special(THINK_END);
                        let mut prev_text = false;
                        for b in &m.blocks {
                            if let ContentBlock::Text(t) = b {
                                if prev_text { p.push_literal("\n\n"); }
                                p.push_assistant_content(t);
                                prev_text = true;
                            }
                        }
                        output_in_thinking = false;
                    }
                    ended_with_prefill = true;
                    continue;
                }
                p.push_special(ASSISTANT_TOKEN);
                if thinking_mode && (!drop_old || idx as isize > last_user) {
                    p.push_special(THINK_START);
                    if let Some(rc) = &m.reasoning { p.push_assistant_content(rc); }
                }
                p.push_special(THINK_END);
                let mut prev_text = false;
                for b in &m.blocks {
                    if let ContentBlock::Text(t) = b {
                        if prev_text { p.push_literal("\n\n"); }
                        p.push_assistant_content(t);
                        prev_text = true;
                    }
                }
                if !m.tool_calls.is_empty() {
                    p.push_literal("\n\n<");
                    p.push_special(DSML_TOKEN);
                    p.push_literal(" calls>\n");
                    for tc in &m.tool_calls {
                        p.push_literal("<");
                        p.push_special(DSML_TOKEN);
                        p.push_literal(" invoke name=\"");
                        p.push_literal(&tc.name);
                        p.push_literal("\">\n");
                        if tc.params.is_empty() { p.push_literal("\n"); }
                        for par in &tc.params {
                            p.push_literal("<");
                            p.push_special(DSML_TOKEN);
                            p.push_literal(" parameter name=\"");
                            p.push_assistant_content(&par.name);
                            p.push_literal("\" string=\"");
                            p.push_literal(if par.is_string { "true" } else { "false" });
                            p.push_literal("\">");
                            p.push_assistant_content(&par.value);
                            p.push_literal("</");
                            p.push_special(DSML_TOKEN);
                            p.push_literal(" parameter>\n");
                        }
                        p.push_literal("</");
                        p.push_special(DSML_TOKEN);
                        p.push_literal(" invoke>\n");
                    }
                    p.push_literal("</");
                    p.push_special(DSML_TOKEN);
                    p.push_literal(" calls>");
                }
                p.push_special(EOS_TOKEN);
            }
            other => return Err(format!("Unsupported role: {other}")),
        }
    }

    if !ended_with_prefill {
        p.push_special(ASSISTANT_TOKEN);
        if thinking_mode { p.push_special(THINK_START); } else { p.push_special(THINK_END); }
        output_in_thinking = thinking_mode;
    }
    Ok((p, output_in_thinking))
}

fn encode_user_block(p: &mut EncodedPrompt, b: &ContentBlock) -> Result<(), String> {
    match b {
        ContentBlock::Tools { .. } => Err("Tool schemas require a system message".to_string()),
        ContentBlock::Text(t) => {
            p.push_literal(t);
            Ok(())
        }
        ContentBlock::ImagePlaceholder => {
            p.push_special(IMAGE_TOKEN);
            Ok(())
        }
        ContentBlock::ToolResult { blocks } => {
            p.push_literal("<tool_result>");
            for (i, sub) in blocks.iter().enumerate() {
                if i > 0 { p.push_literal("\n\n"); }
                encode_user_block(p, sub)?;
            }
            p.push_literal("</tool_result>");
            Ok(())
        }
    }
}
