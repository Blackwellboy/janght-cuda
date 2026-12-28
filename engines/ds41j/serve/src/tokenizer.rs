//! DeepSeek-V4.1-1214 tokenizer built on HuggingFace's `tokenizers` crate
//! (Apache-2.0, pure-Rust `fancy-regex`) with DeepSeek official anti-injection
//! (`added_tokens = []` on the literal BPE backend), parallel long-prompt encoding,
//! O(1) incremental streaming UTF-8 decoding, and a deterministic fallback mode
//! for `--tokenizer`-less CPU mock tests.

use crate::cli::parse_tok_threads_str;
use crate::template::{EncodedPrompt, BOS_TOKEN, EOS_TOKEN, IMAGE_PLACEHOLDER};
use crate::vision::PreparedImage;
use rayon::prelude::*;
use regex::Regex;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use tokenizers::Tokenizer as HfTokenizer;

#[derive(Default)]
struct FnvHasher(u64);

impl Hasher for FnvHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = if self.0 == 0 {
            14695981039346656037u64
        } else {
            self.0
        };
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(1099511628211u64);
        }
        self.0 = h;
    }
}

type FnvMap<K, V> = HashMap<K, V, BuildHasherDefault<FnvHasher>>;

/// Flat byte trie + 256-bit `start_mask` for strict `O(N)` longest-match special-token scanning.
/// Eliminates `O(N^2)` special-token scanning DoS on adversarial prompts.
#[derive(Clone, Debug)]
struct TrieNode {
    edges: Vec<(u8, u32)>,
    token_id: Option<i32>,
}

#[derive(Clone, Debug)]
pub struct SpecialTokenTrie {
    nodes: Vec<TrieNode>,
    start_mask: [u64; 4],
}

impl SpecialTokenTrie {
    pub fn from_map(specials: &HashMap<String, i32>) -> Self {
        let mut nodes = vec![TrieNode {
            edges: Vec::new(),
            token_id: None,
        }];
        let mut start_mask = [0u64; 4];
        for (tok, &id) in specials {
            let bytes = tok.as_bytes();
            if bytes.is_empty() {
                continue;
            }
            let b0 = bytes[0] as usize;
            start_mask[b0 >> 6] |= 1u64 << (b0 & 63);
            let mut cur = 0usize;
            for &b in bytes {
                let next = match nodes[cur].edges.binary_search_by_key(&b, |&(eb, _)| eb) {
                    Ok(pos) => nodes[cur].edges[pos].1 as usize,
                    Err(pos) => {
                        let nid = nodes.len() as u32;
                        nodes.push(TrieNode {
                            edges: Vec::new(),
                            token_id: None,
                        });
                        nodes[cur].edges.insert(pos, (b, nid));
                        nid as usize
                    }
                };
                cur = next;
            }
            nodes[cur].token_id = Some(id);
        }
        Self { nodes, start_mask }
    }

    /// 1-cycle fast reject on `start_mask`, then `O(L_max)` longest-match lookup at `bytes[pos..]`.
    #[inline]
    pub fn longest_match(&self, bytes: &[u8], pos: usize) -> Option<(usize, i32)> {
        if pos >= bytes.len() {
            return None;
        }
        let b0 = bytes[pos] as usize;
        if (self.start_mask[b0 >> 6] & (1u64 << (b0 & 63))) == 0 {
            return None;
        }
        let mut cur = 0usize;
        let mut best: Option<(usize, i32)> = None;
        let mut i = pos;
        while i < bytes.len() {
            let b = bytes[i];
            match self.nodes[cur].edges.binary_search_by_key(&b, |&(eb, _)| eb) {
                Ok(eidx) => {
                    cur = self.nodes[cur].edges[eidx].1 as usize;
                    i += 1;
                    if let Some(tid) = self.nodes[cur].token_id {
                        best = Some((i - pos, tid));
                    }
                }
                Err(_) => break,
            }
        }
        best
    }
}

/// Linear-time SIMD DFA pre-tokenizer matching DeepSeek-V4.1-1214's exact 3-stage
/// HuggingFace `Split` pipeline (`\p{N}{1,3}`, CJK/Kana, and the 6-branch regex
/// including `\s+(?!\S)` handled without backtracking).
struct DeepSeek1214PreTok {
    r1_num: Regex,
    r2_cjk: Regex,
    r3_main: Regex,
}

impl DeepSeek1214PreTok {
    fn global() -> &'static Self {
        static INST: OnceLock<DeepSeek1214PreTok> = OnceLock::new();
        INST.get_or_init(|| Self {
            r1_num: Regex::new(r"\p{N}{1,3}").expect("valid r1"),
            r2_cjk: Regex::new(r"[\u{4E00}-\u{9FA5}\u{3040}-\u{309F}\u{30A0}-\u{30FF}]+")
                .expect("valid r2"),
            r3_main: Regex::new(
                r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+"##,
            )
            .expect("valid r3"),
        })
    }

    /// Detect if a parsed `tokenizer.json` uses DeepSeek-V4.1-1214's exact pre-tokenizer
    /// and empty normalizer so the DFA fast path is 100% mathematically equivalent.
    fn matches_tokenizer_json(root: &serde_json::Value) -> bool {
        let norm_empty = match root.get("normalizer") {
            None | Some(serde_json::Value::Null) => true,
            Some(serde_json::Value::Object(m)) => {
                m.get("type").and_then(|v| v.as_str()) == Some("Sequence")
                    && m.get("normalizers")
                        .and_then(|v| v.as_array())
                        .map_or(false, |a| a.is_empty())
            }
            _ => false,
        };
        if !norm_empty {
            return false;
        }
        let Some(pts) = root
            .get("pre_tokenizer")
            .and_then(|p| p.get("pretokenizers"))
            .and_then(|v| v.as_array())
        else {
            return false;
        };
        if pts.len() != 4 {
            return false;
        }
        let r0 = pts[0]
            .get("pattern")
            .and_then(|p| p.get("Regex"))
            .and_then(|v| v.as_str());
        let r1 = pts[1]
            .get("pattern")
            .and_then(|p| p.get("Regex"))
            .and_then(|v| v.as_str());
        let r2 = pts[2]
            .get("pattern")
            .and_then(|p| p.get("Regex"))
            .and_then(|v| v.as_str());
        let r2_norm = r2.map(|s| s.replace('\r', "\\r").replace('\n', "\\n"));
        let b3_type = pts[3].get("type").and_then(|v| v.as_str());
        let b3_prefix = pts[3]
            .get("add_prefix_space")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        r0 == Some(r"\p{N}{1,3}")
            && r1 == Some("[\u{4E00}-\u{9FA5}\u{3040}-\u{309F}\u{30A0}-\u{30FF}]+")
            && r2_norm.as_deref() == Some(r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"##)
            && b3_type == Some("ByteLevel")
            && !b3_prefix
    }

    #[inline]
    fn for_each_piece<'a, F: FnMut(&'a str)>(&self, text: &'a str, mut emit: F) {
        let mut c1 = 0usize;
        for m1 in self.r1_num.find_iter(text) {
            if m1.start() > c1 {
                self.split_stage2(&text[c1..m1.start()], &mut emit);
            }
            // Isolated numeric match (1..3 digits): unaffected by stage 2 & 3
            emit(m1.as_str());
            c1 = m1.end();
        }
        if c1 < text.len() {
            self.split_stage2(&text[c1..], &mut emit);
        }
    }

    #[inline]
    fn split_stage2<'a, F: FnMut(&'a str)>(&self, slice: &'a str, emit: &mut F) {
        if slice.is_ascii() {
            self.split_stage3(slice, emit);
            return;
        }
        let mut c2 = 0usize;
        for m2 in self.r2_cjk.find_iter(slice) {
            if m2.start() > c2 {
                self.split_stage3(&slice[c2..m2.start()], emit);
            }
            // Isolated CJK/Kana run: pure \p{L}, passes stage 3 intact
            emit(m2.as_str());
            c2 = m2.end();
        }
        if c2 < slice.len() {
            self.split_stage3(&slice[c2..], emit);
        }
    }

    #[inline]
    fn split_stage3<'a, F: FnMut(&'a str)>(&self, slice: &'a str, emit: &mut F) {
        let mut pos = 0usize;
        let len = slice.len();
        while pos < len {
            match self.r3_main.find_at(slice, pos) {
                Some(m) => {
                    if m.start() > pos {
                        emit(&slice[pos..m.start()]);
                    }
                    let ms = m.as_str();
                    // Handle `\s+(?!\S)` without backtracking: if the match is pure horizontal
                    // whitespace (no CR/LF) followed by a non-whitespace char and has > 1 char,
                    // leave the final whitespace char for the next token (e.g. " return").
                    if m.end() < len
                        && ms
                            .chars()
                            .all(|ch| ch.is_whitespace() && ch != '\r' && ch != '\n')
                    {
                        if let Some(last_ch) = ms.chars().next_back() {
                            let last_len = last_ch.len_utf8();
                            if ms.len() > last_len {
                                let split_end = m.end() - last_len;
                                emit(&slice[m.start()..split_end]);
                                pos = split_end;
                                continue;
                            }
                        }
                    }
                    emit(ms);
                    pos = m.end();
                }
                None => {
                    emit(&slice[pos..]);
                    break;
                }
            }
        }
    }
}

pub const BOS_TOKEN_ID_FALLBACK: i32 = 0;
pub const EOS_TOKEN_ID_DEFAULT: i32 = 1;
pub const IMAGE_TOKEN_ID_1214: i32 = 129_264;

const PARALLEL_MIN_BYTES: usize = 8192;

static PARALLEL_POOL_BUSY: AtomicBool = AtomicBool::new(false);
static TOK_THREADS_CACHE: OnceLock<usize> = OnceLock::new();

pub fn configured_tok_threads() -> usize {
    *TOK_THREADS_CACHE.get_or_init(|| {
        let avail = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let raw = std::env::var("JANGHT_TOK_THREADS")
            .ok()
            .or_else(|| std::env::var("DS41_TOK_THREADS").ok());
        parse_tok_threads_str(raw.as_deref(), avail)
    })
}

/// Build the inverse GPT-2 byte-to-Unicode table used by HuggingFace ByteLevel BPE.
fn build_gpt2_unicode_to_byte() -> HashMap<char, u8> {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    bs.extend(b'!'..=b'~');
    bs.extend(0xA1u8..=0xACu8);
    bs.extend(0xAEu8..=0xFFu8);
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut extra = 0u32;
    for b in 0u16..=255 {
        let byte = b as u8;
        if !bs.contains(&byte) {
            bs.push(byte);
            cs.push(256 + extra);
            extra += 1;
        }
    }
    let mut inv = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        if let Some(ch) = char::from_u32(c) {
            inv.insert(ch, b);
        }
    }
    inv
}

fn decode_gpt2_bpe_piece(piece: &str, inv: &HashMap<char, u8>) -> Vec<u8> {
    let mut out = Vec::with_capacity(piece.len());
    for ch in piece.chars() {
        if let Some(&b) = inv.get(&ch) {
            out.push(b);
        } else {
            let mut buf = [0u8; 4];
            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
        }
    }
    out
}

enum TokenizerCore {
    /// Real HuggingFace `tokenizer.json` with `added_tokens` stripped so user text
    /// can NEVER trigger control tokens (matching DeepSeek official `encoding.py`).
    HuggingFace {
        literal_bpe: HfTokenizer,
        fast_ds1214_pretok: bool,
    },
    /// Deterministic byte-level fallback (`byte -> byte + 10`) when `--tokenizer` is omitted.
    Fallback,
}

pub struct ModelTokenizer {
    core: TokenizerCore,
    special_to_id: HashMap<String, i32>,
    special_trie: SpecialTokenTrie,
    /// Direct O(1) decode table indexed by `token_id`: `Some((bytes, is_special))`.
    id_to_bytes: Vec<Option<(Vec<u8>, bool)>>,
    bos_id: i32,
    eos_id: i32,
    image_id: i32,
    vocab_len: usize,
}

impl ModelTokenizer {
    /// Deterministic fallback tokenizer for CPU mock tests when `--tokenizer` is omitted.
    pub fn builtin_fallback() -> Arc<Self> {
        let mut special_to_id = HashMap::new();
        let specials: &[(&str, i32)] = &[
            ("<｜begin▁of▁sentence｜>", 0),
            ("<｜end▁of▁sentence｜>", 1),
            ("<｜▁pad▁｜>", 2),
            ("<think>", 128_798),
            ("</think>", 128_799),
            ("<｜System｜>", 128_800),
            ("<｜User｜>", 128_803),
            ("<｜Assistant｜>", 128_804),
            ("<｜deepseek_image｜>", 128_815),
            ("｜DSML｜", 128_816),
            ("<｜point｜>", 129_269),
            ("<｜/point｜>", 129_270),
            ("<｜polygon｜>", 129_271),
            ("<｜/polygon｜>", 129_272),
            ("<｜box｜>", 129_275),
            ("<｜/box｜>", 129_276),
            ("<｜ref｜>", 129_277),
            ("<｜/ref｜>", 129_278),
        ];

        let max_id = 129_280usize;
        let mut id_to_bytes: Vec<Option<(Vec<u8>, bool)>> = vec![None; max_id];

        // Printable/raw bytes mapped at id = byte + 10
        for b in 0u16..=255 {
            id_to_bytes[(b as usize) + 10] = Some((vec![b as u8], false));
        }
        for &(tok, id) in specials {
            special_to_id.insert(tok.to_string(), id);
            id_to_bytes[id as usize] = Some((tok.as_bytes().to_vec(), true));
        }

        let special_trie = SpecialTokenTrie::from_map(&special_to_id);
        Arc::new(Self {
            core: TokenizerCore::Fallback,
            special_to_id,
            special_trie,
            id_to_bytes,
            bos_id: 0,
            eos_id: 1,
            image_id: IMAGE_TOKEN_ID_1214,
            vocab_len: 256 + specials.len(),
        })
    }

    pub fn from_file(path: &Path) -> Result<Arc<Self>, String> {
        let raw = std::fs::read(path)
            .map_err(|e| format!("failed to read tokenizer '{}': {e}", path.display()))?;
        Self::from_json_bytes(&raw)
    }

    pub fn from_json_bytes(raw: &[u8]) -> Result<Arc<Self>, String> {
        // Strict RFC 8259 JSON parse via serde_json (validates UTF-16 surrogates & UTF-8)
        let mut root: serde_json::Value = serde_json::from_slice(raw)
            .map_err(|e| format!("invalid tokenizer.json: {e}"))?;

        let vocab_obj = root
            .get("model")
            .and_then(|m| m.get("vocab"))
            .and_then(|v| v.as_object())
            .ok_or_else(|| "tokenizer.json missing model.vocab object".to_string())?;
        let base_vocab_len = vocab_obj.len();
        if base_vocab_len == 0 {
            return Err("tokenizer.json has empty model.vocab".to_string());
        }

        let inv_gpt2 = build_gpt2_unicode_to_byte();
        let mut max_id: usize = 0;
        let mut special_to_id: HashMap<String, i32> = HashMap::new();

        for v in vocab_obj.values() {
            if let Some(id) = v.as_u64() {
                max_id = max_id.max(id as usize);
            }
        }
        let added_list = root
            .get("added_tokens")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        for item in &added_list {
            if let (Some(id), Some(content)) = (
                item.get("id").and_then(|x| x.as_u64()),
                item.get("content").and_then(|x| x.as_str()),
            ) {
                // The engine uses fixed sentence IDs for prompts and stopping.
                if (content == BOS_TOKEN && id != BOS_TOKEN_ID_FALLBACK as u64)
                    || (content == EOS_TOKEN && id != EOS_TOKEN_ID_DEFAULT as u64)
                {
                    return Err(format!(
                        "tokenizer.json maps {content} to {id}, expected BOS={BOS_TOKEN_ID_FALLBACK} and EOS={EOS_TOKEN_ID_DEFAULT}"
                    ));
                }
                max_id = max_id.max(id as usize);
                special_to_id.insert(content.to_string(), id as i32);
            }
        }

        let mut id_to_bytes: Vec<Option<(Vec<u8>, bool)>> = vec![None; max_id + 1];
        for (piece, id_val) in vocab_obj {
            if let Some(id) = id_val.as_u64() {
                let bytes = decode_gpt2_bpe_piece(piece, &inv_gpt2);
                id_to_bytes[id as usize] = Some((bytes, false));
            }
        }
        for item in &added_list {
            if let (Some(id), Some(content)) = (
                item.get("id").and_then(|x| x.as_u64()),
                item.get("content").and_then(|x| x.as_str()),
            ) {
                id_to_bytes[id as usize] = Some((content.as_bytes().to_vec(), true));
            }
        }

        let fast_ds1214_pretok = DeepSeek1214PreTok::matches_tokenizer_json(&root);

        // Strip added_tokens, padding, truncation on the literal BPE backend so user text
        // can NEVER emit control token IDs (identical to DeepSeek official encoding.py).
        if let Some(obj) = root.as_object_mut() {
            obj.insert("added_tokens".to_string(), serde_json::Value::Array(Vec::new()));
            obj.insert("padding".to_string(), serde_json::Value::Null);
            obj.insert("truncation".to_string(), serde_json::Value::Null);
        }
        let stripped_bytes = serde_json::to_vec(&root)
            .map_err(|e| format!("failed to serialize stripped tokenizer.json: {e}"))?;
        let literal_bpe = HfTokenizer::from_bytes(&stripped_bytes)
            .map_err(|e| format!("failed to initialize HuggingFace BPE tokenizer: {e}"))?;

        let bos_id = special_to_id
            .get(BOS_TOKEN)
            .copied()
            .unwrap_or(BOS_TOKEN_ID_FALLBACK);
        let eos_id = special_to_id
            .get(EOS_TOKEN)
            .copied()
            .unwrap_or(EOS_TOKEN_ID_DEFAULT);
        let image_id = special_to_id
            .get(IMAGE_PLACEHOLDER)
            .copied()
            .unwrap_or(IMAGE_TOKEN_ID_1214);
        let vocab_len = base_vocab_len + special_to_id.len();

        let special_trie = SpecialTokenTrie::from_map(&special_to_id);
        Ok(Arc::new(Self {
            core: TokenizerCore::HuggingFace {
                literal_bpe,
                fast_ds1214_pretok,
            },
            special_to_id,
            special_trie,
            id_to_bytes,
            bos_id,
            eos_id,
            image_id,
            vocab_len,
        }))
    }

    pub fn bos_token_id(&self) -> i32 {
        self.bos_id
    }

    pub fn eos_token_id(&self) -> i32 {
        self.eos_id
    }

    pub fn image_token_id(&self) -> i32 {
        self.image_id
    }

    pub fn special_token_id(&self, token: &str) -> Option<i32> {
        self.special_to_id.get(token).copied()
    }

    pub fn special_trie(&self) -> &SpecialTokenTrie {
        &self.special_trie
    }

    /// Strict O(N) tokenization recognizing special tokens via `SpecialTokenTrie`
    /// while encoding all intervening spans via literal BPE.
    pub fn encode_with_specials(&self, text: &str) -> Vec<i32> {
        if text.is_empty() {
            return Vec::new();
        }
        let bytes = text.as_bytes();
        let mut out = Vec::with_capacity(text.len() / 3 + 16);
        let mut lit_start = 0usize;
        let mut i = 0usize;
        while i < bytes.len() {
            if let Some((mlen, tid)) = self.special_trie.longest_match(bytes, i) {
                if i > lit_start {
                    out.extend_from_slice(&self.encode_literal(&text[lit_start..i]));
                }
                out.push(tid);
                i += mlen;
                lit_start = i;
            } else {
                i += 1;
            }
        }
        if lit_start < bytes.len() {
            out.extend_from_slice(&self.encode_literal(&text[lit_start..]));
        }
        out
    }

    #[allow(dead_code)]
    pub fn vocab_size(&self) -> usize {
        self.vocab_len
    }

    pub fn uses_fast_ds1214_pretok(&self) -> bool {
        matches!(
            self.core,
            TokenizerCore::HuggingFace {
                fast_ds1214_pretok: true,
                ..
            }
        )
    }

    /// Encode plain literal text strictly via BPE (never consulting `special_to_id`).
    pub fn encode_literal(&self, text: &str) -> Vec<i32> {
        self.encode_literal_with_threads(text, configured_tok_threads())
    }

    /// Direct HuggingFace `tokenizers` serial reference path (used as fallback & test oracle).
    pub fn encode_literal_hf_reference(&self, text: &str) -> Vec<i32> {
        if text.is_empty() {
            return Vec::new();
        }
        match &self.core {
            TokenizerCore::Fallback => text.as_bytes().iter().map(|&b| (b as i32) + 10).collect(),
            TokenizerCore::HuggingFace { literal_bpe, .. } => {
                match literal_bpe.encode_fast(text, false) {
                    Ok(enc) => enc.get_ids().iter().map(|&id| id as i32).collect(),
                    Err(_) => Vec::new(),
                }
            }
        }
    }

    /// Serial literal BPE encoding using linear-time SIMD DFA pre-tokenization +
    /// FNV-1a piece cache backed by HuggingFace `tokenizers` on misses.
    pub fn encode_literal_serial(&self, text: &str) -> Vec<i32> {
        if text.is_empty() {
            return Vec::new();
        }
        match &self.core {
            TokenizerCore::Fallback => text.as_bytes().iter().map(|&b| (b as i32) + 10).collect(),
            TokenizerCore::HuggingFace {
                literal_bpe,
                fast_ds1214_pretok,
            } => {
                if !*fast_ds1214_pretok || text.len() < 128 {
                    return match literal_bpe.encode_fast(text, false) {
                        Ok(enc) => enc.get_ids().iter().map(|&id| id as i32).collect(),
                        Err(_) => Vec::new(),
                    };
                }
                let pretok = DeepSeek1214PreTok::global();
                let mut cache: FnvMap<&str, Vec<i32>> = FnvMap::default();
                let mut out = Vec::with_capacity(text.len() / 3 + 16);
                pretok.for_each_piece(text, |piece| {
                    if let Some(ids) = cache.get(piece) {
                        out.extend_from_slice(ids);
                    } else {
                        let ids: Vec<i32> = match literal_bpe.encode_fast(piece, false) {
                            Ok(enc) => enc.get_ids().iter().map(|&id| id as i32).collect(),
                            Err(_) => Vec::new(),
                        };
                        out.extend_from_slice(&ids);
                        cache.insert(piece, ids);
                    }
                });
                out
            }
        }
    }

    /// Parallel literal BPE encoding with mathematically proven safe cut points
    /// (zero divergence from `encode_literal_serial` across all Unicode/ASCII corpora).
    pub fn encode_literal_with_threads(&self, text: &str, max_threads: usize) -> Vec<i32> {
        if text.is_empty() {
            return Vec::new();
        }
        match &self.core {
            TokenizerCore::Fallback => return self.encode_literal_serial(text),
            TokenizerCore::HuggingFace { .. } => {}
        }
        if max_threads <= 1 || text.len() < PARALLEL_MIN_BYTES {
            return self.encode_literal_serial(text);
        }
        let workers = (text.len() / PARALLEL_MIN_BYTES).clamp(2, max_threads);
        if workers <= 1 {
            return self.encode_literal_serial(text);
        }

        // Prevent oversubscribing CPU cores when multiple HTTP requests tokenize concurrently.
        if PARALLEL_POOL_BUSY
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            return self.encode_literal_serial(text);
        }
        struct BusyGuard;
        impl Drop for BusyGuard {
            fn drop(&mut self) {
                PARALLEL_POOL_BUSY.store(false, Ordering::Release);
            }
        }
        let _guard = BusyGuard;

        let cuts = find_safe_newline_cuts(text, workers);
        if cuts.len() <= 2 {
            return self.encode_literal_serial(text);
        }

        let slices: Vec<&str> = cuts
            .windows(2)
            .map(|w| &text[w[0]..w[1]])
            .collect();

        let chunks: Vec<Vec<i32>> = slices
            .par_iter()
            .map(|s| self.encode_literal_serial(s))
            .collect();

        let total: usize = chunks.iter().map(|c| c.len()).sum();
        let mut merged = Vec::with_capacity(total);
        for c in chunks {
            merged.extend_from_slice(&c);
        }
        merged
    }

    /// Encode a structured `EncodedPrompt` preserving exact template control tokens
    /// while encoding all untrusted text literally (anti-injection).
    pub fn encode_prompt(&self, prompt: &EncodedPrompt) -> Result<Vec<i32>, String> {
        let mut out = Vec::with_capacity(prompt.text.len() / 3 + 32);
        let mut cursor = 0usize;
        for &(start, end) in &prompt.special_spans {
            if start > cursor {
                out.extend_from_slice(&self.encode_literal(&prompt.text[cursor..start]));
            }
            let tok_str = &prompt.text[start..end];
            if let Some(id) = self.special_to_id.get(tok_str).copied() {
                out.push(id);
            } else {
                out.extend_from_slice(&self.encode_literal(tok_str));
            }
            cursor = end;
        }
        if cursor < prompt.text.len() {
            out.extend_from_slice(&self.encode_literal(&prompt.text[cursor..]));
        }
        Ok(out)
    }

    /// Encode a multimodal `EncodedPrompt`, expanding each trusted `<｜deepseek_image｜>`
    /// special span into `span_len` copies of `IMAGE_TOKEN_ID_1214` (129264) and populating
    /// each `PreparedImage::span_start`. Untrusted literal occurrences are NEVER expanded.
    pub fn encode_prompt_vl(
        &self,
        prompt: &EncodedPrompt,
        images: &mut [PreparedImage],
    ) -> Result<Vec<i32>, String> {
        let mut out = Vec::with_capacity(prompt.text.len() / 3 + 64);
        let mut cursor = 0usize;
        let mut img_idx = 0usize;

        for &(start, end) in &prompt.special_spans {
            if start > cursor {
                out.extend_from_slice(&self.encode_literal(&prompt.text[cursor..start]));
            }
            let tok_str = &prompt.text[start..end];
            if tok_str == IMAGE_PLACEHOLDER {
                if img_idx >= images.len() {
                    return Err("prompt contains more image placeholders than prepared images".to_string());
                }
                let span_start = out.len() as u32;
                let span_len = images[img_idx].span_len;
                images[img_idx].span_start = span_start;
                out.resize(out.len() + span_len as usize, IMAGE_TOKEN_ID_1214);
                img_idx += 1;
            } else if let Some(id) = self.special_to_id.get(tok_str).copied() {
                out.push(id);
            } else {
                out.extend_from_slice(&self.encode_literal(tok_str));
            }
            cursor = end;
        }
        if cursor < prompt.text.len() {
            out.extend_from_slice(&self.encode_literal(&prompt.text[cursor..]));
        }
        if img_idx != images.len() {
            return Err(format!(
                "image count mismatch: expanded {img_idx} placeholders but got {} images",
                images.len()
            ));
        }
        Ok(out)
    }

    /// Decode a full token ID sequence into UTF-8 text (matching streaming decode byte-for-byte).
    pub fn decode(&self, ids: &[i32]) -> String {
        let mut dec = StreamingUtf8Decoder::new();
        let mut out = String::new();
        dec.push_tokens(self, ids, true, &mut out);
        out
    }

    #[inline]
    pub fn token_bytes(&self, id: i32) -> Option<(&[u8], bool)> {
        if id < 0 {
            return None;
        }
        self.id_to_bytes
            .get(id as usize)
            .and_then(|opt| opt.as_ref().map(|(b, sp)| (b.as_slice(), *sp)))
    }
}

/// Returns `true` iff cutting `text` at byte offset `pos` cannot alter DeepSeek-1214's
/// 3-stage pre-tokenizer (`\p{N}{1,3}`, CJK range, and 6-branch regex).
///
/// Proof: when `bytes[pos - 1] == b'\n'` and `bytes[pos]` is an ASCII graphic byte
/// (`0x21..=0x7E`, excluding whitespace and `\r`/`\n`), none of the 3 pre-tokenizer
/// patterns can match across `pos` (trailing `[\r\n]*` and `\s*[\r\n]+` terminate at `\n`,
/// while `[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+` explicitly excludes `\r` and `\n`).
#[inline]
pub fn is_safe_split_point(text: &str, pos: usize) -> bool {
    let b = text.as_bytes();
    if pos == 0 || pos >= b.len() {
        return false;
    }
    b[pos - 1] == b'\n' && b[pos].is_ascii_graphic()
}

fn find_safe_newline_cuts(text: &str, parts: usize) -> Vec<usize> {
    let len = text.len();
    let mut cuts = Vec::with_capacity(parts + 1);
    cuts.push(0);
    let step = len / parts;
    let mut prev = 0usize;
    for k in 1..parts {
        let target = k * step;
        if target <= prev || target >= len {
            continue;
        }
        // Search forward up to step/2, then backward up to step/2 for a safe cut.
        let win = (step / 2).max(256);
        let fwd_end = (target + win).min(len);
        let mut chosen = None;
        for pos in target..fwd_end {
            if is_safe_split_point(text, pos) {
                chosen = Some(pos);
                break;
            }
        }
        if chosen.is_none() {
            let bwd_start = target.saturating_sub(win).max(prev + 1);
            for pos in (bwd_start..target).rev() {
                if is_safe_split_point(text, pos) {
                    chosen = Some(pos);
                    break;
                }
            }
        }
        if let Some(pos) = chosen {
            if pos > prev && pos < len {
                cuts.push(pos);
                prev = pos;
            }
        }
    }
    cuts.push(len);
    cuts
}

/// O(delta) incremental UTF-8 streaming decoder holding at most 3 incomplete trailing
/// UTF-8 bytes across token steps. Produces output byte-identical to `ModelTokenizer::decode`.
#[derive(Default, Debug)]
pub struct StreamingUtf8Decoder {
    pending: Vec<u8>,
}

impl StreamingUtf8Decoder {
    pub fn new() -> Self {
        Self {
            pending: Vec::with_capacity(8),
        }
    }

    pub fn push_token(&mut self, tok: &ModelTokenizer, id: i32, is_done: bool, out: &mut String) {
        if let Some((bytes, is_special)) = tok.token_bytes(id) {
            if is_special {
                // Flush any incomplete bytes as U+FFFD before emitting a control token
                self.flush_bytes(true, out);
                if let Ok(s) = std::str::from_utf8(bytes) {
                    out.push_str(s);
                } else {
                    out.push_str(&String::from_utf8_lossy(bytes));
                }
            } else {
                self.pending.extend_from_slice(bytes);
                self.flush_bytes(is_done, out);
            }
        } else if is_done {
            self.flush_bytes(true, out);
        }
    }

    pub fn push_tokens(
        &mut self,
        tok: &ModelTokenizer,
        ids: &[i32],
        is_done: bool,
        out: &mut String,
    ) {
        for (idx, &id) in ids.iter().enumerate() {
            let last = is_done && idx + 1 == ids.len();
            self.push_token(tok, id, last, out);
        }
        if is_done {
            self.flush_bytes(true, out);
        }
    }

    pub fn finish(&mut self, out: &mut String) {
        self.flush_bytes(true, out);
    }

    fn flush_bytes(&mut self, flush_incomplete: bool, out: &mut String) {
        let mut cursor = 0usize;
        while cursor < self.pending.len() {
            match std::str::from_utf8(&self.pending[cursor..]) {
                Ok(valid) => {
                    out.push_str(valid);
                    cursor = self.pending.len();
                }
                Err(err) => {
                    let valid_len = err.valid_up_to();
                    if valid_len > 0 {
                        let s = std::str::from_utf8(&self.pending[cursor..cursor + valid_len])
                            .unwrap();
                        out.push_str(s);
                        cursor += valid_len;
                    }
                    if let Some(err_len) = err.error_len() {
                        out.push('\u{FFFD}');
                        cursor += err_len;
                    } else if flush_incomplete {
                        out.push('\u{FFFD}');
                        cursor = self.pending.len();
                    } else {
                        break;
                    }
                }
            }
        }
        if cursor > 0 {
            self.pending.drain(..cursor);
        }
    }
}
