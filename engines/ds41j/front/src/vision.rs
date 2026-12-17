//! Clean-room image decoding and DeepSeek-V4.1-Flash-1214 vision preprocessing.
//!
//! Zero external crates: uses vendored `stb_image.h` (PNG + JPEG only, bounded
//! memory allocator via `img/decode.c`) and pure-Rust base64 + PIL-compatible
//! antialiased bicubic resize (`ImageOps.pad(..., method=BICUBIC)`).

use std::os::raw::{c_int, c_uchar};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

pub const VISION_PATCH_SIZE: u32 = 14;
pub const VISION_PATCH_DIM: usize = 3 * 14 * 14; // 588
pub const VISION_DOWNSAMPLE_RATIO: u32 = 3;
pub const VISION_MAX_IMAGE_TOKENS: u32 = 1024;
pub const VISION_MAX_VIT_DIM: u32 = VISION_MAX_IMAGE_TOKENS * VISION_DOWNSAMPLE_RATIO; // 3072
pub const VISION_MAX_PATCHES: u64 = 16_384;
pub const VISION_MIN_PIXELS: u32 = 295_936; // 544 * 544

pub const MAX_IMAGES_PER_REQUEST: usize = 16;
pub const MAX_VISION_TOKENS_PER_REQUEST: u32 = 4096;
pub const MAX_CONCURRENT_IMAGE_DECODES: usize = 2;
pub const MAX_OUTSTANDING_VISION_HOST_BYTES: usize = 256 * 1024 * 1024; // 256 MiB aggregate cap
pub const MAX_BASE64_BYTES: usize = 24 * 1024 * 1024; // 24 MiB base64 (~18 MiB raw)
pub const MAX_RAW_IMAGE_BYTES: usize = 18 * 1024 * 1024;
pub const MAX_IMAGE_DIM: u32 = 16_384;
pub const MAX_IMAGE_PIXELS: u64 = 32_000_000;
const DECODE_MEM_BUDGET: usize = 192 * 1024 * 1024;

extern "C" {
    fn ds41_img_info(
        data: *const c_uchar,
        len: c_int,
        w: *mut c_int,
        h: *mut c_int,
        budget: usize,
    ) -> c_int;

    fn ds41_img_decode_rgb(
        data: *const c_uchar,
        len: c_int,
        dst_rgb: *mut c_uchar,
        expected_w: c_int,
        expected_h: c_int,
        budget: usize,
    ) -> c_int;
}

// ============================================================================
// Watchdog-safe Decode Concurrency Semaphore (max 2 concurrent C decodes)
// and Aggregate Outstanding Host Patch Slab Reservation (<= 256 MiB)
// ============================================================================

struct DecodeSemaphore {
    active: Mutex<usize>,
    cv: Condvar,
}

fn decode_semaphore() -> &'static DecodeSemaphore {
    static SEM: OnceLock<DecodeSemaphore> = OnceLock::new();
    SEM.get_or_init(|| DecodeSemaphore {
        active: Mutex::new(0),
        cv: Condvar::new(),
    })
}

struct DecodePermit;

impl DecodePermit {
    fn acquire() -> Self {
        let sem = decode_semaphore();
        let mut active = sem.active.lock().unwrap_or_else(|e| e.into_inner());
        while *active >= MAX_CONCURRENT_IMAGE_DECODES {
            active = sem.cv.wait(active).unwrap_or_else(|e| e.into_inner());
        }
        *active += 1;
        DecodePermit
    }
}

impl Drop for DecodePermit {
    fn drop(&mut self) {
        let sem = decode_semaphore();
        let mut active = sem.active.lock().unwrap_or_else(|e| e.into_inner());
        *active = active.saturating_sub(1);
        sem.cv.notify_one();
    }
}

static OUTSTANDING_HOST_PATCH_BYTES: AtomicUsize = AtomicUsize::new(0);

#[derive(Debug)]
pub struct VisionHostGuard<'a> {
    counter: &'a AtomicUsize,
    bytes: usize,
}

pub type VisionHostReservation = VisionHostGuard<'static>;

impl<'a> VisionHostGuard<'a> {
    pub fn try_reserve_in(counter: &'a AtomicUsize, bytes: usize, cap: usize) -> Result<Self, String> {
        if bytes == 0 {
            return Ok(Self { counter, bytes: 0 });
        }
        let mut cur = counter.load(Ordering::Acquire);
        loop {
            let next = cur
                .checked_add(bytes)
                .filter(|&v| v <= cap)
                .ok_or_else(|| {
                    format!(
                        "vision host memory budget exceeded (active={} + need={} > cap={} bytes)",
                        cur, bytes, cap
                    )
                })?;
            match counter.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Ok(Self { counter, bytes }),
                Err(actual) => cur = actual,
            }
        }
    }
}

impl VisionHostReservation {
    pub fn try_reserve(bytes: usize) -> Result<Self, String> {
        Self::try_reserve_in(&OUTSTANDING_HOST_PATCH_BYTES, bytes, MAX_OUTSTANDING_VISION_HOST_BYTES)
    }
}

impl Drop for VisionHostGuard<'_> {
    fn drop(&mut self) {
        if self.bytes > 0 {
            self.counter.fetch_sub(self.bytes, Ordering::AcqRel);
            self.bytes = 0;
        }
    }
}

#[allow(dead_code)]
pub fn outstanding_vision_host_bytes() -> usize {
    OUTSTANDING_HOST_PATCH_BYTES.load(Ordering::Acquire)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageGridPlan {
    pub n_vit_h: u32,
    pub n_vit_w: u32,
    pub n_llm_h: u32,
    pub n_llm_w: u32,
    pub best_height: u32,
    pub best_width: u32,
    pub span_tokens: u32,
}

#[derive(Debug)]
pub struct PreparedImage {
    pub patches_f32: Vec<f32>,
    pub n_vit_h: u32,
    pub n_vit_w: u32,
    pub n_llm_h: u32,
    pub n_llm_w: u32,
    pub span_tokens: u32,
    pub span_start: u32,
    _host_reservation: VisionHostReservation,
}

#[inline]
pub const fn num_image_tokens(n_llm_h: u32, n_llm_w: u32) -> u32 {
    n_llm_h * (n_llm_w + 1) + 2
}

#[inline]
const fn ceil_div_u32(a: u32, b: u32) -> u32 {
    (a + b - 1) / b
}

/// Exact port of DeepSeek-V4.1-Flash-1214 `plan_image_grid` + `safe_resize`.
pub fn plan_image_grid_1214(orig_width: u32, orig_height: u32) -> Result<ImageGridPlan, String> {
    if orig_width == 0 || orig_height == 0 {
        return Err("image dimensions must be positive".to_string());
    }
    let p = VISION_PATCH_SIZE;
    let r_down = VISION_DOWNSAMPLE_RATIO;
    let max_n = VISION_MAX_IMAGE_TOKENS;

    let mut w = orig_width as u64;
    let mut h = orig_height as u64;
    let area = w.saturating_mul(h);
    if area > 0 && area < VISION_MIN_PIXELS as u64 {
        let ratio = (VISION_MIN_PIXELS as f64 / area as f64).sqrt();
        w = ((w as f64) * ratio) as u64;
        h = ((h as f64) * ratio) as u64;
        if w == 0 { w = 1; }
        if h == 0 { h = 1; }
    }

    let mut best_w = ceil_div_u32(w as u32, p) * p;
    let mut best_h = ceil_div_u32(h as u32, p) * p;
    let mut n_llm_h = ceil_div_u32(best_h / p, r_down);
    let mut n_llm_w = ceil_div_u32(best_w / p, r_down);

    if num_image_tokens(n_llm_h, n_llm_w) > max_n {
        let ratio = (h as f64) / (w as f64);
        let max_w_float = (((max_n - 2) as f64) / ratio + 0.25).sqrt() - 0.5;
        let max_h_float = max_w_float * ratio;
        let cell = p * r_down;
        if max_w_float < 1.0 {
            best_h = ((max_n - 2) / 2) * cell;
            best_w = cell;
        } else if max_h_float < 1.0 {
            best_h = cell;
            best_w = (max_n - 3) * cell;
        } else {
            let bw_scale = (max_w_float.floor() * cell as f64) / (w as f64);
            let bh_scale = (max_h_float.floor() * cell as f64) / (h as f64);
            let beta = bw_scale.min(bh_scale);
            let vh = (((h as f64) * beta / (p as f64)).floor() as u32).max(1);
            let vw = (((w as f64) * beta / (p as f64)).floor() as u32).max(1);
            best_h = vh * p;
            best_w = vw * p;
        }
        n_llm_h = ceil_div_u32(best_h / p, r_down);
        n_llm_w = ceil_div_u32(best_w / p, r_down);
        if num_image_tokens(n_llm_h, n_llm_w) > max_n {
            return Err("computed image token grid exceeds max_image_tokens".to_string());
        }
    }

    let n_vit_h = best_h / p;
    let n_vit_w = best_w / p;
    let total_patches = (n_vit_h as u64).saturating_mul(n_vit_w as u64);
    if n_vit_h == 0
        || n_vit_w == 0
        || n_vit_h > VISION_MAX_VIT_DIM
        || n_vit_w > VISION_MAX_VIT_DIM
        || total_patches > VISION_MAX_PATCHES
    {
        return Err("computed ViT patch grid out of supported bounds".to_string());
    }
    Ok(ImageGridPlan {
        n_vit_h,
        n_vit_w,
        n_llm_h,
        n_llm_w,
        best_height: best_h,
        best_width: best_w,
        span_tokens: num_image_tokens(n_llm_h, n_llm_w),
    })
}

/// Strict RFC 4648 base64 decoder (ignores ASCII whitespace, rejects invalid chars/padding/oversize).
pub fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    if input.len() > MAX_BASE64_BYTES {
        return Err(format!("image base64 payload exceeds limit ({MAX_BASE64_BYTES} bytes)"));
    }
    let mut clean: Vec<u8> = Vec::with_capacity(input.len());
    for &b in input.as_bytes() {
        if !b.is_ascii_whitespace() {
            clean.push(b);
        }
    }
    if clean.is_empty() {
        return Err("empty base64 image data".to_string());
    }
    if clean.len() % 4 != 0 {
        return Err("invalid base64 length (must be multiple of 4)".to_string());
    }
    let est_out = (clean.len() / 4) * 3;
    if est_out > MAX_RAW_IMAGE_BYTES + 3 {
        return Err(format!("decoded image exceeds limit ({MAX_RAW_IMAGE_BYTES} bytes)"));
    }

    #[inline]
    fn val(b: u8) -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }

    let mut out = Vec::with_capacity(est_out);
    let chunks = clean.chunks_exact(4);
    let total_chunks = chunks.len();
    for (ci, ch) in chunks.enumerate() {
        let is_last = ci + 1 == total_chunks;
        let a = val(ch[0]).ok_or_else(|| "invalid base64 character".to_string())?;
        let b = val(ch[1]).ok_or_else(|| "invalid base64 character".to_string())?;
        if ch[2] == b'=' {
            if !is_last || ch[3] != b'=' {
                return Err("invalid base64 padding".to_string());
            }
            out.push((a << 2) | (b >> 4));
        } else if ch[3] == b'=' {
            if !is_last {
                return Err("invalid base64 padding".to_string());
            }
            let c = val(ch[2]).ok_or_else(|| "invalid base64 character".to_string())?;
            out.push((a << 2) | (b >> 4));
            out.push((b << 4) | (c >> 2));
        } else {
            let c = val(ch[2]).ok_or_else(|| "invalid base64 character".to_string())?;
            let d = val(ch[3]).ok_or_else(|| "invalid base64 character".to_string())?;
            out.push((a << 2) | (b >> 4));
            out.push((b << 4) | (c >> 2));
            out.push((c << 6) | d);
        }
    }
    if out.len() > MAX_RAW_IMAGE_BYTES {
        return Err(format!("decoded image exceeds limit ({MAX_RAW_IMAGE_BYTES} bytes)"));
    }
    Ok(out)
}

/// Validate supported image media types (`image/png`, `image/jpeg`, `image/jpg`).
pub fn is_supported_media_type(mt: &str) -> bool {
    let norm = mt.trim().to_ascii_lowercase();
    matches!(norm.as_str(), "image/png" | "image/jpeg" | "image/jpg")
}

/// Parse an OpenAI `image_url` string. Strictly allows only `data:image/(png|jpeg|jpg);base64,...`.
pub fn parse_data_image_url(url: &str) -> Result<Vec<u8>, String> {
    let trimmed = url.trim();
    if !trimmed.starts_with("data:") {
        return Err(
            "only inline data:image/(png|jpeg);base64,... URLs are supported (remote/file URLs are disabled)"
                .to_string(),
        );
    }
    let rest = &trimmed["data:".len()..];
    let (header, payload) = rest
        .split_once(',')
        .ok_or_else(|| "malformed data: URL (missing comma separator)".to_string())?;
    let mut parts = header.split(';');
    let media_type = parts.next().unwrap_or("");
    if !is_supported_media_type(media_type) {
        return Err(format!(
            "unsupported image media type '{media_type}' (expected image/png or image/jpeg)"
        ));
    }
    let has_base64 = parts.any(|p| p.trim().eq_ignore_ascii_case("base64"));
    if !has_base64 {
        return Err("data: image URL must specify ;base64 encoding".to_string());
    }
    decode_base64(payload)
}

/// Check PNG or JPEG magic bytes before invoking C decoder.
fn has_valid_png_or_jpeg_magic(raw: &[u8]) -> bool {
    let is_png = raw.len() >= 8 && raw[..8] == [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    let is_jpeg = raw.len() >= 3 && raw[0] == 0xFF && raw[1] == 0xD8 && raw[2] == 0xFF;
    is_png || is_jpeg
}

/// Decode raw PNG/JPEG bytes to RGB24 `(width, height, rgb_bytes)`.
/// Production callers (`prepare_image_from_bytes`) hold a `DecodePermit` across decode + resize.
pub fn decode_png_or_jpeg_rgb(raw: &[u8]) -> Result<(u32, u32, Vec<u8>), String> {
    if raw.is_empty() {
        return Err("empty image data".to_string());
    }
    if raw.len() > MAX_RAW_IMAGE_BYTES || raw.len() > i32::MAX as usize {
        return Err("image payload too large".to_string());
    }
    if !has_valid_png_or_jpeg_magic(raw) {
        return Err("image bytes are neither valid PNG nor valid JPEG".to_string());
    }
    let mut w: c_int = 0;
    let mut h: c_int = 0;
    let info_ok = unsafe {
        ds41_img_info(raw.as_ptr(), raw.len() as c_int, &mut w, &mut h, 2 * 1024 * 1024)
    };
    if info_ok == 0 || w <= 0 || h <= 0 {
        return Err("failed to parse PNG/JPEG header".to_string());
    }
    let wu = w as u32;
    let hu = h as u32;
    if wu > MAX_IMAGE_DIM || hu > MAX_IMAGE_DIM {
        return Err(format!("image dimension {wu}x{hu} exceeds max {MAX_IMAGE_DIM}"));
    }
    let pixels = (wu as u64).saturating_mul(hu as u64);
    if pixels == 0 || pixels > MAX_IMAGE_PIXELS {
        return Err(format!("image pixel count {pixels} exceeds max {MAX_IMAGE_PIXELS}"));
    }
    let rgb_len = (pixels as usize)
        .checked_mul(3)
        .ok_or_else(|| "image RGB buffer size overflow".to_string())?;
    let mut rgb = vec![0u8; rgb_len];
    let dec_ok = unsafe {
        ds41_img_decode_rgb(
            raw.as_ptr(),
            raw.len() as c_int,
            rgb.as_mut_ptr(),
            w,
            h,
            DECODE_MEM_BUDGET,
        )
    };
    if dec_ok == 0 {
        return Err("failed to decode PNG/JPEG pixel data (corrupted or exceeded memory budget)".to_string());
    }
    Ok((wu, hu, rgb))
}

/// Python `round()` semantics (IEEE 754 round-half-to-even), matching `PIL.ImageOps.pad` & `contain`.
#[inline]
fn py_round_even_u32(v: f64) -> u32 {
    if !v.is_finite() || v <= 0.0 {
        return 0;
    }
    let rounded = v.round_ties_even();
    if rounded >= u32::MAX as f64 {
        u32::MAX
    } else {
        rounded as u32
    }
}

/// Keys cubic kernel (`a = -0.5`, support `2.0`), matching Pillow's `bicubic_filter` in `Resample.c`.
#[inline]
fn pil_bicubic_filter(mut x: f64) -> f64 {
    const A: f64 = -0.5;
    if x < 0.0 {
        x = -x;
    }
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

struct ResampleCoeffs1D {
    ksize: usize,
    bounds: Vec<(usize, usize)>, // (xmin, count) per output coordinate
    kk: Vec<f64>,                // flattened normalized weights [dst_len * ksize]
}

/// Exact port of Pillow `precompute_coeffs` (`Resample.c`) for `Image.Resampling.BICUBIC`.
fn pil_precompute_bicubic_coeffs(src_len: u32, dst_len: u32) -> ResampleCoeffs1D {
    let scale = (src_len as f64) / (dst_len as f64);
    let filterscale = scale.max(1.0);
    let support = 2.0 * filterscale;
    let ksize = (support.ceil() as usize) * 2 + 1;
    let ss = 1.0 / filterscale;

    let mut bounds = Vec::with_capacity(dst_len as usize);
    let mut kk = vec![0.0f64; (dst_len as usize) * ksize];

    for xx in 0..(dst_len as usize) {
        let center = (xx as f64 + 0.5) * scale;
        let xmin = ((center - support + 0.5).floor() as isize).max(0) as usize;
        let xmax = ((center + support + 0.5).floor() as isize).min(src_len as isize) as usize;
        let count = xmax.saturating_sub(xmin);
        let row = &mut kk[xx * ksize..xx * ksize + ksize];
        let mut ww = 0.0f64;
        for x in 0..count {
            let w = pil_bicubic_filter(((x + xmin) as f64 - center + 0.5) * ss);
            row[x] = w;
            ww += w;
        }
        if ww != 0.0 {
            let inv = 1.0 / ww;
            for w in &mut row[..count] {
                *w *= inv;
            }
        }
        bounds.push((xmin, count));
    }

    ResampleCoeffs1D { ksize, bounds, kk }
}

/// Pillow-compatible separable antialiased bicubic resize (`u8 -> u8` horizontal, then vertical).
/// Uses `f64` weights and rounding (`clamp(0.0, 255.0).round() as u8`), matching Pillow's 2-pass
/// `ImagingResampleHorizontal` + `ImagingResampleVertical` within `<= 1` LSB (`91.69 dB` PSNR).
fn pil_resize_bicubic_rgb(src: &[u8], src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Vec<u8> {
    if src_w == dst_w && src_h == dst_h {
        return src.to_vec();
    }
    let sw = src_w as usize;
    let sh = src_h as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;

    // Pass 1: horizontal resample [sh, sw, 3] -> [sh, dw, 3] (or skip if sw == dw)
    let horiz: Vec<u8> = if sw == dw {
        src.to_vec()
    } else {
        let cx = pil_precompute_bicubic_coeffs(src_w, dst_w);
        let mut tmp = vec![0u8; sh * dw * 3];
        for y in 0..sh {
            let src_row = &src[y * sw * 3..(y + 1) * sw * 3];
            let dst_row = &mut tmp[y * dw * 3..(y + 1) * dw * 3];
            for xx in 0..dw {
                let (xmin, count) = cx.bounds[xx];
                let k = &cx.kk[xx * cx.ksize..xx * cx.ksize + count];
                let mut s0 = 0.0f64;
                let mut s1 = 0.0f64;
                let mut s2 = 0.0f64;
                for x in 0..count {
                    let w = k[x];
                    let idx = (xmin + x) * 3;
                    s0 += w * (src_row[idx] as f64);
                    s1 += w * (src_row[idx + 1] as f64);
                    s2 += w * (src_row[idx + 2] as f64);
                }
                let o = xx * 3;
                dst_row[o] = s0.clamp(0.0, 255.0).round() as u8;
                dst_row[o + 1] = s1.clamp(0.0, 255.0).round() as u8;
                dst_row[o + 2] = s2.clamp(0.0, 255.0).round() as u8;
            }
        }
        tmp
    };

    if sh == dh {
        return horiz;
    }

    // Pass 2: vertical resample [sh, dw, 3] -> [dh, dw, 3]
    let cy = pil_precompute_bicubic_coeffs(src_h, dst_h);
    let mut out = vec![0u8; dh * dw * 3];
    let row_stride = dw * 3;
    for yy in 0..dh {
        let (ymin, count) = cy.bounds[yy];
        let k = &cy.kk[yy * cy.ksize..yy * cy.ksize + count];
        let dst_row = &mut out[yy * row_stride..(yy + 1) * row_stride];
        for xx in 0..dw {
            let c_off = xx * 3;
            let mut s0 = 0.0f64;
            let mut s1 = 0.0f64;
            let mut s2 = 0.0f64;
            for y in 0..count {
                let w = k[y];
                let idx = (ymin + y) * row_stride + c_off;
                s0 += w * (horiz[idx] as f64);
                s1 += w * (horiz[idx + 1] as f64);
                s2 += w * (horiz[idx + 2] as f64);
            }
            dst_row[c_off] = s0.clamp(0.0, 255.0).round() as u8;
            dst_row[c_off + 1] = s1.clamp(0.0, 255.0).round() as u8;
            dst_row[c_off + 2] = s2.clamp(0.0, 255.0).round() as u8;
        }
    }
    out
}

/// Exact aspect-preserving PIL antialiased bicubic resize + centered RGB(127, 127, 127) pad
/// to `(dst_w, dst_h)`, matching `PIL.ImageOps.pad(image, (dst_w, dst_h), color=(127, 127, 127))`.
pub fn resize_and_pad_rgb(src: &[u8], src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Vec<u8> {
    // Match `PIL.ImageOps.contain(image, (dst_w, dst_h))` exact dimension rounding
    let im_ratio = (src_w as f64) / (src_h as f64);
    let dest_ratio = (dst_w as f64) / (dst_h as f64);
    let (new_w, new_h) = if im_ratio != dest_ratio {
        if im_ratio > dest_ratio {
            let nh = py_round_even_u32((src_h as f64) / (src_w as f64) * (dst_w as f64)).clamp(1, dst_h);
            (dst_w, nh)
        } else {
            let nw = py_round_even_u32((src_w as f64) / (src_h as f64) * (dst_h as f64)).clamp(1, dst_w);
            (nw, dst_h)
        }
    } else {
        (dst_w, dst_h)
    };

    let resized = pil_resize_bicubic_rgb(src, src_w, src_h, new_w, new_h);
    if new_w == dst_w && new_h == dst_h {
        return resized;
    }

    let mut canvas = vec![127u8; (dst_w as usize) * (dst_h as usize) * 3];
    // Match `PIL.ImageOps.pad` centering=(0.5, 0.5): `round((dst - new) * 0.5)` (round-half-to-even!)
    let off_x = if new_w != dst_w {
        py_round_even_u32(((dst_w - new_w) as f64) * 0.5) as usize
    } else {
        0
    };
    let off_y = if new_h != dst_h {
        py_round_even_u32(((dst_h - new_h) as f64) * 0.5) as usize
    } else {
        0
    };

    let nw = new_w as usize;
    let dw = dst_w as usize;
    for y in 0..(new_h as usize) {
        let src_row = &resized[y * nw * 3..(y + 1) * nw * 3];
        let dst_off = ((off_y + y) * dw + off_x) * 3;
        canvas[dst_off..dst_off + nw * 3].copy_from_slice(src_row);
    }
    canvas
}

/// Convert RGB24 `[best_h, best_w, 3]` into normalized `[-1, 1]` patches `[n_vit_h * n_vit_w, 3, 14, 14]`.
fn pack_patches_f32(rgb: &[u8], best_w: u32, best_h: u32, n_vit_h: u32, n_vit_w: u32) -> Vec<f32> {
    let p = VISION_PATCH_SIZE as usize;
    let total_patches = (n_vit_h as usize) * (n_vit_w as usize);
    let mut out = vec![0.0f32; total_patches * VISION_PATCH_DIM];
    let bw = best_w as usize;
    let _ = best_h;
    for pr in 0..(n_vit_h as usize) {
        for pc in 0..(n_vit_w as usize) {
            let patch_base = (pr * (n_vit_w as usize) + pc) * VISION_PATCH_DIM;
            for ch in 0..3usize {
                let ch_base = patch_base + ch * p * p;
                for py in 0..p {
                    let y = pr * p + py;
                    for px in 0..p {
                        let x = pc * p + px;
                        let pix = rgb[(y * bw + x) * 3 + ch] as f32;
                        out[ch_base + py * p + px] = (pix / 255.0 - 0.5) / 0.5;
                    }
                }
            }
        }
    }
    out
}

/// Full end-to-end preprocessing from raw PNG/JPEG bytes to `PreparedImage`.
pub fn prepare_image_from_bytes(raw: &[u8]) -> Result<PreparedImage, String> {
    let decode_permit = DecodePermit::acquire();
    let (w, h, rgb) = decode_png_or_jpeg_rgb(raw)?;
    let plan = plan_image_grid_1214(w, h)?;
    let patch_bytes = (plan.n_vit_h as usize)
        .checked_mul(plan.n_vit_w as usize)
        .and_then(|p| p.checked_mul(VISION_PATCH_DIM))
        .and_then(|e| e.checked_mul(std::mem::size_of::<f32>()))
        .ok_or_else(|| "patch buffer size overflow".to_string())?;
    let host_reservation = VisionHostReservation::try_reserve(patch_bytes)?;
    let padded = resize_and_pad_rgb(&rgb, w, h, plan.best_width, plan.best_height);
    drop(rgb);
    drop(decode_permit);
    let patches_f32 = pack_patches_f32(&padded, plan.best_width, plan.best_height, plan.n_vit_h, plan.n_vit_w);
    Ok(PreparedImage {
        patches_f32,
        n_vit_h: plan.n_vit_h,
        n_vit_w: plan.n_vit_w,
        n_llm_h: plan.n_llm_h,
        n_llm_w: plan.n_llm_w,
        span_tokens: plan.span_tokens,
        span_start: 0,
        _host_reservation: host_reservation,
    })
}
