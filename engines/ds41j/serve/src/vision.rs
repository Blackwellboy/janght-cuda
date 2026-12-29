//! Native DeepSeek-V4.1-1214 multimodal vision preprocessor (100% pure Rust).
//!
//! Built directly from DeepSeek AI's official `inference/image_processor.py`
//! specification and `image` crate (PNG/JPEG/WebP), with zero C dependencies or vendored
//! `stb_image.h`, exact Pillow `ImageOps.pad(..., BICUBIC, (127,127,127))` Keys
//! bicubic resampling, strict security/resource limits, concurrency semaphore, and
//! RAII host memory accounting.

use base64::engine::general_purpose::STANDARD as B64_STD;
use base64::Engine as _;
use image::ImageReader;
use std::io::Cursor;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};

pub const VISION_PATCH_SIZE: u32 = 14;
pub const VISION_PATCH_DIM: usize = 3 * 14 * 14; // 588
pub const VISION_DOWNSAMPLE_RATIO: u32 = 3;
pub const VISION_MAX_TOKENS_PER_IMAGE: u32 = 1024;
pub const VISION_MIN_PIXELS: u64 = 295_936; // 544 * 544
pub const VISION_MAX_VIT_DIM: u32 = 3072;
pub const VISION_MAX_PATCHES: usize = 16_384;

pub const MAX_IMAGES_PER_REQUEST: usize = 32;
pub const MAX_VISION_TOKENS_PER_REQUEST: usize = 16_384;
pub const MAX_BASE64_BYTES: usize = 24 * 1024 * 1024;
pub const MAX_RAW_IMAGE_BYTES: usize = 18 * 1024 * 1024;
pub const MAX_IMAGE_DIM: u32 = 16_384;
pub const MAX_IMAGE_PIXELS: u64 = 32_000_000;
pub const MAX_CONCURRENT_IMAGE_DECODES: usize = 2;
pub const MAX_OUTSTANDING_VISION_HOST_BYTES: usize = 256 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VisionError {
    BadRequest(String),
    Overloaded(String),
}

impl std::fmt::Display for VisionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            VisionError::BadRequest(s) | VisionError::Overloaded(s) => f.write_str(s),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisionGridPlan {
    pub vit_h: u32,
    pub vit_w: u32,
    pub llm_h: u32,
    pub llm_w: u32,
    pub best_h: u32,
    pub best_w: u32,
    pub span_tokens: u32,
}

/// Process-wide RAII host memory budget reservation for live decoded image patch buffers.
static OUTSTANDING_HOST_BYTES: AtomicUsize = AtomicUsize::new(0);

#[derive(Debug)]
pub struct VisionHostGuard {
    bytes: usize,
}

impl VisionHostGuard {
    pub fn try_acquire(bytes: usize) -> Result<Self, VisionError> {
        Self::try_acquire_with_cap(bytes, MAX_OUTSTANDING_VISION_HOST_BYTES)
    }

    pub fn try_acquire_with_cap(bytes: usize, cap: usize) -> Result<Self, VisionError> {
        let mut cur = OUTSTANDING_HOST_BYTES.load(Ordering::Acquire);
        loop {
            let next = cur.checked_add(bytes).ok_or_else(|| {
                VisionError::Overloaded("vision host memory budget exceeded".to_string())
            })?;
            if next > cap {
                return Err(VisionError::Overloaded(format!(
                    "vision host memory budget exceeded ({next} > {cap} bytes)"
                )));
            }
            match OUTSTANDING_HOST_BYTES.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Ok(Self { bytes }),
                Err(actual) => cur = actual,
            }
        }
    }

    #[allow(dead_code)]
    pub fn current_reserved_bytes() -> usize {
        OUTSTANDING_HOST_BYTES.load(Ordering::Acquire)
    }
}

impl Drop for VisionHostGuard {
    fn drop(&mut self) {
        OUTSTANDING_HOST_BYTES.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

/// Process-wide 2-slot decode semaphore bounding peak concurrent RGB decode RAM.
static DECODE_SEM: (Mutex<usize>, Condvar) = (Mutex::new(0), Condvar::new());

struct DecodePermit;
impl DecodePermit {
    fn acquire() -> Self {
        let (lock, cv) = &DECODE_SEM;
        let mut active = lock.lock().unwrap();
        while *active >= MAX_CONCURRENT_IMAGE_DECODES {
            active = cv.wait(active).unwrap();
        }
        *active += 1;
        Self
    }
}
impl Drop for DecodePermit {
    fn drop(&mut self) {
        let (lock, cv) = &DECODE_SEM;
        let mut active = lock.lock().unwrap();
        *active = active.saturating_sub(1);
        cv.notify_one();
    }
}

/// Decoded, resized, padded, and normalized image ready for `janght_image_t`.
#[derive(Debug)]
pub struct PreparedImage {
    pub patches_f32: Vec<f32>,
    pub vit_h: u32,
    pub vit_w: u32,
    pub llm_h: u32,
    pub llm_w: u32,
    pub span_start: u32,
    pub span_len: u32,
    _host_guard: VisionHostGuard,
}

#[derive(Clone, Debug)]
pub enum RawImageSource {
    DataUrl(String),
    Base64 { media_type: String, data: String },
}

pub fn num_image_tokens(llm_h: u32, llm_w: u32) -> u32 {
    llm_h.saturating_mul(llm_w.saturating_add(1)).saturating_add(2)
}

fn llm_grid(best_h: u32, best_w: u32) -> (u32, u32) {
    let vit_h = best_h / VISION_PATCH_SIZE;
    let vit_w = best_w / VISION_PATCH_SIZE;
    let lh = vit_h.div_ceil(VISION_DOWNSAMPLE_RATIO);
    let lw = vit_w.div_ceil(VISION_DOWNSAMPLE_RATIO);
    (lh, lw)
}

/// Exact DeepSeek-V4.1-1214 dynamic resolution grid planner (`plan_image_grid` + `safe_resize`).
pub fn plan_image_grid_1214(orig_w: u32, orig_h: u32) -> Result<VisionGridPlan, VisionError> {
    if orig_w == 0 || orig_h == 0 {
        return Err(VisionError::BadRequest("image dimensions must be non-zero".to_string()));
    }
    if orig_w > MAX_IMAGE_DIM || orig_h > MAX_IMAGE_DIM {
        return Err(VisionError::BadRequest(format!(
            "image dimensions {orig_w}x{orig_h} exceed max {MAX_IMAGE_DIM}"
        )));
    }
    let pixels = (orig_w as u64) * (orig_h as u64);
    if pixels > MAX_IMAGE_PIXELS {
        return Err(VisionError::BadRequest(format!(
            "image pixel count {pixels} exceeds max {MAX_IMAGE_PIXELS}"
        )));
    }

    let mut w = orig_w as f64;
    let mut h = orig_h as f64;
    if pixels < VISION_MIN_PIXELS {
        let ratio = (VISION_MIN_PIXELS as f64 / pixels as f64).sqrt();
        w = ((w * ratio) as u64).max(1) as f64;
        h = ((h * ratio) as u64).max(1) as f64;
    }

    let p = VISION_PATCH_SIZE as f64;
    let mut best_w = (w / p).ceil() as u32 * VISION_PATCH_SIZE;
    let mut best_h = (h / p).ceil() as u32 * VISION_PATCH_SIZE;
    let (mut llm_h, mut llm_w) = llm_grid(best_h, best_w);

    if num_image_tokens(llm_h, llm_w) > VISION_MAX_TOKENS_PER_IMAGE {
        let ratio = h / w;
        let max_n = VISION_MAX_TOKENS_PER_IMAGE as f64;
        let max_w_float = ((max_n - 2.0) / ratio + 0.25).sqrt() - 0.5;
        let max_h_float = max_w_float * ratio;
        let cell = VISION_PATCH_SIZE * VISION_DOWNSAMPLE_RATIO; // 42

        if max_w_float < 1.0 {
            best_h = ((VISION_MAX_TOKENS_PER_IMAGE - 2) / 2) * cell;
            best_w = cell;
        } else if max_h_float < 1.0 {
            best_h = cell;
            best_w = (VISION_MAX_TOKENS_PER_IMAGE - 3) * cell;
        } else {
            let beta = ((max_w_float.floor() * cell as f64) / w)
                .min((max_h_float.floor() * cell as f64) / h);
            let vh = ((h * beta / p).floor() as u32).max(1);
            let vw = ((w * beta / p).floor() as u32).max(1);
            best_h = vh * VISION_PATCH_SIZE;
            best_w = vw * VISION_PATCH_SIZE;
        }
        (llm_h, llm_w) = llm_grid(best_h, best_w);
    }

    let vit_h = best_h / VISION_PATCH_SIZE;
    let vit_w = best_w / VISION_PATCH_SIZE;
    let span_tokens = num_image_tokens(llm_h, llm_w);

    if vit_h == 0
        || vit_w == 0
        || vit_h > VISION_MAX_VIT_DIM
        || vit_w > VISION_MAX_VIT_DIM
        || (vit_h as usize) * (vit_w as usize) > VISION_MAX_PATCHES
        || span_tokens > VISION_MAX_TOKENS_PER_IMAGE
    {
        return Err(VisionError::BadRequest(format!(
            "computed vision grid {vit_h}x{vit_w} ({span_tokens} tokens) exceeds 1214 bounds"
        )));
    }

    Ok(VisionGridPlan {
        vit_h,
        vit_w,
        llm_h,
        llm_w,
        best_h,
        best_w,
        span_tokens,
    })
}

fn validate_mime(mime: &str) -> Result<image::ImageFormat, VisionError> {
    let lower = mime.trim().to_ascii_lowercase();
    match lower.as_str() {
        "image/png" => Ok(image::ImageFormat::Png),
        "image/jpeg" | "image/jpg" => Ok(image::ImageFormat::Jpeg),
        "image/webp" => Ok(image::ImageFormat::WebP),
        other => Err(VisionError::BadRequest(format!(
            "unsupported image media_type '{other}' (expected image/png, image/jpeg or image/webp)"
        ))),
    }
}

pub fn decode_image_source_bytes(
    src: &RawImageSource,
) -> Result<(Vec<u8>, image::ImageFormat), VisionError> {
    let (fmt, b64_raw) = match src {
        RawImageSource::DataUrl(url) => {
            let trimmed = url.trim();
            if !trimmed.starts_with("data:") {
                return Err(VisionError::BadRequest(
                    "only base64 data: URLs are supported for image inputs".to_string(),
                ));
            }
            let rest = &trimmed[5..];
            let (meta, payload) = rest.split_once(',').ok_or_else(|| {
                VisionError::BadRequest("malformed data: URL (missing comma)".to_string())
            })?;
            let mut parts = meta.split(';');
            let mime = parts.next().unwrap_or("");
            let has_b64 = parts.any(|p| p.trim().eq_ignore_ascii_case("base64"));
            if !has_b64 {
                return Err(VisionError::BadRequest(
                    "data: URL must specify ;base64 encoding".to_string(),
                ));
            }
            (validate_mime(mime)?, payload)
        }
        RawImageSource::Base64 { media_type, data } => (validate_mime(media_type)?, data.as_str()),
    };

    if b64_raw.len() > MAX_BASE64_BYTES {
        return Err(VisionError::BadRequest(format!(
            "base64 image payload exceeds max {} bytes",
            MAX_BASE64_BYTES
        )));
    }

    // Strip ASCII whitespace (strict RFC 4648 alphabet otherwise).
    let cleaned: Vec<u8> = b64_raw
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    if cleaned.is_empty() {
        return Err(VisionError::BadRequest("empty base64 image payload".to_string()));
    }
    let decoded = B64_STD
        .decode(&cleaned)
        .map_err(|e| VisionError::BadRequest(format!("invalid base64 image data: {e}")))?;

    if decoded.len() > MAX_RAW_IMAGE_BYTES {
        return Err(VisionError::BadRequest(format!(
            "decoded image exceeds max {} bytes",
            MAX_RAW_IMAGE_BYTES
        )));
    }

    // Verify magic header bytes
    let (name, magic_ok) = match fmt {
        image::ImageFormat::Png => ("PNG", decoded.starts_with(b"\x89PNG\r\n\x1a\n")),
        image::ImageFormat::WebP => (
            "WebP",
            decoded.len() >= 12 && decoded.starts_with(b"RIFF") && &decoded[8..12] == b"WEBP",
        ),
        _ => ("JPEG", decoded.starts_with(&[0xFF, 0xD8, 0xFF])),
    };
    if !magic_ok {
        return Err(VisionError::BadRequest(format!("invalid {name} magic header")));
    }

    Ok((decoded, fmt))
}

/// Strip benign camera/EXIF trailing bytes past the JPEG EOI (`FF D9`) marker while
/// strictly preserving full entropy-coded scan segments.
fn trim_jpeg_trailing_bytes(raw: &[u8]) -> &[u8] {
    if raw.len() < 4 || raw[0] != 0xFF || raw[1] != 0xD8 {
        return raw;
    }
    let mut i = 2usize;
    let mut in_scan = false;
    while i + 1 < raw.len() {
        if !in_scan {
            if raw[i] != 0xFF {
                i += 1;
                continue;
            }
            while i < raw.len() && raw[i] == 0xFF {
                i += 1;
            }
            if i >= raw.len() {
                break;
            }
            let marker = raw[i];
            i += 1;
            if marker == 0xD9 {
                return &raw[..i];
            }
            if marker == 0x00 || (0xD0..=0xD8).contains(&marker) || marker == 0x01 {
                continue;
            }
            if i + 2 > raw.len() {
                break;
            }
            let seg_len = u16::from_be_bytes([raw[i], raw[i + 1]]) as usize;
            if seg_len < 2 || i + seg_len > raw.len() {
                break;
            }
            i += seg_len;
            if marker == 0xDA {
                in_scan = true;
            }
        } else if raw[i] == 0xFF {
            let next = raw[i + 1];
            if next == 0x00 || (0xD0..=0xD7).contains(&next) {
                i += 2;
            } else if next == 0xFF {
                i += 1;
            } else if next == 0xD9 {
                return &raw[..i + 2];
            } else {
                in_scan = false;
            }
        } else {
            i += 1;
        }
    }
    raw
}

/// Keys (1981) cubic interpolation kernel with `a = -0.5` (matches Pillow `BICUBIC`).
#[inline]
fn keys_bicubic_weight(x: f64) -> f64 {
    let a = -0.5f64;
    let ax = x.abs();
    if ax < 1.0 {
        ((a + 2.0) * ax - (a + 3.0)) * ax * ax + 1.0
    } else if ax < 2.0 {
        (((a * ax - 5.0 * a) * ax + 8.0 * a) * ax) - 4.0 * a
    } else {
        0.0
    }
}

// Pillow uses 22 fractional bits for RGB filters and stores each pass as bytes.
const FILTER_SCALE: i32 = 1 << 22;

fn filter_byte(sum: i32) -> u8 {
    ((sum + FILTER_SCALE / 2) / FILTER_SCALE).clamp(0, 255) as u8
}

struct AxisCoeffs {
    bounds: Vec<(usize, usize)>,
    weights: Vec<i32>,
    ksize: usize,
}

fn precompute_bicubic_axis(src_len: usize, dst_len: usize) -> AxisCoeffs {
    let scale = src_len as f64 / dst_len as f64;
    let filterscale = scale.max(1.0);
    let support = 2.0 * filterscale;
    let ksize = (support.ceil() as usize) * 2 + 1;
    let mut bounds = Vec::with_capacity(dst_len);
    let mut weights = vec![0i32; dst_len * ksize];
    let mut kernel = vec![0.0f64; ksize];

    for dst_i in 0..dst_len {
        let center = (dst_i as f64 + 0.5) * scale;
        let xmin = ((center - support + 0.5).floor() as isize).max(0) as usize;
        let xmax = ((center + support + 0.5).floor() as isize).min(src_len as isize) as usize;
        let count = xmax.saturating_sub(xmin);
        bounds.push((xmin, count));
        let row = &mut kernel[..count];
        let mut sum = 0.0f64;
        for (j, slot) in row.iter_mut().enumerate() {
            let dist = ((xmin + j) as f64 + 0.5 - center) / filterscale;
            let w = keys_bicubic_weight(dist);
            *slot = w;
            sum += w;
        }
        if sum != 0.0 {
            let inv = 1.0 / sum;
            for (j, &w) in row.iter().enumerate() {
                weights[dst_i * ksize + j] = (w * inv * FILTER_SCALE as f64).round() as i32;
            }
        }
    }
    AxisCoeffs {
        bounds,
        weights,
        ksize,
    }
}

/// 2-pass separable antialiased Keys bicubic RGB resize matching Pillow's `Resampling.BICUBIC`.
pub fn resize_rgb_bicubic_pil(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<u8> {
    if src_w == dst_w && src_h == dst_h {
        return src.to_vec();
    }
    // Horizontal pass -> u8 RGB [src_h, dst_w, 3]
    let h_coeffs = precompute_bicubic_axis(src_w, dst_w);
    let mut tmp = vec![0u8; src_h * dst_w * 3];
    for y in 0..src_h {
        let srow = &src[y * src_w * 3..(y + 1) * src_w * 3];
        let drow = &mut tmp[y * dst_w * 3..(y + 1) * dst_w * 3];
        for x in 0..dst_w {
            let (xmin, count) = h_coeffs.bounds[x];
            let wslice = &h_coeffs.weights[x * h_coeffs.ksize..x * h_coeffs.ksize + count];
            let (mut r, mut g, mut b) = (0i32, 0i32, 0i32);
            for (j, &w) in wslice.iter().enumerate() {
                let off = (xmin + j) * 3;
                r += srow[off] as i32 * w;
                g += srow[off + 1] as i32 * w;
                b += srow[off + 2] as i32 * w;
            }
            let doff = x * 3;
            drow[doff] = filter_byte(r);
            drow[doff + 1] = filter_byte(g);
            drow[doff + 2] = filter_byte(b);
        }
    }

    // Vertical pass -> u8 RGB [dst_h, dst_w, 3]
    let v_coeffs = precompute_bicubic_axis(src_h, dst_h);
    let mut dst = vec![0u8; dst_h * dst_w * 3];
    for y in 0..dst_h {
        let (ymin, count) = v_coeffs.bounds[y];
        let wslice = &v_coeffs.weights[y * v_coeffs.ksize..y * v_coeffs.ksize + count];
        let drow = &mut dst[y * dst_w * 3..(y + 1) * dst_w * 3];
        for x in 0..dst_w {
            let (mut r, mut g, mut b) = (0i32, 0i32, 0i32);
            for (j, &w) in wslice.iter().enumerate() {
                let off = ((ymin + j) * dst_w + x) * 3;
                r += tmp[off] as i32 * w;
                g += tmp[off + 1] as i32 * w;
                b += tmp[off + 2] as i32 * w;
            }
            let doff = x * 3;
            drow[doff] = filter_byte(r);
            drow[doff + 1] = filter_byte(g);
            drow[doff + 2] = filter_byte(b);
        }
    }
    dst
}

/// Exact `PIL.ImageOps.pad(im, (dst_w, dst_h), method=BICUBIC, color=(127, 127, 127))`.
pub fn pad_rgb_bicubic_pil(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<u8> {
    let rw = dst_w as f64 / src_w as f64;
    let rh = dst_h as f64 / src_h as f64;
    let (new_w, new_h) = if rw <= rh {
        let nw = dst_w;
        let nh = ((src_h as f64 * rw).round_ties_even() as usize).clamp(1, dst_h);
        (nw, nh)
    } else {
        let nh = dst_h;
        let nw = ((src_w as f64 * rh).round_ties_even() as usize).clamp(1, dst_w);
        (nw, nh)
    };

    let resized = resize_rgb_bicubic_pil(src, src_w, src_h, new_w, new_h);
    if new_w == dst_w && new_h == dst_h {
        return resized;
    }

    let mut canvas = vec![127u8; dst_w * dst_h * 3];
    let ox = (((dst_w - new_w) as f64 * 0.5).round_ties_even() as usize).min(dst_w - new_w);
    let oy = (((dst_h - new_h) as f64 * 0.5).round_ties_even() as usize).min(dst_h - new_h);
    for y in 0..new_h {
        let s = &resized[y * new_w * 3..(y + 1) * new_w * 3];
        let d_off = ((oy + y) * dst_w + ox) * 3;
        canvas[d_off..d_off + new_w * 3].copy_from_slice(s);
    }
    canvas
}

/// Decode, plan grid, resize+pad, normalize `[-1, 1]`, and pack CHW 14×14 patches.
pub fn prepare_image_1214(src: &RawImageSource) -> Result<PreparedImage, VisionError> {
    let (raw_bytes, fmt) = decode_image_source_bytes(src)?;
    let _permit = DecodePermit::acquire();

    let slice = if fmt == image::ImageFormat::Jpeg {
        trim_jpeg_trailing_bytes(&raw_bytes)
    } else {
        raw_bytes.as_slice()
    };

    let mut reader = ImageReader::with_format(Cursor::new(slice), fmt);
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_IMAGE_DIM);
    limits.max_image_height = Some(MAX_IMAGE_DIM);
    limits.max_alloc = Some(192 * 1024 * 1024);
    reader.limits(limits);

    let (orig_w, orig_h) = reader
        .into_dimensions()
        .map_err(|e| VisionError::BadRequest(format!("invalid image header: {e}")))?;
    let plan = plan_image_grid_1214(orig_w, orig_h)?;

    let num_patches = (plan.vit_h as usize) * (plan.vit_w as usize);
    let patch_floats = num_patches * VISION_PATCH_DIM;
    let host_guard = VisionHostGuard::try_acquire(patch_floats * std::mem::size_of::<f32>())?;

    let mut dec_reader = ImageReader::with_format(Cursor::new(slice), fmt);
    let mut dec_limits = image::Limits::default();
    dec_limits.max_image_width = Some(MAX_IMAGE_DIM);
    dec_limits.max_image_height = Some(MAX_IMAGE_DIM);
    dec_limits.max_alloc = Some(192 * 1024 * 1024);
    dec_reader.limits(dec_limits);

    let dyn_img = dec_reader
        .decode()
        .map_err(|e| VisionError::BadRequest(format!("failed to decode image: {e}")))?;
    let rgb = dyn_img.to_rgb8();
    let (w, h) = (rgb.width() as usize, rgb.height() as usize);
    let padded = pad_rgb_bicubic_pil(
        rgb.as_raw(),
        w,
        h,
        plan.best_w as usize,
        plan.best_h as usize,
    );

    // Pack [vit_h * vit_w, 3, 14, 14] normalized to [-1.0, 1.0]
    let p = VISION_PATCH_SIZE as usize;
    let bw = plan.best_w as usize;
    let vh = plan.vit_h as usize;
    let vw = plan.vit_w as usize;
    let mut patches = vec![0.0f32; patch_floats];

    for pr in 0..vh {
        for pc in 0..vw {
            let patch_base = (pr * vw + pc) * VISION_PATCH_DIM;
            for py in 0..p {
                let img_y = pr * p + py;
                for px in 0..p {
                    let img_x = pc * p + px;
                    let rgb_off = (img_y * bw + img_x) * 3;
                    let cell = py * p + px;
                    for c in 0..3 {
                        let norm = (padded[rgb_off + c] as f32 / 255.0 - 0.5) / 0.5;
                        patches[patch_base + c * (p * p) + cell] = norm;
                    }
                }
            }
        }
    }

    Ok(PreparedImage {
        patches_f32: patches,
        vit_h: plan.vit_h,
        vit_w: plan.vit_w,
        llm_h: plan.llm_h,
        llm_w: plan.llm_w,
        span_start: 0,
        span_len: plan.span_tokens,
        _host_guard: host_guard,
    })
}

pub fn prepare_request_images(sources: &[RawImageSource]) -> Result<Vec<PreparedImage>, VisionError> {
    if sources.len() > MAX_IMAGES_PER_REQUEST {
        return Err(VisionError::BadRequest(format!(
            "too many images in request ({} > max {MAX_IMAGES_PER_REQUEST})",
            sources.len()
        )));
    }
    let mut prepared = Vec::with_capacity(sources.len());
    let mut total_vision_tokens = 0usize;
    for src in sources {
        let img = crate::blocking(|| prepare_image_1214(src))?;
        total_vision_tokens += img.span_len as usize;
        if total_vision_tokens > MAX_VISION_TOKENS_PER_REQUEST {
            return Err(VisionError::BadRequest(format!(
                "total vision tokens ({total_vision_tokens}) exceeds max {MAX_VISION_TOKENS_PER_REQUEST}"
            )));
        }
        prepared.push(img);
    }
    Ok(prepared)
}
