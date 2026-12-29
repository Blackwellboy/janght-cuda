//! Async HTTP/1.1 transport built on `tokio` + `httparse` with strict hardening:
//! connection cap, Slowloris total-read deadline, chunked decoding (RFC 9112),
//! `Expect: 100-continue` after size validation, `POST` loopback `Host` guard,
//! constant-time API-key auth, CORS, SSE framing with write deadlines, and
//! non-blocking peer disconnect detection.

use std::net::Ipv4Addr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::TcpStream;

pub const MAX_REQ_BYTES: usize = 32 * 1024 * 1024;
pub const READ_TIMEOUT: Duration = Duration::from_secs(30);
pub const WRITE_TIMEOUT: Duration = Duration::from_secs(10);
pub const PEER_CHECK_INTERVAL: Duration = Duration::from_millis(250);
const MAX_CHUNK_LINE_BYTES: usize = 8192;
const MAX_TRAILER_LINE_BYTES: usize = 16384;

pub fn max_http_connections(max_slots: u32) -> usize {
    ((max_slots as usize) * 4).max(256)
}

/// RAII connection counter ensuring decrements on both normal exit and panic unwind.
pub struct HttpConnGuard {
    counter: Arc<AtomicUsize>,
}

impl HttpConnGuard {
    pub fn try_acquire(counter: Arc<AtomicUsize>, cap: usize) -> Option<Self> {
        let mut cur = counter.load(Ordering::Acquire);
        loop {
            if cur >= cap {
                return None;
            }
            match counter.compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return Some(Self { counter }),
                Err(actual) => cur = actual,
            }
        }
    }
}

impl Drop for HttpConnGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

#[derive(Debug, Clone)]
pub struct ParsedHttpRequest {
    pub http11: bool,
    pub method: String,
    pub path: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl ParsedHttpRequest {
    pub fn header_first(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HttpReadError {
    EofOrIo,
    Timeout,
    PayloadTooLarge,
    BadRequest(&'static str),
}

/// Constant-time byte comparison for API key validation.
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = a.len() ^ b.len();
    let max_len = a.len().max(b.len());
    for i in 0..max_len {
        let ba = a.get(i).copied().unwrap_or(0);
        let bb = b.get(i).copied().unwrap_or(0);
        diff |= (ba ^ bb) as usize;
    }
    diff == 0
}

pub fn check_api_key(req: &ParsedHttpRequest, expected: Option<&str>) -> bool {
    let Some(exp) = expected else {
        return true;
    };
    if exp.is_empty() {
        return true;
    }
    for (k, v) in &req.headers {
        if k.eq_ignore_ascii_case("authorization") {
            let mut val = v.trim();
            if let Some(rest) = val.strip_prefix("Bearer ").or_else(|| val.strip_prefix("bearer ")) {
                val = rest.trim();
            }
            if constant_time_eq(val.as_bytes(), exp.as_bytes()) {
                return true;
            }
        } else if k.eq_ignore_ascii_case("x-api-key") {
            let val = v.trim();
            if constant_time_eq(val.as_bytes(), exp.as_bytes()) {
                return true;
            }
        }
    }
    false
}

pub fn is_valid_loopback_host_header(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return false;
    }
    if let Some(rest) = trimmed.strip_prefix('[') {
        let Some((inner, after)) = rest.split_once(']') else {
            return false;
        };
        if inner != "::1" {
            return false;
        }
        if after.is_empty() {
            return true;
        }
        let Some(port_s) = after.strip_prefix(':') else {
            return false;
        };
        return !port_s.is_empty()
            && port_s.bytes().all(|b| b.is_ascii_digit())
            && port_s.parse::<u16>().is_ok();
    }

    let (host, port_opt) = match trimmed.split_once(':') {
        Some((h, p)) => (h, Some(p)),
        None => (trimmed, None),
    };
    if let Some(port_s) = port_opt {
        if port_s.is_empty()
            || !port_s.bytes().all(|b| b.is_ascii_digit())
            || port_s.parse::<u16>().is_err()
        {
            return false;
        }
    }
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    if let Ok(ip) = host.parse::<Ipv4Addr>() {
        return ip.is_loopback();
    }
    false
}

/// DNS-rebinding `Host` guard on POST requests.
pub fn validate_post_host(
    req: &ParsedHttpRequest,
    allow_remote_bind: bool,
) -> Result<(), (u16, &'static str)> {
    if !req.method.eq_ignore_ascii_case("POST") {
        return Ok(());
    }
    let hosts: Vec<&str> = req
        .headers
        .iter()
        .filter(|(k, _)| k.eq_ignore_ascii_case("host"))
        .map(|(_, v)| v.as_str())
        .collect();
    if hosts.is_empty() {
        return Err((400, "missing Host header"));
    }
    if hosts.len() > 1 || hosts[0].trim().is_empty() {
        return Err((403, "expected a loopback Host"));
    }
    if !allow_remote_bind && !is_valid_loopback_host_header(hosts[0]) {
        return Err((403, "expected a loopback Host"));
    }
    Ok(())
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n").map(|p| p + 4)
}

fn find_crlf(buf: &[u8], from: usize) -> Option<usize> {
    buf[from..].windows(2).position(|w| w == b"\r\n").map(|p| from + p)
}

async fn read_more_with_deadline<S: AsyncRead + Unpin>(
    stream: &mut S,
    buf: &mut Vec<u8>,
    deadline: Instant,
    max_wire: usize,
) -> Result<usize, HttpReadError> {
    let now = Instant::now();
    if now >= deadline {
        return Err(HttpReadError::Timeout);
    }
    let rem = deadline.saturating_duration_since(now);
    let mut tmp = [0u8; 8192];
    match tokio::time::timeout(rem, stream.read(&mut tmp)).await {
        Err(_) => Err(HttpReadError::Timeout),
        Ok(Err(_)) => Err(HttpReadError::EofOrIo),
        Ok(Ok(0)) => Ok(0),
        Ok(Ok(n)) => {
            if buf.len().saturating_add(n) > max_wire {
                return Err(HttpReadError::PayloadTooLarge);
            }
            buf.extend_from_slice(&tmp[..n]);
            Ok(n)
        }
    }
}

/// Read one full HTTP/1.1 request with configurable total deadline and byte cap.
pub async fn read_http_request<S: AsyncRead + AsyncWrite + Unpin>(
    stream: &mut S,
    max_bytes: usize,
    read_timeout: Duration,
) -> Result<ParsedHttpRequest, HttpReadError> {
    let deadline = Instant::now() + read_timeout;
    let max_wire = (max_bytes.saturating_mul(2)).max(max_bytes.saturating_add(4096));
    let mut raw = Vec::with_capacity(4096);

    // 1. Read until \r\n\r\n
    let mut scanned = 0usize; // look at each byte once, however long the headers get
    let header_end = loop {
        if let Some(pos) = find_header_end(&raw[scanned..]) {
            break scanned + pos;
        }
        scanned = raw.len().saturating_sub(3);
        if raw.len() > max_bytes {
            return Err(HttpReadError::PayloadTooLarge);
        }
        let n = read_more_with_deadline(stream, &mut raw, deadline, max_wire).await?;
        if n == 0 {
            return Err(HttpReadError::EofOrIo);
        }
    };

    if header_end > max_bytes {
        return Err(HttpReadError::PayloadTooLarge);
    }

    // 2. Parse request line & headers via `httparse`
    let mut hdr_slots = [httparse::EMPTY_HEADER; 128];
    let mut parsed = httparse::Request::new(&mut hdr_slots);
    match parsed.parse(&raw[..header_end]) {
        Ok(httparse::Status::Complete(_)) => {}
        Ok(httparse::Status::Partial) | Err(_) => {
            return Err(HttpReadError::BadRequest("malformed HTTP request headers"));
        }
    }

    let http11 = parsed.version == Some(1);
    let method = parsed
        .method
        .ok_or(HttpReadError::BadRequest("missing HTTP method"))?
        .to_string();
    let raw_target = parsed
        .path
        .ok_or(HttpReadError::BadRequest("missing HTTP request target"))?;
    let path = raw_target
        .split_once('?')
        .map(|(p, _)| p)
        .unwrap_or(raw_target)
        .to_string();

    let mut headers = Vec::with_capacity(parsed.headers.len());
    let mut content_length: Option<usize> = None;
    let mut has_te = false;
    let mut is_chunked = false;
    let mut expect_100 = false;

    for h in parsed.headers.iter() {
        let name = h.name.to_string();
        let val = std::str::from_utf8(h.value)
            .map_err(|_| HttpReadError::BadRequest("invalid UTF-8 header value"))?
            .to_string();

        if name.eq_ignore_ascii_case("content-length") {
            for part in val.split(',') {
                let t = part.trim();
                if t.is_empty() || !t.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(HttpReadError::BadRequest("invalid Content-Length header"));
                }
                let cl = t
                    .parse::<usize>()
                    .map_err(|_| HttpReadError::PayloadTooLarge)?;
                if let Some(prev) = content_length {
                    if prev != cl {
                        return Err(HttpReadError::BadRequest(
                            "conflicting Content-Length headers",
                        ));
                    }
                } else {
                    content_length = Some(cl);
                }
            }
        } else if name.eq_ignore_ascii_case("transfer-encoding") {
            has_te = true;
            let codings: Vec<&str> = val
                .split(',')
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .collect();
            if codings.len() != 1 || !codings[0].eq_ignore_ascii_case("chunked") {
                return Err(HttpReadError::BadRequest("unsupported Transfer-Encoding"));
            }
            is_chunked = true;
        } else if name.eq_ignore_ascii_case("expect") {
            if val.trim().eq_ignore_ascii_case("100-continue") {
                expect_100 = true;
            }
        }

        headers.push((name, val));
    }

    if has_te && content_length.is_some() {
        return Err(HttpReadError::BadRequest(
            "conflicting Content-Length and Transfer-Encoding headers",
        ));
    }

    // 3. Body framing
    let body = if is_chunked {
        if expect_100 && raw.len() == header_end {
            let _ = tokio::time::timeout(
                WRITE_TIMEOUT,
                stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n"),
            )
            .await;
            let _ = tokio::time::timeout(WRITE_TIMEOUT, stream.flush()).await;
        }
        decode_chunked_body(stream, &mut raw, header_end, max_bytes, max_wire, deadline).await?
    } else if let Some(cl) = content_length {
        let total_needed = header_end
            .checked_add(cl)
            .ok_or(HttpReadError::PayloadTooLarge)?;
        if total_needed > max_bytes {
            return Err(HttpReadError::PayloadTooLarge);
        }
        if expect_100 && raw.len() < total_needed {
            let _ = tokio::time::timeout(
                WRITE_TIMEOUT,
                stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n"),
            )
            .await;
            let _ = tokio::time::timeout(WRITE_TIMEOUT, stream.flush()).await;
        }
        while raw.len() < total_needed {
            let n = read_more_with_deadline(stream, &mut raw, deadline, max_wire).await?;
            if n == 0 {
                return Err(HttpReadError::EofOrIo);
            }
        }
        raw[header_end..total_needed].to_vec()
    } else {
        Vec::new()
    };

    Ok(ParsedHttpRequest {
        http11,
        method,
        path,
        headers,
        body,
    })
}

async fn decode_chunked_body<S: AsyncRead + Unpin>(
    stream: &mut S,
    raw: &mut Vec<u8>,
    header_end: usize,
    max_bytes: usize,
    max_wire: usize,
    deadline: Instant,
) -> Result<Vec<u8>, HttpReadError> {
    let mut cursor = header_end;
    let mut decoded = Vec::new();

    loop {
        // Read chunk-size line terminated by \r\n (tolerates RFC 9112 obs-text bytes in extensions!)
        let line_end = loop {
            if let Some(pos) = find_crlf(raw, cursor) {
                break pos;
            }
            if raw.len() - cursor > MAX_CHUNK_LINE_BYTES {
                return Err(HttpReadError::BadRequest("chunk size line too long"));
            }
            let n = read_more_with_deadline(stream, raw, deadline, max_wire).await?;
            if n == 0 {
                return Err(HttpReadError::EofOrIo);
            }
        };
        if line_end - cursor > MAX_CHUNK_LINE_BYTES {
            return Err(HttpReadError::BadRequest("chunk size line too long"));
        }
        let size_line = &raw[cursor..line_end];
        let hex_part = match size_line.iter().position(|&b| b == b';') {
            Some(semi) => &size_line[..semi],
            None => size_line,
        };
        let hex_str = std::str::from_utf8(hex_part)
            .map_err(|_| HttpReadError::BadRequest("invalid chunk size encoding"))?
            .trim();
        if hex_str.is_empty() || !hex_str.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(HttpReadError::BadRequest("invalid hex chunk size"));
        }
        let chunk_size = usize::from_str_radix(hex_str, 16)
            .map_err(|_| HttpReadError::PayloadTooLarge)?;
        cursor = line_end + 2;

        if chunk_size == 0 {
            // Read trailer lines until empty line (\r\n)
            loop {
                let tr_end = loop {
                    if let Some(pos) = find_crlf(raw, cursor) {
                        break pos;
                    }
                    if raw.len() - cursor > MAX_TRAILER_LINE_BYTES {
                        return Err(HttpReadError::BadRequest("chunk trailer line too long"));
                    }
                    let n = read_more_with_deadline(stream, raw, deadline, max_wire).await?;
                    if n == 0 {
                        return Err(HttpReadError::EofOrIo);
                    }
                };
                if tr_end - cursor > MAX_TRAILER_LINE_BYTES {
                    return Err(HttpReadError::BadRequest("chunk trailer line too long"));
                }
                if tr_end == cursor {
                    // Terminating CRLF reached
                    return Ok(decoded);
                }
                cursor = tr_end + 2;
            }
        }

        let new_decoded = header_end
            .checked_add(decoded.len())
            .and_then(|v| v.checked_add(chunk_size))
            .ok_or(HttpReadError::PayloadTooLarge)?;
        if new_decoded > max_bytes {
            return Err(HttpReadError::PayloadTooLarge);
        }

        let need_end = cursor
            .checked_add(chunk_size)
            .and_then(|v| v.checked_add(2))
            .ok_or(HttpReadError::PayloadTooLarge)?;
        while raw.len() < need_end {
            let n = read_more_with_deadline(stream, raw, deadline, max_wire).await?;
            if n == 0 {
                return Err(HttpReadError::EofOrIo);
            }
        }
        if &raw[cursor + chunk_size..cursor + chunk_size + 2] != b"\r\n" {
            return Err(HttpReadError::BadRequest(
                "missing CRLF after chunk payload",
            ));
        }
        decoded.extend_from_slice(&raw[cursor..cursor + chunk_size]);
        cursor = need_end;
    }
}

pub fn status_phrase(code: u16) -> &'static str {
    match code {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        408 => "Request Timeout",
        413 => "Payload Too Large",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        529 => "Overloaded",
        _ => "Error",
    }
}

pub async fn write_all_deadline<S: AsyncWrite + Unpin>(
    stream: &mut S,
    data: &[u8],
    timeout: Duration,
) -> std::io::Result<()> {
    match tokio::time::timeout(timeout, async {
        stream.write_all(data).await?;
        stream.flush().await
    })
    .await
    {
        Ok(res) => res,
        Err(_) => Err(std::io::Error::new(
            std::io::ErrorKind::TimedOut,
            "write deadline exceeded",
        )),
    }
}

pub async fn write_json_response<S: AsyncWrite + Unpin>(
    stream: &mut S,
    status: u16,
    body: &str,
) -> std::io::Result<()> {
    let phrase = status_phrase(status);
    let hdr = format!(
        "HTTP/1.1 {status} {phrase}\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let mut buf = Vec::with_capacity(hdr.len() + body.len());
    buf.extend_from_slice(hdr.as_bytes());
    buf.extend_from_slice(body.as_bytes());
    write_all_deadline(stream, &buf, WRITE_TIMEOUT).await
}

pub async fn write_text_response<S: AsyncWrite + Unpin>(
    stream: &mut S,
    status: u16,
    body: &str,
) -> std::io::Result<()> {
    let phrase = status_phrase(status);
    let hdr = format!(
        "HTTP/1.1 {status} {phrase}\r\nContent-Type: text/plain\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let mut buf = Vec::with_capacity(hdr.len() + body.len());
    buf.extend_from_slice(hdr.as_bytes());
    buf.extend_from_slice(body.as_bytes());
    write_all_deadline(stream, &buf, WRITE_TIMEOUT).await
}

/// `requested` is the preflight's `Access-Control-Request-Headers`. Browser SDKs add headers of their own
/// (`x-stainless-*`, `anthropic-dangerous-direct-browser-access`), so allow what is asked for: the value
/// comes from a parsed header and holds no line breaks.
pub async fn write_cors_preflight<S: AsyncWrite + Unpin>(
    stream: &mut S,
    requested: Option<&str>,
) -> std::io::Result<()> {
    let allowed = requested.map(str::trim).filter(|h| !h.is_empty()).unwrap_or(
        "Authorization, Content-Type, X-API-Key, anthropic-version, anthropic-beta",
    );
    let resp = format!(
        "HTTP/1.1 204 No Content\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Access-Control-Allow-Headers: {allowed}\r\n\
         Access-Control-Max-Age: 86400\r\n\
         Content-Length: 0\r\n\
         Connection: close\r\n\r\n"
    );
    write_all_deadline(stream, resp.as_bytes(), WRITE_TIMEOUT).await
}

pub async fn write_head_response<S: AsyncWrite + Unpin>(
    stream: &mut S,
    status: u16,
    content_type: &str,
    content_length: usize,
) -> std::io::Result<()> {
    let phrase = status_phrase(status);
    let hdr = format!(
        "HTTP/1.1 {status} {phrase}\r\nContent-Type: {content_type}\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: {content_length}\r\nConnection: close\r\n\r\n"
    );
    write_all_deadline(stream, hdr.as_bytes(), WRITE_TIMEOUT).await
}

pub async fn write_not_found<S: AsyncWrite + Unpin>(stream: &mut S) -> std::io::Result<()> {
    const RESP: &[u8] =
        b"HTTP/1.1 404 Not Found\r\nContent-Length: 9\r\nConnection: close\r\n\r\nNot Found";
    write_all_deadline(stream, RESP, WRITE_TIMEOUT).await
}

// A close during shutdown must not look like a complete event stream.
// HTTP/1.1 clients can check for a last chunk even if the handler disappears.
impl ParsedHttpRequest {
    pub async fn write_sse_headers<S: AsyncWrite + Unpin>(&self, stream: &mut S) -> std::io::Result<()> {
        let framing = if self.http11 { "Transfer-Encoding: chunked\r\n" } else { "" };
        let hdr = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n\
             X-Accel-Buffering: no\r\nAccess-Control-Allow-Origin: *\r\n{framing}Connection: close\r\n\r\n"
        );
        write_all_deadline(stream, hdr.as_bytes(), WRITE_TIMEOUT).await
    }

    pub async fn write_sse_frame<S: AsyncWrite + Unpin>(
        &self, stream: &mut S, frame: &[u8], last: bool,
    ) -> std::io::Result<()> {
        if !self.http11 {
            return write_all_deadline(stream, frame, WRITE_TIMEOUT).await;
        }
        let mut buf = Vec::with_capacity(frame.len() + 32);
        use std::io::Write;
        write!(&mut buf, "{:x}\r\n", frame.len())?;
        buf.extend_from_slice(frame);
        buf.extend_from_slice(if last { b"\r\n0\r\n\r\n" } else { b"\r\n" });
        write_all_deadline(stream, &buf, WRITE_TIMEOUT).await
    }
}

pub async fn write_simple_error<S: AsyncWrite + Unpin>(
    stream: &mut S,
    status: u16,
    msg: &str,
) -> std::io::Result<()> {
    let body = serde_json::json!({ "error": msg }).to_string();
    write_json_response(stream, status, &body).await
}

/// Answer a request that could not be read. The client may still be sending its body: closing now would
/// reset the connection and it would never see the answer, so read and drop the rest first.
pub async fn answer_read_error<S: AsyncRead + AsyncWrite + Unpin>(stream: &mut S, err: HttpReadError) {
    let (status, msg) = match err {
        HttpReadError::EofOrIo => return,
        HttpReadError::Timeout => {
            let _ = write_simple_error(stream, 408, "request read timeout").await;
            return;
        }
        HttpReadError::PayloadTooLarge => (413, "request payload too large"),
        HttpReadError::BadRequest(msg) => (400, msg),
    };
    if write_simple_error(stream, status, msg).await.is_err() || stream.shutdown().await.is_err() {
        return;
    }
    let mut rest = [0u8; 8192];
    let _ = tokio::time::timeout(READ_TIMEOUT, async {
        while matches!(stream.read(&mut rest).await, Ok(n) if n > 0) {}
    })
    .await;
}

pub type QueuedPeerCheck = Box<dyn FnOnce() -> bool + Send>;

/// Non-blocking EOF / RST check so long prefills cancel promptly when the peer disconnects.
pub trait PeerDisconnectCheck {
    fn is_peer_closed(&self) -> bool;
    fn queued_peer_check(&self) -> Option<QueuedPeerCheck> { None }
}

// The driver runs on another thread. Own the descriptor until dequeue so a
// reused descriptor number can never refer to a different request.
#[cfg(unix)]
fn queued_check(socket: &impl std::os::fd::AsFd) -> Option<QueuedPeerCheck> {
    use std::os::fd::AsRawFd;
    let fd = socket.as_fd().try_clone_to_owned().ok()?;
    Some(Box::new(move || raw_fd_peer_closed(fd.as_raw_fd())))
}

#[cfg(unix)]
fn raw_fd_peer_closed(fd: std::os::fd::RawFd) -> bool {
    let mut byte = 0u8;
    let rc = unsafe {
        libc::recv(
            fd,
            &mut byte as *mut u8 as *mut libc::c_void,
            1,
            libc::MSG_PEEK | libc::MSG_DONTWAIT,
        )
    };
    if rc == 0 {
        return true;
    }
    if rc < 0 {
        let err = std::io::Error::last_os_error();
        return err.kind() != std::io::ErrorKind::WouldBlock
            && err.kind() != std::io::ErrorKind::Interrupted;
    }
    false
}

impl PeerDisconnectCheck for TcpStream {
    #[cfg(unix)]
    fn queued_peer_check(&self) -> Option<QueuedPeerCheck> { queued_check(self) }

    fn is_peer_closed(&self) -> bool {
        #[cfg(unix)]
        {
            use std::os::fd::AsRawFd;
            raw_fd_peer_closed(self.as_raw_fd())
        }
        #[cfg(not(unix))]
        {
            false
        }
    }
}

#[cfg(unix)]
impl PeerDisconnectCheck for tokio::net::UnixStream {
    #[cfg(unix)]
    fn queued_peer_check(&self) -> Option<QueuedPeerCheck> { queued_check(self) }

    fn is_peer_closed(&self) -> bool {
        use std::os::fd::AsRawFd;
        raw_fd_peer_closed(self.as_raw_fd())
    }
}
