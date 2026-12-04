//! Rul v0.8 Exit Reference: Zero-Dependency Safe-Rust HTTP/1.1 Key-Value Server
//!
//! Implements the exact canonical HTTP/1.1 wire specification shared with
//! `perf/v0_8_exit/http_kv_server.rls` and `stdlib/http.rls` for offline
//! triple-equivalence (`Tier 0 == ELF64 AOT == rustc -O`).

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]
#![deny(clippy::expect_used)]
#![deny(clippy::panic)]
#![deny(clippy::todo)]
#![deny(clippy::unimplemented)]
#![deny(clippy::indexing_slicing)]

use std::collections::HashMap;
use std::convert::TryFrom;
use std::env;
use std::io::{self, ErrorKind, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::process;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::thread;
use std::time::Duration;

const MAX_HEADER_BYTES: usize = 8192;
const MAX_KEY_LEN: usize = 256;
const MAX_BODY_LEN: usize = 65_536;

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

struct ShardedKv {
    shards: Vec<RwLock<HashMap<Vec<u8>, Vec<u8>>>>,
}

impl ShardedKv {
    fn new(worker_count: usize) -> Self {
        let mut shards = Vec::with_capacity(worker_count);
        for _ in 0..worker_count {
            shards.push(RwLock::new(HashMap::with_capacity(2048)));
        }
        Self { shards }
    }

    fn shard_idx(&self, key: &[u8]) -> usize {
        let w = self.shards.len().max(1) as u64;
        usize::try_from(fnv1a_64(key) % w).unwrap_or(0)
    }

    fn get(&self, key: &[u8]) -> Option<Vec<u8>> {
        let shard = self.shards.get(self.shard_idx(key))?;
        let guard = shard
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.get(key).cloned()
    }

    fn put(&self, key: &[u8], val: &[u8]) {
        if let Some(shard) = self.shards.get(self.shard_idx(key)) {
            let mut guard = shard
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.insert(key.to_vec(), val.to_vec());
        }
    }

    fn delete(&self, key: &[u8]) -> bool {
        if let Some(shard) = self.shards.get(self.shard_idx(key)) {
            let mut guard = shard
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.remove(key).is_some()
        } else {
            false
        }
    }
}

struct ParsedReq {
    status: i64, // 0=NEED_MORE, 1=OK, 400, 404, 405, 413
    consumed: usize,
    method: i64, // 0=OTHER, 1=GET, 2=PUT, 3=DELETE, 4=POST
    route: i64,  // 0=UNKNOWN, 1=HEALTH, 2=KV, 3=SHUTDOWN
    key_off: usize,
    key_len: usize,
    body_off: usize,
    body_len: usize,
    keep_alive: bool,
}

fn is_tchar(b: u8) -> bool {
    b.is_ascii_alphanumeric()
        || matches!(
            b,
            b'!' | b'#'
                | b'$'
                | b'%'
                | b'&'
                | b'\''
                | b'*'
                | b'+'
                | b'-'
                | b'.'
                | b'^'
                | b'_'
                | b'`'
                | b'|'
                | b'~'
        )
}

fn is_key_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b':' | b'~' | b'-')
}

fn trim_ows(mut s: &[u8]) -> &[u8] {
    while let Some(&first) = s.first() {
        if first == b' ' || first == b'\t' {
            s = s.get(1..).unwrap_or(&[]);
        } else {
            break;
        }
    }
    while let Some(&last) = s.last() {
        if last == b' ' || last == b'\t' {
            s = s.get(..s.len().saturating_sub(1)).unwrap_or(&[]);
        } else {
            break;
        }
    }
    s
}

fn err_req(code: i64) -> ParsedReq {
    ParsedReq {
        status: code,
        consumed: 0,
        method: 0,
        route: 0,
        key_off: 0,
        key_len: 0,
        body_off: 0,
        body_len: 0,
        keep_alive: false,
    }
}

fn parse_req(buf: &[u8]) -> ParsedReq {
    if buf.is_empty() {
        return err_req(0);
    }
    let scan_lim = buf.len().min(MAX_HEADER_BYTES);
    let mut header_end: Option<usize> = None;
    if scan_lim >= 4 {
        for i in 0..=(scan_lim - 4) {
            if buf.get(i..i + 4) == Some(b"\r\n\r\n") {
                header_end = Some(i + 4);
                break;
            }
        }
    }
    let Some(header_end) = header_end else {
        return if buf.len() >= MAX_HEADER_BYTES {
            err_req(400)
        } else {
            err_req(0)
        };
    };

    let mut line_end: Option<usize> = None;
    for i in 0..header_end.saturating_sub(1) {
        let Some(&b) = buf.get(i) else {
            return err_req(400);
        };
        if b == b'\n' {
            return err_req(400);
        }
        if b == b'\r' {
            if buf.get(i + 1) != Some(&b'\n') {
                return err_req(400);
            }
            line_end = Some(i);
            break;
        }
    }
    let Some(line_end) = line_end else {
        return err_req(400);
    };
    if line_end == 0 {
        return err_req(400);
    }

    let Some(req_line) = buf.get(0..line_end) else {
        return err_req(400);
    };
    let mut sp_positions = Vec::new();
    for (idx, &b) in req_line.iter().enumerate() {
        if b == b' ' {
            sp_positions.push(idx);
        }
    }
    if sp_positions.len() != 2 {
        return err_req(400);
    }
    let (Some(&sp1), Some(&sp2)) = (sp_positions.first(), sp_positions.get(1)) else {
        return err_req(400);
    };
    if sp1 == 0 || sp2 <= sp1 + 1 {
        return err_req(400);
    }
    let (Some(m_bytes), Some(p_bytes), Some(v_bytes)) = (
        req_line.get(0..sp1),
        req_line.get(sp1 + 1..sp2),
        req_line.get(sp2 + 1..line_end),
    ) else {
        return err_req(400);
    };

    let mut keep_alive = match v_bytes {
        b"HTTP/1.1" => true,
        b"HTTP/1.0" => false,
        _ => return err_req(400),
    };

    if !m_bytes.iter().all(|&b| is_tchar(b)) {
        return err_req(400);
    }
    let method = match m_bytes {
        b"GET" => 1,
        b"PUT" => 2,
        b"DELETE" => 3,
        b"POST" => 4,
        _ => 0,
    };

    if p_bytes.first() != Some(&b'/') || !p_bytes.iter().all(|&b| (33..=126).contains(&b)) {
        return err_req(400);
    }
    let mut route = 0i64;
    let mut route_err = 404i64;
    let mut key_off = 0usize;
    let mut key_len = 0usize;

    if p_bytes == b"/health" {
        route = 1;
        route_err = if method == 1 { 0 } else { 405 };
    } else if p_bytes == b"/shutdown" {
        route = 3;
        route_err = if method == 4 { 0 } else { 405 };
    } else if p_bytes.starts_with(b"/kv/") {
        route = 2;
        let k = p_bytes.get(4..).unwrap_or(&[]);
        if k.is_empty() || k.len() > MAX_KEY_LEN || !k.iter().all(|&b| is_key_char(b)) {
            return err_req(400);
        }
        key_off = sp1 + 1 + 4;
        key_len = k.len();
        route_err = if (1..=3).contains(&method) { 0 } else { 405 };
    }

    let hdrs_end = header_end - 2;
    let mut pos = line_end + 2;
    let mut seen_cl = false;
    let mut content_len: usize = 0;
    let mut cl_too_large = false;
    let mut conn_close = false;
    let mut conn_keep = false;

    while pos < hdrs_end {
        let mut hl_end: Option<usize> = None;
        for i in pos..hdrs_end {
            let Some(&b) = buf.get(i) else {
                return err_req(400);
            };
            if b == b'\n' {
                return err_req(400);
            }
            if b == b'\r' {
                if buf.get(i + 1) != Some(&b'\n') {
                    return err_req(400);
                }
                hl_end = Some(i);
                break;
            }
        }
        let Some(hl_end) = hl_end else {
            return err_req(400);
        };
        let Some(line) = buf.get(pos..hl_end) else {
            return err_req(400);
        };
        let Some(colon) = line.iter().position(|&b| b == b':') else {
            return err_req(400);
        };
        if colon == 0 {
            return err_req(400);
        }
        let Some(name) = line.get(0..colon) else {
            return err_req(400);
        };
        if !name.iter().all(|&b| is_tchar(b)) {
            return err_req(400);
        }
        let val = trim_ows(line.get(colon + 1..).unwrap_or(&[]));

        if name.eq_ignore_ascii_case(b"transfer-encoding") {
            return err_req(400);
        } else if name.eq_ignore_ascii_case(b"content-length") {
            if seen_cl || val.is_empty() {
                return err_req(400);
            }
            seen_cl = true;
            content_len = 0;
            for &b in val {
                if !b.is_ascii_digit() {
                    return err_req(400);
                }
                if content_len <= MAX_BODY_LEN {
                    content_len = content_len * 10 + usize::from(b - b'0');
                    if content_len > MAX_BODY_LEN {
                        cl_too_large = true;
                    }
                }
            }
        } else if name.eq_ignore_ascii_case(b"connection") {
            for part in val.split(|&b| b == b',') {
                let tok = trim_ows(part);
                if tok.eq_ignore_ascii_case(b"close") {
                    conn_close = true;
                } else if tok.eq_ignore_ascii_case(b"keep-alive") {
                    conn_keep = true;
                }
            }
        }
        pos = hl_end + 2;
    }

    if cl_too_large {
        return err_req(413);
    }
    let total_len = header_end + content_len;
    if buf.len() < total_len {
        return err_req(0);
    }

    if conn_close {
        keep_alive = false;
    } else if conn_keep {
        keep_alive = true;
    }
    if route == 3 && method == 4 {
        keep_alive = false;
    }

    let status = if route_err > 0 { route_err } else { 1 };
    ParsedReq {
        status,
        consumed: total_len,
        method,
        route,
        key_off,
        key_len,
        body_off: header_end,
        body_len: content_len,
        keep_alive,
    }
}

fn write_response(stream: &mut TcpStream, status: u16, keep_alive: bool, body: &[u8]) -> bool {
    let reason = match status {
        200 => "200 OK",
        400 => "400 Bad Request",
        404 => "404 Not Found",
        405 => "405 Method Not Allowed",
        413 => "413 Content Too Large",
        _ => "400 Bad Request",
    };
    let conn = if keep_alive { "keep-alive" } else { "close" };
    let hdr = format!(
        "HTTP/1.1 {reason}\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: {conn}\r\n\r\n",
        body.len()
    );
    let mut buf = Vec::with_capacity(hdr.len() + body.len());
    buf.extend_from_slice(hdr.as_bytes());
    buf.extend_from_slice(body);
    stream.write_all(&buf).is_ok()
}

fn handle_connection(
    mut stream: TcpStream,
    kv: &Arc<ShardedKv>,
    shutdown: &Arc<AtomicBool>,
    listen_addr: SocketAddr,
) {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_millis(50)));
    let mut rx: Vec<u8> = Vec::with_capacity(8192);
    let mut tmp = vec![0u8; 16_384];

    loop {
        if shutdown.load(Ordering::Acquire) {
            break;
        }
        match stream.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => {
                if let Some(chunk) = tmp.get(..n) {
                    rx.extend_from_slice(chunk);
                }
            }
            Err(e)
                if e.kind() == ErrorKind::WouldBlock
                    || e.kind() == ErrorKind::TimedOut
                    || e.kind() == ErrorKind::Interrupted =>
            {
                continue;
            }
            Err(_) => break,
        }

        let mut close_now = false;
        while !rx.is_empty() {
            let p = parse_req(&rx);
            if p.status == 0 {
                break;
            }
            let ok = match p.status {
                1 => match p.route {
                    1 => write_response(&mut stream, 200, p.keep_alive, b"ok"),
                    3 => {
                        let _ = write_response(&mut stream, 200, false, b"shutting down");
                        let _ = stream.shutdown(Shutdown::Both);
                        shutdown.store(true, Ordering::Release);
                        let _ = TcpStream::connect(listen_addr);
                        return;
                    }
                    2 => {
                        let key = rx.get(p.key_off..p.key_off + p.key_len).unwrap_or(&[]);
                        match p.method {
                            1 => match kv.get(key) {
                                Some(val) => write_response(&mut stream, 200, p.keep_alive, &val),
                                None => write_response(&mut stream, 404, p.keep_alive, b"not found"),
                            },
                            2 => {
                                let body =
                                    rx.get(p.body_off..p.body_off + p.body_len).unwrap_or(&[]);
                                kv.put(key, body);
                                write_response(&mut stream, 200, p.keep_alive, b"ok")
                            }
                            3 => {
                                if kv.delete(key) {
                                    write_response(&mut stream, 200, p.keep_alive, b"deleted")
                                } else {
                                    write_response(&mut stream, 404, p.keep_alive, b"not found")
                                }
                            }
                            _ => write_response(&mut stream, 405, p.keep_alive, b"method not allowed"),
                        }
                    }
                    _ => write_response(&mut stream, 404, p.keep_alive, b"not found"),
                },
                400 => {
                    let _ = write_response(&mut stream, 400, false, b"bad request");
                    close_now = true;
                    false
                }
                404 => write_response(&mut stream, 404, p.keep_alive, b"not found"),
                405 => write_response(&mut stream, 405, p.keep_alive, b"method not allowed"),
                413 => {
                    let _ = write_response(&mut stream, 413, false, b"payload too large");
                    close_now = true;
                    false
                }
                _ => {
                    let _ = write_response(&mut stream, 400, false, b"bad request");
                    close_now = true;
                    false
                }
            };

            if !ok || close_now || !p.keep_alive || p.consumed == 0 {
                close_now = true;
                break;
            }
            rx.drain(..p.consumed);
        }

        if close_now {
            break;
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let port: u16 = match args.get(1) {
        Some(s) => match s.parse::<u16>() {
            Ok(p) => p,
            Err(_) => process::exit(1),
        },
        None => 0,
    };
    let workers: usize = match args.get(2) {
        Some(s) => match s.parse::<usize>() {
            Ok(w) if (1..=8).contains(&w) => w,
            _ => process::exit(1),
        },
        None => 1,
    };

    let listener = match TcpListener::bind(("127.0.0.1", port)) {
        Ok(l) => l,
        Err(_) => process::exit(1),
    };
    let local_addr = match listener.local_addr() {
        Ok(a) => a,
        Err(_) => process::exit(1),
    };

    let kv = Arc::new(ShardedKv::new(workers));
    let shutdown = Arc::new(AtomicBool::new(false));
    let mut handles: Vec<thread::JoinHandle<()>> = Vec::new();

    // Signal readiness after listener is bound and listening.
    let mut stdout = io::stdout();
    let _ = writeln!(stdout, "READY {}", local_addr.port());
    let _ = stdout.flush();

    for incoming in listener.incoming() {
        if shutdown.load(Ordering::Acquire) {
            break;
        }
        match incoming {
            Ok(stream) => {
                if shutdown.load(Ordering::Acquire) {
                    break;
                }
                let kv_c = Arc::clone(&kv);
                let sd_c = Arc::clone(&shutdown);
                let h = thread::spawn(move || {
                    handle_connection(stream, &kv_c, &sd_c, local_addr);
                });
                handles.push(h);
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }

    drop(listener);
    for h in handles {
        let _ = h.join();
    }
    process::exit(0);
}
