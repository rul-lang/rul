//! Rul v0.9 Exit Reference: Zero-Dependency Safe-Rust HTTP/1.1 + SQLite3 + SHA-256 Ledger Service
//!
//! Maintains `#![forbid(unsafe_code)]` with zero external crates by driving a persistent `python3`
//! child helper using Python's standard-library `sqlite3` + `hashlib` over length-prefixed binary
//! pipes. Implements the exact wire protocol shared with `perf/v0_9_exit/sqlite_service.rls`.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]
#![deny(clippy::expect_used)]
#![deny(clippy::panic)]
#![deny(clippy::todo)]
#![deny(clippy::unimplemented)]
#![deny(clippy::indexing_slicing)]

use std::convert::TryFrom;
use std::env;
use std::io::{self, ErrorKind, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::process::{self, Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

const MAX_HEADER_BYTES: usize = 8192;
const MAX_KEY_LEN: usize = 256;
const MAX_BODY_LEN: usize = 65_536;

const PY_SQLITE_HELPER: &str = r#"
import hashlib, sqlite3, struct, sys

db_path = sys.argv[1]
conn = sqlite3.connect(db_path, timeout=5.0, isolation_level=None)
cur = conn.cursor()
cur.execute(
    "CREATE TABLE IF NOT EXISTS ledger ("
    "k TEXT PRIMARY KEY, "
    "v BLOB NOT NULL, "
    "sha256_hex TEXT NOT NULL, "
    "byte_len INTEGER NOT NULL)"
)

inp = sys.stdin.buffer
out = sys.stdout.buffer

def read_exact(n):
    buf = bytearray()
    while len(buf) < n:
        chunk = inp.read(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)

while True:
    op = read_exact(1)
    if op is None or op == b'Q':
        break
    if op == b'P':
        hdr = read_exact(8)
        if hdr is None:
            break
        klen, vlen = struct.unpack('<II', hdr)
        k_raw = read_exact(klen)
        v = read_exact(vlen)
        if k_raw is None or v is None:
            break
        k = k_raw.decode('utf-8')
        digest = hashlib.sha256(v).hexdigest()
        try:
            cur.execute(
                "INSERT INTO ledger(k, v, sha256_hex, byte_len) VALUES(?, ?, ?, ?) "
                "ON CONFLICT(k) DO UPDATE SET v=excluded.v, sha256_hex=excluded.sha256_hex, byte_len=excluded.byte_len",
                (k, sqlite3.Binary(v), digest, vlen),
            )
            out.write(b'\x00' + digest.encode('ascii'))
        except sqlite3.Error:
            out.write(b'\x01')
        out.flush()
    elif op == b'G':
        hdr = read_exact(4)
        if hdr is None:
            break
        (klen,) = struct.unpack('<I', hdr)
        k_raw = read_exact(klen)
        if k_raw is None:
            break
        k = k_raw.decode('utf-8')
        try:
            row = cur.execute("SELECT v FROM ledger WHERE k = ?", (k,)).fetchone()
            if row is None:
                out.write(struct.pack('<BI', 0, 0))
            else:
                v = bytes(row[0])
                out.write(struct.pack('<BI', 1, len(v)))
                out.write(v)
        except sqlite3.Error:
            out.write(struct.pack('<BI', 2, 0))
        out.flush()
    elif op == b'D':
        hdr = read_exact(4)
        if hdr is None:
            break
        (klen,) = struct.unpack('<I', hdr)
        k_raw = read_exact(klen)
        if k_raw is None:
            break
        k = k_raw.decode('utf-8')
        try:
            cur.execute("DELETE FROM ledger WHERE k = ?", (k,))
            out.write(struct.pack('<B', 1 if cur.rowcount > 0 else 0))
        except sqlite3.Error:
            out.write(struct.pack('<B', 2))
        out.flush()
    elif op == b'S':
        try:
            row = cur.execute("SELECT COUNT(*), COALESCE(SUM(byte_len), 0) FROM ledger").fetchone()
            out.write(struct.pack('<Bqq', 0, int(row[0]), int(row[1])))
        except sqlite3.Error:
            out.write(struct.pack('<Bqq', 1, 0, 0))
        out.flush()

cur.close()
conn.close()
"#;

enum DbOutcome<T> {
    Ok(T),
    Busy,
}

struct PySqliteBackend {
    child: Child,
    stdin: ChildStdin,
    stdout: ChildStdout,
}

impl PySqliteBackend {
    fn open(db_path: &str) -> Result<Self, String> {
        let py = if cfg!(windows) { "python" } else { "python3" };
        let mut child = Command::new(py)
            .args(["-u", "-c", PY_SQLITE_HELPER, db_path])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| format!("spawn python3 sqlite helper: {e}"))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "missing helper stdin".to_owned())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "missing helper stdout".to_owned())?;
        Ok(Self {
            child,
            stdin,
            stdout,
        })
    }

    fn put(&mut self, key: &[u8], val: &[u8]) -> Result<DbOutcome<[u8; 64]>, String> {
        let klen = u32::try_from(key.len()).map_err(|e| format!("klen: {e}"))?;
        let vlen = u32::try_from(val.len()).map_err(|e| format!("vlen: {e}"))?;
        self.stdin
            .write_all(b"P")
            .and_then(|()| self.stdin.write_all(&klen.to_le_bytes()))
            .and_then(|()| self.stdin.write_all(&vlen.to_le_bytes()))
            .and_then(|()| self.stdin.write_all(key))
            .and_then(|()| self.stdin.write_all(val))
            .and_then(|()| self.stdin.flush())
            .map_err(|e| format!("put write: {e}"))?;
        let mut st = [0u8; 1];
        self.stdout
            .read_exact(&mut st)
            .map_err(|e| format!("put read status: {e}"))?;
        let [code] = st;
        if code != 0 {
            return Ok(DbOutcome::Busy);
        }
        let mut hex = [0u8; 64];
        self.stdout
            .read_exact(&mut hex)
            .map_err(|e| format!("put read: {e}"))?;
        Ok(DbOutcome::Ok(hex))
    }

    fn get(&mut self, key: &[u8]) -> Result<DbOutcome<Option<Vec<u8>>>, String> {
        let klen = u32::try_from(key.len()).map_err(|e| format!("klen: {e}"))?;
        self.stdin
            .write_all(b"G")
            .and_then(|()| self.stdin.write_all(&klen.to_le_bytes()))
            .and_then(|()| self.stdin.write_all(key))
            .and_then(|()| self.stdin.flush())
            .map_err(|e| format!("get write: {e}"))?;
        let mut hdr = [0u8; 5];
        self.stdout
            .read_exact(&mut hdr)
            .map_err(|e| format!("get read hdr: {e}"))?;
        let [tag, b0, b1, b2, b3] = hdr;
        if tag == 0 {
            return Ok(DbOutcome::Ok(None));
        }
        if tag != 1 {
            return Ok(DbOutcome::Busy);
        }
        let vlen = u32::from_le_bytes([b0, b1, b2, b3]) as usize;
        let mut val = vec![0u8; vlen];
        if vlen > 0 {
            self.stdout
                .read_exact(&mut val)
                .map_err(|e| format!("get read val: {e}"))?;
        }
        Ok(DbOutcome::Ok(Some(val)))
    }

    fn delete(&mut self, key: &[u8]) -> Result<DbOutcome<bool>, String> {
        let klen = u32::try_from(key.len()).map_err(|e| format!("klen: {e}"))?;
        self.stdin
            .write_all(b"D")
            .and_then(|()| self.stdin.write_all(&klen.to_le_bytes()))
            .and_then(|()| self.stdin.write_all(key))
            .and_then(|()| self.stdin.flush())
            .map_err(|e| format!("del write: {e}"))?;
        let mut b = [0u8; 1];
        self.stdout
            .read_exact(&mut b)
            .map_err(|e| format!("del read: {e}"))?;
        let [tag] = b;
        match tag {
            0 => Ok(DbOutcome::Ok(false)),
            1 => Ok(DbOutcome::Ok(true)),
            _ => Ok(DbOutcome::Busy),
        }
    }

    fn stats(&mut self) -> Result<DbOutcome<(i64, i64)>, String> {
        self.stdin
            .write_all(b"S")
            .and_then(|()| self.stdin.flush())
            .map_err(|e| format!("stats write: {e}"))?;
        let mut buf = [0u8; 17];
        self.stdout
            .read_exact(&mut buf)
            .map_err(|e| format!("stats read: {e}"))?;
        let [tag, r0, r1, r2, r3, r4, r5, r6, r7, b0, b1, b2, b3, b4, b5, b6, b7] = buf;
        if tag != 0 {
            return Ok(DbOutcome::Busy);
        }
        let rows = i64::from_le_bytes([r0, r1, r2, r3, r4, r5, r6, r7]);
        let bytes = i64::from_le_bytes([b0, b1, b2, b3, b4, b5, b6, b7]);
        Ok(DbOutcome::Ok((rows, bytes)))
    }

    fn close(mut self) {
        let _ = self.stdin.write_all(b"Q");
        let _ = self.stdin.flush();
        let _ = self.child.wait();
    }
}

struct ParsedReq {
    status: i64, // 0=NEED_MORE, 1=OK, 400, 404, 405, 413
    consumed: usize,
    method: i64, // 0=OTHER, 1=GET, 2=PUT, 3=DELETE, 4=POST
    route: i64,  // 0=UNKNOWN, 1=HEALTH, 2=KV, 3=SHUTDOWN, 4=STATS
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
    } else if p_bytes == b"/stats" {
        route = 4;
        route_err = if method == 1 { 0 } else { 405 };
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
        let raw_val = line.get(colon + 1..).unwrap_or(&[]);
        let val = trim_ows(raw_val);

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

fn format_response(status: u16, keep_alive: bool, body: &[u8]) -> Vec<u8> {
    let reason = match status {
        200 => "200 OK",
        400 => "400 Bad Request",
        404 => "404 Not Found",
        405 => "405 Method Not Allowed",
        413 => "413 Content Too Large",
        503 => "503 Service Unavailable",
        _ => "400 Bad Request",
    };
    let conn = if keep_alive { "keep-alive" } else { "close" };
    let mut out = format!(
        "HTTP/1.1 {reason}\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: {conn}\r\n\r\n",
        body.len()
    )
    .into_bytes();
    out.extend_from_slice(body);
    out
}

fn handle_connection(
    mut stream: TcpStream,
    db: &Arc<Mutex<PySqliteBackend>>,
    shutdown: &Arc<AtomicBool>,
) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_millis(200)));
    let mut rx: Vec<u8> = Vec::with_capacity(16_384);
    let mut tmp = [0u8; 8192];

    loop {
        if shutdown.load(Ordering::Acquire) {
            return;
        }
        let n = match stream.read(&mut tmp) {
            Ok(0) => return,
            Ok(n) => n,
            Err(e)
                if e.kind() == ErrorKind::Interrupted
                    || e.kind() == ErrorKind::WouldBlock
                    || e.kind() == ErrorKind::TimedOut =>
            {
                continue;
            }
            Err(_) => return,
        };
        if let Some(slice) = tmp.get(..n) {
            rx.extend_from_slice(slice);
        }

        let mut tx: Vec<u8> = Vec::new();
        let mut close_conn = false;
        let mut trigger_shutdown = false;

        loop {
            let parsed = parse_req(&rx);
            if parsed.status == 0 {
                break;
            }
            if parsed.status == 400 || parsed.status == 413 {
                let (code, msg): (u16, &[u8]) = if parsed.status == 413 {
                    (413, b"payload too large")
                } else {
                    (400, b"bad request")
                };
                tx.extend_from_slice(&format_response(code, false, msg));
                rx.clear();
                close_conn = true;
                break;
            }

            let ka = parsed.keep_alive;
            match parsed.status {
                404 => tx.extend_from_slice(&format_response(404, ka, b"not found")),
                405 => tx.extend_from_slice(&format_response(405, ka, b"method not allowed")),
                1 => match (parsed.route, parsed.method) {
                    (1, 1) => tx.extend_from_slice(&format_response(200, ka, b"ok")),
                    (3, 4) => {
                        tx.extend_from_slice(&format_response(200, false, b"shutting down"));
                        close_conn = true;
                        trigger_shutdown = true;
                    }
                    (4, 1) => {
                        let res = db
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .stats();
                        match res {
                            Ok(DbOutcome::Ok((rows, bytes))) => {
                                let body = format!("{rows} {bytes}\n");
                                tx.extend_from_slice(&format_response(200, ka, body.as_bytes()));
                            }
                            Ok(DbOutcome::Busy) => {
                                tx.extend_from_slice(&format_response(503, ka, b"db busy"));
                            }
                            Err(_) => {
                                tx.extend_from_slice(&format_response(503, false, b"db busy"));
                                close_conn = true;
                            }
                        }
                    }
                    (2, 1) => {
                        let key = rx
                            .get(parsed.key_off..parsed.key_off + parsed.key_len)
                            .unwrap_or(&[]);
                        let res = db
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .get(key);
                        match res {
                            Ok(DbOutcome::Ok(Some(val))) => {
                                tx.extend_from_slice(&format_response(200, ka, &val));
                            }
                            Ok(DbOutcome::Ok(None)) => {
                                tx.extend_from_slice(&format_response(404, ka, b"not found"));
                            }
                            Ok(DbOutcome::Busy) => {
                                tx.extend_from_slice(&format_response(503, ka, b"db busy"));
                            }
                            Err(_) => {
                                tx.extend_from_slice(&format_response(503, false, b"db busy"));
                                close_conn = true;
                            }
                        }
                    }
                    (2, 2) => {
                        let key = rx
                            .get(parsed.key_off..parsed.key_off + parsed.key_len)
                            .unwrap_or(&[]);
                        let body = rx
                            .get(parsed.body_off..parsed.body_off + parsed.body_len)
                            .unwrap_or(&[]);
                        let res = db
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .put(key, body);
                        match res {
                            Ok(DbOutcome::Ok(hex)) => {
                                let mut out_body = Vec::with_capacity(65);
                                out_body.extend_from_slice(&hex);
                                out_body.push(b'\n');
                                tx.extend_from_slice(&format_response(200, ka, &out_body));
                            }
                            Ok(DbOutcome::Busy) => {
                                tx.extend_from_slice(&format_response(503, ka, b"db busy"));
                            }
                            Err(_) => {
                                tx.extend_from_slice(&format_response(503, false, b"db busy"));
                                close_conn = true;
                            }
                        }
                    }
                    (2, 3) => {
                        let key = rx
                            .get(parsed.key_off..parsed.key_off + parsed.key_len)
                            .unwrap_or(&[]);
                        let res = db
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .delete(key);
                        match res {
                            Ok(DbOutcome::Ok(true)) => {
                                tx.extend_from_slice(&format_response(200, ka, b"deleted"));
                            }
                            Ok(DbOutcome::Ok(false)) => {
                                tx.extend_from_slice(&format_response(404, ka, b"not found"));
                            }
                            Ok(DbOutcome::Busy) => {
                                tx.extend_from_slice(&format_response(503, ka, b"db busy"));
                            }
                            Err(_) => {
                                tx.extend_from_slice(&format_response(503, false, b"db busy"));
                                close_conn = true;
                            }
                        }
                    }
                    _ => {
                        tx.extend_from_slice(&format_response(400, false, b"bad request"));
                        close_conn = true;
                    }
                },
                _ => {
                    tx.extend_from_slice(&format_response(400, false, b"bad request"));
                    close_conn = true;
                }
            }

            if parsed.consumed <= rx.len() {
                rx.drain(..parsed.consumed);
            } else {
                rx.clear();
            }
            if !ka || close_conn {
                close_conn = true;
                break;
            }
        }

        if !tx.is_empty() && stream.write_all(&tx).is_err() {
            if trigger_shutdown {
                shutdown.store(true, Ordering::Release);
            }
            return;
        }
        if trigger_shutdown || close_conn {
            let _ = stream.shutdown(Shutdown::Write);
            let _ = stream.set_nonblocking(true);
            while matches!(stream.read(&mut tmp), Ok(n) if n > 0) {}
            if trigger_shutdown {
                shutdown.store(true, Ordering::Release);
            }
            return;
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(db_path) = args.first() else {
        process::exit(1);
    };
    let port: u16 = args
        .get(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or_else(|| process::exit(1));

    let db = match PySqliteBackend::open(db_path) {
        Ok(b) => Arc::new(Mutex::new(b)),
        Err(_) => process::exit(2),
    };

    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let listener = match TcpListener::bind(addr) {
        Ok(l) => l,
        Err(_) => {
            if let Ok(b) = Arc::try_unwrap(db) {
                b.into_inner()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .close();
            }
            process::exit(5);
        }
    };
    let _ = listener.set_nonblocking(true);
    let bound_port = match listener.local_addr() {
        Ok(a) => a.port(),
        Err(_) => process::exit(6),
    };
    {
        let mut stdout = io::stdout().lock();
        let _ = writeln!(stdout, "READY {bound_port}");
        let _ = stdout.flush();
    }

    let shutdown = Arc::new(AtomicBool::new(false));
    let mut handles = Vec::new();
    while !shutdown.load(Ordering::Acquire) {
        match listener.accept() {
            Ok((stream, _)) => {
                let db_c = Arc::clone(&db);
                let sd_c = Arc::clone(&shutdown);
                handles.push(thread::spawn(move || {
                    handle_connection(stream, &db_c, &sd_c);
                }));
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(2));
            }
            Err(_) => break,
        }
    }
    for h in handles {
        let _ = h.join();
    }
    if let Ok(m) = Arc::try_unwrap(db) {
        m.into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .close();
    }
}
