//! Milestone 5d (`v0.9`) Exit Program, Linearity Scaling & Specification Verification Suite.
//!
//! - AC-1 (`test_v09_sqlite_http_service_tier0_vs_aot_vs_rust`): Links `stdlib/{io,http,sqlite}.rul`
//!   with `perf/v0_9_exit/sqlite_service.rul` under least-privilege `CapabilityMask = 0x548`
//!   (`CAP_FFI | CAP_STDIO | CAP_NET | CAP_DIVERGE`, zero `CAP_FS_READ`/`CAP_FS_WRITE`/`CAP_CLOCK`)
//!   and verifies byte-for-byte wire equivalence across `Tier 0 == ELF64 AOT == safe-Rust reference`
//!   including CRUD, overwrites, 0B/binary/64KiB values, SQL-injection-shaped payloads, pipelining,
//!   error codes (`400`/`404`/`405`/`413`), clean `POST /shutdown`, and DB persistence across restart.
//! - AC-3 (`test_v09_linear_verify_link_codegen`, `#[ignore]`): Release $O(N)$ scaling gate on
//!   `stress_60k` vs `stress_6k` (`<= 15.0x` verify/link/codegen, `<= 50.0 ns/node` AOT codegen) plus
//!   `sqlite_service` (`<= 64 KiB` dynamic `ELF64`, `< 1.0 ms` AOT codegen).
//! - AC-4 (`test_v09_spec_opcode_catalog_consistency`): Verifies `docs/rul_spec_v0.md` covers all
//!   105 opcodes (`0x01..=0x92`), 13 `ProofRuleKind`s, `Section 5c` (`RLFF` v1), `CAP_FFI = 0x400`,
//!   structured `RUL-E*` JSON repair diagnostics, `stdlib/sqlite.rul`, `sqlite_service`, and `Rul-50`
//!   without removing any `v0.4`–`v0.8` normative sections.

use std::fmt::Write as _;
use std::fs;
use std::io::{BufRead as _, BufReader, Read as _, Write as _};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use crate::aot::{compile_rl_to_executable, compile_to_elf64_bytes};
use crate::bytecode::{
    Opcode, ProofRuleKind, RulProgram, CAP_CLOCK, CAP_DIVERGE, CAP_FFI, CAP_FS_READ, CAP_FS_WRITE,
    CAP_NET, CAP_STDIO, CAP_TASK,
};
use crate::engine::{execute_tier0_with_io, Tier0IoEnv};
use crate::linker::{link_modules, LinkOptions};
use crate::transpiler::assemble_rul;
use crate::verifier::{verify_module, verify_program};

const V09_SQLITE_SVC_CAP: u64 = CAP_FFI | CAP_STDIO | CAP_NET | CAP_DIVERGE; // 0x548

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Result<Self, String> {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("rul_v09_exit_{tag}_{}_{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).map_err(|e| format!("create tmp dir {}: {e}", dir.display()))?;
        Ok(Self(dir))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn load_and_verify_module(rel_path: &str) -> Result<RulProgram, String> {
    let full = repo_root().join(rel_path);
    let src = fs::read_to_string(&full).map_err(|e| format!("read {}: {e}", full.display()))?;
    let prog = assemble_rul(&src).map_err(|e| format!("assemble {}: {e}", full.display()))?;
    verify_module(&prog).map_err(|e| format!("verify_module {}: {e}", full.display()))?;
    Ok(prog)
}

fn link_sqlite_service() -> Result<RulProgram, String> {
    let m_io = load_and_verify_module("stdlib/io.rul")?;
    let m_http = load_and_verify_module("stdlib/http.rul")?;
    let m_sqlite = load_and_verify_module("stdlib/sqlite.rul")?;
    let m_svc = load_and_verify_module("perf/v0_9_exit/sqlite_service.rul")?;

    assert_eq!(
        m_sqlite.capability_mask,
        CAP_FFI | CAP_DIVERGE,
        "stdlib/sqlite.rul must declare cap FFI|DIVERGE (0x408)"
    );
    assert_eq!(
        m_svc.capability_mask, V09_SQLITE_SVC_CAP,
        "sqlite_service.rul must declare cap 0x548"
    );

    let rep = link_modules(
        &[m_io, m_http, m_sqlite, m_svc],
        &LinkOptions {
            entry_export: Some("sqlite_svc::main".to_owned()),
            capability_mask: Some(V09_SQLITE_SVC_CAP),
        },
    )
    .map_err(|e| format!("link sqlite_service: {e}"))?;
    verify_program(&rep.program).map_err(|e| format!("verify linked sqlite_service: {e}"))?;
    assert_eq!(rep.program.capability_mask, V09_SQLITE_SVC_CAP);
    assert_eq!(
        rep.program.capability_mask & (CAP_FS_READ | CAP_FS_WRITE | CAP_CLOCK | CAP_TASK),
        0,
        "sqlite_service must hold zero CAP_FS_READ, CAP_FS_WRITE, CAP_CLOCK, and CAP_TASK"
    );
    Ok(rep.program)
}

fn find_free_loopback_port() -> Result<u16, String> {
    let l = TcpListener::bind(("127.0.0.1", 0)).map_err(|e| format!("bind free port: {e}"))?;
    let p = l
        .local_addr()
        .map_err(|e| format!("local_addr: {e}"))?
        .port();
    drop(l);
    Ok(p)
}

struct SpawnedServer {
    child: Option<Child>,
    port: u16,
}

impl SpawnedServer {
    fn take_child(&mut self) -> Option<Child> {
        self.child.take()
    }

    fn pid(&self) -> Result<u32, String> {
        self.child
            .as_ref()
            .map(Child::id)
            .ok_or_else(|| "spawned server child already consumed".to_owned())
    }
}

impl Drop for SpawnedServer {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn spawn_sqlite_server(exe: &Path, db_path: &Path, port_arg: u16) -> Result<SpawnedServer, String> {
    let mut attempt = 0u32;
    let mut child = loop {
        match Command::new(exe)
            .arg(db_path)
            .arg(port_arg.to_string())
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        {
            Ok(c) => break c,
            Err(e) if e.raw_os_error() == Some(26) && attempt < 200 => {
                attempt += 1;
                thread::sleep(Duration::from_micros(250));
            }
            Err(e) => return Err(format!("spawn {}: {e}", exe.display())),
        }
    };

    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| format!("missing stdout on {}", exe.display()))?;
    let (tx, rx) = std::sync::mpsc::channel::<Result<String, String>>();
    thread::spawn(move || {
        let mut reader = BufReader::new(stdout);
        let mut line = String::new();
        let res = reader
            .read_line(&mut line)
            .map_err(|e| format!("read READY line: {e}"))
            .map(|_| line);
        let _ = tx.send(res);
    });

    let line = match rx.recv_timeout(Duration::from_secs(10)) {
        Ok(Ok(l)) => l,
        Ok(Err(e)) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!("{} failed reading READY: {e}", exe.display()));
        }
        Err(_) => {
            let _ = child.kill();
            let out = child.wait_with_output();
            let stderr = out
                .map(|o| String::from_utf8_lossy(&o.stderr).into_owned())
                .unwrap_or_default();
            return Err(format!(
                "{} timed out waiting for READY; stderr={stderr}",
                exe.display()
            ));
        }
    };

    let trimmed = line.trim_end_matches('\n').trim_end_matches('\r');
    let port_str = trimmed.strip_prefix("READY ").ok_or_else(|| {
        let _ = child.kill();
        let _ = child.wait();
        format!("{} unexpected READY line: {:?}", exe.display(), line)
    })?;
    let port: u16 = port_str.parse().map_err(|e| {
        let _ = child.kill();
        let _ = child.wait();
        format!("{} invalid READY port {:?}: {e}", exe.display(), port_str)
    })?;
    if port == 0 {
        let _ = child.kill();
        let _ = child.wait();
        return Err(format!("{} reported port 0", exe.display()));
    }
    Ok(SpawnedServer {
        child: Some(child),
        port,
    })
}

fn wait_server_clean_exit(mut srv: SpawnedServer, label: &str) -> Result<(), String> {
    let mut child = srv
        .take_child()
        .ok_or_else(|| format!("{label} child process already consumed"))?;
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                if status.code() == Some(0) {
                    return Ok(());
                }
                let mut stderr_buf = Vec::new();
                if let Some(mut se) = child.stderr.take() {
                    let _ = se.read_to_end(&mut stderr_buf);
                }
                return Err(format!(
                    "{label} exited with {:?}, stderr={}",
                    status,
                    String::from_utf8_lossy(&stderr_buf)
                ));
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!("{label} did not exit within 10s"));
                }
                thread::sleep(Duration::from_millis(5));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("{label} try_wait failed: {e}"));
            }
        }
    }
}

fn wait_tcp_ready(port: u16, timeout: Duration) -> Result<(), String> {
    let deadline = Instant::now() + timeout;
    loop {
        if let Ok(mut s) = TcpStream::connect(("127.0.0.1", port)) {
            let _ = s.set_nodelay(true);
            let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
            let _ = s
                .write_all(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
            let mut buf = Vec::new();
            let _ = s.read_to_end(&mut buf);
            if buf.starts_with(b"HTTP/1.1 200 OK\r\n") {
                return Ok(());
            }
        }
        if Instant::now() >= deadline {
            return Err(format!(
                "timed out waiting for server readiness on 127.0.0.1:{port}"
            ));
        }
        thread::sleep(Duration::from_millis(10));
    }
}

fn connect_http(port: u16) -> Result<TcpStream, String> {
    let stream = TcpStream::connect(("127.0.0.1", port))
        .map_err(|e| format!("connect 127.0.0.1:{port}: {e}"))?;
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(60)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(60)));
    Ok(stream)
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn read_retry_eintr(stream: &mut TcpStream, buf: &mut [u8]) -> std::io::Result<usize> {
    loop {
        match stream.read(buf) {
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            other => return other,
        }
    }
}

fn read_http_response(
    stream: &mut TcpStream,
    stash: &mut Vec<u8>,
    ctx: &str,
) -> Result<Vec<u8>, String> {
    let mut tmp = [0u8; 8192];
    let header_end = loop {
        if let Some(pos) = find_subslice(stash, b"\r\n\r\n") {
            break pos + 4;
        }
        let n = read_retry_eintr(stream, &mut tmp).map_err(|e| format!("{ctx}: read hdr: {e}"))?;
        if n == 0 {
            return Err(format!(
                "{ctx}: unexpected EOF reading headers (buffered={} B)",
                stash.len()
            ));
        }
        if let Some(s) = tmp.get(..n) {
            stash.extend_from_slice(s);
        }
    };
    let mut content_len = 0usize;
    let hdr_str = String::from_utf8_lossy(stash.get(..header_end).unwrap_or(&[]));
    for line in hdr_str.split("\r\n").skip(1) {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_len = v
                    .trim()
                    .parse::<usize>()
                    .map_err(|e| format!("{ctx}: parse content-length: {e}"))?;
            }
        }
    }
    let total = header_end + content_len;
    while stash.len() < total {
        let n = read_retry_eintr(stream, &mut tmp).map_err(|e| format!("{ctx}: read body: {e}"))?;
        if n == 0 {
            return Err(format!(
                "{ctx}: unexpected EOF reading body (have {}, want {total})",
                stash.len()
            ));
        }
        if let Some(s) = tmp.get(..n) {
            stash.extend_from_slice(s);
        }
    }
    let resp = stash.get(..total).unwrap_or(&[]).to_vec();
    stash.drain(..total);
    Ok(resp)
}

fn build_http_req(method: &str, path: &str, body: &[u8], keep_alive: bool) -> Vec<u8> {
    let conn = if keep_alive { "keep-alive" } else { "close" };
    let mut req = if body.is_empty() && method != "PUT" {
        format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: {conn}\r\n\r\n")
            .into_bytes()
    } else {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\nConnection: {conn}\r\n\r\n",
            body.len()
        )
        .into_bytes()
    };
    req.extend_from_slice(body);
    req
}

fn send_one(
    stream: &mut TcpStream,
    stash: &mut Vec<u8>,
    req: &[u8],
    phase: &str,
    idx: usize,
) -> Result<Vec<u8>, String> {
    let ctx = format!("{phase} resp #{idx}");
    stream
        .write_all(req)
        .map_err(|e| format!("{ctx}: write req: {e}"))?;
    read_http_response(stream, stash, &ctx)
}

fn push_one(
    transcript: &mut Vec<Vec<u8>>,
    stream: &mut TcpStream,
    stash: &mut Vec<u8>,
    req: &[u8],
    phase: &str,
) -> Result<(), String> {
    let idx = transcript.len();
    transcript.push(send_one(stream, stash, req, phase, idx)?);
    Ok(())
}

/// Phase 1 workload on a fresh database: CRUD, overwrites, 0B, binary 0x00/\r\n, 64KiB,
/// SQL-injection-shaped payload, pipelined batch, error codes (400/404/405/413), and shutdown.
fn run_phase1_workload(port: u16) -> Result<Vec<Vec<u8>>, String> {
    const P: &str = "Phase1";
    let mut transcript = Vec::new();
    let mut s = connect_http(port)?;
    let mut stash = Vec::new();

    // 1. Health + empty stats + missing GET/DELETE
    push_one(
        &mut transcript,
        &mut s,
        &mut stash,
        &build_http_req("GET", "/health", b"", true),
        P,
    )?;
    push_one(
        &mut transcript,
        &mut s,
        &mut stash,
        &build_http_req("GET", "/stats", b"", true),
        P,
    )?;
    push_one(
        &mut transcript,
        &mut s,
        &mut stash,
        &build_http_req("GET", "/kv/missing", b"", true),
        P,
    )?;
    push_one(
        &mut transcript,
        &mut s,
        &mut stash,
        &build_http_req("DELETE", "/kv/missing", b"", true),
        P,
    )?;

    // 2. PUT + GET + overwrite + GET
    push_one(
        &mut transcript,
        &mut s,
        &mut stash,
        &build_http_req("PUT", "/kv/alpha", b"hello-sqlite-v09", true),
        P,
    )?;
    push_one(
        &mut transcript,
        &mut s,
        &mut stash,
        &build_http_req("GET", "/kv/alpha", b"", true),
        P,
    )?;
    push_one(
        &mut transcript,
        &mut s,
        &mut stash,
        &build_http_req("PUT", "/kv/alpha", b"updated-value-123", true),
        P,
    )?;
    push_one(
        &mut transcript,
        &mut s,
        &mut stash,
        &build_http_req("GET", "/kv/alpha", b"", true),
        P,
    )?;

    // 3. 0-byte value + binary 0x00/\r\n/0xFF value
    push_one(
        &mut transcript,
        &mut s,
        &mut stash,
        &build_http_req("PUT", "/kv/empty", b"", true),
        P,
    )?;
    push_one(
        &mut transcript,
        &mut s,
        &mut stash,
        &build_http_req("GET", "/kv/empty", b"", true),
        P,
    )?;
    let bin_val = b"\x00\x01\r\n\r\n\x00\xffbinary-blob\x00end";
    push_one(
        &mut transcript,
        &mut s,
        &mut stash,
        &build_http_req("PUT", "/kv/bin_blob", bin_val, true),
        P,
    )?;
    push_one(
        &mut transcript,
        &mut s,
        &mut stash,
        &build_http_req("GET", "/kv/bin_blob", b"", true),
        P,
    )?;

    // 4. 64 KiB (65,536 B) payload
    let big64k: Vec<u8> = (0..65_536usize)
        .map(|i| u8::try_from((i.wrapping_mul(37).wrapping_add(11)) & 0xFF).unwrap_or(0))
        .collect();
    push_one(
        &mut transcript,
        &mut s,
        &mut stash,
        &build_http_req("PUT", "/kv/big64k", &big64k, true),
        P,
    )?;
    push_one(
        &mut transcript,
        &mut s,
        &mut stash,
        &build_http_req("GET", "/kv/big64k", b"", true),
        P,
    )?;

    // 5. SQL-injection-shaped payload
    let sqli = b"' OR 1=1; DROP TABLE ledger; --";
    push_one(
        &mut transcript,
        &mut s,
        &mut stash,
        &build_http_req("PUT", "/kv/sqli_test", sqli, true),
        P,
    )?;
    push_one(
        &mut transcript,
        &mut s,
        &mut stash,
        &build_http_req("GET", "/kv/sqli_test", b"", true),
        P,
    )?;
    push_one(
        &mut transcript,
        &mut s,
        &mut stash,
        &build_http_req("GET", "/stats", b"", true),
        P,
    )?;

    // 6. Pipelined batch in a single write: PUT + GET + STATS + DELETE + GET(404) + STATS
    let mut pipe = Vec::new();
    pipe.extend_from_slice(&build_http_req("PUT", "/kv/pipe1", b"pipelined-body", true));
    pipe.extend_from_slice(&build_http_req("GET", "/kv/pipe1", b"", true));
    pipe.extend_from_slice(&build_http_req("GET", "/stats", b"", true));
    pipe.extend_from_slice(&build_http_req("DELETE", "/kv/pipe1", b"", true));
    pipe.extend_from_slice(&build_http_req("GET", "/kv/pipe1", b"", true));
    pipe.extend_from_slice(&build_http_req("GET", "/stats", b"", true));
    s.write_all(&pipe)
        .map_err(|e| format!("{P}: write pipe: {e}"))?;
    for _ in 0..6 {
        let idx = transcript.len();
        transcript.push(read_http_response(
            &mut s,
            &mut stash,
            &format!("{P} resp #{idx}"),
        )?);
    }

    // 6b. High-water pipelined 64 KiB batch in ONE write: 4x GET /kv/big64k + GET /stats
    // (4 * 65,628 B = 262,512 B > 192,144 B TX high-water mark and > 262,144 B TX buffer)
    let mut big_pipe = Vec::new();
    for _ in 0..4 {
        big_pipe.extend_from_slice(&build_http_req("GET", "/kv/big64k", b"", true));
    }
    big_pipe.extend_from_slice(&build_http_req("GET", "/stats", b"", true));
    s.write_all(&big_pipe)
        .map_err(|e| format!("{P}: write big_pipe: {e}"))?;
    for _ in 0..5 {
        let idx = transcript.len();
        transcript.push(read_http_response(
            &mut s,
            &mut stash,
            &format!("{P} resp #{idx}"),
        )?);
    }

    // 7. Error statuses: 404 unknown route, 405 wrong methods on keep-alive conn
    push_one(
        &mut transcript,
        &mut s,
        &mut stash,
        &build_http_req("GET", "/unknown", b"", true),
        P,
    )?;
    push_one(
        &mut transcript,
        &mut s,
        &mut stash,
        &build_http_req("POST", "/health", b"", true),
        P,
    )?;
    push_one(
        &mut transcript,
        &mut s,
        &mut stash,
        &build_http_req("POST", "/stats", b"", true),
        P,
    )?;
    push_one(
        &mut transcript,
        &mut s,
        &mut stash,
        &build_http_req("GET", "/shutdown", b"", true),
        P,
    )?;
    push_one(
        &mut transcript,
        &mut s,
        &mut stash,
        &build_http_req("POST", "/kv/alpha", b"", true),
        P,
    )?;

    // 8. Fatal error statuses (400 & 413, including SQL-injection-shaped key) on fresh connections
    {
        let mut s400 = connect_http(port)?;
        let mut st400 = Vec::new();
        push_one(
            &mut transcript,
            &mut s400,
            &mut st400,
            b"GET /kv/bad$key HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
            P,
        )?;
    }
    {
        let mut s_sqli_key = connect_http(port)?;
        let mut st_sqli_key = Vec::new();
        push_one(
            &mut transcript,
            &mut s_sqli_key,
            &mut st_sqli_key,
            b"GET /kv/a'OR1=1;-- HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
            P,
        )?;
    }
    {
        let mut s413 = connect_http(port)?;
        let mut st413 = Vec::new();
        push_one(
            &mut transcript,
            &mut s413,
            &mut st413,
            b"PUT /kv/huge HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 65537\r\n\r\n",
            P,
        )?;
    }

    // 8b. Pipelined half-close (`SHUT_WR`) + truncated trailing request on fresh connection
    {
        let mut sh = connect_http(port)?;
        let mut sth = Vec::new();
        let mut half = Vec::new();
        for _ in 0..4 {
            half.extend_from_slice(&build_http_req("GET", "/kv/big64k", b"", true));
        }
        half.extend_from_slice(&build_http_req("GET", "/stats", b"", true));
        half.extend_from_slice(b"GET /truncated-no-crlf");
        sh.write_all(&half)
            .map_err(|e| format!("{P}: write half-close burst: {e}"))?;
        let _ = sh.shutdown(Shutdown::Write);
        for _ in 0..5 {
            let idx = transcript.len();
            transcript.push(read_http_response(
                &mut sh,
                &mut sth,
                &format!("{P}-HalfClose resp #{idx}"),
            )?);
        }
        let mut trailing = Vec::new();
        let _ = sh.read_to_end(&mut trailing);
        assert!(
            sth.is_empty() && trailing.is_empty(),
            "{P}-HalfClose: expected clean EOF after 5 responses, got {}+{} trailing bytes",
            sth.len(),
            trailing.len()
        );
    }

    // 9. Clean shutdown
    push_one(
        &mut transcript,
        &mut s,
        &mut stash,
        &build_http_req("POST", "/shutdown", b"", false),
        P,
    )?;
    Ok(transcript)
}

/// Phase 2 workload after restarting the server on the SAME `<db_path>` to prove persistence.
fn run_phase2_persistence_workload(port: u16) -> Result<Vec<Vec<u8>>, String> {
    const P: &str = "Phase2";
    let mut transcript = Vec::new();
    let mut s = connect_http(port)?;
    let mut stash = Vec::new();

    push_one(
        &mut transcript,
        &mut s,
        &mut stash,
        &build_http_req("GET", "/stats", b"", true),
        P,
    )?;
    push_one(
        &mut transcript,
        &mut s,
        &mut stash,
        &build_http_req("GET", "/kv/alpha", b"", true),
        P,
    )?;
    push_one(
        &mut transcript,
        &mut s,
        &mut stash,
        &build_http_req("GET", "/kv/empty", b"", true),
        P,
    )?;
    push_one(
        &mut transcript,
        &mut s,
        &mut stash,
        &build_http_req("GET", "/kv/bin_blob", b"", true),
        P,
    )?;
    push_one(
        &mut transcript,
        &mut s,
        &mut stash,
        &build_http_req("GET", "/kv/big64k", b"", true),
        P,
    )?;
    push_one(
        &mut transcript,
        &mut s,
        &mut stash,
        &build_http_req("GET", "/kv/sqli_test", b"", true),
        P,
    )?;
    push_one(
        &mut transcript,
        &mut s,
        &mut stash,
        &build_http_req("GET", "/kv/pipe1", b"", true),
        P,
    )?;
    push_one(
        &mut transcript,
        &mut s,
        &mut stash,
        &build_http_req("DELETE", "/kv/big64k", b"", true),
        P,
    )?;
    push_one(
        &mut transcript,
        &mut s,
        &mut stash,
        &build_http_req("GET", "/stats", b"", true),
        P,
    )?;
    push_one(
        &mut transcript,
        &mut s,
        &mut stash,
        &build_http_req("POST", "/shutdown", b"", false),
        P,
    )?;
    Ok(transcript)
}

/// Phase 3 backpressure pipeline workload: PUT a 65,536 B value, then send 64x GET + GET /stats
/// (~4.2 MiB of responses, exceeding Linux loopback TCP socket buffers to exercise EAGAIN +
/// EPOLLOUT TX drain + RX resume) in ONE write followed by half-close (`SHUT_WR`).
fn run_phase3_backpressure_pipeline_workload(port: u16) -> Result<Vec<Vec<u8>>, String> {
    const P: &str = "Phase3-BP";
    let mut transcript = Vec::new();
    let big64k: Vec<u8> = (0..65_536usize)
        .map(|i| u8::try_from((i.wrapping_mul(53).wrapping_add(7)) & 0xFF).unwrap_or(0))
        .collect();

    {
        let mut s = connect_http(port)?;
        let mut stash = Vec::new();
        push_one(
            &mut transcript,
            &mut s,
            &mut stash,
            &build_http_req("PUT", "/kv/bp64k", &big64k, true),
            P,
        )?;

        let mut burst = Vec::new();
        for _ in 0..64 {
            burst.extend_from_slice(&build_http_req("GET", "/kv/bp64k", b"", true));
        }
        burst.extend_from_slice(&build_http_req("GET", "/stats", b"", true));
        s.write_all(&burst)
            .map_err(|e| format!("{P}: write bp burst: {e}"))?;
        let _ = s.shutdown(Shutdown::Write);

        for idx in 0..65 {
            transcript.push(read_http_response(
                &mut s,
                &mut stash,
                &format!("{P} resp #{idx}"),
            )?);
        }
        let mut trailing = Vec::new();
        let _ = s.read_to_end(&mut trailing);
        assert!(
            stash.is_empty() && trailing.is_empty(),
            "{P}: expected clean EOF after 65 responses, got {}+{} trailing bytes",
            stash.len(),
            trailing.len()
        );
    }

    {
        let mut s_sd = connect_http(port)?;
        let mut st_sd = Vec::new();
        push_one(
            &mut transcript,
            &mut s_sd,
            &mut st_sd,
            &build_http_req("POST", "/shutdown", b"", false),
            P,
        )?;
    }
    Ok(transcript)
}

fn run_tier0_session(
    prog: &RulProgram,
    db_path: &Path,
    workload: fn(u16) -> Result<Vec<Vec<u8>>, String>,
    label: &str,
) -> Result<Vec<Vec<u8>>, String> {
    let port = find_free_loopback_port()?;
    let prog_clone = prog.clone();
    let db_str = db_path.to_string_lossy().into_owned();
    let port_str = port.to_string();

    let handle = thread::spawn(move || -> Result<(i32, Vec<u8>), String> {
        let args = [db_str.into_bytes(), port_str.into_bytes()];
        let out = execute_tier0_with_io(
            &prog_clone,
            &[],
            &Tier0IoEnv {
                args: &args,
                stdin: &[],
                cwd: None,
            },
        )
        .map_err(|e| format!("Tier 0 exec failed: {e}"))?;
        Ok((out.exit_code, out.stdout))
    });

    wait_tcp_ready(port, Duration::from_secs(10))?;
    let transcript = workload(port)?;
    let (exit_code, stdout) = handle
        .join()
        .map_err(|_e| format!("{label}: Tier 0 thread panicked"))??;
    assert_eq!(exit_code, 0, "{label}: Tier 0 exit_code != 0");
    assert_eq!(
        stdout,
        format!("READY {port}\n").into_bytes(),
        "{label}: Tier 0 READY line mismatch"
    );
    Ok(transcript)
}

fn run_binary_session(
    exe: &Path,
    db_path: &Path,
    workload: fn(u16) -> Result<Vec<Vec<u8>>, String>,
    label: &str,
) -> Result<Vec<Vec<u8>>, String> {
    let srv = spawn_sqlite_server(exe, db_path, 0)?;
    let transcript = workload(srv.port)?;
    wait_server_clean_exit(srv, label)?;
    Ok(transcript)
}

#[test]
fn test_v09_sqlite_http_service_tier0_vs_aot_vs_rust() -> Result<(), String> {
    let tmp = TempDirGuard::new("ac1_triple")?;
    let prog = link_sqlite_service()?;

    // 1. Compile Rul native AOT binary and check size ceiling (64 KiB Linux ELF64, 128 KiB macOS 16 KiB-aligned Mach-O 64)
    let ext = if cfg!(windows) { ".exe" } else { "" };
    let aot_exe = tmp.path().join(format!("sqlite_service_aot{ext}"));
    let rep = compile_rl_to_executable(&prog, &aot_exe)
        .map_err(|e| format!("compile sqlite_service AOT: {e}"))?;
    let max_bin_bytes: usize = if cfg!(any(target_os = "macos", target_os = "windows")) {
        131_072
    } else {
        98_304 // 64 KiB base + Linux io_uring runtime bundle
    };
    assert!(
        rep.elf_bytes <= max_bin_bytes,
        "sqlite_service binary size {} B exceeds {max_bin_bytes} B",
        rep.elf_bytes
    );

    // 2. Compile safe-Rust reference perf/v0_9_exit/sqlite_service.rs
    let rust_exe = tmp.path().join(format!("sqlite_service_rust{ext}"));
    let rustc_out = Command::new("rustc")
        .args(["-O"])
        .arg(repo_root().join("perf/v0_9_exit/sqlite_service.rs"))
        .arg("-o")
        .arg(&rust_exe)
        .output()
        .map_err(|e| format!("invoke rustc: {e}"))?;
    assert!(
        rustc_out.status.success(),
        "rustc sqlite_service.rs failed:\n{}",
        String::from_utf8_lossy(&rustc_out.stderr)
    );

    let db_t0 = tmp.path().join("ledger_t0.db");
    let db_aot = tmp.path().join("ledger_aot.db");
    let db_rs = tmp.path().join("ledger_rs.db");

    // 3. Phase 1 (fresh DB) across Tier 0, ELF64 AOT, and safe-Rust reference
    let t0_p1 = run_tier0_session(&prog, &db_t0, run_phase1_workload, "Tier0-P1")?;
    let aot_p1 = run_binary_session(&aot_exe, &db_aot, run_phase1_workload, "AOT-P1")?;
    let rs_p1 = run_binary_session(&rust_exe, &db_rs, run_phase1_workload, "Rust-P1")?;

    assert_eq!(t0_p1.len(), rs_p1.len());
    assert_eq!(aot_p1.len(), rs_p1.len());
    for (idx, ((a, b), c)) in t0_p1
        .iter()
        .zip(aot_p1.iter())
        .zip(rs_p1.iter())
        .enumerate()
    {
        assert_eq!(a, c, "Phase 1 response #{idx}: Tier 0 != Rust reference");
        assert_eq!(b, c, "Phase 1 response #{idx}: ELF64 AOT != Rust reference");
    }

    // Spot-check key invariants on the verified transcript:
    // - resp #8 is PUT /kv/empty -> SHA-256("")
    assert!(
        aot_p1
            .get(8)
            .is_some_and(|r| r
                .ends_with(b"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855\n")),
        "PUT /kv/empty must return canonical lowercase SHA-256 of empty bytes"
    );
    // - resp #16 is GET /stats after alpha(17)+empty(0)+bin_blob(23)+big64k(65536)+sqli_test(31) = 5 rows, 65607 bytes
    assert!(
        aot_p1
            .get(16)
            .is_some_and(|r| r.ends_with(b"\r\n\r\n5 65607\n")),
        "GET /stats mismatch: {:?}",
        aot_p1.get(16).map(|v| String::from_utf8_lossy(v))
    );

    // 4. Phase 2 (restart on SAME DB files) across Tier 0, ELF64 AOT, and safe-Rust reference
    let t0_p2 = run_tier0_session(&prog, &db_t0, run_phase2_persistence_workload, "Tier0-P2")?;
    let aot_p2 = run_binary_session(&aot_exe, &db_aot, run_phase2_persistence_workload, "AOT-P2")?;
    let rs_p2 = run_binary_session(
        &rust_exe,
        &db_rs,
        run_phase2_persistence_workload,
        "Rust-P2",
    )?;

    assert_eq!(t0_p2.len(), rs_p2.len());
    assert_eq!(aot_p2.len(), rs_p2.len());
    for (idx, ((a, b), c)) in t0_p2
        .iter()
        .zip(aot_p2.iter())
        .zip(rs_p2.iter())
        .enumerate()
    {
        assert_eq!(a, c, "Phase 2 response #{idx}: Tier 0 != Rust reference");
        assert_eq!(b, c, "Phase 2 response #{idx}: ELF64 AOT != Rust reference");
    }
    // After restart: stats == "5 65607\n", and after DELETE big64k (65536 B): stats == "4 71\n"
    assert!(
        aot_p2
            .first()
            .is_some_and(|r| r.ends_with(b"\r\n\r\n5 65607\n")),
        "Phase 2 initial persisted /stats mismatch"
    );
    assert!(
        aot_p2
            .get(8)
            .is_some_and(|r| r.ends_with(b"\r\n\r\n4 71\n")),
        "Phase 2 post-delete /stats mismatch"
    );

    // 5. Phase 3 (AOT vs safe-Rust backpressure EAGAIN + EPOLLOUT RX resume + half-close)
    let db_bp_aot = tmp.path().join("ledger_bp_aot.db");
    let db_bp_rs = tmp.path().join("ledger_bp_rs.db");
    let aot_p3 = run_binary_session(
        &aot_exe,
        &db_bp_aot,
        run_phase3_backpressure_pipeline_workload,
        "AOT-P3-BP",
    )?;
    let rs_p3 = run_binary_session(
        &rust_exe,
        &db_bp_rs,
        run_phase3_backpressure_pipeline_workload,
        "Rust-P3-BP",
    )?;
    assert_eq!(aot_p3.len(), 67);
    assert_eq!(aot_p3.len(), rs_p3.len());
    for (idx, (a, r)) in aot_p3.iter().zip(rs_p3.iter()).enumerate() {
        assert_eq!(a, r, "Phase 3 backpressure response #{idx}: AOT != Rust");
    }

    Ok(())
}

/// Regression test for RFC 9112 §9.6 close-window isolation (AOT vs safe-Rust reference):
/// Pipelines 58x 64 KiB `GET /kv/big` with a small client `SO_RCVBUF = 4096`, followed by a
/// closing terminator (`Connection: close`, `400 Bad Request`, `413 Content Too Large`, or
/// `POST /shutdown`) and an immediate in-band pipelined `PUT /kv/inband_*`, then sends an
/// event-ordered late `PUT /kv/evil_*` once all `n_gets + 1` responses have been read. Asserts
/// zero trailing bytes follow the closing response, byte-for-byte AOT == Rust reference
/// equivalence, and that both `inband_*` and `evil_*` keys are absent immediately and after
/// restarting on the same DB file.
#[test]
fn test_v09_sqlite_service_close_window_rejects_late_writes() -> Result<(), String> {
    const PY_CLOSE_WINDOW_CLIENT: &str = r#"
import socket, sys, threading

port = int(sys.argv[1])
kind = sys.argv[2]
n_gets = int(sys.argv[3])
evil_key = sys.argv[4]
inband_key = sys.argv[5]

def read_resp(sock, buf):
    while b"\r\n\r\n" not in buf:
        d = sock.recv(65536)
        if not d:
            return None, buf
        buf += d
    he = buf.index(b"\r\n\r\n") + 4
    cl = 0
    for ln in buf[:he].decode("latin1").split("\r\n")[1:]:
        if ":" in ln:
            k, v = ln.split(":", 1)
            if k.strip().lower() == "content-length":
                cl = int(v.strip())
    while len(buf) < he + cl:
        d = sock.recv(65536)
        if not d:
            raise RuntimeError(f"EOF mid-body {len(buf)} < {he + cl}")
        buf += d
    return bytes(buf[:he + cl]), buf[he + cl:]

get_big_ka = b"GET /kv/big HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: keep-alive\r\n\r\n"
if kind == "close":
    term = b"GET /kv/big HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
elif kind == "400":
    term = b"GET /kv/bad$ HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: keep-alive\r\n\r\n"
elif kind == "413":
    term = b"PUT /kv/huge HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 65537\r\nConnection: keep-alive\r\n\r\n"
elif kind == "shutdown":
    term = b"POST /shutdown HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
else:
    raise RuntimeError(f"unknown kind {kind}")

inband_evil = (
    f"PUT /kv/{inband_key} HTTP/1.1\r\nHost: 127.0.0.1\r\n"
    f"Content-Length: 5\r\nConnection: keep-alive\r\n\r\npwned"
).encode()
evil = (
    f"PUT /kv/{evil_key} HTTP/1.1\r\nHost: 127.0.0.1\r\n"
    f"Content-Length: 5\r\nConnection: keep-alive\r\n\r\npwned"
).encode()

s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
s.settimeout(20)
s.connect(("127.0.0.1", port))

payload = get_big_ka * n_gets + term + inband_evil
ready_evt = threading.Event()

def sender():
    try:
        s.sendall(payload)
        if ready_evt.wait(timeout=20):
            s.sendall(evil)
    except OSError:
        pass

th = threading.Thread(target=sender)
th.start()

buf = bytearray()
term_resp = b""
try:
    for i in range(n_gets + 1):
        r, buf = read_resp(s, buf)
        if r is None:
            raise RuntimeError(f"missing response #{i} of {n_gets + 1}")
        if i == n_gets:
            term_resp = r
finally:
    ready_evt.set()

th.join()
trailing = bytes(buf)
try:
    while True:
        d = s.recv(4096)
        if not d:
            break
        trailing += d
except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
    pass
s.close()

if trailing:
    sys.stderr.write(f"unexpected {len(trailing)} trailing bytes: {trailing[:120]!r}\n")
    sys.exit(2)

sys.stdout.buffer.write(term_resp)
"#;

    let tmp = TempDirGuard::new("ac1_close_window")?;
    let prog = link_sqlite_service()?;
    let ext = if cfg!(windows) { ".exe" } else { "" };
    let aot_exe = tmp.path().join(format!("sqlite_service_aot{ext}"));
    compile_rl_to_executable(&prog, &aot_exe)
        .map_err(|e| format!("compile sqlite_service ELF64: {e}"))?;

    let rust_exe = tmp.path().join(format!("sqlite_service_rust{ext}"));
    let rustc_out = Command::new("rustc")
        .args(["-O"])
        .arg(repo_root().join("perf/v0_9_exit/sqlite_service.rs"))
        .arg("-o")
        .arg(&rust_exe)
        .output()
        .map_err(|e| format!("invoke rustc: {e}"))?;
    assert!(
        rustc_out.status.success(),
        "rustc sqlite_service.rs failed:\n{}",
        String::from_utf8_lossy(&rustc_out.stderr)
    );

    let big64k: Vec<u8> = (0..65_536usize)
        .map(|i| u8::try_from((i.wrapping_mul(37).wrapping_add(11)) & 0xFF).unwrap_or(0))
        .collect();

    for (kind, n_gets) in [
        ("close", 58usize),
        ("400", 58),
        ("413", 58),
        ("shutdown", 58),
    ] {
        let mut results: Vec<Vec<u8>> = Vec::new();
        for (impl_name, exe) in [("AOT", &aot_exe), ("Rust", &rust_exe)] {
            let db_path = tmp.path().join(format!("cw_{kind}_{impl_name}.db"));
            let srv = spawn_sqlite_server(exe, &db_path, 0)?;

            // Seed 64 KiB value
            {
                let mut s = connect_http(srv.port)?;
                let mut stash = Vec::new();
                let r = send_one(
                    &mut s,
                    &mut stash,
                    &build_http_req("PUT", "/kv/big", &big64k, true),
                    "CW-seed",
                    0,
                )?;
                assert!(r.starts_with(b"HTTP/1.1 200 OK\r\n"));
            }

            // Exercise in-band + event-ordered late-PUT close window with SO_RCVBUF = 4096
            let evil_key = format!("evil_{kind}_{n_gets}");
            let inband_key = format!("inband_{kind}_{n_gets}");
            let py = if cfg!(windows) { "python" } else { "python3" };
            let out = Command::new(py)
                .args([
                    "-c",
                    PY_CLOSE_WINDOW_CLIENT,
                    &srv.port.to_string(),
                    kind,
                    &n_gets.to_string(),
                    &evil_key,
                    &inband_key,
                ])
                .output()
                .map_err(|e| format!("run close-window probe ({impl_name}/{kind}): {e}"))?;
            assert!(
                out.status.success(),
                "{impl_name}/{kind} close-window probe failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            results.push(out.stdout);

            if kind == "shutdown" {
                wait_server_clean_exit(srv, &format!("{impl_name}-cw-shutdown"))?;
            } else {
                // Verify both evil and in-band keys are absent immediately before restart
                {
                    let mut s = connect_http(srv.port)?;
                    let mut stash = Vec::new();
                    for (idx_probe, k) in [&evil_key, &inband_key].into_iter().enumerate() {
                        let r_ev = send_one(
                            &mut s,
                            &mut stash,
                            &build_http_req("GET", &format!("/kv/{k}"), b"", true),
                            "CW-check",
                            idx_probe,
                        )?;
                        assert!(
                            r_ev.starts_with(b"HTTP/1.1 404 Not Found\r\n"),
                            "{impl_name}/{kind}: rejected PUT key {k} unexpectedly persisted: {}",
                            String::from_utf8_lossy(&r_ev)
                        );
                    }
                    let r_st = send_one(
                        &mut s,
                        &mut stash,
                        &build_http_req("GET", "/stats", b"", true),
                        "CW-stats",
                        2,
                    )?;
                    assert!(
                        r_st.ends_with(b"\r\n\r\n1 65536\n"),
                        "{impl_name}/{kind}: unexpected /stats: {}",
                        String::from_utf8_lossy(&r_st)
                    );
                    let _ = send_one(
                        &mut s,
                        &mut stash,
                        &build_http_req("POST", "/shutdown", b"", false),
                        "CW-sd",
                        3,
                    )?;
                }
                wait_server_clean_exit(srv, &format!("{impl_name}-cw-{kind}"))?;
            }

            // Restart on the SAME DB file and confirm both evil and in-band keys remain absent
            let srv2 = spawn_sqlite_server(exe, &db_path, 0)?;
            {
                let mut s = connect_http(srv2.port)?;
                let mut stash = Vec::new();
                for (idx_probe, k) in [&evil_key, &inband_key].into_iter().enumerate() {
                    let r_ev = send_one(
                        &mut s,
                        &mut stash,
                        &build_http_req("GET", &format!("/kv/{k}"), b"", true),
                        "CW-restart-check",
                        idx_probe,
                    )?;
                    assert!(
                        r_ev.starts_with(b"HTTP/1.1 404 Not Found\r\n"),
                        "{impl_name}/{kind} post-restart: rejected PUT key {k} unexpectedly present"
                    );
                }
                let r_st = send_one(
                    &mut s,
                    &mut stash,
                    &build_http_req("GET", "/stats", b"", true),
                    "CW-restart-stats",
                    2,
                )?;
                assert!(
                    r_st.ends_with(b"\r\n\r\n1 65536\n"),
                    "{impl_name}/{kind} post-restart: unexpected /stats: {}",
                    String::from_utf8_lossy(&r_st)
                );
                let _ = send_one(
                    &mut s,
                    &mut stash,
                    &build_http_req("POST", "/shutdown", b"", false),
                    "CW-restart-sd",
                    3,
                )?;
            }
            wait_server_clean_exit(srv2, &format!("{impl_name}-cw-restart-{kind}"))?;
        }
        assert_eq!(
            results.first(),
            results.get(1),
            "close-window terminator ({kind}): AOT != Rust reference"
        );
    }

    Ok(())
}

#[cfg(target_os = "linux")]
fn read_proc_cpu_ticks(pid: u32) -> Result<u64, String> {
    let raw = fs::read_to_string(format!("/proc/{pid}/stat"))
        .map_err(|e| format!("read /proc/{pid}/stat: {e}"))?;
    let rparen = raw
        .rfind(')')
        .ok_or_else(|| format!("malformed /proc/{pid}/stat: {raw}"))?;
    let fields: Vec<&str> = raw
        .get(rparen + 2..)
        .unwrap_or("")
        .split_whitespace()
        .collect();
    let utime: u64 = fields
        .get(11)
        .ok_or_else(|| "missing utime field".to_owned())?
        .parse()
        .map_err(|e| format!("parse utime: {e}"))?;
    let stime: u64 = fields
        .get(12)
        .ok_or_else(|| "missing stime field".to_owned())?
        .parse()
        .map_err(|e| format!("parse stime: {e}"))?;
    Ok(utime.saturating_add(stime))
}

#[cfg(all(not(target_os = "linux"), not(target_os = "windows")))]
fn read_proc_cpu_ticks(pid: u32) -> Result<u64, String> {
    let out = Command::new("ps")
        .args(["-o", "cputime=", "-p", &pid.to_string()])
        .output()
        .map_err(|e| format!("invoke ps cputime for pid {pid}: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "ps cputime failed for pid {pid}: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let text = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    // Parse BSD/macOS `[HH:]MM:SS[.cc]` into centiseconds (100 ticks/s, matching Linux USER_HZ=100).
    let parts: Vec<&str> = text.split(':').collect();
    let (hours, mins, sec_frac): (u64, u64, &str) = match parts.as_slice() {
        [m, s] => (
            0,
            m.parse::<u64>()
                .map_err(|e| format!("parse ps minutes ({text}): {e}"))?,
            s,
        ),
        [h, m, s] => (
            h.parse::<u64>()
                .map_err(|e| format!("parse ps hours ({text}): {e}"))?,
            m.parse::<u64>()
                .map_err(|e| format!("parse ps minutes ({text}): {e}"))?,
            s,
        ),
        _ => return Err(format!("malformed ps cputime output: {text:?}")),
    };
    let (secs_str, frac_str) = sec_frac.split_once('.').unwrap_or((sec_frac, "0"));
    let secs = secs_str
        .parse::<u64>()
        .map_err(|e| format!("parse ps seconds ({text}): {e}"))?;
    let mut cs: u64 = 0;
    let mut weight: u64 = 10;
    for ch in frac_str.bytes().take(2) {
        if ch.is_ascii_digit() {
            cs = cs.saturating_add(u64::from(ch - b'0').saturating_mul(weight));
            weight /= 10;
        }
    }
    Ok(hours
        .saturating_mul(3600)
        .saturating_add(mins.saturating_mul(60))
        .saturating_add(secs)
        .saturating_mul(100)
        .saturating_add(cs))
}

#[cfg(target_os = "windows")]
fn read_proc_cpu_ticks(pid: u32) -> Result<u64, String> {
    let script = format!(
        "[int64]([math]::Floor((Get-Process -Id {pid}).TotalProcessorTime.TotalMilliseconds / 10.0))"
    );
    let out = Command::new("powershell")
        .args(["-NoProfile", "-NonInteractive", "-Command", &script])
        .output()
        .map_err(|e| format!("invoke powershell TotalProcessorTime for pid {pid}: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "powershell TotalProcessorTime failed for pid {pid}: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let text = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    text.parse::<u64>()
        .map_err(|e| format!("parse powershell cpu ticks ({text:?}) for pid {pid}: {e}"))
}

/// Regression test proving zero epoll busy-spin when a client stops reading:
/// - Case A: 120x `GET /kv/big` (64 KiB) + `GET /stats` + `SHUT_WR`, client stalled for 2.0 s.
/// - Case B: ~850 KiB of pipelined requests filling the 131,072 B RX buffer without `SHUT_WR`,
///   client stalled for 2.0 s.
///
/// Asserts server CPU usage `< 20.0` ticks/s during both stalls, and verifies full response
/// recovery once the client resumes reading.
#[test]
fn test_v09_sqlite_service_no_cpu_spin_on_stalled_client() -> Result<(), String> {
    let tmp = TempDirGuard::new("ac1_cpu_spin")?;
    let prog = link_sqlite_service()?;
    let ext = if cfg!(windows) { ".exe" } else { "" };
    let aot_exe = tmp.path().join(format!("sqlite_service_aot{ext}"));
    compile_rl_to_executable(&prog, &aot_exe)
        .map_err(|e| format!("compile sqlite_service ELF64: {e}"))?;

    let big64k: Vec<u8> = (0..65_536usize)
        .map(|i| u8::try_from((i.wrapping_mul(41).wrapping_add(3)) & 0xFF).unwrap_or(0))
        .collect();

    // Case A: 120x GET /kv/big + GET /stats + SHUT_WR, stalled 2.0 s
    {
        let db_a = tmp.path().join("cpu_a.db");
        let srv = spawn_sqlite_server(&aot_exe, &db_a, 0)?;
        {
            let mut s0 = connect_http(srv.port)?;
            let mut st0 = Vec::new();
            let r = send_one(
                &mut s0,
                &mut st0,
                &build_http_req("PUT", "/kv/big", &big64k, true),
                "CPU-A-seed",
                0,
            )?;
            assert!(r.starts_with(b"HTTP/1.1 200 OK\r\n"));
        }

        let mut s = connect_http(srv.port)?;
        let mut burst = Vec::new();
        for _ in 0..120 {
            burst.extend_from_slice(&build_http_req("GET", "/kv/big", b"", true));
        }
        burst.extend_from_slice(&build_http_req("GET", "/stats", b"", true));
        s.write_all(&burst)
            .map_err(|e| format!("CPU-A write burst: {e}"))?;
        let _ = s.shutdown(Shutdown::Write);

        thread::sleep(Duration::from_millis(250));
        let t0 = read_proc_cpu_ticks(srv.pid()?)?;
        thread::sleep(Duration::from_secs(2));
        let t1 = read_proc_cpu_ticks(srv.pid()?)?;
        let ticks_per_sec = (t1.saturating_sub(t0) as f64) / 2.0;
        assert!(
            ticks_per_sec < 20.0,
            "CPU-A busy-spin detected: {ticks_per_sec:.2} ticks/s >= 20.0"
        );

        // Drain all 121 responses and assert clean EOF
        let mut stash = Vec::new();
        for idx in 0..120 {
            let r = read_http_response(&mut s, &mut stash, &format!("CPU-A resp #{idx}"))?;
            assert!(r.starts_with(b"HTTP/1.1 200 OK\r\n") && r.ends_with(&big64k));
        }
        let r_stats = read_http_response(&mut s, &mut stash, "CPU-A stats")?;
        assert!(r_stats.ends_with(b"\r\n\r\n1 65536\n"));
        let mut trailing = Vec::new();
        let _ = s.read_to_end(&mut trailing);
        assert!(stash.is_empty() && trailing.is_empty());
        drop(s);

        let mut s_sd = connect_http(srv.port)?;
        let mut st_sd = Vec::new();
        let _ = send_one(
            &mut s_sd,
            &mut st_sd,
            &build_http_req("POST", "/shutdown", b"", false),
            "CPU-A-sd",
            0,
        )?;
        wait_server_clean_exit(srv, "AOT-CPU-A")?;
    }

    // Case B: ~850 KiB of pipelined requests (120 padded GETs + /stats) filling 131,072 B RX
    // without SHUT_WR, stalled 2.0 s, then fully drained after resuming reads.
    {
        let db_b = tmp.path().join("cpu_b.db");
        let srv = spawn_sqlite_server(&aot_exe, &db_b, 0)?;
        {
            let mut s0 = connect_http(srv.port)?;
            let mut st0 = Vec::new();
            let r = send_one(
                &mut s0,
                &mut st0,
                &build_http_req("PUT", "/kv/big", &big64k, true),
                "CPU-B-seed",
                0,
            )?;
            assert!(r.starts_with(b"HTTP/1.1 200 OK\r\n"));
        }

        let pad = "a".repeat(7_000);
        let padded_get = format!(
            "GET /kv/big HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Pad: {pad}\r\nConnection: keep-alive\r\n\r\n"
        )
        .into_bytes();
        let mut raw = Vec::with_capacity(padded_get.len() * 120 + 128);
        for _ in 0..120 {
            raw.extend_from_slice(&padded_get);
        }
        raw.extend_from_slice(&build_http_req("GET", "/stats", b"", true));
        assert!(raw.len() > 840_000);

        let mut s = connect_http(srv.port)?;
        let _ = s.set_nonblocking(true);
        let mut sent = 0usize;
        let fill_deadline = Instant::now() + Duration::from_millis(500);
        while sent < raw.len() && Instant::now() < fill_deadline {
            match s.write(raw.get(sent..).unwrap_or(&[])) {
                Ok(0) => break,
                Ok(n) => sent += n,
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(5));
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(format!("CPU-B nonblocking write: {e}")),
            }
        }
        assert!(
            sent > 131_072,
            "CPU-B expected > 131,072 B pushed to fill server RX, got {sent}"
        );

        thread::sleep(Duration::from_millis(250));
        let t0 = read_proc_cpu_ticks(srv.pid()?)?;
        thread::sleep(Duration::from_secs(2));
        let t1 = read_proc_cpu_ticks(srv.pid()?)?;
        let ticks_per_sec = (t1.saturating_sub(t0) as f64) / 2.0;
        assert!(
            ticks_per_sec < 20.0,
            "CPU-B busy-spin detected: {ticks_per_sec:.2} ticks/s >= 20.0"
        );

        // Resume: finish pushing remaining bytes on a writer clone while reading all 121 responses
        let _ = s.set_nonblocking(false);
        let mut writer = s
            .try_clone()
            .map_err(|e| format!("CPU-B clone stream: {e}"))?;
        let remainder = raw.get(sent..).unwrap_or(&[]).to_vec();
        let write_th = thread::spawn(move || -> Result<(), String> {
            if !remainder.is_empty() {
                writer
                    .write_all(&remainder)
                    .map_err(|e| format!("CPU-B finish write: {e}"))?;
            }
            Ok(())
        });

        let mut stash = Vec::new();
        for idx in 0..120 {
            let r = read_http_response(&mut s, &mut stash, &format!("CPU-B resp #{idx}"))?;
            assert!(r.starts_with(b"HTTP/1.1 200 OK\r\n") && r.ends_with(&big64k));
        }
        let r_stats = read_http_response(&mut s, &mut stash, "CPU-B stats")?;
        assert!(r_stats.ends_with(b"\r\n\r\n1 65536\n"));
        write_th
            .join()
            .map_err(|_e| "CPU-B writer thread panicked".to_owned())??;

        let _ = send_one(
            &mut s,
            &mut stash,
            &build_http_req("POST", "/shutdown", b"", false),
            "CPU-B-sd",
            0,
        )?;
        drop(s);
        wait_server_clean_exit(srv, "AOT-CPU-B")?;
    }

    Ok(())
}

fn spawn_sqlite_locker(db_path: &Path, mode: &str, hold_ms: u64) -> Result<Child, String> {
    const PY_SQLITE_LOCKER: &str = r#"
import sqlite3, sys, time

db_path = sys.argv[1]
mode = sys.argv[2]
hold_ms = int(sys.argv[3])

conn = sqlite3.connect(db_path, timeout=10.0, isolation_level=None)
cur = conn.cursor()
if mode == "shared":
    cur.execute("BEGIN")
    cur.execute("SELECT COUNT(*) FROM ledger").fetchone()
    sys.stdout.write("LOCKED\n")
    sys.stdout.flush()
    time.sleep(hold_ms / 1000.0)
    cur.execute("COMMIT")
elif mode == "exclusive":
    cur.execute("BEGIN EXCLUSIVE")
    sys.stdout.write("LOCKED\n")
    sys.stdout.flush()
    sys.stdin.readline()
    cur.execute("ROLLBACK")
else:
    raise RuntimeError(f"unknown lock mode: {mode}")
cur.close()
conn.close()
"#;
    let py = if cfg!(windows) { "python" } else { "python3" };
    let mut child = Command::new(py)
        .args([
            "-u",
            "-c",
            PY_SQLITE_LOCKER,
            &db_path.to_string_lossy(),
            mode,
            &hold_ms.to_string(),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn sqlite locker ({mode}): {e}"))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| format!("missing stdout on sqlite locker ({mode})"))?;
    let mut reader = BufReader::new(stdout);
    let mut line = String::new();
    reader
        .read_line(&mut line)
        .map_err(|e| format!("read LOCKED from sqlite locker ({mode}): {e}"))?;
    if line.trim() != "LOCKED" {
        let _ = child.kill();
        let out = child.wait_with_output();
        let stderr = out
            .map(|o| String::from_utf8_lossy(&o.stderr).into_owned())
            .unwrap_or_default();
        return Err(format!(
            "sqlite locker ({mode}) failed before LOCKED: line={line:?}, stderr={stderr}"
        ));
    }
    Ok(child)
}

fn finish_sqlite_locker(mut child: Child, release_stdin: bool, label: &str) -> Result<(), String> {
    if release_stdin {
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(b"unlock\n");
            let _ = stdin.flush();
        }
    }
    let out = child
        .wait_with_output()
        .map_err(|e| format!("{label}: wait locker: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "{label}: locker exited {:?}, stderr={}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(())
}

fn run_lock_contention_phase1(port: u16, db_path: &Path) -> Result<Vec<Vec<u8>>, String> {
    const P: &str = "LockP1";
    let mut transcript = Vec::new();
    let mut s = connect_http(port)?;
    let mut stash = Vec::new();

    // 1. Seed initial row ("initial", 7 bytes)
    push_one(
        &mut transcript,
        &mut s,
        &mut stash,
        &build_http_req("PUT", "/kv/seed", b"initial", true),
        P,
    )?;
    push_one(
        &mut transcript,
        &mut s,
        &mut stash,
        &build_http_req("GET", "/stats", b"", true),
        P,
    )?;

    // 2. Short external SHARED lock (400 ms < 5,000 ms busy_timeout) during PUT -> 200 OK
    let shared_locker = spawn_sqlite_locker(db_path, "shared", 400)?;
    push_one(
        &mut transcript,
        &mut s,
        &mut stash,
        &build_http_req("PUT", "/kv/shared_ok", b"survived-shared-lock", true),
        P,
    )?;
    finish_sqlite_locker(shared_locker, false, "shared-locker")?;
    push_one(
        &mut transcript,
        &mut s,
        &mut stash,
        &build_http_req("GET", "/kv/shared_ok", b"", true),
        P,
    )?;
    push_one(
        &mut transcript,
        &mut s,
        &mut stash,
        &build_http_req("GET", "/stats", b"", true),
        P,
    )?;

    // 3. External EXCLUSIVE lock held past the 5,000 ms timeout across PUT, GET, DELETE, and STATS
    let excl_locker = spawn_sqlite_locker(db_path, "exclusive", 0)?;
    let locked_res = (|| -> Result<(), String> {
        push_one(
            &mut transcript,
            &mut s,
            &mut stash,
            &build_http_req("PUT", "/kv/blocked_put", b"must-not-persist", true),
            P,
        )?;
        push_one(
            &mut transcript,
            &mut s,
            &mut stash,
            &build_http_req("GET", "/kv/seed", b"", true),
            P,
        )?;
        push_one(
            &mut transcript,
            &mut s,
            &mut stash,
            &build_http_req("DELETE", "/kv/seed", b"", true),
            P,
        )?;
        push_one(
            &mut transcript,
            &mut s,
            &mut stash,
            &build_http_req("GET", "/stats", b"", false),
            P,
        )?;
        Ok(())
    })();
    let unlock_res = finish_sqlite_locker(excl_locker, true, "exclusive-locker");
    locked_res?;
    unlock_res?;
    drop(s);

    // 4. Service remains healthy after unlock; blocked PUT was NOT stored; new writes succeed
    let mut s2 = connect_http(port)?;
    let mut stash2 = Vec::new();
    push_one(
        &mut transcript,
        &mut s2,
        &mut stash2,
        &build_http_req("GET", "/health", b"", true),
        P,
    )?;
    push_one(
        &mut transcript,
        &mut s2,
        &mut stash2,
        &build_http_req("GET", "/kv/blocked_put", b"", true),
        P,
    )?;
    push_one(
        &mut transcript,
        &mut s2,
        &mut stash2,
        &build_http_req("GET", "/kv/seed", b"", true),
        P,
    )?;
    push_one(
        &mut transcript,
        &mut s2,
        &mut stash2,
        &build_http_req("GET", "/kv/shared_ok", b"", true),
        P,
    )?;
    push_one(
        &mut transcript,
        &mut s2,
        &mut stash2,
        &build_http_req("GET", "/stats", b"", true),
        P,
    )?;
    push_one(
        &mut transcript,
        &mut s2,
        &mut stash2,
        &build_http_req("PUT", "/kv/after_unlock", b"recovered", true),
        P,
    )?;
    push_one(
        &mut transcript,
        &mut s2,
        &mut stash2,
        &build_http_req("POST", "/shutdown", b"", false),
        P,
    )?;

    Ok(transcript)
}

fn run_lock_contention_phase2(port: u16) -> Result<Vec<Vec<u8>>, String> {
    const P: &str = "LockP2";
    let mut transcript = Vec::new();
    let mut s = connect_http(port)?;
    let mut stash = Vec::new();

    push_one(
        &mut transcript,
        &mut s,
        &mut stash,
        &build_http_req("GET", "/kv/shared_ok", b"", true),
        P,
    )?;
    push_one(
        &mut transcript,
        &mut s,
        &mut stash,
        &build_http_req("GET", "/kv/blocked_put", b"", true),
        P,
    )?;
    push_one(
        &mut transcript,
        &mut s,
        &mut stash,
        &build_http_req("GET", "/kv/after_unlock", b"", true),
        P,
    )?;
    push_one(
        &mut transcript,
        &mut s,
        &mut stash,
        &build_http_req("GET", "/stats", b"", true),
        P,
    )?;
    push_one(
        &mut transcript,
        &mut s,
        &mut stash,
        &build_http_req("POST", "/shutdown", b"", false),
        P,
    )?;

    Ok(transcript)
}

fn run_tier0_session_fn<F>(
    prog: &RulProgram,
    db_path: &Path,
    workload: F,
    label: &str,
) -> Result<Vec<Vec<u8>>, String>
where
    F: FnOnce(u16) -> Result<Vec<Vec<u8>>, String>,
{
    let port = find_free_loopback_port()?;
    let prog_clone = prog.clone();
    let db_str = db_path.to_string_lossy().into_owned();
    let port_str = port.to_string();

    let handle = thread::spawn(move || -> Result<(i32, Vec<u8>), String> {
        let args = [db_str.into_bytes(), port_str.into_bytes()];
        let out = execute_tier0_with_io(
            &prog_clone,
            &[],
            &Tier0IoEnv {
                args: &args,
                stdin: &[],
                cwd: None,
            },
        )
        .map_err(|e| format!("Tier 0 exec failed: {e}"))?;
        Ok((out.exit_code, out.stdout))
    });

    wait_tcp_ready(port, Duration::from_secs(10))?;
    let transcript = workload(port)?;
    let (exit_code, stdout) = handle
        .join()
        .map_err(|_e| format!("{label}: Tier 0 thread panicked"))??;
    assert_eq!(exit_code, 0, "{label}: Tier 0 exit_code != 0");
    assert_eq!(
        stdout,
        format!("READY {port}\n").into_bytes(),
        "{label}: Tier 0 READY line mismatch"
    );
    Ok(transcript)
}

/// Regression test verifying SQLite lock-contention semantics across Tier 0, ELF64 AOT, and the
/// safe-Rust reference:
/// - A short external `SHARED` lock (~400 ms < 5,000 ms `sqlite3_busy_timeout`) during `PUT`
///   succeeds (`200 OK`) and the written value survives a full server restart on all tiers.
/// - An external `EXCLUSIVE` lock held past the 5,000 ms timeout returns byte-identical
///   `503 Service Unavailable` (`db busy`) across `PUT`, `GET`, `DELETE`, and `GET /stats`
///   (both `keep-alive` and `close`), stores nothing, and leaves all tiers healthy after unlock.
#[test]
fn test_v09_sqlite_service_lock_contention_tier0_vs_aot_vs_rust() -> Result<(), String> {
    let tmp = TempDirGuard::new("ac1_lock_contention")?;
    let prog = link_sqlite_service()?;

    let ext = if cfg!(windows) { ".exe" } else { "" };
    let aot_exe = tmp.path().join(format!("sqlite_service_aot{ext}"));
    compile_rl_to_executable(&prog, &aot_exe)
        .map_err(|e| format!("compile sqlite_service ELF64: {e}"))?;

    let rust_exe = tmp.path().join(format!("sqlite_service_rust{ext}"));
    let rustc_out = Command::new("rustc")
        .args(["-O"])
        .arg(repo_root().join("perf/v0_9_exit/sqlite_service.rs"))
        .arg("-o")
        .arg(&rust_exe)
        .output()
        .map_err(|e| format!("invoke rustc: {e}"))?;
    assert!(
        rustc_out.status.success(),
        "rustc sqlite_service.rs failed:\n{}",
        String::from_utf8_lossy(&rustc_out.stderr)
    );

    let db_t0 = tmp.path().join("lock_t0.db");
    let db_aot = tmp.path().join("lock_aot.db");
    let db_rs = tmp.path().join("lock_rs.db");

    // Run Tier 0, ELF64 AOT, and safe-Rust reference in parallel threads on isolated DBs.
    type TranscriptPair = (Vec<Vec<u8>>, Vec<Vec<u8>>);
    let prog_t0 = prog.clone();
    let db_t0_c = db_t0.clone();
    let th_t0 = thread::spawn(move || -> Result<TranscriptPair, String> {
        let p1 = run_tier0_session_fn(
            &prog_t0,
            &db_t0_c,
            |port| run_lock_contention_phase1(port, &db_t0_c),
            "Tier0-Lock-P1",
        )?;
        let p2 = run_tier0_session(
            &prog_t0,
            &db_t0_c,
            run_lock_contention_phase2,
            "Tier0-Lock-P2",
        )?;
        Ok((p1, p2))
    });

    let aot_c = aot_exe.clone();
    let db_aot_c = db_aot.clone();
    let th_aot = thread::spawn(move || -> Result<TranscriptPair, String> {
        let srv1 = spawn_sqlite_server(&aot_c, &db_aot_c, 0)?;
        let p1 = run_lock_contention_phase1(srv1.port, &db_aot_c)?;
        wait_server_clean_exit(srv1, "AOT-Lock-P1")?;
        let p2 = run_binary_session(&aot_c, &db_aot_c, run_lock_contention_phase2, "AOT-Lock-P2")?;
        Ok((p1, p2))
    });

    let rs_c = rust_exe.clone();
    let db_rs_c = db_rs.clone();
    let th_rs = thread::spawn(move || -> Result<TranscriptPair, String> {
        let srv1 = spawn_sqlite_server(&rs_c, &db_rs_c, 0)?;
        let p1 = run_lock_contention_phase1(srv1.port, &db_rs_c)?;
        wait_server_clean_exit(srv1, "Rust-Lock-P1")?;
        let p2 = run_binary_session(&rs_c, &db_rs_c, run_lock_contention_phase2, "Rust-Lock-P2")?;
        Ok((p1, p2))
    });

    let (t0_p1, t0_p2) = th_t0
        .join()
        .map_err(|_e| "Tier 0 lock-contention thread panicked".to_owned())??;
    let (aot_p1, aot_p2) = th_aot
        .join()
        .map_err(|_e| "AOT lock-contention thread panicked".to_owned())??;
    let (rs_p1, rs_p2) = th_rs
        .join()
        .map_err(|_e| "Rust lock-contention thread panicked".to_owned())??;

    assert_eq!(t0_p1.len(), 16);
    assert_eq!(aot_p1.len(), rs_p1.len());
    assert_eq!(t0_p1.len(), rs_p1.len());
    for (idx, ((t0, aot), rs)) in t0_p1
        .iter()
        .zip(aot_p1.iter())
        .zip(rs_p1.iter())
        .enumerate()
    {
        assert_eq!(t0, rs, "Lock Phase 1 resp #{idx}: Tier 0 != Rust reference");
        assert_eq!(aot, rs, "Lock Phase 1 resp #{idx}: AOT != Rust reference");
    }

    // Spot-check key invariants on Phase 1:
    // - #2: PUT /kv/shared_ok under 400 ms SHARED lock -> 200 OK
    assert!(
        aot_p1
            .get(2)
            .is_some_and(|r| r.starts_with(b"HTTP/1.1 200 OK\r\n")),
        "PUT under short SHARED lock must succeed with 200 OK"
    );
    // - #5..=#7: PUT, GET, DELETE under EXCLUSIVE lock -> 503 keep-alive "db busy"
    let expected_503_ka = b"HTTP/1.1 503 Service Unavailable\r\nContent-Type: text/plain\r\nContent-Length: 7\r\nConnection: keep-alive\r\n\r\ndb busy";
    let expected_503_cl = b"HTTP/1.1 503 Service Unavailable\r\nContent-Type: text/plain\r\nContent-Length: 7\r\nConnection: close\r\n\r\ndb busy";
    for idx in 5..=7 {
        assert_eq!(
            aot_p1.get(idx).map(Vec::as_slice),
            Some(expected_503_ka.as_slice()),
            "Phase 1 resp #{idx} under EXCLUSIVE lock must be exact 503 keep-alive"
        );
    }
    // - #8: GET /stats (Connection: close) under EXCLUSIVE lock -> 503 close "db busy"
    assert_eq!(
        aot_p1.get(8).map(Vec::as_slice),
        Some(expected_503_cl.as_slice()),
        "Phase 1 resp #8 under EXCLUSIVE lock must be exact 503 close"
    );
    // - #10: GET /kv/blocked_put after unlock -> 404 Not Found (nothing stored!)
    assert!(
        aot_p1
            .get(10)
            .is_some_and(|r| r.starts_with(b"HTTP/1.1 404 Not Found\r\n")),
        "blocked PUT key must not be stored"
    );
    // - #14: PUT /kv/after_unlock -> 200 OK (service healthy after unlock)
    assert!(
        aot_p1
            .get(14)
            .is_some_and(|r| r.starts_with(b"HTTP/1.1 200 OK\r\n")),
        "PUT after unlock must succeed with 200 OK"
    );

    // Phase 2 (after restart on the SAME DB files): byte-identical across all 3 tiers
    assert_eq!(t0_p2.len(), 5);
    assert_eq!(aot_p2.len(), rs_p2.len());
    assert_eq!(t0_p2.len(), rs_p2.len());
    for (idx, ((t0, aot), rs)) in t0_p2
        .iter()
        .zip(aot_p2.iter())
        .zip(rs_p2.iter())
        .enumerate()
    {
        assert_eq!(t0, rs, "Lock Phase 2 resp #{idx}: Tier 0 != Rust reference");
        assert_eq!(aot, rs, "Lock Phase 2 resp #{idx}: AOT != Rust reference");
    }
    assert!(
        aot_p2
            .first()
            .is_some_and(|r| r.ends_with(b"\r\n\r\nsurvived-shared-lock")),
        "PUT under short SHARED lock must persist across restart"
    );
    assert!(
        aot_p2
            .get(1)
            .is_some_and(|r| r.starts_with(b"HTTP/1.1 404 Not Found\r\n")),
        "blocked PUT key must remain absent after restart"
    );
    assert!(
        aot_p2
            .get(2)
            .is_some_and(|r| r.ends_with(b"\r\n\r\nrecovered")),
        "PUT after unlock must persist across restart"
    );
    assert!(
        aot_p2
            .get(3)
            .is_some_and(|r| r.ends_with(b"\r\n\r\n3 36\n")),
        "persisted /stats after restart mismatch"
    );

    Ok(())
}

// =========================================================================
// AC-3 (`#[ignore]`): Release O(N) Verify + Link + Codegen Scaling Gate
// =========================================================================

fn build_v09_synthetic_multi_module(total_nodes: usize) -> Result<Vec<RulProgram>, String> {
    let lib_nodes = total_nodes / 2;
    let app_nodes = total_nodes.saturating_sub(lib_nodes);

    // Module 0: Columnar Kernel Func + worker Func using ChanTrySend/ChanTryRecv/ChanRecvVal + TaskSelf
    let mut s0 = String::with_capacity(lib_nodes * 56);
    s0.push_str("cap TASK|FFI\n");
    s0.push_str("export region syn.col 0\n");
    s0.push_str("export region syn.buf 1\n");
    s0.push_str("export chan syn.ch 0\n");
    s0.push_str("export func syn::col_sum 0\n");
    s0.push_str("export func syn::worker 1\n");
    s0.push_str("export func syn::ffi_helper 2\n");
    s0.push_str("ffi 0 lib=\"libc.so.6\" sym=\"strlen\" params=ptr_nul ret=i64\n");
    s0.push_str("proof 1 rule=region_decl target=0 lo=0 hi=1024 witness=f64:plain\n");
    s0.push_str("proof 2 rule=region_decl target=1 lo=0 hi=64 witness=u8:plain\n");
    s0.push_str("proof 3 rule=func_sig target=0 lo=1 hi=i64 witness=f64\n");
    s0.push_str("proof 4 rule=func_sig target=1 lo=1 hi=i64 witness=i64\n");
    s0.push_str("proof 5 rule=func_sig target=2 lo=1 hi=i64 witness=i64\n");
    s0.push_str("proof 6 rule=func_region_effect func=0 slot=0 pre=owned post=owned\n");
    s0.push_str("proof 7 rule=func_region_effect func=1 slot=none pre=owned post=owned\n");
    s0.push_str("proof 8 rule=func_region_effect func=2 slot=1 pre=owned post=owned\n");
    s0.push_str("chan 0 cap=16 kind=i64\n");
    // f0: Columnar Kernel Func
    s0.push_str("node $f0 = Func f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0\n");
    s0.push_str("node $cn = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0\n");
    s0.push_str("node $ck = ConstF64 f64x1 fg=1 pol=simd proof=0 tok=pure const=1.5\n");
    s0.push_str("node $cx = RegionColumn f64x4 fg=1 pol=simd proof=0 tok=pure a=0 b=$cn\n");
    s0.push_str("node $cy = Mul f64x4 fg=1 pol=simd proof=0 tok=pure a=$cx b=$ck\n");
    s0.push_str(
        "node $cs = RegionColumnStore f64x4 fg=1 pol=simd proof=0 tok=pure a=0 b=$cn c=$cy\n",
    );
    s0.push_str("node $cr = ReduceSum f64x1 fg=1 pol=simd proof=0 tok=pure a=$cy b=0\n");
    s0.push_str("node $cret = Return f64x1 fg=0 pol=l1 proof=0 tok=pure a=$cr b=0\n");
    s0.push_str("node $fe0 = End f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0\n");
    // f1: Worker Func using ChanTrySend + ChanTryRecv + ChanRecvVal + TaskSelf + ALU chain
    s0.push_str("node $f1 = Func i64x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=0\n");
    s0.push_str("node $x = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0\n");
    s0.push_str("node $c1 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1\n");
    s0.push_str("node $self_h = TaskSelf i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0\n");
    s0.push_str("node $ts = ChanTrySend i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$x\n");
    s0.push_str("node $tr = ChanTryRecv i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0\n");
    s0.push_str("node $rv = ChanRecvVal i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0\n");
    s0.push_str("node $s0 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$self_h b=$ts\n");
    s0.push_str("node $s1 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$tr b=$rv\n");
    s0.push_str("node $seed0 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$s0 b=$s1\n");
    let ops0 = lib_nodes.saturating_sub(30);
    let mut prev = "$seed0".to_owned();
    for k in 0..ops0 {
        let lbl = format!("$a{k}");
        let op = match k % 3 {
            0 => "Add",
            1 => "BitXor",
            _ => "Sub",
        };
        let _ = writeln!(
            s0,
            "node {lbl} = {op} i64x1 fg=0 pol=l1 proof=0 tok=pure a={prev} b=$c1"
        );
        prev = lbl;
    }
    let _ = writeln!(
        s0,
        "node $fe1 = End i64x1 fg=0 pol=l1 proof=0 tok=pure a={prev} b=1"
    );
    // f2: FFI helper Func using FfiBuf + FfiCall (never called by TaskSpawn worker)
    s0.push_str("node $f2 = Func i64x1 fg=0 pol=l1 proof=0 tok=pure a=2 b=0\n");
    s0.push_str("node $fl = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0\n");
    s0.push_str("node $fz = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0\n");
    s0.push_str("node $fls = RegionLease u8x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=0\n");
    s0.push_str("node $fb = FfiBuf i64x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=ptr_nul c=$fz d=$fl\n");
    s0.push_str("node $fc = FfiCall i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$fb c=none d=none\n");
    s0.push_str("node $fue = RegionEndLease u8x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=0\n");
    s0.push_str("node $fe2 = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=$fc b=1\n");
    s0.push_str("output $f2\n");

    // Module 1: Imports region/chan/funcs, mixes FfiBuf/FfiCall, TaskSpawn, TaskJoin, Sys*, Call(col_sum), and ALU chain
    let mut s1 = String::with_capacity(app_nodes * 56);
    s1.push_str("cap FFI|TASK|STDIO|NET|DIVERGE\n");
    s1.push_str("import region syn.col 0\n");
    s1.push_str("import region syn.buf 1\n");
    s1.push_str("import chan syn.ch 0\n");
    s1.push_str("import func syn::col_sum 0\n");
    s1.push_str("import func syn::worker 1\n");
    s1.push_str("import func syn::ffi_helper 2\n");
    s1.push_str("export func syn::main 3\n");
    s1.push_str(
        "ffi 0 lib=\"libsqlite3.so.0\" sym=\"sqlite3_libversion_number\" params=none ret=i64\n",
    );
    s1.push_str("proof 1 rule=region_decl target=0 lo=0 hi=1024 witness=f64:plain\n");
    s1.push_str("proof 2 rule=region_decl target=1 lo=0 hi=64 witness=u8:plain\n");
    s1.push_str("proof 3 rule=func_sig target=0 lo=1 hi=i64 witness=f64\n");
    s1.push_str("proof 4 rule=func_sig target=1 lo=1 hi=i64 witness=i64\n");
    s1.push_str("proof 5 rule=func_sig target=2 lo=1 hi=i64 witness=i64\n");
    s1.push_str("proof 6 rule=func_sig target=3 lo=0 hi=none witness=i64\n");
    s1.push_str("proof 7 rule=func_region_effect func=0 slot=0 pre=owned post=owned\n");
    s1.push_str("proof 8 rule=func_region_effect func=1 slot=none pre=owned post=owned\n");
    s1.push_str("proof 9 rule=func_region_effect func=2 slot=1 pre=owned post=owned\n");
    s1.push_str("proof 10 rule=func_region_effect func=3 slot=0 pre=owned post=owned\n");
    s1.push_str("proof 11 rule=func_region_effect func=3 slot=1 pre=owned post=owned\n");
    s1.push_str("chan 0 cap=16 kind=i64\n");
    s1.push_str("node $f3 = Func i64x1 fg=0 pol=l1 proof=0 tok=pure a=3 b=0\n");
    s1.push_str("node $z = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=0\n");
    s1.push_str("node $one = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=1\n");
    s1.push_str("node $n8 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=8\n");
    s1.push_str("node $c3 = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=3\n");
    s1.push_str("node $cpus = SysCpuCount i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0\n");
    s1.push_str("node $ep = SysEpollCreate i64x1 fg=0 pol=l1 proof=0 tok=pure a=$z b=0\n");
    s1.push_str("node $ev = SysEventfd i64x1 fg=0 pol=l1 proof=0 tok=pure a=$z b=$z\n");
    s1.push_str("node $be = ChanBindEventfd i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$ev\n");
    s1.push_str("node $ca = CallArg i64x1 fg=0 pol=l1 proof=0 tok=pure a=$one b=$one\n");
    s1.push_str("node $ec = SysEpollCtl i64x1 fg=0 pol=l1 proof=0 tok=pure a=$ep b=$one c=$ev\n");
    s1.push_str("node $th = TaskSpawn i64x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=$cpus c=none\n");
    s1.push_str("node $tj = TaskJoin i64x1 fg=0 pol=l1 proof=0 tok=pure a=$th b=0\n");
    s1.push_str("node $cc = ChanClose i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0\n");
    s1.push_str("node $ce1 = SysClose i64x1 fg=0 pol=l1 proof=0 tok=pure a=$ev b=0\n");
    s1.push_str("node $ce2 = SysClose i64x1 fg=0 pol=l1 proof=0 tok=pure a=$ep b=0\n");
    s1.push_str("node $rn0 = RegionNew f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$n8\n");
    s1.push_str("node $rn1 = RegionNew u8x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=$n8\n");
    s1.push_str("node $csum = Call f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$n8 c=none\n");
    s1.push_str("node $csum_i = Cast i64x1 fg=0 pol=l1 proof=0 tok=pure a=$csum b=0\n");
    s1.push_str(
        "node $ffv = FfiCall i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=none c=none d=none\n",
    );
    s1.push_str("node $ffh = Call i64x1 fg=0 pol=l1 proof=0 tok=pure a=2 b=$one c=none\n");
    s1.push_str("node $m0 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$be b=$ec\n");
    s1.push_str("node $m1 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$tj b=$cc\n");
    s1.push_str("node $m2 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$ce1 b=$ce2\n");
    s1.push_str("node $m3 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$m0 b=$m1\n");
    s1.push_str("node $m4 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$m2 b=$csum_i\n");
    s1.push_str("node $m5 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$ffv b=$ffh\n");
    s1.push_str("node $m6 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$m3 b=$m4\n");
    s1.push_str("node $seed = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$m6 b=$m5\n");
    let ops1 = app_nodes.saturating_sub(32);
    let mut prev1 = "$seed".to_owned();
    for k in 0..ops1 {
        let lbl = format!("$b{k}");
        let op = match k % 3 {
            0 => "Add",
            1 => "Sub",
            _ => "BitXor",
        };
        let _ = writeln!(
            s1,
            "node {lbl} = {op} i64x1 fg=0 pol=l1 proof=0 tok=pure a={prev1} b=$c3"
        );
        prev1 = lbl;
    }
    let _ = writeln!(
        s1,
        "node $ex = SysExit i64x1 fg=0 pol=l1 proof=0 tok=pure a={prev1} b=0"
    );
    s1.push_str("node $fe3 = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0\n");
    s1.push_str("output $f3\n");

    let m0 = assemble_rul(&s0).map_err(|e| format!("assemble v09 syn m0 ({total_nodes}): {e}"))?;
    let m1 = assemble_rul(&s1).map_err(|e| format!("assemble v09 syn m1 ({total_nodes}): {e}"))?;
    Ok(vec![m0, m1])
}

#[test]
#[ignore = "AC-3 release linearity gate; run with cargo test --release test_v09_linear_verify_link_codegen -- --ignored --nocapture --test-threads=1"]
fn test_v09_linear_verify_link_codegen() -> Result<(), String> {
    let m_io = load_and_verify_module("stdlib/io.rul")?;
    let m_http = load_and_verify_module("stdlib/http.rul")?;
    let m_sqlite = load_and_verify_module("stdlib/sqlite.rul")?;
    let m_svc = load_and_verify_module("perf/v0_9_exit/sqlite_service.rul")?;

    let syn_6k = build_v09_synthetic_multi_module(6_000)?;
    let syn_60k = build_v09_synthetic_multi_module(60_000)?;

    let syn_cap = CAP_FFI | CAP_TASK | CAP_STDIO | CAP_NET | CAP_DIVERGE;
    let cases: [(&str, &str, u64, Vec<RulProgram>); 3] = [
        (
            "sqlite_svc",
            "sqlite_svc::main",
            V09_SQLITE_SVC_CAP,
            vec![m_io, m_http, m_sqlite, m_svc],
        ),
        ("stress_6k", "syn::main", syn_cap, syn_6k),
        ("stress_60k", "syn::main", syn_cap, syn_60k),
    ];

    println!(
        "\n{:<12} {:>8} {:>12} {:>12} {:>12} {:>10} {:>10}",
        "Program", "Nodes", "Verify (ns)", "Link (ns)", "Codegen (ns)", "cg ns/node", "ELF64 (B)"
    );
    println!("{}", "-".repeat(84));

    let mut svc_elf_bytes = 0usize;
    let mut svc_best_cg = 0u64;
    let mut v_6k = 0u64;
    let mut l_6k = 0u64;
    let mut c_6k = 0u64;
    let mut v_60k = 0u64;
    let mut l_60k = 0u64;
    let mut c_60k = 0u64;
    let mut cg_60k_per_node = 0.0f64;

    for (name, entry, cap, mods) in &cases {
        let mut best_verify = u64::MAX;
        let mut best_link = u64::MAX;
        let mut best_cg = u64::MAX;
        let mut elf_bytes = 0usize;
        let mut linked_prog: Option<RulProgram> = None;

        for _ in 0..5 {
            let tv0 = Instant::now();
            for m in mods {
                verify_module(m).map_err(|e| format!("{name} verify_module: {e}"))?;
            }
            let v_ns = u64::try_from(tv0.elapsed().as_nanos()).unwrap_or(u64::MAX);
            best_verify = best_verify.min(v_ns);

            let tl0 = Instant::now();
            let rep = link_modules(
                mods,
                &LinkOptions {
                    entry_export: Some((*entry).to_owned()),
                    capability_mask: Some(*cap),
                },
            )
            .map_err(|e| format!("{name} link: {e}"))?;
            let l_ns = u64::try_from(tl0.elapsed().as_nanos()).unwrap_or(u64::MAX);
            best_link = best_link.min(l_ns);
            linked_prog = Some(rep.program);
        }

        let prog = linked_prog.ok_or_else(|| format!("{name}: missing linked program"))?;
        for _ in 0..25 {
            let (_, cg_rep) =
                compile_to_elf64_bytes(&prog).map_err(|e| format!("{name} codegen: {e}"))?;
            best_cg = best_cg.min(cg_rep.codegen_ns);
            elf_bytes = cg_rep.elf_bytes;
        }

        let nodes = prog.nodes.len() as u64;
        let cg_ns_per_node = (best_cg as f64) / (nodes.max(1) as f64);
        println!(
            "{name:<12} {nodes:>8} {best_verify:>12} {best_link:>12} {best_cg:>12} {cg_ns_per_node:>9.2} {elf_bytes:>10}"
        );

        if *name == "sqlite_svc" {
            svc_elf_bytes = elf_bytes;
            svc_best_cg = best_cg;
        } else if *name == "stress_6k" {
            v_6k = best_verify;
            l_6k = best_link;
            c_6k = best_cg;
        } else if *name == "stress_60k" {
            v_60k = best_verify;
            l_60k = best_link;
            c_60k = best_cg;
            cg_60k_per_node = cg_ns_per_node;
        }
    }

    let rv = (v_60k as f64) / (v_6k.max(1) as f64);
    let rl = (l_60k as f64) / (l_6k.max(1) as f64);
    let rc = (c_60k as f64) / (c_6k.max(1) as f64);
    println!("\n60k / 6k scaling ratios (limit <= 15.0x):");
    println!("  verify_module : {rv:.2}x ({v_60k} ns / {v_6k} ns)");
    println!("  link_modules  : {rl:.2}x ({l_60k} ns / {l_6k} ns)");
    println!("  AOT codegen   : {rc:.2}x ({c_60k} ns / {c_6k} ns)");

    let max_bin_bytes: usize = if cfg!(any(target_os = "macos", target_os = "windows")) {
        131_072
    } else {
        98_304 // 64 KiB base + Linux io_uring runtime bundle
    };
    let mut failures = Vec::new();
    if svc_elf_bytes > max_bin_bytes {
        failures.push(format!(
            "sqlite_service dynamic binary {svc_elf_bytes} B > {max_bin_bytes} B"
        ));
    }
    if svc_best_cg >= 1_000_000 {
        failures.push(format!(
            "sqlite_service AOT codegen {svc_best_cg} ns >= 1,000,000 ns (1.0 ms)"
        ));
    }
    if cg_60k_per_node > 50.0 {
        failures.push(format!(
            "stress_60k AOT codegen {cg_60k_per_node:.2} ns/node > 50.0 ns/node"
        ));
    }
    if rv > 15.0 {
        failures.push(format!("verify_module 60k/6k ratio {rv:.2}x > 15.0x"));
    }
    if rl > 15.0 {
        failures.push(format!("link_modules 60k/6k ratio {rl:.2}x > 15.0x"));
    }
    if rc > 15.0 {
        failures.push(format!("AOT codegen 60k/6k ratio {rc:.2}x > 15.0x"));
    }
    assert!(
        failures.is_empty(),
        "AC-3 release linearity gate failed:\n  - {}",
        failures.join("\n  - ")
    );
    Ok(())
}

// =========================================================================
// AC-4: Normative `docs/rul_spec_v0.md` 105-Opcode & v0.9 Spec Consistency
// =========================================================================

#[test]
fn test_v09_spec_opcode_catalog_consistency() -> Result<(), String> {
    let spec_path = repo_root().join("docs/rul_spec_v0.md");
    let spec =
        fs::read_to_string(&spec_path).map_err(|e| format!("read {}: {e}", spec_path.display()))?;

    // 1. All 105 opcodes (0x01..=0x92)
    let mut opcodes: Vec<(u8, Opcode)> = Vec::new();
    for raw in 0u8..=u8::MAX {
        if let Ok(op) = Opcode::from_u8(raw) {
            opcodes.push((raw, op));
        }
    }
    assert_eq!(opcodes.len(), 105, "expected 105 opcodes in v0.9 ISA");
    let mut missing_ops = Vec::new();
    for (raw, op) in &opcodes {
        let needle = format!("`0x{raw:02X}` `{op:?}`");
        if !spec.contains(&needle) {
            missing_ops.push(needle);
        }
    }
    assert!(
        missing_ops.is_empty(),
        "docs/rul_spec_v0.md missing opcodes: {missing_ops:?}"
    );

    // 2. All 13 ProofRuleKinds
    let proof_kinds: [(u16, ProofRuleKind); 13] = [
        (1, ProofRuleKind::SliceBounds),
        (2, ProofRuleKind::GatherIndexInBounds),
        (3, ProofRuleKind::BlockSig),
        (4, ProofRuleKind::LoopBound),
        (5, ProofRuleKind::FuncSig),
        (6, ProofRuleKind::RegionDecl),
        (7, ProofRuleKind::RegionIndexInBounds),
        (8, ProofRuleKind::FuncRegionEffect),
        (9, ProofRuleKind::ConstDataSeg),
        (10, ProofRuleKind::ConstDataInBounds),
        (11, ProofRuleKind::BrTableSpec),
        (12, ProofRuleKind::CallTable),
        (13, ProofRuleKind::ChanDecl),
    ];
    for (disc, kind) in proof_kinds {
        assert_eq!(kind as u16, disc);
        let needle = format!("`{disc} = {kind:?}`");
        assert!(
            spec.contains(&needle),
            "docs/rul_spec_v0.md missing ProofRuleKind {needle}"
        );
    }

    // 3. Required v0.4..v0.9 normative headings & Section 5c
    let required_headings = [
        "## 1. Scope & Architectural Invariants",
        "## 2. Binary Layout of `.rl`",
        "### 2.1. `RulHeader` (64 bytes)",
        "### 2.2. `ArenaDescriptor` (16 bytes)",
        "### 2.3. `ProofEntry` (16 bytes",
        "### 2.4. 128-Bit `NodeFrame` Instruction Layout (16 bytes)",
        "### 2.5. Section 5a (`const_data`) Layout & Validation Rules",
        "### 2.6. Section 5b (`link_meta`) Canonical Symbol Table (`RLMK` v1)",
        "### 2.7. Section 5c (`ffi_meta`) Foreign-Function Import Table (`RLFF` v1)",
        "## 3. Single-Pass $O(N)$ Linear Verification, Ownership, Cost & Linking Rules",
        "## 4. 3-Tier Execution Engine, Direct `ELF64` AOT, Stdlib & Exit Programs",
    ];
    for h in required_headings {
        assert!(
            spec.contains(h),
            "docs/rul_spec_v0.md missing normative heading: {h}"
        );
    }

    // 4. Required v0.9 terms
    let required_v09_terms = [
        "v0.9.0",
        "105-Opcode",
        "CAP_FFI = 0x400",
        "RLFF",
        "FfiBuf",
        "FfiCall",
        "RUL-E",
        "repair_hint",
        "stdlib/sqlite.rul",
        "sqlite_service",
        "0x548",
        "Rul-50",
        "pass@1",
        "pass@2",
    ];
    for term in required_v09_terms {
        assert!(
            spec.contains(term),
            "docs/rul_spec_v0.md missing required v0.9 detail: {term}"
        );
    }

    // 5. Verify docs/RUL_50_BENCHMARK_V0_9.md, ROADMAP.md, and CHANGELOG.md exist and record v0.9.0
    let bench_md = fs::read_to_string(repo_root().join("docs/RUL_50_BENCHMARK_V0_9.md"))
        .map_err(|e| format!("read docs/RUL_50_BENCHMARK_V0_9.md: {e}"))?;
    assert!(bench_md.contains("pass@1") && bench_md.contains("pass@2"));
    assert!(bench_md.contains("RUL50-01") && bench_md.contains("RUL50-50"));

    let roadmap = fs::read_to_string(repo_root().join("ROADMAP.md"))
        .map_err(|e| format!("read ROADMAP.md: {e}"))?;
    assert!(roadmap.contains("v0-9-sqlite-rul50-exit-4"));

    let changelog = fs::read_to_string(repo_root().join("CHANGELOG.md"))
        .map_err(|e| format!("read CHANGELOG.md: {e}"))?;
    assert!(changelog.contains("0.9.0"));

    Ok(())
}
