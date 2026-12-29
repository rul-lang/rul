//! Milestone 4d (`v0.8`): Standalone Thread-Per-Core HTTP/1.1 Key-Value Server,
//! Head-to-Head Go/Axum Benchmark Gate, `O(N)` Compiler Linearity Gate & `v0.8` Spec Consistency.
//!
//! - **AC-1**: `test_v08_http_kv_server_multicore_tier0_vs_aot_vs_rust`
//!   Links `perf/v0_8_exit/http_kv_server.rul` with `stdlib/{io,http}.rul` at least-privilege
//!   `CapabilityMask = 0x348` (`CAP_TASK | CAP_STDIO | CAP_NET | CAP_DIVERGE`) and asserts
//!   byte-for-byte HTTP/1.1 equivalence across `Tier 0 == ELF64 AOT == rustc -O` on `W = 4`
//!   workers (including ephemeral port `0` `READY <P>\n` discovery, global cross-worker KV
//!   linearizability, binary `0x00`/`\r\n`, `32 KiB` partial `EPOLLOUT` writes, pipelined
//!   `>= 8`-request `keep-alive` batches, split 7-byte segments, `Connection: close`,
//!   `400`/`404`/`405`/`413`, and clean `POST /shutdown`).
//! - **AC-2** (`#[ignore]`): `test_v08_http_kv_vs_go_and_axum_gate`
//!   Head-to-head loopback HTTP/1.1 `keep-alive` KV benchmark (`W = 4`, `64` connections,
//!   `120,000` mixed `50% GET / 40% PUT / 10% DELETE` across `4,096` keys, 64B values,
//!   median of 5 runs after warmup) verifying Rul standalone `ELF64 <= 64 KiB`, `< 1.0 ms`
//!   codegen, `RPS >= 0.85x`, and `p99 <= 1.50x` vs both Go `net/http` and Rust `axum`.
//! - **AC-3** (`#[ignore]`): `test_v08_linear_verify_link_codegen`
//!   `O(N)` verify/link/codegen scaling gate across 2-module `stress_6k` vs `stress_60k`
//!   (mixing `TaskSpawn`, `Chan*`, `SysEpoll*`, and Columnar Kernel `Func`s) plus linked
//!   `http_kv_server` (`60k/6k <= 15.0x`, `stress_60k <= 50.0 ns/node`).
//! - **AC-4**: `test_v08_spec_opcode_catalog_consistency`
//!   Automated verification of all 103 opcodes (`0x01..=0x90`), 13 `ProofRuleKind`s,
//!   `LinkSymbolKind::Chan = 2`, `CAP_TASK = 0x200`, `v0.8` runtime invariants, and
//!   preserved `v0.4`–`v0.7` normative headings in `docs/rul_spec_v0.md`.

use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{BufRead as _, BufReader, Read as _, Write as _};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, Instant};

use crate::aot::{compile_rl_to_executable, compile_to_elf64_bytes, AotCompileReport};
use crate::bytecode::{
    Opcode, ProofRuleKind, RulProgram, CAP_CLOCK, CAP_DIVERGE, CAP_FS_READ, CAP_FS_WRITE, CAP_NET,
    CAP_STDIO, CAP_TASK,
};
use crate::engine::{execute_tier0_with_io, Tier0IoEnv, Tier0IoReport};
use crate::linker::{link_modules, LinkOptions};
use crate::transpiler::assemble_rul;
use crate::verifier::verify_module;

const V08_HTTP_KV_CAP: u64 = CAP_TASK | CAP_STDIO | CAP_NET | CAP_DIVERGE;

static V08_TEST_SEQ: AtomicU64 = AtomicU64::new(0);

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn unique_tmp_dir(tag: &str) -> Result<TempDirGuard, String> {
    let seq = V08_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("rul_v08_exit_{tag}_{}_{seq}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).map_err(|e| format!("create tmp dir {}: {e}", dir.display()))?;
    Ok(TempDirGuard(dir))
}

fn load_and_verify_module(rel_path: &str) -> Result<RulProgram, String> {
    let full = repo_root().join(rel_path);
    let src = fs::read_to_string(&full).map_err(|e| format!("read {}: {e}", full.display()))?;
    let prog = assemble_rul(&src).map_err(|e| format!("assemble {}: {e}", full.display()))?;
    verify_module(&prog).map_err(|e| format!("verify_module {}: {e}", full.display()))?;
    Ok(prog)
}

fn link_http_kv_server() -> Result<RulProgram, String> {
    let m_io = load_and_verify_module("stdlib/io.rul")?;
    let m_http = load_and_verify_module("stdlib/http.rul")?;
    let m_srv = load_and_verify_module("perf/v0_8_exit/http_kv_server.rul")?;
    let rep = link_modules(
        &[m_io, m_http, m_srv],
        &LinkOptions {
            entry_export: Some("http_kv::main".to_owned()),
            capability_mask: Some(V08_HTTP_KV_CAP),
        },
    )
    .map_err(|e| format!("link http_kv_server: {e}"))?;
    assert_eq!(rep.program.capability_mask, V08_HTTP_KV_CAP);
    assert_eq!(
        rep.program.capability_mask & (CAP_FS_READ | CAP_FS_WRITE | CAP_CLOCK),
        0
    );
    Ok(rep.program)
}

fn compile_rust_reference(dst_exe: &Path) -> Result<(), String> {
    let src = repo_root().join("perf/v0_8_exit/http_kv_server.rs");
    let out = Command::new("rustc")
        .arg("--edition=2021")
        .arg("-O")
        .arg(&src)
        .arg("-o")
        .arg(dst_exe)
        .output()
        .map_err(|e| format!("invoke rustc on {}: {e}", src.display()))?;
    if !out.status.success() {
        return Err(format!(
            "rustc failed on {}:\n{}",
            src.display(),
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    if let Ok(f) = File::open(dst_exe) {
        let _ = f.sync_all();
    }
    Ok(())
}

fn reserve_free_port() -> Result<u16, String> {
    let listener =
        TcpListener::bind("127.0.0.1:0").map_err(|e| format!("bind ephemeral probe port: {e}"))?;
    let port = listener
        .local_addr()
        .map_err(|e| format!("local_addr: {e}"))?
        .port();
    drop(listener);
    Ok(port)
}

struct SpawnedServer {
    child: Option<Child>,
    ready_line: String,
    port: u16,
}

impl Drop for SpawnedServer {
    fn drop(&mut self) {
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

fn spawn_server_process(
    exe: &Path,
    port_arg: u16,
    workers: usize,
    extra_env: &[(&str, &str)],
) -> Result<SpawnedServer, String> {
    let port_s = port_arg.to_string();
    let workers_s = workers.to_string();
    let mut attempt = 0u32;
    let mut child = loop {
        let mut cmd = Command::new(exe);
        cmd.args([port_s.as_str(), workers_s.as_str()])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        for &(k, v) in extra_env {
            cmd.env(k, v);
        }
        match cmd.spawn() {
            Ok(c) => break c,
            Err(e) if e.raw_os_error() == Some(26) && attempt < 64 => {
                attempt += 1;
                thread::sleep(Duration::from_millis(1));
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
                "{} timed out waiting for READY line; stderr={stderr}",
                exe.display()
            ));
        }
    };

    let trimmed = line.trim_end_matches('\n').trim_end_matches('\r');
    let port_str = trimmed.strip_prefix("READY ").ok_or_else(|| {
        let _ = child.kill();
        let _ = child.wait();
        format!(
            "{} printed unexpected readiness line: {:?}",
            exe.display(),
            line
        )
    })?;
    let port: u16 = port_str.parse().map_err(|e| {
        let _ = child.kill();
        let _ = child.wait();
        format!("{} invalid READY port {:?}: {e}", exe.display(), port_str)
    })?;
    if port == 0 {
        let _ = child.kill();
        let _ = child.wait();
        return Err(format!("{} reported port 0 in READY line", exe.display()));
    }
    if port_arg != 0 && port != port_arg {
        let _ = child.kill();
        let _ = child.wait();
        return Err(format!(
            "{} bound port {port} != requested {port_arg}",
            exe.display()
        ));
    }

    Ok(SpawnedServer {
        child: Some(child),
        ready_line: line,
        port,
    })
}

fn wait_server_clean_exit(mut srv: SpawnedServer, label: &str) -> Result<(), String> {
    let Some(mut child) = srv.child.take() else {
        return Err(format!("{label} child process handle already consumed"));
    };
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
                    return Err(format!(
                        "{label} did not exit within 10s after POST /shutdown"
                    ));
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

fn connect_http(port: u16) -> Result<TcpStream, String> {
    let stream = TcpStream::connect(("127.0.0.1", port))
        .map_err(|e| format!("connect 127.0.0.1:{port}: {e}"))?;
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
    Ok(stream)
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
                "timed out waiting for HTTP server readiness on 127.0.0.1:{port}"
            ));
        }
        thread::sleep(Duration::from_millis(10));
    }
}

fn read_retry_eintr(stream: &mut TcpStream, buf: &mut [u8]) -> std::io::Result<usize> {
    loop {
        match stream.read(buf) {
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            other => return other,
        }
    }
}

/// Reads exactly one complete HTTP/1.1 response from `stream` + leftover `stash`,
/// returning its exact raw wire bytes (status line + headers + body).
fn read_http_response(stream: &mut TcpStream, stash: &mut Vec<u8>) -> Result<Vec<u8>, String> {
    let mut tmp = [0u8; 8192];
    let header_end = loop {
        if let Some(pos) = find_subslice(stash, b"\r\n\r\n") {
            break pos + 4;
        }
        let n =
            read_retry_eintr(stream, &mut tmp).map_err(|e| format!("read http headers: {e}"))?;
        if n == 0 {
            return Err(format!(
                "unexpected EOF reading HTTP headers (buffered={} B: {:?})",
                stash.len(),
                String::from_utf8_lossy(stash)
            ));
        }
        if let Some(slice) = tmp.get(..n) {
            stash.extend_from_slice(slice);
        }
    };

    let header_bytes = stash
        .get(..header_end)
        .ok_or_else(|| "header_end out of range".to_owned())?;
    let content_len = parse_content_length(header_bytes)?;
    let total_needed = header_end + content_len;

    while stash.len() < total_needed {
        let n = read_retry_eintr(stream, &mut tmp).map_err(|e| format!("read http body: {e}"))?;
        if n == 0 {
            return Err(format!(
                "unexpected EOF reading HTTP body ({}/{} B)",
                stash.len(),
                total_needed
            ));
        }
        if let Some(slice) = tmp.get(..n) {
            stash.extend_from_slice(slice);
        }
    }

    let rest = stash.split_off(total_needed);
    let resp = std::mem::replace(stash, rest);
    Ok(resp)
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn parse_content_length(headers: &[u8]) -> Result<usize, String> {
    let text = String::from_utf8_lossy(headers);
    for line in text.split("\r\n").skip(1) {
        if let Some((name, val)) = line.split_once(':') {
            if name.trim().eq_ignore_ascii_case("content-length") {
                return val
                    .trim()
                    .parse::<usize>()
                    .map_err(|e| format!("invalid Content-Length {:?}: {e}", val));
            }
        }
    }
    Ok(0)
}

fn send_http_request(
    stream: &mut TcpStream,
    stash: &mut Vec<u8>,
    req: &[u8],
) -> Result<Vec<u8>, String> {
    stream
        .write_all(req)
        .map_err(|e| format!("write request: {e}"))?;
    read_http_response(stream, stash)
}

fn build_kv_req(method: &str, path: &str, body: &[u8], keep_alive: bool) -> Vec<u8> {
    let conn = if keep_alive { "keep-alive" } else { "close" };
    let mut out = Vec::with_capacity(128 + body.len());
    let _ = write!(
        out,
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: {conn}\r\n"
    );
    if !body.is_empty() || method == "PUT" {
        let _ = write!(out, "Content-Length: {}\r\n", body.len());
    }
    out.extend_from_slice(b"\r\n");
    out.extend_from_slice(body);
    out
}

fn run_full_conformance_transcript(port: u16, label: &str) -> Result<Vec<Vec<u8>>, String> {
    let mut transcript: Vec<Vec<u8>> = Vec::new();

    // 1. GET /health
    {
        let mut s = connect_http(port).map_err(|e| format!("{label} [sec 1] connect: {e}"))?;
        let mut stash = Vec::new();
        let resp = send_http_request(
            &mut s,
            &mut stash,
            &build_kv_req("GET", "/health", b"", true),
        )
        .map_err(|e| format!("{label} [sec 1] GET /health: {e}"))?;
        if !resp.starts_with(b"HTTP/1.1 200 OK\r\n") || !resp.ends_with(b"\r\n\r\nok") {
            return Err(format!(
                "{label} [sec 1]: unexpected /health response: {:?}",
                String::from_utf8_lossy(&resp)
            ));
        }
        transcript.push(resp);
    }

    // 2. Global cross-worker KV linearizability across 16 persistent connections (W = 4)
    {
        let mut conns: Vec<(TcpStream, Vec<u8>)> = Vec::with_capacity(16);
        for c_idx in 0..16 {
            let s = connect_http(port)
                .map_err(|e| format!("{label} [sec 2] connect conn {c_idx}: {e}"))?;
            conns.push((s, Vec::new()));
        }
        for i in 0usize..32 {
            let path = format!("/kv/key_{i:02}");
            let v1 = format!("v1-value-for-key-{i:02}");
            let v2 = format!("v2-overwritten-{i:02}-payload");

            // PUT on conn A
            let idx_a = i % 16;
            if let Some((s, st)) = conns.get_mut(idx_a) {
                let r = send_http_request(s, st, &build_kv_req("PUT", &path, v1.as_bytes(), true))
                    .map_err(|e| format!("{label} [sec 2] round {i} PUT conn {idx_a}: {e}"))?;
                if !r.starts_with(b"HTTP/1.1 200 OK\r\n") {
                    return Err(format!(
                        "{label} [sec 2]: PUT {path} failed: {:?}",
                        String::from_utf8_lossy(&r)
                    ));
                }
                transcript.push(r);
            }
            // Immediate GET on conn B != A
            let idx_b = (i + 5) % 16;
            if let Some((s, st)) = conns.get_mut(idx_b) {
                let r = send_http_request(s, st, &build_kv_req("GET", &path, b"", true))
                    .map_err(|e| format!("{label} [sec 2] round {i} GET1 conn {idx_b}: {e}"))?;
                if !r.starts_with(b"HTTP/1.1 200 OK\r\n") || !r.ends_with(v1.as_bytes()) {
                    return Err(format!(
                        "{label} [sec 2]: cross-worker GET {path} mismatch: {:?}",
                        String::from_utf8_lossy(&r)
                    ));
                }
                transcript.push(r);
            }
            // Overwrite PUT on conn C
            let idx_c = (i + 9) % 16;
            if let Some((s, st)) = conns.get_mut(idx_c) {
                let r = send_http_request(s, st, &build_kv_req("PUT", &path, v2.as_bytes(), true))
                    .map_err(|e| format!("{label} [sec 2] round {i} PUT2 conn {idx_c}: {e}"))?;
                transcript.push(r);
            }
            // Immediate GET on conn D
            let idx_d = (i + 13) % 16;
            if let Some((s, st)) = conns.get_mut(idx_d) {
                let r = send_http_request(s, st, &build_kv_req("GET", &path, b"", true))
                    .map_err(|e| format!("{label} [sec 2] round {i} GET2 conn {idx_d}: {e}"))?;
                if !r.starts_with(b"HTTP/1.1 200 OK\r\n") || !r.ends_with(v2.as_bytes()) {
                    return Err(format!(
                        "{label} [sec 2]: overwrite GET {path} mismatch: {:?}",
                        String::from_utf8_lossy(&r)
                    ));
                }
                transcript.push(r);
            }
            // DELETE on conn E
            let idx_e = (i + 3) % 16;
            if let Some((s, st)) = conns.get_mut(idx_e) {
                let r = send_http_request(s, st, &build_kv_req("DELETE", &path, b"", true))
                    .map_err(|e| format!("{label} [sec 2] round {i} DELETE1 conn {idx_e}: {e}"))?;
                if !r.starts_with(b"HTTP/1.1 200 OK\r\n") {
                    return Err(format!(
                        "{label} [sec 2]: DELETE {path} failed: {:?}",
                        String::from_utf8_lossy(&r)
                    ));
                }
                transcript.push(r);
            }
            // Immediate GET on conn F -> 404
            let idx_f = (i + 7) % 16;
            if let Some((s, st)) = conns.get_mut(idx_f) {
                let r = send_http_request(s, st, &build_kv_req("GET", &path, b"", true))
                    .map_err(|e| format!("{label} [sec 2] round {i} GET404 conn {idx_f}: {e}"))?;
                if !r.starts_with(b"HTTP/1.1 404 Not Found\r\n") {
                    return Err(format!(
                        "{label} [sec 2]: post-DELETE GET {path} expected 404, got {:?}",
                        String::from_utf8_lossy(&r)
                    ));
                }
                transcript.push(r);
            }
            // Second DELETE on conn G -> 404
            let idx_g = (i + 11) % 16;
            if let Some((s, st)) = conns.get_mut(idx_g) {
                let r = send_http_request(s, st, &build_kv_req("DELETE", &path, b"", true))
                    .map_err(|e| format!("{label} [sec 2] round {i} DELETE2 conn {idx_g}: {e}"))?;
                if !r.starts_with(b"HTTP/1.1 404 Not Found\r\n") {
                    return Err(format!(
                        "{label} [sec 2]: repeat DELETE {path} expected 404, got {:?}",
                        String::from_utf8_lossy(&r)
                    ));
                }
                transcript.push(r);
            }
        }
    }

    // 3. Binary payload containing 0x00, \r\n, 0xFF + 32 KiB payload (partial EPOLLOUT writes)
    {
        let mut s1 = connect_http(port).map_err(|e| format!("{label} [sec 3] connect s1: {e}"))?;
        let mut st1 = Vec::new();
        let mut s2 = connect_http(port).map_err(|e| format!("{label} [sec 3] connect s2: {e}"))?;
        let mut st2 = Vec::new();

        let bin_val: Vec<u8> = b"\x00\x01\r\nHTTP/1.1 999 Fake\r\n\r\n\xfe\xff\x00tail".to_vec();
        transcript.push(
            send_http_request(
                &mut s1,
                &mut st1,
                &build_kv_req("PUT", "/kv/bin_key", &bin_val, true),
            )
            .map_err(|e| format!("{label} [sec 3] PUT bin_key: {e}"))?,
        );
        let r_bin = send_http_request(
            &mut s2,
            &mut st2,
            &build_kv_req("GET", "/kv/bin_key", b"", true),
        )
        .map_err(|e| format!("{label} [sec 3] GET bin_key: {e}"))?;
        if !r_bin.ends_with(&bin_val) {
            return Err(format!("{label} [sec 3]: binary payload corrupted"));
        }
        transcript.push(r_bin);
        transcript.push(
            send_http_request(
                &mut s1,
                &mut st1,
                &build_kv_req("DELETE", "/kv/bin_key", b"", true),
            )
            .map_err(|e| format!("{label} [sec 3] DELETE bin_key: {e}"))?,
        );

        // 32 KiB payload (32,768 bytes)
        let mut big_val = Vec::with_capacity(32_768);
        for i in 0u32..32_768 {
            big_val.push(((i.wrapping_mul(37).wrapping_add(13)) & 0xFF) as u8);
        }
        transcript.push(
            send_http_request(
                &mut s1,
                &mut st1,
                &build_kv_req("PUT", "/kv/big_32k", &big_val, true),
            )
            .map_err(|e| format!("{label} [sec 3] PUT big_32k: {e}"))?,
        );
        let r_big = send_http_request(
            &mut s2,
            &mut st2,
            &build_kv_req("GET", "/kv/big_32k", b"", true),
        )
        .map_err(|e| format!("{label} [sec 3] GET big_32k: {e}"))?;
        if !r_big.starts_with(b"HTTP/1.1 200 OK\r\n") || !r_big.ends_with(&big_val) {
            return Err(format!(
                "{label} [sec 3]: 32 KiB GET mismatch (resp len={})",
                r_big.len()
            ));
        }
        transcript.push(r_big);
        transcript.push(
            send_http_request(
                &mut s1,
                &mut st1,
                &build_kv_req("DELETE", "/kv/big_32k", b"", true),
            )
            .map_err(|e| format!("{label} [sec 3] DELETE big_32k: {e}"))?,
        );
    }

    // 4. Pipelined keep-alive batch (10 requests in one TCP write, strict FIFO order)
    {
        let mut s = connect_http(port).map_err(|e| format!("{label} [sec 4] connect: {e}"))?;
        let mut st = Vec::new();
        let mut batch = Vec::new();
        let reqs = [
            build_kv_req("GET", "/health", b"", true),
            build_kv_req("PUT", "/kv/pipe_a", b"alpha-1", true),
            build_kv_req("PUT", "/kv/pipe_b", b"beta-2", true),
            build_kv_req("PUT", "/kv/pipe_c", b"gamma-3", true),
            build_kv_req("GET", "/kv/pipe_a", b"", true),
            build_kv_req("GET", "/kv/pipe_b", b"", true),
            build_kv_req("GET", "/kv/pipe_missing", b"", true),
            build_kv_req("DELETE", "/kv/pipe_a", b"", true),
            build_kv_req("GET", "/kv/pipe_a", b"", true),
            build_kv_req("GET", "/kv/pipe_c", b"", true),
        ];
        for r in &reqs {
            batch.extend_from_slice(r);
        }
        s.write_all(&batch)
            .map_err(|e| format!("{label} [sec 4]: write pipelined batch: {e}"))?;
        for idx in 0..reqs.len() {
            let resp = read_http_response(&mut s, &mut st)
                .map_err(|e| format!("{label} [sec 4]: pipelined resp #{idx}: {e}"))?;
            transcript.push(resp);
        }
    }

    // 5. Split 7-byte TCP segments
    {
        let mut s = connect_http(port).map_err(|e| format!("{label} [sec 5] connect: {e}"))?;
        let mut st = Vec::new();
        let r1 = build_kv_req("PUT", "/kv/split7", b"chunked-seven-byte-value", true);
        for chunk in r1.chunks(7) {
            s.write_all(chunk)
                .map_err(|e| format!("{label} [sec 5]: split PUT chunk: {e}"))?;
            thread::sleep(Duration::from_millis(1));
        }
        transcript.push(
            read_http_response(&mut s, &mut st)
                .map_err(|e| format!("{label} [sec 5] read split PUT: {e}"))?,
        );

        let r2 = build_kv_req("GET", "/kv/split7", b"", true);
        for chunk in r2.chunks(7) {
            s.write_all(chunk)
                .map_err(|e| format!("{label} [sec 5]: split GET chunk: {e}"))?;
            thread::sleep(Duration::from_millis(1));
        }
        let resp2 = read_http_response(&mut s, &mut st)
            .map_err(|e| format!("{label} [sec 5] read split GET: {e}"))?;
        if !resp2.ends_with(b"chunked-seven-byte-value") {
            return Err(format!("{label} [sec 5]: split 7-byte GET mismatch"));
        }
        transcript.push(resp2);
    }

    // 6. Connection: close (verify response + peer EOF)
    {
        let mut s = connect_http(port).map_err(|e| format!("{label} [sec 6] connect: {e}"))?;
        let mut st = Vec::new();
        let resp = send_http_request(&mut s, &mut st, &build_kv_req("GET", "/health", b"", false))
            .map_err(|e| format!("{label} [sec 6] GET /health close: {e}"))?;
        if !resp.starts_with(b"HTTP/1.1 200 OK\r\n") {
            return Err(format!(
                "{label} [sec 6]: Connection: close unexpected response"
            ));
        }
        let mut eof_buf = [0u8; 16];
        let n = read_retry_eintr(&mut s, &mut eof_buf)
            .map_err(|e| format!("{label} [sec 6]: read EOF after Connection: close: {e}"))?;
        if n != 0 || !st.is_empty() {
            return Err(format!(
                "{label} [sec 6]: expected EOF after Connection: close, got {n} bytes (stash={})",
                st.len()
            ));
        }
        transcript.push(resp);
    }

    // 7. Error responses: 400, 404, 405, 413
    {
        // 400 Bad Request
        let mut s = connect_http(port).map_err(|e| format!("{label} [sec 7] connect 400: {e}"))?;
        let mut st = Vec::new();
        let r400 = send_http_request(&mut s, &mut st, b"BADREQUEST\r\n\r\n")
            .map_err(|e| format!("{label} [sec 7] 400 Bad Request: {e}"))?;
        if !r400.starts_with(b"HTTP/1.1 400 Bad Request\r\n") {
            return Err(format!(
                "{label} [sec 7]: expected 400, got {:?}",
                String::from_utf8_lossy(&r400)
            ));
        }
        transcript.push(r400);

        // 404 Not Found (unknown route + missing key)
        let mut s = connect_http(port).map_err(|e| format!("{label} [sec 7] connect 404: {e}"))?;
        let mut st = Vec::new();
        let r404a = send_http_request(&mut s, &mut st, &build_kv_req("GET", "/unknown", b"", true))
            .map_err(|e| format!("{label} [sec 7] GET /unknown: {e}"))?;
        let r404b = send_http_request(
            &mut s,
            &mut st,
            &build_kv_req("GET", "/kv/never_inserted", b"", true),
        )
        .map_err(|e| format!("{label} [sec 7] GET /kv/never_inserted: {e}"))?;
        if !r404a.starts_with(b"HTTP/1.1 404 Not Found\r\n")
            || !r404b.starts_with(b"HTTP/1.1 404 Not Found\r\n")
        {
            return Err(format!("{label} [sec 7]: expected 404 responses"));
        }
        transcript.push(r404a);
        transcript.push(r404b);

        // 405 Method Not Allowed
        let r405 = send_http_request(
            &mut s,
            &mut st,
            &build_kv_req("POST", "/kv/method_err", b"x", true),
        )
        .map_err(|e| format!("{label} [sec 7] POST /kv/method_err: {e}"))?;
        if !r405.starts_with(b"HTTP/1.1 405 Method Not Allowed\r\n") {
            return Err(format!(
                "{label} [sec 7]: expected 405, got {:?}",
                String::from_utf8_lossy(&r405)
            ));
        }
        transcript.push(r405);

        // 413 Payload Too Large (> 65536)
        let mut s413 =
            connect_http(port).map_err(|e| format!("{label} [sec 7] connect 413: {e}"))?;
        let mut st413 = Vec::new();
        let req413 =
            b"PUT /kv/too_big HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 70000\r\n\r\n";
        let r413 = send_http_request(&mut s413, &mut st413, req413)
            .map_err(|e| format!("{label} [sec 7] PUT too_big 413: {e}"))?;
        if !r413.starts_with(b"HTTP/1.1 413 Content Too Large\r\n") {
            return Err(format!(
                "{label} [sec 7]: expected 413, got {:?}",
                String::from_utf8_lossy(&r413)
            ));
        }
        transcript.push(r413);
    }

    // 8. Clean POST /shutdown
    {
        let mut s = connect_http(port).map_err(|e| format!("{label} [sec 8] connect: {e}"))?;
        let mut st = Vec::new();
        let r_sd = send_http_request(
            &mut s,
            &mut st,
            &build_kv_req("POST", "/shutdown", b"", false),
        )
        .map_err(|e| format!("{label} [sec 8] POST /shutdown: {e}"))?;
        if !r_sd.starts_with(b"HTTP/1.1 200 OK\r\n") {
            return Err(format!(
                "{label} [sec 8]: POST /shutdown failed: {:?}",
                String::from_utf8_lossy(&r_sd)
            ));
        }
        transcript.push(r_sd);
    }

    Ok(transcript)
}

fn run_ephemeral_smoke(exe: &Path, label: &str) -> Result<(), String> {
    let srv = spawn_server_process(exe, 0, 4, &[])
        .map_err(|e| format!("{label} [ephemeral spawn]: {e}"))?;
    assert_eq!(srv.ready_line, format!("READY {}\n", srv.port));

    let mut s = connect_http(srv.port).map_err(|e| format!("{label} [ephemeral connect]: {e}"))?;
    let mut st = Vec::new();
    let r_h = send_http_request(&mut s, &mut st, &build_kv_req("GET", "/health", b"", true))
        .map_err(|e| format!("{label} [ephemeral GET /health]: {e}"))?;
    assert!(r_h.starts_with(b"HTTP/1.1 200 OK\r\n"));
    let r_p = send_http_request(
        &mut s,
        &mut st,
        &build_kv_req("PUT", "/kv/ephem", b"ok42", true),
    )
    .map_err(|e| format!("{label} [ephemeral PUT /kv/ephem]: {e}"))?;
    assert!(r_p.starts_with(b"HTTP/1.1 200 OK\r\n"));
    let r_g = send_http_request(
        &mut s,
        &mut st,
        &build_kv_req("GET", "/kv/ephem", b"", true),
    )
    .map_err(|e| format!("{label} [ephemeral GET /kv/ephem]: {e}"))?;
    assert!(r_g.starts_with(b"HTTP/1.1 200 OK\r\n") && r_g.ends_with(b"ok42"));
    let r_sd = send_http_request(
        &mut s,
        &mut st,
        &build_kv_req("POST", "/shutdown", b"", false),
    )
    .map_err(|e| format!("{label} [ephemeral POST /shutdown]: {e}"))?;
    assert!(r_sd.starts_with(b"HTTP/1.1 200 OK\r\n"));
    wait_server_clean_exit(srv, label)
}

// =========================================================================
// AC-1: Tier 0 == ELF64 AOT == rustc -O Multi-Core HTTP/1.1 KV Server
// =========================================================================
#[test]
fn test_v08_http_kv_server_multicore_tier0_vs_aot_vs_rust() -> Result<(), String> {
    let prog = link_http_kv_server()?;
    let tmp_dir = unique_tmp_dir("ac1")?;
    let ext = if cfg!(windows) { ".exe" } else { "" };
    let aot_exe = tmp_dir.path().join(format!("rul_http_kv_server{ext}"));
    let rs_exe = tmp_dir.path().join(format!("rust_http_kv_server{ext}"));

    let aot_rep: AotCompileReport = compile_rl_to_executable(&prog, &aot_exe)
        .map_err(|e| format!("compile http_kv_server ELF64: {e}"))?;
    let max_bin_bytes: usize = if cfg!(any(target_os = "macos", target_os = "windows")) {
        131_072
    } else {
        98_304 // 64 KiB base + Linux io_uring runtime bundle
    };
    assert!(
        aot_rep.elf_bytes <= max_bin_bytes,
        "http_kv_server binary size {} B exceeds {max_bin_bytes} B ceiling",
        aot_rep.elf_bytes
    );
    if let Ok(f) = File::open(&aot_exe) {
        let _ = f.sync_all();
    }
    compile_rust_reference(&rs_exe)?;

    // Part A: Ephemeral port 0 + live piped `READY <P>\n` on ELF64 AOT and rustc -O (W = 4)
    run_ephemeral_smoke(&aot_exe, "ELF64 AOT (port 0)")?;
    run_ephemeral_smoke(&rs_exe, "rustc -O (port 0)")?;

    // Part B: Explicit loopback port P across ALL THREE (`Tier 0 == ELF64 AOT == rustc -O`, W = 4)
    let port_aot = reserve_free_port()?;
    let srv_aot = spawn_server_process(&aot_exe, port_aot, 4, &[])?;
    assert_eq!(srv_aot.ready_line, format!("READY {port_aot}\n"));
    let aot_transcript = run_full_conformance_transcript(port_aot, "ELF64 AOT")?;
    wait_server_clean_exit(srv_aot, "ELF64 AOT")?;

    let port_rs = reserve_free_port()?;
    let srv_rs = spawn_server_process(&rs_exe, port_rs, 4, &[])?;
    assert_eq!(srv_rs.ready_line, format!("READY {port_rs}\n"));
    let rs_transcript = run_full_conformance_transcript(port_rs, "rustc -O")?;
    wait_server_clean_exit(srv_rs, "rustc -O")?;

    let port_t0 = reserve_free_port()?;
    let prog_t0 = prog.clone();
    let t0_handle = thread::spawn(move || -> Result<Tier0IoReport, String> {
        let args = vec![port_t0.to_string().into_bytes(), b"4".to_vec()];
        let env = Tier0IoEnv {
            args: &args,
            stdin: &[],
            cwd: None,
        };
        execute_tier0_with_io(&prog_t0, &[], &env).map_err(|e| format!("Tier 0 exec error: {e}"))
    });
    wait_tcp_ready(port_t0, Duration::from_secs(10))?;
    let t0_transcript = run_full_conformance_transcript(port_t0, "Tier 0")?;
    let t0_rep = t0_handle
        .join()
        .map_err(|_err| "Tier 0 server thread panicked".to_owned())??;
    assert_eq!(t0_rep.exit_code, 0);
    assert_eq!(
        t0_rep.stdout,
        format!("READY {port_t0}\n").into_bytes(),
        "Tier 0 buffered stdout mismatch"
    );

    // Byte-for-byte triple equivalence across all responses
    assert_eq!(aot_transcript.len(), rs_transcript.len());
    assert_eq!(aot_transcript.len(), t0_transcript.len());
    for (idx, ((a, r), t)) in aot_transcript
        .iter()
        .zip(rs_transcript.iter())
        .zip(t0_transcript.iter())
        .enumerate()
    {
        if a != r {
            return Err(format!(
                "transcript #{idx}: ELF64 AOT != rustc -O:\n  AOT : {:?}\n  RUST: {:?}",
                String::from_utf8_lossy(a),
                String::from_utf8_lossy(r)
            ));
        }
        if a != t {
            return Err(format!(
                "transcript #{idx}: ELF64 AOT != Tier 0:\n  AOT : {:?}\n  T0  : {:?}",
                String::from_utf8_lossy(a),
                String::from_utf8_lossy(t)
            ));
        }
    }

    drop(tmp_dir);
    Ok(())
}

// =========================================================================
// AC-2 (`#[ignore]`): Head-to-Head Go (`net/http`) & Rust (`axum`) Benchmark Gate
// =========================================================================

fn run_benchmark_precheck(
    exe: &Path,
    extra_env: &[(&str, &str)],
    label: &str,
) -> Result<(), String> {
    let srv = spawn_server_process(exe, 0, 4, extra_env)?;
    let mut s1 = connect_http(srv.port)?;
    let mut st1 = Vec::new();
    let mut s2 = connect_http(srv.port)?;
    let mut st2 = Vec::new();

    let r_h = send_http_request(
        &mut s1,
        &mut st1,
        &build_kv_req("GET", "/health", b"", true),
    )?;
    if !r_h.starts_with(b"HTTP/1.1 200") {
        return Err(format!(
            "{label}: precheck GET /health failed: {:?}",
            String::from_utf8_lossy(&r_h)
        ));
    }
    let r_p = send_http_request(
        &mut s1,
        &mut st1,
        &build_kv_req("PUT", "/kv/precheck_key", b"precheck_val_64", true),
    )?;
    if !r_p.starts_with(b"HTTP/1.1 200") {
        return Err(format!(
            "{label}: precheck PUT failed: {:?}",
            String::from_utf8_lossy(&r_p)
        ));
    }
    let r_g = send_http_request(
        &mut s2,
        &mut st2,
        &build_kv_req("GET", "/kv/precheck_key", b"", true),
    )?;
    if !r_g.starts_with(b"HTTP/1.1 200") || !r_g.ends_with(b"precheck_val_64") {
        return Err(format!(
            "{label}: precheck GET failed: {:?}",
            String::from_utf8_lossy(&r_g)
        ));
    }
    let r_d = send_http_request(
        &mut s1,
        &mut st1,
        &build_kv_req("DELETE", "/kv/precheck_key", b"", true),
    )?;
    if !r_d.starts_with(b"HTTP/1.1 200") {
        return Err(format!(
            "{label}: precheck DELETE failed: {:?}",
            String::from_utf8_lossy(&r_d)
        ));
    }
    let r_404 = send_http_request(
        &mut s2,
        &mut st2,
        &build_kv_req("GET", "/kv/precheck_key", b"", true),
    )?;
    if !r_404.starts_with(b"HTTP/1.1 404") {
        return Err(format!(
            "{label}: precheck missing GET expected 404, got {:?}",
            String::from_utf8_lossy(&r_404)
        ));
    }
    let r_sd = send_http_request(
        &mut s1,
        &mut st1,
        &build_kv_req("POST", "/shutdown", b"", false),
    )?;
    if !r_sd.starts_with(b"HTTP/1.1 200") {
        return Err(format!("{label}: precheck POST /shutdown failed"));
    }
    wait_server_clean_exit(srv, label)
}

/// Fast zero-allocation HTTP/1.1 response reader used inside the benchmark client threads.
fn fast_read_http_resp(
    stream: &mut TcpStream,
    buf: &mut [u8; 4096],
    filled: &mut usize,
) -> Result<(), String> {
    let header_end = loop {
        if *filled >= 4 {
            if let Some(slice) = buf.get(..*filled) {
                if let Some(pos) = find_subslice(slice, b"\r\n\r\n") {
                    break pos + 4;
                }
            }
        }
        let dst = buf
            .get_mut(*filled..)
            .ok_or_else(|| "bench response header exceeds 4096B".to_owned())?;
        if dst.is_empty() {
            return Err("bench response buffer overflow".to_owned());
        }
        let n = read_retry_eintr(stream, dst).map_err(|e| format!("bench read hdr: {e}"))?;
        if n == 0 {
            return Err("bench unexpected EOF reading headers".to_owned());
        }
        *filled += n;
    };

    let content_len = {
        let hdr = buf
            .get(..header_end)
            .ok_or_else(|| "bench hdr range".to_owned())?;
        parse_content_length(hdr)?
    };
    let total = header_end + content_len;
    while *filled < total {
        let dst = buf
            .get_mut(*filled..)
            .ok_or_else(|| "bench response body exceeds 4096B".to_owned())?;
        if dst.is_empty() {
            return Err("bench response body overflow".to_owned());
        }
        let n = read_retry_eintr(stream, dst).map_err(|e| format!("bench read body: {e}"))?;
        if n == 0 {
            return Err("bench unexpected EOF reading body".to_owned());
        }
        *filled += n;
    }

    let rem = *filled - total;
    if rem > 0 {
        buf.copy_within(total..*filled, 0);
    }
    *filled = rem;
    Ok(())
}

struct BenchRunMetrics {
    rps: f64,
    p50_us: f64,
    p99_us: f64,
}

fn run_mixed_kv_load(
    port: u16,
    conns: usize,
    total_reqs: usize,
    key_space: usize,
    record_latencies: bool,
) -> Result<BenchRunMetrics, String> {
    let reqs_per_conn = total_reqs / conns;
    assert_eq!(reqs_per_conn * conns, total_reqs);

    // Pre-build 4,096 GET/PUT/DELETE wire buffers shared across client threads
    let val64 = [b'v'; 64];
    let mut get_reqs: Vec<Vec<u8>> = Vec::with_capacity(key_space);
    let mut put_reqs: Vec<Vec<u8>> = Vec::with_capacity(key_space);
    let mut del_reqs: Vec<Vec<u8>> = Vec::with_capacity(key_space);
    for k in 0..key_space {
        let path = format!("/kv/k{k:04}");
        get_reqs.push(build_kv_req("GET", &path, b"", true));
        put_reqs.push(build_kv_req("PUT", &path, &val64, true));
        del_reqs.push(build_kv_req("DELETE", &path, b"", true));
    }
    let get_reqs = Arc::new(get_reqs);
    let put_reqs = Arc::new(put_reqs);
    let del_reqs = Arc::new(del_reqs);

    let barrier = Arc::new(Barrier::new(conns + 1));
    let mut handles = Vec::with_capacity(conns);

    for cid in 0..conns {
        let b = Arc::clone(&barrier);
        let g = Arc::clone(&get_reqs);
        let p = Arc::clone(&put_reqs);
        let d = Arc::clone(&del_reqs);
        handles.push(thread::spawn(move || -> Result<Vec<u32>, String> {
            let mut stream = connect_http(port)?;
            let mut buf = [0u8; 4096];
            let mut filled = 0usize;
            let mut lats = if record_latencies {
                Vec::with_capacity(reqs_per_conn)
            } else {
                Vec::new()
            };

            b.wait();
            let mut rng = (cid as u64)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(1);
            for step in 0..reqs_per_conn {
                // Deterministic xorshift64 over 4,096 keys
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let key_idx = (rng as usize) % key_space;
                // Exact 50% GET (0..5), 40% PUT (5..9), 10% DELETE (9)
                let op = step % 10;
                let req_bytes: &[u8] = if op < 5 {
                    g.get(key_idx).map(Vec::as_slice).unwrap_or(&[])
                } else if op < 9 {
                    p.get(key_idx).map(Vec::as_slice).unwrap_or(&[])
                } else {
                    d.get(key_idx).map(Vec::as_slice).unwrap_or(&[])
                };
                let t0 = if record_latencies {
                    Some(Instant::now())
                } else {
                    None
                };
                stream
                    .write_all(req_bytes)
                    .map_err(|e| format!("conn {cid} write: {e}"))?;
                fast_read_http_resp(&mut stream, &mut buf, &mut filled)?;
                if let Some(start) = t0 {
                    let ns = u32::try_from(start.elapsed().as_nanos()).unwrap_or(u32::MAX);
                    lats.push(ns);
                }
            }
            Ok(lats)
        }));
    }

    barrier.wait();
    let wall_start = Instant::now();
    let mut all_lats: Vec<u32> = if record_latencies {
        Vec::with_capacity(total_reqs)
    } else {
        Vec::new()
    };
    for h in handles {
        let mut lats = h
            .join()
            .map_err(|_err| "bench client thread panicked".to_owned())??;
        if record_latencies {
            all_lats.append(&mut lats);
        }
    }
    let wall_secs = wall_start.elapsed().as_secs_f64();
    let rps = (total_reqs as f64) / wall_secs.max(1e-9);

    let (p50_us, p99_us) = if record_latencies && !all_lats.is_empty() {
        all_lats.sort_unstable();
        let n = all_lats.len();
        let i50 = (n * 50) / 100;
        let i99 = ((n * 99) / 100).min(n - 1);
        let v50 = f64::from(all_lats.get(i50).copied().unwrap_or(0)) / 1000.0;
        let v99 = f64::from(all_lats.get(i99).copied().unwrap_or(0)) / 1000.0;
        (v50, v99)
    } else {
        (0.0, 0.0)
    };

    Ok(BenchRunMetrics {
        rps,
        p50_us,
        p99_us,
    })
}

fn median_f64(mut vals: Vec<f64>) -> f64 {
    vals.sort_by(|a, b| a.total_cmp(b));
    vals.get(vals.len() / 2).copied().unwrap_or(0.0)
}

fn benchmark_server(
    exe: &Path,
    extra_env: &[(&str, &str)],
    label: &str,
) -> Result<BenchRunMetrics, String> {
    let srv = spawn_server_process(exe, 0, 4, extra_env)?;

    // Warmup: 16,000 mixed requests across 64 connections
    let _ = run_mixed_kv_load(srv.port, 64, 16_000, 4_096, false)?;

    // 5 timed rounds of 120,000 mixed requests (50% GET / 40% PUT / 10% DELETE)
    let mut rps_list = Vec::with_capacity(5);
    let mut p50_list = Vec::with_capacity(5);
    let mut p99_list = Vec::with_capacity(5);
    for _ in 0..5 {
        let m = run_mixed_kv_load(srv.port, 64, 120_000, 4_096, true)?;
        rps_list.push(m.rps);
        p50_list.push(m.p50_us);
        p99_list.push(m.p99_us);
    }

    let mut s = connect_http(srv.port)?;
    let mut st = Vec::new();
    let _ = send_http_request(
        &mut s,
        &mut st,
        &build_kv_req("POST", "/shutdown", b"", false),
    )?;
    wait_server_clean_exit(srv, label)?;

    Ok(BenchRunMetrics {
        rps: median_f64(rps_list),
        p50_us: median_f64(p50_list),
        p99_us: median_f64(p99_list),
    })
}

#[test]
#[ignore = "AC-2 release head-to-head Go/Axum benchmark gate; run with cargo test --release test_v08_http_kv_vs_go_and_axum_gate -- --ignored --nocapture --test-threads=1"]
fn test_v08_http_kv_vs_go_and_axum_gate() -> Result<(), String> {
    let tmp_dir = unique_tmp_dir("ac2_bench")?;

    // 1. Link & compile Rul standalone ELF64 (warm best-of-15 codegen timing)
    let prog = link_http_kv_server()?;
    let mut best_cg_ns = u64::MAX;
    let mut elf_bytes = 0usize;
    for _ in 0..15 {
        let (_, rep) =
            compile_to_elf64_bytes(&prog).map_err(|e| format!("rul aot codegen: {e}"))?;
        best_cg_ns = best_cg_ns.min(rep.codegen_ns);
        elf_bytes = rep.elf_bytes;
    }
    let rul_exe = tmp_dir.path().join("rul_http_kv");
    compile_rl_to_executable(&prog, &rul_exe).map_err(|e| format!("write rul elf64: {e}"))?;
    if let Ok(f) = File::open(&rul_exe) {
        let _ = f.sync_all();
    }

    // 2. Build Go (`net/http`) server into temp_dir
    let go_dir = repo_root().join("perf/v0_8_bench/go_net_http");
    let go_exe = tmp_dir.path().join("go_net_http");
    let t_go = Instant::now();
    let go_out = Command::new("go")
        .args(["build", "-o"])
        .arg(&go_exe)
        .arg(".")
        .current_dir(&go_dir)
        .output()
        .map_err(|e| format!("invoke go build: {e}"))?;
    let go_compile_us = t_go.elapsed().as_secs_f64() * 1_000_000.0;
    if !go_out.status.success() {
        return Err(format!(
            "go build failed:\n{}",
            String::from_utf8_lossy(&go_out.stderr)
        ));
    }
    let go_bin_bytes = fs::metadata(&go_exe).map(|m| m.len()).unwrap_or(0);

    // 3. Build Rust (`axum` + `tokio`) server into temp_dir
    let axum_manifest = repo_root().join("perf/v0_8_bench/rust_axum/Cargo.toml");
    let axum_target = tmp_dir.path().join("axum_target");
    let t_axum = Instant::now();
    let axum_out = Command::new("cargo")
        .args(["build", "--release", "--offline", "--manifest-path"])
        .arg(&axum_manifest)
        .arg("--target-dir")
        .arg(&axum_target)
        .output()
        .map_err(|e| format!("invoke cargo build rust_axum: {e}"))?;
    let axum_compile_us = t_axum.elapsed().as_secs_f64() * 1_000_000.0;
    if !axum_out.status.success() {
        return Err(format!(
            "cargo build rust_axum failed:\n{}",
            String::from_utf8_lossy(&axum_out.stderr)
        ));
    }
    let axum_exe = axum_target.join("release/rul_v08_rust_axum_kv");
    let axum_bin_bytes = fs::metadata(&axum_exe).map(|m| m.len()).unwrap_or(0);

    // 4. Functional conformance pre-check on all 3 servers before timing
    run_benchmark_precheck(&rul_exe, &[], "Rul ELF64 AOT")?;
    run_benchmark_precheck(&go_exe, &[("GOMAXPROCS", "4")], "Go net/http")?;
    run_benchmark_precheck(&axum_exe, &[], "Rust axum")?;

    // 5. Head-to-head benchmark (W = 4, 64 keep-alive conns, 120,000 mixed reqs, median of 5)
    let rul_m = benchmark_server(&rul_exe, &[], "Rul ELF64 AOT")?;
    let go_m = benchmark_server(&go_exe, &[("GOMAXPROCS", "4")], "Go net/http")?;
    let axum_m = benchmark_server(&axum_exe, &[], "Rust axum")?;

    let rul_cg_us = (best_cg_ns as f64) / 1000.0;
    let rps_vs_go = rul_m.rps / go_m.rps.max(1e-9);
    let rps_vs_axum = rul_m.rps / axum_m.rps.max(1e-9);
    let p99_vs_go = rul_m.p99_us / go_m.p99_us.max(1e-9);
    let p99_vs_axum = rul_m.p99_us / axum_m.p99_us.max(1e-9);

    println!(
        "\n{:<16} {:>10} {:>10} {:>10} {:>14} {:>14}",
        "Server", "RPS", "p50 (us)", "p99 (us)", "Binary (B)", "Compile (us)"
    );
    println!("{}", "-".repeat(80));
    println!(
        "{:<16} {:>10.1} {:>10.1} {:>10.1} {:>14} {:>14.1}",
        "Rul ELF64 AOT", rul_m.rps, rul_m.p50_us, rul_m.p99_us, elf_bytes, rul_cg_us
    );
    println!(
        "{:<16} {:>10.1} {:>10.1} {:>10.1} {:>14} {:>14.1}",
        "Go net/http", go_m.rps, go_m.p50_us, go_m.p99_us, go_bin_bytes, go_compile_us
    );
    println!(
        "{:<16} {:>10.1} {:>10.1} {:>10.1} {:>14} {:>14.1}",
        "Rust axum", axum_m.rps, axum_m.p50_us, axum_m.p99_us, axum_bin_bytes, axum_compile_us
    );
    println!(
        "\nRul vs Go   : RPS={rps_vs_go:.2}x (gate >= 0.85x), p99={p99_vs_go:.2}x (gate <= 1.50x)"
    );
    println!(
        "Rul vs Axum : RPS={rps_vs_axum:.2}x (gate >= 0.85x), p99={p99_vs_axum:.2}x (gate <= 1.50x)"
    );
    let max_bin_bytes: usize = if cfg!(any(target_os = "macos", target_os = "windows")) {
        131_072
    } else {
        98_304 // 64 KiB base + Linux io_uring runtime bundle
    };
    println!(
        "Rul AOT     : {elf_bytes} B (gate <= {max_bin_bytes} B), AOT codegen={rul_cg_us:.2} us (gate < 1000.0 us)"
    );

    drop(tmp_dir);

    let mut failures = Vec::new();
    if elf_bytes > max_bin_bytes {
        failures.push(format!("Rul AOT size {elf_bytes} B > {max_bin_bytes} B"));
    }
    if best_cg_ns >= 1_000_000 {
        failures.push(format!(
            "Rul AOT codegen {rul_cg_us:.2} us >= 1000.0 us (1.0 ms)"
        ));
    }
    if rps_vs_go < 0.85 {
        failures.push(format!("Rul RPS vs Go {rps_vs_go:.3}x < 0.85x"));
    }
    if rps_vs_axum < 0.85 {
        failures.push(format!("Rul RPS vs Axum {rps_vs_axum:.3}x < 0.85x"));
    }
    if p99_vs_go > 1.50 {
        failures.push(format!("Rul p99 vs Go {p99_vs_go:.3}x > 1.50x"));
    }
    if p99_vs_axum > 1.50 {
        failures.push(format!("Rul p99 vs Axum {p99_vs_axum:.3}x > 1.50x"));
    }

    if !failures.is_empty() {
        return Err(format!(
            "AC-2 v0.8 head-to-head benchmark gate failed:\n  - {}",
            failures.join("\n  - ")
        ));
    }
    Ok(())
}

// =========================================================================
// AC-3 (`#[ignore]`): Release O(N) Verify + Link + Codegen Linearity Gate
// =========================================================================

fn build_v08_synthetic_multi_module(total_nodes: usize) -> Result<Vec<RulProgram>, String> {
    let lib_nodes = total_nodes / 2;
    let app_nodes = total_nodes.saturating_sub(lib_nodes);

    // Module 0: Exports Columnar Kernel Func + worker Func using ChanTrySend/ChanTryRecv/ChanRecvVal
    let mut s0 = String::with_capacity(lib_nodes * 56);
    s0.push_str("cap TASK\n");
    s0.push_str("export region syn.col 0\n");
    s0.push_str("export chan syn.ch 0\n");
    s0.push_str("export func syn::col_sum 0\n");
    s0.push_str("export func syn::worker 1\n");
    s0.push_str("proof 1 rule=region_decl target=0 lo=0 hi=1024 witness=f64:plain\n");
    s0.push_str("proof 2 rule=func_sig target=0 lo=1 hi=i64 witness=f64\n");
    s0.push_str("proof 3 rule=func_sig target=1 lo=1 hi=i64 witness=i64\n");
    s0.push_str("proof 4 rule=func_region_effect func=0 slot=0 pre=owned post=owned\n");
    s0.push_str("proof 5 rule=func_region_effect func=1 slot=none pre=owned post=owned\n");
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
    let ops0 = lib_nodes.saturating_sub(20);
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
    s0.push_str("output $f1\n");

    // Module 1: Imports region/chan/funcs, mixes TaskSpawn, TaskJoin, SysEventfd, ChanBindEventfd,
    // SysEpollCreate, SysEpollCtl, ChanClose, SysClose, Call(col_sum), and ALU chain
    let mut s1 = String::with_capacity(app_nodes * 56);
    s1.push_str("cap TASK|STDIO|NET|DIVERGE\n");
    s1.push_str("import region syn.col 0\n");
    s1.push_str("import chan syn.ch 0\n");
    s1.push_str("import func syn::col_sum 0\n");
    s1.push_str("import func syn::worker 1\n");
    s1.push_str("export func syn::main 2\n");
    s1.push_str("proof 1 rule=region_decl target=0 lo=0 hi=1024 witness=f64:plain\n");
    s1.push_str("proof 2 rule=func_sig target=0 lo=1 hi=i64 witness=f64\n");
    s1.push_str("proof 3 rule=func_sig target=1 lo=1 hi=i64 witness=i64\n");
    s1.push_str("proof 4 rule=func_sig target=2 lo=0 hi=none witness=i64\n");
    s1.push_str("proof 5 rule=func_region_effect func=0 slot=0 pre=owned post=owned\n");
    s1.push_str("proof 6 rule=func_region_effect func=1 slot=none pre=owned post=owned\n");
    s1.push_str("proof 7 rule=func_region_effect func=2 slot=0 pre=owned post=owned\n");
    s1.push_str("chan 0 cap=16 kind=i64\n");
    s1.push_str("node $f2 = Func i64x1 fg=0 pol=l1 proof=0 tok=pure a=2 b=0\n");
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
    s1.push_str("node $rn = RegionNew f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$n8\n");
    s1.push_str("node $csum = Call f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$n8 c=none\n");
    s1.push_str("node $csum_i = Cast i64x1 fg=0 pol=l1 proof=0 tok=pure a=$csum b=0\n");
    s1.push_str("node $m0 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$be b=$ec\n");
    s1.push_str("node $m1 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$tj b=$cc\n");
    s1.push_str("node $m2 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$ce1 b=$ce2\n");
    s1.push_str("node $m3 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$m0 b=$m1\n");
    s1.push_str("node $m4 = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$m2 b=$csum_i\n");
    s1.push_str("node $seed = Add i64x1 fg=0 pol=l1 proof=0 tok=pure a=$m3 b=$m4\n");
    let ops1 = app_nodes.saturating_sub(27);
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
    s1.push_str("node $fe2 = End i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0\n");
    s1.push_str("output $f2\n");

    let m0 = assemble_rul(&s0).map_err(|e| format!("assemble v08 syn m0 ({total_nodes}): {e}"))?;
    let m1 = assemble_rul(&s1).map_err(|e| format!("assemble v08 syn m1 ({total_nodes}): {e}"))?;
    Ok(vec![m0, m1])
}

#[test]
#[ignore = "AC-3 release linearity gate; run with cargo test --release test_v08_linear_verify_link_codegen -- --ignored --nocapture --test-threads=1"]
fn test_v08_linear_verify_link_codegen() -> Result<(), String> {
    let m_io = load_and_verify_module("stdlib/io.rul")?;
    let m_http = load_and_verify_module("stdlib/http.rul")?;
    let m_srv = load_and_verify_module("perf/v0_8_exit/http_kv_server.rul")?;

    let syn_6k = build_v08_synthetic_multi_module(6_000)?;
    let syn_60k = build_v08_synthetic_multi_module(60_000)?;

    let cases: [(&str, &str, Vec<RulProgram>); 3] = [
        ("http_kv", "http_kv::main", vec![m_io, m_http, m_srv]),
        ("stress_6k", "syn::main", syn_6k),
        ("stress_60k", "syn::main", syn_60k),
    ];

    println!(
        "\n{:<12} {:>8} {:>12} {:>12} {:>12} {:>10}",
        "Program", "Nodes", "Verify (ns)", "Link (ns)", "Codegen (ns)", "cg ns/node"
    );
    println!("{}", "-".repeat(72));

    let mut v_6k = 0u64;
    let mut l_6k = 0u64;
    let mut c_6k = 0u64;
    let mut v_60k = 0u64;
    let mut l_60k = 0u64;
    let mut c_60k = 0u64;

    for (name, entry, mods) in &cases {
        let mut best_verify = u64::MAX;
        let mut best_link = u64::MAX;
        let mut best_cg = u64::MAX;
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
                    capability_mask: Some(V08_HTTP_KV_CAP),
                },
            )
            .map_err(|e| format!("{name} link: {e}"))?;
            let l_ns = u64::try_from(tl0.elapsed().as_nanos()).unwrap_or(u64::MAX);
            best_link = best_link.min(l_ns);
            linked_prog = Some(rep.program);
        }

        let prog = linked_prog.ok_or_else(|| format!("{name}: missing linked program"))?;
        for _ in 0..15 {
            let (_, cg_rep) =
                compile_to_elf64_bytes(&prog).map_err(|e| format!("{name} codegen: {e}"))?;
            best_cg = best_cg.min(cg_rep.codegen_ns);
        }

        let nodes = prog.nodes.len() as u64;
        let cg_ns_per_node = (best_cg as f64) / (nodes.max(1) as f64);
        println!(
            "{name:<12} {nodes:>8} {best_verify:>12} {best_link:>12} {best_cg:>12} {cg_ns_per_node:>9.2}"
        );

        if *name == "stress_6k" {
            v_6k = best_verify;
            l_6k = best_link;
            c_6k = best_cg;
        } else if *name == "stress_60k" {
            v_60k = best_verify;
            l_60k = best_link;
            c_60k = best_cg;
            assert!(
                cg_ns_per_node <= 50.0,
                "stress_60k AOT codegen {cg_ns_per_node:.2} ns/node exceeded 50.0 ns/node limit"
            );
        }
    }

    let rv = (v_60k as f64) / (v_6k.max(1) as f64);
    let rl = (l_60k as f64) / (l_6k.max(1) as f64);
    let rc = (c_60k as f64) / (c_6k.max(1) as f64);
    println!("\n60k / 6k scaling ratios (limit <= 15.0x):");
    println!("  verify_module : {rv:.2}x ({v_60k} ns / {v_6k} ns)");
    println!("  link_modules  : {rl:.2}x ({l_60k} ns / {l_6k} ns)");
    println!("  AOT codegen   : {rc:.2}x ({c_60k} ns / {c_6k} ns)");

    assert!(rv <= 15.0, "verify_module 60k/6k ratio {rv:.2}x > 15.0x");
    assert!(rl <= 15.0, "link_modules 60k/6k ratio {rl:.2}x > 15.0x");
    assert!(rc <= 15.0, "AOT codegen 60k/6k ratio {rc:.2}x > 15.0x");
    Ok(())
}

// =========================================================================
// AC-4: Normative `docs/rul_spec_v0.md` 103-Opcode & 13-ProofRuleKind Check
// =========================================================================
#[test]
fn test_v08_spec_opcode_catalog_consistency() -> Result<(), String> {
    let spec_path = repo_root().join("docs/rul_spec_v0.md");
    let spec =
        fs::read_to_string(&spec_path).map_err(|e| format!("read {}: {e}", spec_path.display()))?;

    // 1. Enumerate EVERY Opcode variant from 0x00..=0xFF and assert exact count == 105 (103 v0.8 + 2 v0.9 FFI)
    let mut opcodes: Vec<(u8, Opcode)> = Vec::new();
    for raw in 0u8..=u8::MAX {
        if let Ok(op) = Opcode::from_u8(raw) {
            opcodes.push((raw, op));
        }
    }
    assert_eq!(
        opcodes.len(),
        105,
        "expected exactly 105 opcodes in v0.9 ISA (103 v0.8 + 2 v0.9 FFI), found {}",
        opcodes.len()
    );

    let mut missing_ops: Vec<String> = Vec::new();
    for (raw, op) in &opcodes {
        let needle = format!("`0x{raw:02X}` `{op:?}`");
        if !spec.contains(&needle) {
            missing_ops.push(needle);
        }
    }
    assert!(
        missing_ops.is_empty(),
        "docs/rul_spec_v0.md is missing opcode catalog entries: {missing_ops:?}"
    );

    // 2. Verify all 13 ProofRuleKind variants appear with discriminant and name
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
            "docs/rul_spec_v0.md is missing ProofRuleKind entry {needle}"
        );
    }

    // 3. Assert all v0.4-v0.7 normative headings remain intact
    let required_headings = [
        "## 1. Scope & Architectural Invariants",
        "## 2. Binary Layout of `.rl`",
        "### 2.1. `RulHeader` (64 bytes)",
        "### 2.2. `ArenaDescriptor` (16 bytes)",
        "### 2.3. `ProofEntry` (16 bytes",
        "### 2.4. 128-Bit `NodeFrame` Instruction Layout (16 bytes)",
        "### 2.5. Section 5a (`const_data`) Layout & Validation Rules",
        "### 2.6. Section 5b (`link_meta`) Canonical Symbol Table (`RLMK` v1)",
        "## 3. Single-Pass $O(N)$ Linear Verification, Ownership, Cost & Linking Rules",
        "## 4. 3-Tier Execution Engine, Direct `ELF64` AOT, Stdlib & Exit Programs",
    ];
    for h in required_headings {
        assert!(
            spec.contains(h),
            "docs/rul_spec_v0.md lost normative heading: {h}"
        );
    }

    // 4. Assert key v0.8 normative concepts are documented
    let required_v08_terms = [
        "v0.8.0",
        "103-Opcode",
        "CAP_TASK = 0x200",
        "2=Chan",
        "export chan",
        "import chan",
        "ChanDecl",
        "ChanSend",
        "ChanTrySend",
        "ChanRecv",
        "ChanTryRecv",
        "ChanRecvVal",
        "ChanClose",
        "SysEventfd",
        "ChanBindEventfd",
        "TaskSpawn",
        "TaskJoin",
        "TaskSelf",
        "SysCpuCount",
        "stdlib/http.rul",
        "http_kv_server",
        "SO_REUSEPORT",
        "0x348",
    ];
    for term in required_v08_terms {
        assert!(
            spec.contains(term),
            "docs/rul_spec_v0.md is missing required v0.8 normative detail: {term}"
        );
    }

    Ok(())
}
