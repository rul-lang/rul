//! End-to-end CLI integration test for Milestone 5d (`v0.9`):
//! Verifies `rul check --module`, `rul link ... --cap 0x548`, `rul build`, and `rul run`
//! on the standalone `CAP_FFI` HTTP/1.1 + SQLite3 + OpenSSL SHA-256 ledger service
//! (`perf/v0_9_exit/sqlite_service.rul`), including database persistence across process restart.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]
#![deny(clippy::expect_used)]
#![deny(clippy::panic)]
#![deny(clippy::todo)]
#![deny(clippy::unimplemented)]
#![deny(clippy::indexing_slicing)]

use std::fs;
use std::io::{BufRead as _, BufReader, Read as _, Write as _};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

static CLI_V09_SEQ: AtomicU64 = AtomicU64::new(0);

fn unique_dir(tag: &str) -> Result<PathBuf, String> {
    let seq = CLI_V09_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "rul_cli_v09_exit_{tag}_{}_{seq}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).map_err(|e| format!("create dir: {e}"))?;
    Ok(dir)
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

fn read_http_response(stream: &mut TcpStream, stash: &mut Vec<u8>) -> Result<Vec<u8>, String> {
    let mut tmp = [0u8; 8192];
    let header_end = loop {
        if let Some(pos) = find_subslice(stash, b"\r\n\r\n") {
            break pos + 4;
        }
        let n = read_retry_eintr(stream, &mut tmp).map_err(|e| format!("read hdr: {e}"))?;
        if n == 0 {
            return Err("unexpected EOF reading headers".to_owned());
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
                content_len = v.trim().parse::<usize>().map_err(|e| format!("cl: {e}"))?;
            }
        }
    }
    let total = header_end + content_len;
    while stash.len() < total {
        let n = read_retry_eintr(stream, &mut tmp).map_err(|e| format!("read body: {e}"))?;
        if n == 0 {
            return Err("unexpected EOF reading body".to_owned());
        }
        if let Some(s) = tmp.get(..n) {
            stash.extend_from_slice(s);
        }
    }
    let resp = stash.get(..total).unwrap_or(&[]).to_vec();
    stash.drain(..total);
    Ok(resp)
}

fn send_http(stream: &mut TcpStream, req: &[u8]) -> Result<Vec<u8>, String> {
    stream
        .write_all(req)
        .map_err(|e| format!("write req: {e}"))?;
    let mut stash = Vec::new();
    read_http_response(stream, &mut stash)
}

fn spawn_rul_run(rul_bin: &Path, dir: &Path, db_path: &Path) -> Result<(Child, u16), String> {
    let mut child = Command::new(rul_bin)
        .current_dir(dir)
        .args([
            "run",
            "sqlite_service.rl",
            "--",
            &db_path.to_string_lossy(),
            "0",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn rul run: {e}"))?;

    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "missing stdout on rul run".to_owned())?;
    let (tx, rx) = std::sync::mpsc::channel::<Result<String, String>>();
    thread::spawn(move || {
        let mut reader = BufReader::new(stdout);
        let mut line = String::new();
        let res = reader
            .read_line(&mut line)
            .map_err(|e| format!("read READY: {e}"))
            .map(|_| line);
        let _ = tx.send(res);
    });

    let ready_line = rx.recv_timeout(Duration::from_secs(10)).map_err(|_err| {
        let _ = child.kill();
        let _ = child.wait();
        "timed out waiting for READY from rul run".to_owned()
    })??;
    let port_str = ready_line
        .trim_end_matches('\n')
        .trim_end_matches('\r')
        .strip_prefix("READY ")
        .ok_or_else(|| format!("unexpected READY line: {ready_line:?}"))?;
    let port: u16 = port_str
        .parse()
        .map_err(|e| format!("parse READY port {port_str:?}: {e}"))?;
    assert!(port > 0);
    Ok((child, port))
}

fn wait_exit_zero(mut child: Child) -> Result<(), String> {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                assert_eq!(status.code(), Some(0), "rul run exited with {status:?}");
                return Ok(());
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err("rul run did not exit cleanly after POST /shutdown".to_owned());
                }
                thread::sleep(Duration::from_millis(5));
            }
            Err(e) => return Err(format!("try_wait rul run: {e}")),
        }
    }
}

#[test]
fn test_v09_cli_check_link_build_run_and_persist_sqlite_service() -> Result<(), String> {
    let repo = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dir = unique_dir("sqlite_svc")?;
    let rul_bin = Path::new(env!("CARGO_BIN_EXE_rul"));

    let io_rul = repo.join("stdlib/io.rul");
    let http_rul = repo.join("stdlib/http.rul");
    let sqlite_rul = repo.join("stdlib/sqlite.rul");
    let svc_rul = repo.join("perf/v0_9_exit/sqlite_service.rul");
    let linked_rl = dir.join("sqlite_service.rl");
    let db_path = dir.join("cli_ledger.db");

    // 1. `rul check --module` on stdlib/sqlite.rul and perf/v0_9_exit/sqlite_service.rul
    for mod_path in [&sqlite_rul, &svc_rul] {
        let chk = Command::new(rul_bin)
            .args(["check", "--module", &mod_path.to_string_lossy()])
            .output()
            .map_err(|e| format!("spawn rul check: {e}"))?;
        assert!(
            chk.status.success(),
            "rul check --module {} failed: {}",
            mod_path.display(),
            String::from_utf8_lossy(&chk.stderr)
        );
    }

    // 2. `rul link ... --entry sqlite_svc::main --cap 0x548`
    let link_out = Command::new(rul_bin)
        .current_dir(&dir)
        .args([
            "link",
            &io_rul.to_string_lossy(),
            &http_rul.to_string_lossy(),
            &sqlite_rul.to_string_lossy(),
            &svc_rul.to_string_lossy(),
            "-o",
            &linked_rl.to_string_lossy(),
            "--entry",
            "sqlite_svc::main",
            "--cap",
            "0x548",
        ])
        .output()
        .map_err(|e| format!("spawn rul link: {e}"))?;
    assert!(
        link_out.status.success(),
        "rul link failed: {}",
        String::from_utf8_lossy(&link_out.stderr)
    );

    // 3. `rul build sqlite_service.rl` -> verify standalone dynamic ELF64 <= 64 KiB
    let build_out = Command::new(rul_bin)
        .current_dir(&dir)
        .args(["build", "sqlite_service.rl"])
        .output()
        .map_err(|e| format!("spawn rul build: {e}"))?;
    assert!(
        build_out.status.success(),
        "rul build failed: {}",
        String::from_utf8_lossy(&build_out.stderr)
    );
    let built_elf = dir.join(if cfg!(windows) {
        "build/sqlite_service.exe"
    } else {
        "build/sqlite_service"
    });
    let elf_size = fs::metadata(&built_elf)
        .map_err(|e| format!("stat {}: {e}", built_elf.display()))?
        .len();
    let max_bin_bytes: u64 = if cfg!(any(target_os = "macos", target_os = "windows")) {
        131_072
    } else {
        98_304 // 64 KiB base + Linux io_uring runtime bundle
    };
    assert!(
        elf_size <= max_bin_bytes,
        "rul build binary size {elf_size} B exceeds {max_bin_bytes} B"
    );

    // 4. Server 1: PUT rows, verify SHA-256 + GET + /stats, then POST /shutdown
    let (child1, port1) = spawn_rul_run(rul_bin, &dir, &db_path)?;
    {
        let mut s = TcpStream::connect(("127.0.0.1", port1))
            .map_err(|e| format!("connect server 1: {e}"))?;
        let _ = s.set_nodelay(true);
        let _ = s.set_read_timeout(Some(Duration::from_secs(5)));

        let r_h = send_http(
            &mut s,
            b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: keep-alive\r\n\r\n",
        )?;
        assert!(r_h.ends_with(b"\r\n\r\nok"));

        let r_put = send_http(
            &mut s,
            b"PUT /kv/persist_key HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 3\r\n\r\nabc",
        )?;
        assert!(
            r_put.ends_with(
                b"\r\n\r\nba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad\n"
            ),
            "unexpected SHA-256 for 'abc': {}",
            String::from_utf8_lossy(&r_put)
        );

        let r_st = send_http(
            &mut s,
            b"GET /stats HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: keep-alive\r\n\r\n",
        )?;
        assert!(r_st.ends_with(b"\r\n\r\n1 3\n"));

        // High-water pipelining regression: PUT 65,536 B value, then send 6x GET + GET /stats
        // in ONE write (~394 KiB > 192,144 B TX high-water mark) and read all 7 responses.
        let big64k: Vec<u8> = (0..65_536usize)
            .map(|i| u8::try_from((i.wrapping_mul(29).wrapping_add(5)) & 0xFF).unwrap_or(0))
            .collect();
        let mut put_big =
            b"PUT /kv/big_pipe HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 65536\r\nConnection: keep-alive\r\n\r\n"
                .to_vec();
        put_big.extend_from_slice(&big64k);
        let r_put_big = send_http(&mut s, &put_big)?;
        assert!(r_put_big.starts_with(b"HTTP/1.1 200 OK\r\n"));

        let mut pipe = Vec::new();
        for _ in 0..6 {
            pipe.extend_from_slice(
                b"GET /kv/big_pipe HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: keep-alive\r\n\r\n",
            );
        }
        pipe.extend_from_slice(
            b"GET /stats HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: keep-alive\r\n\r\n",
        );
        s.write_all(&pipe)
            .map_err(|e| format!("write big pipe: {e}"))?;
        let mut stash = Vec::new();
        for idx in 0..6 {
            let r = read_http_response(&mut s, &mut stash)
                .map_err(|e| format!("big pipe GET #{idx}: {e}"))?;
            assert!(r.starts_with(b"HTTP/1.1 200 OK\r\n"));
            assert!(
                r.ends_with(&big64k),
                "big pipe GET #{idx} payload mismatch (len={})",
                r.len()
            );
        }
        let r_pipe_st =
            read_http_response(&mut s, &mut stash).map_err(|e| format!("big pipe /stats: {e}"))?;
        assert!(
            r_pipe_st.ends_with(b"\r\n\r\n2 65539\n"),
            "unexpected pipelined /stats: {}",
            String::from_utf8_lossy(&r_pipe_st)
        );
        let r_del_big = send_http(
            &mut s,
            b"DELETE /kv/big_pipe HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: keep-alive\r\n\r\n",
        )?;
        assert!(r_del_big.ends_with(b"\r\n\r\ndeleted"));

        let r_sd = send_http(
            &mut s,
            b"POST /shutdown HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
        )?;
        assert!(r_sd.ends_with(b"\r\n\r\nshutting down"));
    }
    wait_exit_zero(child1)?;

    // 5. Server 2 on SAME db_path: verify persisted row and /stats survive restart!
    let (child2, port2) = spawn_rul_run(rul_bin, &dir, &db_path)?;
    {
        let mut s = TcpStream::connect(("127.0.0.1", port2))
            .map_err(|e| format!("connect server 2: {e}"))?;
        let _ = s.set_nodelay(true);
        let _ = s.set_read_timeout(Some(Duration::from_secs(5)));

        let r_get = send_http(
            &mut s,
            b"GET /kv/persist_key HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: keep-alive\r\n\r\n",
        )?;
        assert!(r_get.ends_with(b"\r\n\r\nabc"));

        let r_st = send_http(
            &mut s,
            b"GET /stats HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: keep-alive\r\n\r\n",
        )?;
        assert!(r_st.ends_with(b"\r\n\r\n1 3\n"));

        let r_del = send_http(
            &mut s,
            b"DELETE /kv/persist_key HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: keep-alive\r\n\r\n",
        )?;
        assert!(r_del.ends_with(b"\r\n\r\ndeleted"));

        let r_st2 = send_http(
            &mut s,
            b"GET /stats HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: keep-alive\r\n\r\n",
        )?;
        assert!(r_st2.ends_with(b"\r\n\r\n0 0\n"));

        let r_sd = send_http(
            &mut s,
            b"POST /shutdown HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
        )?;
        assert!(r_sd.ends_with(b"\r\n\r\nshutting down"));
    }
    wait_exit_zero(child2)?;

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}
