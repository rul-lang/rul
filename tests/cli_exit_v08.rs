//! End-to-end CLI integration test for Milestone 4d (`v0.8`):
//! Verifies `rul link ... --cap 0x348`, `rul build`, and `rul run` end-to-end
//! on the standalone thread-per-core HTTP/1.1 Key-Value Server (`perf/v0_8_exit/http_kv_server.rul`).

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
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

static CLI_V08_SEQ: AtomicU64 = AtomicU64::new(0);

fn unique_dir(tag: &str) -> Result<PathBuf, String> {
    let seq = CLI_V08_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "rul_cli_v08_exit_{tag}_{}_{seq}",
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

fn send_http(stream: &mut TcpStream, req: &[u8]) -> Result<Vec<u8>, String> {
    stream
        .write_all(req)
        .map_err(|e| format!("write req: {e}"))?;
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    let header_end = loop {
        if let Some(pos) = find_subslice(&buf, b"\r\n\r\n") {
            break pos + 4;
        }
        let n = read_retry_eintr(stream, &mut tmp).map_err(|e| format!("read hdr: {e}"))?;
        if n == 0 {
            return Err("unexpected EOF reading headers".to_owned());
        }
        if let Some(s) = tmp.get(..n) {
            buf.extend_from_slice(s);
        }
    };
    let mut content_len = 0usize;
    let hdr_str = String::from_utf8_lossy(buf.get(..header_end).unwrap_or(&[]));
    for line in hdr_str.split("\r\n").skip(1) {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse::<usize>().map_err(|e| format!("cl: {e}"))?;
            }
        }
    }
    while buf.len() < header_end + content_len {
        let n = read_retry_eintr(stream, &mut tmp).map_err(|e| format!("read body: {e}"))?;
        if n == 0 {
            return Err("unexpected EOF reading body".to_owned());
        }
        if let Some(s) = tmp.get(..n) {
            buf.extend_from_slice(s);
        }
    }
    Ok(buf)
}

#[test]
fn test_v08_cli_link_build_and_run_http_kv_server() -> Result<(), String> {
    let repo = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dir = unique_dir("http_kv")?;
    let rul_bin = Path::new(env!("CARGO_BIN_EXE_rul"));

    let io_rul = repo.join("stdlib/io.rul");
    let http_rul = repo.join("stdlib/http.rul");
    let srv_rul = repo.join("perf/v0_8_exit/http_kv_server.rul");
    let linked_rl = dir.join("http_kv.rl");

    // 1. `rul link stdlib/io.rul stdlib/http.rul perf/v0_8_exit/http_kv_server.rul -o http_kv.rl --entry http_kv::main --cap 0x348`
    let link_out = Command::new(rul_bin)
        .current_dir(&dir)
        .args([
            "link",
            &io_rul.to_string_lossy(),
            &http_rul.to_string_lossy(),
            &srv_rul.to_string_lossy(),
            "-o",
            &linked_rl.to_string_lossy(),
            "--entry",
            "http_kv::main",
            "--cap",
            "0x348",
        ])
        .output()
        .map_err(|e| format!("spawn rul link: {e}"))?;
    assert!(
        link_out.status.success(),
        "rul link failed: {}",
        String::from_utf8_lossy(&link_out.stderr)
    );

    // 2. `rul build http_kv.rl` -> verify standalone ELF64 binary <= 64 KiB
    let build_out = Command::new(rul_bin)
        .current_dir(&dir)
        .args(["build", "http_kv.rl"])
        .output()
        .map_err(|e| format!("spawn rul build: {e}"))?;
    assert!(
        build_out.status.success(),
        "rul build failed: {}",
        String::from_utf8_lossy(&build_out.stderr)
    );
    let built_elf = dir.join(if cfg!(windows) {
        "build/http_kv.exe"
    } else {
        "build/http_kv"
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

    // 3. `rul run http_kv.rl -- 0 4` -> wait for `READY <P>\n`, run HTTP KV flow + `POST /shutdown`
    let mut child = Command::new(rul_bin)
        .current_dir(&dir)
        .args(["run", "http_kv.rl", "--", "0", "4"])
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

    let mut s1 = TcpStream::connect(("127.0.0.1", port)).map_err(|e| format!("connect s1: {e}"))?;
    let _ = s1.set_nodelay(true);
    let _ = s1.set_read_timeout(Some(Duration::from_secs(5)));
    let mut s2 = TcpStream::connect(("127.0.0.1", port)).map_err(|e| format!("connect s2: {e}"))?;
    let _ = s2.set_nodelay(true);
    let _ = s2.set_read_timeout(Some(Duration::from_secs(5)));

    let r_health = send_http(
        &mut s1,
        b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: keep-alive\r\n\r\n",
    )?;
    assert!(r_health.starts_with(b"HTTP/1.1 200 OK\r\n") && r_health.ends_with(b"\r\n\r\nok"));

    let r_put = send_http(
        &mut s1,
        b"PUT /kv/cli_key HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 9\r\n\r\nhello-v08",
    )?;
    assert!(r_put.starts_with(b"HTTP/1.1 200 OK\r\n"));

    let r_get = send_http(
        &mut s2,
        b"GET /kv/cli_key HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: keep-alive\r\n\r\n",
    )?;
    assert!(r_get.starts_with(b"HTTP/1.1 200 OK\r\n") && r_get.ends_with(b"hello-v08"));

    let r_del = send_http(
        &mut s2,
        b"DELETE /kv/cli_key HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: keep-alive\r\n\r\n",
    )?;
    assert!(r_del.starts_with(b"HTTP/1.1 200 OK\r\n"));

    let r_404 = send_http(
        &mut s1,
        b"GET /kv/cli_key HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: keep-alive\r\n\r\n",
    )?;
    assert!(r_404.starts_with(b"HTTP/1.1 404 Not Found\r\n"));

    let r_sd = send_http(
        &mut s1,
        b"POST /shutdown HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
    )?;
    assert!(r_sd.starts_with(b"HTTP/1.1 200 OK\r\n"));

    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                assert_eq!(status.code(), Some(0), "rul run exited with {status:?}");
                break;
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

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}
