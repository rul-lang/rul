//! Milestone 4c (`v0.8`): Zero-New-Opcode HTTP/1.1 Streaming Wire Parser,
//! Response Formatter, Shard Envelope Codec & Worker-Safe Byte-Slice KV Store (`stdlib/http.rls`).
//!
//! - AC-1: Independent `verify_module`, `CAP_NONE` (`cap 0x0`), zero new opcodes (103-opcode ISA),
//!   all `RegionRole::Plain` (`min_len == 0`), `TaskSpawn` share-nothing compatibility alongside
//!   `stdlib/{vec,string,hashmap,io}.rls`, and lossless `.rl` / `.rls` round-trip.
//! - AC-2: Streaming partial-segment 1-byte and multi-chunk HTTP/1.1 parsing (`NEED_MORE`),
//!   `MAX_HEADER_BYTES = 8192` boundary, pipelined requests, case-insensitive `Content-Length`
//!   and `Connection`, route/method/key/body validation (`400`/`404`/`405`/`413`), and canonical
//!   wire response serialization matching a safe-Rust reference byte-for-byte across
//!   `Tier 0 == ELF64 AOT`.
//! - AC-3: `W = 4` multi-worker `TaskSpawn` + linear `Region(U8)` channel round-trip linking
//!   `stdlib/http.rls` with `http::key_shard` (64-bit FNV-1a `% W`), `http::pack_shard_req`,
//!   `http::unpack_shard_req`, lock-free worker-private `http::kv_{init,put,get,del}` (0B, binary
//!   `0x00`/`\r\n`, overwrites, missing 404, 32 KiB–64 KiB values, hash collisions, tombstones,
//!   rehash/compaction), `http::pack_shard_resp`, `http::unpack_shard_resp`, and `http::fmt_resp_env`
//!   matching byte-for-byte across `Tier 0 == ELF64 AOT`.

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use crate::aot::compile_rl_to_executable;
use crate::bytecode::{
    LinkDirection, LinkMetadata, LinkSymbolKind, Opcode, ProofEntry, ProofRuleKind, RegionRole,
    RegionState, RulProgram, CAP_NONE,
};
use crate::engine::{execute_tier0_interpreter_with_input, RuntimeValue};
use crate::linker::{link_modules, LinkOptions};
use crate::transpiler::{assemble_rls, program_to_rls};
use crate::verifier::{verify_module, verify_program};

const MAX_HEADER_BYTES: usize = 8192;
const MAX_KEY_LEN: usize = 256;
const MAX_BODY_LEN: usize = 65_536;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn load_rls(rel_path: &str) -> Result<RulProgram, String> {
    let full = repo_root().join(rel_path);
    let src = fs::read_to_string(&full).map_err(|e| format!("read {}: {e}", full.display()))?;
    assemble_rls(&src).map_err(|e| format!("assemble {}: {e}", full.display()))
}

fn unique_tmp_path(tag: &str) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let id = SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "rul_v08_http_{tag}_{}_{id}.elf",
        std::process::id()
    ))
}

fn run_exe_with_stdin(exe: &Path, stdin_bytes: &[u8]) -> Result<Vec<u8>, String> {
    let mut attempt = 0u32;
    loop {
        let spawn_res = Command::new(exe)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn();
        match spawn_res {
            Ok(mut child) => {
                if let Some(mut sin) = child.stdin.take() {
                    sin.write_all(stdin_bytes)
                        .map_err(|e| format!("write stdin {}: {e}", exe.display()))?;
                }
                let out = child
                    .wait_with_output()
                    .map_err(|e| format!("wait {}: {e}", exe.display()))?;
                if !out.status.success() {
                    return Err(format!(
                        "{} exited with {:?}, stderr={}",
                        exe.display(),
                        out.status,
                        String::from_utf8_lossy(&out.stderr)
                    ));
                }
                return Ok(out.stdout);
            }
            Err(e) if e.raw_os_error() == Some(26) && attempt < 64 => {
                attempt += 1;
                std::thread::sleep(Duration::from_micros(500));
            }
            Err(e) => return Err(format!("spawn {}: {e}", exe.display())),
        }
    }
}

fn scalar_i64(val: &RuntimeValue) -> Result<i64, String> {
    match val {
        RuntimeValue::TypedScalar(ts) => ts
            .as_i64()
            .ok_or_else(|| format!("expected I64 scalar, got {ts:?}")),
        other => Err(format!("expected I64 scalar, got {other:?}")),
    }
}

fn compile_and_run_tier0_eq_aot_bytes(
    prog: &RulProgram,
    input: &[u8],
    tag: &str,
) -> Result<(i64, Vec<u8>), String> {
    let t0 = execute_tier0_interpreter_with_input(prog, &[], input)
        .map_err(|e| format!("{tag}: Tier 0 failed: {e}"))?;
    let ret = scalar_i64(&t0.output)?;
    let t0_bytes = t0.output_bytes.unwrap_or_default();

    let exe = unique_tmp_path(tag);
    compile_rl_to_executable(prog, &exe).map_err(|e| format!("{tag}: AOT compile failed: {e}"))?;
    if let Ok(f) = File::open(&exe) {
        let _ = f.sync_all();
    }
    let aot_res = run_exe_with_stdin(&exe, input);
    let _ = fs::remove_file(&exe);
    let aot_bytes = aot_res.map_err(|e| format!("{tag}: AOT exec failed: {e}"))?;

    if t0_bytes != aot_bytes {
        return Err(format!(
            "{tag}: Tier 0 ({} B) != ELF64 AOT ({} B)",
            t0_bytes.len(),
            aot_bytes.len()
        ));
    }
    Ok((ret, aot_bytes))
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

// =========================================================================
// Safe-Rust Canonical HTTP/1.1 Reference Parser & Formatter
// =========================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
struct RefParsed {
    status: i64,     // 0=NEED_MORE, 1=OK, 400, 404, 405, 413
    consumed: usize, // exact consumed bytes
    method: i64,     // 0=OTHER, 1=GET, 2=PUT, 3=DELETE, 4=POST
    route: i64,      // 0=UNKNOWN, 1=HEALTH, 2=KV, 3=SHUTDOWN
    key_off: usize,  // offset into slice
    key_len: usize,  // 0 or 1..=256
    body_off: usize, // offset into slice
    body_len: usize, // 0..=65536
    keep_alive: i64, // 0 or 1
    http_minor: i64, // 0 or 1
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

fn ref_err(code: i64) -> RefParsed {
    RefParsed {
        status: code,
        consumed: 0,
        method: 0,
        route: 0,
        key_off: 0,
        key_len: 0,
        body_off: 0,
        body_len: 0,
        keep_alive: 0,
        http_minor: 0,
    }
}

fn ref_parse_req(buf: &[u8]) -> RefParsed {
    if buf.is_empty() {
        return ref_err(0);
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
            ref_err(400)
        } else {
            ref_err(0)
        };
    };

    // Request line up to first CRLF (reject bare CR/LF)
    let mut line_end: Option<usize> = None;
    for i in 0..header_end.saturating_sub(1) {
        let Some(&b) = buf.get(i) else {
            return ref_err(400);
        };
        if b == b'\n' {
            return ref_err(400);
        }
        if b == b'\r' {
            if buf.get(i + 1) != Some(&b'\n') {
                return ref_err(400);
            }
            line_end = Some(i);
            break;
        }
    }
    let Some(line_end) = line_end else {
        return ref_err(400);
    };
    if line_end == 0 {
        return ref_err(400);
    }

    let Some(req_line) = buf.get(0..line_end) else {
        return ref_err(400);
    };
    let mut sp_positions = Vec::new();
    for (idx, &b) in req_line.iter().enumerate() {
        if b == b' ' {
            sp_positions.push(idx);
        }
    }
    if sp_positions.len() != 2 {
        return ref_err(400);
    }
    let (Some(&sp1), Some(&sp2)) = (sp_positions.first(), sp_positions.get(1)) else {
        return ref_err(400);
    };
    if sp1 == 0 || sp2 <= sp1 + 1 {
        return ref_err(400);
    }

    let (Some(m_bytes), Some(p_bytes), Some(v_bytes)) = (
        req_line.get(0..sp1),
        req_line.get(sp1 + 1..sp2),
        req_line.get(sp2 + 1..line_end),
    ) else {
        return ref_err(400);
    };

    // Version
    let (http_minor, mut keep_alive) = match v_bytes {
        b"HTTP/1.1" => (1i64, 1i64),
        b"HTTP/1.0" => (0i64, 0i64),
        _ => return ref_err(400),
    };

    // Method
    if !m_bytes.iter().all(|&b| is_tchar(b)) {
        return ref_err(400);
    }
    let method = match m_bytes {
        b"GET" => 1,
        b"PUT" => 2,
        b"DELETE" => 3,
        b"POST" => 4,
        _ => 0,
    };

    // Path / route
    if p_bytes.first() != Some(&b'/') || !p_bytes.iter().all(|&b| (33..=126).contains(&b)) {
        return ref_err(400);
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
            return ref_err(400);
        }
        key_off = sp1 + 1 + 4;
        key_len = k.len();
        route_err = if (1..=3).contains(&method) { 0 } else { 405 };
    }

    // Headers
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
                return ref_err(400);
            };
            if b == b'\n' {
                return ref_err(400);
            }
            if b == b'\r' {
                if buf.get(i + 1) != Some(&b'\n') {
                    return ref_err(400);
                }
                hl_end = Some(i);
                break;
            }
        }
        let Some(hl_end) = hl_end else {
            return ref_err(400);
        };
        let Some(line) = buf.get(pos..hl_end) else {
            return ref_err(400);
        };
        let Some(colon) = line.iter().position(|&b| b == b':') else {
            return ref_err(400);
        };
        if colon == 0 {
            return ref_err(400);
        }
        let Some(name) = line.get(0..colon) else {
            return ref_err(400);
        };
        if !name.iter().all(|&b| is_tchar(b)) {
            return ref_err(400);
        }
        let raw_val = line.get(colon + 1..).unwrap_or(&[]);
        let val = trim_ows(raw_val);

        if name.eq_ignore_ascii_case(b"transfer-encoding") {
            return ref_err(400);
        } else if name.eq_ignore_ascii_case(b"content-length") {
            if seen_cl || val.is_empty() {
                return ref_err(400);
            }
            seen_cl = true;
            content_len = 0;
            for &b in val {
                if !b.is_ascii_digit() {
                    return ref_err(400);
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
        return ref_err(413);
    }
    let total_len = header_end + content_len;
    if buf.len() < total_len {
        return ref_err(0);
    }

    if conn_close {
        keep_alive = 0;
    } else if conn_keep {
        keep_alive = 1;
    }
    if route == 3 && method == 4 {
        keep_alive = 0;
    }

    let status = if route_err > 0 { route_err } else { 1 };
    RefParsed {
        status,
        consumed: total_len,
        method,
        route,
        key_off,
        key_len,
        body_off: header_end,
        body_len: content_len,
        keep_alive,
        http_minor,
    }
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

fn ref_fmt_wire(status: u16, keep_alive: bool, body: &[u8]) -> Vec<u8> {
    let reason = match status {
        200 => "200 OK",
        400 => "400 Bad Request",
        404 => "404 Not Found",
        405 => "405 Method Not Allowed",
        413 => "413 Content Too Large",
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

fn ref_fmt_for_parsed(parsed: &RefParsed, rx: &[u8]) -> Vec<u8> {
    let ka = parsed.keep_alive == 1;
    match parsed.status {
        1 => match (parsed.route, parsed.method) {
            (1, 1) => ref_fmt_wire(200, ka, b"ok"),
            (3, 4) => ref_fmt_wire(200, false, b"shutting down"),
            (2, 1) => {
                let body = rx
                    .get(parsed.body_off..parsed.body_off + parsed.body_len)
                    .unwrap_or(&[]);
                ref_fmt_wire(200, ka, body)
            }
            (2, 2) => ref_fmt_wire(200, ka, b"ok"),
            (2, 3) => ref_fmt_wire(200, ka, b"deleted"),
            _ => ref_fmt_wire(400, false, b"bad request"),
        },
        400 => ref_fmt_wire(400, false, b"bad request"),
        404 => ref_fmt_wire(404, ka, b"not found"),
        405 => ref_fmt_wire(405, ka, b"method not allowed"),
        413 => ref_fmt_wire(413, false, b"payload too large"),
        _ => Vec::new(),
    }
}

fn push_framed_case(stream: &mut Vec<u8>, payload: &[u8]) {
    let len_u32 = u32::try_from(payload.len()).unwrap_or(0);
    stream.extend_from_slice(&len_u32.to_le_bytes());
    stream.extend_from_slice(payload);
}

// =========================================================================
// AC-1: Verify, Region Isolation, Link Alongside All Stdlib & Round-Trip
// =========================================================================

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "AC-1 verifies ISA count, CAP_NONE static cost, Plain min_len==0 isolation, FuncRegionEffect rules, round-trip, and TaskSpawn linking alongside all stdlib modules"
)]
fn test_v08_stdlib_http_verify_link_and_roundtrip() -> Result<(), String> {
    // 1. Zero new opcodes from stdlib/http.rls: total ISA is 105 opcodes (103 v0.8 + 2 v0.9 FFI).
    let opcode_count = (0u8..=255u8)
        .filter(|&b| Opcode::from_u8(b).is_ok())
        .count();
    assert_eq!(opcode_count, 105, "stdlib/http.rls must add zero opcodes");

    // 2. Assemble, verify_module (cap 0x0 + StaticCostSummary), zero syscalls/chans/tasks,
    //    and lossless round-trip.
    let mod_http = load_rls("stdlib/http.rls")?;
    assert_eq!(
        mod_http.capability_mask, CAP_NONE,
        "stdlib/http.rls must be CAP_NONE (cap 0x0)"
    );
    for (idx, frame) in mod_http.nodes.iter().enumerate() {
        assert!(
            !frame.opcode.is_sys_op() && !frame.opcode.is_chan_op() && !frame.opcode.is_task_op(),
            "stdlib/http.rls node #{idx} uses forbidden OS/chan/task opcode {:?}",
            frame.opcode
        );
    }
    let summary = verify_module(&mod_http)
        .map_err(|e| format!("verify_module(stdlib/http.rls) failed: {e}"))?;
    assert!(
        summary.static_cost.is_some(),
        "CAP_NONE stdlib/http.rls must yield a StaticCostSummary"
    );

    // 3. Every RegionDecl in stdlib/http.rls must be RegionRole::Plain with min_len == 0.
    let mut region_count = 0usize;
    for proof in &mod_http.proofs {
        if proof.rule_kind == ProofRuleKind::RegionDecl {
            let (_elem, role) = ProofEntry::decode_region_decl_witness(proof.witness_node)
                .ok_or_else(|| {
                    format!("invalid region_decl witness at slot {}", proof.target_arena)
                })?;
            assert_eq!(
                role,
                RegionRole::Plain,
                "stdlib/http.rls slot {} must be RegionRole::Plain",
                proof.target_arena
            );
            assert_eq!(
                proof.bound_lo, 0,
                "stdlib/http.rls slot {} must have min_len == 0",
                proof.target_arena
            );
            region_count += 1;
        }
    }
    assert!(region_count >= 12, "expected http + kv Plain regions");

    // 4. Verify export naming prefix (zero collisions) & FuncRegionEffect pre_leased policy.
    let meta = LinkMetadata::from_bytes(&mod_http.link_meta)
        .map_err(|e| format!("decode link_meta: {e}"))?;
    let mut exported_funcs: BTreeMap<String, u16> = BTreeMap::new();
    for entry in &meta.entries {
        assert_eq!(
            entry.direction,
            LinkDirection::Export,
            "stdlib/http.rls must have zero imports (self-contained)"
        );
        match entry.kind {
            LinkSymbolKind::Region => {
                assert!(
                    entry.name.starts_with("http."),
                    "region export {} must start with http.",
                    entry.name
                );
            }
            LinkSymbolKind::Func => {
                assert!(
                    entry.name.starts_with("http::"),
                    "func export {} must start with http::",
                    entry.name
                );
                exported_funcs.insert(entry.name.clone(), entry.local_id);
            }
            LinkSymbolKind::Chan => {
                return Err(format!("unexpected chan export {}", entry.name));
            }
        }
    }

    // Collect pre_leased slots per func_id
    let mut pre_leased_by_func: HashMap<u16, Vec<u16>> = HashMap::new();
    for proof in &mod_http.proofs {
        if proof.rule_kind == ProofRuleKind::FuncRegionEffect {
            if let Some(eff) = proof.decode_func_region_effect() {
                if let Some(slot) = eff.slot {
                    if eff.pre == RegionState::Leased {
                        pre_leased_by_func
                            .entry(eff.func_id)
                            .or_default()
                            .push(slot);
                    }
                }
            }
        }
    }

    // Worker-callable KV / shard-envelope / formatter entry points must have pre_leased == 0.
    for name in [
        "http::kv_init",
        "http::kv_put",
        "http::kv_get",
        "http::kv_del",
        "http::unpack_shard_req",
        "http::pack_shard_resp",
        "http::unpack_shard_resp",
        "http::fmt_resp_fixed",
        "http::fmt_resp_env",
        "http::fmt_resp_kv",
        "http::kv_count",
        "http::kv_cap",
    ] {
        let fid = *exported_funcs
            .get(name)
            .ok_or_else(|| format!("missing required export {name}"))?;
        let leased = pre_leased_by_func.get(&fid).cloned().unwrap_or_default();
        assert!(
            leased.is_empty(),
            "{name} (func {fid}) must have pre_leased == 0, got {leased:?}"
        );
    }

    // Buffer-inspection helpers may lease ONLY Plain slot 0 (http.rx).
    for name in [
        "http::parse_req",
        "http::key_shard",
        "http::pack_shard_req",
        "http::fmt_resp_rx_body",
        "http::kv_put_rx",
        "http::kv_get_rx",
        "http::kv_del_rx",
    ] {
        let fid = *exported_funcs
            .get(name)
            .ok_or_else(|| format!("missing required export {name}"))?;
        let leased = pre_leased_by_func.get(&fid).cloned().unwrap_or_default();
        assert_eq!(
            leased,
            vec![0u16],
            "{name} should lease only Plain http.rx (slot 0)"
        );
    }
    assert_eq!(
        exported_funcs.len(),
        19,
        "all 19 exported http::* functions must be accounted for in pre_leased audit"
    );

    // 5. Lossless `.rl` binary and `.rls` text round-trip.
    let rl_bytes = mod_http.to_rl_bytes();
    let decoded =
        RulProgram::from_rl_bytes(&rl_bytes).map_err(|e| format!("from_rl_bytes: {e}"))?;
    assert_eq!(
        decoded, mod_http,
        "stdlib/http.rls binary round-trip mismatch"
    );
    let rls_roundtrip = program_to_rls(&decoded);
    let reassembled =
        assemble_rls(&rls_roundtrip).map_err(|e| format!("reassemble roundtrip: {e}"))?;
    assert_eq!(
        reassembled, mod_http,
        "stdlib/http.rls .rls round-trip mismatch"
    );

    // 6. Link stdlib/http.rls alongside stdlib/{vec,string,hashmap,io}.rls + a TaskSpawn worker
    //    and main module, proving zero symbol collisions and TaskSpawn O(1) region isolation.
    let mod_vec = load_rls("stdlib/vec.rls")?;
    let mod_str = load_rls("stdlib/string.rls")?;
    let mod_map = load_rls("stdlib/hashmap.rls")?;
    let mod_io = load_rls("stdlib/io.rls")?;

    let app_rls = r#"
cap TASK|STDIO|DIVERGE
export region std.io.in 0
export region std.io.out 1
import region http.rx 2
import region http.tx 3
import region http.req 4
import region http.kv_meta 5
import region http.kv_kmeta 6
import region http.kv_hash 7
import region http.kv_vmeta 8
import region http.kv_keys 9
import region http.kv_vals 10
import region http.kv_kmeta_s 11
import region http.kv_hash_s 12
import region http.kv_vmeta_s 13
import region http.kv_keys_s 14
import region http.kv_vals_s 15
import func http::parse_req 0
import func http::fmt_resp_fixed 1
import func http::kv_init 2
import func http::kv_cap 3
import func str::utf8_validate 4
import func map::count 5
import func vec::len 6
import func io::fmt_u64_out 7
import region map.meta 16
import region vec.meta 17
import region io.out 18

data seg 0 "GET /health HTTP/1.1\r\nHost: x\r\n\r\n"
proof 2 rule=loop_bound target=0 lo=0 hi=64 witness=0

proof 3 rule=region_decl target=0 lo=0 hi=134217728 witness=u8:input
proof 4 rule=region_decl target=1 lo=0 hi=268435456 witness=u8:output
proof 5 rule=region_decl target=2 lo=0 hi=1048576 witness=u8:plain
proof 6 rule=region_decl target=3 lo=0 hi=1048576 witness=u8:plain
proof 7 rule=region_decl target=4 lo=0 hi=16 witness=i64:plain
proof 8 rule=region_decl target=5 lo=0 hi=16 witness=i64:plain
proof 9 rule=region_decl target=6 lo=0 hi=1048576 witness=i64:plain
proof 10 rule=region_decl target=7 lo=0 hi=1048576 witness=i64:plain
proof 11 rule=region_decl target=8 lo=0 hi=1048576 witness=i64:plain
proof 12 rule=region_decl target=9 lo=0 hi=16777216 witness=u8:plain
proof 13 rule=region_decl target=10 lo=0 hi=67108864 witness=u8:plain
proof 14 rule=region_decl target=11 lo=0 hi=1048576 witness=i64:plain
proof 15 rule=region_decl target=12 lo=0 hi=1048576 witness=i64:plain
proof 16 rule=region_decl target=13 lo=0 hi=1048576 witness=i64:plain
proof 17 rule=region_decl target=14 lo=0 hi=16777216 witness=u8:plain
proof 18 rule=region_decl target=15 lo=0 hi=67108864 witness=u8:plain
proof 19 rule=region_decl target=16 lo=8 hi=8 witness=i64:plain
proof 20 rule=region_decl target=17 lo=4096 hi=4096 witness=i64:plain
proof 21 rule=region_decl target=18 lo=65536 hi=65536 witness=u8:plain

proof 22 rule=func_sig target=0 lo=2 hi=i64,i64 witness=i64
proof 23 rule=func_sig target=1 lo=3 hi=i64,i64,i64 witness=i64
proof 24 rule=func_sig target=2 lo=1 hi=i64 witness=i64
proof 25 rule=func_sig target=3 lo=0 hi=0 witness=i64
proof 26 rule=func_sig target=4 lo=2 hi=i64,i64 witness=i64
proof 27 rule=func_sig target=5 lo=0 hi=0 witness=i64
proof 28 rule=func_sig target=6 lo=1 hi=i64 witness=i64
proof 29 rule=func_sig target=7 lo=2 hi=i64,i64 witness=i64
proof 30 rule=func_sig target=8 lo=1 hi=i64 witness=i64
proof 31 rule=func_sig target=9 lo=0 hi=0 witness=i64

proof 32 rule=func_region_effect func=0 slot=2 pre=leased post=leased
proof 33 rule=func_region_effect func=0 slot=4 pre=owned post=owned
proof 34 rule=func_region_effect func=1 slot=3 pre=owned post=owned
proof 35 rule=func_region_effect func=2 slot=5 pre=owned post=owned
proof 36 rule=func_region_effect func=2 slot=6 pre=owned post=owned
proof 37 rule=func_region_effect func=2 slot=7 pre=owned post=owned
proof 38 rule=func_region_effect func=2 slot=8 pre=owned post=owned
proof 39 rule=func_region_effect func=2 slot=9 pre=owned post=owned
proof 40 rule=func_region_effect func=2 slot=10 pre=owned post=owned
proof 41 rule=func_region_effect func=2 slot=11 pre=owned post=owned
proof 42 rule=func_region_effect func=2 slot=12 pre=owned post=owned
proof 43 rule=func_region_effect func=2 slot=13 pre=owned post=owned
proof 44 rule=func_region_effect func=2 slot=14 pre=owned post=owned
proof 45 rule=func_region_effect func=2 slot=15 pre=owned post=owned
proof 46 rule=func_region_effect func=3 slot=5 pre=owned post=owned
proof 47 rule=func_region_effect func=4 slot=0 pre=leased post=leased
proof 48 rule=func_region_effect func=5 slot=16 pre=owned post=owned
proof 49 rule=func_region_effect func=6 slot=17 pre=owned post=owned
proof 50 rule=func_region_effect func=7 slot=18 pre=owned post=owned

# Worker (func 8) touches ONLY Plain min_len==0 http.* regions, pre_leased == 0!
proof 51 rule=func_region_effect func=8 slot=2 pre=owned post=owned
proof 52 rule=func_region_effect func=8 slot=3 pre=owned post=owned
proof 53 rule=func_region_effect func=8 slot=4 pre=owned post=owned
proof 54 rule=func_region_effect func=8 slot=5 pre=owned post=owned
proof 55 rule=func_region_effect func=8 slot=6 pre=owned post=owned
proof 56 rule=func_region_effect func=8 slot=7 pre=owned post=owned
proof 57 rule=func_region_effect func=8 slot=8 pre=owned post=owned
proof 58 rule=func_region_effect func=8 slot=9 pre=owned post=owned
proof 59 rule=func_region_effect func=8 slot=10 pre=owned post=owned
proof 60 rule=func_region_effect func=8 slot=11 pre=owned post=owned
proof 61 rule=func_region_effect func=8 slot=12 pre=owned post=owned
proof 62 rule=func_region_effect func=8 slot=13 pre=owned post=owned
proof 63 rule=func_region_effect func=8 slot=14 pre=owned post=owned
proof 64 rule=func_region_effect func=8 slot=15 pre=owned post=owned

# Main (func 9) links std.io.in/out, map, vec, io, AND spawns worker 8
proof 65 rule=func_region_effect func=9 slot=0 pre=owned post=owned
proof 66 rule=func_region_effect func=9 slot=1 pre=owned post=owned
proof 67 rule=func_region_effect func=9 slot=16 pre=owned post=owned
proof 68 rule=func_region_effect func=9 slot=17 pre=owned post=owned
proof 69 rule=func_region_effect func=9 slot=18 pre=owned post=owned

# fn 8: worker(init_cap: i64) -> parsed_status * 10000 + written_bytes * 100 + kv_cap
node $f8 = Func i64x1 a=8 b=0
node $p0 = LocalGet i64x1 a=0 b=0
node $c0 = ConstI64 i64x1 const_i64=0
node $c1 = ConstI64 i64x1 const_i64=1
node $c33 = ConstI64 i64x1 const_i64=33
node $c100 = ConstI64 i64x1 const_i64=100
node $c10000 = ConstI64 i64x1 const_i64=10000
node $rn = RegionNew u8x1 a=2 b=$c33
node $si = LocalSet i64x1 a=1 b=$c0
node $blk = Block i64x1 a=0 b=0
node $lp = Loop i64x1 proof=2 a=0 b=0
node $i = LocalGet i64x1 a=1 b=0
node $lt = CmpLt maskx1 a=$i b=$c33
node $nt = MaskNot maskx1 a=$lt b=0
node $br = BrIf i64x1 a=$nt b=1
node $cb = ConstDataLoad u8x1 a=0 b=$i
node $st = RegionStore u8x1 a=2 b=$i c=$cb
node $ni = Add i64x1 a=$i b=$c1
node $si2 = LocalSet i64x1 a=1 b=$ni
node $bk = Br i64x1 a=0 b=0
node $e1 = End i64x1 a=0 b=0
node $e2 = End i64x1 a=0 b=0
node $ls_rx = RegionLease u8x1 a=2 b=0
node $pst = Call i64x1 a=0 b=$c0 c=$c33
node $el_rx = RegionEndLease u8x1 a=2 b=0
node $ca_f = CallArg i64x1 a=$c1 b=none
node $wlen = Call i64x1 a=1 b=$c0 c=$c0
node $kcap_init = Call i64x1 a=2 b=$p0 c=none
node $kcap = Call i64x1 a=3 b=none c=none
node $t0 = Mul i64x1 a=$pst b=$c10000
node $t1 = Mul i64x1 a=$wlen b=$c100
node $s0 = Add i64x1 a=$t0 b=$t1
node $s1 = Add i64x1 a=$s0 b=$kcap
node $ret8 = Return i64x1 a=$s1 b=0
node $end8 = End i64x1 a=0 b=0

# fn 9: main() -> worker_res + utf8_ok + map_cnt + fmt_digits
node $f9 = Func i64x1 a=9 b=0
node $z = ConstI64 i64x1 const_i64=0
node $c16 = ConstI64 i64x1 const_i64=16
node $c42 = ConstI64 i64x1 const_i64=42
node $h = TaskSpawn i64x1 a=8 b=$c16 c=none
node $wres = TaskJoin i64x1 a=$h b=0
node $li = RegionLease u8x1 a=0 b=0
node $uok = Call i64x1 a=4 b=$z c=$z
node $eli = RegionEndLease u8x1 a=0 b=0
node $mc = Call i64x1 a=5 b=none c=none
node $fd = Call i64x1 a=7 b=$z c=$c42
node $a0 = Add i64x1 a=$wres b=$uok
node $a1 = Add i64x1 a=$a0 b=$mc
node $a2 = Add i64x1 a=$a1 b=$fd
node $ret9 = Return i64x1 a=$a2 b=0
node $end9 = End i64x1 a=0 b=0
output $f9
"#;
    let mod_app = assemble_rls(app_rls).map_err(|e| format!("assemble app: {e}"))?;
    let linked = link_modules(
        &[mod_http, mod_vec, mod_str, mod_map, mod_io, mod_app],
        &LinkOptions::default(),
    )
    .map_err(|e| format!("link_modules with all stdlib failed: {e}"))?;

    verify_program(&linked.program)
        .map_err(|e| format!("verify_program(linked all stdlib) failed: {e}"))?;

    let (ret, out_bytes) =
        compile_and_run_tier0_eq_aot_bytes(&linked.program, b"", "ac1_all_stdlib_link")?;
    assert!(out_bytes.is_empty());
    // "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 2\r\nConnection: keep-alive\r\n\r\nok"
    // = 59 + 1 + 28 + 2 = 90 bytes
    // wres = 1 * 10000 + 90 * 100 + 16 = 19016; uok = 1; mc = 0; fd = 2 => 19019
    assert_eq!(ret, 19_019);
    Ok(())
}

// =========================================================================
// AC-2: Streaming Partial-Segment, Pipelined, Errors & Formatter Equivalence
// =========================================================================

fn build_ac2_parser_formatter_harness() -> Result<RulProgram, String> {
    let mod_http = load_rls("stdlib/http.rls")?;

    // Harness binary input protocol on std.io.in:
    //   Sequence of framed test cases: [u32_le payload_len][payload_bytes...]
    // For each case:
    //   1. Copy payload_bytes into http.rx[0..payload_len].
    //   2. Repeatedly call http::parse_req(cursor, rem) (under RegionLease(http.rx)) to handle
    //      pipelining:
    //      - For each iteration, append a 40-byte record to std.io.out:
    //        [status:i64, consumed:i64, method:i64, route:i64, keep_alive:i64]
    //      - If status == 0 (NEED_MORE): break out of case loop.
    //      - Else format wire response into http.tx[0..]:
    //        * status == 1 && route == 1 (HEALTH): fmt_resp_fixed(0, 0, ka)
    //        * status == 1 && route == 3 (SHUTDOWN): fmt_resp_fixed(0, 2, ka)
    //        * status == 1 && route == 2 && method == 1 (GET): fmt_resp_rx_body(0, body_off, body_len, ka)
    //        * status == 1 && route == 2 && method == 2 (PUT): fmt_resp_fixed(0, 0, ka)
    //        * status == 1 && route == 2 && method == 3 (DELETE): fmt_resp_fixed(0, 1, ka)
    //        * status in {400, 404, 405, 413}: fmt_resp_fixed(0, status, ka)
    //        Append [resp_len:u32_le][resp_bytes...] to std.io.out.
    //      - If status == 400 || status == 413 || consumed == 0: break out of case loop.
    //      - Else cursor += consumed, rem -= consumed; if rem == 0 break.
    let harness_rls = r#"
cap DIVERGE
export region std.io.in 0
export region std.io.out 1
import region http.rx 2
import region http.tx 3
import region http.req 4
import func http::parse_req 0
import func http::fmt_resp_fixed 1
import func http::fmt_resp_rx_body 2

proof 1 rule=region_decl target=0 lo=0 hi=134217728 witness=u8:input
proof 2 rule=region_decl target=1 lo=0 hi=268435456 witness=u8:output
proof 3 rule=region_decl target=2 lo=0 hi=1048576 witness=u8:plain
proof 4 rule=region_decl target=3 lo=0 hi=1048576 witness=u8:plain
proof 5 rule=region_decl target=4 lo=0 hi=16 witness=i64:plain

proof 6 rule=func_sig target=0 lo=2 hi=i64,i64 witness=i64
proof 7 rule=func_sig target=1 lo=3 hi=i64,i64,i64 witness=i64
proof 8 rule=func_sig target=2 lo=4 hi=i64,i64,i64,i64 witness=i64
proof 9 rule=func_sig target=3 lo=1 hi=i64 witness=void
proof 10 rule=func_sig target=4 lo=1 hi=i64 witness=void
proof 11 rule=func_sig target=5 lo=0 hi=0 witness=i64

proof 12 rule=func_region_effect func=0 slot=2 pre=leased post=leased
proof 13 rule=func_region_effect func=0 slot=4 pre=owned post=owned
proof 14 rule=func_region_effect func=1 slot=3 pre=owned post=owned
proof 15 rule=func_region_effect func=2 slot=2 pre=leased post=leased
proof 16 rule=func_region_effect func=2 slot=3 pre=owned post=owned
proof 17 rule=func_region_effect func=3 slot=1 pre=owned post=owned
proof 18 rule=func_region_effect func=4 slot=1 pre=owned post=owned
proof 19 rule=func_region_effect func=5 slot=0 pre=owned post=owned
proof 20 rule=func_region_effect func=5 slot=1 pre=owned post=owned
proof 21 rule=func_region_effect func=5 slot=2 pre=owned post=owned
proof 22 rule=func_region_effect func=5 slot=3 pre=owned post=owned
proof 23 rule=func_region_effect func=5 slot=4 pre=owned post=owned

# fn 3: emit_i64_le(val) -> void (appends 8 bytes to std.io.out)
node $f3 = Func i64x1 a=3 b=0
node $v3 = LocalGet i64x1 a=0 b=0
node $c8 = ConstI64 i64x1 const_i64=8
node $base3 = RegionLen i64x1 a=1 b=0
node $g3 = RegionGrow i64x1 a=1 b=$c8
node $z3 = ConstI64 i64x1 const_i64=0
node $one3 = ConstI64 i64x1 const_i64=1
node $si3 = LocalSet i64x1 a=1 b=$z3
node $blk3 = Block i64x1 a=0 b=0
node $lp3 = Loop i64x1 a=0 b=0
node $i3 = LocalGet i64x1 a=1 b=0
node $lt3 = CmpLt maskx1 a=$i3 b=$c8
node $nt3 = MaskNot maskx1 a=$lt3 b=0
node $br3 = BrIf i64x1 a=$nt3 b=1
node $sh3 = Mul i64x1 a=$i3 b=$c8
node $sv3 = ShrU i64x1 a=$v3 b=$sh3
node $b3 = Cast u8x1 a=$sv3 b=0
node $dst3 = Add i64x1 a=$base3 b=$i3
node $st3 = RegionStore u8x1 a=1 b=$dst3 c=$b3
node $ni3 = Add i64x1 a=$i3 b=$one3
node $si3b = LocalSet i64x1 a=1 b=$ni3
node $bk3 = Br i64x1 a=0 b=0
node $e3a = End i64x1 a=0 b=0
node $e3b = End i64x1 a=0 b=0
node $end3 = End i64x1 a=0 b=0

# fn 4: emit_u32_le(val) -> void (appends 4 bytes to std.io.out)
node $f4 = Func i64x1 a=4 b=0
node $v4 = LocalGet i64x1 a=0 b=0
node $c4 = ConstI64 i64x1 const_i64=4
node $c8b = ConstI64 i64x1 const_i64=8
node $base4 = RegionLen i64x1 a=1 b=0
node $g4 = RegionGrow i64x1 a=1 b=$c4
node $z4 = ConstI64 i64x1 const_i64=0
node $one4 = ConstI64 i64x1 const_i64=1
node $si4 = LocalSet i64x1 a=1 b=$z4
node $blk4 = Block i64x1 a=0 b=0
node $lp4 = Loop i64x1 a=0 b=0
node $i4 = LocalGet i64x1 a=1 b=0
node $lt4 = CmpLt maskx1 a=$i4 b=$c4
node $nt4 = MaskNot maskx1 a=$lt4 b=0
node $br4 = BrIf i64x1 a=$nt4 b=1
node $sh4 = Mul i64x1 a=$i4 b=$c8b
node $sv4 = ShrU i64x1 a=$v4 b=$sh4
node $b4 = Cast u8x1 a=$sv4 b=0
node $dst4 = Add i64x1 a=$base4 b=$i4
node $st4 = RegionStore u8x1 a=1 b=$dst4 c=$b4
node $ni4 = Add i64x1 a=$i4 b=$one4
node $si4b = LocalSet i64x1 a=1 b=$ni4
node $bk4 = Br i64x1 a=0 b=0
node $e4a = End i64x1 a=0 b=0
node $e4b = End i64x1 a=0 b=0
node $end4 = End i64x1 a=0 b=0

# fn 5: main() -> case_count
node $f5 = Func i64x1 a=5 b=0
node $in_len = RegionLen i64x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $c1 = ConstI64 i64x1 const_i64=1
node $c2 = ConstI64 i64x1 const_i64=2
node $c3 = ConstI64 i64x1 const_i64=3
node $c4 = ConstI64 i64x1 const_i64=4
node $c6 = ConstI64 i64x1 const_i64=6
node $c7 = ConstI64 i64x1 const_i64=7
node $c8 = ConstI64 i64x1 const_i64=8
node $c16 = ConstI64 i64x1 const_i64=16
node $c24 = ConstI64 i64x1 const_i64=24
node $c32 = ConstI64 i64x1 const_i64=32
node $orig_magic = ConstI64 i64x1 const_i64=72623859790382856
node $tok_lo = ConstI64 i64x1 const_i64=305419896
node $c_neg1 = ConstI64 i64x1 const_i64=-1
node $c400 = ConstI64 i64x1 const_i64=400
node $c413 = ConstI64 i64x1 const_i64=413

# locals: 0=in_pos, 1=cases, 2=plen, 3=i, 4=cur, 5=rem, 6=st, 7=cons, 8=meth, 9=route, 10=ka, 11=wlen, 12=out_base
node $s0 = LocalSet i64x1 a=0 b=$z
node $s1 = LocalSet i64x1 a=1 b=$z
node $s2 = LocalSet i64x1 a=2 b=$z
node $s3 = LocalSet i64x1 a=3 b=$z
node $s4 = LocalSet i64x1 a=4 b=$z
node $s5 = LocalSet i64x1 a=5 b=$z
node $s6 = LocalSet i64x1 a=6 b=$z
node $s7 = LocalSet i64x1 a=7 b=$z
node $s8 = LocalSet i64x1 a=8 b=$z
node $s9 = LocalSet i64x1 a=9 b=$z
node $s10 = LocalSet i64x1 a=10 b=$z
node $s11 = LocalSet i64x1 a=11 b=$z
node $s12 = LocalSet i64x1 a=12 b=$z

node $blk_outer = Block i64x1 a=0 b=0
node $lp_outer = Loop i64x1 a=0 b=0
node $ip = LocalGet i64x1 a=0 b=0
node $ip4 = Add i64x1 a=$ip b=$c4
node $has_hdr = CmpGt maskx1 a=$ip4 b=$in_len
node $br_done = BrIf i64x1 a=$has_hdr b=1

# Read u32_le plen from std.io.in[ip..ip+4]
node $rb0 = RegionLoad u8x1 a=0 b=$ip
node $p1 = Add i64x1 a=$ip b=$c1
node $rb1 = RegionLoad u8x1 a=0 b=$p1
node $p2 = Add i64x1 a=$ip b=$c2
node $rb2 = RegionLoad u8x1 a=0 b=$p2
node $p3 = Add i64x1 a=$ip b=$c3
node $rb3 = RegionLoad u8x1 a=0 b=$p3
node $u0 = Cast i64x1 a=$rb0 b=0
node $u1 = Cast i64x1 a=$rb1 b=0
node $u2 = Cast i64x1 a=$rb2 b=0
node $u3 = Cast i64x1 a=$rb3 b=0
node $sh1 = Shl i64x1 a=$u1 b=$c8
node $sh2 = Shl i64x1 a=$u2 b=$c16
node $sh3 = Shl i64x1 a=$u3 b=$c24
node $or01 = BitOr i64x1 a=$u0 b=$sh1
node $or23 = BitOr i64x1 a=$sh2 b=$sh3
node $plen = BitOr i64x1 a=$or01 b=$or23
node $splen = LocalSet i64x1 a=2 b=$plen
node $sip1 = LocalSet i64x1 a=0 b=$ip4

# Copy payload into http.rx[0..plen]
node $rnew_rx = RegionNew u8x1 a=2 b=$plen
node $si_cp = LocalSet i64x1 a=3 b=$z
node $blk_cp = Block i64x1 a=0 b=0
node $lp_cp = Loop i64x1 a=0 b=0
node $ci = LocalGet i64x1 a=3 b=0
node $lt_cp = CmpLt maskx1 a=$ci b=$plen
node $nt_cp = MaskNot maskx1 a=$lt_cp b=0
node $br_cp = BrIf i64x1 a=$nt_cp b=1
node $src_p = Add i64x1 a=$ip4 b=$ci
node $bv = RegionLoad u8x1 a=0 b=$src_p
node $st_rx = RegionStore u8x1 a=2 b=$ci c=$bv
node $nci = Add i64x1 a=$ci b=$c1
node $si_cp2 = LocalSet i64x1 a=3 b=$nci
node $bk_cp = Br i64x1 a=0 b=0
node $ecp1 = End i64x1 a=0 b=0
node $ecp2 = End i64x1 a=0 b=0

node $next_ip = Add i64x1 a=$ip4 b=$plen
node $sip2 = LocalSet i64x1 a=0 b=$next_ip

# Pipelined parse loop on http.rx
node $scur = LocalSet i64x1 a=4 b=$z
node $srem = LocalSet i64x1 a=5 b=$plen
node $blk_pipe = Block i64x1 a=0 b=0
node $lp_pipe = Loop i64x1 a=0 b=0
node $cur = LocalGet i64x1 a=4 b=0
node $rem = LocalGet i64x1 a=5 b=0

node $lease1 = RegionLease u8x1 a=2 b=0
node $st = Call i64x1 a=0 b=$cur c=$rem
node $unlease1 = RegionEndLease u8x1 a=2 b=0

node $cons = RegionLoad i64x1 a=4 b=$c1
node $meth = RegionLoad i64x1 a=4 b=$c2
node $route = RegionLoad i64x1 a=4 b=$c3
node $ka = RegionLoad i64x1 a=4 b=$c8
node $sst = LocalSet i64x1 a=6 b=$st
node $scons = LocalSet i64x1 a=7 b=$cons
node $smeth = LocalSet i64x1 a=8 b=$meth
node $sroute = LocalSet i64x1 a=9 b=$route
node $ska = LocalSet i64x1 a=10 b=$ka

# Emit 5 i64 fields: status, consumed, method, route, keep_alive
node $em0 = Call i64x1 a=3 b=$st c=none
node $em1 = Call i64x1 a=3 b=$cons c=none
node $em2 = Call i64x1 a=3 b=$meth c=none
node $em3 = Call i64x1 a=3 b=$route c=none
node $em4 = Call i64x1 a=3 b=$ka c=none

# If NEED_MORE (0), stop this case
node $is_nm = CmpEq maskx1 a=$st b=$z
node $br_nm = BrIf i64x1 a=$is_nm b=1

# Format wire response into http.tx[0..]
node $sw0 = LocalSet i64x1 a=11 b=$z
node $is_ok = CmpEq maskx1 a=$st b=$c1
node $if_ok = If i64x1 a=$is_ok b=0
node $is_r1 = CmpEq maskx1 a=$route b=$c1
node $if_r1 = If i64x1 a=$is_r1 b=0
node $ca_r1 = CallArg i64x1 a=$ka b=none
node $wr1 = Call i64x1 a=1 b=$z c=$z
node $sw1 = LocalSet i64x1 a=11 b=$wr1
node $el_r1 = Else i64x1 a=0 b=0
node $is_r3 = CmpEq maskx1 a=$route b=$c3
node $if_r3 = If i64x1 a=$is_r3 b=0
node $ca_r3 = CallArg i64x1 a=$ka b=none
node $wr3 = Call i64x1 a=1 b=$z c=$c2
node $sw3 = LocalSet i64x1 a=11 b=$wr3
node $el_r3 = Else i64x1 a=0 b=0
# route == 2 (KV)
node $is_m1 = CmpEq maskx1 a=$meth b=$c1
node $if_m1 = If i64x1 a=$is_m1 b=0
node $boff = RegionLoad i64x1 a=4 b=$c6
node $blen = RegionLoad i64x1 a=4 b=$c7
node $lease2 = RegionLease u8x1 a=2 b=0
node $ca_m1 = CallArg i64x1 a=$blen b=$ka
node $wm1 = Call i64x1 a=2 b=$z c=$boff
node $unlease2 = RegionEndLease u8x1 a=2 b=0
node $swm1 = LocalSet i64x1 a=11 b=$wm1
node $el_m1 = Else i64x1 a=0 b=0
node $is_m2 = CmpEq maskx1 a=$meth b=$c2
node $if_m2 = If i64x1 a=$is_m2 b=0
node $ca_m2 = CallArg i64x1 a=$ka b=none
node $wm2 = Call i64x1 a=1 b=$z c=$z
node $swm2 = LocalSet i64x1 a=11 b=$wm2
node $el_m2 = Else i64x1 a=0 b=0
node $ca_m3 = CallArg i64x1 a=$ka b=none
node $wm3 = Call i64x1 a=1 b=$z c=$c1
node $swm3 = LocalSet i64x1 a=11 b=$wm3
node $em2_end = End i64x1 a=0 b=0
node $em1_end = End i64x1 a=0 b=0
node $er3_end = End i64x1 a=0 b=0
node $er1_end = End i64x1 a=0 b=0
node $el_ok = Else i64x1 a=0 b=0
# Error status (400 / 404 / 405 / 413)
node $ca_err = CallArg i64x1 a=$ka b=none
node $werr = Call i64x1 a=1 b=$z c=$st
node $swerr = LocalSet i64x1 a=11 b=$werr
node $eok_end = End i64x1 a=0 b=0

# Append [wlen:u32_le][http.tx[0..wlen]] to std.io.out
node $wlen = LocalGet i64x1 a=11 b=0
node $ew = Call i64x1 a=4 b=$wlen c=none
node $ob = RegionLen i64x1 a=1 b=0
node $sob = LocalSet i64x1 a=12 b=$ob
node $go = RegionGrow i64x1 a=1 b=$wlen
node $si_tx = LocalSet i64x1 a=3 b=$z
node $blk_tx = Block i64x1 a=0 b=0
node $lp_tx = Loop i64x1 a=0 b=0
node $ti = LocalGet i64x1 a=3 b=0
node $lt_tx = CmpLt maskx1 a=$ti b=$wlen
node $nt_tx = MaskNot maskx1 a=$lt_tx b=0
node $br_tx = BrIf i64x1 a=$nt_tx b=1
node $tb = RegionLoad u8x1 a=3 b=$ti
node $tdst = Add i64x1 a=$ob b=$ti
node $tst = RegionStore u8x1 a=1 b=$tdst c=$tb
node $nti = Add i64x1 a=$ti b=$c1
node $si_tx2 = LocalSet i64x1 a=3 b=$nti
node $bk_tx = Br i64x1 a=0 b=0
node $etx1 = End i64x1 a=0 b=0
node $etx2 = End i64x1 a=0 b=0

# Stop pipelining on 400, 413, or consumed == 0, or rem == consumed
node $is_400 = CmpEq maskx1 a=$st b=$c400
node $is_413 = CmpEq maskx1 a=$st b=$c413
node $is_cz = CmpEq maskx1 a=$cons b=$z
node $stop1 = MaskOr maskx1 a=$is_400 b=$is_413
node $stop2 = MaskOr maskx1 a=$stop1 b=$is_cz
node $br_stop = BrIf i64x1 a=$stop2 b=1

node $ncur = Add i64x1 a=$cur b=$cons
node $nrem = Sub i64x1 a=$rem b=$cons
node $scur2 = LocalSet i64x1 a=4 b=$ncur
node $srem2 = LocalSet i64x1 a=5 b=$nrem
node $rem_z = CmpEq maskx1 a=$nrem b=$z
node $br_rem = BrIf i64x1 a=$rem_z b=1
node $bk_pipe = Br i64x1 a=0 b=0
node $ep1 = End i64x1 a=0 b=0
node $ep2 = End i64x1 a=0 b=0

node $cc = LocalGet i64x1 a=1 b=0
node $ncc = Add i64x1 a=$cc b=$c1
node $scc = LocalSet i64x1 a=1 b=$ncc
node $bk_out = Br i64x1 a=0 b=0
node $eo1 = End i64x1 a=0 b=0
node $eo2 = End i64x1 a=0 b=0

node $tot_cases = LocalGet i64x1 a=1 b=0
node $ret5 = Return i64x1 a=$tot_cases b=0
node $end5 = End i64x1 a=0 b=0
output $f5
"#;

    let mod_harness =
        assemble_rls(harness_rls).map_err(|e| format!("assemble ac2 harness: {e}"))?;
    let linked = link_modules(&[mod_http, mod_harness], &LinkOptions::default())
        .map_err(|e| format!("link ac2 harness: {e}"))?;
    verify_program(&linked.program).map_err(|e| format!("verify ac2 harness: {e}"))?;
    Ok(linked.program)
}

fn run_ref_ac2_stream(input: &[u8]) -> Result<(i64, Vec<u8>), String> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    let mut cases = 0i64;
    while pos + 4 <= input.len() {
        let len_bytes: [u8; 4] = input
            .get(pos..pos + 4)
            .ok_or_else(|| "truncated case len".to_owned())?
            .try_into()
            .map_err(|_e| "len slice".to_owned())?;
        let plen = u32::from_le_bytes(len_bytes) as usize;
        pos += 4;
        let payload = input
            .get(pos..pos + plen)
            .ok_or_else(|| "truncated payload".to_owned())?;
        pos += plen;

        let mut cur = 0usize;
        let mut rem = plen;
        loop {
            let slice = payload.get(cur..cur + rem).unwrap_or(&[]);
            let p = ref_parse_req(slice);
            out.extend_from_slice(&p.status.to_le_bytes());
            out.extend_from_slice(&(p.consumed as i64).to_le_bytes());
            out.extend_from_slice(&p.method.to_le_bytes());
            out.extend_from_slice(&p.route.to_le_bytes());
            out.extend_from_slice(&p.keep_alive.to_le_bytes());
            if p.status == 0 {
                break;
            }
            let wire = ref_fmt_for_parsed(&p, slice);
            let wlen_u32 = u32::try_from(wire.len()).unwrap_or(0);
            out.extend_from_slice(&wlen_u32.to_le_bytes());
            out.extend_from_slice(&wire);
            if p.status == 400 || p.status == 413 || p.consumed == 0 {
                break;
            }
            cur += p.consumed;
            rem -= p.consumed;
            if rem == 0 {
                break;
            }
        }
        cases += 1;
    }
    Ok((cases, out))
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "AC-2 exhaustively tests 1-byte/multi-chunk streaming, 8192B header boundary, pipelining, all methods/routes/headers/error codes, and 64 KiB bodies across Tier 0 == AOT == Rust reference"
)]
fn test_v08_stdlib_http_streaming_pipelined_and_errors_tier0_vs_aot() -> Result<(), String> {
    let prog = build_ac2_parser_formatter_harness()?;
    let mut stream: Vec<u8> = Vec::new();

    // 1. Exhaustive 1-byte streaming boundary splits on a PUT request with binary body (including 0x00)
    //    and mixed-case headers.
    let sample_put = b"PUT /kv/alpha_1.2:3~4-5 HTTP/1.1\r\nHost: localhost\r\nCoNtEnT-LeNgTh: 11\r\nConnection: Keep-Alive\r\n\r\nhello\x00world";
    for prefix_len in 0..=sample_put.len() {
        let slice = sample_put.get(..prefix_len).unwrap_or(&[]);
        push_framed_case(&mut stream, slice);
    }

    // 2. MAX_HEADER_BYTES = 8192 exact boundary tests:
    //    - 8192 bytes ending in \r\n\r\n -> 1 (OK)
    //    - 8191 bytes without \r\n\r\n -> 0 (NEED_MORE)
    //    - 8192 bytes without \r\n\r\n -> 400 Bad Request
    //    - 8193 bytes ending in \r\n\r\n -> 400 Bad Request
    let pfx_h = b"GET /health HTTP/1.1\r\nX-Pad: ";
    let exact_8192 = {
        let mut v = pfx_h.to_vec();
        v.resize(MAX_HEADER_BYTES - 4, b'A');
        v.extend_from_slice(b"\r\n\r\n");
        v
    };
    assert_eq!(exact_8192.len(), MAX_HEADER_BYTES);
    push_framed_case(&mut stream, &exact_8192);
    push_framed_case(
        &mut stream,
        exact_8192.get(..MAX_HEADER_BYTES - 1).unwrap_or(&[]),
    );

    let no_end_8192 = {
        let mut v = pfx_h.to_vec();
        v.resize(MAX_HEADER_BYTES, b'B');
        v
    };
    push_framed_case(&mut stream, &no_end_8192);

    let over_8193 = {
        let mut v = pfx_h.to_vec();
        v.resize(MAX_HEADER_BYTES - 3, b'C');
        v.extend_from_slice(b"\r\n\r\n");
        v
    };
    assert_eq!(over_8193.len(), MAX_HEADER_BYTES + 1);
    push_framed_case(&mut stream, &over_8193);

    // 3. Pipelined back-to-back requests (6 complete + 1 partial trailing fragment) in one buffer.
    let mut pipelined = Vec::new();
    pipelined.extend_from_slice(b"GET /health HTTP/1.1\r\nHost: h\r\n\r\n");
    pipelined.extend_from_slice(b"PUT /kv/k1 HTTP/1.1\r\ncontent-length: 5\r\n\r\nval_1");
    pipelined.extend_from_slice(
        b"GET /kv/k1 HTTP/1.1\r\nCONNECTION: KEEP-ALIVE\r\nContent-Length: 4\r\n\r\n\x00\r\n!",
    );
    pipelined.extend_from_slice(b"DELETE /kv/k1 HTTP/1.0\r\nConnection: keep-alive\r\n\r\n");
    pipelined.extend_from_slice(b"GET /unknown HTTP/1.1\r\n\r\n");
    pipelined.extend_from_slice(b"POST /health HTTP/1.1\r\nContent-Length: 3\r\n\r\nabc");
    pipelined.extend_from_slice(b"GET /he");
    push_framed_case(&mut stream, &pipelined);

    // 4. Full route, method, key, version, Connection, Content-Length, and error matrix.
    let max_key_256 = "k".repeat(256);
    let over_key_257 = "k".repeat(257);
    let req_key_256 = format!("GET /kv/{max_key_256} HTTP/1.1\r\n\r\n");
    let req_key_257 = format!("GET /kv/{over_key_257} HTTP/1.1\r\n\r\n");

    let matrix: Vec<&[u8]> = vec![
        // Connection & HTTP version semantics
        b"GET /health HTTP/1.1\r\n\r\n",
        b"GET /health HTTP/1.1\r\nConnection: close\r\n\r\n",
        b"GET /health HTTP/1.1\r\nCONNECTION: Upgrade, CLOSE\r\n\r\n",
        b"GET /health HTTP/1.0\r\n\r\n",
        b"GET /health HTTP/1.0\r\nconnection: Keep-Alive\r\n\r\n",
        b"GET /health HTTP/1.0\r\nConnection: keep-alive, close\r\n\r\n",
        b"POST /shutdown HTTP/1.1\r\nConnection: keep-alive\r\n\r\n",
        // Keys
        b"GET /kv/a HTTP/1.1\r\n\r\n",
        b"GET /kv/Az09_.:~- HTTP/1.1\r\n\r\n",
        req_key_256.as_bytes(),
        b"GET /kv/ HTTP/1.1\r\n\r\n",
        req_key_257.as_bytes(),
        b"GET /kv/a/b HTTP/1.1\r\n\r\n",
        b"GET /kv/a?b=1 HTTP/1.1\r\n\r\n",
        b"GET /kv/a%20b HTTP/1.1\r\n\r\n",
        // Unknown paths -> 404 (including framed body)
        b"GET / HTTP/1.1\r\n\r\n",
        b"GET /kv HTTP/1.1\r\n\r\n",
        b"GET /healthz HTTP/1.1\r\n\r\n",
        b"GET /shutdown/now HTTP/1.1\r\n\r\n",
        b"GET /unknown HTTP/1.1\r\nContent-Length: 4\r\n\r\nabcd",
        // Unsupported methods on valid routes -> 405 (including partial vs complete body)
        b"POST /health HTTP/1.1\r\n\r\n",
        b"PUT /health HTTP/1.1\r\n\r\n",
        b"DELETE /health HTTP/1.1\r\n\r\n",
        b"HEAD /health HTTP/1.1\r\n\r\n",
        b"POST /kv/foo HTTP/1.1\r\nContent-Length: 5\r\n\r\nhel",
        b"POST /kv/foo HTTP/1.1\r\nContent-Length: 5\r\n\r\nhello",
        b"PATCH /kv/foo HTTP/1.1\r\n\r\n",
        b"GET /shutdown HTTP/1.1\r\n\r\n",
        b"PUT /shutdown HTTP/1.1\r\n\r\n",
        b"DELETE /shutdown HTTP/1.1\r\n\r\n",
        // Content-Length & Transfer-Encoding edge cases (including tab OWS & differing dup CL)
        b"PUT /kv/zero HTTP/1.1\r\nContent-Length: \t 0 \t\r\nConnection:\tKeep-Alive \t\r\n\r\n",
        b"PUT /kv/big HTTP/1.1\r\nContent-Length: 65537\r\n\r\n",
        b"PUT /kv/huge HTTP/1.1\r\nContent-Length: 9999999999999999999999999\r\n\r\n",
        b"PUT /kv/bad_cl HTTP/1.1\r\nContent-Length: -1\r\n\r\n",
        b"PUT /kv/bad_cl HTTP/1.1\r\nContent-Length: +5\r\n\r\n",
        b"PUT /kv/bad_cl HTTP/1.1\r\nContent-Length: 12a\r\n\r\n",
        b"PUT /kv/bad_cl HTTP/1.1\r\nContent-Length: \r\n\r\n",
        b"PUT /kv/dup_cl HTTP/1.1\r\nContent-Length: 2\r\nContent-Length: 2\r\n\r\nab",
        b"PUT /kv/dup_cl2 HTTP/1.1\r\nContent-Length: 2\r\nContent-Length: 3\r\n\r\nabc",
        b"PUT /kv/te HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
        b"PUT /kv/te2 HTTP/1.1\r\ntRaNsFeR-eNcOdInG: gzip\r\n\r\n",
        // Version & framing syntax errors -> 400
        b"GET /health HTTP/2.0\r\n\r\n",
        b"GET /health HTTP/1.2\r\n\r\n",
        b"GET /health HTTP/0.9\r\n\r\n",
        b"GET /health HTTP/1.1\r\nBadHeaderNoColon\r\n\r\n",
        b"GET /health HTTP/1.1\r\nBad Name: 1\r\n\r\n",
        b"GET /health HTTP/1.1\r\nHost: a\rb\r\n\r\n",
        b"G\x01T /health HTTP/1.1\r\n\r\n",
        b"GET /health HTTP/1.1\nHost: x\r\n\r\n",
        b"GET  /health HTTP/1.1\r\n\r\n",
        b"GET /health HTTP/1.1 extra\r\n\r\n",
        b"\r\n\r\n",
    ];
    for req in matrix {
        push_framed_case(&mut stream, req);
    }

    // 5. Max-size 65,536-byte binary payload (both partial 65,535 B -> NEED_MORE and full 65,536 B -> 200 OK).
    let mut big_req = b"GET /kv/max64k HTTP/1.1\r\nContent-Length: 65536\r\n\r\n".to_vec();
    for i in 0..MAX_BODY_LEN {
        big_req.push(((i * 131 + 17) & 0xFF) as u8);
    }
    push_framed_case(&mut stream, big_req.get(..big_req.len() - 1).unwrap_or(&[]));
    push_framed_case(&mut stream, &big_req);

    let (ref_cases, ref_bytes) = run_ref_ac2_stream(&stream)?;
    let (rul_cases, rul_bytes) =
        compile_and_run_tier0_eq_aot_bytes(&prog, &stream, "ac2_streaming_pipelined_errors")?;

    assert_eq!(rul_cases, ref_cases, "case count mismatch");
    if rul_bytes != ref_bytes {
        let first_diff = rul_bytes
            .iter()
            .zip(ref_bytes.iter())
            .position(|(a, b)| a != b);
        return Err(format!(
            "AC-2 Tier 0/AOT output ({} B) != safe-Rust reference ({} B), first diff at {:?}",
            rul_bytes.len(),
            ref_bytes.len(),
            first_diff
        ));
    }

    Ok(())
}

// =========================================================================
// AC-3: W=4 TaskSpawn + Linear Region(U8) Sharded KV Round-Trip (Tier 0 == AOT)
// =========================================================================

fn build_ac3_sharded_kv_harness() -> Result<RulProgram, String> {
    let mod_http = load_rls("stdlib/http.rls")?;

    // 4 shard request channels (0..3) + 1 response channel (4), all kind=region:u8 max=73728.
    // Main (fn 12) reads pipelined HTTP/1.1 requests from std.io.in, parses each via http::parse_req,
    // routes key via http::key_shard(key_off, key_len, 4), packs into http.env via
    // http::pack_shard_req (Moved -> Owned), sends via ChanSend (Owned -> Moved) to shard 0..3,
    // receives response via ChanRecv(4, http.env) (Moved -> Owned), unpacks via
    // http::unpack_shard_resp, formats canonical HTTP/1.1 response via http::fmt_resp_env(0),
    // appends response bytes to std.io.out, and drops http.env (Owned -> Moved).
    // At end, closes channels 0..3, joins all 4 workers, and returns sum of worker live_counts.
    let harness_rls = r#"
cap TASK|DIVERGE
export region std.io.in 0
export region std.io.out 1
import region http.rx 2
import region http.tx 3
import region http.req 4
import region http.env 5
import region http.env_meta 6
import region http.kv_meta 7
import region http.kv_kmeta 8
import region http.kv_hash 9
import region http.kv_vmeta 10
import region http.kv_keys 11
import region http.kv_vals 12
import region http.kv_kmeta_s 13
import region http.kv_hash_s 14
import region http.kv_vmeta_s 15
import region http.kv_keys_s 16
import region http.kv_vals_s 17

import func http::parse_req 0
import func http::key_shard 1
import func http::pack_shard_req 2
import func http::unpack_shard_req 3
import func http::pack_shard_resp 4
import func http::unpack_shard_resp 5
import func http::fmt_resp_env 6
import func http::kv_init 7
import func http::kv_put 8
import func http::kv_get 9
import func http::kv_del 10
import func http::kv_count 11
import func http::kv_cap 12

chan 0 cap=8 kind=region:u8 max=73728
chan 1 cap=8 kind=region:u8 max=73728
chan 2 cap=8 kind=region:u8 max=73728
chan 3 cap=8 kind=region:u8 max=73728
chan 4 cap=8 kind=region:u8 max=73728

proof 6 rule=region_decl target=0 lo=0 hi=134217728 witness=u8:input
proof 7 rule=region_decl target=1 lo=0 hi=268435456 witness=u8:output
proof 8 rule=region_decl target=2 lo=0 hi=1048576 witness=u8:plain
proof 9 rule=region_decl target=3 lo=0 hi=1048576 witness=u8:plain
proof 10 rule=region_decl target=4 lo=0 hi=16 witness=i64:plain
proof 11 rule=region_decl target=5 lo=0 hi=73728 witness=u8:plain
proof 12 rule=region_decl target=6 lo=0 hi=16 witness=i64:plain
proof 13 rule=region_decl target=7 lo=0 hi=16 witness=i64:plain
proof 14 rule=region_decl target=8 lo=0 hi=1048576 witness=i64:plain
proof 15 rule=region_decl target=9 lo=0 hi=1048576 witness=i64:plain
proof 16 rule=region_decl target=10 lo=0 hi=1048576 witness=i64:plain
proof 17 rule=region_decl target=11 lo=0 hi=16777216 witness=u8:plain
proof 18 rule=region_decl target=12 lo=0 hi=67108864 witness=u8:plain
proof 19 rule=region_decl target=13 lo=0 hi=1048576 witness=i64:plain
proof 20 rule=region_decl target=14 lo=0 hi=1048576 witness=i64:plain
proof 21 rule=region_decl target=15 lo=0 hi=1048576 witness=i64:plain
proof 22 rule=region_decl target=16 lo=0 hi=16777216 witness=u8:plain
proof 23 rule=region_decl target=17 lo=0 hi=67108864 witness=u8:plain

proof 24 rule=func_sig target=0 lo=2 hi=i64,i64 witness=i64
proof 25 rule=func_sig target=1 lo=3 hi=i64,i64,i64 witness=i64
proof 26 rule=func_sig target=2 lo=4 hi=i64,i64,i64,i64 witness=i64
proof 27 rule=func_sig target=3 lo=0 hi=0 witness=i64
proof 28 rule=func_sig target=4 lo=4 hi=i64,i64,i64,i64 witness=i64
proof 29 rule=func_sig target=5 lo=0 hi=0 witness=i64
proof 30 rule=func_sig target=6 lo=1 hi=i64 witness=i64
proof 31 rule=func_sig target=7 lo=1 hi=i64 witness=i64
proof 32 rule=func_sig target=8 lo=4 hi=i64,i64,i64,i64 witness=i64
proof 33 rule=func_sig target=9 lo=2 hi=i64,i64 witness=i64
proof 34 rule=func_sig target=10 lo=2 hi=i64,i64 witness=i64
proof 35 rule=func_sig target=11 lo=0 hi=0 witness=i64
proof 36 rule=func_sig target=12 lo=0 hi=0 witness=i64
proof 37 rule=func_sig target=13 lo=1 hi=i64 witness=i64
proof 38 rule=func_sig target=14 lo=0 hi=0 witness=i64

# Imported function effects
proof 39 rule=func_region_effect func=0 slot=2 pre=leased post=leased
proof 40 rule=func_region_effect func=0 slot=4 pre=owned post=owned
proof 41 rule=func_region_effect func=1 slot=2 pre=leased post=leased
proof 42 rule=func_region_effect func=2 slot=2 pre=leased post=leased
proof 43 rule=func_region_effect func=2 slot=4 pre=owned post=owned
proof 44 rule=func_region_effect func=2 slot=5 pre=moved post=owned
proof 45 rule=func_region_effect func=3 slot=5 pre=owned post=owned
proof 46 rule=func_region_effect func=3 slot=6 pre=owned post=owned
proof 47 rule=func_region_effect func=4 slot=5 pre=owned post=owned
proof 48 rule=func_region_effect func=4 slot=7 pre=owned post=owned
proof 49 rule=func_region_effect func=4 slot=12 pre=owned post=owned
proof 50 rule=func_region_effect func=5 slot=5 pre=owned post=owned
proof 51 rule=func_region_effect func=5 slot=6 pre=owned post=owned
proof 52 rule=func_region_effect func=6 slot=3 pre=owned post=owned
proof 53 rule=func_region_effect func=6 slot=5 pre=owned post=owned
proof 54 rule=func_region_effect func=6 slot=6 pre=owned post=owned
proof 55 rule=func_region_effect func=7 slot=7 pre=owned post=owned
proof 56 rule=func_region_effect func=7 slot=8 pre=owned post=owned
proof 57 rule=func_region_effect func=7 slot=9 pre=owned post=owned
proof 58 rule=func_region_effect func=7 slot=10 pre=owned post=owned
proof 59 rule=func_region_effect func=7 slot=11 pre=owned post=owned
proof 60 rule=func_region_effect func=7 slot=12 pre=owned post=owned
proof 61 rule=func_region_effect func=7 slot=13 pre=owned post=owned
proof 62 rule=func_region_effect func=7 slot=14 pre=owned post=owned
proof 63 rule=func_region_effect func=7 slot=15 pre=owned post=owned
proof 64 rule=func_region_effect func=7 slot=16 pre=owned post=owned
proof 65 rule=func_region_effect func=7 slot=17 pre=owned post=owned
proof 66 rule=func_region_effect func=8 slot=5 pre=owned post=owned
proof 67 rule=func_region_effect func=8 slot=7 pre=owned post=owned
proof 68 rule=func_region_effect func=8 slot=8 pre=owned post=owned
proof 69 rule=func_region_effect func=8 slot=9 pre=owned post=owned
proof 70 rule=func_region_effect func=8 slot=10 pre=owned post=owned
proof 71 rule=func_region_effect func=8 slot=11 pre=owned post=owned
proof 72 rule=func_region_effect func=8 slot=12 pre=owned post=owned
proof 73 rule=func_region_effect func=8 slot=13 pre=owned post=owned
proof 74 rule=func_region_effect func=8 slot=14 pre=owned post=owned
proof 75 rule=func_region_effect func=8 slot=15 pre=owned post=owned
proof 76 rule=func_region_effect func=8 slot=16 pre=owned post=owned
proof 77 rule=func_region_effect func=8 slot=17 pre=owned post=owned
proof 78 rule=func_region_effect func=9 slot=5 pre=owned post=owned
proof 79 rule=func_region_effect func=9 slot=7 pre=owned post=owned
proof 80 rule=func_region_effect func=9 slot=8 pre=owned post=owned
proof 81 rule=func_region_effect func=9 slot=9 pre=owned post=owned
proof 82 rule=func_region_effect func=9 slot=10 pre=owned post=owned
proof 83 rule=func_region_effect func=9 slot=11 pre=owned post=owned
proof 84 rule=func_region_effect func=10 slot=5 pre=owned post=owned
proof 85 rule=func_region_effect func=10 slot=7 pre=owned post=owned
proof 86 rule=func_region_effect func=10 slot=8 pre=owned post=owned
proof 87 rule=func_region_effect func=10 slot=9 pre=owned post=owned
proof 88 rule=func_region_effect func=10 slot=10 pre=owned post=owned
proof 89 rule=func_region_effect func=10 slot=11 pre=owned post=owned
proof 90 rule=func_region_effect func=11 slot=7 pre=owned post=owned
proof 91 rule=func_region_effect func=12 slot=7 pre=owned post=owned

# fn 13: shard_worker(wid: i64) -> live_count * 100000 + kv_cap
# Pure Plain min_len==0 footprint, http.env starts Moved and ends Moved!
proof 92 rule=func_region_effect func=13 slot=5 pre=moved post=moved
proof 93 rule=func_region_effect func=13 slot=6 pre=owned post=owned
proof 94 rule=func_region_effect func=13 slot=7 pre=owned post=owned
proof 95 rule=func_region_effect func=13 slot=8 pre=owned post=owned
proof 96 rule=func_region_effect func=13 slot=9 pre=owned post=owned
proof 97 rule=func_region_effect func=13 slot=10 pre=owned post=owned
proof 98 rule=func_region_effect func=13 slot=11 pre=owned post=owned
proof 99 rule=func_region_effect func=13 slot=12 pre=owned post=owned
proof 100 rule=func_region_effect func=13 slot=13 pre=owned post=owned
proof 101 rule=func_region_effect func=13 slot=14 pre=owned post=owned
proof 102 rule=func_region_effect func=13 slot=15 pre=owned post=owned
proof 103 rule=func_region_effect func=13 slot=16 pre=owned post=owned
proof 104 rule=func_region_effect func=13 slot=17 pre=owned post=owned

# fn 14: main() -> checksum
proof 105 rule=func_region_effect func=14 slot=0 pre=owned post=owned
proof 106 rule=func_region_effect func=14 slot=1 pre=owned post=owned
proof 107 rule=func_region_effect func=14 slot=2 pre=owned post=owned
proof 108 rule=func_region_effect func=14 slot=3 pre=owned post=owned
proof 109 rule=func_region_effect func=14 slot=4 pre=owned post=owned
proof 110 rule=func_region_effect func=14 slot=5 pre=owned post=moved
proof 111 rule=func_region_effect func=14 slot=6 pre=owned post=owned

# fn 13: shard_worker(wid: i64) -> live_count * 100000 + cap
node $f13 = Func i64x1 a=13 b=0
node $wid = LocalGet i64x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $c1 = ConstI64 i64x1 const_i64=1
node $c2 = ConstI64 i64x1 const_i64=2
node $c3 = ConstI64 i64x1 const_i64=3
node $c4 = ConstI64 i64x1 const_i64=4
node $c5 = ConstI64 i64x1 const_i64=5
node $c6 = ConstI64 i64x1 const_i64=6
node $c7 = ConstI64 i64x1 const_i64=7
node $c8 = ConstI64 i64x1 const_i64=8
node $c100k = ConstI64 i64x1 const_i64=100000

# Init small capacity 8 so rehashes/compactions happen on every shard!
node $ci_init = Call i64x1 a=7 b=$c8 c=none
node $s_rs = LocalSet i64x1 a=1 b=$z
node $s_sk = LocalSet i64x1 a=2 b=$z

node $blk_w = Block i64x1 a=0 b=0
node $lp_w = Loop i64x1 a=0 b=0

# Receive from channel wid (0..3): transitions http.env Moved -> Owned on all paths
node $is_w0 = CmpEq maskx1 a=$wid b=$z
node $if_w0 = If i64x1 a=$is_w0 b=0
node $r0 = ChanRecv i64x1 a=0 b=5
node $sr0 = LocalSet i64x1 a=1 b=$r0
node $el_w0 = Else i64x1 a=0 b=0
node $is_w1 = CmpEq maskx1 a=$wid b=$c1
node $if_w1 = If i64x1 a=$is_w1 b=0
node $r1 = ChanRecv i64x1 a=1 b=5
node $sr1 = LocalSet i64x1 a=1 b=$r1
node $el_w1 = Else i64x1 a=0 b=0
node $is_w2 = CmpEq maskx1 a=$wid b=$c2
node $if_w2 = If i64x1 a=$is_w2 b=0
node $r2 = ChanRecv i64x1 a=2 b=5
node $sr2 = LocalSet i64x1 a=1 b=$r2
node $el_w2 = Else i64x1 a=0 b=0
node $r3 = ChanRecv i64x1 a=3 b=5
node $sr3 = LocalSet i64x1 a=1 b=$r3
node $ew2 = End i64x1 a=0 b=0
node $ew1 = End i64x1 a=0 b=0
node $ew0 = End i64x1 a=0 b=0

# If channel closed (status == 0), drop empty http.env (Owned -> Moved) and exit loop
node $rstat = LocalGet i64x1 a=1 b=0
node $is_eof = CmpEq maskx1 a=$rstat b=$z
node $if_eof = If i64x1 a=$is_eof b=0
node $dr_eof = RegionDrop u8x1 a=5 b=0
node $br_eof = Br i64x1 a=2 b=0
node $eeof = End i64x1 a=0 b=0

# Unpack request envelope
node $op = Call i64x1 a=3 b=none c=none
node $orig = RegionLoad i64x1 a=6 b=$z
node $tok = RegionLoad i64x1 a=6 b=$c1
node $ka = RegionLoad i64x1 a=6 b=$c3
node $koff = RegionLoad i64x1 a=6 b=$c4
node $klen = RegionLoad i64x1 a=6 b=$c5
node $voff = RegionLoad i64x1 a=6 b=$c6
node $vlen = RegionLoad i64x1 a=6 b=$c7

node $ssk_def = LocalSet i64x1 a=2 b=$c4
node $is_get = CmpEq maskx1 a=$op b=$c1
node $if_get = If i64x1 a=$is_get b=0
node $gf = Call i64x1 a=9 b=$koff c=$klen
node $gf_m = CmpEq maskx1 a=$gf b=$c1
node $if_gf = If i64x1 a=$gf_m b=0
node $ssk1 = LocalSet i64x1 a=2 b=$c1
node $egf = End i64x1 a=0 b=0
node $el_get = Else i64x1 a=0 b=0
node $is_put = CmpEq maskx1 a=$op b=$c2
node $if_put = If i64x1 a=$is_put b=0
node $ca_put = CallArg i64x1 a=$voff b=$vlen
node $pr = Call i64x1 a=8 b=$koff c=$klen
node $ssk2 = LocalSet i64x1 a=2 b=$c2
node $el_put = Else i64x1 a=0 b=0
node $df = Call i64x1 a=10 b=$koff c=$klen
node $df_m = CmpEq maskx1 a=$df b=$c1
node $if_df = If i64x1 a=$df_m b=0
node $ssk3 = LocalSet i64x1 a=2 b=$c3
node $edf = End i64x1 a=0 b=0
node $eput = End i64x1 a=0 b=0
node $eget = End i64x1 a=0 b=0

node $sk = LocalGet i64x1 a=2 b=0
node $ca_pr = CallArg i64x1 a=$sk b=$ka
node $env_len = Call i64x1 a=4 b=$orig c=$tok
node $snd_resp = ChanSend i64x1 a=4 b=5
node $bk_w = Br i64x1 a=0 b=0
node $elpw = End i64x1 a=0 b=0
node $eblkw = End i64x1 a=0 b=0

node $cnt = Call i64x1 a=11 b=none c=none
node $cap = Call i64x1 a=12 b=none c=none
node $cm = Mul i64x1 a=$cnt b=$c100k
node $wret = Add i64x1 a=$cm b=$cap
node $ret13 = Return i64x1 a=$wret b=0
node $end13 = End i64x1 a=0 b=0

# fn 14: main() -> sum of 4 workers' (live_count * 100000 + cap)
node $f14 = Func i64x1 a=14 b=0
node $z = ConstI64 i64x1 const_i64=0
node $c1 = ConstI64 i64x1 const_i64=1
node $c2 = ConstI64 i64x1 const_i64=2
node $c3 = ConstI64 i64x1 const_i64=3
node $c4 = ConstI64 i64x1 const_i64=4
node $c5 = ConstI64 i64x1 const_i64=5
node $c8 = ConstI64 i64x1 const_i64=8
node $c16 = ConstI64 i64x1 const_i64=16
node $c24 = ConstI64 i64x1 const_i64=24
node $c32 = ConstI64 i64x1 const_i64=32
node $orig_magic = ConstI64 i64x1 const_i64=72623859790382856
node $tok_lo = ConstI64 i64x1 const_i64=305419896
node $c_neg1 = ConstI64 i64x1 const_i64=-1

# Drop initial http.env (Owned -> Moved) so pack_shard_req (Moved -> Owned) starts cleanly
node $dr_init = RegionDrop u8x1 a=5 b=0

# Spawn W = 4 shard workers
node $h0 = TaskSpawn i64x1 a=13 b=$z c=none
node $h1 = TaskSpawn i64x1 a=13 b=$c1 c=none
node $h2 = TaskSpawn i64x1 a=13 b=$c2 c=none
node $h3 = TaskSpawn i64x1 a=13 b=$c3 c=none

# Copy entire std.io.in into http.rx
node $in_len = RegionLen i64x1 a=0 b=0
node $rnew_rx = RegionNew u8x1 a=2 b=$in_len
node $si0 = LocalSet i64x1 a=0 b=$z
node $blk_cp = Block i64x1 a=0 b=0
node $lp_cp = Loop i64x1 a=0 b=0
node $ci = LocalGet i64x1 a=0 b=0
node $lt_cp = CmpLt maskx1 a=$ci b=$in_len
node $nt_cp = MaskNot maskx1 a=$lt_cp b=0
node $br_cp = BrIf i64x1 a=$nt_cp b=1
node $bv = RegionLoad u8x1 a=0 b=$ci
node $st_rx = RegionStore u8x1 a=2 b=$ci c=$bv
node $nci = Add i64x1 a=$ci b=$c1
node $si1 = LocalSet i64x1 a=0 b=$nci
node $bk_cp = Br i64x1 a=0 b=0
node $ecp1 = End i64x1 a=0 b=0
node $ecp2 = End i64x1 a=0 b=0

# Process all pipelined HTTP/1.1 KV requests in http.rx
# locals: 1=cur, 2=rem, 3=tok_seq, 4=out_off, 5=wlen, 6=ob, 7=hdr_bad
node $s_cur = LocalSet i64x1 a=1 b=$z
node $s_rem = LocalSet i64x1 a=2 b=$in_len
node $s_seq = LocalSet i64x1 a=3 b=$c1
node $s_oo = LocalSet i64x1 a=4 b=$z
node $s_wl = LocalSet i64x1 a=5 b=$z
node $s_ob = LocalSet i64x1 a=6 b=$z
node $s_hb = LocalSet i64x1 a=7 b=$z

node $blk_req = Block i64x1 a=0 b=0
node $lp_req = Loop i64x1 a=0 b=0
node $cur = LocalGet i64x1 a=1 b=0
node $rem = LocalGet i64x1 a=2 b=0
node $rem_z = CmpEq maskx1 a=$rem b=$z
node $br_rz = BrIf i64x1 a=$rem_z b=1

node $l_rx1 = RegionLease u8x1 a=2 b=0
node $pst = Call i64x1 a=0 b=$cur c=$rem
node $cons = RegionLoad i64x1 a=4 b=$c1
node $meth = RegionLoad i64x1 a=4 b=$c2
node $koff = RegionLoad i64x1 a=4 b=$c4
node $klen = RegionLoad i64x1 a=4 b=$c5
node $ka = RegionLoad i64x1 a=4 b=$c8
node $ca_ks = CallArg i64x1 a=$c4 b=none
node $shard = Call i64x1 a=1 b=$koff c=$klen
node $tseq = LocalGet i64x1 a=3 b=0
node $tsh = Shl i64x1 a=$tseq b=$c32
node $full_tok = BitOr i64x1 a=$tsh b=$tok_lo
node $ca_pk = CallArg i64x1 a=$meth b=$ka
node $elen = Call i64x1 a=2 b=$orig_magic c=$full_tok
node $ul_rx1 = RegionEndLease u8x1 a=2 b=0

# Route http.env (Owned -> Moved) to shard 0..3
node $is_s0 = CmpEq maskx1 a=$shard b=$z
node $if_s0 = If i64x1 a=$is_s0 b=0
node $sd0 = ChanSend i64x1 a=0 b=5
node $el_s0 = Else i64x1 a=0 b=0
node $is_s1 = CmpEq maskx1 a=$shard b=$c1
node $if_s1 = If i64x1 a=$is_s1 b=0
node $sd1 = ChanSend i64x1 a=1 b=5
node $el_s1 = Else i64x1 a=0 b=0
node $is_s2 = CmpEq maskx1 a=$shard b=$c2
node $if_s2 = If i64x1 a=$is_s2 b=0
node $sd2 = ChanSend i64x1 a=2 b=5
node $el_s2 = Else i64x1 a=0 b=0
node $sd3 = ChanSend i64x1 a=3 b=5
node $es2 = End i64x1 a=0 b=0
node $es1 = End i64x1 a=0 b=0
node $es0 = End i64x1 a=0 b=0

# Receive response envelope on chan 4 (Moved -> Owned), unpack, verify 64-bit origin_worker + conn_token,
# format HTTP/1.1 wire output
node $rv = ChanRecv i64x1 a=4 b=5
node $rsk = Call i64x1 a=5 b=none c=none
node $got_orig = RegionLoad i64x1 a=6 b=$z
node $got_tok = RegionLoad i64x1 a=6 b=$c1
node $ok_orig = CmpEq maskx1 a=$got_orig b=$orig_magic
node $ok_tok = CmpEq maskx1 a=$got_tok b=$full_tok
node $ok_hdr = MaskAnd maskx1 a=$ok_orig b=$ok_tok
node $bad_hdr = MaskNot maskx1 a=$ok_hdr b=0
node $if_bh = If i64x1 a=$bad_hdr b=0
node $s_hb1 = LocalSet i64x1 a=7 b=$c1
node $ebh = End i64x1 a=0 b=0
node $wlen = Call i64x1 a=6 b=$z c=none
node $dr_resp = RegionDrop u8x1 a=5 b=0

# Append http.tx[0..wlen] to std.io.out
node $ob = RegionLen i64x1 a=1 b=0
node $go = RegionGrow i64x1 a=1 b=$wlen
node $si_out = LocalSet i64x1 a=0 b=$z
node $blk_out = Block i64x1 a=0 b=0
node $lp_out = Loop i64x1 a=0 b=0
node $oi = LocalGet i64x1 a=0 b=0
node $lt_out = CmpLt maskx1 a=$oi b=$wlen
node $nt_out = MaskNot maskx1 a=$lt_out b=0
node $br_out = BrIf i64x1 a=$nt_out b=1
node $tb = RegionLoad u8x1 a=3 b=$oi
node $odst = Add i64x1 a=$ob b=$oi
node $ost = RegionStore u8x1 a=1 b=$odst c=$tb
node $noi = Add i64x1 a=$oi b=$c1
node $si_out2 = LocalSet i64x1 a=0 b=$noi
node $bk_out = Br i64x1 a=0 b=0
node $eo1 = End i64x1 a=0 b=0
node $eo2 = End i64x1 a=0 b=0

node $ncur = Add i64x1 a=$cur b=$cons
node $nrem = Sub i64x1 a=$rem b=$cons
node $nseq = Add i64x1 a=$tseq b=$c1
node $s_cur2 = LocalSet i64x1 a=1 b=$ncur
node $s_rem2 = LocalSet i64x1 a=2 b=$nrem
node $s_seq2 = LocalSet i64x1 a=3 b=$nseq
node $bk_req = Br i64x1 a=0 b=0
node $erq1 = End i64x1 a=0 b=0
node $erq2 = End i64x1 a=0 b=0

# Close all 4 shard channels and join all 4 workers
node $cl0 = ChanClose i64x1 a=0 b=0
node $cl1 = ChanClose i64x1 a=1 b=0
node $cl2 = ChanClose i64x1 a=2 b=0
node $cl3 = ChanClose i64x1 a=3 b=0
node $j0 = TaskJoin i64x1 a=$h0 b=0
node $j1 = TaskJoin i64x1 a=$h1 b=0
node $j2 = TaskJoin i64x1 a=$h2 b=0
node $j3 = TaskJoin i64x1 a=$h3 b=0
node $js0 = Add i64x1 a=$j0 b=$j1
node $js1 = Add i64x1 a=$j2 b=$j3
node $js = Add i64x1 a=$js0 b=$js1
node $hbad = LocalGet i64x1 a=7 b=0
node $hbad_m = CmpEq maskx1 a=$hbad b=$c1
node $if_ret_bad = If i64x1 a=$hbad_m b=0
node $ret_bad = Return i64x1 a=$c_neg1 b=0
node $e_ret_bad = End i64x1 a=0 b=0
node $ret14 = Return i64x1 a=$js b=0
node $end14 = End i64x1 a=0 b=0
output $f14
"#;

    let mod_harness =
        assemble_rls(harness_rls).map_err(|e| format!("assemble ac3 harness: {e}"))?;
    let linked = link_modules(&[mod_http, mod_harness], &LinkOptions::default())
        .map_err(|e| format!("link ac3 harness: {e}"))?;
    verify_program(&linked.program).map_err(|e| format!("verify ac3 harness: {e}"))?;
    Ok(linked.program)
}

fn push_kv_req(
    wire: &mut Vec<u8>,
    expected_out: &mut Vec<u8>,
    ref_shards: &mut [HashMap<Vec<u8>, Vec<u8>>; 4],
    method: &str,
    key: &str,
    body: &[u8],
    keep_alive: bool,
) {
    let conn = if keep_alive { "keep-alive" } else { "close" };
    if method == "PUT" {
        wire.extend_from_slice(
            format!(
                "PUT /kv/{key} HTTP/1.1\r\nContent-Length: {}\r\nConnection: {conn}\r\n\r\n",
                body.len()
            )
            .as_bytes(),
        );
        wire.extend_from_slice(body);
    } else {
        wire.extend_from_slice(
            format!("{method} /kv/{key} HTTP/1.1\r\nConnection: {conn}\r\n\r\n").as_bytes(),
        );
    }

    let shard = usize::try_from(fnv1a_64(key.as_bytes()) % 4).unwrap_or(0);
    if let Some(map) = ref_shards.get_mut(shard) {
        match method {
            "PUT" => {
                map.insert(key.as_bytes().to_vec(), body.to_vec());
                expected_out.extend_from_slice(&ref_fmt_wire(200, keep_alive, b"ok"));
            }
            "GET" => match map.get(key.as_bytes()) {
                Some(v) => expected_out.extend_from_slice(&ref_fmt_wire(200, keep_alive, v)),
                None => {
                    expected_out.extend_from_slice(&ref_fmt_wire(404, keep_alive, b"not found"))
                }
            },
            "DELETE" => {
                if map.remove(key.as_bytes()).is_some() {
                    expected_out.extend_from_slice(&ref_fmt_wire(200, keep_alive, b"deleted"));
                } else {
                    expected_out.extend_from_slice(&ref_fmt_wire(404, keep_alive, b"not found"));
                }
            }
            _ => {}
        }
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "AC-3 tests W=4 TaskSpawn + linear Region(U8) channel round-trip with 0B, binary, 32 KiB, 64 KiB, collisions, tombstones, rehash, and non-power-of-2 key_shard parity across Tier 0 == AOT"
)]
fn test_v08_stdlib_http_sharded_channel_roundtrip_tier0_vs_aot() -> Result<(), String> {
    // Part A: Verify http::key_shard matches unsigned 64-bit FNV-1a % W for W in {1, 3, 4, 5, 7, 16}
    //         including keys whose 64-bit FNV-1a hash has bit 63 set (negative as signed i64!).
    let mod_http = load_rls("stdlib/http.rls")?;
    let shard_check_rls = r#"
cap 0x0
export region std.io.in 0
export region std.io.out 1
import region http.rx 2
import func http::key_shard 0

proof 1 rule=loop_bound target=0 lo=0 hi=65536 witness=0
proof 2 rule=region_decl target=0 lo=0 hi=65536 witness=u8:input
proof 3 rule=region_decl target=1 lo=0 hi=65536 witness=u8:output
proof 4 rule=region_decl target=2 lo=0 hi=1048576 witness=u8:plain
proof 5 rule=func_sig target=0 lo=3 hi=i64,i64,i64 witness=i64
proof 6 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 7 rule=func_region_effect func=0 slot=2 pre=leased post=leased
proof 8 rule=func_region_effect func=1 slot=0 pre=owned post=owned
proof 9 rule=func_region_effect func=1 slot=1 pre=owned post=owned
proof 10 rule=func_region_effect func=1 slot=2 pre=owned post=owned

# Input on std.io.in: [key_len:u8, w:u8, key_bytes...] repeated
# Output on std.io.out: 1 byte shard_id per entry
node $f1 = Func i64x1 a=1 b=0
node $in_len = RegionLen i64x1 a=0 b=0
node $rnew = RegionNew u8x1 a=2 b=$in_len
node $z = ConstI64 i64x1 const_i64=0
node $c1 = ConstI64 i64x1 const_i64=1
node $c2 = ConstI64 i64x1 const_i64=2
node $si0 = LocalSet i64x1 a=0 b=$z
node $blk0 = Block i64x1 a=0 b=0
node $lp0 = Loop i64x1 proof=1 a=0 b=0
node $i0 = LocalGet i64x1 a=0 b=0
node $lt0 = CmpLt maskx1 a=$i0 b=$in_len
node $nt0 = MaskNot maskx1 a=$lt0 b=0
node $br0 = BrIf i64x1 a=$nt0 b=1
node $b0 = RegionLoad u8x1 a=0 b=$i0
node $st0 = RegionStore u8x1 a=2 b=$i0 c=$b0
node $ni0 = Add i64x1 a=$i0 b=$c1
node $si0b = LocalSet i64x1 a=0 b=$ni0
node $bk0 = Br i64x1 a=0 b=0
node $e0a = End i64x1 a=0 b=0
node $e0b = End i64x1 a=0 b=0

node $sp0 = LocalSet i64x1 a=1 b=$z
node $sc0 = LocalSet i64x1 a=2 b=$z
node $l_rx = RegionLease u8x1 a=2 b=0
node $blk1 = Block i64x1 a=0 b=0
node $lp1 = Loop i64x1 proof=1 a=0 b=0
node $p = LocalGet i64x1 a=1 b=0
node $p2 = Add i64x1 a=$p b=$c2
node $gt1 = CmpGt maskx1 a=$p2 b=$in_len
node $br1 = BrIf i64x1 a=$gt1 b=1
node $kl_u = RegionLoad u8x1 a=2 b=$p
node $kl = Cast i64x1 a=$kl_u b=0
node $pw = Add i64x1 a=$p b=$c1
node $w_u = RegionLoad u8x1 a=2 b=$pw
node $w = Cast i64x1 a=$w_u b=0
node $ca = CallArg i64x1 a=$w b=none
node $sh = Call i64x1 a=0 b=$p2 c=$kl
node $ob = RegionLen i64x1 a=1 b=0
node $go = RegionGrow i64x1 a=1 b=$c1
node $sh_u = Cast u8x1 a=$sh b=0
node $ost = RegionStore u8x1 a=1 b=$ob c=$sh_u
node $np = Add i64x1 a=$p2 b=$kl
node $sp1 = LocalSet i64x1 a=1 b=$np
node $cnt = LocalGet i64x1 a=2 b=0
node $ncnt = Add i64x1 a=$cnt b=$c1
node $sc1 = LocalSet i64x1 a=2 b=$ncnt
node $bk1 = Br i64x1 a=0 b=0
node $e1a = End i64x1 a=0 b=0
node $e1b = End i64x1 a=0 b=0
node $ul_rx = RegionEndLease u8x1 a=2 b=0
node $fin = LocalGet i64x1 a=2 b=0
node $ret1 = Return i64x1 a=$fin b=0
node $end1 = End i64x1 a=0 b=0
output $f1
"#;
    let mod_sc = assemble_rls(shard_check_rls).map_err(|e| format!("assemble shard_check: {e}"))?;
    let linked_sc = link_modules(&[mod_http, mod_sc], &LinkOptions::default())
        .map_err(|e| format!("link shard_check: {e}"))?;
    let mut sc_in = Vec::new();
    let mut sc_expected = Vec::new();
    let mut saw_high_bit_hash = false;
    for k_idx in 0..48u32 {
        let key = format!("key_shard_test_{k_idx}");
        let h = fnv1a_64(key.as_bytes());
        if (h >> 63) == 1 {
            saw_high_bit_hash = true;
        }
        for &w in &[1u8, 3, 4, 5, 7, 16] {
            sc_in.push(u8::try_from(key.len()).unwrap_or(0));
            sc_in.push(w);
            sc_in.extend_from_slice(key.as_bytes());
            sc_expected.push(u8::try_from(h % u64::from(w)).unwrap_or(0));
        }
    }
    assert!(
        saw_high_bit_hash,
        "test set must exercise bit-63 FNV-1a hashes"
    );
    let (sc_cnt, sc_out) =
        compile_and_run_tier0_eq_aot_bytes(&linked_sc.program, &sc_in, "ac3_key_shard_u64_mod")?;
    assert_eq!(sc_cnt, i64::try_from(sc_expected.len()).unwrap_or(0));
    assert_eq!(
        sc_out, sc_expected,
        "http::key_shard != unsigned FNV-1a % W"
    );

    // Part B: Full W = 4 TaskSpawn + linear Region(U8) channel round-trip.
    let prog = build_ac3_sharded_kv_harness()?;
    let mut wire = Vec::new();
    let mut expected_out = Vec::new();
    let mut ref_shards: [HashMap<Vec<u8>, Vec<u8>>; 4] = Default::default();

    // 1. Missing-key GET & DELETE -> 404
    push_kv_req(
        &mut wire,
        &mut expected_out,
        &mut ref_shards,
        "GET",
        "missing_k",
        b"",
        true,
    );
    push_kv_req(
        &mut wire,
        &mut expected_out,
        &mut ref_shards,
        "DELETE",
        "missing_k",
        b"",
        false,
    );

    // 2. Zero-byte value round-trip (PUT -> GET -> DELETE -> GET 404)
    push_kv_req(
        &mut wire,
        &mut expected_out,
        &mut ref_shards,
        "PUT",
        "zero_val",
        b"",
        true,
    );
    push_kv_req(
        &mut wire,
        &mut expected_out,
        &mut ref_shards,
        "GET",
        "zero_val",
        b"",
        true,
    );
    push_kv_req(
        &mut wire,
        &mut expected_out,
        &mut ref_shards,
        "DELETE",
        "zero_val",
        b"",
        true,
    );
    push_kv_req(
        &mut wire,
        &mut expected_out,
        &mut ref_shards,
        "GET",
        "zero_val",
        b"",
        true,
    );

    // 3. Binary payload containing 0x00, \r\n\r\n, 0xFF, 0x80 + in-place smaller overwrite + larger overwrite
    let bin1 = b"\x00\x01\r\n\r\nHTTP/1.1 200 OK\xff\x80\x00end";
    let bin2 = b"\x00small\r\n";
    let bin3 = b"\xff\x00\x01\x02\r\n\r\nlarger_binary_value_after_overwrite_0123456789\x00\xff";
    push_kv_req(
        &mut wire,
        &mut expected_out,
        &mut ref_shards,
        "PUT",
        "bin_key",
        bin1,
        true,
    );
    push_kv_req(
        &mut wire,
        &mut expected_out,
        &mut ref_shards,
        "GET",
        "bin_key",
        b"",
        true,
    );
    push_kv_req(
        &mut wire,
        &mut expected_out,
        &mut ref_shards,
        "PUT",
        "bin_key",
        bin2,
        true,
    );
    push_kv_req(
        &mut wire,
        &mut expected_out,
        &mut ref_shards,
        "GET",
        "bin_key",
        b"",
        true,
    );
    push_kv_req(
        &mut wire,
        &mut expected_out,
        &mut ref_shards,
        "PUT",
        "bin_key",
        bin3,
        true,
    );
    push_kv_req(
        &mut wire,
        &mut expected_out,
        &mut ref_shards,
        "GET",
        "bin_key",
        b"",
        false,
    );

    // 4. 32 KiB and 64 KiB binary values transferred across TaskSpawn workers
    let val_32k: Vec<u8> = (0..32_768usize)
        .map(|i| ((i * 37 + 11) & 0xFF) as u8)
        .collect();
    let val_64k: Vec<u8> = (0..65_536usize)
        .map(|i| ((i * 97 + 23) & 0xFF) as u8)
        .collect();
    push_kv_req(
        &mut wire,
        &mut expected_out,
        &mut ref_shards,
        "PUT",
        "large_32k",
        &val_32k,
        true,
    );
    push_kv_req(
        &mut wire,
        &mut expected_out,
        &mut ref_shards,
        "GET",
        "large_32k",
        b"",
        true,
    );
    push_kv_req(
        &mut wire,
        &mut expected_out,
        &mut ref_shards,
        "PUT",
        "large_64k",
        &val_64k,
        true,
    );
    push_kv_req(
        &mut wire,
        &mut expected_out,
        &mut ref_shards,
        "GET",
        "large_64k",
        b"",
        true,
    );
    // Overwrite 32k with 64k and vice versa
    push_kv_req(
        &mut wire,
        &mut expected_out,
        &mut ref_shards,
        "PUT",
        "large_32k",
        &val_64k,
        true,
    );
    push_kv_req(
        &mut wire,
        &mut expected_out,
        &mut ref_shards,
        "GET",
        "large_32k",
        b"",
        true,
    );

    // 5. Collisions, tombstones, probe chains, and power-of-two rehash on ALL 4 shards:
    //    Insert 96 keys (avg 24/shard on initial cap=8 -> forces 8->16->32->64 rehashes and
    //    guaranteed low-bit bucket collisions in every shard!).
    let mut keys_all: Vec<String> = Vec::new();
    for i in 0..96u32 {
        let k = format!("coll_key_{i:03}");
        let v = format!("value_payload_{i:03}_shard_{}", fnv1a_64(k.as_bytes()) % 4);
        push_kv_req(
            &mut wire,
            &mut expected_out,
            &mut ref_shards,
            "PUT",
            &k,
            v.as_bytes(),
            true,
        );
        keys_all.push(k);
    }
    // Delete every even-indexed key (creating tombstones in the middle of probe chains).
    for (idx, k) in keys_all.iter().enumerate() {
        if idx % 2 == 0 {
            push_kv_req(
                &mut wire,
                &mut expected_out,
                &mut ref_shards,
                "DELETE",
                k,
                b"",
                true,
            );
        }
    }
    // Verify deleted keys return 404 and surviving odd keys behind tombstones return exact values!
    for k in &keys_all {
        push_kv_req(
            &mut wire,
            &mut expected_out,
            &mut ref_shards,
            "GET",
            k,
            b"",
            true,
        );
    }
    // Re-insert half the deleted keys (reusing tombstones) and overwrite surviving keys
    for (idx, k) in keys_all.iter().enumerate() {
        if idx % 4 == 0 {
            let v = format!("reborn_{idx:03}");
            push_kv_req(
                &mut wire,
                &mut expected_out,
                &mut ref_shards,
                "PUT",
                k,
                v.as_bytes(),
                true,
            );
        } else if idx % 4 == 1 {
            let v = format!("updated_longer_payload_value_{idx:03}_xyz");
            push_kv_req(
                &mut wire,
                &mut expected_out,
                &mut ref_shards,
                "PUT",
                k,
                v.as_bytes(),
                true,
            );
        }
    }
    // Final full GET sweep across all 96 keys
    for k in &keys_all {
        push_kv_req(
            &mut wire,
            &mut expected_out,
            &mut ref_shards,
            "GET",
            k,
            b"",
            true,
        );
    }

    // Verify all 4 shards received non-trivial keys (> 12 live keys each, so all 4 shards rehashed!)
    let mut total_live = 0usize;
    for (s_idx, m) in ref_shards.iter().enumerate() {
        assert!(
            m.len() >= 10,
            "shard {s_idx} should have >= 10 live keys to exercise rehash, got {}",
            m.len()
        );
        total_live += m.len();
    }

    let (worker_sum, rul_out) =
        compile_and_run_tier0_eq_aot_bytes(&prog, &wire, "ac3_sharded_4workers_kv")?;

    // Check total live count across all 4 workers (encoded in worker_sum / 100_000)
    // and check sum of capacities (worker_sum % 100_000) shows rehash occurred (> 4 * 8 = 32).
    let observed_live = worker_sum / 100_000;
    let observed_cap_sum = worker_sum % 100_000;
    assert_eq!(
        observed_live,
        i64::try_from(total_live).unwrap_or(0),
        "sum of worker live_counts must match reference"
    );
    assert!(
        observed_cap_sum >= 128,
        "expected rehashes across 4 shards (cap_sum >= 128), got {observed_cap_sum}"
    );

    if rul_out != expected_out {
        let first_diff = rul_out
            .iter()
            .zip(expected_out.iter())
            .position(|(a, b)| a != b);
        return Err(format!(
            "AC-3 Tier 0/AOT wire output ({} B) != reference ({} B), first diff at {:?}",
            rul_out.len(),
            expected_out.len(),
            first_diff
        ));
    }

    // Part C: Local-shard zero-copy fast path (`http::kv_{put,get,del}_rx` + `http::fmt_resp_kv`)
    //         and tombstone-only compaction (`cap` stays 8 when `live*2 < cap` on rehash).
    let mod_http_c = load_rls("stdlib/http.rls")?;
    let local_rx_rls = r#"
cap 0x0
export region std.io.in 0
export region std.io.out 1
import region http.rx 2
import region http.tx 3
import region http.kv_meta 4
import region http.kv_kmeta 5
import region http.kv_hash 6
import region http.kv_vmeta 7
import region http.kv_keys 8
import region http.kv_vals 9
import region http.kv_kmeta_s 10
import region http.kv_hash_s 11
import region http.kv_vmeta_s 12
import region http.kv_keys_s 13
import region http.kv_vals_s 14
import func http::kv_init 0
import func http::kv_put_rx 1
import func http::kv_get_rx 2
import func http::kv_del_rx 3
import func http::fmt_resp_kv 4
import func http::kv_count 5
import func http::kv_cap 6

data seg 0 "k0k1k2k3k4k5hello_rx"
proof 2 rule=loop_bound target=0 lo=0 hi=512 witness=0
proof 3 rule=region_decl target=0 lo=0 hi=65536 witness=u8:input
proof 4 rule=region_decl target=1 lo=0 hi=65536 witness=u8:output
proof 5 rule=region_decl target=2 lo=0 hi=1048576 witness=u8:plain
proof 6 rule=region_decl target=3 lo=0 hi=1048576 witness=u8:plain
proof 7 rule=region_decl target=4 lo=0 hi=16 witness=i64:plain
proof 8 rule=region_decl target=5 lo=0 hi=1048576 witness=i64:plain
proof 9 rule=region_decl target=6 lo=0 hi=1048576 witness=i64:plain
proof 10 rule=region_decl target=7 lo=0 hi=1048576 witness=i64:plain
proof 11 rule=region_decl target=8 lo=0 hi=16777216 witness=u8:plain
proof 12 rule=region_decl target=9 lo=0 hi=67108864 witness=u8:plain
proof 13 rule=region_decl target=10 lo=0 hi=1048576 witness=i64:plain
proof 14 rule=region_decl target=11 lo=0 hi=1048576 witness=i64:plain
proof 15 rule=region_decl target=12 lo=0 hi=1048576 witness=i64:plain
proof 16 rule=region_decl target=13 lo=0 hi=16777216 witness=u8:plain
proof 17 rule=region_decl target=14 lo=0 hi=67108864 witness=u8:plain
proof 18 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 19 rule=func_sig target=1 lo=4 hi=i64,i64,i64,i64 witness=i64
proof 20 rule=func_sig target=2 lo=2 hi=i64,i64 witness=i64
proof 21 rule=func_sig target=3 lo=2 hi=i64,i64 witness=i64
proof 22 rule=func_sig target=4 lo=2 hi=i64,i64 witness=i64
proof 23 rule=func_sig target=5 lo=0 hi=0 witness=i64
proof 24 rule=func_sig target=6 lo=0 hi=0 witness=i64
proof 25 rule=func_sig target=7 lo=0 hi=0 witness=i64
proof 26 rule=func_region_effect func=0 slot=4 pre=owned post=owned
proof 27 rule=func_region_effect func=0 slot=5 pre=owned post=owned
proof 28 rule=func_region_effect func=0 slot=6 pre=owned post=owned
proof 29 rule=func_region_effect func=0 slot=7 pre=owned post=owned
proof 30 rule=func_region_effect func=0 slot=8 pre=owned post=owned
proof 31 rule=func_region_effect func=0 slot=9 pre=owned post=owned
proof 32 rule=func_region_effect func=0 slot=10 pre=owned post=owned
proof 33 rule=func_region_effect func=0 slot=11 pre=owned post=owned
proof 34 rule=func_region_effect func=0 slot=12 pre=owned post=owned
proof 35 rule=func_region_effect func=0 slot=13 pre=owned post=owned
proof 36 rule=func_region_effect func=0 slot=14 pre=owned post=owned
proof 37 rule=func_region_effect func=1 slot=2 pre=leased post=leased
proof 38 rule=func_region_effect func=1 slot=4 pre=owned post=owned
proof 39 rule=func_region_effect func=1 slot=5 pre=owned post=owned
proof 40 rule=func_region_effect func=1 slot=6 pre=owned post=owned
proof 41 rule=func_region_effect func=1 slot=7 pre=owned post=owned
proof 42 rule=func_region_effect func=1 slot=8 pre=owned post=owned
proof 43 rule=func_region_effect func=1 slot=9 pre=owned post=owned
proof 44 rule=func_region_effect func=1 slot=10 pre=owned post=owned
proof 45 rule=func_region_effect func=1 slot=11 pre=owned post=owned
proof 46 rule=func_region_effect func=1 slot=12 pre=owned post=owned
proof 47 rule=func_region_effect func=1 slot=13 pre=owned post=owned
proof 48 rule=func_region_effect func=1 slot=14 pre=owned post=owned
proof 49 rule=func_region_effect func=2 slot=2 pre=leased post=leased
proof 50 rule=func_region_effect func=2 slot=4 pre=owned post=owned
proof 51 rule=func_region_effect func=2 slot=5 pre=owned post=owned
proof 52 rule=func_region_effect func=2 slot=6 pre=owned post=owned
proof 53 rule=func_region_effect func=2 slot=7 pre=owned post=owned
proof 54 rule=func_region_effect func=2 slot=8 pre=owned post=owned
proof 55 rule=func_region_effect func=3 slot=2 pre=leased post=leased
proof 56 rule=func_region_effect func=3 slot=4 pre=owned post=owned
proof 57 rule=func_region_effect func=3 slot=5 pre=owned post=owned
proof 58 rule=func_region_effect func=3 slot=6 pre=owned post=owned
proof 59 rule=func_region_effect func=3 slot=7 pre=owned post=owned
proof 60 rule=func_region_effect func=3 slot=8 pre=owned post=owned
proof 61 rule=func_region_effect func=4 slot=3 pre=owned post=owned
proof 62 rule=func_region_effect func=4 slot=4 pre=owned post=owned
proof 63 rule=func_region_effect func=4 slot=9 pre=owned post=owned
proof 64 rule=func_region_effect func=5 slot=4 pre=owned post=owned
proof 65 rule=func_region_effect func=6 slot=4 pre=owned post=owned
proof 66 rule=func_region_effect func=7 slot=0 pre=owned post=owned
proof 67 rule=func_region_effect func=7 slot=1 pre=owned post=owned
proof 68 rule=func_region_effect func=7 slot=2 pre=owned post=owned
proof 69 rule=func_region_effect func=7 slot=3 pre=owned post=owned
proof 70 rule=func_region_effect func=7 slot=4 pre=owned post=owned
proof 71 rule=func_region_effect func=7 slot=5 pre=owned post=owned
proof 72 rule=func_region_effect func=7 slot=6 pre=owned post=owned
proof 73 rule=func_region_effect func=7 slot=7 pre=owned post=owned
proof 74 rule=func_region_effect func=7 slot=8 pre=owned post=owned
proof 75 rule=func_region_effect func=7 slot=9 pre=owned post=owned
proof 76 rule=func_region_effect func=7 slot=10 pre=owned post=owned
proof 77 rule=func_region_effect func=7 slot=11 pre=owned post=owned
proof 78 rule=func_region_effect func=7 slot=12 pre=owned post=owned
proof 79 rule=func_region_effect func=7 slot=13 pre=owned post=owned
proof 80 rule=func_region_effect func=7 slot=14 pre=owned post=owned

node $f7 = Func i64x1 a=7 b=0
node $z = ConstI64 i64x1 const_i64=0
node $c1 = ConstI64 i64x1 const_i64=1
node $c2 = ConstI64 i64x1 const_i64=2
node $c4 = ConstI64 i64x1 const_i64=4
node $c6 = ConstI64 i64x1 const_i64=6
node $c8 = ConstI64 i64x1 const_i64=8
node $c10 = ConstI64 i64x1 const_i64=10
node $c12 = ConstI64 i64x1 const_i64=12
node $c20 = ConstI64 i64x1 const_i64=20
node $c100 = ConstI64 i64x1 const_i64=100

# Copy const_data seg 0 ("k0k1k2k3k4k5hello_rx", 20 B) into http.rx
node $rnew = RegionNew u8x1 a=2 b=$c20
node $si = LocalSet i64x1 a=0 b=$z
node $b0 = Block i64x1 a=0 b=0
node $l0 = Loop i64x1 proof=2 a=0 b=0
node $i = LocalGet i64x1 a=0 b=0
node $lt = CmpLt maskx1 a=$i b=$c20
node $nt = MaskNot maskx1 a=$lt b=0
node $br = BrIf i64x1 a=$nt b=1
node $cb = ConstDataLoad u8x1 a=0 b=$i
node $st = RegionStore u8x1 a=2 b=$i c=$cb
node $ni = Add i64x1 a=$i b=$c1
node $si2 = LocalSet i64x1 a=0 b=$ni
node $bk = Br i64x1 a=0 b=0
node $e0a = End i64x1 a=0 b=0
node $e0b = End i64x1 a=0 b=0

# Init cap=8; insert k0..k4 (5 keys -> used=5), delete k0..k3 (4 tombstones, live=1, used=5),
# then insert k5 -> triggers tombstone compaction at same cap=8 (live=2, cap=8)!
node $in = Call i64x1 a=0 b=$c8 c=none
node $lrx = RegionLease u8x1 a=2 b=0
node $ca0 = CallArg i64x1 a=$c12 b=$c8
node $p0 = Call i64x1 a=1 b=$z c=$c2
node $ca1 = CallArg i64x1 a=$c12 b=$c8
node $p1 = Call i64x1 a=1 b=$c2 c=$c2
node $ca2 = CallArg i64x1 a=$c12 b=$c8
node $p2 = Call i64x1 a=1 b=$c4 c=$c2
node $ca3 = CallArg i64x1 a=$c12 b=$c8
node $p3 = Call i64x1 a=1 b=$c6 c=$c2
node $ca4 = CallArg i64x1 a=$c12 b=$c8
node $p4 = Call i64x1 a=1 b=$c8 c=$c2
node $d0 = Call i64x1 a=3 b=$z c=$c2
node $d1 = Call i64x1 a=3 b=$c2 c=$c2
node $d2 = Call i64x1 a=3 b=$c4 c=$c2
node $d3 = Call i64x1 a=3 b=$c6 c=$c2
node $ca5 = CallArg i64x1 a=$c12 b=$c8
node $p5 = Call i64x1 a=1 b=$c10 c=$c2
# Get k5 (found -> 200 OK "hello_rx") and k0 (missing -> 404 Not Found)
node $g5 = Call i64x1 a=2 b=$c10 c=$c2
node $ulrx1 = RegionEndLease u8x1 a=2 b=0
node $w1 = Call i64x1 a=4 b=$z c=$c1
node $lrx2 = RegionLease u8x1 a=2 b=0
node $g0 = Call i64x1 a=2 b=$z c=$c2
node $ulrx2 = RegionEndLease u8x1 a=2 b=0
node $w2 = Call i64x1 a=4 b=$w1 c=$z
node $tot_w = Add i64x1 a=$w1 b=$w2

# Copy http.tx[0..tot_w] to std.io.out
node $go = RegionGrow i64x1 a=1 b=$tot_w
node $so = LocalSet i64x1 a=0 b=$z
node $b1 = Block i64x1 a=0 b=0
node $l1 = Loop i64x1 proof=2 a=0 b=0
node $oi = LocalGet i64x1 a=0 b=0
node $olt = CmpLt maskx1 a=$oi b=$tot_w
node $ont = MaskNot maskx1 a=$olt b=0
node $obr = BrIf i64x1 a=$ont b=1
node $tb = RegionLoad u8x1 a=3 b=$oi
node $ost = RegionStore u8x1 a=1 b=$oi c=$tb
node $noi = Add i64x1 a=$oi b=$c1
node $so2 = LocalSet i64x1 a=0 b=$noi
node $obk = Br i64x1 a=0 b=0
node $e1a = End i64x1 a=0 b=0
node $e1b = End i64x1 a=0 b=0

node $cnt = Call i64x1 a=5 b=none c=none
node $cap = Call i64x1 a=6 b=none c=none
node $res0 = Mul i64x1 a=$cnt b=$c100
node $res = Add i64x1 a=$res0 b=$cap
node $ret7 = Return i64x1 a=$res b=0
node $end7 = End i64x1 a=0 b=0
output $f7
"#;
    let mod_local = assemble_rls(local_rx_rls).map_err(|e| format!("assemble local_rx: {e}"))?;
    let linked_local = link_modules(&[mod_http_c, mod_local], &LinkOptions::default())
        .map_err(|e| format!("link local_rx: {e}"))?;
    let (local_res, local_out) =
        compile_and_run_tier0_eq_aot_bytes(&linked_local.program, b"", "ac3_local_rx_compact")?;
    // live_count == 2, cap == 8 (compacted without growing!) => 208
    assert_eq!(
        local_res, 208,
        "tombstone compaction must keep cap=8 with live=2"
    );
    let mut expected_local = ref_fmt_wire(200, true, b"hello_rx");
    expected_local.extend_from_slice(&ref_fmt_wire(404, false, b"not found"));
    assert_eq!(local_out, expected_local, "fmt_resp_kv wire mismatch");

    Ok(())
}
