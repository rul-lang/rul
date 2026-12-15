//! Milestone 8 Slice 8c (`v1-2-client-protocols-tls-3`) Tests:
//! - AC-1: `stdlib/json_tape.rul` (`CAP_NONE`, bounded `LoopBound`, flat 64-bit RFC 8259 tape,
//!   O(1) subtree skip, full-range `i64`, UTF-16 surrogate-pair unescaping, adversarial rejections,
//!   `Tier 0 == Native AOT` + `RLFX` shared-library exports).
//! - AC-2: `stdlib/http_client.rul` & `stdlib/ws_frame.rul` (`CAP_NONE`, bounded `LoopBound`,
//!   CRLF-injection-safe HTTP/1.1 requests + WebSocket upgrade, 1-byte streaming chunked response
//!   parsing, RFC 9112 smuggling rejection, RFC 6455 7/16/64-bit framing & 32-bit XOR masking,
//!   adversarial RFC 6455 rejections, `Tier 0 == Native AOT`).
//! - AC-3: `stdlib/tls.rul` (`CAP_FFI|DIVERGE`, `RLFF` v2 `worker_safe=true`, OpenSSL 3 Memory BIOs,
//!   strict `libcrypto.so.3` / `libssl.so.3` two-level namespace separation across Linux/macOS/Windows,
//!   live TLS 1.3 HTTPS chunked JSON + WSS loopback, X.509 untrusted-CA & wrong-hostname fail-closed
//!   rejection, and `TaskSpawn` worker-thread TLS across `Tier 0 == Native AOT`).

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::aot::{
    compile_rl_to_executable, compile_shared_lib_elf64_bytes_for_target,
    compile_to_elf64_bytes_for_target, run_compiled_structured_executable, AotTarget,
};
use crate::bytecode::{
    ProofEntry, ProofRuleKind, RegionRole, CAP_DIVERGE, CAP_FFI, CAP_NONE, CAP_TASK, RUL_ABI_OK,
};
use crate::engine::{execute_tier0_export_call, execute_tier0_with_io, Tier0ExportArg, Tier0IoEnv};
use crate::linker::{link_modules, link_shared_modules, LinkOptions};
use crate::mcp_catalog::stdlib_module_source;
use crate::transpiler::assemble_rls;
use crate::verifier::{verify_module, verify_program, verify_shared_library};

static V12_PROTO_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Result<Self, String> {
        let seq = V12_PROTO_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("rul_v12_proto_{tag}_{}_{seq}", std::process::id()));
        fs::create_dir_all(&dir).map_err(|e| format!("create_dir_all {}: {e}", dir.display()))?;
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

fn host_exe_path(dir: &Path, stem: &str) -> PathBuf {
    if cfg!(windows) {
        dir.join(format!("{stem}.exe"))
    } else {
        dir.join(stem)
    }
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn assert_all_plain_lo0_regions(
    prog: &crate::bytecode::RulProgram,
    label: &str,
) -> Result<(), String> {
    let mut count = 0usize;
    for p in &prog.proofs {
        if p.rule_kind == ProofRuleKind::RegionDecl {
            count += 1;
            let Some((_elem, role)) = ProofEntry::decode_region_decl_witness(p.witness_node) else {
                return Err(format!("{label}: malformed region_decl witness"));
            };
            if role != RegionRole::Plain {
                return Err(format!(
                    "{label}: region slot {} is {role:?}, expected Plain",
                    p.target_arena
                ));
            }
            if p.bound_lo != 0 {
                return Err(format!(
                    "{label}: region slot {} has lo={}, expected 0",
                    p.target_arena, p.bound_lo
                ));
            }
        }
    }
    if count == 0 {
        return Err(format!("{label}: expected at least one Plain lo=0 region"));
    }
    Ok(())
}

fn decode_i64_le_vec(bytes: &[u8]) -> Result<Vec<i64>, String> {
    let (chunks, rem) = bytes.as_chunks::<8>();
    if !rem.is_empty() {
        return Err(format!(
            "expected 8-byte aligned i64 output, got {} bytes",
            bytes.len()
        ));
    }
    Ok(chunks.iter().map(|&arr| i64::from_le_bytes(arr)).collect())
}

fn run_tier0_and_aot_parity(
    linked: &crate::bytecode::RulProgram,
    stdin_bytes: &[u8],
    tag: &str,
) -> Result<Vec<u8>, String> {
    let env = Tier0IoEnv {
        stdin: stdin_bytes,
        ..Tier0IoEnv::default()
    };
    let t0 = execute_tier0_with_io(linked, &[], &env)
        .map_err(|e| format!("{tag} Tier 0 failed: {e:?}"))?;

    let tmp = TempDirGuard::new(tag)?;
    let exe = host_exe_path(tmp.path(), tag);
    let _report = compile_rl_to_executable(linked, &exe)
        .map_err(|e| format!("{tag} AOT compile failed: {e:?}"))?;
    let aot_stdout = run_compiled_structured_executable(&exe, stdin_bytes)
        .map_err(|e| format!("{tag} AOT run failed: {e:?}"))?;

    let t0_bytes: &[u8] = t0
        .report
        .as_ref()
        .and_then(|r| r.output_bytes.as_deref())
        .unwrap_or(&[]);

    if t0_bytes != aot_stdout.as_slice() {
        return Err(format!(
            "{tag} Tier 0 != Native AOT output_bytes mismatch!\nTier0 ({} B): {:02x?}\nAOT   ({} B): {:02x?}",
            t0_bytes.len(),
            t0_bytes,
            aot_stdout.len(),
            aot_stdout
        ));
    }
    Ok(aot_stdout)
}

/// Helper for assembling a `data seg 0` byte pool and appending slices cleanly.
struct DataPool {
    bytes: Vec<u8>,
}

impl DataPool {
    fn new() -> Self {
        Self { bytes: Vec::new() }
    }

    fn push(&mut self, data: &[u8]) -> (usize, usize) {
        let off = self.bytes.len();
        self.bytes.extend_from_slice(data);
        (off, data.len())
    }

    fn hex(&self) -> String {
        hex_encode(&self.bytes)
    }
}

// =========================================================================
// Embedded Offline EC P-256 Test PKI (Valid 2020-01-01..2099-12-31 GMT)
// =========================================================================

const TEST_CA_CERT_PEM: &str = r#"-----BEGIN CERTIFICATE-----
MIIBfDCCASKgAwIBAgIUOUtMW3zHB7JLWEhfVe+xCY72PtkwCgYIKoZIzj0EAwIw
GzEZMBcGA1UEAwwQUnVsIFRlc3QgUm9vdCBDQTAgFw0yMDAxMDEwMDAwMDBaGA8y
MDk5MTIzMTIzNTk1OVowGzEZMBcGA1UEAwwQUnVsIFRlc3QgUm9vdCBDQTBZMBMG
ByqGSM49AgEGCCqGSM49AwEHA0IABHTzR39M9gPSk02uSH+DhxQ0xNJ8FWM5SqXK
vY3g6+XT88aX8JIobgE5a3N9prIL7Ix1wK70duqJooIuRusO6rijQjBAMA8GA1Ud
EwEB/wQFMAMBAf8wDgYDVR0PAQH/BAQDAgEGMB0GA1UdDgQWBBT8ngoWs7/txwxd
8tJ0hWFhTOC8szAKBggqhkjOPQQDAgNIADBFAiAJ7iPZwTvHElqiVRmWmaqemRcy
WlFCP9oRlnaK3l0rUAIhAKCqnIQh53zZvnd/yveQMQF4cgtK4FJMr7FgmGWVxULb
-----END CERTIFICATE-----
"#;

const TEST_SERVER_CERT_DER: &[u8] = &[
    0x30, 0x82, 0x01, 0x80, 0x30, 0x82, 0x01, 0x27, 0xA0, 0x03, 0x02, 0x01, 0x02, 0x02, 0x14, 0x66,
    0xBA, 0xB8, 0x04, 0xFC, 0x98, 0x31, 0x1B, 0xF6, 0x04, 0x95, 0xD5, 0xCD, 0xA5, 0x29, 0x8C, 0x93,
    0xAA, 0x76, 0x77, 0x30, 0x0A, 0x06, 0x08, 0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x04, 0x03, 0x02, 0x30,
    0x1B, 0x31, 0x19, 0x30, 0x17, 0x06, 0x03, 0x55, 0x04, 0x03, 0x0C, 0x10, 0x52, 0x75, 0x6C, 0x20,
    0x54, 0x65, 0x73, 0x74, 0x20, 0x52, 0x6F, 0x6F, 0x74, 0x20, 0x43, 0x41, 0x30, 0x20, 0x17, 0x0D,
    0x32, 0x30, 0x30, 0x31, 0x30, 0x31, 0x30, 0x30, 0x30, 0x30, 0x30, 0x30, 0x5A, 0x18, 0x0F, 0x32,
    0x30, 0x39, 0x39, 0x31, 0x32, 0x33, 0x31, 0x32, 0x33, 0x35, 0x39, 0x35, 0x39, 0x5A, 0x30, 0x14,
    0x31, 0x12, 0x30, 0x10, 0x06, 0x03, 0x55, 0x04, 0x03, 0x0C, 0x09, 0x6C, 0x6F, 0x63, 0x61, 0x6C,
    0x68, 0x6F, 0x73, 0x74, 0x30, 0x59, 0x30, 0x13, 0x06, 0x07, 0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x02,
    0x01, 0x06, 0x08, 0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x03, 0x01, 0x07, 0x03, 0x42, 0x00, 0x04, 0x33,
    0x83, 0xEB, 0x76, 0x16, 0xEB, 0x1F, 0x85, 0xB7, 0x62, 0xDB, 0x04, 0x51, 0xB3, 0xA2, 0xF9, 0xC1,
    0xF7, 0x70, 0xB8, 0x24, 0xA0, 0x72, 0x0B, 0xC5, 0x34, 0xD7, 0x52, 0xE8, 0xDB, 0xAE, 0xB5, 0xB6,
    0x57, 0x3F, 0x09, 0xD9, 0x11, 0x9F, 0xA2, 0xDB, 0xA4, 0x80, 0xFC, 0x68, 0x83, 0x48, 0x62, 0x92,
    0x30, 0x64, 0xA6, 0x15, 0x53, 0x4D, 0x3E, 0xE9, 0x92, 0x5F, 0xB1, 0x90, 0x43, 0xEB, 0x3B, 0xA3,
    0x4E, 0x30, 0x4C, 0x30, 0x09, 0x06, 0x03, 0x55, 0x1D, 0x13, 0x04, 0x02, 0x30, 0x00, 0x30, 0x0E,
    0x06, 0x03, 0x55, 0x1D, 0x0F, 0x01, 0x01, 0xFF, 0x04, 0x04, 0x03, 0x02, 0x07, 0x80, 0x30, 0x13,
    0x06, 0x03, 0x55, 0x1D, 0x25, 0x04, 0x0C, 0x30, 0x0A, 0x06, 0x08, 0x2B, 0x06, 0x01, 0x05, 0x05,
    0x07, 0x03, 0x01, 0x30, 0x1A, 0x06, 0x03, 0x55, 0x1D, 0x11, 0x04, 0x13, 0x30, 0x11, 0x82, 0x09,
    0x6C, 0x6F, 0x63, 0x61, 0x6C, 0x68, 0x6F, 0x73, 0x74, 0x87, 0x04, 0x7F, 0x00, 0x00, 0x01, 0x30,
    0x0A, 0x06, 0x08, 0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x04, 0x03, 0x02, 0x03, 0x47, 0x00, 0x30, 0x44,
    0x02, 0x20, 0x50, 0xF4, 0x0C, 0x42, 0x4A, 0xC0, 0xF1, 0xBF, 0x4B, 0x03, 0xD9, 0xEF, 0xA8, 0x09,
    0x26, 0x18, 0x3D, 0x1C, 0x99, 0xBB, 0x8A, 0x2B, 0x6F, 0xB0, 0x57, 0xB7, 0x5C, 0x70, 0x26, 0xD8,
    0xB5, 0x64, 0x02, 0x20, 0x21, 0x85, 0x61, 0xD4, 0xDB, 0x33, 0x6A, 0x0A, 0x86, 0x9E, 0x6C, 0x25,
    0xF4, 0xC6, 0xEF, 0xD0, 0xDD, 0x6D, 0x88, 0x89, 0xCC, 0x27, 0x0E, 0x3E, 0x30, 0x5C, 0x25, 0x3A,
    0x55, 0xB7, 0x39, 0xFD,
];

const TEST_SERVER_KEY_DER: &[u8] = &[
    0x30, 0x81, 0x87, 0x02, 0x01, 0x00, 0x30, 0x13, 0x06, 0x07, 0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x02,
    0x01, 0x06, 0x08, 0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x03, 0x01, 0x07, 0x04, 0x6D, 0x30, 0x6B, 0x02,
    0x01, 0x01, 0x04, 0x20, 0x48, 0xB6, 0x1B, 0xCC, 0x9D, 0x92, 0x3A, 0xDB, 0xF9, 0x60, 0x23, 0x0F,
    0x73, 0x94, 0xF8, 0x26, 0x97, 0xDA, 0x3C, 0xF5, 0xEF, 0xC4, 0xF4, 0x5B, 0xC4, 0x8F, 0xC9, 0x24,
    0x0C, 0x24, 0xA4, 0x62, 0xA1, 0x44, 0x03, 0x42, 0x00, 0x04, 0x33, 0x83, 0xEB, 0x76, 0x16, 0xEB,
    0x1F, 0x85, 0xB7, 0x62, 0xDB, 0x04, 0x51, 0xB3, 0xA2, 0xF9, 0xC1, 0xF7, 0x70, 0xB8, 0x24, 0xA0,
    0x72, 0x0B, 0xC5, 0x34, 0xD7, 0x52, 0xE8, 0xDB, 0xAE, 0xB5, 0xB6, 0x57, 0x3F, 0x09, 0xD9, 0x11,
    0x9F, 0xA2, 0xDB, 0xA4, 0x80, 0xFC, 0x68, 0x83, 0x48, 0x62, 0x92, 0x30, 0x64, 0xA6, 0x15, 0x53,
    0x4D, 0x3E, 0xE9, 0x92, 0x5F, 0xB1, 0x90, 0x43, 0xEB, 0x3B,
];

const TEST_UNTRUSTED_CERT_DER: &[u8] = &[
    0x30, 0x82, 0x01, 0x54, 0x30, 0x81, 0xFB, 0xA0, 0x03, 0x02, 0x01, 0x02, 0x02, 0x14, 0x4D, 0xF9,
    0xDE, 0x8F, 0xB0, 0x6D, 0xAC, 0xF8, 0xEB, 0xA1, 0x6D, 0x66, 0x2C, 0x8A, 0xE7, 0xD8, 0x10, 0xA3,
    0xF7, 0xB4, 0x30, 0x0A, 0x06, 0x08, 0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x04, 0x03, 0x02, 0x30, 0x14,
    0x31, 0x12, 0x30, 0x10, 0x06, 0x03, 0x55, 0x04, 0x03, 0x0C, 0x09, 0x6C, 0x6F, 0x63, 0x61, 0x6C,
    0x68, 0x6F, 0x73, 0x74, 0x30, 0x20, 0x17, 0x0D, 0x32, 0x30, 0x30, 0x31, 0x30, 0x31, 0x30, 0x30,
    0x30, 0x30, 0x30, 0x30, 0x5A, 0x18, 0x0F, 0x32, 0x30, 0x39, 0x39, 0x31, 0x32, 0x33, 0x31, 0x32,
    0x33, 0x35, 0x39, 0x35, 0x39, 0x5A, 0x30, 0x14, 0x31, 0x12, 0x30, 0x10, 0x06, 0x03, 0x55, 0x04,
    0x03, 0x0C, 0x09, 0x6C, 0x6F, 0x63, 0x61, 0x6C, 0x68, 0x6F, 0x73, 0x74, 0x30, 0x59, 0x30, 0x13,
    0x06, 0x07, 0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x02, 0x01, 0x06, 0x08, 0x2A, 0x86, 0x48, 0xCE, 0x3D,
    0x03, 0x01, 0x07, 0x03, 0x42, 0x00, 0x04, 0xD7, 0x99, 0x2F, 0x47, 0xB5, 0x22, 0x2D, 0xC7, 0x67,
    0x53, 0x9D, 0xB8, 0x6E, 0x1D, 0xBD, 0xF9, 0x96, 0x48, 0x10, 0x49, 0x26, 0xB7, 0xC9, 0x97, 0xCD,
    0x36, 0x24, 0xC3, 0xC9, 0xAF, 0xCD, 0x4E, 0xF2, 0x63, 0x55, 0x13, 0x24, 0x23, 0x4C, 0x36, 0x5B,
    0x87, 0x66, 0x8D, 0x5F, 0x8C, 0xB9, 0xE3, 0x2A, 0xED, 0xDB, 0x28, 0xEA, 0x43, 0x52, 0x5E, 0x09,
    0x9E, 0x34, 0x13, 0xC8, 0xE0, 0x3D, 0x62, 0xA3, 0x29, 0x30, 0x27, 0x30, 0x09, 0x06, 0x03, 0x55,
    0x1D, 0x13, 0x04, 0x02, 0x30, 0x00, 0x30, 0x1A, 0x06, 0x03, 0x55, 0x1D, 0x11, 0x04, 0x13, 0x30,
    0x11, 0x82, 0x09, 0x6C, 0x6F, 0x63, 0x61, 0x6C, 0x68, 0x6F, 0x73, 0x74, 0x87, 0x04, 0x7F, 0x00,
    0x00, 0x01, 0x30, 0x0A, 0x06, 0x08, 0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x04, 0x03, 0x02, 0x03, 0x48,
    0x00, 0x30, 0x45, 0x02, 0x21, 0x00, 0xA7, 0xE2, 0x90, 0x09, 0xBC, 0x34, 0xB7, 0x54, 0x5B, 0x89,
    0x36, 0x5C, 0xA7, 0x3F, 0x62, 0xCA, 0xB0, 0x15, 0x7D, 0x96, 0x73, 0x37, 0x4E, 0xBC, 0x28, 0xD2,
    0x3B, 0xF3, 0xCA, 0x6E, 0x77, 0x08, 0x02, 0x20, 0x55, 0x4B, 0xE0, 0x2A, 0x70, 0x26, 0xE8, 0xE4,
    0xE8, 0x1B, 0x90, 0x9E, 0xB4, 0xE6, 0x7F, 0x63, 0xEB, 0xD8, 0x40, 0x1B, 0x89, 0xFB, 0xD3, 0x5C,
    0xF9, 0x88, 0xEF, 0x51, 0x8C, 0x2E, 0x56, 0xDD,
];

const TEST_UNTRUSTED_KEY_DER: &[u8] = &[
    0x30, 0x81, 0x87, 0x02, 0x01, 0x00, 0x30, 0x13, 0x06, 0x07, 0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x02,
    0x01, 0x06, 0x08, 0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x03, 0x01, 0x07, 0x04, 0x6D, 0x30, 0x6B, 0x02,
    0x01, 0x01, 0x04, 0x20, 0x33, 0x24, 0x5D, 0xB6, 0xE4, 0x69, 0x7C, 0x6D, 0xF7, 0x23, 0xC3, 0x0F,
    0xC2, 0xD7, 0x51, 0x96, 0x50, 0x7A, 0x63, 0xCC, 0x8C, 0x3E, 0xF0, 0xA8, 0xA0, 0xA1, 0x9F, 0xE2,
    0x4C, 0x50, 0x9D, 0xFB, 0xA1, 0x44, 0x03, 0x42, 0x00, 0x04, 0xD7, 0x99, 0x2F, 0x47, 0xB5, 0x22,
    0x2D, 0xC7, 0x67, 0x53, 0x9D, 0xB8, 0x6E, 0x1D, 0xBD, 0xF9, 0x96, 0x48, 0x10, 0x49, 0x26, 0xB7,
    0xC9, 0x97, 0xCD, 0x36, 0x24, 0xC3, 0xC9, 0xAF, 0xCD, 0x4E, 0xF2, 0x63, 0x55, 0x13, 0x24, 0x23,
    0x4C, 0x36, 0x5B, 0x87, 0x66, 0x8D, 0x5F, 0x8C, 0xB9, 0xE3, 0x2A, 0xED, 0xDB, 0x28, 0xEA, 0x43,
    0x52, 0x5E, 0x09, 0x9E, 0x34, 0x13, 0xC8, 0xE0, 0x3D, 0x62,
];

// =========================================================================
// AC-1: `stdlib/json_tape.rul` (`CAP_NONE`, RFC 8259, Adversarial, RLFX)
// =========================================================================

#[test]
fn v12_stdlib_json_tape_cap_none_rfc8259_and_adversarial() -> Result<(), String> {
    let json_src = stdlib_module_source("json_tape")
        .ok_or_else(|| "missing embedded stdlib/json_tape".to_owned())?;
    let json_mod = assemble_rls(json_src).map_err(|e| format!("assemble json_tape: {e}"))?;
    assert_eq!(
        json_mod.capability_mask, CAP_NONE,
        "json_tape must declare cap 0x0"
    );
    assert_all_plain_lo0_regions(&json_mod, "json_tape")?;
    let _ = verify_module(&json_mod).map_err(|d| format!("verify_module json_tape: {d:?}"))?;

    // Build test payload pool
    let mut pool = DataPool::new();
    let rich_json = br#"{"k\u0065y\n1":{"nested":[1,2,{"deep":true}]},"arr":[null,false,true,-3.14e+2,0.001,9223372036854775807,-9223372036854775808,"hi \"\\\/\b\f\n\r\t\u0041\u03B1\u4E2D\uD83D\uDE80"],"after":42}"#;
    let (p_rich_o, p_rich_l) = pool.push(rich_json);
    let (k_esc_o, k_esc_l) = pool.push(b"key\n1");
    let (k_arr_o, k_arr_l) = pool.push(b"arr");
    let (k_after_o, k_after_l) = pool.push(b"after");
    let (p_ovf_o, p_ovf_l) = pool.push(b"9223372036854775808");
    let depth64 = format!("{}{}", "[".repeat(64), "]".repeat(64));
    let depth65 = format!("{}{}", "[".repeat(65), "]".repeat(65));
    let (p_d64_o, p_d64_l) = pool.push(depth64.as_bytes());
    let (p_d65_o, p_d65_l) = pool.push(depth65.as_bytes());
    let (p_lsur_hi_o, p_lsur_hi_l) = pool.push(br#""\uD800""#);
    let (p_lsur_lo_o, p_lsur_lo_l) = pool.push(br#""\uDC00""#);
    let (p_lsur_mix_o, p_lsur_mix_l) = pool.push(br#""\uD800abc""#);
    let bad_payloads: [&[u8]; 12] = [
        b"   ",
        br#"{"a":1} extra"#,
        br#"{"a":1,}"#,
        b"[1,]",
        br#"{"a":1"#,
        b"[1,2",
        br#""unterminated"#,
        b"\"bad\x01ctrl\"",
        br#""\q""#,
        b"01",
        b"1.",
        b"1e+",
    ];
    let mut bad_spans: Vec<(usize, usize)> = Vec::new();
    for &bp in &bad_payloads {
        bad_spans.push(pool.push(bp));
    }

    // Driver module writing results into `std.io.out` (slot 4):
    // First 26 i64 results (little-endian, 208 bytes), followed by exact unescaped UTF-8 string bytes.
    let mut rls = format!(
        r#"cap NONE
import region json.src 0
import region json.tape 1
import region json.stack 2
import region json.out 3
import func json::init 0
import func json::parse 1
import func json::node_count 2
import func json::node_kind 3
import func json::node_off 4
import func json::node_len 5
import func json::node_size 6
import func json::node_next 7
import func json::obj_find_key 8
import func json::arr_get 9
import func json::read_i64 10
import func json::last_status 11
import func json::unescape_str 12
export func test::main 16

proof 1 rule=loop_bound target=0 lo=0 hi=4096 witness=0
data seg 0 hex "{}"
proof 3 rule=region_decl target=0 lo=0 hi=4194304 witness=u8:plain
proof 4 rule=region_decl target=1 lo=0 hi=4194304 witness=i64:plain
proof 5 rule=region_decl target=2 lo=0 hi=256 witness=i64:plain
proof 6 rule=region_decl target=3 lo=0 hi=4194304 witness=u8:plain
proof 7 rule=region_decl target=4 lo=0 hi=65536 witness=u8:output
proof 8 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 9 rule=func_sig target=1 lo=1 hi=i64 witness=i64
proof 10 rule=func_sig target=2 lo=0 hi=0 witness=i64
proof 11 rule=func_sig target=3 lo=1 hi=i64 witness=i64
proof 12 rule=func_sig target=4 lo=1 hi=i64 witness=i64
proof 13 rule=func_sig target=5 lo=1 hi=i64 witness=i64
proof 14 rule=func_sig target=6 lo=1 hi=i64 witness=i64
proof 15 rule=func_sig target=7 lo=1 hi=i64 witness=i64
proof 16 rule=func_sig target=8 lo=3 hi=i64,i64,i64 witness=i64
proof 17 rule=func_sig target=9 lo=2 hi=i64,i64 witness=i64
proof 18 rule=func_sig target=10 lo=1 hi=i64 witness=i64
proof 19 rule=func_sig target=11 lo=0 hi=0 witness=i64
proof 20 rule=func_sig target=12 lo=2 hi=i64,i64 witness=i64
proof 21 rule=func_sig target=13 lo=2 hi=i64,i64 witness=i64
proof 22 rule=func_sig target=14 lo=2 hi=i64,i64 witness=i64
proof 23 rule=func_sig target=15 lo=1 hi=i64 witness=i64
proof 24 rule=func_sig target=16 lo=0 hi=0 witness=i64
proof 25 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 26 rule=func_region_effect func=0 slot=1 pre=owned post=owned
proof 27 rule=func_region_effect func=0 slot=2 pre=owned post=owned
proof 28 rule=func_region_effect func=0 slot=3 pre=owned post=owned
proof 29 rule=func_region_effect func=1 slot=0 pre=owned post=owned
proof 30 rule=func_region_effect func=1 slot=1 pre=owned post=owned
proof 31 rule=func_region_effect func=1 slot=2 pre=owned post=owned
proof 32 rule=func_region_effect func=2 slot=1 pre=owned post=owned
proof 33 rule=func_region_effect func=3 slot=1 pre=owned post=owned
proof 34 rule=func_region_effect func=4 slot=1 pre=owned post=owned
proof 35 rule=func_region_effect func=5 slot=1 pre=owned post=owned
proof 36 rule=func_region_effect func=6 slot=1 pre=owned post=owned
proof 37 rule=func_region_effect func=7 slot=1 pre=owned post=owned
proof 38 rule=func_region_effect func=8 slot=0 pre=owned post=owned
proof 39 rule=func_region_effect func=8 slot=1 pre=owned post=owned
proof 40 rule=func_region_effect func=8 slot=3 pre=owned post=owned
proof 41 rule=func_region_effect func=9 slot=1 pre=owned post=owned
proof 42 rule=func_region_effect func=10 slot=0 pre=owned post=owned
proof 43 rule=func_region_effect func=10 slot=1 pre=owned post=owned
proof 44 rule=func_region_effect func=11 slot=1 pre=owned post=owned
proof 45 rule=func_region_effect func=12 slot=0 pre=owned post=owned
proof 46 rule=func_region_effect func=12 slot=1 pre=owned post=owned
proof 47 rule=func_region_effect func=12 slot=3 pre=owned post=owned
proof 48 rule=func_region_effect func=13 slot=0 pre=owned post=owned
proof 49 rule=func_region_effect func=14 slot=3 pre=owned post=owned
proof 50 rule=func_region_effect func=15 slot=4 pre=owned post=owned
proof 51 rule=func_region_effect func=16 slot=0 pre=owned post=owned
proof 52 rule=func_region_effect func=16 slot=1 pre=owned post=owned
proof 53 rule=func_region_effect func=16 slot=2 pre=owned post=owned
proof 54 rule=func_region_effect func=16 slot=3 pre=owned post=owned
proof 55 rule=func_region_effect func=16 slot=4 pre=owned post=owned

# func 13: load_src(seg_off, len) -> len
node $fn_13 = Func i64x1 a=13 b=0
node $s_off = LocalGet i64x1 a=0 b=0
node $s_len = LocalGet i64x1 a=1 b=0
node $s_rn = RegionNew u8x1 a=0 b=$s_len
node $s_z = ConstI64 i64x1 const_i64=0
node $s_1 = ConstI64 i64x1 const_i64=1
node $s_li = LocalSet i64x1 a=2 b=$s_z
node $s_blk = Block i64x1 a=0 b=0
node $s_lp = Loop i64x1 proof=1 a=0 b=0
node $s_i = LocalGet i64x1 a=2 b=0
node $s_lt = CmpLt maskx1 a=$s_i b=$s_len
node $s_dn = MaskNot maskx1 a=$s_lt b=0
node $s_br = BrIf i64x1 a=$s_dn b=1
node $s_idx = Add i64x1 a=$s_off b=$s_i
node $s_b = ConstDataLoad u8x1 a=0 b=$s_idx
node $s_st = RegionStore u8x1 a=0 b=$s_i c=$s_b
node $s_i2 = Add i64x1 a=$s_i b=$s_1
node $s_si = LocalSet i64x1 a=2 b=$s_i2
node $s_ct = Br i64x1 a=0 b=0
node $s_e1 = End i64x1 a=0 b=0
node $s_e2 = End i64x1 a=0 b=0
node $s_end = End i64x1 a=$s_len b=1

# func 14: load_key(seg_off, len) -> len into json.out[0..len)
node $fn_14 = Func i64x1 a=14 b=0
node $k_off = LocalGet i64x1 a=0 b=0
node $k_len = LocalGet i64x1 a=1 b=0
node $k_z = ConstI64 i64x1 const_i64=0
node $k_1 = ConstI64 i64x1 const_i64=1
node $k_li = LocalSet i64x1 a=2 b=$k_z
node $k_blk = Block i64x1 a=0 b=0
node $k_lp = Loop i64x1 proof=1 a=0 b=0
node $k_i = LocalGet i64x1 a=2 b=0
node $k_lt = CmpLt maskx1 a=$k_i b=$k_len
node $k_dn = MaskNot maskx1 a=$k_lt b=0
node $k_br = BrIf i64x1 a=$k_dn b=1
node $k_idx = Add i64x1 a=$k_off b=$k_i
node $k_b = ConstDataLoad u8x1 a=0 b=$k_idx
node $k_st = RegionStore u8x1 a=3 b=$k_i c=$k_b
node $k_i2 = Add i64x1 a=$k_i b=$k_1
node $k_si = LocalSet i64x1 a=2 b=$k_i2
node $k_ct = Br i64x1 a=0 b=0
node $k_e1 = End i64x1 a=0 b=0
node $k_e2 = End i64x1 a=0 b=0
node $k_end = End i64x1 a=$k_len b=1

# func 15: push_i64(val) -> new_out_len into std.io.out (slot 4)
node $fn_15 = Func i64x1 a=15 b=0
node $p_val = LocalGet i64x1 a=0 b=0
node $p_old = RegionLen i64x1 a=4 b=0
node $p_c8 = ConstI64 i64x1 const_i64=8
node $p_new = RegionGrow i64x1 a=4 b=$p_c8
node $p_z = ConstI64 i64x1 const_i64=0
node $p_1 = ConstI64 i64x1 const_i64=1
node $p_255 = ConstI64 i64x1 const_i64=255
node $p_li = LocalSet i64x1 a=1 b=$p_z
node $p_blk = Block i64x1 a=0 b=0
node $p_lp = Loop i64x1 proof=1 a=0 b=0
node $p_i = LocalGet i64x1 a=1 b=0
node $p_lt = CmpLt maskx1 a=$p_i b=$p_c8
node $p_dn = MaskNot maskx1 a=$p_lt b=0
node $p_br = BrIf i64x1 a=$p_dn b=1
node $p_sh = Mul i64x1 a=$p_i b=$p_c8
node $p_sr = ShrU i64x1 a=$p_val b=$p_sh
node $p_bt = BitAnd i64x1 a=$p_sr b=$p_255
node $p_u8 = Cast u8x1 a=$p_bt b=0
node $p_dst = Add i64x1 a=$p_old b=$p_i
node $p_st = RegionStore u8x1 a=4 b=$p_dst c=$p_u8
node $p_i2 = Add i64x1 a=$p_i b=$p_1
node $p_si = LocalSet i64x1 a=1 b=$p_i2
node $p_ct = Br i64x1 a=0 b=0
node $p_e1 = End i64x1 a=0 b=0
node $p_e2 = End i64x1 a=0 b=0
node $p_end = End i64x1 a=$p_new b=1

node $fn_16 = Func i64x1 a=16 b=0
node $m_c0 = ConstI64 i64x1 const_i64=0
node $m_c1 = ConstI64 i64x1 const_i64=1
node $m_init = Call i64x1 a=0 b=none c=none
# 1. Parse rich JSON
node $m_ro = ConstI64 i64x1 const_i64={p_rich_o}
node $m_rl = ConstI64 i64x1 const_i64={p_rich_l}
node $m_ls1 = Call i64x1 a=13 b=$m_ro c=$m_rl
node $m_nc = Call i64x1 a=1 b=$m_rl c=none
node $m_w0 = Call i64x1 a=15 b=$m_nc c=none
node $m_rk = Call i64x1 a=3 b=$m_c0 c=none
node $m_w1 = Call i64x1 a=15 b=$m_rk c=none
node $m_rsz = Call i64x1 a=6 b=$m_c0 c=none
node $m_w2 = Call i64x1 a=15 b=$m_rsz c=none
node $m_rnxt = Call i64x1 a=7 b=$m_c0 c=none
node $m_w3 = Call i64x1 a=15 b=$m_rnxt c=none
# Find escaped key "key\n1" -> OBJECT
node $m_keo = ConstI64 i64x1 const_i64={k_esc_o}
node $m_kel = ConstI64 i64x1 const_i64={k_esc_l}
node $m_lk1 = Call i64x1 a=14 b=$m_keo c=$m_kel
node $m_ca1 = CallArg i64x1 a=$m_kel b=none
node $m_v1 = Call i64x1 a=8 b=$m_c0 c=$m_c0
node $m_v1k = Call i64x1 a=3 b=$m_v1 c=none
node $m_w4 = Call i64x1 a=15 b=$m_v1k c=none
# Find "after" skipping nested subtrees -> 42 (status 0)
node $m_kao = ConstI64 i64x1 const_i64={k_after_o}
node $m_kal = ConstI64 i64x1 const_i64={k_after_l}
node $m_lk2 = Call i64x1 a=14 b=$m_kao c=$m_kal
node $m_ca2 = CallArg i64x1 a=$m_kal b=none
node $m_va = Call i64x1 a=8 b=$m_c0 c=$m_c0
node $m_av = Call i64x1 a=10 b=$m_va c=none
node $m_as = Call i64x1 a=11 b=none c=none
node $m_w5 = Call i64x1 a=15 b=$m_av c=none
node $m_w6 = Call i64x1 a=15 b=$m_as c=none
# Find "arr" -> elements 0..7
node $m_karo = ConstI64 i64x1 const_i64={k_arr_o}
node $m_karl = ConstI64 i64x1 const_i64={k_arr_l}
node $m_lk3 = Call i64x1 a=14 b=$m_karo c=$m_karl
node $m_ca3 = CallArg i64x1 a=$m_karl b=none
node $m_arr = Call i64x1 a=8 b=$m_c0 c=$m_c0
node $m_e0 = Call i64x1 a=9 b=$m_arr c=$m_c0
node $m_e0k = Call i64x1 a=3 b=$m_e0 c=none
node $m_w7 = Call i64x1 a=15 b=$m_e0k c=none
node $m_e1 = Call i64x1 a=9 b=$m_arr c=$m_c1
node $m_e1k = Call i64x1 a=3 b=$m_e1 c=none
node $m_w8 = Call i64x1 a=15 b=$m_e1k c=none
node $m_c2 = ConstI64 i64x1 const_i64=2
node $m_e2 = Call i64x1 a=9 b=$m_arr c=$m_c2
node $m_e2k = Call i64x1 a=3 b=$m_e2 c=none
node $m_w9 = Call i64x1 a=15 b=$m_e2k c=none
# elem[3] = -3.14e+2 -> read_i64 fails (last_status < 0)
node $m_c3 = ConstI64 i64x1 const_i64=3
node $m_e3 = Call i64x1 a=9 b=$m_arr c=$m_c3
node $m_fval = Call i64x1 a=10 b=$m_e3 c=none
node $m_fst = Call i64x1 a=11 b=none c=none
node $m_w10 = Call i64x1 a=15 b=$m_fst c=none
# elem[5] = i64::MAX
node $m_c5 = ConstI64 i64x1 const_i64=5
node $m_e5 = Call i64x1 a=9 b=$m_arr c=$m_c5
node $m_imax = Call i64x1 a=10 b=$m_e5 c=none
node $m_imax_st = Call i64x1 a=11 b=none c=none
node $m_w11 = Call i64x1 a=15 b=$m_imax c=none
node $m_w12 = Call i64x1 a=15 b=$m_imax_st c=none
# elem[6] = i64::MIN
node $m_c6 = ConstI64 i64x1 const_i64=6
node $m_e6 = Call i64x1 a=9 b=$m_arr c=$m_c6
node $m_imin = Call i64x1 a=10 b=$m_e6 c=none
node $m_imin_st = Call i64x1 a=11 b=none c=none
node $m_w13 = Call i64x1 a=15 b=$m_imin c=none
node $m_w14 = Call i64x1 a=15 b=$m_imin_st c=none
# elem[7] = string with BMP + UTF-16 surrogate pair -> unescape into json.out[256..]
node $m_c7 = ConstI64 i64x1 const_i64=7
node $m_e7 = Call i64x1 a=9 b=$m_arr c=$m_c7
node $m_c256 = ConstI64 i64x1 const_i64=256
node $m_ulen = Call i64x1 a=12 b=$m_e7 c=$m_c256
node $m_w15 = Call i64x1 a=15 b=$m_ulen c=none
# 2. i64::MAX + 1 overflow -> parse >= 1, read_i64 last_status < 0
node $m_oo = ConstI64 i64x1 const_i64={p_ovf_o}
node $m_ol = ConstI64 i64x1 const_i64={p_ovf_l}
node $m_lo = Call i64x1 a=13 b=$m_oo c=$m_ol
node $m_po = Call i64x1 a=1 b=$m_ol c=none
node $m_ro2 = Call i64x1 a=10 b=$m_c0 c=none
node $m_ost = Call i64x1 a=11 b=none c=none
node $m_w16 = Call i64x1 a=15 b=$m_ost c=none
# 3. Depth 64 succeeds, depth 65 rejected
node $m_d64o = ConstI64 i64x1 const_i64={p_d64_o}
node $m_d64l = ConstI64 i64x1 const_i64={p_d64_l}
node $m_ld64 = Call i64x1 a=13 b=$m_d64o c=$m_d64l
node $m_pd64 = Call i64x1 a=1 b=$m_d64l c=none
node $m_w17 = Call i64x1 a=15 b=$m_pd64 c=none
node $m_d65o = ConstI64 i64x1 const_i64={p_d65_o}
node $m_d65l = ConstI64 i64x1 const_i64={p_d65_l}
node $m_ld65 = Call i64x1 a=13 b=$m_d65o c=$m_d65l
node $m_pd65 = Call i64x1 a=1 b=$m_d65l c=none
node $m_w18 = Call i64x1 a=15 b=$m_pd65 c=none
# 4. Lone surrogates rejected by unescape_str (< 0)
node $m_sho = ConstI64 i64x1 const_i64={p_lsur_hi_o}
node $m_shl = ConstI64 i64x1 const_i64={p_lsur_hi_l}
node $m_lsh = Call i64x1 a=13 b=$m_sho c=$m_shl
node $m_psh = Call i64x1 a=1 b=$m_shl c=none
node $m_ush = Call i64x1 a=12 b=$m_c0 c=$m_c0
node $m_w19 = Call i64x1 a=15 b=$m_ush c=none
node $m_slo = ConstI64 i64x1 const_i64={p_lsur_lo_o}
node $m_sll = ConstI64 i64x1 const_i64={p_lsur_lo_l}
node $m_lsl = Call i64x1 a=13 b=$m_slo c=$m_sll
node $m_psl = Call i64x1 a=1 b=$m_sll c=none
node $m_usl = Call i64x1 a=12 b=$m_c0 c=$m_c0
node $m_w20 = Call i64x1 a=15 b=$m_usl c=none
node $m_smo = ConstI64 i64x1 const_i64={p_lsur_mix_o}
node $m_sml = ConstI64 i64x1 const_i64={p_lsur_mix_l}
node $m_lsm = Call i64x1 a=13 b=$m_smo c=$m_sml
node $m_psm = Call i64x1 a=1 b=$m_sml c=none
node $m_usm = Call i64x1 a=12 b=$m_c0 c=$m_c0
node $m_w21 = Call i64x1 a=15 b=$m_usm c=none
# 5. Empty input (src_len = 0) rejected
node $m_pemp = Call i64x1 a=1 b=$m_c0 c=none
node $m_w22 = Call i64x1 a=15 b=$m_pemp c=none
"#,
        pool.hex()
    );

    // Count how many of the 12 adversarial payloads are rejected (< 0)
    rls.push_str("node $m_bad_cnt = LocalSet i64x1 a=0 b=$m_c0\n");
    for (idx, (bo, bl)) in bad_spans.iter().enumerate() {
        let _ = writeln!(
            rls,
            "node $b_o{idx} = ConstI64 i64x1 const_i64={bo}\n\
             node $b_l{idx} = ConstI64 i64x1 const_i64={bl}\n\
             node $b_cp{idx} = Call i64x1 a=13 b=$b_o{idx} c=$b_l{idx}\n\
             node $b_p{idx} = Call i64x1 a=1 b=$b_l{idx} c=none\n\
             node $b_lt{idx} = CmpLt maskx1 a=$b_p{idx} b=$m_c0\n\
             node $b_if{idx} = If i64x1 a=$b_lt{idx} b=0\n\
             node $b_g{idx} = LocalGet i64x1 a=0 b=0\n\
             node $b_a{idx} = Add i64x1 a=$b_g{idx} b=$m_c1\n\
             node $b_s{idx} = LocalSet i64x1 a=0 b=$b_a{idx}\n\
             node $b_e{idx} = End i64x1 a=0 b=0"
        );
    }
    rls.push_str(
        r#"node $m_bc = LocalGet i64x1 a=0 b=0
node $m_w23 = Call i64x1 a=15 b=$m_bc c=none
# Append the unescaped UTF-8 string bytes from json.out[256..256+ulen) to std.io.out
node $m_out_base = RegionLen i64x1 a=4 b=0
node $m_og = RegionGrow i64x1 a=4 b=$m_ulen
node $m_ui = LocalSet i64x1 a=1 b=$m_c0
node $m_ublk = Block i64x1 a=0 b=0
node $m_ulp = Loop i64x1 proof=1 a=0 b=0
node $m_i = LocalGet i64x1 a=1 b=0
node $m_ult = CmpLt maskx1 a=$m_i b=$m_ulen
node $m_udn = MaskNot maskx1 a=$m_ult b=0
node $m_ubr = BrIf i64x1 a=$m_udn b=1
node $m_usrc = Add i64x1 a=$m_c256 b=$m_i
node $m_ub = RegionLoad u8x1 a=3 b=$m_usrc
node $m_udst = Add i64x1 a=$m_out_base b=$m_i
node $m_ust = RegionStore u8x1 a=4 b=$m_udst c=$m_ub
node $m_ui2 = Add i64x1 a=$m_i b=$m_c1
node $m_usi = LocalSet i64x1 a=1 b=$m_ui2
node $m_uct = Br i64x1 a=0 b=0
node $m_ue1 = End i64x1 a=0 b=0
node $m_ue2 = End i64x1 a=0 b=0
node $m_end = End i64x1 a=$m_c0 b=1
output $fn_16
"#,
    );

    let driver = assemble_rls(&rls).map_err(|e| format!("assemble json driver: {e}"))?;
    let linked = link_modules(
        &[json_mod.clone(), driver],
        &LinkOptions {
            entry_export: Some("test::main".to_owned()),
            capability_mask: Some(CAP_NONE),
        },
    )
    .map_err(|e| format!("link json_tape harness: {e:?}"))?
    .program;

    let summary = verify_program(&linked).map_err(|d| format!("verify linked json_tape: {d:?}"))?;
    assert!(
        summary.static_cost.is_some(),
        "CAP_NONE linked json_tape program MUST have finite StaticCostSummary"
    );

    let out = run_tier0_and_aot_parity(&linked, &[], "json_tape")?;
    let header_bytes = out
        .get(..24 * 8)
        .ok_or_else(|| format!("short json_tape output: {} B", out.len()))?;
    let vals = decode_i64_le_vec(header_bytes)?;
    let get_v = |i: usize| -> Result<i64, String> {
        vals.get(i)
            .copied()
            .ok_or_else(|| format!("missing result index {i}"))
    };
    assert!(
        get_v(0)? >= 15,
        "node_count should be >= 15, got {}",
        get_v(0)?
    );
    assert_eq!(get_v(1)?, 7, "root must be OBJECT (7)");
    assert_eq!(get_v(2)?, 3, "root object must have 3 pairs");
    assert_eq!(get_v(3)?, get_v(0)?, "root node_next must equal node_count");
    assert_eq!(
        get_v(4)?,
        7,
        "escaped key 'key\\n1' value must be OBJECT (7)"
    );
    assert_eq!(get_v(5)?, 42, "'after' key value must be 42");
    assert_eq!(get_v(6)?, 0, "'after' read_i64 status must be 0");
    assert_eq!(get_v(7)?, 1, "arr[0] must be NULL (1)");
    assert_eq!(get_v(8)?, 2, "arr[1] must be FALSE (2)");
    assert_eq!(get_v(9)?, 3, "arr[2] must be TRUE (3)");
    assert!(get_v(10)? < 0, "float read_i64 must set last_status < 0");
    assert_eq!(get_v(11)?, i64::MAX, "arr[5] must equal i64::MAX");
    assert_eq!(get_v(12)?, 0, "i64::MAX read_i64 status must be 0");
    assert_eq!(get_v(13)?, i64::MIN, "arr[6] must equal i64::MIN");
    assert_eq!(get_v(14)?, 0, "i64::MIN read_i64 status must be 0");
    let expected_unescaped = "hi \"\\/\x08\x0c\n\r\tA\u{03B1}\u{4E2D}\u{1F680}";
    assert_eq!(
        get_v(15)?,
        i64::try_from(expected_unescaped.len()).map_err(|e| e.to_string())?,
        "unescape_str byte length mismatch"
    );
    assert!(
        get_v(16)? < 0,
        "i64::MAX+1 overflow must set last_status < 0"
    );
    assert_eq!(
        get_v(17)?,
        64,
        "depth 64 nested arrays must succeed (64 nodes)"
    );
    assert!(get_v(18)? < 0, "depth 65 nested arrays must fail (< 0)");
    assert!(
        get_v(19)? < 0,
        "lone high surrogate must fail unescape_str (< 0)"
    );
    assert!(
        get_v(20)? < 0,
        "unpaired low surrogate must fail unescape_str (< 0)"
    );
    assert!(
        get_v(21)? < 0,
        "high surrogate without low surrogate must fail (< 0)"
    );
    assert!(get_v(22)? < 0, "empty input must fail parse (< 0)");
    assert_eq!(
        get_v(23)?,
        12,
        "all 12 malformed/adversarial JSON payloads must fail (< 0)"
    );

    let unescaped_bytes = out
        .get(24 * 8..)
        .ok_or_else(|| "missing unescaped string tail".to_owned())?;
    assert_eq!(
        unescaped_bytes,
        expected_unescaped.as_bytes(),
        "unescape_str UTF-8 output mismatch (including BMP + UTF-16 surrogate pair)"
    );

    // Also verify RLFX shared-library export with `json_tape` across Tier 0 + all 4 AOT targets!
    let shared_wrap = r#"cap NONE
import region json.src 0
import region json.tape 1
import region json.stack 2
import region json.out 3
import func json::init 0
import func json::parse 1
c_export 0 func=2 sym="rul_json_count_nodes" params=buf_ro(4) ret=i64
proof 1 rule=loop_bound target=0 lo=0 hi=4096 witness=0
proof 2 rule=region_decl target=0 lo=0 hi=4194304 witness=u8:plain
proof 3 rule=region_decl target=1 lo=0 hi=4194304 witness=i64:plain
proof 4 rule=region_decl target=2 lo=0 hi=256 witness=i64:plain
proof 5 rule=region_decl target=3 lo=0 hi=4194304 witness=u8:plain
proof 6 rule=region_decl target=4 lo=0 hi=4096 witness=u8:plain
proof 7 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 8 rule=func_sig target=1 lo=1 hi=i64 witness=i64
proof 9 rule=func_sig target=2 lo=0 hi=0 witness=i64
proof 10 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 11 rule=func_region_effect func=0 slot=1 pre=owned post=owned
proof 12 rule=func_region_effect func=0 slot=2 pre=owned post=owned
proof 13 rule=func_region_effect func=0 slot=3 pre=owned post=owned
proof 14 rule=func_region_effect func=1 slot=0 pre=owned post=owned
proof 15 rule=func_region_effect func=1 slot=1 pre=owned post=owned
proof 16 rule=func_region_effect func=1 slot=2 pre=owned post=owned
proof 17 rule=func_region_effect func=2 slot=0 pre=owned post=owned
proof 18 rule=func_region_effect func=2 slot=1 pre=owned post=owned
proof 19 rule=func_region_effect func=2 slot=2 pre=owned post=owned
proof 20 rule=func_region_effect func=2 slot=3 pre=owned post=owned
proof 21 rule=func_region_effect func=2 slot=4 pre=leased post=leased
node $fn_2 = Func i64x1 a=2 b=0
node $ci0 = ConstI64 i64x1 const_i64=0
node $ci1 = ConstI64 i64x1 const_i64=1
node $in = Call i64x1 a=0 b=none c=none
node $n = RegionLen i64x1 a=4 b=0
node $rn = RegionNew u8x1 a=0 b=$n
node $si = LocalSet i64x1 a=0 b=$ci0
node $blk = Block i64x1 a=0 b=0
node $lp = Loop i64x1 proof=1 a=0 b=0
node $i = LocalGet i64x1 a=0 b=0
node $lt = CmpLt maskx1 a=$i b=$n
node $dn = MaskNot maskx1 a=$lt b=0
node $br = BrIf i64x1 a=$dn b=1
node $b = RegionLoad u8x1 a=4 b=$i
node $st = RegionStore u8x1 a=0 b=$i c=$b
node $i2 = Add i64x1 a=$i b=$ci1
node $si2 = LocalSet i64x1 a=0 b=$i2
node $ct = Br i64x1 a=0 b=0
node $e1 = End i64x1 a=0 b=0
node $e2 = End i64x1 a=0 b=0
node $cnt = Call i64x1 a=1 b=$n c=none
node $end = End i64x1 a=$cnt b=1
output $fn_2
"#;
    let sw_mod = assemble_rls(shared_wrap).map_err(|e| format!("assemble json shared: {e}"))?;
    let linked_sh = link_shared_modules(&[json_mod, sw_mod], Some(CAP_NONE))
        .map_err(|e| format!("link_shared json_tape: {e:?}"))?
        .program;
    let sh_sum = verify_shared_library(&linked_sh)
        .map_err(|d| format!("verify_shared_library json_tape: {d:?}"))?;
    assert!(sh_sum.static_cost.is_some());
    let sample = br#"{"a":[1,2,3],"b":true}"#;
    let mut export_args = [Tier0ExportArg::BufRo(sample)];
    let res = execute_tier0_export_call(&linked_sh, "rul_json_count_nodes", &mut export_args)
        .map_err(|e| format!("tier0 export json_tape: {e:?}"))?;
    assert_eq!(res.status, RUL_ABI_OK);
    assert_eq!(
        res.bits, 8,
        "expected 8 tape nodes for {{\"a\":[1,2,3],\"b\":true}}"
    );
    for tgt in [
        AotTarget::X86_64Linux,
        AotTarget::AArch64Linux,
        AotTarget::AArch64Macos,
        AotTarget::X86_64Windows,
    ] {
        let (bytes, _rep) = compile_shared_lib_elf64_bytes_for_target(&linked_sh, tgt)
            .map_err(|e| format!("compile_shared json_tape for {tgt:?}: {e:?}"))?;
        assert!(bytes.len() > 256);
    }

    Ok(())
}

// =========================================================================
// AC-2: `stdlib/http_client.rul` & `stdlib/ws_frame.rul` (`CAP_NONE`)
// =========================================================================

#[test]
fn v12_stdlib_http_client_chunked_and_ws_frame_rfc6455() -> Result<(), String> {
    let httpc_src = stdlib_module_source("http_client")
        .ok_or_else(|| "missing embedded stdlib/http_client".to_owned())?;
    let ws_src = stdlib_module_source("ws_frame")
        .ok_or_else(|| "missing embedded stdlib/ws_frame".to_owned())?;
    let httpc_mod = assemble_rls(httpc_src).map_err(|e| format!("assemble http_client: {e}"))?;
    let ws_mod = assemble_rls(ws_src).map_err(|e| format!("assemble ws_frame: {e}"))?;
    assert_eq!(httpc_mod.capability_mask, CAP_NONE);
    assert_eq!(ws_mod.capability_mask, CAP_NONE);
    assert_all_plain_lo0_regions(&httpc_mod, "http_client")?;
    assert_all_plain_lo0_regions(&ws_mod, "ws_frame")?;
    let _ = verify_module(&httpc_mod).map_err(|d| format!("verify_module http_client: {d:?}"))?;
    let _ = verify_module(&ws_mod).map_err(|d| format!("verify_module ws_frame: {d:?}"))?;

    let mut pool = DataPool::new();
    let (s_path_o, s_path_l) = pool.push(b"/api/v1/echo");
    let (s_host_o, s_host_l) = pool.push(b"api.example.com");
    let (s_hdrn_o, s_hdrn_l) = pool.push(b"X-Token");
    let (s_hdrv_o, s_hdrv_l) = pool.push(b"abc123");
    let (s_body_o, s_body_l) = pool.push(br#"{"ok":1}"#);
    let (s_wspath_o, s_wspath_l) = pool.push(b"/ws/live");
    let (s_wskey_o, s_wskey_l) = pool.push(b"dGhlIHNhbXBsZSBub25jZQ==");
    // Injection payloads
    let (s_badpath_o, s_badpath_l) = pool.push(b"/bad\r\nInject: 1");
    let (s_badhdrn_o, s_badhdrn_l) = pool.push(b"Bad Name");
    let (s_badhdrv_o, s_badhdrv_l) = pool.push(b"val\r\nX: 1");
    // Responses
    let resp_101 = b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=\r\n\r\n";
    let (r_101_o, r_101_l) = pool.push(resp_101);
    let (h_accept_o, h_accept_l) = pool.push(b"sec-websocket-accept");
    let resp_204 = b"HTTP/1.1 204 No Content\r\n\r\n";
    let (r_204_o, r_204_l) = pool.push(resp_204);
    let resp_304 = b"HTTP/1.1 304 Not Modified\r\nETag: \"v1\"\r\n\r\n";
    let (r_304_o, r_304_l) = pool.push(resp_304);
    let resp_head = b"HTTP/1.1 200 OK\r\nContent-Length: 999\r\n\r\n";
    let (r_head_o, r_head_l) = pool.push(resp_head);
    let resp_cl = b"HTTP/1.1 200 OK\r\nContent-Length: 11\r\nConnection: close\r\n\r\nhello world";
    let (r_cl_o, r_cl_l) = pool.push(resp_cl);
    let resp_chunked = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5;foo=bar\r\nHello\r\n6\r\n World\r\n0\r\nX-Trail: 1\r\n\r\n";
    let (r_chk_o, r_chk_l) = pool.push(resp_chunked);
    let resp_503 = b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 4\r\n\r\nbusy";
    let (r_503_o, r_503_l) = pool.push(resp_503);
    // Smuggling / malformed responses (all must fail < 0)
    let smuggle_te_cl =
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Length: 5\r\n\r\n0\r\n\r\n";
    let smuggle_dup_cl = b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nContent-Length: 6\r\n\r\n12345";
    let smuggle_bare_lf = b"HTTP/1.1 200 OK\nContent-Length: 0\n\n";
    let smuggle_ovf_chk = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\nffffffff\r\n";
    let (sm1_o, sm1_l) = pool.push(smuggle_te_cl);
    let (sm2_o, sm2_l) = pool.push(smuggle_dup_cl);
    let (sm3_o, sm3_l) = pool.push(smuggle_bare_lf);
    let (sm4_o, sm4_l) = pool.push(smuggle_ovf_chk);
    // WebSocket payloads & adversarial wire frames
    let (wsp_o, wsp_l) = pool.push(b"hello-ws");
    let (wsc_o, wsc_l) = pool.push(&[0x03, 0xE8, b'b', b'y', b'e']); // close code 1000 + "bye"
    let bad_ws_frames: [&[u8]; 11] = [
        &[0x91, 0x00],                                                 // non-zero RSV1
        &[0x83, 0x00],                                                 // reserved opcode 3
        &[0x09, 0x00],                                                 // fragmented PING
        &[0x89, 0x7E, 0x00, 0x7E],                                     // control frame > 125
        &[0x82, 0x7E, 0x00, 0x64], // non-minimal 16-bit len (100)
        &[0x82, 0x7F, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xC8], // non-minimal 64-bit len (200)
        &[0x82, 0x7F, 0x80, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00], // MSB-set 64-bit len
        &[0x81, 0x80, 0x00, 0x00, 0x00, 0x00], // masked when require_unmasked=1
        &[0x88, 0x01, 0x00],                   // 1-byte Close frame
        &[0x88, 0x02, 0x03, 0xEE],             // invalid close code 1006
        &[0x88, 0x02, 0x03, 0xF7],             // invalid close code 1015
    ];
    let mut bad_ws_spans: Vec<(usize, usize)> = Vec::new();
    for &f in &bad_ws_frames {
        bad_ws_spans.push(pool.push(f));
    }

    let mut rls = format!(
        r#"cap NONE
import region httpc.tx 0
import region httpc.rx 1
import region httpc.body 2
import region httpc.scratch 3
import region httpc.meta 4
import region ws.rx 5
import region ws.tx 6
import region ws.payload 7
import region ws.meta 8
import func httpc::init 0
import func httpc::span 1
import func httpc::req_begin 2
import func httpc::req_add_header 3
import func httpc::req_finish 4
import func httpc::req_ws_upgrade 5
import func httpc::resp_reset 6
import func httpc::resp_parse 7
import func httpc::resp_status 8
import func httpc::resp_body_len 9
import func httpc::resp_keep_alive 10
import func httpc::resp_find_header 11
import func ws::init 12
import func ws::encode_frame 13
import func ws::decode_frame 14
import func ws::frame_fin 15
import func ws::frame_opcode 16
import func ws::frame_payload_len 17
import func ws::frame_close_code 18
export func test::main 23

proof 1 rule=loop_bound target=0 lo=0 hi=80000 witness=0
data seg 0 hex "{}"
proof 3 rule=region_decl target=0 lo=0 hi=68157440 witness=u8:plain
proof 4 rule=region_decl target=1 lo=0 hi=68157440 witness=u8:plain
proof 5 rule=region_decl target=2 lo=0 hi=67108864 witness=u8:plain
proof 6 rule=region_decl target=3 lo=0 hi=65536 witness=u8:plain
proof 7 rule=region_decl target=4 lo=0 hi=64 witness=i64:plain
proof 8 rule=region_decl target=5 lo=0 hi=67108880 witness=u8:plain
proof 9 rule=region_decl target=6 lo=0 hi=67108880 witness=u8:plain
proof 10 rule=region_decl target=7 lo=0 hi=67108864 witness=u8:plain
proof 11 rule=region_decl target=8 lo=0 hi=16 witness=i64:plain
proof 12 rule=region_decl target=9 lo=0 hi=65536 witness=u8:output
proof 13 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 14 rule=func_sig target=1 lo=2 hi=i64,i64 witness=i64
proof 15 rule=func_sig target=2 lo=3 hi=i64,i64,i64 witness=i64
proof 16 rule=func_sig target=3 lo=4 hi=i64,i64,i64,i64 witness=i64
proof 17 rule=func_sig target=4 lo=3 hi=i64,i64,i64 witness=i64
proof 18 rule=func_sig target=5 lo=3 hi=i64,i64,i64 witness=i64
proof 19 rule=func_sig target=6 lo=0 hi=0 witness=i64
proof 20 rule=func_sig target=7 lo=2 hi=i64,i64 witness=i64
proof 21 rule=func_sig target=8 lo=0 hi=0 witness=i64
proof 22 rule=func_sig target=9 lo=0 hi=0 witness=i64
proof 23 rule=func_sig target=10 lo=0 hi=0 witness=i64
proof 24 rule=func_sig target=11 lo=3 hi=i64,i64,i64 witness=i64
proof 25 rule=func_sig target=12 lo=0 hi=0 witness=i64
proof 26 rule=func_sig target=13 lo=4 hi=i64,i64,i64,i64 witness=i64
proof 27 rule=func_sig target=14 lo=3 hi=i64,i64,i64 witness=i64
proof 28 rule=func_sig target=15 lo=0 hi=0 witness=i64
proof 29 rule=func_sig target=16 lo=0 hi=0 witness=i64
proof 30 rule=func_sig target=17 lo=0 hi=0 witness=i64
proof 31 rule=func_sig target=18 lo=0 hi=0 witness=i64
proof 32 rule=func_sig target=19 lo=3 hi=i64,i64,i64 witness=i64
proof 33 rule=func_sig target=20 lo=3 hi=i64,i64,i64 witness=i64
proof 34 rule=func_sig target=21 lo=1 hi=i64 witness=i64
proof 35 rule=func_sig target=22 lo=2 hi=i64,i64 witness=i64
proof 36 rule=func_sig target=23 lo=0 hi=0 witness=i64
proof 37 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 38 rule=func_region_effect func=0 slot=1 pre=owned post=owned
proof 39 rule=func_region_effect func=0 slot=2 pre=owned post=owned
proof 40 rule=func_region_effect func=0 slot=3 pre=owned post=owned
proof 41 rule=func_region_effect func=0 slot=4 pre=owned post=owned
proof 42 rule=func_region_effect func=1 slot=none pre=owned post=owned
proof 43 rule=func_region_effect func=2 slot=0 pre=owned post=owned
proof 44 rule=func_region_effect func=2 slot=3 pre=owned post=owned
proof 45 rule=func_region_effect func=2 slot=4 pre=owned post=owned
proof 46 rule=func_region_effect func=3 slot=0 pre=owned post=owned
proof 47 rule=func_region_effect func=3 slot=3 pre=owned post=owned
proof 48 rule=func_region_effect func=3 slot=4 pre=owned post=owned
proof 49 rule=func_region_effect func=4 slot=0 pre=owned post=owned
proof 50 rule=func_region_effect func=4 slot=2 pre=owned post=owned
proof 51 rule=func_region_effect func=4 slot=4 pre=owned post=owned
proof 52 rule=func_region_effect func=5 slot=0 pre=owned post=owned
proof 53 rule=func_region_effect func=5 slot=3 pre=owned post=owned
proof 54 rule=func_region_effect func=5 slot=4 pre=owned post=owned
proof 55 rule=func_region_effect func=6 slot=4 pre=owned post=owned
proof 56 rule=func_region_effect func=7 slot=1 pre=owned post=owned
proof 57 rule=func_region_effect func=7 slot=2 pre=owned post=owned
proof 58 rule=func_region_effect func=7 slot=4 pre=owned post=owned
proof 59 rule=func_region_effect func=8 slot=4 pre=owned post=owned
proof 60 rule=func_region_effect func=9 slot=4 pre=owned post=owned
proof 61 rule=func_region_effect func=10 slot=4 pre=owned post=owned
proof 62 rule=func_region_effect func=11 slot=1 pre=owned post=owned
proof 63 rule=func_region_effect func=11 slot=3 pre=owned post=owned
proof 64 rule=func_region_effect func=11 slot=4 pre=owned post=owned
proof 65 rule=func_region_effect func=12 slot=5 pre=owned post=owned
proof 66 rule=func_region_effect func=12 slot=6 pre=owned post=owned
proof 67 rule=func_region_effect func=12 slot=7 pre=owned post=owned
proof 68 rule=func_region_effect func=12 slot=8 pre=owned post=owned
proof 69 rule=func_region_effect func=13 slot=6 pre=owned post=owned
proof 70 rule=func_region_effect func=13 slot=7 pre=owned post=owned
proof 71 rule=func_region_effect func=14 slot=5 pre=owned post=owned
proof 72 rule=func_region_effect func=14 slot=7 pre=owned post=owned
proof 73 rule=func_region_effect func=14 slot=8 pre=owned post=owned
proof 74 rule=func_region_effect func=15 slot=8 pre=owned post=owned
proof 75 rule=func_region_effect func=16 slot=8 pre=owned post=owned
proof 76 rule=func_region_effect func=17 slot=8 pre=owned post=owned
proof 77 rule=func_region_effect func=18 slot=8 pre=owned post=owned
proof 78 rule=func_region_effect func=19 slot=3 pre=owned post=owned
proof 79 rule=func_region_effect func=20 slot=1 pre=owned post=owned
proof 80 rule=func_region_effect func=20 slot=2 pre=owned post=owned
proof 81 rule=func_region_effect func=20 slot=4 pre=owned post=owned
proof 82 rule=func_region_effect func=21 slot=9 pre=owned post=owned
proof 83 rule=func_region_effect func=22 slot=5 pre=owned post=owned
proof 84 rule=func_region_effect func=22 slot=7 pre=owned post=owned
proof 85 rule=func_region_effect func=22 slot=8 pre=owned post=owned
proof 86 rule=func_region_effect func=23 slot=0 pre=owned post=owned
proof 87 rule=func_region_effect func=23 slot=1 pre=owned post=owned
proof 88 rule=func_region_effect func=23 slot=2 pre=owned post=owned
proof 89 rule=func_region_effect func=23 slot=3 pre=owned post=owned
proof 90 rule=func_region_effect func=23 slot=4 pre=owned post=owned
proof 91 rule=func_region_effect func=23 slot=5 pre=owned post=owned
proof 92 rule=func_region_effect func=23 slot=6 pre=owned post=owned
proof 93 rule=func_region_effect func=23 slot=7 pre=owned post=owned
proof 94 rule=func_region_effect func=23 slot=8 pre=owned post=owned
proof 95 rule=func_region_effect func=23 slot=9 pre=owned post=owned
proof 96 rule=func_region_effect func=13 slot=8 pre=owned post=owned

# func 19: copy_to_scratch(seg_off, len, dst_off) -> span(dst_off, len)
node $fn_19 = Func i64x1 a=19 b=0
node $c_so = LocalGet i64x1 a=0 b=0
node $c_ln = LocalGet i64x1 a=1 b=0
node $c_do = LocalGet i64x1 a=2 b=0
node $c_z = ConstI64 i64x1 const_i64=0
node $c_1 = ConstI64 i64x1 const_i64=1
node $c_si = LocalSet i64x1 a=3 b=$c_z
node $c_blk = Block i64x1 a=0 b=0
node $c_lp = Loop i64x1 proof=1 a=0 b=0
node $c_i = LocalGet i64x1 a=3 b=0
node $c_lt = CmpLt maskx1 a=$c_i b=$c_ln
node $c_dn = MaskNot maskx1 a=$c_lt b=0
node $c_br = BrIf i64x1 a=$c_dn b=1
node $c_si2 = Add i64x1 a=$c_so b=$c_i
node $c_b = ConstDataLoad u8x1 a=0 b=$c_si2
node $c_di = Add i64x1 a=$c_do b=$c_i
node $c_st = RegionStore u8x1 a=3 b=$c_di c=$c_b
node $c_in = Add i64x1 a=$c_i b=$c_1
node $c_su = LocalSet i64x1 a=3 b=$c_in
node $c_ct = Br i64x1 a=0 b=0
node $c_e1 = End i64x1 a=0 b=0
node $c_e2 = End i64x1 a=0 b=0
node $c_sp = Call i64x1 a=1 b=$c_do c=$c_ln
node $c_end = End i64x1 a=$c_sp b=1

# func 20: stream_resp_1byte(seg_off, len, is_head) -> final_rc (verifies 0 on every partial byte 1..len-1!)
node $fn_20 = Func i64x1 a=20 b=0
node $r_so = LocalGet i64x1 a=0 b=0
node $r_ln = LocalGet i64x1 a=1 b=0
node $r_hd = LocalGet i64x1 a=2 b=0
node $r_z = ConstI64 i64x1 const_i64=0
node $r_1 = ConstI64 i64x1 const_i64=1
node $r_rs = Call i64x1 a=6 b=none c=none
node $r_si = LocalSet i64x1 a=3 b=$r_z
node $r_src = LocalSet i64x1 a=4 b=$r_z
node $r_blk = Block i64x1 a=0 b=0
node $r_lp = Loop i64x1 proof=1 a=0 b=0
node $r_i = LocalGet i64x1 a=3 b=0
node $r_lt = CmpLt maskx1 a=$r_i b=$r_ln
node $r_dn = MaskNot maskx1 a=$r_lt b=0
node $r_br = BrIf i64x1 a=$r_dn b=1
node $r_idx = Add i64x1 a=$r_so b=$r_i
node $r_b = ConstDataLoad u8x1 a=0 b=$r_idx
node $r_st = RegionStore u8x1 a=1 b=$r_i c=$r_b
node $r_cur = Add i64x1 a=$r_i b=$r_1
node $r_rc = Call i64x1 a=7 b=$r_cur c=$r_hd
node $r_sret = LocalSet i64x1 a=4 b=$r_rc
# If error (< 0), return immediately
node $r_err = CmpLt maskx1 a=$r_rc b=$r_z
node $r_ife = If i64x1 a=$r_err b=0
node $r_rete = Return i64x1 a=$r_rc b=0
node $r_ee = End i64x1 a=0 b=0
# If before final byte and returned > 0 prematurely -> return -999
node $r_pre = CmpLt maskx1 a=$r_cur b=$r_ln
node $r_gt0 = CmpGt maskx1 a=$r_rc b=$r_z
node $r_prem = MaskAnd maskx1 a=$r_pre b=$r_gt0
node $r_ifp = If i64x1 a=$r_prem b=0
node $r_m999 = ConstI64 i64x1 const_i64=-999
node $r_retp = Return i64x1 a=$r_m999 b=0
node $r_ep = End i64x1 a=0 b=0
node $r_si2 = LocalSet i64x1 a=3 b=$r_cur
node $r_ct = Br i64x1 a=0 b=0
node $r_e1 = End i64x1 a=0 b=0
node $r_e2 = End i64x1 a=0 b=0
node $r_fin = LocalGet i64x1 a=4 b=0
node $r_end = End i64x1 a=$r_fin b=1

# func 21: push_i64(val) -> new_out_len into std.io.out (slot 9)
node $fn_21 = Func i64x1 a=21 b=0
node $p_val = LocalGet i64x1 a=0 b=0
node $p_old = RegionLen i64x1 a=9 b=0
node $p_c8 = ConstI64 i64x1 const_i64=8
node $p_new = RegionGrow i64x1 a=9 b=$p_c8
node $p_z = ConstI64 i64x1 const_i64=0
node $p_1 = ConstI64 i64x1 const_i64=1
node $p_255 = ConstI64 i64x1 const_i64=255
node $p_li = LocalSet i64x1 a=1 b=$p_z
node $p_blk = Block i64x1 a=0 b=0
node $p_lp = Loop i64x1 proof=1 a=0 b=0
node $p_i = LocalGet i64x1 a=1 b=0
node $p_lt = CmpLt maskx1 a=$p_i b=$p_c8
node $p_dn = MaskNot maskx1 a=$p_lt b=0
node $p_br = BrIf i64x1 a=$p_dn b=1
node $p_sh = Mul i64x1 a=$p_i b=$p_c8
node $p_sr = ShrU i64x1 a=$p_val b=$p_sh
node $p_bt = BitAnd i64x1 a=$p_sr b=$p_255
node $p_u8 = Cast u8x1 a=$p_bt b=0
node $p_dst = Add i64x1 a=$p_old b=$p_i
node $p_st = RegionStore u8x1 a=9 b=$p_dst c=$p_u8
node $p_i2 = Add i64x1 a=$p_i b=$p_1
node $p_si = LocalSet i64x1 a=1 b=$p_i2
node $p_ct = Br i64x1 a=0 b=0
node $p_e1 = End i64x1 a=0 b=0
node $p_e2 = End i64x1 a=0 b=0
node $p_end = End i64x1 a=$p_new b=1

# func 22: decode_bad_ws(seg_off, len) -> decode_frame(0, len, 1)
node $fn_22 = Func i64x1 a=22 b=0
node $w_so = LocalGet i64x1 a=0 b=0
node $w_ln = LocalGet i64x1 a=1 b=0
node $w_z = ConstI64 i64x1 const_i64=0
node $w_1 = ConstI64 i64x1 const_i64=1
node $w_si = LocalSet i64x1 a=2 b=$w_z
node $w_blk = Block i64x1 a=0 b=0
node $w_lp = Loop i64x1 proof=1 a=0 b=0
node $w_i = LocalGet i64x1 a=2 b=0
node $w_lt = CmpLt maskx1 a=$w_i b=$w_ln
node $w_dn = MaskNot maskx1 a=$w_lt b=0
node $w_br = BrIf i64x1 a=$w_dn b=1
node $w_idx = Add i64x1 a=$w_so b=$w_i
node $w_b = ConstDataLoad u8x1 a=0 b=$w_idx
node $w_st = RegionStore u8x1 a=5 b=$w_i c=$w_b
node $w_in = Add i64x1 a=$w_i b=$w_1
node $w_si2 = LocalSet i64x1 a=2 b=$w_in
node $w_ct = Br i64x1 a=0 b=0
node $w_e1 = End i64x1 a=0 b=0
node $w_e2 = End i64x1 a=0 b=0
node $w_ca = CallArg i64x1 a=$w_1 b=none
node $w_rc = Call i64x1 a=14 b=$w_z c=$w_ln
node $w_end = End i64x1 a=$w_rc b=1

node $fn_23 = Func i64x1 a=23 b=0
node $z = ConstI64 i64x1 const_i64=0
node $c1 = ConstI64 i64x1 const_i64=1
node $c2 = ConstI64 i64x1 const_i64=2
node $hi = Call i64x1 a=0 b=none c=none
node $wi = Call i64x1 a=12 b=none c=none

# 1. Request builder POST + header + body + keep_alive=1
node $po = ConstI64 i64x1 const_i64={s_path_o}
node $pl = ConstI64 i64x1 const_i64={s_path_l}
node $ca_p = CallArg i64x1 a=$z b=none
node $psp = Call i64x1 a=19 b=$po c=$pl
node $ho = ConstI64 i64x1 const_i64={s_host_o}
node $hl = ConstI64 i64x1 const_i64={s_host_l}
node $c64 = ConstI64 i64x1 const_i64=64
node $ca_h = CallArg i64x1 a=$c64 b=none
node $hsp = Call i64x1 a=19 b=$ho c=$hl
node $ca_rb = CallArg i64x1 a=$hsp b=none
node $rb_rc = Call i64x1 a=2 b=$c2 c=$psp
node $no = ConstI64 i64x1 const_i64={s_hdrn_o}
node $nl = ConstI64 i64x1 const_i64={s_hdrn_l}
node $c128 = ConstI64 i64x1 const_i64=128
node $ca_hn = CallArg i64x1 a=$c128 b=none
node $hnsp = Call i64x1 a=19 b=$no c=$nl
node $vo = ConstI64 i64x1 const_i64={s_hdrv_o}
node $vl = ConstI64 i64x1 const_i64={s_hdrv_l}
node $c192 = ConstI64 i64x1 const_i64=192
node $ca_hv = CallArg i64x1 a=$c192 b=none
node $hvsp = Call i64x1 a=19 b=$vo c=$vl
node $ca_ah = CallArg i64x1 a=$c192 b=$vl
node $ah_rc = Call i64x1 a=3 b=$c128 c=$nl
# Copy body into httpc.body[0..s_body_l)
node $bo = ConstI64 i64x1 const_i64={s_body_o}
node $bl = ConstI64 i64x1 const_i64={s_body_l}
node $bi0 = LocalSet i64x1 a=0 b=$z
node $bblk = Block i64x1 a=0 b=0
node $blp = Loop i64x1 proof=1 a=0 b=0
node $bi = LocalGet i64x1 a=0 b=0
node $blt = CmpLt maskx1 a=$bi b=$bl
node $bdn = MaskNot maskx1 a=$blt b=0
node $bbr = BrIf i64x1 a=$bdn b=1
node $bsi = Add i64x1 a=$bo b=$bi
node $bb = ConstDataLoad u8x1 a=0 b=$bsi
node $bst = RegionStore u8x1 a=2 b=$bi c=$bb
node $bi2 = Add i64x1 a=$bi b=$c1
node $bsi2 = LocalSet i64x1 a=0 b=$bi2
node $bct = Br i64x1 a=0 b=0
node $be1 = End i64x1 a=0 b=0
node $be2 = End i64x1 a=0 b=0
node $ca_rf = CallArg i64x1 a=$c1 b=none
node $req_len = Call i64x1 a=4 b=$z c=$bl
node $o0 = Call i64x1 a=21 b=$req_len c=none

# 2. Request injection rejections (CRLF in path, space in header name, CRLF in header val)
node $bpo = ConstI64 i64x1 const_i64={s_badpath_o}
node $bpl = ConstI64 i64x1 const_i64={s_badpath_l}
node $c256 = ConstI64 i64x1 const_i64=256
node $ca_bp = CallArg i64x1 a=$c256 b=none
node $bpsp = Call i64x1 a=19 b=$bpo c=$bpl
node $ca_brb = CallArg i64x1 a=$hsp b=none
node $inj1 = Call i64x1 a=2 b=$c1 c=$bpsp
node $o1 = Call i64x1 a=21 b=$inj1 c=none
# Valid req_begin then bad header name & bad header val
node $ca_vrb = CallArg i64x1 a=$hsp b=none
node $vrb = Call i64x1 a=2 b=$c1 c=$psp
node $bhno = ConstI64 i64x1 const_i64={s_badhdrn_o}
node $bhnl = ConstI64 i64x1 const_i64={s_badhdrn_l}
node $c320 = ConstI64 i64x1 const_i64=320
node $ca_bhn = CallArg i64x1 a=$c320 b=none
node $bhnsp = Call i64x1 a=19 b=$bhno c=$bhnl
node $ca_inj2 = CallArg i64x1 a=$c192 b=$vl
node $inj2 = Call i64x1 a=3 b=$c320 c=$bhnl
node $o2 = Call i64x1 a=21 b=$inj2 c=none
node $bhvo = ConstI64 i64x1 const_i64={s_badhdrv_o}
node $bhvl = ConstI64 i64x1 const_i64={s_badhdrv_l}
node $c384 = ConstI64 i64x1 const_i64=384
node $ca_bhv = CallArg i64x1 a=$c384 b=none
node $bhvsp = Call i64x1 a=19 b=$bhvo c=$bhvl
node $ca_inj3 = CallArg i64x1 a=$c384 b=$bhvl
node $inj3 = Call i64x1 a=3 b=$c128 c=$nl
node $o3 = Call i64x1 a=21 b=$inj3 c=none

# 3. req_ws_upgrade
node $wpo = ConstI64 i64x1 const_i64={s_wspath_o}
node $wpl = ConstI64 i64x1 const_i64={s_wspath_l}
node $c448 = ConstI64 i64x1 const_i64=448
node $ca_wp = CallArg i64x1 a=$c448 b=none
node $wpsp = Call i64x1 a=19 b=$wpo c=$wpl
node $wko = ConstI64 i64x1 const_i64={s_wskey_o}
node $wkl = ConstI64 i64x1 const_i64={s_wskey_l}
node $c512 = ConstI64 i64x1 const_i64=512
node $ca_wk = CallArg i64x1 a=$c512 b=none
node $wksp = Call i64x1 a=19 b=$wko c=$wkl
node $ca_wsu = CallArg i64x1 a=$wksp b=none
node $wsu_len = Call i64x1 a=5 b=$wpsp c=$hsp
node $o4 = Call i64x1 a=21 b=$wsu_len c=none

# 4. Stream 101 Switching Protocols 1 byte at a time + case-insensitive Sec-WebSocket-Accept lookup
node $r101o = ConstI64 i64x1 const_i64={r_101_o}
node $r101l = ConstI64 i64x1 const_i64={r_101_l}
node $ca_101 = CallArg i64x1 a=$z b=none
node $rc101 = Call i64x1 a=20 b=$r101o c=$r101l
node $st101 = Call i64x1 a=8 b=none c=none
node $bl101 = Call i64x1 a=9 b=none c=none
node $o5 = Call i64x1 a=21 b=$rc101 c=none
node $o6 = Call i64x1 a=21 b=$st101 c=none
node $o7 = Call i64x1 a=21 b=$bl101 c=none
node $hao = ConstI64 i64x1 const_i64={h_accept_o}
node $hal = ConstI64 i64x1 const_i64={h_accept_l}
node $c600 = ConstI64 i64x1 const_i64=600
node $c700 = ConstI64 i64x1 const_i64=700
node $ca_ha = CallArg i64x1 a=$c600 b=none
node $hasp = Call i64x1 a=19 b=$hao c=$hal
node $ca_fh = CallArg i64x1 a=$c700 b=none
node $fh_len = Call i64x1 a=11 b=$c600 c=$hal
node $o8 = Call i64x1 a=21 b=$fh_len c=none

# 5. Stream 204, 304, HEAD, 200 Content-Length (Connection: close), 503, and 200 chunked (1 byte at a time!)
node $r204o = ConstI64 i64x1 const_i64={r_204_o}
node $r204l = ConstI64 i64x1 const_i64={r_204_l}
node $ca_204 = CallArg i64x1 a=$z b=none
node $rc204 = Call i64x1 a=20 b=$r204o c=$r204l
node $st204 = Call i64x1 a=8 b=none c=none
node $o9 = Call i64x1 a=21 b=$st204 c=none

node $r304o = ConstI64 i64x1 const_i64={r_304_o}
node $r304l = ConstI64 i64x1 const_i64={r_304_l}
node $ca_304 = CallArg i64x1 a=$z b=none
node $rc304 = Call i64x1 a=20 b=$r304o c=$r304l
node $st304 = Call i64x1 a=8 b=none c=none
node $o10 = Call i64x1 a=21 b=$st304 c=none

node $rhdo = ConstI64 i64x1 const_i64={r_head_o}
node $rhdl = ConstI64 i64x1 const_i64={r_head_l}
node $ca_hd = CallArg i64x1 a=$c1 b=none
node $rchd = Call i64x1 a=20 b=$rhdo c=$rhdl
node $blhd = Call i64x1 a=9 b=none c=none
node $o11 = Call i64x1 a=21 b=$blhd c=none

node $rclo = ConstI64 i64x1 const_i64={r_cl_o}
node $rcll = ConstI64 i64x1 const_i64={r_cl_l}
node $ca_cl = CallArg i64x1 a=$z b=none
node $rccl = Call i64x1 a=20 b=$rclo c=$rcll
node $blcl = Call i64x1 a=9 b=none c=none
node $kacl = Call i64x1 a=10 b=none c=none
node $o12 = Call i64x1 a=21 b=$blcl c=none
node $o13 = Call i64x1 a=21 b=$kacl c=none

node $r503o = ConstI64 i64x1 const_i64={r_503_o}
node $r503l = ConstI64 i64x1 const_i64={r_503_l}
node $ca_503 = CallArg i64x1 a=$z b=none
node $rc503 = Call i64x1 a=20 b=$r503o c=$r503l
node $st503 = Call i64x1 a=8 b=none c=none
node $o14 = Call i64x1 a=21 b=$st503 c=none

node $rchko = ConstI64 i64x1 const_i64={r_chk_o}
node $rchkl = ConstI64 i64x1 const_i64={r_chk_l}
node $ca_chk = CallArg i64x1 a=$z b=none
node $rcchk = Call i64x1 a=20 b=$rchko c=$rchkl
node $blchk = Call i64x1 a=9 b=none c=none
node $kachk = Call i64x1 a=10 b=none c=none
node $o15 = Call i64x1 a=21 b=$rcchk c=none
node $o16 = Call i64x1 a=21 b=$blchk c=none
node $o17 = Call i64x1 a=21 b=$kachk c=none
# Checksum of chunked decoded body "Hello World"
node $cs0 = LocalSet i64x1 a=0 b=$z
node $cs1 = LocalSet i64x1 a=1 b=$z
node $cblk = Block i64x1 a=0 b=0
node $clp = Loop i64x1 proof=1 a=0 b=0
node $ci = LocalGet i64x1 a=0 b=0
node $clt = CmpLt maskx1 a=$ci b=$blchk
node $cdn = MaskNot maskx1 a=$clt b=0
node $cbr = BrIf i64x1 a=$cdn b=1
node $cb = RegionLoad u8x1 a=2 b=$ci
node $cbi = Cast i64x1 a=$cb b=0
node $csa = LocalGet i64x1 a=1 b=0
node $csn = Add i64x1 a=$csa b=$cbi
node $css = LocalSet i64x1 a=1 b=$csn
node $ci2 = Add i64x1 a=$ci b=$c1
node $csi = LocalSet i64x1 a=0 b=$ci2
node $cct = Br i64x1 a=0 b=0
node $ce1 = End i64x1 a=0 b=0
node $ce2 = End i64x1 a=0 b=0
node $chk_sum = LocalGet i64x1 a=1 b=0
node $o18 = Call i64x1 a=21 b=$chk_sum c=none

# 6. Smuggling rejections (all 4 must return < 0)
node $sm1o = ConstI64 i64x1 const_i64={sm1_o}
node $sm1l = ConstI64 i64x1 const_i64={sm1_l}
node $ca_sm1 = CallArg i64x1 a=$z b=none
node $rcsm1 = Call i64x1 a=20 b=$sm1o c=$sm1l
node $o19 = Call i64x1 a=21 b=$rcsm1 c=none
node $sm2o = ConstI64 i64x1 const_i64={sm2_o}
node $sm2l = ConstI64 i64x1 const_i64={sm2_l}
node $ca_sm2 = CallArg i64x1 a=$z b=none
node $rcsm2 = Call i64x1 a=20 b=$sm2o c=$sm2l
node $o20 = Call i64x1 a=21 b=$rcsm2 c=none
node $sm3o = ConstI64 i64x1 const_i64={sm3_o}
node $sm3l = ConstI64 i64x1 const_i64={sm3_l}
node $ca_sm3 = CallArg i64x1 a=$z b=none
node $rcsm3 = Call i64x1 a=20 b=$sm3o c=$sm3l
node $o21 = Call i64x1 a=21 b=$rcsm3 c=none
node $sm4o = ConstI64 i64x1 const_i64={sm4_o}
node $sm4l = ConstI64 i64x1 const_i64={sm4_l}
node $ca_sm4 = CallArg i64x1 a=$z b=none
node $rcsm4 = Call i64x1 a=20 b=$sm4o c=$sm4l
node $o22 = Call i64x1 a=21 b=$rcsm4 c=none

# 7. WebSocket 7-bit masked TEXT + partial-frame NEED_MORE + decode
node $wspo = ConstI64 i64x1 const_i64={wsp_o}
node $wspl = ConstI64 i64x1 const_i64={wsp_l}
node $wi0 = LocalSet i64x1 a=0 b=$z
node $wblk1 = Block i64x1 a=0 b=0
node $wlp1 = Loop i64x1 proof=1 a=0 b=0
node $wi1 = LocalGet i64x1 a=0 b=0
node $wlt1 = CmpLt maskx1 a=$wi1 b=$wspl
node $wdn1 = MaskNot maskx1 a=$wlt1 b=0
node $wbr1 = BrIf i64x1 a=$wdn1 b=1
node $wsi1 = Add i64x1 a=$wspo b=$wi1
node $wb1 = ConstDataLoad u8x1 a=0 b=$wsi1
node $wst1 = RegionStore u8x1 a=7 b=$wi1 c=$wb1
node $wi1n = Add i64x1 a=$wi1 b=$c1
node $wsi1u = LocalSet i64x1 a=0 b=$wi1n
node $wct1 = Br i64x1 a=0 b=0
node $we11 = End i64x1 a=0 b=0
node $we12 = End i64x1 a=0 b=0
node $ws_flags_t = ConstI64 i64x1 const_i64=0x181
node $ws_mkey = ConstI64 i64x1 const_i64=0x37FA213D
node $ca_we1 = CallArg i64x1 a=$wspl b=$ws_mkey
node $we1_len = Call i64x1 a=13 b=$ws_flags_t c=$z
# Copy ws.tx -> ws.rx
node $wi20 = LocalSet i64x1 a=0 b=$z
node $wblk2 = Block i64x1 a=0 b=0
node $wlp2 = Loop i64x1 proof=1 a=0 b=0
node $wi2 = LocalGet i64x1 a=0 b=0
node $wlt2 = CmpLt maskx1 a=$wi2 b=$we1_len
node $wdn2 = MaskNot maskx1 a=$wlt2 b=0
node $wbr2 = BrIf i64x1 a=$wdn2 b=1
node $wb2 = RegionLoad u8x1 a=6 b=$wi2
node $wst2 = RegionStore u8x1 a=5 b=$wi2 c=$wb2
node $wi2n = Add i64x1 a=$wi2 b=$c1
node $wsi2u = LocalSet i64x1 a=0 b=$wi2n
node $wct2 = Br i64x1 a=0 b=0
node $we21 = End i64x1 a=0 b=0
node $we22 = End i64x1 a=0 b=0
# Partial frame (we1_len - 1) must return 0 (NEED_MORE)
node $we1_m1 = Sub i64x1 a=$we1_len b=$c1
node $ca_wdp = CallArg i64x1 a=$z b=none
node $wdp_rc = Call i64x1 a=14 b=$z c=$we1_m1
node $o23 = Call i64x1 a=21 b=$wdp_rc c=none
# Full frame decode
node $ca_wdf = CallArg i64x1 a=$z b=none
node $wdf_rc = Call i64x1 a=14 b=$z c=$we1_len
node $wd_fin = Call i64x1 a=15 b=none c=none
node $wd_op = Call i64x1 a=16 b=none c=none
node $wd_pl = Call i64x1 a=17 b=none c=none
node $o24 = Call i64x1 a=21 b=$wdf_rc c=none
node $o25 = Call i64x1 a=21 b=$wd_fin c=none
node $o26 = Call i64x1 a=21 b=$wd_op c=none
node $o27 = Call i64x1 a=21 b=$wd_pl c=none

# 8. WebSocket 16-bit (300 B, unmasked BIN) & 64-bit (70000 B, masked BIN) round-trips
node $c300 = ConstI64 i64x1 const_i64=300
node $rn300 = RegionNew u8x1 a=7 b=$c300
node $ws_f16 = ConstI64 i64x1 const_i64=0x82
node $ca_we16 = CallArg i64x1 a=$c300 b=$z
node $we16_len = Call i64x1 a=13 b=$ws_f16 c=$z
node $o28 = Call i64x1 a=21 b=$we16_len c=none

node $c70k = ConstI64 i64x1 const_i64=70000
node $rn70k = RegionNew u8x1 a=7 b=$c70k
node $c251 = ConstI64 i64x1 const_i64=251
node $f7i0 = LocalSet i64x1 a=0 b=$z
node $f7blk = Block i64x1 a=0 b=0
node $f7lp = Loop i64x1 proof=1 a=0 b=0
node $f7i = LocalGet i64x1 a=0 b=0
node $f7lt = CmpLt maskx1 a=$f7i b=$c70k
node $f7dn = MaskNot maskx1 a=$f7lt b=0
node $f7br = BrIf i64x1 a=$f7dn b=1
node $f7r = Rem i64x1 a=$f7i b=$c251
node $f7u = Cast u8x1 a=$f7r b=0
node $f7st = RegionStore u8x1 a=7 b=$f7i c=$f7u
node $f7n = Add i64x1 a=$f7i b=$c1
node $f7si = LocalSet i64x1 a=0 b=$f7n
node $f7ct = Br i64x1 a=0 b=0
node $f7e1 = End i64x1 a=0 b=0
node $f7e2 = End i64x1 a=0 b=0
node $ws_f64 = ConstI64 i64x1 const_i64=0x182
node $ca_we64 = CallArg i64x1 a=$c70k b=$ws_mkey
node $we64_len = Call i64x1 a=13 b=$ws_f64 c=$z
node $o29 = Call i64x1 a=21 b=$we64_len c=none
# Copy ws.tx -> ws.rx and decode 64-bit masked frame
node $rn70rx = RegionNew u8x1 a=5 b=$we64_len
node $c7i0 = LocalSet i64x1 a=0 b=$z
node $c7blk = Block i64x1 a=0 b=0
node $c7lp = Loop i64x1 proof=1 a=0 b=0
node $c7i = LocalGet i64x1 a=0 b=0
node $c7lt = CmpLt maskx1 a=$c7i b=$we64_len
node $c7dn = MaskNot maskx1 a=$c7lt b=0
node $c7br = BrIf i64x1 a=$c7dn b=1
node $c7b = RegionLoad u8x1 a=6 b=$c7i
node $c7st = RegionStore u8x1 a=5 b=$c7i c=$c7b
node $c7n = Add i64x1 a=$c7i b=$c1
node $c7si = LocalSet i64x1 a=0 b=$c7n
node $c7ct = Br i64x1 a=0 b=0
node $c7e1 = End i64x1 a=0 b=0
node $c7e2 = End i64x1 a=0 b=0
node $ca_wd64 = CallArg i64x1 a=$z b=none
node $wd64_rc = Call i64x1 a=14 b=$z c=$we64_len
node $o30 = Call i64x1 a=21 b=$wd64_rc c=none
# Verify decoded 70000-byte payload sum
node $s7i0 = LocalSet i64x1 a=0 b=$z
node $s7a0 = LocalSet i64x1 a=1 b=$z
node $s7blk = Block i64x1 a=0 b=0
node $s7lp = Loop i64x1 proof=1 a=0 b=0
node $s7i = LocalGet i64x1 a=0 b=0
node $s7lt = CmpLt maskx1 a=$s7i b=$c70k
node $s7dn = MaskNot maskx1 a=$s7lt b=0
node $s7br = BrIf i64x1 a=$s7dn b=1
node $s7b = RegionLoad u8x1 a=7 b=$s7i
node $s7bi = Cast i64x1 a=$s7b b=0
node $s7ac = LocalGet i64x1 a=1 b=0
node $s7an = Add i64x1 a=$s7ac b=$s7bi
node $s7as = LocalSet i64x1 a=1 b=$s7an
node $s7n = Add i64x1 a=$s7i b=$c1
node $s7si = LocalSet i64x1 a=0 b=$s7n
node $s7ct = Br i64x1 a=0 b=0
node $s7e1 = End i64x1 a=0 b=0
node $s7e2 = End i64x1 a=0 b=0
node $s7sum = LocalGet i64x1 a=1 b=0
node $o31 = Call i64x1 a=21 b=$s7sum c=none

# 9. Close frame (code 1000 + "bye") round-trip
node $wsco = ConstI64 i64x1 const_i64={wsc_o}
node $wscl = ConstI64 i64x1 const_i64={wsc_l}
node $ci0c = LocalSet i64x1 a=0 b=$z
node $cblkc = Block i64x1 a=0 b=0
node $clpc = Loop i64x1 proof=1 a=0 b=0
node $cic = LocalGet i64x1 a=0 b=0
node $cltc = CmpLt maskx1 a=$cic b=$wscl
node $cdnc = MaskNot maskx1 a=$cltc b=0
node $cbrc = BrIf i64x1 a=$cdnc b=1
node $csic = Add i64x1 a=$wsco b=$cic
node $cbc = ConstDataLoad u8x1 a=0 b=$csic
node $cstc = RegionStore u8x1 a=7 b=$cic c=$cbc
node $ci2c = Add i64x1 a=$cic b=$c1
node $csic2 = LocalSet i64x1 a=0 b=$ci2c
node $cctc = Br i64x1 a=0 b=0
node $ce1c = End i64x1 a=0 b=0
node $ce2c = End i64x1 a=0 b=0
node $ws_fcls = ConstI64 i64x1 const_i64=0x88
node $ca_wec = CallArg i64x1 a=$wscl b=$z
node $wec_len = Call i64x1 a=13 b=$ws_fcls c=$z
node $c2i0 = LocalSet i64x1 a=0 b=$z
node $c2blk = Block i64x1 a=0 b=0
node $c2lp = Loop i64x1 proof=1 a=0 b=0
node $c2i = LocalGet i64x1 a=0 b=0
node $c2lt = CmpLt maskx1 a=$c2i b=$wec_len
node $c2dn = MaskNot maskx1 a=$c2lt b=0
node $c2br = BrIf i64x1 a=$c2dn b=1
node $c2b = RegionLoad u8x1 a=6 b=$c2i
node $c2st = RegionStore u8x1 a=5 b=$c2i c=$c2b
node $c2n = Add i64x1 a=$c2i b=$c1
node $c2si = LocalSet i64x1 a=0 b=$c2n
node $c2ct = Br i64x1 a=0 b=0
node $c2e1 = End i64x1 a=0 b=0
node $c2e2 = End i64x1 a=0 b=0
node $ca_wdc = CallArg i64x1 a=$c1 b=none
node $wdc_rc = Call i64x1 a=14 b=$z c=$wec_len
node $wdc_cc = Call i64x1 a=18 b=none c=none
node $o32 = Call i64x1 a=21 b=$wdc_cc c=none

# 10. All 11 adversarial WebSocket frames rejected (< 0)
node $ws_bc0 = LocalSet i64x1 a=0 b=$z
"#,
        pool.hex()
    );

    for (idx, (bo, bl)) in bad_ws_spans.iter().enumerate() {
        let _ = writeln!(
            rls,
            "node $wb_o{idx} = ConstI64 i64x1 const_i64={bo}\n\
             node $wb_l{idx} = ConstI64 i64x1 const_i64={bl}\n\
             node $wb_r{idx} = Call i64x1 a=22 b=$wb_o{idx} c=$wb_l{idx}\n\
             node $wb_lt{idx} = CmpLt maskx1 a=$wb_r{idx} b=$z\n\
             node $wb_if{idx} = If i64x1 a=$wb_lt{idx} b=0\n\
             node $wb_g{idx} = LocalGet i64x1 a=0 b=0\n\
             node $wb_a{idx} = Add i64x1 a=$wb_g{idx} b=$c1\n\
             node $wb_s{idx} = LocalSet i64x1 a=0 b=$wb_a{idx}\n\
             node $wb_e{idx} = End i64x1 a=0 b=0"
        );
    }
    rls.push_str(
        r#"node $ws_bc = LocalGet i64x1 a=0 b=0
node $o33 = Call i64x1 a=21 b=$ws_bc c=none
node $end_main = End i64x1 a=$z b=1
output $fn_23
"#,
    );

    let driver = assemble_rls(&rls).map_err(|e| format!("assemble httpc+ws driver: {e}"))?;
    let linked = link_modules(
        &[httpc_mod.clone(), ws_mod.clone(), driver],
        &LinkOptions {
            entry_export: Some("test::main".to_owned()),
            capability_mask: Some(CAP_NONE),
        },
    )
    .map_err(|e| format!("link httpc+ws harness: {e:?}"))?
    .program;

    let summary = verify_program(&linked).map_err(|d| format!("verify linked httpc+ws: {d:?}"))?;
    assert!(
        summary.static_cost.is_some(),
        "CAP_NONE linked http_client + ws_frame MUST have finite StaticCostSummary"
    );

    let out = run_tier0_and_aot_parity(&linked, &[], "httpc_ws")?;
    let vals = decode_i64_le_vec(&out)?;
    let v = |i: usize| -> Result<i64, String> {
        vals.get(i)
            .copied()
            .ok_or_else(|| format!("missing httpc_ws result {i}"))
    };

    let expected_post = "POST /api/v1/echo HTTP/1.1\r\nHost: api.example.com\r\nX-Token: abc123\r\nContent-Length: 8\r\nConnection: keep-alive\r\n\r\n{\"ok\":1}";
    let expected_wsu = "GET /ws/live HTTP/1.1\r\nHost: api.example.com\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n";
    let expected_70k_sum: i64 = (0..70_000_i64).map(|i| i % 251).sum();
    let expected_hello_sum: i64 = b"Hello World".iter().map(|&b| i64::from(b)).sum();

    assert_eq!(
        v(0)?,
        i64::try_from(expected_post.len()).map_err(|e| e.to_string())?
    );
    assert!(v(1)? < 0, "CRLF in path must be rejected");
    assert!(v(2)? < 0, "space in header name must be rejected");
    assert!(v(3)? < 0, "CRLF in header value must be rejected");
    assert_eq!(
        v(4)?,
        i64::try_from(expected_wsu.len()).map_err(|e| e.to_string())?
    );
    assert_eq!(
        v(5)?,
        i64::try_from(resp_101.len()).map_err(|e| e.to_string())?
    );
    assert_eq!(v(6)?, 101);
    assert_eq!(v(7)?, 0);
    assert_eq!(v(8)?, 28, "Sec-WebSocket-Accept header length must be 28");
    assert_eq!(v(9)?, 204);
    assert_eq!(v(10)?, 304);
    assert_eq!(v(11)?, 0, "HEAD response must have 0 body length");
    assert_eq!(v(12)?, 11, "Content-Length body must be 11 bytes");
    assert_eq!(v(13)?, 0, "Connection: close must set keep_alive == 0");
    assert_eq!(v(14)?, 503);
    assert_eq!(
        v(15)?,
        i64::try_from(resp_chunked.len()).map_err(|e| e.to_string())?
    );
    assert_eq!(v(16)?, 11, "chunked decoded body length must be 11");
    assert_eq!(v(17)?, 1, "HTTP/1.1 default keep_alive must be 1");
    assert_eq!(
        v(18)?,
        expected_hello_sum,
        "chunked decoded body checksum mismatch"
    );
    assert!(v(19)? < 0, "TE + CL smuggling must fail closed");
    assert!(v(20)? < 0, "conflicting duplicate CL must fail closed");
    assert!(v(21)? < 0, "bare LF must fail closed");
    assert!(v(22)? < 0, "chunk size overflow must fail closed");
    assert_eq!(v(23)?, 0, "partial WS frame must return 0 NEED_MORE");
    assert_eq!(
        v(24)?,
        14,
        "masked 8-byte WS frame wire len = 2 + 4 + 8 = 14"
    );
    assert_eq!(v(25)?, 1, "WS FIN must be 1");
    assert_eq!(v(26)?, 1, "WS opcode must be TEXT (1)");
    assert_eq!(v(27)?, 8, "WS payload len must be 8");
    assert_eq!(
        v(28)?,
        304,
        "unmasked 300-byte WS frame wire len = 4 + 300 = 304"
    );
    assert_eq!(
        v(29)?,
        70_014,
        "masked 70000-byte WS frame wire len = 10 + 4 + 70000 = 70014"
    );
    assert_eq!(
        v(30)?,
        70_014,
        "decoded 64-bit WS frame consumed bytes mismatch"
    );
    assert_eq!(
        v(31)?,
        expected_70k_sum,
        "unmasked 70000-byte WS payload checksum mismatch"
    );
    assert_eq!(v(32)?, 1000, "Close frame code must be 1000");
    assert_eq!(
        v(33)?,
        11,
        "all 11 adversarial RFC 6455 frames must be rejected (< 0)"
    );

    // -----------------------------------------------------------------------
    // Regression coverage: LoopBound / Trap 70 hardening & span overflow checks
    // -----------------------------------------------------------------------
    let bounds_driver_src = r#"
cap 0x0
export func test::main 9
import region httpc.tx 0
import region httpc.rx 1
import region httpc.body 2
import region httpc.scratch 3
import region httpc.meta 4
import region ws.rx 5
import region ws.tx 6
import region ws.payload 7
import region ws.meta 8
import func httpc::init 0
import func httpc::resp_reset 1
import func httpc::resp_parse 2
import func httpc::resp_status 3
import func httpc::resp_body_len 4
import func httpc::resp_find_header 5
import func ws::init 6
import func ws::decode_frame 7

proof 1 rule=loop_bound target=0 lo=0 hi=1000000 witness=0
proof 2 rule=loop_bound target=0 lo=0 hi=16 witness=0
proof 3 rule=region_decl target=0 lo=0 hi=68157440 witness=u8:plain
proof 4 rule=region_decl target=1 lo=0 hi=68157440 witness=u8:plain
proof 5 rule=region_decl target=2 lo=0 hi=67108864 witness=u8:plain
proof 6 rule=region_decl target=3 lo=0 hi=65536 witness=u8:plain
proof 7 rule=region_decl target=4 lo=0 hi=64 witness=i64:plain
proof 8 rule=region_decl target=5 lo=0 hi=67108880 witness=u8:plain
proof 9 rule=region_decl target=6 lo=0 hi=67108880 witness=u8:plain
proof 10 rule=region_decl target=7 lo=0 hi=67108864 witness=u8:plain
proof 11 rule=region_decl target=8 lo=0 hi=16 witness=i64:plain
proof 12 rule=region_decl target=9 lo=0 hi=4194304 witness=u8:input
proof 13 rule=region_decl target=10 lo=0 hi=128 witness=u8:output
proof 14 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 15 rule=func_sig target=1 lo=0 hi=0 witness=i64
proof 16 rule=func_sig target=2 lo=2 hi=i64,i64 witness=i64
proof 17 rule=func_sig target=3 lo=0 hi=0 witness=i64
proof 18 rule=func_sig target=4 lo=0 hi=0 witness=i64
proof 19 rule=func_sig target=5 lo=3 hi=i64,i64,i64 witness=i64
proof 20 rule=func_sig target=6 lo=0 hi=0 witness=i64
proof 21 rule=func_sig target=7 lo=3 hi=i64,i64,i64 witness=i64
proof 22 rule=func_sig target=8 lo=1 hi=i64 witness=i64
proof 23 rule=func_sig target=9 lo=0 hi=0 witness=i64
proof 24 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 25 rule=func_region_effect func=0 slot=1 pre=owned post=owned
proof 26 rule=func_region_effect func=0 slot=2 pre=owned post=owned
proof 27 rule=func_region_effect func=0 slot=3 pre=owned post=owned
proof 28 rule=func_region_effect func=0 slot=4 pre=owned post=owned
proof 29 rule=func_region_effect func=1 slot=4 pre=owned post=owned
proof 30 rule=func_region_effect func=2 slot=1 pre=owned post=owned
proof 31 rule=func_region_effect func=2 slot=2 pre=owned post=owned
proof 32 rule=func_region_effect func=2 slot=4 pre=owned post=owned
proof 33 rule=func_region_effect func=3 slot=4 pre=owned post=owned
proof 34 rule=func_region_effect func=4 slot=4 pre=owned post=owned
proof 35 rule=func_region_effect func=5 slot=1 pre=owned post=owned
proof 36 rule=func_region_effect func=5 slot=3 pre=owned post=owned
proof 37 rule=func_region_effect func=5 slot=4 pre=owned post=owned
proof 38 rule=func_region_effect func=6 slot=5 pre=owned post=owned
proof 39 rule=func_region_effect func=6 slot=6 pre=owned post=owned
proof 40 rule=func_region_effect func=6 slot=7 pre=owned post=owned
proof 41 rule=func_region_effect func=6 slot=8 pre=owned post=owned
proof 42 rule=func_region_effect func=7 slot=5 pre=owned post=owned
proof 43 rule=func_region_effect func=7 slot=7 pre=owned post=owned
proof 44 rule=func_region_effect func=7 slot=8 pre=owned post=owned
proof 45 rule=func_region_effect func=8 slot=10 pre=owned post=owned
proof 46 rule=func_region_effect func=9 slot=0 pre=owned post=owned
proof 47 rule=func_region_effect func=9 slot=1 pre=owned post=owned
proof 48 rule=func_region_effect func=9 slot=2 pre=owned post=owned
proof 49 rule=func_region_effect func=9 slot=3 pre=owned post=owned
proof 50 rule=func_region_effect func=9 slot=4 pre=owned post=owned
proof 51 rule=func_region_effect func=9 slot=5 pre=owned post=owned
proof 52 rule=func_region_effect func=9 slot=6 pre=owned post=owned
proof 53 rule=func_region_effect func=9 slot=7 pre=owned post=owned
proof 54 rule=func_region_effect func=9 slot=8 pre=owned post=owned
proof 55 rule=func_region_effect func=9 slot=9 pre=owned post=owned
proof 56 rule=func_region_effect func=9 slot=10 pre=owned post=owned

# func 8: push_i64(val) into stdout (slot 10)
node $fn_8 = Func i64x1 a=8 b=0
node $p_val = LocalGet i64x1 a=0 b=0
node $p_old = RegionLen i64x1 a=10 b=0
node $p_c8 = ConstI64 i64x1 const_i64=8
node $p_new = RegionGrow i64x1 a=10 b=$p_c8
node $p_z = ConstI64 i64x1 const_i64=0
node $p_1 = ConstI64 i64x1 const_i64=1
node $p_255 = ConstI64 i64x1 const_i64=255
node $p_li = LocalSet i64x1 a=1 b=$p_z
node $p_blk = Block i64x1 a=0 b=0
node $p_lp = Loop i64x1 proof=2 a=0 b=0
node $p_i = LocalGet i64x1 a=1 b=0
node $p_lt = CmpLt maskx1 a=$p_i b=$p_c8
node $p_dn = MaskNot maskx1 a=$p_lt b=0
node $p_br = BrIf i64x1 a=$p_dn b=1
node $p_sh = Mul i64x1 a=$p_i b=$p_c8
node $p_sr = ShrU i64x1 a=$p_val b=$p_sh
node $p_bt = BitAnd i64x1 a=$p_sr b=$p_255
node $p_u8 = Cast u8x1 a=$p_bt b=0
node $p_dst = Add i64x1 a=$p_old b=$p_i
node $p_st = RegionStore u8x1 a=10 b=$p_dst c=$p_u8
node $p_i2 = Add i64x1 a=$p_i b=$p_1
node $p_si = LocalSet i64x1 a=1 b=$p_i2
node $p_ct = Br i64x1 a=0 b=0
node $p_e1 = End i64x1 a=0 b=0
node $p_e2 = End i64x1 a=0 b=0
node $p_end = End i64x1 a=$p_new b=1

# func 9: copy stdin (slot 9) into httpc.rx (slot 1), run resp_parse(in_len, 0),
# and emit [rc, status, body_len, body_sum, ovf_hdr, ovf_ws]
node $fn_9 = Func i64x1 a=9 b=0
node $z = ConstI64 i64x1 const_i64=0
node $c1 = ConstI64 i64x1 const_i64=1
node $hi = Call i64x1 a=0 b=none c=none
node $wi = Call i64x1 a=6 b=none c=none
node $rr = Call i64x1 a=1 b=none c=none
node $in_len = RegionLen i64x1 a=9 b=0
node $rx_len = RegionLen i64x1 a=1 b=0
node $need_g = CmpLt maskx1 a=$rx_len b=$in_len
node $if_g = If i64x1 a=$need_g b=0
node $diff_g = Sub i64x1 a=$in_len b=$rx_len
node $grw = RegionGrow i64x1 a=1 b=$diff_g
node $end_g = End i64x1 a=0 b=0
# Copy in chunks of up to 4096 bytes so outer*inner covers up to 4 MiB safely
node $c_blk = ConstI64 i64x1 const_i64=4096
node $ls_pos = LocalSet i64x1 a=0 b=$z
node $cp_ob = Block i64x1 a=0 b=0
node $cp_ol = Loop i64x1 proof=1 a=0 b=0
node $pos = LocalGet i64x1 a=0 b=0
node $olt = CmpLt maskx1 a=$pos b=$in_len
node $odn = MaskNot maskx1 a=$olt b=0
node $obr = BrIf i64x1 a=$odn b=1
node $rem = Sub i64x1 a=$in_len b=$pos
node $ls_n = LocalSet i64x1 a=1 b=$rem
node $ngt = CmpGt maskx1 a=$rem b=$c_blk
node $if_n = If i64x1 a=$ngt b=0
node $ls_n2 = LocalSet i64x1 a=1 b=$c_blk
node $end_n = End i64x1 a=0 b=0
node $n = LocalGet i64x1 a=1 b=0
node $ls_j = LocalSet i64x1 a=2 b=$z
node $cp_ib = Block i64x1 a=0 b=0
node $cp_il = Loop i64x1 proof=1 a=0 b=0
node $j = LocalGet i64x1 a=2 b=0
node $ilt = CmpLt maskx1 a=$j b=$n
node $idn = MaskNot maskx1 a=$ilt b=0
node $ibr = BrIf i64x1 a=$idn b=1
node $idx = Add i64x1 a=$pos b=$j
node $b = RegionLoad u8x1 a=9 b=$idx
node $st = RegionStore u8x1 a=1 b=$idx c=$b
node $j2 = Add i64x1 a=$j b=$c1
node $ls_j2 = LocalSet i64x1 a=2 b=$j2
node $ict = Br i64x1 a=0 b=0
node $ie1 = End i64x1 a=0 b=0
node $ie2 = End i64x1 a=0 b=0
node $pos2 = Add i64x1 a=$pos b=$n
node $ls_pos2 = LocalSet i64x1 a=0 b=$pos2
node $oct = Br i64x1 a=0 b=0
node $oe1 = End i64x1 a=0 b=0
node $oe2 = End i64x1 a=0 b=0

node $rc = Call i64x1 a=2 b=$in_len c=$z
node $st_code = Call i64x1 a=3 b=none c=none
node $blen = Call i64x1 a=4 b=none c=none

# Sum decoded body bytes when rc > 0
node $ls_sum = LocalSet i64x1 a=3 b=$z
node $ok = CmpGt maskx1 a=$rc b=$z
node $if_ok = If i64x1 a=$ok b=0
node $ls_bi = LocalSet i64x1 a=4 b=$z
node $sb_blk = Block i64x1 a=0 b=0
node $sb_lp = Loop i64x1 proof=1 a=0 b=0
node $bi = LocalGet i64x1 a=4 b=0
node $blt = CmpLt maskx1 a=$bi b=$blen
node $bdn = MaskNot maskx1 a=$blt b=0
node $bbr = BrIf i64x1 a=$bdn b=1
node $bb = RegionLoad u8x1 a=2 b=$bi
node $bbi = Cast i64x1 a=$bb b=0
node $cur_sum = LocalGet i64x1 a=3 b=0
node $nsum = Add i64x1 a=$cur_sum b=$bbi
node $ls_sum2 = LocalSet i64x1 a=3 b=$nsum
node $bi2 = Add i64x1 a=$bi b=$c1
node $ls_bi2 = LocalSet i64x1 a=4 b=$bi2
node $bct = Br i64x1 a=0 b=0
node $be1 = End i64x1 a=0 b=0
node $be2 = End i64x1 a=0 b=0
node $end_ok = End i64x1 a=0 b=0
node $sum_fin = LocalGet i64x1 a=3 b=0

# Signed i64::MAX span overflow checks must return -1 without trapping
node $imax = ConstI64 i64x1 const_i64=9223372036854775807
node $ca_ovf1 = CallArg i64x1 a=$z b=none
node $ovf_hdr = Call i64x1 a=5 b=$imax c=$c1
node $ca_ovf2 = CallArg i64x1 a=$c1 b=none
node $ovf_ws = Call i64x1 a=7 b=$imax c=$c1

node $o0 = Call i64x1 a=8 b=$rc c=none
node $o1 = Call i64x1 a=8 b=$st_code c=none
node $o2 = Call i64x1 a=8 b=$blen c=none
node $o3 = Call i64x1 a=8 b=$sum_fin c=none
node $o4 = Call i64x1 a=8 b=$ovf_hdr c=none
node $o5 = Call i64x1 a=8 b=$ovf_ws c=none
node $fn_end = End i64x1 a=$rc b=1
output $fn_9
"#;

    let bounds_driver =
        assemble_rls(bounds_driver_src).map_err(|e| format!("assemble bounds_driver: {e}"))?;
    let bounds_linked = link_modules(
        &[httpc_mod, ws_mod, bounds_driver],
        &LinkOptions {
            entry_export: Some("test::main".to_owned()),
            capability_mask: Some(CAP_NONE),
        },
    )
    .map_err(|e| format!("link bounds_driver: {e}"))?
    .program;
    let bounds_summary =
        verify_program(&bounds_linked).map_err(|d| format!("verify bounds_linked: {d:?}"))?;
    assert!(
        bounds_summary.static_cost.is_some(),
        "bounds_linked CAP_NONE module MUST have finite StaticCostSummary"
    );

    let bounds_tmp = TempDirGuard::new("httpc_bounds")?;
    let bounds_exe = host_exe_path(bounds_tmp.path(), "httpc_bounds");
    let _bounds_aot_report = compile_rl_to_executable(&bounds_linked, &bounds_exe)
        .map_err(|e| format!("AOT compile bounds_linked: {e:?}"))?;

    let run_bounds_case =
        |payload: &[u8], tag: &str, run_tier0: bool| -> Result<Vec<i64>, String> {
            let aot_bytes = run_compiled_structured_executable(&bounds_exe, payload)
                .map_err(|e| format!("{tag} AOT run failed: {e:?}"))?;
            if run_tier0 {
                let env = Tier0IoEnv {
                    stdin: payload,
                    ..Tier0IoEnv::default()
                };
                let t0 = execute_tier0_with_io(&bounds_linked, &[], &env)
                    .map_err(|e| format!("{tag} Tier 0 failed: {e:?}"))?;
                let t0_bytes: &[u8] = t0
                    .report
                    .as_ref()
                    .and_then(|r| r.output_bytes.as_deref())
                    .unwrap_or(&[]);
                if t0_bytes != aot_bytes.as_slice() {
                    return Err(format!(
                        "{tag} Tier 0 != Native AOT mismatch: {t0_bytes:02x?} vs {aot_bytes:02x?}"
                    ));
                }
            }
            decode_i64_le_vec(&aot_bytes)
        };

    // Case 1a: Valid 70-byte response with 33 leading zeros in Content-Length (must not Trap 70)
    let mut cl_33_zeros = b"HTTP/1.1 200 OK\r\nContent-Length: ".to_vec();
    cl_33_zeros.extend_from_slice(&[b'0'; 33]);
    cl_33_zeros.extend_from_slice(b"\r\n\r\n");
    assert_eq!(cl_33_zeros.len(), 70);
    let r = run_bounds_case(&cl_33_zeros, "cl_33_zeros", true)?;
    assert_eq!(r.first().copied(), Some(70), "33 leading zeros CL consumed");
    assert_eq!(r.get(1).copied(), Some(200), "33 leading zeros CL status");
    assert_eq!(r.get(2).copied(), Some(0), "33 leading zeros CL body_len");
    assert_eq!(r.get(4).copied(), Some(-1), "i64::MAX resp_find_header");
    assert_eq!(r.get(5).copied(), Some(-1), "i64::MAX ws::decode_frame");

    // Case 1b: Valid response with 40 leading zeros + '5' and 5-byte body
    let mut cl_40_zeros_5 = b"HTTP/1.1 200 OK\r\nContent-Length: ".to_vec();
    cl_40_zeros_5.extend_from_slice(&[b'0'; 40]);
    cl_40_zeros_5.extend_from_slice(b"5\r\n\r\nhello");
    let r = run_bounds_case(&cl_40_zeros_5, "cl_40_zeros_5", true)?;
    assert_eq!(
        r.first().copied(),
        Some(i64::try_from(cl_40_zeros_5.len()).map_err(|e| e.to_string())?)
    );
    assert_eq!(r.get(1).copied(), Some(200));
    assert_eq!(r.get(2).copied(), Some(5));
    assert_eq!(
        r.get(3).copied(),
        Some(b"hello".iter().map(|&b| i64::from(b)).sum::<i64>())
    );

    // Case 2a: Oversized header buffer (> 65536 bytes, no \r\n\r\n) must fail closed -10 (no Trap 70)
    let mut hdr_70k = b"HTTP/1.1 200 OK\r\nX-Pad: ".to_vec();
    hdr_70k.extend(std::iter::repeat_n(b'a', 70_000));
    let r = run_bounds_case(&hdr_70k, "hdr_70k_no_crlf", true)?;
    assert_eq!(
        r.first().copied(),
        Some(-10),
        "70 KiB unterminated header must fail closed -10"
    );

    // Case 2b: Header with \r\n\r\n at hend = 65534 (> 65532 cap) must also fail closed -10
    let mut hdr_65534 = b"HTTP/1.1 200 OK\r\nX-Pad: ".to_vec();
    hdr_65534.extend(std::iter::repeat_n(b'b', 65_534 - hdr_65534.len()));
    hdr_65534.extend_from_slice(b"\r\n\r\n");
    let r = run_bounds_case(&hdr_65534, "hdr_hend_65534", true)?;
    assert_eq!(
        r.first().copied(),
        Some(-10),
        "header block with hend=65534 > 65532 must fail closed -10"
    );

    // Case 3a: Oversized chunk-size line (> 65532 bytes) must fail closed -14 (no Trap 70)
    let mut chunk_line_70k = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n1;".to_vec();
    chunk_line_70k.extend(std::iter::repeat_n(b'a', 70_000));
    let r = run_bounds_case(&chunk_line_70k, "chunk_line_70k", true)?;
    assert_eq!(
        r.first().copied(),
        Some(-14),
        "70 KiB chunk-size line must fail closed -14"
    );

    // Case 3b: Oversized trailer line (> 65532 bytes) must fail closed -17 (no Trap 70)
    let mut trailer_line_70k =
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n0\r\nX-Tr: ".to_vec();
    trailer_line_70k.extend(std::iter::repeat_n(b'a', 70_000));
    let r = run_bounds_case(&trailer_line_70k, "trailer_line_70k", true)?;
    assert_eq!(
        r.first().copied(),
        Some(-17),
        "70 KiB trailer line must fail closed -17"
    );

    // Case 3c: Valid 22,000 x 1-byte chunked body (22 KiB << HTTPC_MAX_BODY) must decode cleanly
    let mut chunks_22k = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n".to_vec();
    chunks_22k.reserve(22_000 * 6 + 5);
    for _ in 0..22_000 {
        chunks_22k.extend_from_slice(b"1\r\na\r\n");
    }
    chunks_22k.extend_from_slice(b"0\r\n\r\n");
    let r = run_bounds_case(&chunks_22k, "chunks_22k", true)?;
    assert_eq!(
        r.first().copied(),
        Some(i64::try_from(chunks_22k.len()).map_err(|e| e.to_string())?),
        "22,000 x 1-byte chunked response consumed bytes"
    );
    assert_eq!(r.get(1).copied(), Some(200));
    assert_eq!(r.get(2).copied(), Some(22_000));
    assert_eq!(
        r.get(3).copied(),
        Some(22_000_i64 * i64::from(b'a')),
        "22,000 x 1-byte chunked body checksum"
    );

    // Case 3d: Pathological > 333,333 x 1-byte chunks (exceeding HTTPC_MAX_CHUNK_STEPS) must fail
    // closed -18 in Native AOT instead of trapping with Trap 70
    let mut chunks_340k = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n".to_vec();
    chunks_340k.reserve(340_000 * 6 + 5);
    for _ in 0..340_000 {
        chunks_340k.extend_from_slice(b"1\r\na\r\n");
    }
    chunks_340k.extend_from_slice(b"0\r\n\r\n");
    let r = run_bounds_case(&chunks_340k, "chunks_340k_step_cap", false)?;
    assert_eq!(
        r.first().copied(),
        Some(-18),
        "340,000 x 1-byte chunks exceeding chunk state-machine budget must fail closed -18"
    );

    Ok(())
}

// =========================================================================
// AC-3: `stdlib/tls.rul` (OpenSSL 3 Memory BIOs, HTTPS+WSS, Cert Verify, Worker TLS)
// =========================================================================

#[test]
fn v12_stdlib_tls_https_wss_loopback_and_cert_verify() -> Result<(), String> {
    let tls_src =
        stdlib_module_source("tls").ok_or_else(|| "missing embedded stdlib/tls".to_owned())?;
    let httpc_src = stdlib_module_source("http_client")
        .ok_or_else(|| "missing embedded stdlib/http_client".to_owned())?;
    let ws_src = stdlib_module_source("ws_frame")
        .ok_or_else(|| "missing embedded stdlib/ws_frame".to_owned())?;
    let json_src = stdlib_module_source("json_tape")
        .ok_or_else(|| "missing embedded stdlib/json_tape".to_owned())?;

    let tls_mod = assemble_rls(tls_src).map_err(|e| format!("assemble tls: {e}"))?;
    let httpc_mod = assemble_rls(httpc_src).map_err(|e| format!("assemble http_client: {e}"))?;
    let ws_mod = assemble_rls(ws_src).map_err(|e| format!("assemble ws_frame: {e}"))?;
    let json_mod = assemble_rls(json_src).map_err(|e| format!("assemble json_tape: {e}"))?;

    // 1. Static invariants on `stdlib/tls.rul`:
    assert_eq!(tls_mod.capability_mask, CAP_FFI | CAP_DIVERGE);
    assert_all_plain_lo0_regions(&tls_mod, "tls")?;
    let _ = verify_module(&tls_mod).map_err(|d| format!("verify_module tls: {d:?}"))?;

    let ffi_meta = tls_mod
        .decode_ffi_meta()
        .map_err(|e| format!("decode tls ffi_meta: {e:?}"))?;
    assert!(
        !ffi_meta.imports.is_empty(),
        "tls.rls must declare FFI imports"
    );
    for imp in &ffi_meta.imports {
        let lib_name = ffi_meta
            .libs
            .get(usize::from(imp.lib_idx))
            .map(String::as_str)
            .ok_or_else(|| format!("missing lib_idx {} for {}", imp.lib_idx, imp.sym))?;
        assert!(
            imp.is_worker_safe(),
            "tls.rls FFI import {lib_name}::{} MUST be worker_safe=true (RLFF v2)",
            imp.sym
        );
        if imp.sym.starts_with("BIO_") || imp.sym.starts_with("ERR_") {
            assert_eq!(
                lib_name, "libcrypto.so.3",
                "symbol {} must bind strictly to libcrypto.so.3",
                imp.sym
            );
        } else {
            assert_eq!(
                lib_name, "libssl.so.3",
                "symbol {} must bind strictly to libssl.so.3",
                imp.sym
            );
        }
    }

    // 2. Write embedded CA PEM to temp file so client context loads it via `tls::ctx_load_ca_file`
    let tmp = TempDirGuard::new("tls_pki")?;
    let ca_path = tmp.path().join("test_ca.pem");
    fs::write(&ca_path, TEST_CA_CERT_PEM).map_err(|e| format!("write ca pem: {e}"))?;
    let ca_path_str = ca_path.to_string_lossy().into_owned();

    // 3. Build embedded data pool for TLS driver
    let mut pool = DataPool::new();
    let (sc_o, sc_l) = pool.push(TEST_SERVER_CERT_DER);
    let (sk_o, sk_l) = pool.push(TEST_SERVER_KEY_DER);
    let (uc_o, uc_l) = pool.push(TEST_UNTRUSTED_CERT_DER);
    let (uk_o, uk_l) = pool.push(TEST_UNTRUSTED_KEY_DER);
    let (h_ok_o, h_ok_l) = pool.push(b"localhost");
    let (h_bad_o, h_bad_l) = pool.push(b"evil.example");
    let (p_ord_o, p_ord_l) = pool.push(b"/v1/orders");
    let (req_body_o, req_body_l) = pool.push(br#"{"item":"gpu","qty":2}"#);
    let chunked_json_resp = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n15\r\n{\"order_id\":9001,\"st\"\r\n11\r\n:\"settled\",\"v\":7}\r\n0\r\n\r\n";
    let (resp_o, resp_l) = pool.push(chunked_json_resp);
    let (k_oid_o, k_oid_l) = pool.push(b"order_id");
    let (wss_msg_o, wss_msg_l) = pool.push(b"wss-tls13-ok");

    // Linked module regions:
    //   0..3: tls (slots, cipher, plain, str)
    //   4..8: httpc (tx, rx, body, scratch, meta)
    //   9..12: ws (rx, tx, payload, meta)
    //   13..16: json (src, tape, stack, out)
    //   17: std.io.in (u8:input, carries ca_path_str)
    //   18: std.io.out (u8:output, 8-byte little-endian i64 result vector)
    let driver_rls = format!(
        r#"cap FFI|TASK|DIVERGE
import region tls.slots 0
import region tls.cipher 1
import region tls.plain 2
import region tls.str 3
import region httpc.tx 4
import region httpc.rx 5
import region httpc.body 6
import region httpc.scratch 7
import region httpc.meta 8
import region ws.rx 9
import region ws.tx 10
import region ws.payload 11
import region ws.meta 12
import region json.src 13
import region json.tape 14
import region json.stack 15
import region json.out 16

import func tls::init 0
import func tls::ctx_client_new 1
import func tls::ctx_load_ca_file 2
import func tls::ctx_server_new_der 3
import func tls::ctx_free 4
import func tls::session_new 5
import func tls::feed_ciphertext 6
import func tls::drain_ciphertext 7
import func tls::handshake_step 8
import func tls::write_plain 9
import func tls::read_plain 10
import func tls::shutdown 11
import func tls::session_free 12
import func httpc::init 13
import func httpc::span 14
import func httpc::req_begin 15
import func httpc::req_finish 16
import func httpc::resp_reset 17
import func httpc::resp_parse 18
import func httpc::resp_status 19
import func httpc::resp_body_len 20
import func ws::init 21
import func ws::encode_frame 22
import func ws::decode_frame 23
import func ws::frame_payload_len 24
import func json::init 25
import func json::parse 26
import func json::obj_find_key 27
import func json::read_i64 28
export func test::main 35

data seg 0 hex "{}"
proof 2 rule=region_decl target=0 lo=0 hi=256 witness=i64:plain
proof 3 rule=region_decl target=1 lo=0 hi=1048576 witness=u8:plain
proof 4 rule=region_decl target=2 lo=0 hi=1048576 witness=u8:plain
proof 5 rule=region_decl target=3 lo=0 hi=8192 witness=u8:plain
proof 6 rule=region_decl target=4 lo=0 hi=68157440 witness=u8:plain
proof 7 rule=region_decl target=5 lo=0 hi=68157440 witness=u8:plain
proof 8 rule=region_decl target=6 lo=0 hi=67108864 witness=u8:plain
proof 9 rule=region_decl target=7 lo=0 hi=65536 witness=u8:plain
proof 10 rule=region_decl target=8 lo=0 hi=64 witness=i64:plain
proof 11 rule=region_decl target=9 lo=0 hi=67108880 witness=u8:plain
proof 12 rule=region_decl target=10 lo=0 hi=67108880 witness=u8:plain
proof 13 rule=region_decl target=11 lo=0 hi=67108864 witness=u8:plain
proof 14 rule=region_decl target=12 lo=0 hi=16 witness=i64:plain
proof 15 rule=region_decl target=13 lo=0 hi=4194304 witness=u8:plain
proof 16 rule=region_decl target=14 lo=0 hi=4194304 witness=i64:plain
proof 17 rule=region_decl target=15 lo=0 hi=256 witness=i64:plain
proof 18 rule=region_decl target=16 lo=0 hi=4194304 witness=u8:plain
proof 19 rule=region_decl target=17 lo=0 hi=4096 witness=u8:input
proof 20 rule=region_decl target=18 lo=0 hi=4096 witness=u8:output

proof 21 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 22 rule=func_sig target=1 lo=1 hi=i64 witness=i64
proof 23 rule=func_sig target=2 lo=3 hi=i64,i64,i64 witness=i64
proof 24 rule=func_sig target=3 lo=4 hi=i64,i64,i64,i64 witness=i64
proof 25 rule=func_sig target=4 lo=1 hi=i64 witness=i64
proof 26 rule=func_sig target=5 lo=4 hi=i64,i64,i64,i64 witness=i64
proof 27 rule=func_sig target=6 lo=3 hi=i64,i64,i64 witness=i64
proof 28 rule=func_sig target=7 lo=3 hi=i64,i64,i64 witness=i64
proof 29 rule=func_sig target=8 lo=1 hi=i64 witness=i64
proof 30 rule=func_sig target=9 lo=3 hi=i64,i64,i64 witness=i64
proof 31 rule=func_sig target=10 lo=3 hi=i64,i64,i64 witness=i64
proof 32 rule=func_sig target=11 lo=1 hi=i64 witness=i64
proof 33 rule=func_sig target=12 lo=1 hi=i64 witness=i64
proof 34 rule=func_sig target=13 lo=0 hi=0 witness=i64
proof 35 rule=func_sig target=14 lo=2 hi=i64,i64 witness=i64
proof 36 rule=func_sig target=15 lo=3 hi=i64,i64,i64 witness=i64
proof 37 rule=func_sig target=16 lo=3 hi=i64,i64,i64 witness=i64
proof 38 rule=func_sig target=17 lo=0 hi=0 witness=i64
proof 39 rule=func_sig target=18 lo=2 hi=i64,i64 witness=i64
proof 40 rule=func_sig target=19 lo=0 hi=0 witness=i64
proof 41 rule=func_sig target=20 lo=0 hi=0 witness=i64
proof 42 rule=func_sig target=21 lo=0 hi=0 witness=i64
proof 43 rule=func_sig target=22 lo=4 hi=i64,i64,i64,i64 witness=i64
proof 44 rule=func_sig target=23 lo=3 hi=i64,i64,i64 witness=i64
proof 45 rule=func_sig target=24 lo=0 hi=0 witness=i64
proof 46 rule=func_sig target=25 lo=0 hi=0 witness=i64
proof 47 rule=func_sig target=26 lo=1 hi=i64 witness=i64
proof 48 rule=func_sig target=27 lo=3 hi=i64,i64,i64 witness=i64
proof 49 rule=func_sig target=28 lo=1 hi=i64 witness=i64
# Local helper funcs:
# 29: cd_to_plain(seg_off, len, dst_off) -> len
# 30: cd_to_str(seg_off, len, dst_off) -> len
# 31: pump_bio(from_sid, to_sid) -> bytes_moved
# 32: run_handshake(cli_sid, srv_sid) -> 1=ok, <0=fail
# 33: push_out(val) -> new_len
# 34: worker_tls_wss(arg) -> decrypted_wss_checksum (TaskSpawn worker!)
# 35: test::main() -> 0
proof 50 rule=func_sig target=29 lo=3 hi=i64,i64,i64 witness=i64
proof 51 rule=func_sig target=30 lo=3 hi=i64,i64,i64 witness=i64
proof 52 rule=func_sig target=31 lo=2 hi=i64,i64 witness=i64
proof 53 rule=func_sig target=32 lo=2 hi=i64,i64 witness=i64
proof 54 rule=func_sig target=33 lo=1 hi=i64 witness=i64
proof 55 rule=func_sig target=34 lo=1 hi=i64 witness=i64
proof 56 rule=func_sig target=35 lo=0 hi=0 witness=i64

proof 57 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 58 rule=func_region_effect func=0 slot=1 pre=owned post=owned
proof 59 rule=func_region_effect func=0 slot=2 pre=owned post=owned
proof 60 rule=func_region_effect func=0 slot=3 pre=owned post=owned
proof 61 rule=func_region_effect func=1 slot=0 pre=owned post=owned
proof 62 rule=func_region_effect func=2 slot=0 pre=owned post=owned
proof 63 rule=func_region_effect func=2 slot=3 pre=owned post=owned
proof 64 rule=func_region_effect func=3 slot=0 pre=owned post=owned
proof 65 rule=func_region_effect func=3 slot=2 pre=owned post=owned
proof 66 rule=func_region_effect func=4 slot=0 pre=owned post=owned
proof 67 rule=func_region_effect func=5 slot=0 pre=owned post=owned
proof 68 rule=func_region_effect func=5 slot=3 pre=owned post=owned
proof 69 rule=func_region_effect func=6 slot=0 pre=owned post=owned
proof 70 rule=func_region_effect func=6 slot=1 pre=owned post=owned
proof 71 rule=func_region_effect func=7 slot=0 pre=owned post=owned
proof 72 rule=func_region_effect func=7 slot=1 pre=owned post=owned
proof 73 rule=func_region_effect func=8 slot=0 pre=owned post=owned
proof 74 rule=func_region_effect func=9 slot=0 pre=owned post=owned
proof 75 rule=func_region_effect func=9 slot=2 pre=owned post=owned
proof 76 rule=func_region_effect func=10 slot=0 pre=owned post=owned
proof 77 rule=func_region_effect func=10 slot=2 pre=owned post=owned
proof 78 rule=func_region_effect func=11 slot=0 pre=owned post=owned
proof 79 rule=func_region_effect func=12 slot=0 pre=owned post=owned
proof 80 rule=func_region_effect func=13 slot=4 pre=owned post=owned
proof 81 rule=func_region_effect func=13 slot=5 pre=owned post=owned
proof 82 rule=func_region_effect func=13 slot=6 pre=owned post=owned
proof 83 rule=func_region_effect func=13 slot=7 pre=owned post=owned
proof 84 rule=func_region_effect func=13 slot=8 pre=owned post=owned
proof 85 rule=func_region_effect func=14 slot=none pre=owned post=owned
proof 86 rule=func_region_effect func=15 slot=4 pre=owned post=owned
proof 87 rule=func_region_effect func=15 slot=7 pre=owned post=owned
proof 88 rule=func_region_effect func=15 slot=8 pre=owned post=owned
proof 89 rule=func_region_effect func=16 slot=4 pre=owned post=owned
proof 90 rule=func_region_effect func=16 slot=6 pre=owned post=owned
proof 91 rule=func_region_effect func=16 slot=8 pre=owned post=owned
proof 92 rule=func_region_effect func=17 slot=8 pre=owned post=owned
proof 93 rule=func_region_effect func=18 slot=5 pre=owned post=owned
proof 94 rule=func_region_effect func=18 slot=6 pre=owned post=owned
proof 95 rule=func_region_effect func=18 slot=8 pre=owned post=owned
proof 96 rule=func_region_effect func=19 slot=8 pre=owned post=owned
proof 97 rule=func_region_effect func=20 slot=8 pre=owned post=owned
proof 98 rule=func_region_effect func=21 slot=9 pre=owned post=owned
proof 99 rule=func_region_effect func=21 slot=10 pre=owned post=owned
proof 100 rule=func_region_effect func=21 slot=11 pre=owned post=owned
proof 101 rule=func_region_effect func=21 slot=12 pre=owned post=owned
proof 102 rule=func_region_effect func=22 slot=10 pre=owned post=owned
proof 103 rule=func_region_effect func=22 slot=11 pre=owned post=owned
proof 104 rule=func_region_effect func=23 slot=9 pre=owned post=owned
proof 105 rule=func_region_effect func=23 slot=11 pre=owned post=owned
proof 106 rule=func_region_effect func=23 slot=12 pre=owned post=owned
proof 107 rule=func_region_effect func=24 slot=12 pre=owned post=owned
proof 108 rule=func_region_effect func=25 slot=13 pre=owned post=owned
proof 109 rule=func_region_effect func=25 slot=14 pre=owned post=owned
proof 110 rule=func_region_effect func=25 slot=15 pre=owned post=owned
proof 111 rule=func_region_effect func=25 slot=16 pre=owned post=owned
proof 112 rule=func_region_effect func=26 slot=13 pre=owned post=owned
proof 113 rule=func_region_effect func=26 slot=14 pre=owned post=owned
proof 114 rule=func_region_effect func=26 slot=15 pre=owned post=owned
proof 115 rule=func_region_effect func=27 slot=13 pre=owned post=owned
proof 116 rule=func_region_effect func=27 slot=14 pre=owned post=owned
proof 117 rule=func_region_effect func=27 slot=16 pre=owned post=owned
proof 118 rule=func_region_effect func=28 slot=13 pre=owned post=owned
proof 119 rule=func_region_effect func=28 slot=14 pre=owned post=owned
proof 120 rule=func_region_effect func=29 slot=2 pre=owned post=owned
proof 121 rule=func_region_effect func=30 slot=3 pre=owned post=owned
proof 122 rule=func_region_effect func=31 slot=0 pre=owned post=owned
proof 123 rule=func_region_effect func=31 slot=1 pre=owned post=owned
proof 124 rule=func_region_effect func=32 slot=0 pre=owned post=owned
proof 125 rule=func_region_effect func=32 slot=1 pre=owned post=owned
proof 126 rule=func_region_effect func=33 slot=18 pre=owned post=owned
# Worker func 34 touches ONLY Plain lo=0 regions (tls 0..3, ws 9..12)
proof 127 rule=func_region_effect func=34 slot=0 pre=owned post=owned
proof 128 rule=func_region_effect func=34 slot=1 pre=owned post=owned
proof 129 rule=func_region_effect func=34 slot=2 pre=owned post=owned
proof 130 rule=func_region_effect func=34 slot=3 pre=owned post=owned
proof 131 rule=func_region_effect func=34 slot=9 pre=owned post=owned
proof 132 rule=func_region_effect func=34 slot=10 pre=owned post=owned
proof 133 rule=func_region_effect func=34 slot=11 pre=owned post=owned
proof 134 rule=func_region_effect func=34 slot=12 pre=owned post=owned
# Main func 35 touches all regions 0..18
proof 135 rule=func_region_effect func=35 slot=0 pre=owned post=owned
proof 136 rule=func_region_effect func=35 slot=1 pre=owned post=owned
proof 137 rule=func_region_effect func=35 slot=2 pre=owned post=owned
proof 138 rule=func_region_effect func=35 slot=3 pre=owned post=owned
proof 139 rule=func_region_effect func=35 slot=4 pre=owned post=owned
proof 140 rule=func_region_effect func=35 slot=5 pre=owned post=owned
proof 141 rule=func_region_effect func=35 slot=6 pre=owned post=owned
proof 142 rule=func_region_effect func=35 slot=7 pre=owned post=owned
proof 143 rule=func_region_effect func=35 slot=8 pre=owned post=owned
proof 144 rule=func_region_effect func=35 slot=9 pre=owned post=owned
proof 145 rule=func_region_effect func=35 slot=10 pre=owned post=owned
proof 146 rule=func_region_effect func=35 slot=11 pre=owned post=owned
proof 147 rule=func_region_effect func=35 slot=12 pre=owned post=owned
proof 148 rule=func_region_effect func=35 slot=13 pre=owned post=owned
proof 149 rule=func_region_effect func=35 slot=14 pre=owned post=owned
proof 150 rule=func_region_effect func=35 slot=15 pre=owned post=owned
proof 151 rule=func_region_effect func=35 slot=16 pre=owned post=owned
proof 152 rule=func_region_effect func=35 slot=17 pre=owned post=owned
proof 153 rule=func_region_effect func=35 slot=18 pre=owned post=owned
proof 154 rule=func_region_effect func=22 slot=12 pre=owned post=owned

# func 29: cd_to_plain(seg_off, len, dst_off) -> len
node $fn_29 = Func i64x1 a=29 b=0
node $p29_so = LocalGet i64x1 a=0 b=0
node $p29_ln = LocalGet i64x1 a=1 b=0
node $p29_do = LocalGet i64x1 a=2 b=0
node $p29_z = ConstI64 i64x1 const_i64=0
node $p29_1 = ConstI64 i64x1 const_i64=1
node $p29_si = LocalSet i64x1 a=3 b=$p29_z
node $p29_blk = Block i64x1 a=0 b=0
node $p29_lp = Loop i64x1 a=0 b=0
node $p29_i = LocalGet i64x1 a=3 b=0
node $p29_lt = CmpLt maskx1 a=$p29_i b=$p29_ln
node $p29_dn = MaskNot maskx1 a=$p29_lt b=0
node $p29_br = BrIf i64x1 a=$p29_dn b=1
node $p29_idx = Add i64x1 a=$p29_so b=$p29_i
node $p29_b = ConstDataLoad u8x1 a=0 b=$p29_idx
node $p29_dst = Add i64x1 a=$p29_do b=$p29_i
node $p29_st = RegionStore u8x1 a=2 b=$p29_dst c=$p29_b
node $p29_in = Add i64x1 a=$p29_i b=$p29_1
node $p29_su = LocalSet i64x1 a=3 b=$p29_in
node $p29_ct = Br i64x1 a=0 b=0
node $p29_e1 = End i64x1 a=0 b=0
node $p29_e2 = End i64x1 a=0 b=0
node $p29_end = End i64x1 a=$p29_ln b=1

# func 30: cd_to_str(seg_off, len, dst_off) -> len
node $fn_30 = Func i64x1 a=30 b=0
node $p30_so = LocalGet i64x1 a=0 b=0
node $p30_ln = LocalGet i64x1 a=1 b=0
node $p30_do = LocalGet i64x1 a=2 b=0
node $p30_z = ConstI64 i64x1 const_i64=0
node $p30_1 = ConstI64 i64x1 const_i64=1
node $p30_si = LocalSet i64x1 a=3 b=$p30_z
node $p30_blk = Block i64x1 a=0 b=0
node $p30_lp = Loop i64x1 a=0 b=0
node $p30_i = LocalGet i64x1 a=3 b=0
node $p30_lt = CmpLt maskx1 a=$p30_i b=$p30_ln
node $p30_dn = MaskNot maskx1 a=$p30_lt b=0
node $p30_br = BrIf i64x1 a=$p30_dn b=1
node $p30_idx = Add i64x1 a=$p30_so b=$p30_i
node $p30_b = ConstDataLoad u8x1 a=0 b=$p30_idx
node $p30_dst = Add i64x1 a=$p30_do b=$p30_i
node $p30_st = RegionStore u8x1 a=3 b=$p30_dst c=$p30_b
node $p30_in = Add i64x1 a=$p30_i b=$p30_1
node $p30_su = LocalSet i64x1 a=3 b=$p30_in
node $p30_ct = Br i64x1 a=0 b=0
node $p30_e1 = End i64x1 a=0 b=0
node $p30_e2 = End i64x1 a=0 b=0
node $p30_end = End i64x1 a=$p30_ln b=1

# func 31: pump_bio(from_sid, to_sid) -> total_bytes_moved
node $fn_31 = Func i64x1 a=31 b=0
node $pb_from = LocalGet i64x1 a=0 b=0
node $pb_to = LocalGet i64x1 a=1 b=0
node $pb_z = ConstI64 i64x1 const_i64=0
node $pb_max = ConstI64 i64x1 const_i64=32768
node $pb_tot = LocalSet i64x1 a=2 b=$pb_z
node $pb_blk = Block i64x1 a=0 b=0
node $pb_lp = Loop i64x1 a=0 b=0
node $pb_ca1 = CallArg i64x1 a=$pb_max b=none
node $pb_n = Call i64x1 a=7 b=$pb_from c=$pb_z
node $pb_le0 = CmpGt maskx1 a=$pb_n b=$pb_z
node $pb_dn = MaskNot maskx1 a=$pb_le0 b=0
node $pb_br = BrIf i64x1 a=$pb_dn b=1
node $pb_ca2 = CallArg i64x1 a=$pb_n b=none
node $pb_f = Call i64x1 a=6 b=$pb_to c=$pb_z
node $pb_t = LocalGet i64x1 a=2 b=0
node $pb_t2 = Add i64x1 a=$pb_t b=$pb_n
node $pb_st = LocalSet i64x1 a=2 b=$pb_t2
node $pb_ct = Br i64x1 a=0 b=0
node $pb_e1 = End i64x1 a=0 b=0
node $pb_e2 = End i64x1 a=0 b=0
node $pb_res = LocalGet i64x1 a=2 b=0
node $pb_end = End i64x1 a=$pb_res b=1

# func 32: run_handshake(cli_sid, srv_sid) -> 1=ok, <0=fail
node $fn_32 = Func i64x1 a=32 b=0
node $hs_c = LocalGet i64x1 a=0 b=0
node $hs_s = LocalGet i64x1 a=1 b=0
node $hs_z = ConstI64 i64x1 const_i64=0
node $hs_1 = ConstI64 i64x1 const_i64=1
node $hs_lim = ConstI64 i64x1 const_i64=64
node $hs_ic = LocalSet i64x1 a=2 b=$hs_z
node $hs_cd = LocalSet i64x1 a=3 b=$hs_z
node $hs_sd = LocalSet i64x1 a=4 b=$hs_z
node $hs_blk = Block i64x1 a=0 b=0
node $hs_lp = Loop i64x1 a=0 b=0
node $hs_i = LocalGet i64x1 a=2 b=0
node $hs_lt = CmpLt maskx1 a=$hs_i b=$hs_lim
node $hs_dn = MaskNot maskx1 a=$hs_lt b=0
node $hs_br = BrIf i64x1 a=$hs_dn b=1
# Client step if not done
node $hs_g_cd = LocalGet i64x1 a=3 b=0
node $hs_c0 = CmpEq maskx1 a=$hs_g_cd b=$hs_z
node $hs_ifc = If i64x1 a=$hs_c0 b=0
node $hs_rc = Call i64x1 a=8 b=$hs_c c=none
node $hs_clt = CmpLt maskx1 a=$hs_rc b=$hs_z
node $hs_ifce = If i64x1 a=$hs_clt b=0
node $hs_retce = Return i64x1 a=$hs_rc b=0
node $hs_ece = End i64x1 a=0 b=0
node $hs_c1 = CmpEq maskx1 a=$hs_rc b=$hs_1
node $hs_ifcd = If i64x1 a=$hs_c1 b=0
node $hs_scd = LocalSet i64x1 a=3 b=$hs_1
node $hs_ecd = End i64x1 a=0 b=0
node $hs_ec = End i64x1 a=0 b=0
node $hs_p1 = Call i64x1 a=31 b=$hs_c c=$hs_s
# Server step if not done
node $hs_g_sd = LocalGet i64x1 a=4 b=0
node $hs_s0 = CmpEq maskx1 a=$hs_g_sd b=$hs_z
node $hs_ifs = If i64x1 a=$hs_s0 b=0
node $hs_rs = Call i64x1 a=8 b=$hs_s c=none
node $hs_slt = CmpLt maskx1 a=$hs_rs b=$hs_z
node $hs_ifse = If i64x1 a=$hs_slt b=0
node $hs_retse = Return i64x1 a=$hs_rs b=0
node $hs_ese = End i64x1 a=0 b=0
node $hs_s1 = CmpEq maskx1 a=$hs_rs b=$hs_1
node $hs_ifsd = If i64x1 a=$hs_s1 b=0
node $hs_ssd = LocalSet i64x1 a=4 b=$hs_1
node $hs_esd = End i64x1 a=0 b=0
node $hs_es = End i64x1 a=0 b=0
node $hs_p2 = Call i64x1 a=31 b=$hs_s c=$hs_c
# Both done?
node $hs_cd2 = LocalGet i64x1 a=3 b=0
node $hs_sd2 = LocalGet i64x1 a=4 b=0
node $hs_cd2_m = CmpEq maskx1 a=$hs_cd2 b=$hs_1
node $hs_sd2_m = CmpEq maskx1 a=$hs_sd2 b=$hs_1
node $hs_both = MaskAnd maskx1 a=$hs_cd2_m b=$hs_sd2_m
"#,
        pool.hex()
    );

    let driver_tail = format!(
        r#"node $hs_ifb = If i64x1 a=$hs_both b=0
node $hs_retok = Return i64x1 a=$hs_1 b=0
node $hs_eb = End i64x1 a=0 b=0
node $hs_i2 = Add i64x1 a=$hs_i b=$hs_1
node $hs_si = LocalSet i64x1 a=2 b=$hs_i2
node $hs_ct = Br i64x1 a=0 b=0
node $hs_e1 = End i64x1 a=0 b=0
node $hs_e2 = End i64x1 a=0 b=0
node $hs_m99 = ConstI64 i64x1 const_i64=-99
node $hs_end = End i64x1 a=$hs_m99 b=1

# func 33: push_out(val) -> new_len into std.io.out (slot 18)
node $fn_33 = Func i64x1 a=33 b=0
node $po_val = LocalGet i64x1 a=0 b=0
node $po_old = RegionLen i64x1 a=18 b=0
node $po_c8 = ConstI64 i64x1 const_i64=8
node $po_new = RegionGrow i64x1 a=18 b=$po_c8
node $po_z = ConstI64 i64x1 const_i64=0
node $po_1 = ConstI64 i64x1 const_i64=1
node $po_255 = ConstI64 i64x1 const_i64=255
node $po_li = LocalSet i64x1 a=1 b=$po_z
node $po_blk = Block i64x1 a=0 b=0
node $po_lp = Loop i64x1 a=0 b=0
node $po_i = LocalGet i64x1 a=1 b=0
node $po_lt = CmpLt maskx1 a=$po_i b=$po_c8
node $po_dn = MaskNot maskx1 a=$po_lt b=0
node $po_br = BrIf i64x1 a=$po_dn b=1
node $po_sh = Mul i64x1 a=$po_i b=$po_c8
node $po_sr = ShrU i64x1 a=$po_val b=$po_sh
node $po_bt = BitAnd i64x1 a=$po_sr b=$po_255
node $po_u8 = Cast u8x1 a=$po_bt b=0
node $po_dst = Add i64x1 a=$po_old b=$po_i
node $po_st = RegionStore u8x1 a=18 b=$po_dst c=$po_u8
node $po_i2 = Add i64x1 a=$po_i b=$po_1
node $po_si = LocalSet i64x1 a=1 b=$po_i2
node $po_ct = Br i64x1 a=0 b=0
node $po_e1 = End i64x1 a=0 b=0
node $po_e2 = End i64x1 a=0 b=0
node $po_end = End i64x1 a=$po_new b=1

# func 34: TaskSpawn worker_tls_wss(arg) -> decrypted WSS payload byte sum over TLS 1.3 inside a worker thread!
node $fn_34 = Func i64x1 a=34 b=0
node $wk_z = ConstI64 i64x1 const_i64=0
node $wk_1 = ConstI64 i64x1 const_i64=1
node $wk_ti = Call i64x1 a=0 b=none c=none
node $wk_wi = Call i64x1 a=21 b=none c=none
# Load server DER cert & key into tls.plain[0..] and tls.plain[2048..]
node $wk_sco = ConstI64 i64x1 const_i64={sc_o}
node $wk_scl = ConstI64 i64x1 const_i64={sc_l}
node $wk_ca1 = CallArg i64x1 a=$wk_z b=none
node $wk_cp1 = Call i64x1 a=29 b=$wk_sco c=$wk_scl
node $wk_sko = ConstI64 i64x1 const_i64={sk_o}
node $wk_skl = ConstI64 i64x1 const_i64={sk_l}
node $wk_c2k = ConstI64 i64x1 const_i64=2048
node $wk_ca2 = CallArg i64x1 a=$wk_c2k b=none
node $wk_cp2 = Call i64x1 a=29 b=$wk_sko c=$wk_skl
node $wk_ca3 = CallArg i64x1 a=$wk_c2k b=$wk_skl
node $wk_sctx = Call i64x1 a=3 b=$wk_z c=$wk_scl
node $wk_cctx = Call i64x1 a=1 b=$wk_z c=none
node $wk_ca4 = CallArg i64x1 a=$wk_z b=$wk_z
node $wk_cs = Call i64x1 a=5 b=$wk_cctx c=$wk_z
node $wk_ca5 = CallArg i64x1 a=$wk_z b=$wk_z
node $wk_ss = Call i64x1 a=5 b=$wk_sctx c=$wk_1
node $wk_hs = Call i64x1 a=32 b=$wk_cs c=$wk_ss
node $wk_hbad = CmpEq maskx1 a=$wk_hs b=$wk_1
node $wk_hnot = MaskNot maskx1 a=$wk_hbad b=0
node $wk_ifh = If i64x1 a=$wk_hnot b=0
node $wk_m1 = ConstI64 i64x1 const_i64=-1
node $wk_ret1 = Return i64x1 a=$wk_m1 b=0
node $wk_eh = End i64x1 a=0 b=0
# Encode masked WSS frame "wss-tls13-ok"
node $wk_mo = ConstI64 i64x1 const_i64={wss_msg_o}
node $wk_ml = ConstI64 i64x1 const_i64={wss_msg_l}
node $wk_i0 = LocalSet i64x1 a=1 b=$wk_z
node $wk_blk1 = Block i64x1 a=0 b=0
node $wk_lp1 = Loop i64x1 a=0 b=0
node $wk_i1 = LocalGet i64x1 a=1 b=0
node $wk_lt1 = CmpLt maskx1 a=$wk_i1 b=$wk_ml
node $wk_dn1 = MaskNot maskx1 a=$wk_lt1 b=0
node $wk_br1 = BrIf i64x1 a=$wk_dn1 b=1
node $wk_idx1 = Add i64x1 a=$wk_mo b=$wk_i1
node $wk_b1 = ConstDataLoad u8x1 a=0 b=$wk_idx1
node $wk_st1 = RegionStore u8x1 a=11 b=$wk_i1 c=$wk_b1
node $wk_i1n = Add i64x1 a=$wk_i1 b=$wk_1
node $wk_si1 = LocalSet i64x1 a=1 b=$wk_i1n
node $wk_ct1 = Br i64x1 a=0 b=0
node $wk_e11 = End i64x1 a=0 b=0
node $wk_e12 = End i64x1 a=0 b=0
node $wk_f = ConstI64 i64x1 const_i64=0x181
node $wk_mk = ConstI64 i64x1 const_i64=0x11223344
node $wk_ca6 = CallArg i64x1 a=$wk_ml b=$wk_mk
node $wk_flen = Call i64x1 a=22 b=$wk_f c=$wk_z
# Copy ws.tx -> tls.plain[0..flen), write_plain(cli), pump(cli->srv), read_plain(srv)
node $wk_i20 = LocalSet i64x1 a=1 b=$wk_z
node $wk_blk2 = Block i64x1 a=0 b=0
node $wk_lp2 = Loop i64x1 a=0 b=0
node $wk_i2 = LocalGet i64x1 a=1 b=0
node $wk_lt2 = CmpLt maskx1 a=$wk_i2 b=$wk_flen
node $wk_dn2 = MaskNot maskx1 a=$wk_lt2 b=0
node $wk_br2 = BrIf i64x1 a=$wk_dn2 b=1
node $wk_b2 = RegionLoad u8x1 a=10 b=$wk_i2
node $wk_st2 = RegionStore u8x1 a=2 b=$wk_i2 c=$wk_b2
node $wk_i2n = Add i64x1 a=$wk_i2 b=$wk_1
node $wk_si2 = LocalSet i64x1 a=1 b=$wk_i2n
node $wk_ct2 = Br i64x1 a=0 b=0
node $wk_e21 = End i64x1 a=0 b=0
node $wk_e22 = End i64x1 a=0 b=0
node $wk_ca7 = CallArg i64x1 a=$wk_flen b=none
node $wk_wr = Call i64x1 a=9 b=$wk_cs c=$wk_z
node $wk_pmp = Call i64x1 a=31 b=$wk_cs c=$wk_ss
node $wk_c4k = ConstI64 i64x1 const_i64=4096
node $wk_ca8 = CallArg i64x1 a=$wk_c4k b=none
node $wk_rd = Call i64x1 a=10 b=$wk_ss c=$wk_c4k
# Copy tls.plain[4096..4096+rd) -> ws.rx and decode
node $wk_i30 = LocalSet i64x1 a=1 b=$wk_z
node $wk_blk3 = Block i64x1 a=0 b=0
node $wk_lp3 = Loop i64x1 a=0 b=0
node $wk_i3 = LocalGet i64x1 a=1 b=0
node $wk_lt3 = CmpLt maskx1 a=$wk_i3 b=$wk_rd
node $wk_dn3 = MaskNot maskx1 a=$wk_lt3 b=0
node $wk_br3 = BrIf i64x1 a=$wk_dn3 b=1
node $wk_src3 = Add i64x1 a=$wk_c4k b=$wk_i3
node $wk_b3 = RegionLoad u8x1 a=2 b=$wk_src3
node $wk_st3 = RegionStore u8x1 a=9 b=$wk_i3 c=$wk_b3
node $wk_i3n = Add i64x1 a=$wk_i3 b=$wk_1
node $wk_si3 = LocalSet i64x1 a=1 b=$wk_i3n
node $wk_ct3 = Br i64x1 a=0 b=0
node $wk_e31 = End i64x1 a=0 b=0
node $wk_e32 = End i64x1 a=0 b=0
node $wk_ca9 = CallArg i64x1 a=$wk_z b=none
node $wk_dc = Call i64x1 a=23 b=$wk_z c=$wk_rd
node $wk_dpl = Call i64x1 a=24 b=none c=none
# Sum unmasked payload bytes
node $wk_i40 = LocalSet i64x1 a=1 b=$wk_z
node $wk_s40 = LocalSet i64x1 a=2 b=$wk_z
node $wk_blk4 = Block i64x1 a=0 b=0
node $wk_lp4 = Loop i64x1 a=0 b=0
node $wk_i4 = LocalGet i64x1 a=1 b=0
node $wk_lt4 = CmpLt maskx1 a=$wk_i4 b=$wk_dpl
node $wk_dn4 = MaskNot maskx1 a=$wk_lt4 b=0
node $wk_br4 = BrIf i64x1 a=$wk_dn4 b=1
node $wk_b4 = RegionLoad u8x1 a=11 b=$wk_i4
node $wk_bi4 = Cast i64x1 a=$wk_b4 b=0
node $wk_ac4 = LocalGet i64x1 a=2 b=0
node $wk_an4 = Add i64x1 a=$wk_ac4 b=$wk_bi4
node $wk_as4 = LocalSet i64x1 a=2 b=$wk_an4
node $wk_i4n = Add i64x1 a=$wk_i4 b=$wk_1
node $wk_si4 = LocalSet i64x1 a=1 b=$wk_i4n
node $wk_ct4 = Br i64x1 a=0 b=0
node $wk_e41 = End i64x1 a=0 b=0
node $wk_e42 = End i64x1 a=0 b=0
node $wk_sf1 = Call i64x1 a=12 b=$wk_cs c=none
node $wk_sf2 = Call i64x1 a=12 b=$wk_ss c=none
node $wk_cf1 = Call i64x1 a=4 b=$wk_cctx c=none
node $wk_cf2 = Call i64x1 a=4 b=$wk_sctx c=none
node $wk_sum = LocalGet i64x1 a=2 b=0
node $wk_end = End i64x1 a=$wk_sum b=1

# func 35: test::main()
node $fn_35 = Func i64x1 a=35 b=0
node $z = ConstI64 i64x1 const_i64=0
node $c1 = ConstI64 i64x1 const_i64=1
node $c2 = ConstI64 i64x1 const_i64=2
node $ti = Call i64x1 a=0 b=none c=none
node $hi = Call i64x1 a=13 b=none c=none
node $wi = Call i64x1 a=21 b=none c=none
node $ji = Call i64x1 a=25 b=none c=none

# Copy CA PEM path from std.io.in (slot 17) into tls.str[0..ca_len)
node $ca_len = RegionLen i64x1 a=17 b=0
node $ci0 = LocalSet i64x1 a=0 b=$z
node $cblk = Block i64x1 a=0 b=0
node $clp = Loop i64x1 a=0 b=0
node $ci = LocalGet i64x1 a=0 b=0
node $clt = CmpLt maskx1 a=$ci b=$ca_len
node $cdn = MaskNot maskx1 a=$clt b=0
node $cbr = BrIf i64x1 a=$cdn b=1
node $cb = RegionLoad u8x1 a=17 b=$ci
node $cst = RegionStore u8x1 a=3 b=$ci c=$cb
node $ci2 = Add i64x1 a=$ci b=$c1
node $csi = LocalSet i64x1 a=0 b=$ci2
node $cct = Br i64x1 a=0 b=0
node $ce1 = End i64x1 a=0 b=0
node $ce2 = End i64x1 a=0 b=0

# Setup valid client ctx (SSL_VERIFY_PEER + TEST_CA_CERT_PEM) and valid server ctx (DER)
node $cctx = Call i64x1 a=1 b=$c1 c=none
node $ca_lca = CallArg i64x1 a=$ca_len b=none
node $lca_rc = Call i64x1 a=2 b=$cctx c=$z
node $o0 = Call i64x1 a=33 b=$lca_rc c=none

node $sco = ConstI64 i64x1 const_i64={sc_o}
node $scl = ConstI64 i64x1 const_i64={sc_l}
node $ca_sc = CallArg i64x1 a=$z b=none
node $cp_sc = Call i64x1 a=29 b=$sco c=$scl
node $sko = ConstI64 i64x1 const_i64={sk_o}
node $skl = ConstI64 i64x1 const_i64={sk_l}
node $c2k = ConstI64 i64x1 const_i64=2048
node $ca_sk = CallArg i64x1 a=$c2k b=none
node $cp_sk = Call i64x1 a=29 b=$sko c=$skl
node $ca_sd = CallArg i64x1 a=$c2k b=$skl
node $sctx = Call i64x1 a=3 b=$z c=$scl

# Copy "localhost" to tls.str[1024..] and "evil.example" to tls.str[1100..]
node $c1024 = ConstI64 i64x1 const_i64=1024
node $hoko = ConstI64 i64x1 const_i64={h_ok_o}
node $hokl = ConstI64 i64x1 const_i64={h_ok_l}
node $ca_hok = CallArg i64x1 a=$c1024 b=none
node $cp_hok = Call i64x1 a=30 b=$hoko c=$hokl
node $c1100 = ConstI64 i64x1 const_i64=1100
node $hbdo = ConstI64 i64x1 const_i64={h_bad_o}
node $hbdl = ConstI64 i64x1 const_i64={h_bad_l}
node $ca_hbd = CallArg i64x1 a=$c1100 b=none
node $cp_hbd = Call i64x1 a=30 b=$hbdo c=$hbdl

# 1. Valid TLS 1.3 handshake with X.509 CA + SSL_set1_host("localhost")
node $ca_sn1 = CallArg i64x1 a=$c1024 b=$hokl
node $cs1 = Call i64x1 a=5 b=$cctx c=$z
node $ca_sn2 = CallArg i64x1 a=$z b=$z
node $ss1 = Call i64x1 a=5 b=$sctx c=$c1
node $hs1 = Call i64x1 a=32 b=$cs1 c=$ss1
node $o1 = Call i64x1 a=33 b=$hs1 c=none

# 2. HTTPS POST request -> encrypt (cli) -> pump -> decrypt (srv)
node $pordo = ConstI64 i64x1 const_i64={p_ord_o}
node $pordl = ConstI64 i64x1 const_i64={p_ord_l}
node $rbo = ConstI64 i64x1 const_i64={req_body_o}
node $rbl = ConstI64 i64x1 const_i64={req_body_l}
# Copy path into httpc.scratch[0..], host into httpc.scratch[64..], body into httpc.body[0..]
node $ri0 = LocalSet i64x1 a=0 b=$z
node $rblk1 = Block i64x1 a=0 b=0
node $rlp1 = Loop i64x1 a=0 b=0
node $ri1 = LocalGet i64x1 a=0 b=0
node $rlt1 = CmpLt maskx1 a=$ri1 b=$pordl
node $rdn1 = MaskNot maskx1 a=$rlt1 b=0
node $rbr1 = BrIf i64x1 a=$rdn1 b=1
node $ridx1 = Add i64x1 a=$pordo b=$ri1
node $rb1 = ConstDataLoad u8x1 a=0 b=$ridx1
node $rst1 = RegionStore u8x1 a=7 b=$ri1 c=$rb1
node $ri1n = Add i64x1 a=$ri1 b=$c1
node $rsi1 = LocalSet i64x1 a=0 b=$ri1n
node $rct1 = Br i64x1 a=0 b=0
node $re11 = End i64x1 a=0 b=0
node $re12 = End i64x1 a=0 b=0
node $c64 = ConstI64 i64x1 const_i64=64
node $ri20 = LocalSet i64x1 a=0 b=$z
node $rblk2 = Block i64x1 a=0 b=0
node $rlp2 = Loop i64x1 a=0 b=0
node $ri2 = LocalGet i64x1 a=0 b=0
node $rlt2 = CmpLt maskx1 a=$ri2 b=$hokl
node $rdn2 = MaskNot maskx1 a=$rlt2 b=0
node $rbr2 = BrIf i64x1 a=$rdn2 b=1
node $ridx2 = Add i64x1 a=$hoko b=$ri2
node $rb2 = ConstDataLoad u8x1 a=0 b=$ridx2
node $rdst2 = Add i64x1 a=$c64 b=$ri2
node $rst2 = RegionStore u8x1 a=7 b=$rdst2 c=$rb2
node $ri2n = Add i64x1 a=$ri2 b=$c1
node $rsi2 = LocalSet i64x1 a=0 b=$ri2n
node $rct2 = Br i64x1 a=0 b=0
node $re21 = End i64x1 a=0 b=0
node $re22 = End i64x1 a=0 b=0
node $ri30 = LocalSet i64x1 a=0 b=$z
node $rblk3 = Block i64x1 a=0 b=0
node $rlp3 = Loop i64x1 a=0 b=0
node $ri3 = LocalGet i64x1 a=0 b=0
node $rlt3 = CmpLt maskx1 a=$ri3 b=$rbl
node $rdn3 = MaskNot maskx1 a=$rlt3 b=0
node $rbr3 = BrIf i64x1 a=$rdn3 b=1
node $ridx3 = Add i64x1 a=$rbo b=$ri3
node $rb3 = ConstDataLoad u8x1 a=0 b=$ridx3
node $rst3 = RegionStore u8x1 a=6 b=$ri3 c=$rb3
node $ri3n = Add i64x1 a=$ri3 b=$c1
node $rsi3 = LocalSet i64x1 a=0 b=$ri3n
node $rct3 = Br i64x1 a=0 b=0
node $re31 = End i64x1 a=0 b=0
node $re32 = End i64x1 a=0 b=0
node $psp = Call i64x1 a=14 b=$z c=$pordl
node $hsp = Call i64x1 a=14 b=$c64 c=$hokl
node $ca_hb = CallArg i64x1 a=$hsp b=none
node $hb_rc = Call i64x1 a=15 b=$c2 c=$psp
node $ca_hf = CallArg i64x1 a=$c1 b=none
node $hreq_len = Call i64x1 a=16 b=$z c=$rbl
# Copy httpc.tx -> tls.plain[0..hreq_len), encrypt on client, pump to server, decrypt on server
node $ti0 = LocalSet i64x1 a=0 b=$z
node $tblk = Block i64x1 a=0 b=0
node $tlp = Loop i64x1 a=0 b=0
node $ti1 = LocalGet i64x1 a=0 b=0
node $tlt = CmpLt maskx1 a=$ti1 b=$hreq_len
node $tdn = MaskNot maskx1 a=$tlt b=0
node $tbr = BrIf i64x1 a=$tdn b=1
node $tb = RegionLoad u8x1 a=4 b=$ti1
node $tst = RegionStore u8x1 a=2 b=$ti1 c=$tb
node $ti2 = Add i64x1 a=$ti1 b=$c1
node $tsi = LocalSet i64x1 a=0 b=$ti2
node $tct = Br i64x1 a=0 b=0
node $te1 = End i64x1 a=0 b=0
node $te2 = End i64x1 a=0 b=0
node $ca_wp1 = CallArg i64x1 a=$hreq_len b=none
node $wp1 = Call i64x1 a=9 b=$cs1 c=$z
node $pmp1 = Call i64x1 a=31 b=$cs1 c=$ss1
node $c8k = ConstI64 i64x1 const_i64=8192
node $ca_rp1 = CallArg i64x1 a=$c8k b=none
node $rp1 = Call i64x1 a=10 b=$ss1 c=$c8k
node $o2 = Call i64x1 a=33 b=$hreq_len c=none
node $o3 = Call i64x1 a=33 b=$rp1 c=none

# 3. Server sends chunked HTTPS JSON response -> encrypt (srv) -> pump -> decrypt (cli) -> httpc + json_tape!
node $rso = ConstI64 i64x1 const_i64={resp_o}
node $rsl = ConstI64 i64x1 const_i64={resp_l}
node $ca_rsp = CallArg i64x1 a=$z b=none
node $cp_rsp = Call i64x1 a=29 b=$rso c=$rsl
node $ca_wp2 = CallArg i64x1 a=$rsl b=none
node $wp2 = Call i64x1 a=9 b=$ss1 c=$z
node $pmp2 = Call i64x1 a=31 b=$ss1 c=$cs1
node $ca_rp2 = CallArg i64x1 a=$c8k b=none
node $rp2 = Call i64x1 a=10 b=$cs1 c=$c8k
# Copy tls.plain[8192..8192+rp2) -> httpc.rx and parse chunked HTTP response
node $rr = Call i64x1 a=17 b=none c=none
node $ci4 = LocalSet i64x1 a=0 b=$z
node $blk4 = Block i64x1 a=0 b=0
node $lp4 = Loop i64x1 a=0 b=0
node $i4 = LocalGet i64x1 a=0 b=0
node $lt4 = CmpLt maskx1 a=$i4 b=$rp2
node $dn4 = MaskNot maskx1 a=$lt4 b=0
node $br4 = BrIf i64x1 a=$dn4 b=1
node $s4 = Add i64x1 a=$c8k b=$i4
node $b4 = RegionLoad u8x1 a=2 b=$s4
node $st4 = RegionStore u8x1 a=5 b=$i4 c=$b4
node $i4n = Add i64x1 a=$i4 b=$c1
node $si4 = LocalSet i64x1 a=0 b=$i4n
node $ct4 = Br i64x1 a=0 b=0
node $e41 = End i64x1 a=0 b=0
node $e42 = End i64x1 a=0 b=0
node $hc_rc = Call i64x1 a=18 b=$rp2 c=$z
node $hc_st = Call i64x1 a=19 b=none c=none
node $hc_bl = Call i64x1 a=20 b=none c=none
node $o4 = Call i64x1 a=33 b=$hc_st c=none
# Copy decoded httpc.body -> json.src, parse, read "order_id" == 9001
node $rn_js = RegionNew u8x1 a=13 b=$hc_bl
node $ci5 = LocalSet i64x1 a=0 b=$z
node $blk5 = Block i64x1 a=0 b=0
node $lp5 = Loop i64x1 a=0 b=0
node $i5 = LocalGet i64x1 a=0 b=0
node $lt5 = CmpLt maskx1 a=$i5 b=$hc_bl
node $dn5 = MaskNot maskx1 a=$lt5 b=0
node $br5 = BrIf i64x1 a=$dn5 b=1
node $b5 = RegionLoad u8x1 a=6 b=$i5
node $st5 = RegionStore u8x1 a=13 b=$i5 c=$b5
node $i5n = Add i64x1 a=$i5 b=$c1
node $si5 = LocalSet i64x1 a=0 b=$i5n
node $ct5 = Br i64x1 a=0 b=0
node $e51 = End i64x1 a=0 b=0
node $e52 = End i64x1 a=0 b=0
node $jp_rc = Call i64x1 a=26 b=$hc_bl c=none
node $koido = ConstI64 i64x1 const_i64={k_oid_o}
node $koidl = ConstI64 i64x1 const_i64={k_oid_l}
node $ci6 = LocalSet i64x1 a=0 b=$z
node $blk6 = Block i64x1 a=0 b=0
node $lp6 = Loop i64x1 a=0 b=0
node $i6 = LocalGet i64x1 a=0 b=0
node $lt6 = CmpLt maskx1 a=$i6 b=$koidl
node $dn6 = MaskNot maskx1 a=$lt6 b=0
node $br6 = BrIf i64x1 a=$dn6 b=1
node $idx6 = Add i64x1 a=$koido b=$i6
node $b6 = ConstDataLoad u8x1 a=0 b=$idx6
node $st6 = RegionStore u8x1 a=16 b=$i6 c=$b6
node $i6n = Add i64x1 a=$i6 b=$c1
node $si6 = LocalSet i64x1 a=0 b=$i6n
node $ct6 = Br i64x1 a=0 b=0
node $e61 = End i64x1 a=0 b=0
node $e62 = End i64x1 a=0 b=0
node $ca_fk = CallArg i64x1 a=$koidl b=none
node $v_oid = Call i64x1 a=27 b=$z c=$z
node $oid_val = Call i64x1 a=28 b=$v_oid c=none
node $o5 = Call i64x1 a=33 b=$oid_val c=none

# 4. WSS masked RFC 6455 TEXT frame over the same TLS 1.3 session
node $wmo = ConstI64 i64x1 const_i64={wss_msg_o}
node $wml = ConstI64 i64x1 const_i64={wss_msg_l}
node $ci7 = LocalSet i64x1 a=0 b=$z
node $blk7 = Block i64x1 a=0 b=0
node $lp7 = Loop i64x1 a=0 b=0
node $i7 = LocalGet i64x1 a=0 b=0
node $lt7 = CmpLt maskx1 a=$i7 b=$wml
node $dn7 = MaskNot maskx1 a=$lt7 b=0
node $br7 = BrIf i64x1 a=$dn7 b=1
node $idx7 = Add i64x1 a=$wmo b=$i7
node $b7 = ConstDataLoad u8x1 a=0 b=$idx7
node $st7 = RegionStore u8x1 a=11 b=$i7 c=$b7
node $i7n = Add i64x1 a=$i7 b=$c1
node $si7 = LocalSet i64x1 a=0 b=$i7n
node $ct7 = Br i64x1 a=0 b=0
node $e71 = End i64x1 a=0 b=0
node $e72 = End i64x1 a=0 b=0
node $ws_flg = ConstI64 i64x1 const_i64=0x181
node $ws_mk = ConstI64 i64x1 const_i64=0xDEADBEEF
node $ca_we = CallArg i64x1 a=$wml b=$ws_mk
node $wfl = Call i64x1 a=22 b=$ws_flg c=$z
node $ci8 = LocalSet i64x1 a=0 b=$z
node $blk8 = Block i64x1 a=0 b=0
node $lp8 = Loop i64x1 a=0 b=0
node $i8 = LocalGet i64x1 a=0 b=0
node $lt8 = CmpLt maskx1 a=$i8 b=$wfl
node $dn8 = MaskNot maskx1 a=$lt8 b=0
node $br8 = BrIf i64x1 a=$dn8 b=1
node $b8 = RegionLoad u8x1 a=10 b=$i8
node $st8 = RegionStore u8x1 a=2 b=$i8 c=$b8
node $i8n = Add i64x1 a=$i8 b=$c1
node $si8 = LocalSet i64x1 a=0 b=$i8n
node $ct8 = Br i64x1 a=0 b=0
node $e81 = End i64x1 a=0 b=0
node $e82 = End i64x1 a=0 b=0
node $ca_wp3 = CallArg i64x1 a=$wfl b=none
node $wp3 = Call i64x1 a=9 b=$cs1 c=$z
node $pmp3 = Call i64x1 a=31 b=$cs1 c=$ss1
node $ca_rp3 = CallArg i64x1 a=$c8k b=none
node $rp3 = Call i64x1 a=10 b=$ss1 c=$c8k
node $ci9 = LocalSet i64x1 a=0 b=$z
node $blk9 = Block i64x1 a=0 b=0
node $lp9 = Loop i64x1 a=0 b=0
node $i9 = LocalGet i64x1 a=0 b=0
node $lt9 = CmpLt maskx1 a=$i9 b=$rp3
node $dn9 = MaskNot maskx1 a=$lt9 b=0
node $br9 = BrIf i64x1 a=$dn9 b=1
node $s9 = Add i64x1 a=$c8k b=$i9
node $b9 = RegionLoad u8x1 a=2 b=$s9
node $st9 = RegionStore u8x1 a=9 b=$i9 c=$b9
node $i9n = Add i64x1 a=$i9 b=$c1
node $si9 = LocalSet i64x1 a=0 b=$i9n
node $ct9 = Br i64x1 a=0 b=0
node $e91 = End i64x1 a=0 b=0
node $e92 = End i64x1 a=0 b=0
node $ca_wd = CallArg i64x1 a=$z b=none
node $wd_rc = Call i64x1 a=23 b=$z c=$rp3
node $wd_pl = Call i64x1 a=24 b=none c=none
node $o6 = Call i64x1 a=33 b=$wd_pl c=none
# Clean TLS shutdown & session free
node $sh1 = Call i64x1 a=11 b=$cs1 c=none
node $pmpsh = Call i64x1 a=31 b=$cs1 c=$ss1
node $sh2 = Call i64x1 a=11 b=$ss1 c=none
node $sf1 = Call i64x1 a=12 b=$cs1 c=none
node $sf2 = Call i64x1 a=12 b=$ss1 c=none

# 5. Negative cert test A: Untrusted self-signed server cert -> MUST fail closed (< 0)
node $uco = ConstI64 i64x1 const_i64={uc_o}
node $ucl = ConstI64 i64x1 const_i64={uc_l}
node $ca_uc = CallArg i64x1 a=$z b=none
node $cp_uc = Call i64x1 a=29 b=$uco c=$ucl
node $uko = ConstI64 i64x1 const_i64={uk_o}
node $ukl = ConstI64 i64x1 const_i64={uk_l}
node $ca_uk = CallArg i64x1 a=$c2k b=none
node $cp_uk = Call i64x1 a=29 b=$uko c=$ukl
node $ca_usd = CallArg i64x1 a=$c2k b=$ukl
node $uctx = Call i64x1 a=3 b=$z c=$ucl
node $ca_sn3 = CallArg i64x1 a=$c1024 b=$hokl
node $cs2 = Call i64x1 a=5 b=$cctx c=$z
node $ca_sn4 = CallArg i64x1 a=$z b=$z
node $ss2 = Call i64x1 a=5 b=$uctx c=$c1
node $hs_untrusted = Call i64x1 a=32 b=$cs2 c=$ss2
node $o7 = Call i64x1 a=33 b=$hs_untrusted c=none
node $sf3 = Call i64x1 a=12 b=$cs2 c=none
node $sf4 = Call i64x1 a=12 b=$ss2 c=none
node $cf_u = Call i64x1 a=4 b=$uctx c=none

# 6. Negative cert test B: Trusted cert but wrong hostname ("evil.example") -> MUST fail closed (< 0)
node $ca_sn5 = CallArg i64x1 a=$c1100 b=$hbdl
node $cs3 = Call i64x1 a=5 b=$cctx c=$z
node $ca_sn6 = CallArg i64x1 a=$z b=$z
node $ss3 = Call i64x1 a=5 b=$sctx c=$c1
node $hs_badhost = Call i64x1 a=32 b=$cs3 c=$ss3
node $o8 = Call i64x1 a=33 b=$hs_badhost c=none
node $sf5 = Call i64x1 a=12 b=$cs3 c=none
node $sf6 = Call i64x1 a=12 b=$ss3 c=none
node $cf_c = Call i64x1 a=4 b=$cctx c=none
node $cf_s = Call i64x1 a=4 b=$sctx c=none

# 7. TaskSpawn worker-thread TLS 1.3 + encrypted WSS round-trip (`RLFF` v2 `worker_safe=true`)!
node $th = TaskSpawn i64x1 a=34 b=$c1 c=none
node $w_sum = TaskJoin i64x1 a=$th b=0
node $o9 = Call i64x1 a=33 b=$w_sum c=none
node $end_m = End i64x1 a=$z b=1
output $fn_35
"#
    );

    let full_driver = format!("{driver_rls}{driver_tail}");
    let driver_mod = assemble_rls(&full_driver).map_err(|e| format!("assemble tls driver: {e}"))?;
    let linked = link_modules(
        &[tls_mod, httpc_mod, ws_mod, json_mod, driver_mod],
        &LinkOptions {
            entry_export: Some("test::main".to_owned()),
            capability_mask: Some(CAP_FFI | CAP_TASK | CAP_DIVERGE),
        },
    )
    .map_err(|e| format!("link tls+httpc+ws+json: {e:?}"))?
    .program;

    let _ = verify_program(&linked).map_err(|d| format!("verify linked tls program: {d:?}"))?;

    // Cross-compile to all 4 OS/arch targets and verify SONAME mappings in the emitted images!
    for tgt in [
        AotTarget::X86_64Linux,
        AotTarget::AArch64Linux,
        AotTarget::AArch64Macos,
        AotTarget::X86_64Windows,
    ] {
        let (bin, _rep) = compile_to_elf64_bytes_for_target(&linked, tgt)
            .map_err(|e| format!("compile tls linked for {tgt:?}: {e:?}"))?;
        let contains_ascii = |needle: &[u8]| bin.windows(needle.len()).any(|w| w == needle);
        match tgt {
            AotTarget::X86_64Linux | AotTarget::AArch64Linux => {
                assert!(
                    contains_ascii(b"libssl.so.3"),
                    "{tgt:?} missing libssl.so.3"
                );
                assert!(
                    contains_ascii(b"libcrypto.so.3"),
                    "{tgt:?} missing libcrypto.so.3"
                );
            }
            AotTarget::AArch64Macos => {
                assert!(
                    contains_ascii(b"@rpath/libssl.3.dylib"),
                    "macOS missing @rpath/libssl.3.dylib"
                );
                assert!(
                    contains_ascii(b"@rpath/libcrypto.3.dylib"),
                    "macOS missing @rpath/libcrypto.3.dylib"
                );
            }
            AotTarget::X86_64Windows => {
                assert!(
                    contains_ascii(b"libssl-3-x64.dll"),
                    "Windows missing libssl-3-x64.dll"
                );
                assert!(
                    contains_ascii(b"libcrypto-3-x64.dll"),
                    "Windows missing libcrypto-3-x64.dll"
                );
            }
        }
    }

    // Live execution across Tier 0 (out-of-process Tier0FfiBridge) == Native AOT!
    let out = run_tier0_and_aot_parity(&linked, ca_path_str.as_bytes(), "tls_https_wss")?;
    let vals = decode_i64_le_vec(&out)?;
    let v = |i: usize| -> Result<i64, String> {
        vals.get(i)
            .copied()
            .ok_or_else(|| format!("missing tls result {i}"))
    };

    let expected_wss_sum: i64 = b"wss-tls13-ok".iter().map(|&b| i64::from(b)).sum();
    assert_eq!(v(0)?, 0, "tls::ctx_load_ca_file must succeed (0)");
    assert_eq!(
        v(1)?,
        1,
        "valid TLS 1.3 handshake with CA + localhost SAN must succeed (1)"
    );
    assert!(v(2)? > 50, "HTTPS POST wire length must be > 50");
    assert_eq!(
        v(3)?,
        v(2)?,
        "server decrypted HTTPS POST length must match client plaintext length"
    );
    assert_eq!(
        v(4)?,
        200,
        "client parsed decrypted HTTPS chunked status must be 200"
    );
    assert_eq!(
        v(5)?,
        9001,
        "client json_tape order_id from decrypted HTTPS chunked body must be 9001"
    );
    assert_eq!(
        v(6)?,
        12,
        "server unmasked WSS payload len over TLS 1.3 must be 12"
    );
    assert!(
        v(7)? < 0,
        "untrusted self-signed server cert MUST fail closed (< 0)"
    );
    assert!(
        v(8)? < 0,
        "mismatched X.509 hostname (evil.example) MUST fail closed (< 0)"
    );
    assert_eq!(
        v(9)?,
        expected_wss_sum,
        "TaskSpawn worker-thread TLS 1.3 + WSS checksum mismatch"
    );

    Ok(())
}
