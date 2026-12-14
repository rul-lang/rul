//! Issue #86 (`gh-86-stdlib-codecs-and-buffer-caps`):
//! - AC-1: `stdlib/hex.rls`, `stdlib/base64.rls`, and `stdlib/sha256.rls` (`CAP_NONE`, zero new
//!   opcodes, `Plain` `lo=0` regions, 2-level bounded `LoopBound`), RFC 4648 / FIPS 180-4 /
//!   RFC 4231 test vectors + adversarial fail-closed cases across `Tier 0 == AOT`.
//! - AC-2: `rul-mcp` embedding of all 16 stdlib modules, `MAX_MCP_STDLIB_MODULES == 32`,
//!   `rul_link_modules` (`"stdlib": ["hex", "base64", "sha256"]`) for both standalone executables
//!   and Section 5d `RLFX` shared libraries.
//! - AC-3: Lifted buffer ceilings in `stdlib/sqlite_stmt.rls` (`1 MiB` SQL / `64 MiB` auto-growing
//!   buf), `stdlib/http_client.rls` (`64 MiB` body + `httpc::set_max_body`), and
//!   `stdlib/ws_frame.rls` (`64 MiB` payload + `ws::set_max_payload`) with zero upfront RAM bloat
//!   and `Tier 0 == AOT` equivalence on `> 64 KiB` SQLite and `> 1 MiB` HTTP/WS payloads.

use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::aot::{
    compile_rl_to_executable, run_compiled_executable_with_io, run_compiled_structured_executable,
};
use crate::bytecode::{
    ProofEntry, ProofRuleKind, RegionRole, RulProgram, CAP_NONE, MAX_SECTION_ITEMS, RUL_ABI_OK,
};
use crate::diagnostics::escape_json_string;
use crate::engine::{
    execute_tier0_export_call, execute_tier0_with_io, RuntimeValue, Tier0ExportArg, Tier0IoEnv,
};
use crate::linker::{link_modules, LinkOptions};
use crate::mcp::{RulMcpServer, MAX_MCP_STDLIB_MODULES};
use crate::mcp_catalog::{
    stdlib_module_source, STDLIB_BASE64_RLS, STDLIB_HEX_RLS, STDLIB_MODULES, STDLIB_SHA256_RLS,
};
use crate::suite10::load_rl_file;
use crate::transpiler::assemble_rls;
use crate::verifier::{verify_module, verify_program, verify_shared_library};

static CODEC_TEST_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempFileGuard(PathBuf);

impl TempFileGuard {
    fn new(tag: &str, ext: &str) -> Self {
        let seq = CODEC_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        Self(
            std::env::temp_dir().join(format!("rul_gh86_{tag}_{}_{seq}.{ext}", std::process::id())),
        )
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn scalar_bits(rv: &RuntimeValue) -> Result<u64, String> {
    match rv {
        RuntimeValue::Scalar(v) => Ok(v.to_bits()),
        RuntimeValue::TypedScalar(ts) => Ok(ts.bits),
        other => Err(format!("expected scalar runtime value, got {other:?}")),
    }
}

fn assert_cap_none_plain_lo0_bounded(prog: &RulProgram, name: &str) -> Result<(), String> {
    if prog.capability_mask != CAP_NONE {
        return Err(format!(
            "{name}: expected CAP_NONE (0x0), got {:#x}",
            prog.capability_mask
        ));
    }
    if !prog.ffi_meta.is_empty() {
        return Err(format!("{name}: must declare zero FFI imports"));
    }
    for (idx, p) in prog.proofs.iter().enumerate() {
        if p.rule_kind == ProofRuleKind::RegionDecl {
            let (_elem, role) = ProofEntry::decode_region_decl_witness(p.witness_node)
                .ok_or_else(|| format!("{name}: invalid RegionDecl witness at proof #{idx}"))?;
            if role != RegionRole::Plain || p.bound_lo != 0 {
                return Err(format!(
                    "{name}: proof #{idx} region_decl must be Plain with lo=0, got role={role:?} lo={}",
                    p.bound_lo
                ));
            }
        }
        if p.rule_kind == ProofRuleKind::LoopBound
            && (p.bound_hi == 0 || p.bound_hi > MAX_SECTION_ITEMS)
        {
            return Err(format!(
                "{name}: proof #{idx} LoopBound hi={} out of 1..={MAX_SECTION_ITEMS}",
                p.bound_hi
            ));
        }
    }
    Ok(())
}

fn run_tier0_stdout(prog: &RulProgram, tag: &str) -> Result<(u64, Vec<u8>), String> {
    let res = execute_tier0_with_io(
        prog,
        &[],
        &Tier0IoEnv {
            args: &[],
            stdin: &[],
            cwd: None,
        },
    )
    .map_err(|e| format!("{tag}: Tier 0 failed: {e}"))?;
    if res.exit_code != 0 {
        return Err(format!("{tag}: Tier 0 exit_code {} != 0", res.exit_code));
    }
    let rep = res
        .report
        .ok_or_else(|| format!("{tag}: missing Tier 0 report"))?;
    Ok((
        scalar_bits(&rep.output)?,
        rep.output_bytes.unwrap_or_default(),
    ))
}

fn run_aot_stdout(prog: &RulProgram, tag: &str) -> Result<Vec<u8>, String> {
    let exe = TempFileGuard::new(tag, "elf");
    compile_rl_to_executable(prog, &exe.0)
        .map_err(|e| format!("{tag}: AOT compile failed: {e}"))?;
    let res = run_compiled_executable_with_io(&exe.0, &[], &[], None)
        .map_err(|e| format!("{tag}: AOT exec failed: {e}"))?;
    if res.exit_code != 0 {
        return Err(format!("{tag}: AOT exit_code {} != 0", res.exit_code));
    }
    Ok(res.stdout)
}

fn run_aot_i64(prog: &RulProgram, tag: &str) -> Result<u64, String> {
    let exe = TempFileGuard::new(tag, "elf");
    compile_rl_to_executable(prog, &exe.0)
        .map_err(|e| format!("{tag}: AOT compile failed: {e}"))?;
    let out = run_compiled_structured_executable(&exe.0, &[])
        .map_err(|e| format!("{tag}: AOT exec failed: {e}"))?;
    let bytes: [u8; 8] = out
        .get(..8)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| format!("{tag}: AOT stdout too short ({} B)", out.len()))?;
    Ok(u64::from_le_bytes(bytes))
}

fn bytes_to_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        let _ = write!(s, "{b:02x}");
    }
    s
}

/// Emits `.rls` assertion returning `fail_code` early if `got != want`.
fn rls_assert_eq(tag: &str, got: &str, want: i64, fail_code: i64) -> String {
    format!(
        "node ${tag}_w = ConstI64 i64x1 const_i64={want}\n\
         node ${tag}_fc = ConstI64 i64x1 const_i64={fail_code}\n\
         node ${tag}_eq = CmpEq maskx1 a={got} b=${tag}_w\n\
         node ${tag}_ne = MaskNot maskx1 a=${tag}_eq b=0\n\
         node ${tag}_if = If i64x1 a=${tag}_ne b=0\n\
         node ${tag}_ret = Return i64x1 a=${tag}_fc b=0\n\
         node ${tag}_end = End i64x1 a=0 b=0\n"
    )
}

/// Emits `.rls` assertion returning `fail_code` early if `got >= 0` (must be negative).
fn rls_assert_neg(tag: &str, got: &str, fail_code: i64) -> String {
    format!(
        "node ${tag}_z = ConstI64 i64x1 const_i64=0\n\
         node ${tag}_fc = ConstI64 i64x1 const_i64={fail_code}\n\
         node ${tag}_lt = CmpLt maskx1 a={got} b=${tag}_z\n\
         node ${tag}_ge = MaskNot maskx1 a=${tag}_lt b=0\n\
         node ${tag}_if = If i64x1 a=${tag}_ge b=0\n\
         node ${tag}_ret = Return i64x1 a=${tag}_fc b=0\n\
         node ${tag}_end = End i64x1 a=0 b=0\n"
    )
}

struct BlobPack {
    bytes: Vec<u8>,
}

impl BlobPack {
    const fn new() -> Self {
        Self { bytes: Vec::new() }
    }

    fn push(&mut self, data: &[u8]) -> (usize, usize) {
        let off = self.bytes.len();
        self.bytes.extend_from_slice(data);
        (off, data.len())
    }
}

// ============================================================================
// AC-1: stdlib/hex.rls, stdlib/base64.rls, stdlib/sha256.rls (RFC vectors +
//       adversarial fail-closed checks + auto-grow, Tier 0 == AOT)
// ============================================================================

#[test]
fn stdlib_hex_base64_sha256_rfc_vectors_and_adversarial_tier0_vs_aot() -> Result<(), String> {
    let hex_src = stdlib_module_source("hex").ok_or("missing embedded hex")?;
    let b64_src = stdlib_module_source("base64").ok_or("missing embedded base64")?;
    let sha_src = stdlib_module_source("sha256").ok_or("missing embedded sha256")?;
    assert_eq!(hex_src, STDLIB_HEX_RLS);
    assert_eq!(b64_src, STDLIB_BASE64_RLS);
    assert_eq!(sha_src, STDLIB_SHA256_RLS);

    let hex_mod = assemble_rls(hex_src).map_err(|e| format!("assemble hex: {e}"))?;
    let b64_mod = assemble_rls(b64_src).map_err(|e| format!("assemble base64: {e}"))?;
    let sha_mod = assemble_rls(sha_src).map_err(|e| format!("assemble sha256: {e}"))?;

    assert_cap_none_plain_lo0_bounded(&hex_mod, "hex")?;
    assert_cap_none_plain_lo0_bounded(&b64_mod, "base64")?;
    assert_cap_none_plain_lo0_bounded(&sha_mod, "sha256")?;

    let _ = verify_module(&hex_mod).map_err(|d| format!("verify_module hex: {d}"))?;
    let _ = verify_module(&b64_mod).map_err(|d| format!("verify_module base64: {d}"))?;
    let _ = verify_module(&sha_mod).map_err(|d| format!("verify_module sha256: {d}"))?;

    // Pack all test inputs into data seg 0 and record expected stdout bytes!
    let mut pack = BlobPack::new();
    let mut expected_out: Vec<u8> = Vec::new();

    // --- Hex inputs ---
    let h_empty = pack.push(b"");
    let h_f = pack.push(b"f");
    let h_fo = pack.push(b"fo");
    let h_foobar = pack.push(b"foobar");
    let h_bin_bytes: [u8; 9] = [0x00, 0x01, 0x7F, 0x80, 0xDE, 0xAD, 0xBE, 0xEF, 0xFF];
    let h_bin = pack.push(&h_bin_bytes);
    let h_mixed = pack.push(b"DeAdBeEf");
    let h_odd = pack.push(b"abc");
    let h_bad1 = pack.push(b"0g");
    let h_bad2 = pack.push(b" 0");

    // --- Base64 inputs ---
    let b_empty = pack.push(b"");
    let b_f = pack.push(b"f");
    let b_fo = pack.push(b"fo");
    let b_foo = pack.push(b"foo");
    let b_foob = pack.push(b"foob");
    let b_fooba = pack.push(b"fooba");
    let b_foobar = pack.push(b"foobar");
    let b_url_bytes: [u8; 4] = [0xFB, 0xEF, 0xBE, 0xFF];
    let b_url_in = pack.push(&b_url_bytes);
    let b_unpad_f = pack.push(b"Zg");
    let b_unpad_fo = pack.push(b"Zm8");
    let b_pad_url = pack.push(b"--_-_w==");
    let b_unpad_url = pack.push(b"--_-_w");
    // Adversarial base64 inputs
    let b_bad_len1 = pack.push(b"A");
    let b_bad_len5 = pack.push(b"AAAAA");
    let b_bad_std_urlchar = pack.push(b"A-AA");
    let b_bad_url_stdchar = pack.push(b"A+AA");
    let b_bad_eq_pos0 = pack.push(b"=AAA");
    let b_bad_eq_pos1 = pack.push(b"A=AA");
    let b_bad_eq_pos2 = pack.push(b"AA=A");
    let b_bad_eq_all = pack.push(b"====");
    let b_bad_eq_mid = pack.push(b"Zg==AAAA");
    let b_bad_eq_len3 = pack.push(b"Zg=");
    let b_bad_trail2 = pack.push(b"Zh=="); // 'h' = 33 (low 4 bits = 1 != 0)
    let b_bad_trail2_u = pack.push(b"Zh");
    let b_bad_trail3 = pack.push(b"Zm9="); // '9' = 61 (low 2 bits = 1 != 0)
    let b_bad_trail3_u = pack.push(b"Zm9");

    // --- SHA-256 & HMAC-SHA256 inputs ---
    let s_empty = pack.push(b"");
    let s_abc = pack.push(b"abc");
    let s_56 = pack.push(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq");
    let s_55a = pack.push(&[b'a'; 55]);
    let s_64a = pack.push(&[b'a'; 64]);
    let s_1000a = pack.push(&[b'a'; 1000]);

    let k_empty_msg = pack.push(b"key");
    let k_tc1 = pack.push(&[0x0bu8; 20]);
    let m_tc1 = pack.push(b"Hi There");
    let k_tc2 = pack.push(b"Jefe");
    let m_tc2 = pack.push(b"what do ya want for nothing?");
    let k_tc3 = pack.push(&[0xaau8; 20]);
    let m_tc3 = pack.push(&[0xddu8; 50]);
    let k_tc4_vec: Vec<u8> = (1u8..=25u8).collect();
    let k_tc4 = pack.push(&k_tc4_vec);
    let m_tc4 = pack.push(&[0xcdu8; 50]);
    let k_tc67 = pack.push(&[0xaau8; 131]);
    let m_tc6 = pack.push(b"Test Using Larger Than Block-Size Key - Hash Key First");
    let m_tc7 = pack.push(
        b"This is a test using a larger than block-size key and a larger than block-size data. The key needs to be hashed before being used by the HMAC algorithm.",
    );

    let seg0_hex = bytes_to_hex(&pack.bytes);

    let mut body = String::new();
    let mut seq = 0usize;
    let mut next_id = |prefix: &str| {
        seq += 1;
        format!("{prefix}_{seq}")
    };

    // Helper calls:
    // Local helper funcs in caller:
    //   14: copy_seg_to_hex_in(soff, len) -> len
    //   15: copy_seg_to_b64_in(soff, len) -> len
    //   16: copy_seg_to_sha_msg(soff, len) -> len
    //   17: copy_seg_to_sha_key(soff, len) -> len
    //   18: append_hex_out(off, len) -> new_out_len
    //   19: append_b64_out(off, len) -> new_out_len
    //   20: append_sha_out(off, len) -> new_out_len
    //   21: copy_hex_out_to_in(len) -> len
    //   22: copy_b64_out_to_in(len) -> len
    //   23: app::main() -> 0

    // 1. Initialize all 3 codec modules
    let _ = writeln!(body, "node $i_hex = Call i64x1 a=0 b=none c=none");
    let _ = writeln!(body, "node $i_b64 = Call i64x1 a=4 b=none c=none");
    let _ = writeln!(body, "node $i_sha = Call i64x1 a=9 b=none c=none");

    // 2. Hex RFC 4648 vectors + binary + mixed-case decode
    for ((off, len), exp_lo, exp_hi) in [
        (h_empty, "", ""),
        (h_f, "66", "66"),
        (h_fo, "666f", "666F"),
        (h_foobar, "666f6f626172", "666F6F626172"),
        (h_bin, "00017f80deadbeefff", "00017F80DEADBEEFFF"),
    ] {
        let t = next_id("hx");
        let _ = writeln!(
            body,
            "node ${t}_o = ConstI64 i64x1 const_i64={off}\n\
             node ${t}_l = ConstI64 i64x1 const_i64={len}\n\
             node ${t}_cp = Call i64x1 a=14 b=${t}_o c=${t}_l\n\
             node ${t}_ca1 = CallArg i64x1 a=$c0 b=none\n\
             node ${t}_el = Call i64x1 a=1 b=$c0 c=${t}_l\n\
             {chk_el}\
             node ${t}_ap1 = Call i64x1 a=18 b=$c0 c=${t}_el\n\
             node ${t}_ca2 = CallArg i64x1 a=$c0 b=none\n\
             node ${t}_eh = Call i64x1 a=2 b=$c0 c=${t}_l\n\
             {chk_eh}\
             node ${t}_ap2 = Call i64x1 a=18 b=$c0 c=${t}_eh\n\
             node ${t}_mv = Call i64x1 a=21 b=${t}_eh c=none\n\
             node ${t}_ca3 = CallArg i64x1 a=$c0 b=none\n\
             node ${t}_dc = Call i64x1 a=3 b=$c0 c=${t}_eh\n\
             {chk_dc}\
             node ${t}_ap3 = Call i64x1 a=18 b=$c0 c=${t}_dc",
            chk_el = rls_assert_eq(
                &format!("{t}_elc"),
                &format!("${t}_el"),
                (len * 2) as i64,
                101
            ),
            chk_eh = rls_assert_eq(
                &format!("{t}_ehc"),
                &format!("${t}_eh"),
                (len * 2) as i64,
                102
            ),
            chk_dc = rls_assert_eq(&format!("{t}_dcc"), &format!("${t}_dc"), len as i64, 103),
        );
        expected_out.extend_from_slice(exp_lo.as_bytes());
        expected_out.extend_from_slice(exp_hi.as_bytes());
        expected_out.extend_from_slice(pack.bytes.get(off..off + len).unwrap_or(&[]));
    }

    // Mixed-case hex decode ("DeAdBeEf" -> 0xDEADBEEF)
    {
        let (off, len) = h_mixed;
        let _ = writeln!(
            body,
            "node $hm_o = ConstI64 i64x1 const_i64={off}\n\
             node $hm_l = ConstI64 i64x1 const_i64={len}\n\
             node $hm_cp = Call i64x1 a=14 b=$hm_o c=$hm_l\n\
             node $hm_ca = CallArg i64x1 a=$c0 b=none\n\
             node $hm_dc = Call i64x1 a=3 b=$c0 c=$hm_l\n\
             {}\
             node $hm_ap = Call i64x1 a=18 b=$c0 c=$hm_dc",
            rls_assert_eq("hm_c", "$hm_dc", 4, 104),
        );
        expected_out.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
    }

    // Hex auto-grow test: grow hex.in to 5000 B, fill pattern, encode -> 10000 B (grows hex.out > 4096), decode -> 5000 B, check byte 0 and byte 4999
    let _ = writeln!(
        body,
        "node $hg_cur = RegionLen i64x1 a=0 b=0\n\
         node $hg_5k = ConstI64 i64x1 const_i64=5000\n\
         node $hg_d = Sub i64x1 a=$hg_5k b=$hg_cur\n\
         node $hg_g = RegionGrow i64x1 a=0 b=$hg_d\n\
         node $hg_b0 = ConstI64 i64x1 const_i64=171\n\
         node $hg_b0u = Cast u8x1 a=$hg_b0 b=0\n\
         node $hg_s0 = RegionStore u8x1 a=0 b=$c0 c=$hg_b0u\n\
         node $hg_4999 = ConstI64 i64x1 const_i64=4999\n\
         node $hg_b1 = ConstI64 i64x1 const_i64=205\n\
         node $hg_b1u = Cast u8x1 a=$hg_b1 b=0\n\
         node $hg_s1 = RegionStore u8x1 a=0 b=$hg_4999 c=$hg_b1u\n\
         node $hg_ca1 = CallArg i64x1 a=$c0 b=none\n\
         node $hg_enc = Call i64x1 a=1 b=$c0 c=$hg_5k\n\
         {}\
         node $hg_outlen = RegionLen i64x1 a=1 b=0\n\
         node $hg_c10k = ConstI64 i64x1 const_i64=10000\n\
         node $hg_lt10k = CmpLt maskx1 a=$hg_outlen b=$hg_c10k\n\
         node $hg_if10k = If i64x1 a=$hg_lt10k b=0\n\
         node $hg_f10k = ConstI64 i64x1 const_i64=106\n\
         node $hg_r10k = Return i64x1 a=$hg_f10k b=0\n\
         node $hg_e10k = End i64x1 a=0 b=0\n\
         node $hg_mv = Call i64x1 a=21 b=$hg_enc c=none\n\
         node $hg_ca2 = CallArg i64x1 a=$c0 b=none\n\
         node $hg_dec = Call i64x1 a=3 b=$c0 c=$hg_enc\n\
         {}\
         node $hg_chk0 = RegionLoad u8x1 a=1 b=$c0\n\
         node $hg_chk0i = Cast i64x1 a=$hg_chk0 b=0\n\
         {}\
         node $hg_chk1 = RegionLoad u8x1 a=1 b=$hg_4999\n\
         node $hg_chk1i = Cast i64x1 a=$hg_chk1 b=0\n\
         {}",
        rls_assert_eq("hg_e", "$hg_enc", 10000, 105),
        rls_assert_eq("hg_d", "$hg_dec", 5000, 107),
        rls_assert_eq("hg_v0", "$hg_chk0i", 171, 108),
        rls_assert_eq("hg_v1", "$hg_chk1i", 205, 109),
    );

    // Hex adversarial fail-closed checks
    for (idx, (off, len)) in [h_odd, h_bad1, h_bad2].iter().enumerate() {
        let t = format!("hadv_{idx}");
        let _ = writeln!(
            body,
            "node ${t}_o = ConstI64 i64x1 const_i64={off}\n\
             node ${t}_l = ConstI64 i64x1 const_i64={len}\n\
             node ${t}_cp = Call i64x1 a=14 b=${t}_o c=${t}_l\n\
             node ${t}_ca = CallArg i64x1 a=$c0 b=none\n\
             node ${t}_r = Call i64x1 a=3 b=$c0 c=${t}_l\n\
             {}",
            rls_assert_neg(&format!("{t}_n"), &format!("${t}_r"), 110 + idx as i64),
        );
    }
    // Negative span & bounds overflow on hex::encode / decode
    let _ = writeln!(
        body,
        "node $hn_m1 = ConstI64 i64x1 const_i64=-1\n\
         node $hn_ca1 = CallArg i64x1 a=$c0 b=none\n\
         node $hn_r1 = Call i64x1 a=1 b=$hn_m1 c=$c1\n\
         {}\
         node $hn_big = ConstI64 i64x1 const_i64=67108860\n\
         node $hn_c10 = ConstI64 i64x1 const_i64=10\n\
         node $hn_ca2 = CallArg i64x1 a=$hn_big b=none\n\
         node $hn_r2 = Call i64x1 a=1 b=$c0 c=$hn_c10\n\
         {}",
        rls_assert_neg("hn_1", "$hn_r1", 115),
        rls_assert_neg("hn_2", "$hn_r2", 116),
    );

    // 3. Base64 RFC 4648 §10 vectors + round-trip
    for ((off, len), exp) in [
        (b_empty, ""),
        (b_f, "Zg=="),
        (b_fo, "Zm8="),
        (b_foo, "Zm9v"),
        (b_foob, "Zm9vYg=="),
        (b_fooba, "Zm9vYmE="),
        (b_foobar, "Zm9vYmFy"),
    ] {
        let t = next_id("b64");
        let _ = writeln!(
            body,
            "node ${t}_o = ConstI64 i64x1 const_i64={off}\n\
             node ${t}_l = ConstI64 i64x1 const_i64={len}\n\
             node ${t}_cp = Call i64x1 a=15 b=${t}_o c=${t}_l\n\
             node ${t}_ca1 = CallArg i64x1 a=$c0 b=none\n\
             node ${t}_enc = Call i64x1 a=5 b=$c0 c=${t}_l\n\
             {chk_enc}\
             node ${t}_ap1 = Call i64x1 a=19 b=$c0 c=${t}_enc\n\
             node ${t}_mv = Call i64x1 a=22 b=${t}_enc c=none\n\
             node ${t}_ca2 = CallArg i64x1 a=$c0 b=none\n\
             node ${t}_dec = Call i64x1 a=7 b=$c0 c=${t}_enc\n\
             {chk_dec}\
             node ${t}_ap2 = Call i64x1 a=19 b=$c0 c=${t}_dec",
            chk_enc = rls_assert_eq(
                &format!("{t}_ec"),
                &format!("${t}_enc"),
                exp.len() as i64,
                201
            ),
            chk_dec = rls_assert_eq(&format!("{t}_dc"), &format!("${t}_dec"), len as i64, 202),
        );
        expected_out.extend_from_slice(exp.as_bytes());
        expected_out.extend_from_slice(pack.bytes.get(off..off + len).unwrap_or(&[]));
    }

    // Base64URL padded + unpadded encode/decode on bytes producing +/- and _
    {
        let (off, len) = b_url_in;
        let _ = writeln!(
            body,
            "node $bu_o = ConstI64 i64x1 const_i64={off}\n\
             node $bu_l = ConstI64 i64x1 const_i64={len}\n\
             node $bu_cp = Call i64x1 a=15 b=$bu_o c=$bu_l\n\
             node $bu_ca1 = CallArg i64x1 a=$c0 b=none\n\
             node $bu_es = Call i64x1 a=5 b=$c0 c=$bu_l\n\
             node $bu_ap1 = Call i64x1 a=19 b=$c0 c=$bu_es\n\
             node $bu_ca2 = CallArg i64x1 a=$c0 b=$c1\n\
             node $bu_eu1 = Call i64x1 a=6 b=$c0 c=$bu_l\n\
             node $bu_ap2 = Call i64x1 a=19 b=$c0 c=$bu_eu1\n\
             node $bu_ca3 = CallArg i64x1 a=$c0 b=$c0\n\
             node $bu_eu0 = Call i64x1 a=6 b=$c0 c=$bu_l\n\
             node $bu_ap3 = Call i64x1 a=19 b=$c0 c=$bu_eu0",
        );
        // [0xFB, 0xEF, 0xBE, 0xFF] -> std "++/+_w=="? Let's compute exact:
        // 0xFB=11111011, 0xEF=11101111, 0xBE=10111110 -> 111110(62='+'/'-'), 111110(62), 111110(62), 111110(62) wait:
        // FB EF BE: 111110 111110 111110 111110 = 62, 62, 62, 62 = "++++" / "----"
        // Actually: 0xFB = 111110_11, 0xEF = 1110_1111, 0xBE = 10_111110 -> 111110(62), 111110(62), 111110(62), 111110(62) = "++++"
        // 0xFF = 111111_11 -> 111111(63='/'/'_'), 110000(48='w') -> "/w==" / "_w==" / "_w"
        expected_out.extend_from_slice(b"++++/w==");
        expected_out.extend_from_slice(b"----_w==");
        expected_out.extend_from_slice(b"----_w");
    }

    // Base64URL decode: padded & unpadded
    for ((off, len), exp) in [
        (b_unpad_f, b"f".as_slice()),
        (b_unpad_fo, b"fo".as_slice()),
        (b_pad_url, &[0xFB, 0xEF, 0xFE, 0xFF]),
        (b_unpad_url, &[0xFB, 0xEF, 0xFE, 0xFF]),
    ] {
        let t = next_id("bud");
        let _ = writeln!(
            body,
            "node ${t}_o = ConstI64 i64x1 const_i64={off}\n\
             node ${t}_l = ConstI64 i64x1 const_i64={len}\n\
             node ${t}_cp = Call i64x1 a=15 b=${t}_o c=${t}_l\n\
             node ${t}_ca = CallArg i64x1 a=$c0 b=none\n\
             node ${t}_d = Call i64x1 a=8 b=$c0 c=${t}_l\n\
             {}\
             node ${t}_ap = Call i64x1 a=19 b=$c0 c=${t}_d",
            rls_assert_eq(&format!("{t}_c"), &format!("${t}_d"), exp.len() as i64, 205),
        );
        expected_out.extend_from_slice(exp);
    }

    // Base64 auto-grow beyond 4096 B (encode 5000 B -> 6668 B, decode -> 5000 B)
    let _ = writeln!(
        body,
        "node $bg_cur = RegionLen i64x1 a=2 b=0\n\
         node $bg_5k = ConstI64 i64x1 const_i64=5000\n\
         node $bg_d = Sub i64x1 a=$bg_5k b=$bg_cur\n\
         node $bg_g = RegionGrow i64x1 a=2 b=$bg_d\n\
         node $bg_v = ConstI64 i64x1 const_i64=90\n\
         node $bg_vu = Cast u8x1 a=$bg_v b=0\n\
         node $bg_4999 = ConstI64 i64x1 const_i64=4999\n\
         node $bg_s = RegionStore u8x1 a=2 b=$bg_4999 c=$bg_vu\n\
         node $bg_ca1 = CallArg i64x1 a=$c0 b=none\n\
         node $bg_enc = Call i64x1 a=5 b=$c0 c=$bg_5k\n\
         {}\
         node $bg_mv = Call i64x1 a=22 b=$bg_enc c=none\n\
         node $bg_ca2 = CallArg i64x1 a=$c0 b=none\n\
         node $bg_dec = Call i64x1 a=7 b=$c0 c=$bg_enc\n\
         {}\
         node $bg_ld = RegionLoad u8x1 a=3 b=$bg_4999\n\
         node $bg_ldi = Cast i64x1 a=$bg_ld b=0\n\
         {}",
        rls_assert_eq("bg_e", "$bg_enc", 6668, 206),
        rls_assert_eq("bg_d", "$bg_dec", 5000, 207),
        rls_assert_eq("bg_v", "$bg_ldi", 90, 208),
    );

    // Base64 adversarial fail-closed checks (both std decode=7 and url decode=8)
    let std_bad_cases = [
        b_bad_len1,
        b_bad_len5,
        b_unpad_f,
        b_unpad_fo,
        b_bad_std_urlchar,
        b_bad_eq_pos0,
        b_bad_eq_pos1,
        b_bad_eq_pos2,
        b_bad_eq_all,
        b_bad_eq_mid,
        b_bad_trail2,
        b_bad_trail3,
    ];
    for (idx, (off, len)) in std_bad_cases.iter().enumerate() {
        let t = format!("bsa_{idx}");
        let _ = writeln!(
            body,
            "node ${t}_o = ConstI64 i64x1 const_i64={off}\n\
             node ${t}_l = ConstI64 i64x1 const_i64={len}\n\
             node ${t}_cp = Call i64x1 a=15 b=${t}_o c=${t}_l\n\
             node ${t}_ca = CallArg i64x1 a=$c0 b=none\n\
             node ${t}_r = Call i64x1 a=7 b=$c0 c=${t}_l\n\
             {}",
            rls_assert_neg(&format!("{t}_n"), &format!("${t}_r"), 220 + idx as i64),
        );
    }
    let url_bad_cases = [
        b_bad_len1,
        b_bad_len5,
        b_bad_url_stdchar,
        b_bad_eq_pos0,
        b_bad_eq_pos1,
        b_bad_eq_pos2,
        b_bad_eq_all,
        b_bad_eq_mid,
        b_bad_eq_len3,
        b_bad_trail2,
        b_bad_trail2_u,
        b_bad_trail3,
        b_bad_trail3_u,
    ];
    for (idx, (off, len)) in url_bad_cases.iter().enumerate() {
        let t = format!("bua_{idx}");
        let _ = writeln!(
            body,
            "node ${t}_o = ConstI64 i64x1 const_i64={off}\n\
             node ${t}_l = ConstI64 i64x1 const_i64={len}\n\
             node ${t}_cp = Call i64x1 a=15 b=${t}_o c=${t}_l\n\
             node ${t}_ca = CallArg i64x1 a=$c0 b=none\n\
             node ${t}_r = Call i64x1 a=8 b=$c0 c=${t}_l\n\
             {}",
            rls_assert_neg(&format!("{t}_n"), &format!("${t}_r"), 250 + idx as i64),
        );
    }

    // 4. SHA-256 NIST FIPS 180-4 + 55/56/64/1000-byte boundary vectors
    let sha_vectors = [
        (
            s_empty,
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        ),
        (
            s_abc,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        ),
        (
            s_56,
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
        ),
        (
            s_55a,
            "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318",
        ),
        (
            s_64a,
            "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb",
        ),
        (
            s_1000a,
            "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3",
        ),
    ];
    for ((off, len), exp_hex) in sha_vectors {
        let t = next_id("sha");
        let _ = writeln!(
            body,
            "node ${t}_o = ConstI64 i64x1 const_i64={off}\n\
             node ${t}_l = ConstI64 i64x1 const_i64={len}\n\
             node ${t}_cp = Call i64x1 a=16 b=${t}_o c=${t}_l\n\
             node ${t}_ca1 = CallArg i64x1 a=$c0 b=none\n\
             node ${t}_d = Call i64x1 a=10 b=$c0 c=${t}_l\n\
             {chk_d}\
             node ${t}_ap1 = Call i64x1 a=20 b=$c0 c=${t}_d\n\
             node ${t}_ca2 = CallArg i64x1 a=$c0 b=none\n\
             node ${t}_dh = Call i64x1 a=11 b=$c0 c=${t}_l\n\
             {chk_dh}\
             node ${t}_ap2 = Call i64x1 a=20 b=$c0 c=${t}_dh",
            chk_d = rls_assert_eq(&format!("{t}_dc"), &format!("${t}_d"), 32, 301),
            chk_dh = rls_assert_eq(&format!("{t}_dhc"), &format!("${t}_dh"), 64, 302),
        );
        // Raw 32 bytes + 64 hex bytes
        for pair in exp_hex.as_bytes().as_chunks::<2>().0 {
            let s = std::str::from_utf8(pair).map_err(|e| format!("utf8: {e}"))?;
            let b = u8::from_str_radix(s, 16).map_err(|e| format!("hex: {e}"))?;
            expected_out.push(b);
        }
        expected_out.extend_from_slice(exp_hex.as_bytes());
    }

    // 5. HMAC-SHA256 RFC 4231 Test Cases 1, 2, 3, 4, 6, 7 + empty message
    let hmac_vectors = [
        (
            k_empty_msg,
            s_empty,
            "5d5d139563c95b5967b9bd9a8c9b233a9dedb45072794cd232dc1b74832607d0",
        ),
        (
            k_tc1,
            m_tc1,
            "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7",
        ),
        (
            k_tc2,
            m_tc2,
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843",
        ),
        (
            k_tc3,
            m_tc3,
            "773ea91e36800e46854db8ebd09181a72959098b3ef8c122d9635514ced565fe",
        ),
        (
            k_tc4,
            m_tc4,
            "82558a389a443c0ea4cc819899f2083a85f0faa3e578f8077a2e3ff46729665b",
        ),
        (
            k_tc67,
            m_tc6,
            "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54",
        ),
        (
            k_tc67,
            m_tc7,
            "9b09ffa71b942fcb27635fbcd5b0e944bfdc63644f0713938a7f51535c3a35e2",
        ),
    ];
    for ((ko, kl), (mo, ml), exp_hex) in hmac_vectors {
        let t = next_id("hm");
        let _ = writeln!(
            body,
            "node ${t}_ko = ConstI64 i64x1 const_i64={ko}\n\
             node ${t}_kl = ConstI64 i64x1 const_i64={kl}\n\
             node ${t}_cpk = Call i64x1 a=17 b=${t}_ko c=${t}_kl\n\
             node ${t}_mo = ConstI64 i64x1 const_i64={mo}\n\
             node ${t}_ml = ConstI64 i64x1 const_i64={ml}\n\
             node ${t}_cpm = Call i64x1 a=16 b=${t}_mo c=${t}_ml\n\
             node ${t}_ca1 = CallArg i64x1 a=$c0 b=${t}_ml\n\
             node ${t}_h = Call i64x1 a=12 b=$c0 c=${t}_kl\n\
             {chk_h}\
             node ${t}_ap1 = Call i64x1 a=20 b=$c0 c=${t}_h\n\
             node ${t}_ca2 = CallArg i64x1 a=$c0 b=${t}_ml\n\
             node ${t}_hh = Call i64x1 a=13 b=$c0 c=${t}_kl\n\
             {chk_hh}\
             node ${t}_ap2 = Call i64x1 a=20 b=$c0 c=${t}_hh",
            chk_h = rls_assert_eq(&format!("{t}_hc"), &format!("${t}_h"), 32, 310),
            chk_hh = rls_assert_eq(&format!("{t}_hhc"), &format!("${t}_hh"), 64, 311),
        );
        for pair in exp_hex.as_bytes().as_chunks::<2>().0 {
            let s = std::str::from_utf8(pair).map_err(|e| format!("utf8: {e}"))?;
            let b = u8::from_str_radix(s, 16).map_err(|e| format!("hex: {e}"))?;
            expected_out.push(b);
        }
        expected_out.extend_from_slice(exp_hex.as_bytes());
    }

    // Adversarial SHA-256 span checks
    let _ = writeln!(
        body,
        "node $sa_m1 = ConstI64 i64x1 const_i64=-1\n\
         node $sa_ca1 = CallArg i64x1 a=$c0 b=none\n\
         node $sa_r1 = Call i64x1 a=10 b=$sa_m1 c=$c1\n\
         {}\
         node $sa_ca2 = CallArg i64x1 a=$c0 b=$c1\n\
         node $sa_r2 = Call i64x1 a=12 b=$sa_m1 c=$c1\n\
         {}",
        rls_assert_neg("sa_1", "$sa_r1", 320),
        rls_assert_neg("sa_2", "$sa_r2", 321),
    );

    let caller_rls = format!(
        r#"cap NONE
import region hex.in 0
import region hex.out 1
import region base64.in 2
import region base64.out 3
import region sha256.msg 4
import region sha256.key 5
import region sha256.out 6
import region sha256.state 7
import func hex::init 0
import func hex::encode 1
import func hex::encode_upper 2
import func hex::decode 3
import func base64::init 4
import func base64::encode 5
import func base64::encode_url 6
import func base64::decode 7
import func base64::decode_url 8
import func sha256::init 9
import func sha256::digest 10
import func sha256::digest_hex 11
import func sha256::hmac 12
import func sha256::hmac_hex 13
export func app::main 23

proof 1 rule=loop_bound target=0 lo=0 hi=16384 witness=0
data seg 0 hex "{seg0_hex}"
proof 3 rule=region_decl target=0 lo=0 hi=67108864 witness=u8:plain
proof 4 rule=region_decl target=1 lo=0 hi=67108864 witness=u8:plain
proof 5 rule=region_decl target=2 lo=0 hi=67108864 witness=u8:plain
proof 6 rule=region_decl target=3 lo=0 hi=67108864 witness=u8:plain
proof 7 rule=region_decl target=4 lo=0 hi=67108864 witness=u8:plain
proof 8 rule=region_decl target=5 lo=0 hi=65536 witness=u8:plain
proof 9 rule=region_decl target=6 lo=0 hi=4096 witness=u8:plain
proof 10 rule=region_decl target=7 lo=0 hi=256 witness=i64:plain
proof 11 rule=region_decl target=8 lo=0 hi=65536 witness=u8:output

proof 12 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 13 rule=func_sig target=1 lo=3 hi=i64,i64,i64 witness=i64
proof 14 rule=func_sig target=2 lo=3 hi=i64,i64,i64 witness=i64
proof 15 rule=func_sig target=3 lo=3 hi=i64,i64,i64 witness=i64
proof 16 rule=func_sig target=4 lo=0 hi=0 witness=i64
proof 17 rule=func_sig target=5 lo=3 hi=i64,i64,i64 witness=i64
proof 18 rule=func_sig target=6 lo=4 hi=i64,i64,i64,i64 witness=i64
proof 19 rule=func_sig target=7 lo=3 hi=i64,i64,i64 witness=i64
proof 20 rule=func_sig target=8 lo=3 hi=i64,i64,i64 witness=i64
proof 21 rule=func_sig target=9 lo=0 hi=0 witness=i64
proof 22 rule=func_sig target=10 lo=3 hi=i64,i64,i64 witness=i64
proof 23 rule=func_sig target=11 lo=3 hi=i64,i64,i64 witness=i64
proof 24 rule=func_sig target=12 lo=4 hi=i64,i64,i64,i64 witness=i64
proof 25 rule=func_sig target=13 lo=4 hi=i64,i64,i64,i64 witness=i64
proof 26 rule=func_sig target=14 lo=2 hi=i64,i64 witness=i64
proof 27 rule=func_sig target=15 lo=2 hi=i64,i64 witness=i64
proof 28 rule=func_sig target=16 lo=2 hi=i64,i64 witness=i64
proof 29 rule=func_sig target=17 lo=2 hi=i64,i64 witness=i64
proof 30 rule=func_sig target=18 lo=2 hi=i64,i64 witness=i64
proof 31 rule=func_sig target=19 lo=2 hi=i64,i64 witness=i64
proof 32 rule=func_sig target=20 lo=2 hi=i64,i64 witness=i64
proof 33 rule=func_sig target=21 lo=1 hi=i64 witness=i64
proof 34 rule=func_sig target=22 lo=1 hi=i64 witness=i64
proof 35 rule=func_sig target=23 lo=0 hi=0 witness=i64

proof 36 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 37 rule=func_region_effect func=0 slot=1 pre=owned post=owned
proof 38 rule=func_region_effect func=1 slot=0 pre=owned post=owned
proof 39 rule=func_region_effect func=1 slot=1 pre=owned post=owned
proof 40 rule=func_region_effect func=2 slot=0 pre=owned post=owned
proof 41 rule=func_region_effect func=2 slot=1 pre=owned post=owned
proof 42 rule=func_region_effect func=3 slot=0 pre=owned post=owned
proof 43 rule=func_region_effect func=3 slot=1 pre=owned post=owned
proof 44 rule=func_region_effect func=4 slot=2 pre=owned post=owned
proof 45 rule=func_region_effect func=4 slot=3 pre=owned post=owned
proof 46 rule=func_region_effect func=5 slot=2 pre=owned post=owned
proof 47 rule=func_region_effect func=5 slot=3 pre=owned post=owned
proof 48 rule=func_region_effect func=6 slot=2 pre=owned post=owned
proof 49 rule=func_region_effect func=6 slot=3 pre=owned post=owned
proof 50 rule=func_region_effect func=7 slot=2 pre=owned post=owned
proof 51 rule=func_region_effect func=7 slot=3 pre=owned post=owned
proof 52 rule=func_region_effect func=8 slot=2 pre=owned post=owned
proof 53 rule=func_region_effect func=8 slot=3 pre=owned post=owned
proof 54 rule=func_region_effect func=9 slot=4 pre=owned post=owned
proof 55 rule=func_region_effect func=9 slot=5 pre=owned post=owned
proof 56 rule=func_region_effect func=9 slot=6 pre=owned post=owned
proof 57 rule=func_region_effect func=9 slot=7 pre=owned post=owned
proof 58 rule=func_region_effect func=10 slot=4 pre=owned post=owned
proof 59 rule=func_region_effect func=10 slot=6 pre=owned post=owned
proof 60 rule=func_region_effect func=10 slot=7 pre=owned post=owned
proof 61 rule=func_region_effect func=11 slot=4 pre=owned post=owned
proof 62 rule=func_region_effect func=11 slot=6 pre=owned post=owned
proof 63 rule=func_region_effect func=11 slot=7 pre=owned post=owned
proof 64 rule=func_region_effect func=12 slot=4 pre=owned post=owned
proof 65 rule=func_region_effect func=12 slot=5 pre=owned post=owned
proof 66 rule=func_region_effect func=12 slot=6 pre=owned post=owned
proof 67 rule=func_region_effect func=12 slot=7 pre=owned post=owned
proof 68 rule=func_region_effect func=13 slot=4 pre=owned post=owned
proof 69 rule=func_region_effect func=13 slot=5 pre=owned post=owned
proof 70 rule=func_region_effect func=13 slot=6 pre=owned post=owned
proof 71 rule=func_region_effect func=13 slot=7 pre=owned post=owned
proof 72 rule=func_region_effect func=14 slot=0 pre=owned post=owned
proof 73 rule=func_region_effect func=15 slot=2 pre=owned post=owned
proof 74 rule=func_region_effect func=16 slot=4 pre=owned post=owned
proof 75 rule=func_region_effect func=17 slot=5 pre=owned post=owned
proof 76 rule=func_region_effect func=18 slot=1 pre=owned post=owned
proof 77 rule=func_region_effect func=18 slot=8 pre=owned post=owned
proof 78 rule=func_region_effect func=19 slot=3 pre=owned post=owned
proof 79 rule=func_region_effect func=19 slot=8 pre=owned post=owned
proof 80 rule=func_region_effect func=20 slot=6 pre=owned post=owned
proof 81 rule=func_region_effect func=20 slot=8 pre=owned post=owned
proof 82 rule=func_region_effect func=21 slot=0 pre=owned post=owned
proof 83 rule=func_region_effect func=21 slot=1 pre=owned post=owned
proof 84 rule=func_region_effect func=22 slot=2 pre=owned post=owned
proof 85 rule=func_region_effect func=22 slot=3 pre=owned post=owned
proof 86 rule=func_region_effect func=23 slot=0 pre=owned post=owned
proof 87 rule=func_region_effect func=23 slot=1 pre=owned post=owned
proof 88 rule=func_region_effect func=23 slot=2 pre=owned post=owned
proof 89 rule=func_region_effect func=23 slot=3 pre=owned post=owned
proof 90 rule=func_region_effect func=23 slot=4 pre=owned post=owned
proof 91 rule=func_region_effect func=23 slot=5 pre=owned post=owned
proof 92 rule=func_region_effect func=23 slot=6 pre=owned post=owned
proof 93 rule=func_region_effect func=23 slot=7 pre=owned post=owned
proof 94 rule=func_region_effect func=23 slot=8 pre=owned post=owned

# func 14: copy_seg_to_hex_in(soff, len) -> len
node $fn_14 = Func i64x1 a=14 b=0
node $f14_o = LocalGet i64x1 a=0 b=0
node $f14_l = LocalGet i64x1 a=1 b=0
node $f14_z = ConstI64 i64x1 const_i64=0
node $f14_1 = ConstI64 i64x1 const_i64=1
node $f14_si = LocalSet i64x1 a=2 b=$f14_z
node $f14_blk = Block i64x1 a=0 b=0
node $f14_lp = Loop i64x1 proof=1 a=0 b=0
node $f14_i = LocalGet i64x1 a=2 b=0
node $f14_lt = CmpLt maskx1 a=$f14_i b=$f14_l
node $f14_dn = MaskNot maskx1 a=$f14_lt b=0
node $f14_br = BrIf i64x1 a=$f14_dn b=1
node $f14_p = Add i64x1 a=$f14_o b=$f14_i
node $f14_b = ConstDataLoad u8x1 a=0 b=$f14_p
node $f14_st = RegionStore u8x1 a=0 b=$f14_i c=$f14_b
node $f14_n = Add i64x1 a=$f14_i b=$f14_1
node $f14_si2 = LocalSet i64x1 a=2 b=$f14_n
node $f14_ct = Br i64x1 a=0 b=0
node $f14_e1 = End i64x1 a=0 b=0
node $f14_e2 = End i64x1 a=0 b=0
node $f14_end = End i64x1 a=$f14_l b=1

# func 15: copy_seg_to_b64_in(soff, len) -> len
node $fn_15 = Func i64x1 a=15 b=0
node $f15_o = LocalGet i64x1 a=0 b=0
node $f15_l = LocalGet i64x1 a=1 b=0
node $f15_z = ConstI64 i64x1 const_i64=0
node $f15_1 = ConstI64 i64x1 const_i64=1
node $f15_si = LocalSet i64x1 a=2 b=$f15_z
node $f15_blk = Block i64x1 a=0 b=0
node $f15_lp = Loop i64x1 proof=1 a=0 b=0
node $f15_i = LocalGet i64x1 a=2 b=0
node $f15_lt = CmpLt maskx1 a=$f15_i b=$f15_l
node $f15_dn = MaskNot maskx1 a=$f15_lt b=0
node $f15_br = BrIf i64x1 a=$f15_dn b=1
node $f15_p = Add i64x1 a=$f15_o b=$f15_i
node $f15_b = ConstDataLoad u8x1 a=0 b=$f15_p
node $f15_st = RegionStore u8x1 a=2 b=$f15_i c=$f15_b
node $f15_n = Add i64x1 a=$f15_i b=$f15_1
node $f15_si2 = LocalSet i64x1 a=2 b=$f15_n
node $f15_ct = Br i64x1 a=0 b=0
node $f15_e1 = End i64x1 a=0 b=0
node $f15_e2 = End i64x1 a=0 b=0
node $f15_end = End i64x1 a=$f15_l b=1

# func 16: copy_seg_to_sha_msg(soff, len) -> len
node $fn_16 = Func i64x1 a=16 b=0
node $f16_o = LocalGet i64x1 a=0 b=0
node $f16_l = LocalGet i64x1 a=1 b=0
node $f16_z = ConstI64 i64x1 const_i64=0
node $f16_1 = ConstI64 i64x1 const_i64=1
node $f16_si = LocalSet i64x1 a=2 b=$f16_z
node $f16_blk = Block i64x1 a=0 b=0
node $f16_lp = Loop i64x1 proof=1 a=0 b=0
node $f16_i = LocalGet i64x1 a=2 b=0
node $f16_lt = CmpLt maskx1 a=$f16_i b=$f16_l
node $f16_dn = MaskNot maskx1 a=$f16_lt b=0
node $f16_br = BrIf i64x1 a=$f16_dn b=1
node $f16_p = Add i64x1 a=$f16_o b=$f16_i
node $f16_b = ConstDataLoad u8x1 a=0 b=$f16_p
node $f16_st = RegionStore u8x1 a=4 b=$f16_i c=$f16_b
node $f16_n = Add i64x1 a=$f16_i b=$f16_1
node $f16_si2 = LocalSet i64x1 a=2 b=$f16_n
node $f16_ct = Br i64x1 a=0 b=0
node $f16_e1 = End i64x1 a=0 b=0
node $f16_e2 = End i64x1 a=0 b=0
node $f16_end = End i64x1 a=$f16_l b=1

# func 17: copy_seg_to_sha_key(soff, len) -> len
node $fn_17 = Func i64x1 a=17 b=0
node $f17_o = LocalGet i64x1 a=0 b=0
node $f17_l = LocalGet i64x1 a=1 b=0
node $f17_z = ConstI64 i64x1 const_i64=0
node $f17_1 = ConstI64 i64x1 const_i64=1
node $f17_si = LocalSet i64x1 a=2 b=$f17_z
node $f17_blk = Block i64x1 a=0 b=0
node $f17_lp = Loop i64x1 proof=1 a=0 b=0
node $f17_i = LocalGet i64x1 a=2 b=0
node $f17_lt = CmpLt maskx1 a=$f17_i b=$f17_l
node $f17_dn = MaskNot maskx1 a=$f17_lt b=0
node $f17_br = BrIf i64x1 a=$f17_dn b=1
node $f17_p = Add i64x1 a=$f17_o b=$f17_i
node $f17_b = ConstDataLoad u8x1 a=0 b=$f17_p
node $f17_st = RegionStore u8x1 a=5 b=$f17_i c=$f17_b
node $f17_n = Add i64x1 a=$f17_i b=$f17_1
node $f17_si2 = LocalSet i64x1 a=2 b=$f17_n
node $f17_ct = Br i64x1 a=0 b=0
node $f17_e1 = End i64x1 a=0 b=0
node $f17_e2 = End i64x1 a=0 b=0
node $f17_end = End i64x1 a=$f17_l b=1

# func 18: append_hex_out(off, len) -> new_out_len
node $fn_18 = Func i64x1 a=18 b=0
node $f18_o = LocalGet i64x1 a=0 b=0
node $f18_l = LocalGet i64x1 a=1 b=0
node $f18_z = ConstI64 i64x1 const_i64=0
node $f18_1 = ConstI64 i64x1 const_i64=1
node $f18_cur = RegionLen i64x1 a=8 b=0
node $f18_g = RegionGrow i64x1 a=8 b=$f18_l
node $f18_si = LocalSet i64x1 a=2 b=$f18_z
node $f18_blk = Block i64x1 a=0 b=0
node $f18_lp = Loop i64x1 proof=1 a=0 b=0
node $f18_i = LocalGet i64x1 a=2 b=0
node $f18_lt = CmpLt maskx1 a=$f18_i b=$f18_l
node $f18_dn = MaskNot maskx1 a=$f18_lt b=0
node $f18_br = BrIf i64x1 a=$f18_dn b=1
node $f18_b = RegionLoad u8x1 a=1 b=$f18_i
node $f18_dst = Add i64x1 a=$f18_cur b=$f18_i
node $f18_st = RegionStore u8x1 a=8 b=$f18_dst c=$f18_b
node $f18_n = Add i64x1 a=$f18_i b=$f18_1
node $f18_si2 = LocalSet i64x1 a=2 b=$f18_n
node $f18_ct = Br i64x1 a=0 b=0
node $f18_e1 = End i64x1 a=0 b=0
node $f18_e2 = End i64x1 a=0 b=0
node $f18_end = End i64x1 a=$f18_g b=1

# func 19: append_b64_out(off, len) -> new_out_len
node $fn_19 = Func i64x1 a=19 b=0
node $f19_o = LocalGet i64x1 a=0 b=0
node $f19_l = LocalGet i64x1 a=1 b=0
node $f19_z = ConstI64 i64x1 const_i64=0
node $f19_1 = ConstI64 i64x1 const_i64=1
node $f19_cur = RegionLen i64x1 a=8 b=0
node $f19_g = RegionGrow i64x1 a=8 b=$f19_l
node $f19_si = LocalSet i64x1 a=2 b=$f19_z
node $f19_blk = Block i64x1 a=0 b=0
node $f19_lp = Loop i64x1 proof=1 a=0 b=0
node $f19_i = LocalGet i64x1 a=2 b=0
node $f19_lt = CmpLt maskx1 a=$f19_i b=$f19_l
node $f19_dn = MaskNot maskx1 a=$f19_lt b=0
node $f19_br = BrIf i64x1 a=$f19_dn b=1
node $f19_b = RegionLoad u8x1 a=3 b=$f19_i
node $f19_dst = Add i64x1 a=$f19_cur b=$f19_i
node $f19_st = RegionStore u8x1 a=8 b=$f19_dst c=$f19_b
node $f19_n = Add i64x1 a=$f19_i b=$f19_1
node $f19_si2 = LocalSet i64x1 a=2 b=$f19_n
node $f19_ct = Br i64x1 a=0 b=0
node $f19_e1 = End i64x1 a=0 b=0
node $f19_e2 = End i64x1 a=0 b=0
node $f19_end = End i64x1 a=$f19_g b=1

# func 20: append_sha_out(off, len) -> new_out_len
node $fn_20 = Func i64x1 a=20 b=0
node $f20_o = LocalGet i64x1 a=0 b=0
node $f20_l = LocalGet i64x1 a=1 b=0
node $f20_z = ConstI64 i64x1 const_i64=0
node $f20_1 = ConstI64 i64x1 const_i64=1
node $f20_cur = RegionLen i64x1 a=8 b=0
node $f20_g = RegionGrow i64x1 a=8 b=$f20_l
node $f20_si = LocalSet i64x1 a=2 b=$f20_z
node $f20_blk = Block i64x1 a=0 b=0
node $f20_lp = Loop i64x1 proof=1 a=0 b=0
node $f20_i = LocalGet i64x1 a=2 b=0
node $f20_lt = CmpLt maskx1 a=$f20_i b=$f20_l
node $f20_dn = MaskNot maskx1 a=$f20_lt b=0
node $f20_br = BrIf i64x1 a=$f20_dn b=1
node $f20_b = RegionLoad u8x1 a=6 b=$f20_i
node $f20_dst = Add i64x1 a=$f20_cur b=$f20_i
node $f20_st = RegionStore u8x1 a=8 b=$f20_dst c=$f20_b
node $f20_n = Add i64x1 a=$f20_i b=$f20_1
node $f20_si2 = LocalSet i64x1 a=2 b=$f20_n
node $f20_ct = Br i64x1 a=0 b=0
node $f20_e1 = End i64x1 a=0 b=0
node $f20_e2 = End i64x1 a=0 b=0
node $f20_end = End i64x1 a=$f20_g b=1

# func 21: copy_hex_out_to_in(len) -> len
node $fn_21 = Func i64x1 a=21 b=0
node $f21_l = LocalGet i64x1 a=0 b=0
node $f21_z = ConstI64 i64x1 const_i64=0
node $f21_1 = ConstI64 i64x1 const_i64=1
node $f21_cur = RegionLen i64x1 a=0 b=0
node $f21_ltg = CmpLt maskx1 a=$f21_cur b=$f21_l
node $f21_ifg = If i64x1 a=$f21_ltg b=0
node $f21_d = Sub i64x1 a=$f21_l b=$f21_cur
node $f21_g = RegionGrow i64x1 a=0 b=$f21_d
node $f21_eg = End i64x1 a=0 b=0
node $f21_si = LocalSet i64x1 a=1 b=$f21_z
node $f21_blk = Block i64x1 a=0 b=0
node $f21_lp = Loop i64x1 proof=1 a=0 b=0
node $f21_i = LocalGet i64x1 a=1 b=0
node $f21_lt = CmpLt maskx1 a=$f21_i b=$f21_l
node $f21_dn = MaskNot maskx1 a=$f21_lt b=0
node $f21_br = BrIf i64x1 a=$f21_dn b=1
node $f21_b = RegionLoad u8x1 a=1 b=$f21_i
node $f21_st = RegionStore u8x1 a=0 b=$f21_i c=$f21_b
node $f21_n = Add i64x1 a=$f21_i b=$f21_1
node $f21_si2 = LocalSet i64x1 a=1 b=$f21_n
node $f21_ct = Br i64x1 a=0 b=0
node $f21_e1 = End i64x1 a=0 b=0
node $f21_e2 = End i64x1 a=0 b=0
node $f21_end = End i64x1 a=$f21_l b=1

# func 22: copy_b64_out_to_in(len) -> len
node $fn_22 = Func i64x1 a=22 b=0
node $f22_l = LocalGet i64x1 a=0 b=0
node $f22_z = ConstI64 i64x1 const_i64=0
node $f22_1 = ConstI64 i64x1 const_i64=1
node $f22_cur = RegionLen i64x1 a=2 b=0
node $f22_ltg = CmpLt maskx1 a=$f22_cur b=$f22_l
node $f22_ifg = If i64x1 a=$f22_ltg b=0
node $f22_d = Sub i64x1 a=$f22_l b=$f22_cur
node $f22_g = RegionGrow i64x1 a=2 b=$f22_d
node $f22_eg = End i64x1 a=0 b=0
node $f22_si = LocalSet i64x1 a=1 b=$f22_z
node $f22_blk = Block i64x1 a=0 b=0
node $f22_lp = Loop i64x1 proof=1 a=0 b=0
node $f22_i = LocalGet i64x1 a=1 b=0
node $f22_lt = CmpLt maskx1 a=$f22_i b=$f22_l
node $f22_dn = MaskNot maskx1 a=$f22_lt b=0
node $f22_br = BrIf i64x1 a=$f22_dn b=1
node $f22_b = RegionLoad u8x1 a=3 b=$f22_i
node $f22_st = RegionStore u8x1 a=2 b=$f22_i c=$f22_b
node $f22_n = Add i64x1 a=$f22_i b=$f22_1
node $f22_si2 = LocalSet i64x1 a=1 b=$f22_n
node $f22_ct = Br i64x1 a=0 b=0
node $f22_e1 = End i64x1 a=0 b=0
node $f22_e2 = End i64x1 a=0 b=0
node $f22_end = End i64x1 a=$f22_l b=1

# func 23: app::main() -> 0 (nonzero error code on assertion failure)
node $fn_23 = Func i64x1 a=23 b=0
node $c0 = ConstI64 i64x1 const_i64=0
node $c1 = ConstI64 i64x1 const_i64=1
{body}
node $ok_end = End i64x1 a=$c0 b=1
output $fn_23
"#
    );

    let caller_mod = assemble_rls(&caller_rls).map_err(|e| format!("assemble caller: {e}"))?;
    let _ = verify_module(&caller_mod).map_err(|d| format!("verify_module caller: {d}"))?;
    let report = link_modules(
        &[hex_mod, b64_mod, sha_mod, caller_mod],
        &LinkOptions::default(),
    )
    .map_err(|e| format!("link codecs caller: {e}"))?;
    let summary = verify_program(&report.program).map_err(|d| format!("verify linked: {d}"))?;
    assert!(
        summary.static_cost.is_some(),
        "CAP_NONE linked hex+base64+sha256 program MUST have finite StaticCostSummary"
    );

    let (t0_ret, t0_out) = run_tier0_stdout(&report.program, "codecs_rfc")?;
    assert_eq!(
        t0_ret,
        0,
        "Tier 0 assertion failed with code {t0_ret} (stdout_len={})",
        t0_out.len()
    );
    assert_eq!(
        t0_out,
        expected_out,
        "Tier 0 RFC vector output mismatch (got {} B, expected {} B)",
        t0_out.len(),
        expected_out.len()
    );

    let aot_out = run_aot_stdout(&report.program, "codecs_rfc")?;
    assert_eq!(
        aot_out, expected_out,
        "AOT RFC vector output mismatch vs expected"
    );
    assert_eq!(t0_out, aot_out, "Tier 0 != AOT for hex/base64/sha256");
    Ok(())
}

// ============================================================================
// AC-2: rul-mcp embedding (16 stdlib modules, MAX_MCP_STDLIB_MODULES == 32),
//       rul_link_modules(["hex", "base64", "sha256"]) standalone & RLFX .so
// ============================================================================

#[test]
fn stdlib_codecs_mcp_and_rlfx_shared_lib() -> Result<(), String> {
    assert_eq!(MAX_MCP_STDLIB_MODULES, 32);
    assert_eq!(STDLIB_MODULES.len(), 16);

    let server = RulMcpServer::new();
    let rlist = server.handle_line(r#"{"jsonrpc":"2.0","id":1,"method":"resources/list"}"#);
    for uri in [
        "rul://stdlib/hex",
        "rul://stdlib/base64",
        "rul://stdlib/sha256",
    ] {
        assert!(rlist.contains(uri), "resources/list missing {uri}");
    }

    // Verify `rul_isa_reference` serves hex, base64, sha256
    for name in ["hex", "base64", "sha256"] {
        let req = format!(
            r#"{{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{{"name":"rul_isa_reference","arguments":{{"stdlib_module":"{name}","include_source":true}}}}}}"#
        );
        let resp = server.handle_line(&req);
        assert!(
            resp.contains(&format!("stdlib/{name}.rls")) && !resp.contains(r#""isError":true"#),
            "rul_isa_reference failed for {name}: {resp}"
        );
    }

    // 1. Standalone CAP_NONE executable linked via `rul_link_modules` using all 3 codec modules:
    //    Input "rul" -> base64::encode_url(pad=0) = "cnVs" -> sha256::digest = 32 B -> hex::encode = 64 hex chars
    let expected_chain = "548fbdbeb5d2a799144f60be1edd8091c1800d6d5bbd77456ce2e68c28453c2d";
    let standalone_rls = r#"
cap NONE
import region hex.in 0
import region hex.out 1
import region base64.in 2
import region base64.out 3
import region sha256.msg 4
import region sha256.key 5
import region sha256.out 6
import region sha256.state 7
import func hex::init 0
import func hex::encode 1
import func base64::init 2
import func base64::encode_url 3
import func sha256::init 4
import func sha256::digest 5
export func app::chain 6

proof 1 rule=loop_bound target=0 lo=0 hi=64 witness=0
proof 2 rule=region_decl target=0 lo=0 hi=67108864 witness=u8:plain
proof 3 rule=region_decl target=1 lo=0 hi=67108864 witness=u8:plain
proof 4 rule=region_decl target=2 lo=0 hi=67108864 witness=u8:plain
proof 5 rule=region_decl target=3 lo=0 hi=67108864 witness=u8:plain
proof 6 rule=region_decl target=4 lo=0 hi=67108864 witness=u8:plain
proof 7 rule=region_decl target=5 lo=0 hi=65536 witness=u8:plain
proof 8 rule=region_decl target=6 lo=0 hi=4096 witness=u8:plain
proof 9 rule=region_decl target=7 lo=0 hi=256 witness=i64:plain
proof 10 rule=region_decl target=8 lo=0 hi=128 witness=u8:output
proof 11 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 12 rule=func_sig target=1 lo=3 hi=i64,i64,i64 witness=i64
proof 13 rule=func_sig target=2 lo=0 hi=0 witness=i64
proof 14 rule=func_sig target=3 lo=4 hi=i64,i64,i64,i64 witness=i64
proof 15 rule=func_sig target=4 lo=0 hi=0 witness=i64
proof 16 rule=func_sig target=5 lo=3 hi=i64,i64,i64 witness=i64
proof 17 rule=func_sig target=6 lo=0 hi=0 witness=i64
proof 18 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 19 rule=func_region_effect func=0 slot=1 pre=owned post=owned
proof 20 rule=func_region_effect func=1 slot=0 pre=owned post=owned
proof 21 rule=func_region_effect func=1 slot=1 pre=owned post=owned
proof 22 rule=func_region_effect func=2 slot=2 pre=owned post=owned
proof 23 rule=func_region_effect func=2 slot=3 pre=owned post=owned
proof 24 rule=func_region_effect func=3 slot=2 pre=owned post=owned
proof 25 rule=func_region_effect func=3 slot=3 pre=owned post=owned
proof 26 rule=func_region_effect func=4 slot=4 pre=owned post=owned
proof 27 rule=func_region_effect func=4 slot=5 pre=owned post=owned
proof 28 rule=func_region_effect func=4 slot=6 pre=owned post=owned
proof 29 rule=func_region_effect func=4 slot=7 pre=owned post=owned
proof 30 rule=func_region_effect func=5 slot=4 pre=owned post=owned
proof 31 rule=func_region_effect func=5 slot=6 pre=owned post=owned
proof 32 rule=func_region_effect func=5 slot=7 pre=owned post=owned
proof 33 rule=func_region_effect func=6 slot=0 pre=owned post=owned
proof 34 rule=func_region_effect func=6 slot=1 pre=owned post=owned
proof 35 rule=func_region_effect func=6 slot=2 pre=owned post=owned
proof 36 rule=func_region_effect func=6 slot=3 pre=owned post=owned
proof 37 rule=func_region_effect func=6 slot=4 pre=owned post=owned
proof 38 rule=func_region_effect func=6 slot=5 pre=owned post=owned
proof 39 rule=func_region_effect func=6 slot=6 pre=owned post=owned
proof 40 rule=func_region_effect func=6 slot=7 pre=owned post=owned
proof 41 rule=func_region_effect func=6 slot=8 pre=owned post=owned

node $f = Func i64x1 a=6 b=0
node $c0 = ConstI64 i64x1 const_i64=0
node $c1 = ConstI64 i64x1 const_i64=1
node $c2 = ConstI64 i64x1 const_i64=2
node $c3 = ConstI64 i64x1 const_i64=3
node $r0 = Call i64x1 a=0 b=none c=none
node $r1 = Call i64x1 a=2 b=none c=none
node $r2 = Call i64x1 a=4 b=none c=none
node $b_r = ConstI64 i64x1 const_i64=114
node $b_u = ConstI64 i64x1 const_i64=117
node $b_l = ConstI64 i64x1 const_i64=108
node $u_r = Cast u8x1 a=$b_r b=0
node $u_u = Cast u8x1 a=$b_u b=0
node $u_l = Cast u8x1 a=$b_l b=0
node $s0 = RegionStore u8x1 a=2 b=$c0 c=$u_r
node $s1 = RegionStore u8x1 a=2 b=$c1 c=$u_u
node $s2 = RegionStore u8x1 a=2 b=$c2 c=$u_l
node $ca_b = CallArg i64x1 a=$c0 b=$c0
node $blen = Call i64x1 a=3 b=$c0 c=$c3
node $ls0 = LocalSet i64x1 a=0 b=$c0
node $bk1 = Block i64x1 a=0 b=0
node $lp1 = Loop i64x1 proof=1 a=0 b=0
node $i1 = LocalGet i64x1 a=0 b=0
node $lt1 = CmpLt maskx1 a=$i1 b=$blen
node $dn1 = MaskNot maskx1 a=$lt1 b=0
node $br1 = BrIf i64x1 a=$dn1 b=1
node $v1 = RegionLoad u8x1 a=3 b=$i1
node $st1 = RegionStore u8x1 a=4 b=$i1 c=$v1
node $n1 = Add i64x1 a=$i1 b=$c1
node $ls1 = LocalSet i64x1 a=0 b=$n1
node $ct1 = Br i64x1 a=0 b=0
node $e1 = End i64x1 a=0 b=0
node $e2 = End i64x1 a=0 b=0
node $ca_s = CallArg i64x1 a=$c0 b=none
node $dlen = Call i64x1 a=5 b=$c0 c=$blen
node $ls2 = LocalSet i64x1 a=0 b=$c0
node $bk2 = Block i64x1 a=0 b=0
node $lp2 = Loop i64x1 proof=1 a=0 b=0
node $i2 = LocalGet i64x1 a=0 b=0
node $lt2 = CmpLt maskx1 a=$i2 b=$dlen
node $dn2 = MaskNot maskx1 a=$lt2 b=0
node $br2 = BrIf i64x1 a=$dn2 b=1
node $v2 = RegionLoad u8x1 a=6 b=$i2
node $st2 = RegionStore u8x1 a=0 b=$i2 c=$v2
node $n2 = Add i64x1 a=$i2 b=$c1
node $ls3 = LocalSet i64x1 a=0 b=$n2
node $ct2 = Br i64x1 a=0 b=0
node $e3 = End i64x1 a=0 b=0
node $e4 = End i64x1 a=0 b=0
node $ca_h = CallArg i64x1 a=$c0 b=none
node $hlen = Call i64x1 a=1 b=$c0 c=$dlen
node $go = RegionGrow i64x1 a=8 b=$hlen
node $ls4 = LocalSet i64x1 a=0 b=$c0
node $bk3 = Block i64x1 a=0 b=0
node $lp3 = Loop i64x1 proof=1 a=0 b=0
node $i3 = LocalGet i64x1 a=0 b=0
node $lt3 = CmpLt maskx1 a=$i3 b=$hlen
node $dn3 = MaskNot maskx1 a=$lt3 b=0
node $br3 = BrIf i64x1 a=$dn3 b=1
node $v3 = RegionLoad u8x1 a=1 b=$i3
node $st3 = RegionStore u8x1 a=8 b=$i3 c=$v3
node $n3 = Add i64x1 a=$i3 b=$c1
node $ls5 = LocalSet i64x1 a=0 b=$n3
node $ct3 = Br i64x1 a=0 b=0
node $e5 = End i64x1 a=0 b=0
node $e6 = End i64x1 a=0 b=0
node $fe = End i64x1 a=$c0 b=1
output $f
"#;

    let rl_standalone = TempFileGuard::new("mcp_codecs_app", "rl");
    let link_req = format!(
        r#"{{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{{"name":"rul_link_modules","arguments":{{"stdlib":["hex","base64","sha256"],"modules":["{}"],"entry":"app::chain","cap":"NONE","include_linked_rls":false,"output_rl_path":"{}"}}}}}}"#,
        escape_json_string(standalone_rls),
        escape_json_string(&rl_standalone.0.to_string_lossy()),
    );
    let link_resp = server.handle_line(&link_req);
    assert!(
        link_resp.contains("LINKED_OK") && !link_resp.contains(r#""isError":true"#),
        "rul_link_modules standalone codecs failed: {link_resp}"
    );
    let loaded = load_rl_file(&rl_standalone.0).map_err(|e| format!("load_rl_file: {e}"))?;
    let (ret_t0, out_t0) = run_tier0_stdout(&loaded, "mcp_chain")?;
    assert_eq!(ret_t0, 0);
    assert_eq!(
        std::str::from_utf8(&out_t0).map_err(|e| format!("utf8: {e}"))?,
        expected_chain
    );
    let out_aot = run_aot_stdout(&loaded, "mcp_chain")?;
    assert_eq!(out_t0, out_aot);

    // 2. RLFX shared library (`shared: true`) linked via `rul_link_modules` using `hex` + `base64` + `sha256`
    let rlfx_rls = r#"
cap NONE
import region hex.in 0
import region hex.out 1
import region base64.in 2
import region base64.out 3
import region sha256.msg 4
import region sha256.key 5
import region sha256.out 6
import region sha256.state 7
import func hex::init 0
import func hex::encode 1
import func base64::init 2
import func base64::encode_url 3
import func sha256::init 4
import func sha256::digest 5
c_export 0 func=6 sym="rul_b64_sha256_hex" params=buf_ro(8),buf_mut(9) ret=i64

proof 1 rule=loop_bound target=0 lo=0 hi=4096 witness=0
proof 2 rule=region_decl target=0 lo=0 hi=67108864 witness=u8:plain
proof 3 rule=region_decl target=1 lo=0 hi=67108864 witness=u8:plain
proof 4 rule=region_decl target=2 lo=0 hi=67108864 witness=u8:plain
proof 5 rule=region_decl target=3 lo=0 hi=67108864 witness=u8:plain
proof 6 rule=region_decl target=4 lo=0 hi=67108864 witness=u8:plain
proof 7 rule=region_decl target=5 lo=0 hi=65536 witness=u8:plain
proof 8 rule=region_decl target=6 lo=0 hi=4096 witness=u8:plain
proof 9 rule=region_decl target=7 lo=0 hi=256 witness=i64:plain
proof 10 rule=region_decl target=8 lo=0 hi=4096 witness=u8:plain
proof 11 rule=region_decl target=9 lo=0 hi=128 witness=u8:plain
proof 12 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 13 rule=func_sig target=1 lo=3 hi=i64,i64,i64 witness=i64
proof 14 rule=func_sig target=2 lo=0 hi=0 witness=i64
proof 15 rule=func_sig target=3 lo=4 hi=i64,i64,i64,i64 witness=i64
proof 16 rule=func_sig target=4 lo=0 hi=0 witness=i64
proof 17 rule=func_sig target=5 lo=3 hi=i64,i64,i64 witness=i64
proof 18 rule=func_sig target=6 lo=0 hi=0 witness=i64
proof 19 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 20 rule=func_region_effect func=0 slot=1 pre=owned post=owned
proof 21 rule=func_region_effect func=1 slot=0 pre=owned post=owned
proof 22 rule=func_region_effect func=1 slot=1 pre=owned post=owned
proof 23 rule=func_region_effect func=2 slot=2 pre=owned post=owned
proof 24 rule=func_region_effect func=2 slot=3 pre=owned post=owned
proof 25 rule=func_region_effect func=3 slot=2 pre=owned post=owned
proof 26 rule=func_region_effect func=3 slot=3 pre=owned post=owned
proof 27 rule=func_region_effect func=4 slot=4 pre=owned post=owned
proof 28 rule=func_region_effect func=4 slot=5 pre=owned post=owned
proof 29 rule=func_region_effect func=4 slot=6 pre=owned post=owned
proof 30 rule=func_region_effect func=4 slot=7 pre=owned post=owned
proof 31 rule=func_region_effect func=5 slot=4 pre=owned post=owned
proof 32 rule=func_region_effect func=5 slot=6 pre=owned post=owned
proof 33 rule=func_region_effect func=5 slot=7 pre=owned post=owned
proof 34 rule=func_region_effect func=6 slot=0 pre=owned post=owned
proof 35 rule=func_region_effect func=6 slot=1 pre=owned post=owned
proof 36 rule=func_region_effect func=6 slot=2 pre=owned post=owned
proof 37 rule=func_region_effect func=6 slot=3 pre=owned post=owned
proof 38 rule=func_region_effect func=6 slot=4 pre=owned post=owned
proof 39 rule=func_region_effect func=6 slot=5 pre=owned post=owned
proof 40 rule=func_region_effect func=6 slot=6 pre=owned post=owned
proof 41 rule=func_region_effect func=6 slot=7 pre=owned post=owned
proof 42 rule=func_region_effect func=6 slot=8 pre=leased post=leased
proof 43 rule=func_region_effect func=6 slot=9 pre=owned post=owned

node $f = Func i64x1 a=6 b=0
node $c0 = ConstI64 i64x1 const_i64=0
node $c1 = ConstI64 i64x1 const_i64=1
node $c64 = ConstI64 i64x1 const_i64=64
node $olen = RegionLen i64x1 a=9 b=0
node $o_sm = CmpLt maskx1 a=$olen b=$c64
node $if_o = If i64x1 a=$o_sm b=0
node $cn1 = ConstI64 i64x1 const_i64=-1
node $rt_o = Return i64x1 a=$cn1 b=0
node $en_o = End i64x1 a=0 b=0
node $r0 = Call i64x1 a=0 b=none c=none
node $r1 = Call i64x1 a=2 b=none c=none
node $r2 = Call i64x1 a=4 b=none c=none
node $ilen = RegionLen i64x1 a=8 b=0
node $ls0 = LocalSet i64x1 a=0 b=$c0
node $bk0 = Block i64x1 a=0 b=0
node $lp0 = Loop i64x1 proof=1 a=0 b=0
node $i0 = LocalGet i64x1 a=0 b=0
node $lt0 = CmpLt maskx1 a=$i0 b=$ilen
node $dn0 = MaskNot maskx1 a=$lt0 b=0
node $br0 = BrIf i64x1 a=$dn0 b=1
node $v0 = RegionLoad u8x1 a=8 b=$i0
node $st0 = RegionStore u8x1 a=2 b=$i0 c=$v0
node $n0 = Add i64x1 a=$i0 b=$c1
node $ls1 = LocalSet i64x1 a=0 b=$n0
node $ct0 = Br i64x1 a=0 b=0
node $e0 = End i64x1 a=0 b=0
node $e1 = End i64x1 a=0 b=0
node $ca_b = CallArg i64x1 a=$c0 b=$c0
node $blen = Call i64x1 a=3 b=$c0 c=$ilen
node $ls2 = LocalSet i64x1 a=0 b=$c0
node $bk1 = Block i64x1 a=0 b=0
node $lp1 = Loop i64x1 proof=1 a=0 b=0
node $i1 = LocalGet i64x1 a=0 b=0
node $lt1 = CmpLt maskx1 a=$i1 b=$blen
node $dn1 = MaskNot maskx1 a=$lt1 b=0
node $br1 = BrIf i64x1 a=$dn1 b=1
node $v1 = RegionLoad u8x1 a=3 b=$i1
node $st1 = RegionStore u8x1 a=4 b=$i1 c=$v1
node $n1 = Add i64x1 a=$i1 b=$c1
node $ls3 = LocalSet i64x1 a=0 b=$n1
node $ct1 = Br i64x1 a=0 b=0
node $e2 = End i64x1 a=0 b=0
node $e3 = End i64x1 a=0 b=0
node $ca_s = CallArg i64x1 a=$c0 b=none
node $dlen = Call i64x1 a=5 b=$c0 c=$blen
node $ls4 = LocalSet i64x1 a=0 b=$c0
node $bk2 = Block i64x1 a=0 b=0
node $lp2 = Loop i64x1 proof=1 a=0 b=0
node $i2 = LocalGet i64x1 a=0 b=0
node $lt2 = CmpLt maskx1 a=$i2 b=$dlen
node $dn2 = MaskNot maskx1 a=$lt2 b=0
node $br2 = BrIf i64x1 a=$dn2 b=1
node $v2 = RegionLoad u8x1 a=6 b=$i2
node $st2 = RegionStore u8x1 a=0 b=$i2 c=$v2
node $n2 = Add i64x1 a=$i2 b=$c1
node $ls5 = LocalSet i64x1 a=0 b=$n2
node $ct2 = Br i64x1 a=0 b=0
node $e4 = End i64x1 a=0 b=0
node $e5 = End i64x1 a=0 b=0
node $ca_h = CallArg i64x1 a=$c0 b=none
node $hlen = Call i64x1 a=1 b=$c0 c=$dlen
node $ls6 = LocalSet i64x1 a=0 b=$c0
node $bk3 = Block i64x1 a=0 b=0
node $lp3 = Loop i64x1 proof=1 a=0 b=0
node $i3 = LocalGet i64x1 a=0 b=0
node $lt3 = CmpLt maskx1 a=$i3 b=$hlen
node $dn3 = MaskNot maskx1 a=$lt3 b=0
node $br3 = BrIf i64x1 a=$dn3 b=1
node $v3 = RegionLoad u8x1 a=1 b=$i3
node $st3 = RegionStore u8x1 a=9 b=$i3 c=$v3
node $n3 = Add i64x1 a=$i3 b=$c1
node $ls7 = LocalSet i64x1 a=0 b=$n3
node $ct3 = Br i64x1 a=0 b=0
node $e6 = End i64x1 a=0 b=0
node $e7 = End i64x1 a=0 b=0
node $fe = End i64x1 a=$hlen b=1
output $f
"#;

    let rl_shared = TempFileGuard::new("mcp_codecs_rlfx", "rl");
    let so_shared = TempFileGuard::new("mcp_codecs_rlfx", "so");
    let hdr_shared = TempFileGuard::new("mcp_codecs_rlfx", "h");

    let slink_req = format!(
        r#"{{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{{"name":"rul_link_modules","arguments":{{"stdlib":["hex","base64","sha256"],"modules":["{}"],"shared":true,"cap":"NONE","include_linked_rls":false,"output_rl_path":"{}"}}}}}}"#,
        escape_json_string(rlfx_rls),
        escape_json_string(&rl_shared.0.to_string_lossy()),
    );
    let slink_resp = server.handle_line(&slink_req);
    assert!(
        slink_resp.contains("LINKED_OK") && !slink_resp.contains(r#""isError":true"#),
        "rul_link_modules RLFX shared codecs failed: {slink_resp}"
    );

    let shared_prog = load_rl_file(&rl_shared.0).map_err(|e| format!("load shared rl: {e}"))?;
    let _ = verify_shared_library(&shared_prog)
        .map_err(|d| format!("verify_shared_library failed: {d}"))?;

    // Execute the exported C-ABI function through Tier 0 export oracle
    let mut out_buf = vec![0u8; 64];
    let mut args = [
        Tier0ExportArg::BufRo(b"rul"),
        Tier0ExportArg::BufMut(&mut out_buf),
    ];
    let abi_res = execute_tier0_export_call(&shared_prog, "rul_b64_sha256_hex", &mut args)
        .map_err(|e| format!("Tier 0 export call failed: {e}"))?;
    assert_eq!(abi_res.status, RUL_ABI_OK);
    assert_eq!(abi_res.bits, 64);
    assert_eq!(
        std::str::from_utf8(&out_buf).map_err(|e| format!("utf8: {e}"))?,
        expected_chain
    );

    // Compile RLFX shared library + C header through MCP `rul_compile_standalone`
    let comp_req = format!(
        r#"{{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{{"name":"rul_compile_standalone","arguments":{{"rl_path":"{}","output_path":"{}","shared":true,"header_path":"{}"}}}}}}"#,
        escape_json_string(&rl_shared.0.to_string_lossy()),
        escape_json_string(&so_shared.0.to_string_lossy()),
        escape_json_string(&hdr_shared.0.to_string_lossy()),
    );
    let comp_resp = server.handle_line(&comp_req);
    assert!(
        !comp_resp.contains(r#""isError":true"#),
        "rul_compile_standalone shared failed: {comp_resp}"
    );
    let so_bytes = fs::read(&so_shared.0).map_err(|e| format!("read .so: {e}"))?;
    assert!(so_bytes.len() > 4096, "shared library too small");
    let hdr_text = fs::read_to_string(&hdr_shared.0).map_err(|e| format!("read .h: {e}"))?;
    assert!(
        hdr_text.contains("rul_b64_sha256_hex"),
        "C header missing export symbol"
    );
    Ok(())
}

// ============================================================================
// AC-3 (Part 1): sqlite_stmt >8 KiB SQL and >256 KiB TEXT/BLOB auto-grow
// ============================================================================

#[test]
fn sqlite_stmt_large_sql_and_blob_above_64k_tier0_vs_aot() -> Result<(), String> {
    let stmt_src =
        stdlib_module_source("sqlite_stmt").ok_or("missing embedded stdlib/sqlite_stmt")?;
    let stmt_mod = assemble_rls(stmt_src).map_err(|e| format!("assemble sqlite_stmt: {e}"))?;
    let _ = verify_module(&stmt_mod).map_err(|d| format!("verify_module sqlite_stmt: {d}"))?;

    // Construct a > 8 KiB SQL DDL statement (9,000+ bytes using an SQL comment pad)
    let mut big_ddl =
        String::from("CREATE TABLE big_docs(id INTEGER PRIMARY KEY, body TEXT, raw BLOB); /* ");
    for _ in 0..9000 {
        big_ddl.push('X');
    }
    big_ddl.push_str(" */");
    assert!(big_ddl.len() > 8192);

    let mem_path = b":memory:";
    let ins_sql = b"INSERT INTO big_docs(id, body, raw) VALUES(?, ?, ?)";
    let sel_sql = b"SELECT body, raw FROM big_docs WHERE id = ?";

    let mut pack = BlobPack::new();
    let p_path = pack.push(mem_path);
    let p_ddl = pack.push(big_ddl.as_bytes());
    let p_ins = pack.push(ins_sql);
    let p_sel = pack.push(sel_sql);
    let seg0_hex = bytes_to_hex(&pack.bytes);

    let text_len: i64 = 280_000; // > 256 KiB
    let blob_len: i64 = 300_000; // > 256 KiB

    // Compute expected rolling byte sums for text & blob
    let mut exp_text_sum: i64 = 0;
    for i in 0..text_len {
        exp_text_sum += 65 + (i % 26); // 'A'..'Z'
    }
    let mut exp_blob_sum: i64 = 0;
    for i in 0..blob_len {
        exp_blob_sum += (i * 7 + 13) & 255;
    }

    let caller_rls = format!(
        r#"cap FFI|DIVERGE
import region sqlitx.handles 0
import region sqlitx.sql 1
import region sqlitx.buf 2
import region sqlitx.null 3
import func sqlitx::init 0
import func sqlitx::open 1
import func sqlitx::close 2
import func sqlitx::exec 3
import func sqlitx::prepare 4
import func sqlitx::bind_text 5
import func sqlitx::bind_blob 6
import func sqlitx::bind_int64 7
import func sqlitx::step 8
import func sqlitx::finalize 9
import func sqlitx::column_text 10
import func sqlitx::column_blob 11
export func app::run 13

data seg 0 hex "{seg0_hex}"
proof 2 rule=region_decl target=0 lo=0 hi=64 witness=i64:plain
proof 3 rule=region_decl target=1 lo=0 hi=1048576 witness=u8:plain
proof 4 rule=region_decl target=2 lo=0 hi=67108864 witness=u8:plain
proof 5 rule=region_decl target=3 lo=0 hi=16 witness=u8:plain
proof 6 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 7 rule=func_sig target=1 lo=1 hi=i64 witness=i64
proof 8 rule=func_sig target=2 lo=0 hi=0 witness=i64
proof 9 rule=func_sig target=3 lo=1 hi=i64 witness=i64
proof 10 rule=func_sig target=4 lo=2 hi=i64,i64 witness=i64
proof 11 rule=func_sig target=5 lo=3 hi=i64,i64,i64 witness=i64
proof 12 rule=func_sig target=6 lo=3 hi=i64,i64,i64 witness=i64
proof 13 rule=func_sig target=7 lo=3 hi=i64,i64,i64 witness=i64
proof 14 rule=func_sig target=8 lo=1 hi=i64 witness=i64
proof 15 rule=func_sig target=9 lo=1 hi=i64 witness=i64
proof 16 rule=func_sig target=10 lo=2 hi=i64,i64 witness=i64
proof 17 rule=func_sig target=11 lo=2 hi=i64,i64 witness=i64
proof 18 rule=func_sig target=12 lo=2 hi=i64,i64 witness=i64
proof 19 rule=func_sig target=13 lo=0 hi=0 witness=i64
proof 20 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 21 rule=func_region_effect func=0 slot=1 pre=owned post=owned
proof 22 rule=func_region_effect func=0 slot=2 pre=owned post=owned
proof 23 rule=func_region_effect func=0 slot=3 pre=owned post=owned
proof 24 rule=func_region_effect func=1 slot=0 pre=owned post=owned
proof 25 rule=func_region_effect func=1 slot=1 pre=owned post=owned
proof 26 rule=func_region_effect func=1 slot=3 pre=owned post=owned
proof 27 rule=func_region_effect func=2 slot=0 pre=owned post=owned
proof 28 rule=func_region_effect func=3 slot=0 pre=owned post=owned
proof 29 rule=func_region_effect func=3 slot=1 pre=owned post=owned
proof 30 rule=func_region_effect func=3 slot=3 pre=owned post=owned
proof 31 rule=func_region_effect func=4 slot=0 pre=owned post=owned
proof 32 rule=func_region_effect func=4 slot=1 pre=owned post=owned
proof 33 rule=func_region_effect func=4 slot=3 pre=owned post=owned
proof 34 rule=func_region_effect func=5 slot=0 pre=owned post=owned
proof 35 rule=func_region_effect func=5 slot=2 pre=owned post=owned
proof 36 rule=func_region_effect func=6 slot=0 pre=owned post=owned
proof 37 rule=func_region_effect func=6 slot=2 pre=owned post=owned
proof 38 rule=func_region_effect func=7 slot=0 pre=owned post=owned
proof 39 rule=func_region_effect func=8 slot=0 pre=owned post=owned
proof 40 rule=func_region_effect func=9 slot=0 pre=owned post=owned
proof 41 rule=func_region_effect func=10 slot=0 pre=owned post=owned
proof 42 rule=func_region_effect func=10 slot=2 pre=owned post=owned
proof 43 rule=func_region_effect func=11 slot=0 pre=owned post=owned
proof 44 rule=func_region_effect func=11 slot=2 pre=owned post=owned
proof 45 rule=func_region_effect func=12 slot=1 pre=owned post=owned
proof 46 rule=func_region_effect func=13 slot=0 pre=owned post=owned
proof 47 rule=func_region_effect func=13 slot=1 pre=owned post=owned
proof 48 rule=func_region_effect func=13 slot=2 pre=owned post=owned
proof 49 rule=func_region_effect func=13 slot=3 pre=owned post=owned

# func 12: load_sql(soff, len) -> len (auto-grows sqlitx.sql if needed for len+1)
node $fn_12 = Func i64x1 a=12 b=0
node $f12_o = LocalGet i64x1 a=0 b=0
node $f12_l = LocalGet i64x1 a=1 b=0
node $f12_z = ConstI64 i64x1 const_i64=0
node $f12_1 = ConstI64 i64x1 const_i64=1
node $f12_need = Add i64x1 a=$f12_l b=$f12_1
node $f12_cur = RegionLen i64x1 a=1 b=0
node $f12_ltg = CmpLt maskx1 a=$f12_cur b=$f12_need
node $f12_ifg = If i64x1 a=$f12_ltg b=0
node $f12_d = Sub i64x1 a=$f12_need b=$f12_cur
node $f12_g = RegionGrow i64x1 a=1 b=$f12_d
node $f12_eg = End i64x1 a=0 b=0
node $f12_si = LocalSet i64x1 a=2 b=$f12_z
node $f12_blk = Block i64x1 a=0 b=0
node $f12_lp = Loop i64x1 a=0 b=0
node $f12_i = LocalGet i64x1 a=2 b=0
node $f12_lt = CmpLt maskx1 a=$f12_i b=$f12_l
node $f12_dn = MaskNot maskx1 a=$f12_lt b=0
node $f12_br = BrIf i64x1 a=$f12_dn b=1
node $f12_p = Add i64x1 a=$f12_o b=$f12_i
node $f12_b = ConstDataLoad u8x1 a=0 b=$f12_p
node $f12_st = RegionStore u8x1 a=1 b=$f12_i c=$f12_b
node $f12_n = Add i64x1 a=$f12_i b=$f12_1
node $f12_si2 = LocalSet i64x1 a=2 b=$f12_n
node $f12_ct = Br i64x1 a=0 b=0
node $f12_e1 = End i64x1 a=0 b=0
node $f12_e2 = End i64x1 a=0 b=0
node $f12_end = End i64x1 a=$f12_l b=1

# func 13: app::run() -> 999 on success
node $fn_13 = Func i64x1 a=13 b=0
node $c0 = ConstI64 i64x1 const_i64=0
node $c1 = ConstI64 i64x1 const_i64=1
node $c2 = ConstI64 i64x1 const_i64=2
node $c3 = ConstI64 i64x1 const_i64=3
node $c7 = ConstI64 i64x1 const_i64=7
node $c13 = ConstI64 i64x1 const_i64=13
node $c26 = ConstI64 i64x1 const_i64=26
node $c65 = ConstI64 i64x1 const_i64=65
node $c255 = ConstI64 i64x1 const_i64=255
node $c64k = ConstI64 i64x1 const_i64=65536
node $tlen = ConstI64 i64x1 const_i64={text_len}
node $blen = ConstI64 i64x1 const_i64={blob_len}

# 1. init() must keep upfront RegionNew sizes at 4096 B and 65536 B (zero RAM bloat)
node $r_init = Call i64x1 a=0 b=none c=none
{chk_init}
node $init_sqllen = RegionLen i64x1 a=1 b=0
{chk_sqllen}
node $init_buflen = RegionLen i64x1 a=2 b=0
{chk_buflen}

# 2. open(":memory:") and exec > 8 KiB SQL DDL (load_sql grows sqlitx.sql past 8 KiB)
node $p_po = ConstI64 i64x1 const_i64={po}
node $p_pl = ConstI64 i64x1 const_i64={pl}
node $cp_p = Call i64x1 a=12 b=$p_po c=$p_pl
node $r_open = Call i64x1 a=1 b=$p_pl c=none
{chk_open}
node $p_do = ConstI64 i64x1 const_i64={doff}
node $p_dl = ConstI64 i64x1 const_i64={dlen}
node $cp_d = Call i64x1 a=12 b=$p_do c=$p_dl
node $r_exec = Call i64x1 a=3 b=$p_dl c=none
{chk_exec}

# 3. Prepare INSERT, grow sqlitx.buf to 300,000 B, bind 280 KiB TEXT and 300 KiB BLOB
node $p_io = ConstI64 i64x1 const_i64={ioff}
node $p_il = ConstI64 i64x1 const_i64={ilen}
node $cp_i = Call i64x1 a=12 b=$p_io c=$p_il
node $r_prep1 = Call i64x1 a=4 b=$p_il c=$c1
{chk_prep1}
node $ca_id = CallArg i64x1 a=$c1 b=none
node $r_bid = Call i64x1 a=7 b=$c1 c=$c1
{chk_bid}
node $d_buf = Sub i64x1 a=$blen b=$c64k
node $g_buf = RegionGrow i64x1 a=2 b=$d_buf
# Fill 280,000 B TEXT pattern ('A' + i%26)
node $ls_t0 = LocalSet i64x1 a=0 b=$c0
node $blk_t = Block i64x1 a=0 b=0
node $lp_t = Loop i64x1 a=0 b=0
node $ti = LocalGet i64x1 a=0 b=0
node $tlt = CmpLt maskx1 a=$ti b=$tlen
node $tdn = MaskNot maskx1 a=$tlt b=0
node $tbr = BrIf i64x1 a=$tdn b=1
node $tm = Rem i64x1 a=$ti b=$c26
node $tv = Add i64x1 a=$c65 b=$tm
node $tvu = Cast u8x1 a=$tv b=0
node $tst = RegionStore u8x1 a=2 b=$ti c=$tvu
node $tn = Add i64x1 a=$ti b=$c1
node $ls_t1 = LocalSet i64x1 a=0 b=$tn
node $tct = Br i64x1 a=0 b=0
node $te1 = End i64x1 a=0 b=0
node $te2 = End i64x1 a=0 b=0
node $ca_bt = CallArg i64x1 a=$tlen b=none
node $r_bt = Call i64x1 a=5 b=$c1 c=$c2
{chk_bt}
# Fill 300,000 B BLOB pattern ((i*7 + 13) & 255)
node $ls_b0 = LocalSet i64x1 a=0 b=$c0
node $blk_b = Block i64x1 a=0 b=0
node $lp_b = Loop i64x1 a=0 b=0
node $bi = LocalGet i64x1 a=0 b=0
node $blt = CmpLt maskx1 a=$bi b=$blen
node $bdn = MaskNot maskx1 a=$blt b=0
node $bbr = BrIf i64x1 a=$bdn b=1
node $bm = Mul i64x1 a=$bi b=$c7
node $ba = Add i64x1 a=$bm b=$c13
node $bv = BitAnd i64x1 a=$ba b=$c255
node $bvu = Cast u8x1 a=$bv b=0
node $bst = RegionStore u8x1 a=2 b=$bi c=$bvu
node $bn = Add i64x1 a=$bi b=$c1
node $ls_b1 = LocalSet i64x1 a=0 b=$bn
node $bct = Br i64x1 a=0 b=0
node $be1 = End i64x1 a=0 b=0
node $be2 = End i64x1 a=0 b=0
node $ca_bb = CallArg i64x1 a=$blen b=none
node $r_bb = Call i64x1 a=6 b=$c1 c=$c3
{chk_bb}
node $r_step1 = Call i64x1 a=8 b=$c1 c=none
{chk_step1}

# 4. Prepare SELECT, shrink sqlitx.buf BACK to 65536 B, then read >256 KiB TEXT & BLOB via auto-grow!
node $p_so = ConstI64 i64x1 const_i64={soff}
node $p_sl = ConstI64 i64x1 const_i64={slen}
node $cp_s = Call i64x1 a=12 b=$p_so c=$p_sl
node $r_prep2 = Call i64x1 a=4 b=$p_sl c=$c2
{chk_prep2}
node $ca_id2 = CallArg i64x1 a=$c1 b=none
node $r_bid2 = Call i64x1 a=7 b=$c2 c=$c1
{chk_bid2}
node $r_step2 = Call i64x1 a=8 b=$c2 c=none
{chk_step2}

# Shrink sqlitx.buf back to 64 KiB to prove column_text auto-grows it!
node $shrink1 = RegionNew u8x1 a=2 b=$c64k
node $r_ct = Call i64x1 a=10 b=$c2 c=$c0
{chk_ct}
# Sum all 280,000 TEXT bytes
node $ls_s0 = LocalSet i64x1 a=0 b=$c0
node $ls_acc0 = LocalSet i64x1 a=1 b=$c0
node $blk_st = Block i64x1 a=0 b=0
node $lp_st = Loop i64x1 a=0 b=0
node $sti = LocalGet i64x1 a=0 b=0
node $stlt = CmpLt maskx1 a=$sti b=$tlen
node $stdn = MaskNot maskx1 a=$stlt b=0
node $stbr = BrIf i64x1 a=$stdn b=1
node $stb = RegionLoad u8x1 a=2 b=$sti
node $stbi = Cast i64x1 a=$stb b=0
node $stac = LocalGet i64x1 a=1 b=0
node $stac2 = Add i64x1 a=$stac b=$stbi
node $ls_ac1 = LocalSet i64x1 a=1 b=$stac2
node $stn = Add i64x1 a=$sti b=$c1
node $ls_s1 = LocalSet i64x1 a=0 b=$stn
node $stct = Br i64x1 a=0 b=0
node $ste1 = End i64x1 a=0 b=0
node $ste2 = End i64x1 a=0 b=0
node $got_tsum = LocalGet i64x1 a=1 b=0
{chk_tsum}

# Shrink sqlitx.buf back to 64 KiB again to prove column_blob auto-grows it!
node $shrink2 = RegionNew u8x1 a=2 b=$c64k
node $r_cb = Call i64x1 a=11 b=$c2 c=$c1
{chk_cb}
# Sum all 300,000 BLOB bytes
node $ls_sb0 = LocalSet i64x1 a=0 b=$c0
node $ls_bac0 = LocalSet i64x1 a=1 b=$c0
node $blk_sb = Block i64x1 a=0 b=0
node $lp_sb = Loop i64x1 a=0 b=0
node $sbi = LocalGet i64x1 a=0 b=0
node $sblt = CmpLt maskx1 a=$sbi b=$blen
node $sbdn = MaskNot maskx1 a=$sblt b=0
node $sbbr = BrIf i64x1 a=$sbdn b=1
node $sbb = RegionLoad u8x1 a=2 b=$sbi
node $sbbi = Cast i64x1 a=$sbb b=0
node $sbac = LocalGet i64x1 a=1 b=0
node $sbac2 = Add i64x1 a=$sbac b=$sbbi
node $ls_bac1 = LocalSet i64x1 a=1 b=$sbac2
node $sbn = Add i64x1 a=$sbi b=$c1
node $ls_sb1 = LocalSet i64x1 a=0 b=$sbn
node $sbct = Br i64x1 a=0 b=0
node $sbe1 = End i64x1 a=0 b=0
node $sbe2 = End i64x1 a=0 b=0
node $got_bsum = LocalGet i64x1 a=1 b=0
{chk_bsum}

node $r_f1 = Call i64x1 a=9 b=$c1 c=none
node $r_f2 = Call i64x1 a=9 b=$c2 c=none
node $r_cl = Call i64x1 a=2 b=none c=none
{chk_cl}
node $c999 = ConstI64 i64x1 const_i64=999
node $end_main = End i64x1 a=$c999 b=1
output $fn_13
"#,
        po = p_path.0,
        pl = p_path.1,
        doff = p_ddl.0,
        dlen = p_ddl.1,
        ioff = p_ins.0,
        ilen = p_ins.1,
        soff = p_sel.0,
        slen = p_sel.1,
        chk_init = rls_assert_eq("a01", "$r_init", 0, 1001),
        chk_sqllen = rls_assert_eq("a02", "$init_sqllen", 4096, 1002),
        chk_buflen = rls_assert_eq("a03", "$init_buflen", 65536, 1003),
        chk_open = rls_assert_eq("a04", "$r_open", 0, 1004),
        chk_exec = rls_assert_eq("a05", "$r_exec", 0, 1005),
        chk_prep1 = rls_assert_eq("a06", "$r_prep1", 0, 1006),
        chk_bid = rls_assert_eq("a07", "$r_bid", 0, 1007),
        chk_bt = rls_assert_eq("a08", "$r_bt", 0, 1008),
        chk_bb = rls_assert_eq("a09", "$r_bb", 0, 1009),
        chk_step1 = rls_assert_eq("a10", "$r_step1", 101, 1010),
        chk_prep2 = rls_assert_eq("a11", "$r_prep2", 0, 1011),
        chk_bid2 = rls_assert_eq("a12", "$r_bid2", 0, 1012),
        chk_step2 = rls_assert_eq("a13", "$r_step2", 100, 1013),
        chk_ct = rls_assert_eq("a14", "$r_ct", text_len, 1014),
        chk_tsum = rls_assert_eq("a15", "$got_tsum", exp_text_sum, 1015),
        chk_cb = rls_assert_eq("a16", "$r_cb", blob_len, 1016),
        chk_bsum = rls_assert_eq("a17", "$got_bsum", exp_blob_sum, 1017),
        chk_cl = rls_assert_eq("a18", "$r_cl", 0, 1018),
    );

    let caller = assemble_rls(&caller_rls).map_err(|e| format!("assemble sqlite caller: {e}"))?;
    let report = link_modules(&[stmt_mod, caller], &LinkOptions::default())
        .map_err(|e| format!("link sqlite large: {e}"))?;
    verify_program(&report.program).map_err(|d| format!("verify linked sqlite large: {d}"))?;

    let (t0, _) = run_tier0_stdout(&report.program, "sqlite_large")?;
    assert_eq!(t0, 999, "Tier 0 large SQL/BLOB failed at check {t0}");
    let aot = run_aot_i64(&report.program, "sqlite_large")?;
    assert_eq!(aot, 999, "AOT large SQL/BLOB failed at check {aot}");
    Ok(())
}

// ============================================================================
// AC-3 (Part 2): http_client & ws_frame > 1 MiB payloads (Content-Length,
//                Transfer-Encoding: chunked, masked WS) + runtime max guards
// ============================================================================

#[test]
fn http_client_and_ws_frame_multi_mib_and_max_body_guard_tier0_vs_aot() -> Result<(), String> {
    let httpc_src =
        stdlib_module_source("http_client").ok_or("missing embedded stdlib/http_client")?;
    let ws_src = stdlib_module_source("ws_frame").ok_or("missing embedded stdlib/ws_frame")?;
    let httpc_mod = assemble_rls(httpc_src).map_err(|e| format!("assemble http_client: {e}"))?;
    let ws_mod = assemble_rls(ws_src).map_err(|e| format!("assemble ws_frame: {e}"))?;
    assert_cap_none_plain_lo0_bounded(&httpc_mod, "http_client")?;
    assert_cap_none_plain_lo0_bounded(&ws_mod, "ws_frame")?;
    let _ = verify_module(&httpc_mod).map_err(|d| format!("verify_module http_client: {d}"))?;
    let _ = verify_module(&ws_mod).map_err(|d| format!("verify_module ws_frame: {d}"))?;

    // > 1 MiB payload (1,050,000 bytes > 1,048,576 B)
    let big_len: i64 = 1_050_000;
    let chunk1_len: i64 = 524_288; // 0x80000
    let chunk2_len: i64 = big_len - chunk1_len; // 525,712 = 0x80590
    assert_eq!(format!("{chunk1_len:x}"), "80000");
    assert_eq!(format!("{chunk2_len:x}"), "80590");

    // Expected sum of deterministic byte pattern: b[i] = (i * 13 + 7) & 255
    let mut exp_big_sum: i64 = 0;
    for i in 0..big_len {
        exp_big_sum += (i * 13 + 7) & 255;
    }

    let cl_hdr = format!("HTTP/1.1 200 OK\r\nContent-Length: {big_len}\r\n\r\n");
    let chk_hdr = "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n80000\r\n";
    let chk_mid = "\r\n80590\r\n";
    let chk_end = "\r\n0\r\n\r\n";
    let small_cl_over = "HTTP/1.1 200 OK\r\nContent-Length: 2048\r\n\r\n";
    let small_chk_over = "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n800\r\n";
    let small_cl_ok_hdr = "HTTP/1.1 200 OK\r\nContent-Length: 64\r\n\r\n";
    let path_str = "/upload";
    let host_str = "api.local";

    let mut pack = BlobPack::new();
    let p_cl_hdr = pack.push(cl_hdr.as_bytes());
    let p_chk_hdr = pack.push(chk_hdr.as_bytes());
    let p_chk_mid = pack.push(chk_mid.as_bytes());
    let p_chk_end = pack.push(chk_end.as_bytes());
    let p_cl_over = pack.push(small_cl_over.as_bytes());
    let p_chk_over = pack.push(small_chk_over.as_bytes());
    let p_cl_ok = pack.push(small_cl_ok_hdr.as_bytes());
    let p_path = pack.push(path_str.as_bytes());
    let p_host = pack.push(host_str.as_bytes());
    let seg0_hex = bytes_to_hex(&pack.bytes);

    let caller_rls = format!(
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
import func httpc::req_finish 3
import func httpc::resp_reset 4
import func httpc::resp_parse 5
import func httpc::resp_status 6
import func httpc::resp_body_len 7
import func httpc::set_max_body 8
import func ws::init 9
import func ws::encode_frame 10
import func ws::decode_frame 11
import func ws::frame_fin 12
import func ws::frame_opcode 13
import func ws::frame_payload_len 14
import func ws::set_max_payload 15
export func app::run 24

proof 1 rule=loop_bound target=0 lo=0 hi=512 witness=0
proof 2 rule=loop_bound target=0 lo=0 hi=4096 witness=0
data seg 0 hex "{seg0_hex}"
proof 4 rule=region_decl target=0 lo=0 hi=68157440 witness=u8:plain
proof 5 rule=region_decl target=1 lo=0 hi=68157440 witness=u8:plain
proof 6 rule=region_decl target=2 lo=0 hi=67108864 witness=u8:plain
proof 7 rule=region_decl target=3 lo=0 hi=65536 witness=u8:plain
proof 8 rule=region_decl target=4 lo=0 hi=64 witness=i64:plain
proof 9 rule=region_decl target=5 lo=0 hi=67108880 witness=u8:plain
proof 10 rule=region_decl target=6 lo=0 hi=67108880 witness=u8:plain
proof 11 rule=region_decl target=7 lo=0 hi=67108864 witness=u8:plain
proof 12 rule=region_decl target=8 lo=0 hi=16 witness=i64:plain

proof 13 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 14 rule=func_sig target=1 lo=2 hi=i64,i64 witness=i64
proof 15 rule=func_sig target=2 lo=3 hi=i64,i64,i64 witness=i64
proof 16 rule=func_sig target=3 lo=3 hi=i64,i64,i64 witness=i64
proof 17 rule=func_sig target=4 lo=0 hi=0 witness=i64
proof 18 rule=func_sig target=5 lo=2 hi=i64,i64 witness=i64
proof 19 rule=func_sig target=6 lo=0 hi=0 witness=i64
proof 20 rule=func_sig target=7 lo=0 hi=0 witness=i64
proof 21 rule=func_sig target=8 lo=1 hi=i64 witness=i64
proof 22 rule=func_sig target=9 lo=0 hi=0 witness=i64
proof 23 rule=func_sig target=10 lo=4 hi=i64,i64,i64,i64 witness=i64
proof 24 rule=func_sig target=11 lo=3 hi=i64,i64,i64 witness=i64
proof 25 rule=func_sig target=12 lo=0 hi=0 witness=i64
proof 26 rule=func_sig target=13 lo=0 hi=0 witness=i64
proof 27 rule=func_sig target=14 lo=0 hi=0 witness=i64
proof 28 rule=func_sig target=15 lo=1 hi=i64 witness=i64
# Local helper funcs 16..23 + entry 24
proof 29 rule=func_sig target=16 lo=3 hi=i64,i64,i64 witness=i64
proof 30 rule=func_sig target=17 lo=3 hi=i64,i64,i64 witness=i64
proof 31 rule=func_sig target=18 lo=3 hi=i64,i64,i64 witness=i64
proof 32 rule=func_sig target=19 lo=1 hi=i64 witness=i64
proof 33 rule=func_sig target=20 lo=2 hi=i64,i64 witness=i64
proof 34 rule=func_sig target=21 lo=1 hi=i64 witness=i64
proof 35 rule=func_sig target=22 lo=1 hi=i64 witness=i64
proof 36 rule=func_sig target=23 lo=1 hi=i64 witness=i64
proof 37 rule=func_sig target=24 lo=0 hi=0 witness=i64

proof 38 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 39 rule=func_region_effect func=0 slot=1 pre=owned post=owned
proof 40 rule=func_region_effect func=0 slot=2 pre=owned post=owned
proof 41 rule=func_region_effect func=0 slot=3 pre=owned post=owned
proof 42 rule=func_region_effect func=0 slot=4 pre=owned post=owned
proof 43 rule=func_region_effect func=1 slot=none pre=owned post=owned
proof 44 rule=func_region_effect func=2 slot=0 pre=owned post=owned
proof 45 rule=func_region_effect func=2 slot=3 pre=owned post=owned
proof 46 rule=func_region_effect func=2 slot=4 pre=owned post=owned
proof 47 rule=func_region_effect func=3 slot=0 pre=owned post=owned
proof 48 rule=func_region_effect func=3 slot=2 pre=owned post=owned
proof 49 rule=func_region_effect func=3 slot=4 pre=owned post=owned
proof 50 rule=func_region_effect func=4 slot=4 pre=owned post=owned
proof 51 rule=func_region_effect func=5 slot=1 pre=owned post=owned
proof 52 rule=func_region_effect func=5 slot=2 pre=owned post=owned
proof 53 rule=func_region_effect func=5 slot=4 pre=owned post=owned
proof 54 rule=func_region_effect func=6 slot=4 pre=owned post=owned
proof 55 rule=func_region_effect func=7 slot=4 pre=owned post=owned
proof 56 rule=func_region_effect func=8 slot=4 pre=owned post=owned
proof 57 rule=func_region_effect func=9 slot=5 pre=owned post=owned
proof 58 rule=func_region_effect func=9 slot=6 pre=owned post=owned
proof 59 rule=func_region_effect func=9 slot=7 pre=owned post=owned
proof 60 rule=func_region_effect func=9 slot=8 pre=owned post=owned
proof 61 rule=func_region_effect func=10 slot=6 pre=owned post=owned
proof 62 rule=func_region_effect func=10 slot=7 pre=owned post=owned
proof 63 rule=func_region_effect func=10 slot=8 pre=owned post=owned
proof 64 rule=func_region_effect func=11 slot=5 pre=owned post=owned
proof 65 rule=func_region_effect func=11 slot=7 pre=owned post=owned
proof 66 rule=func_region_effect func=11 slot=8 pre=owned post=owned
proof 67 rule=func_region_effect func=12 slot=8 pre=owned post=owned
proof 68 rule=func_region_effect func=13 slot=8 pre=owned post=owned
proof 69 rule=func_region_effect func=14 slot=8 pre=owned post=owned
proof 70 rule=func_region_effect func=15 slot=8 pre=owned post=owned
proof 71 rule=func_region_effect func=16 slot=1 pre=owned post=owned
proof 72 rule=func_region_effect func=17 slot=3 pre=owned post=owned
proof 73 rule=func_region_effect func=18 slot=1 pre=owned post=owned
proof 74 rule=func_region_effect func=19 slot=2 pre=owned post=owned
proof 75 rule=func_region_effect func=20 slot=7 pre=owned post=owned
proof 76 rule=func_region_effect func=21 slot=5 pre=owned post=owned
proof 77 rule=func_region_effect func=21 slot=6 pre=owned post=owned
proof 78 rule=func_region_effect func=22 slot=7 pre=owned post=owned
proof 79 rule=func_region_effect func=23 slot=2 pre=owned post=owned
proof 80 rule=func_region_effect func=24 slot=0 pre=owned post=owned
proof 81 rule=func_region_effect func=24 slot=1 pre=owned post=owned
proof 82 rule=func_region_effect func=24 slot=2 pre=owned post=owned
proof 83 rule=func_region_effect func=24 slot=3 pre=owned post=owned
proof 84 rule=func_region_effect func=24 slot=4 pre=owned post=owned
proof 85 rule=func_region_effect func=24 slot=5 pre=owned post=owned
proof 86 rule=func_region_effect func=24 slot=6 pre=owned post=owned
proof 87 rule=func_region_effect func=24 slot=7 pre=owned post=owned
proof 88 rule=func_region_effect func=24 slot=8 pre=owned post=owned

# func 16: copy_seg_to_rx(soff, len, dst_off) -> dst_off + len (auto-grows httpc.rx)
node $fn_16 = Func i64x1 a=16 b=0
node $f16_so = LocalGet i64x1 a=0 b=0
node $f16_ln = LocalGet i64x1 a=1 b=0
node $f16_do = LocalGet i64x1 a=2 b=0
node $f16_z = ConstI64 i64x1 const_i64=0
node $f16_1 = ConstI64 i64x1 const_i64=1
node $f16_endp = Add i64x1 a=$f16_do b=$f16_ln
node $f16_cur = RegionLen i64x1 a=1 b=0
node $f16_ltg = CmpLt maskx1 a=$f16_cur b=$f16_endp
node $f16_ifg = If i64x1 a=$f16_ltg b=0
node $f16_d = Sub i64x1 a=$f16_endp b=$f16_cur
node $f16_g = RegionGrow i64x1 a=1 b=$f16_d
node $f16_eg = End i64x1 a=0 b=0
node $f16_si = LocalSet i64x1 a=3 b=$f16_z
node $f16_blk = Block i64x1 a=0 b=0
node $f16_lp = Loop i64x1 proof=2 a=0 b=0
node $f16_i = LocalGet i64x1 a=3 b=0
node $f16_lt = CmpLt maskx1 a=$f16_i b=$f16_ln
node $f16_dn = MaskNot maskx1 a=$f16_lt b=0
node $f16_br = BrIf i64x1 a=$f16_dn b=1
node $f16_p = Add i64x1 a=$f16_so b=$f16_i
node $f16_b = ConstDataLoad u8x1 a=0 b=$f16_p
node $f16_dp = Add i64x1 a=$f16_do b=$f16_i
node $f16_st = RegionStore u8x1 a=1 b=$f16_dp c=$f16_b
node $f16_n = Add i64x1 a=$f16_i b=$f16_1
node $f16_si2 = LocalSet i64x1 a=3 b=$f16_n
node $f16_ct = Br i64x1 a=0 b=0
node $f16_e1 = End i64x1 a=0 b=0
node $f16_e2 = End i64x1 a=0 b=0
node $f16_end = End i64x1 a=$f16_endp b=1

# func 17: copy_seg_to_scratch(soff, len, dst_off) -> dst_off + len
node $fn_17 = Func i64x1 a=17 b=0
node $f17_so = LocalGet i64x1 a=0 b=0
node $f17_ln = LocalGet i64x1 a=1 b=0
node $f17_do = LocalGet i64x1 a=2 b=0
node $f17_z = ConstI64 i64x1 const_i64=0
node $f17_1 = ConstI64 i64x1 const_i64=1
node $f17_endp = Add i64x1 a=$f17_do b=$f17_ln
node $f17_si = LocalSet i64x1 a=3 b=$f17_z
node $f17_blk = Block i64x1 a=0 b=0
node $f17_lp = Loop i64x1 proof=2 a=0 b=0
node $f17_i = LocalGet i64x1 a=3 b=0
node $f17_lt = CmpLt maskx1 a=$f17_i b=$f17_ln
node $f17_dn = MaskNot maskx1 a=$f17_lt b=0
node $f17_br = BrIf i64x1 a=$f17_dn b=1
node $f17_p = Add i64x1 a=$f17_so b=$f17_i
node $f17_b = ConstDataLoad u8x1 a=0 b=$f17_p
node $f17_dp = Add i64x1 a=$f17_do b=$f17_i
node $f17_st = RegionStore u8x1 a=3 b=$f17_dp c=$f17_b
node $f17_n = Add i64x1 a=$f17_i b=$f17_1
node $f17_si2 = LocalSet i64x1 a=3 b=$f17_n
node $f17_ct = Br i64x1 a=0 b=0
node $f17_e1 = End i64x1 a=0 b=0
node $f17_e2 = End i64x1 a=0 b=0
node $f17_end = End i64x1 a=$f17_endp b=1

# func 18: fill_rx_pattern(dst_off, len, base_idx) -> dst_off + len (2-level chunked loop, auto-grows httpc.rx)
node $fn_18 = Func i64x1 a=18 b=0
node $f18_do = LocalGet i64x1 a=0 b=0
node $f18_ln = LocalGet i64x1 a=1 b=0
node $f18_bi = LocalGet i64x1 a=2 b=0
node $f18_z = ConstI64 i64x1 const_i64=0
node $f18_1 = ConstI64 i64x1 const_i64=1
node $f18_7 = ConstI64 i64x1 const_i64=7
node $f18_13 = ConstI64 i64x1 const_i64=13
node $f18_255 = ConstI64 i64x1 const_i64=255
node $f18_ck = ConstI64 i64x1 const_i64=4096
node $f18_endp = Add i64x1 a=$f18_do b=$f18_ln
node $f18_cur = RegionLen i64x1 a=1 b=0
node $f18_ltg = CmpLt maskx1 a=$f18_cur b=$f18_endp
node $f18_ifg = If i64x1 a=$f18_ltg b=0
node $f18_d = Sub i64x1 a=$f18_endp b=$f18_cur
node $f18_g = RegionGrow i64x1 a=1 b=$f18_d
node $f18_eg = End i64x1 a=0 b=0
node $f18_si = LocalSet i64x1 a=3 b=$f18_z
node $f18_bo = Block i64x1 a=0 b=0
node $f18_lo = Loop i64x1 proof=1 a=0 b=0
node $f18_i = LocalGet i64x1 a=3 b=0
node $f18_lt = CmpLt maskx1 a=$f18_i b=$f18_ln
node $f18_dn = MaskNot maskx1 a=$f18_lt b=0
node $f18_br = BrIf i64x1 a=$f18_dn b=1
node $f18_rem = Sub i64x1 a=$f18_ln b=$f18_i
node $f18_cn0 = LocalSet i64x1 a=4 b=$f18_rem
node $f18_gt = CmpGt maskx1 a=$f18_rem b=$f18_ck
node $f18_ifc = If i64x1 a=$f18_gt b=0
node $f18_cn1 = LocalSet i64x1 a=4 b=$f18_ck
node $f18_enc = End i64x1 a=0 b=0
node $f18_cn = LocalGet i64x1 a=4 b=0
node $f18_sj0 = LocalSet i64x1 a=5 b=$f18_z
node $f18_bi2 = Block i64x1 a=0 b=0
node $f18_li = Loop i64x1 proof=2 a=0 b=0
node $f18_j = LocalGet i64x1 a=5 b=0
node $f18_ltj = CmpLt maskx1 a=$f18_j b=$f18_cn
node $f18_dnj = MaskNot maskx1 a=$f18_ltj b=0
node $f18_brj = BrIf i64x1 a=$f18_dnj b=1
node $f18_k = Add i64x1 a=$f18_i b=$f18_j
node $f18_pi = Add i64x1 a=$f18_bi b=$f18_k
node $f18_pm = Mul i64x1 a=$f18_pi b=$f18_13
node $f18_pa = Add i64x1 a=$f18_pm b=$f18_7
node $f18_pv = BitAnd i64x1 a=$f18_pa b=$f18_255
node $f18_pu = Cast u8x1 a=$f18_pv b=0
node $f18_dp = Add i64x1 a=$f18_do b=$f18_k
node $f18_st = RegionStore u8x1 a=1 b=$f18_dp c=$f18_pu
node $f18_jn = Add i64x1 a=$f18_j b=$f18_1
node $f18_sj1 = LocalSet i64x1 a=5 b=$f18_jn
node $f18_ctj = Br i64x1 a=0 b=0
node $f18_ej1 = End i64x1 a=0 b=0
node $f18_ej2 = End i64x1 a=0 b=0
node $f18_in = Add i64x1 a=$f18_i b=$f18_cn
node $f18_si2 = LocalSet i64x1 a=3 b=$f18_in
node $f18_ct = Br i64x1 a=0 b=0
node $f18_e1 = End i64x1 a=0 b=0
node $f18_e2 = End i64x1 a=0 b=0
node $f18_end = End i64x1 a=$f18_endp b=1

# func 19: sum_http_body(len) -> sum (2-level chunked loop)
node $fn_19 = Func i64x1 a=19 b=0
node $f19_ln = LocalGet i64x1 a=0 b=0
node $f19_z = ConstI64 i64x1 const_i64=0
node $f19_1 = ConstI64 i64x1 const_i64=1
node $f19_ck = ConstI64 i64x1 const_i64=4096
node $f19_si = LocalSet i64x1 a=1 b=$f19_z
node $f19_sa = LocalSet i64x1 a=2 b=$f19_z
node $f19_bo = Block i64x1 a=0 b=0
node $f19_lo = Loop i64x1 proof=1 a=0 b=0
node $f19_i = LocalGet i64x1 a=1 b=0
node $f19_lt = CmpLt maskx1 a=$f19_i b=$f19_ln
node $f19_dn = MaskNot maskx1 a=$f19_lt b=0
node $f19_br = BrIf i64x1 a=$f19_dn b=1
node $f19_rem = Sub i64x1 a=$f19_ln b=$f19_i
node $f19_cn0 = LocalSet i64x1 a=3 b=$f19_rem
node $f19_gt = CmpGt maskx1 a=$f19_rem b=$f19_ck
node $f19_ifc = If i64x1 a=$f19_gt b=0
node $f19_cn1 = LocalSet i64x1 a=3 b=$f19_ck
node $f19_enc = End i64x1 a=0 b=0
node $f19_cn = LocalGet i64x1 a=3 b=0
node $f19_sj0 = LocalSet i64x1 a=4 b=$f19_z
node $f19_bi = Block i64x1 a=0 b=0
node $f19_li = Loop i64x1 proof=2 a=0 b=0
node $f19_j = LocalGet i64x1 a=4 b=0
node $f19_ltj = CmpLt maskx1 a=$f19_j b=$f19_cn
node $f19_dnj = MaskNot maskx1 a=$f19_ltj b=0
node $f19_brj = BrIf i64x1 a=$f19_dnj b=1
node $f19_k = Add i64x1 a=$f19_i b=$f19_j
node $f19_b = RegionLoad u8x1 a=2 b=$f19_k
node $f19_bi64 = Cast i64x1 a=$f19_b b=0
node $f19_ac = LocalGet i64x1 a=2 b=0
node $f19_ac2 = Add i64x1 a=$f19_ac b=$f19_bi64
node $f19_sa2 = LocalSet i64x1 a=2 b=$f19_ac2
node $f19_jn = Add i64x1 a=$f19_j b=$f19_1
node $f19_sj1 = LocalSet i64x1 a=4 b=$f19_jn
node $f19_ctj = Br i64x1 a=0 b=0
node $f19_ej1 = End i64x1 a=0 b=0
node $f19_ej2 = End i64x1 a=0 b=0
node $f19_in = Add i64x1 a=$f19_i b=$f19_cn
node $f19_si2 = LocalSet i64x1 a=1 b=$f19_in
node $f19_ct = Br i64x1 a=0 b=0
node $f19_e1 = End i64x1 a=0 b=0
node $f19_e2 = End i64x1 a=0 b=0
node $f19_res = LocalGet i64x1 a=2 b=0
node $f19_end = End i64x1 a=$f19_res b=1

# func 20: fill_ws_payload(len, mode) -> len (mode=1 fills pattern, mode=0 zeroes; auto-grows ws.payload)
node $fn_20 = Func i64x1 a=20 b=0
node $f20_ln = LocalGet i64x1 a=0 b=0
node $f20_md = LocalGet i64x1 a=1 b=0
node $f20_z = ConstI64 i64x1 const_i64=0
node $f20_1 = ConstI64 i64x1 const_i64=1
node $f20_7 = ConstI64 i64x1 const_i64=7
node $f20_13 = ConstI64 i64x1 const_i64=13
node $f20_255 = ConstI64 i64x1 const_i64=255
node $f20_ck = ConstI64 i64x1 const_i64=4096
node $f20_cur = RegionLen i64x1 a=7 b=0
node $f20_ltg = CmpLt maskx1 a=$f20_cur b=$f20_ln
node $f20_ifg = If i64x1 a=$f20_ltg b=0
node $f20_d = Sub i64x1 a=$f20_ln b=$f20_cur
node $f20_g = RegionGrow i64x1 a=7 b=$f20_d
node $f20_eg = End i64x1 a=0 b=0
node $f20_si = LocalSet i64x1 a=2 b=$f20_z
node $f20_bo = Block i64x1 a=0 b=0
node $f20_lo = Loop i64x1 proof=1 a=0 b=0
node $f20_i = LocalGet i64x1 a=2 b=0
node $f20_lt = CmpLt maskx1 a=$f20_i b=$f20_ln
node $f20_dn = MaskNot maskx1 a=$f20_lt b=0
node $f20_br = BrIf i64x1 a=$f20_dn b=1
node $f20_rem = Sub i64x1 a=$f20_ln b=$f20_i
node $f20_cn0 = LocalSet i64x1 a=3 b=$f20_rem
node $f20_gt = CmpGt maskx1 a=$f20_rem b=$f20_ck
node $f20_ifc = If i64x1 a=$f20_gt b=0
node $f20_cn1 = LocalSet i64x1 a=3 b=$f20_ck
node $f20_enc = End i64x1 a=0 b=0
node $f20_cn = LocalGet i64x1 a=3 b=0
node $f20_sj0 = LocalSet i64x1 a=4 b=$f20_z
node $f20_bi = Block i64x1 a=0 b=0
node $f20_li = Loop i64x1 proof=2 a=0 b=0
node $f20_j = LocalGet i64x1 a=4 b=0
node $f20_ltj = CmpLt maskx1 a=$f20_j b=$f20_cn
node $f20_dnj = MaskNot maskx1 a=$f20_ltj b=0
node $f20_brj = BrIf i64x1 a=$f20_dnj b=1
node $f20_k = Add i64x1 a=$f20_i b=$f20_j
node $f20_pm = Mul i64x1 a=$f20_k b=$f20_13
node $f20_pa = Add i64x1 a=$f20_pm b=$f20_7
node $f20_pv = BitAnd i64x1 a=$f20_pa b=$f20_255
node $f20_vm = Mul i64x1 a=$f20_pv b=$f20_md
node $f20_vu = Cast u8x1 a=$f20_vm b=0
node $f20_st = RegionStore u8x1 a=7 b=$f20_k c=$f20_vu
node $f20_jn = Add i64x1 a=$f20_j b=$f20_1
node $f20_sj1 = LocalSet i64x1 a=4 b=$f20_jn
node $f20_ctj = Br i64x1 a=0 b=0
node $f20_ej1 = End i64x1 a=0 b=0
node $f20_ej2 = End i64x1 a=0 b=0
node $f20_in = Add i64x1 a=$f20_i b=$f20_cn
node $f20_si2 = LocalSet i64x1 a=2 b=$f20_in
node $f20_ct = Br i64x1 a=0 b=0
node $f20_e1 = End i64x1 a=0 b=0
node $f20_e2 = End i64x1 a=0 b=0
node $f20_end = End i64x1 a=$f20_ln b=1

# func 21: copy_ws_tx_to_rx(len) -> len (2-level chunked loop, auto-grows ws.rx)
node $fn_21 = Func i64x1 a=21 b=0
node $f21_ln = LocalGet i64x1 a=0 b=0
node $f21_z = ConstI64 i64x1 const_i64=0
node $f21_1 = ConstI64 i64x1 const_i64=1
node $f21_ck = ConstI64 i64x1 const_i64=4096
node $f21_cur = RegionLen i64x1 a=5 b=0
node $f21_ltg = CmpLt maskx1 a=$f21_cur b=$f21_ln
node $f21_ifg = If i64x1 a=$f21_ltg b=0
node $f21_d = Sub i64x1 a=$f21_ln b=$f21_cur
node $f21_g = RegionGrow i64x1 a=5 b=$f21_d
node $f21_eg = End i64x1 a=0 b=0
node $f21_si = LocalSet i64x1 a=1 b=$f21_z
node $f21_bo = Block i64x1 a=0 b=0
node $f21_lo = Loop i64x1 proof=1 a=0 b=0
node $f21_i = LocalGet i64x1 a=1 b=0
node $f21_lt = CmpLt maskx1 a=$f21_i b=$f21_ln
node $f21_dn = MaskNot maskx1 a=$f21_lt b=0
node $f21_br = BrIf i64x1 a=$f21_dn b=1
node $f21_rem = Sub i64x1 a=$f21_ln b=$f21_i
node $f21_cn0 = LocalSet i64x1 a=2 b=$f21_rem
node $f21_gt = CmpGt maskx1 a=$f21_rem b=$f21_ck
node $f21_ifc = If i64x1 a=$f21_gt b=0
node $f21_cn1 = LocalSet i64x1 a=2 b=$f21_ck
node $f21_enc = End i64x1 a=0 b=0
node $f21_cn = LocalGet i64x1 a=2 b=0
node $f21_sj0 = LocalSet i64x1 a=3 b=$f21_z
node $f21_bi = Block i64x1 a=0 b=0
node $f21_li = Loop i64x1 proof=2 a=0 b=0
node $f21_j = LocalGet i64x1 a=3 b=0
node $f21_ltj = CmpLt maskx1 a=$f21_j b=$f21_cn
node $f21_dnj = MaskNot maskx1 a=$f21_ltj b=0
node $f21_brj = BrIf i64x1 a=$f21_dnj b=1
node $f21_k = Add i64x1 a=$f21_i b=$f21_j
node $f21_b = RegionLoad u8x1 a=6 b=$f21_k
node $f21_st = RegionStore u8x1 a=5 b=$f21_k c=$f21_b
node $f21_jn = Add i64x1 a=$f21_j b=$f21_1
node $f21_sj1 = LocalSet i64x1 a=3 b=$f21_jn
node $f21_ctj = Br i64x1 a=0 b=0
node $f21_ej1 = End i64x1 a=0 b=0
node $f21_ej2 = End i64x1 a=0 b=0
node $f21_in = Add i64x1 a=$f21_i b=$f21_cn
node $f21_si2 = LocalSet i64x1 a=1 b=$f21_in
node $f21_ct = Br i64x1 a=0 b=0
node $f21_e1 = End i64x1 a=0 b=0
node $f21_e2 = End i64x1 a=0 b=0
node $f21_end = End i64x1 a=$f21_ln b=1

# func 22: sum_ws_payload(len) -> sum (2-level chunked loop)
node $fn_22 = Func i64x1 a=22 b=0
node $f22_ln = LocalGet i64x1 a=0 b=0
node $f22_z = ConstI64 i64x1 const_i64=0
node $f22_1 = ConstI64 i64x1 const_i64=1
node $f22_ck = ConstI64 i64x1 const_i64=4096
node $f22_si = LocalSet i64x1 a=1 b=$f22_z
node $f22_sa = LocalSet i64x1 a=2 b=$f22_z
node $f22_bo = Block i64x1 a=0 b=0
node $f22_lo = Loop i64x1 proof=1 a=0 b=0
node $f22_i = LocalGet i64x1 a=1 b=0
node $f22_lt = CmpLt maskx1 a=$f22_i b=$f22_ln
node $f22_dn = MaskNot maskx1 a=$f22_lt b=0
node $f22_br = BrIf i64x1 a=$f22_dn b=1
node $f22_rem = Sub i64x1 a=$f22_ln b=$f22_i
node $f22_cn0 = LocalSet i64x1 a=3 b=$f22_rem
node $f22_gt = CmpGt maskx1 a=$f22_rem b=$f22_ck
node $f22_ifc = If i64x1 a=$f22_gt b=0
node $f22_cn1 = LocalSet i64x1 a=3 b=$f22_ck
node $f22_enc = End i64x1 a=0 b=0
node $f22_cn = LocalGet i64x1 a=3 b=0
node $f22_sj0 = LocalSet i64x1 a=4 b=$f22_z
node $f22_bi = Block i64x1 a=0 b=0
node $f22_li = Loop i64x1 proof=2 a=0 b=0
node $f22_j = LocalGet i64x1 a=4 b=0
node $f22_ltj = CmpLt maskx1 a=$f22_j b=$f22_cn
node $f22_dnj = MaskNot maskx1 a=$f22_ltj b=0
node $f22_brj = BrIf i64x1 a=$f22_dnj b=1
node $f22_k = Add i64x1 a=$f22_i b=$f22_j
node $f22_b = RegionLoad u8x1 a=7 b=$f22_k
node $f22_bi64 = Cast i64x1 a=$f22_b b=0
node $f22_ac = LocalGet i64x1 a=2 b=0
node $f22_ac2 = Add i64x1 a=$f22_ac b=$f22_bi64
node $f22_sa2 = LocalSet i64x1 a=2 b=$f22_ac2
node $f22_jn = Add i64x1 a=$f22_j b=$f22_1
node $f22_sj1 = LocalSet i64x1 a=4 b=$f22_jn
node $f22_ctj = Br i64x1 a=0 b=0
node $f22_ej1 = End i64x1 a=0 b=0
node $f22_ej2 = End i64x1 a=0 b=0
node $f22_in = Add i64x1 a=$f22_i b=$f22_cn
node $f22_si2 = LocalSet i64x1 a=1 b=$f22_in
node $f22_ct = Br i64x1 a=0 b=0
node $f22_e1 = End i64x1 a=0 b=0
node $f22_e2 = End i64x1 a=0 b=0
node $f22_res = LocalGet i64x1 a=2 b=0
node $f22_end = End i64x1 a=$f22_res b=1

# func 23: ensure_http_body_len(len) -> len
node $fn_23 = Func i64x1 a=23 b=0
node $f23_ln = LocalGet i64x1 a=0 b=0
node $f23_cur = RegionLen i64x1 a=2 b=0
node $f23_lt = CmpLt maskx1 a=$f23_cur b=$f23_ln
node $f23_if = If i64x1 a=$f23_lt b=0
node $f23_d = Sub i64x1 a=$f23_ln b=$f23_cur
node $f23_g = RegionGrow i64x1 a=2 b=$f23_d
node $f23_en = End i64x1 a=0 b=0
node $f23_end = End i64x1 a=$f23_ln b=1

# func 24: app::run() -> 888 on success
node $fn_24 = Func i64x1 a=24 b=0
node $c0 = ConstI64 i64x1 const_i64=0
node $c1 = ConstI64 i64x1 const_i64=1
node $c2 = ConstI64 i64x1 const_i64=2
node $cn1 = ConstI64 i64x1 const_i64=-1
node $c64m1 = ConstI64 i64x1 const_i64=67108865
node $c64m = ConstI64 i64x1 const_i64=67108864
node $big = ConstI64 i64x1 const_i64={big_len}
node $ck1 = ConstI64 i64x1 const_i64={chunk1_len}
node $ck2 = ConstI64 i64x1 const_i64={chunk2_len}

# 1. Verify init() keeps upfront allocations at 4096 B (zero RAM bloat)
node $i_hc = Call i64x1 a=0 b=none c=none
node $i_ws = Call i64x1 a=9 b=none c=none
node $l_htx = RegionLen i64x1 a=0 b=0
node $l_hrx = RegionLen i64x1 a=1 b=0
node $l_hbd = RegionLen i64x1 a=2 b=0
node $l_wrx = RegionLen i64x1 a=5 b=0
node $l_wtx = RegionLen i64x1 a=6 b=0
node $l_wpl = RegionLen i64x1 a=7 b=0
{chk_l1}{chk_l2}{chk_l3}{chk_l4}{chk_l5}{chk_l6}

# 2. > 1 MiB HTTP Content-Length response round-trip
node $rr1 = Call i64x1 a=4 b=none c=none
node $clh_o = ConstI64 i64x1 const_i64={cl_o}
node $clh_l = ConstI64 i64x1 const_i64={cl_l}
node $ca_c1 = CallArg i64x1 a=$c0 b=none
node $rx_p1 = Call i64x1 a=16 b=$clh_o c=$clh_l
node $ca_f1 = CallArg i64x1 a=$c0 b=none
node $rx_tot1 = Call i64x1 a=18 b=$rx_p1 c=$big
node $cons1 = Call i64x1 a=5 b=$rx_tot1 c=$c0
{chk_cons1}
node $st1 = Call i64x1 a=6 b=none c=none
{chk_st1}
node $bl1 = Call i64x1 a=7 b=none c=none
{chk_bl1}
node $sum1 = Call i64x1 a=19 b=$big c=none
{chk_sum1}

# 3. > 1 MiB HTTP Transfer-Encoding: chunked response round-trip (0x80000 + 0x80590)
node $rr2 = Call i64x1 a=4 b=none c=none
node $ch_o = ConstI64 i64x1 const_i64={ch_o}
node $ch_l = ConstI64 i64x1 const_i64={ch_l}
node $ca_ch1 = CallArg i64x1 a=$c0 b=none
node $rx_c1 = Call i64x1 a=16 b=$ch_o c=$ch_l
node $ca_cf1 = CallArg i64x1 a=$c0 b=none
node $rx_c2 = Call i64x1 a=18 b=$rx_c1 c=$ck1
node $cm_o = ConstI64 i64x1 const_i64={cm_o}
node $cm_l = ConstI64 i64x1 const_i64={cm_l}
node $ca_ch2 = CallArg i64x1 a=$rx_c2 b=none
node $rx_c3 = Call i64x1 a=16 b=$cm_o c=$cm_l
node $ca_cf2 = CallArg i64x1 a=$ck1 b=none
node $rx_c4 = Call i64x1 a=18 b=$rx_c3 c=$ck2
node $ce_o = ConstI64 i64x1 const_i64={ce_o}
node $ce_l = ConstI64 i64x1 const_i64={ce_l}
node $ca_ch3 = CallArg i64x1 a=$rx_c4 b=none
node $rx_tot2 = Call i64x1 a=16 b=$ce_o c=$ce_l
node $cons2 = Call i64x1 a=5 b=$rx_tot2 c=$c0
{chk_cons2}
node $st2 = Call i64x1 a=6 b=none c=none
{chk_st2}
node $bl2 = Call i64x1 a=7 b=none c=none
{chk_bl2}
node $sum2 = Call i64x1 a=19 b=$big c=none
{chk_sum2}

# 4. httpc::set_max_body runtime guard (reject invalid limits, enforce custom 1024 B limit, allow 64 B)
node $mb_bad0 = Call i64x1 a=8 b=$c0 c=none
node $mb_bad1 = Call i64x1 a=8 b=$cn1 c=none
node $mb_bad2 = Call i64x1 a=8 b=$c64m1 c=none
{chk_mb0}{chk_mb1}{chk_mb2}
node $c1024 = ConstI64 i64x1 const_i64=1024
node $mb_set = Call i64x1 a=8 b=$c1024 c=none
{chk_mbs}
# 4a. Content-Length: 2048 > 1024 must fail closed (<0)
node $rr3 = Call i64x1 a=4 b=none c=none
node $co_o = ConstI64 i64x1 const_i64={co_o}
node $co_l = ConstI64 i64x1 const_i64={co_l}
node $ca_co = CallArg i64x1 a=$c0 b=none
node $rx_co = Call i64x1 a=16 b=$co_o c=$co_l
node $rp_co = Call i64x1 a=5 b=$rx_co c=$c0
{chk_rpco}
# 4b. Chunked 0x800 (2048) > 1024 must fail closed (<0)
node $rr4 = Call i64x1 a=4 b=none c=none
node $ko_o = ConstI64 i64x1 const_i64={ko_o}
node $ko_l = ConstI64 i64x1 const_i64={ko_l}
node $ca_ko = CallArg i64x1 a=$c0 b=none
node $rx_ko = Call i64x1 a=16 b=$ko_o c=$ko_l
node $rp_ko = Call i64x1 a=5 b=$rx_ko c=$c0
{chk_rpko}
# 4c. req_finish with body_len=2048 > 1024 must fail closed (-2)
node $pt_o = ConstI64 i64x1 const_i64={pt_o}
node $pt_l = ConstI64 i64x1 const_i64={pt_l}
node $hs_o = ConstI64 i64x1 const_i64={hs_o}
node $hs_l = ConstI64 i64x1 const_i64={hs_l}
node $ca_pt = CallArg i64x1 a=$c0 b=none
node $sc_p = Call i64x1 a=17 b=$pt_o c=$pt_l
node $ca_hs = CallArg i64x1 a=$sc_p b=none
node $sc_h = Call i64x1 a=17 b=$hs_o c=$hs_l
node $pspan = Call i64x1 a=1 b=$c0 c=$pt_l
node $hspan = Call i64x1 a=1 b=$sc_p c=$hs_l
node $ca_rb = CallArg i64x1 a=$hspan b=none
node $rb_ok = Call i64x1 a=2 b=$c2 c=$pspan
node $c2048 = ConstI64 i64x1 const_i64=2048
node $eb = Call i64x1 a=23 b=$c2048 c=none
node $ca_rf = CallArg i64x1 a=$c1 b=none
node $rf_bad = Call i64x1 a=3 b=$c0 c=$c2048
{chk_rfb}
# 4d. 64 B Content-Length response <= 1024 succeeds
node $rr5 = Call i64x1 a=4 b=none c=none
node $ok_o = ConstI64 i64x1 const_i64={ok_o}
node $ok_l = ConstI64 i64x1 const_i64={ok_l}
node $ca_ok1 = CallArg i64x1 a=$c0 b=none
node $rx_ok1 = Call i64x1 a=16 b=$ok_o c=$ok_l
node $c64 = ConstI64 i64x1 const_i64=64
node $ca_ok2 = CallArg i64x1 a=$c0 b=none
node $rx_ok2 = Call i64x1 a=18 b=$rx_ok1 c=$c64
node $rp_ok = Call i64x1 a=5 b=$rx_ok2 c=$c0
{chk_rpok}
node $mb_rst = Call i64x1 a=8 b=$c64m c=none
{chk_mbrst}

# 5. > 1 MiB masked RFC 6455 WebSocket frame encode -> decode round-trip
node $fw1 = Call i64x1 a=20 b=$big c=$c1
node $ws_flg = ConstI64 i64x1 const_i64=386
node $ws_msk = ConstI64 i64x1 const_i64=939139389
node $ca_we = CallArg i64x1 a=$big b=$ws_msk
node $wlen = Call i64x1 a=10 b=$ws_flg c=$c0
{chk_wlen}
node $cw = Call i64x1 a=21 b=$wlen c=none
node $fw0 = Call i64x1 a=20 b=$big c=$c0
node $ca_wd = CallArg i64x1 a=$c0 b=none
node $wcons = Call i64x1 a=11 b=$c0 c=$wlen
{chk_wcons}
node $wfin = Call i64x1 a=12 b=none c=none
node $wop = Call i64x1 a=13 b=none c=none
node $wpl = Call i64x1 a=14 b=none c=none
{chk_wfin}{chk_wop}{chk_wpl}
node $wsum = Call i64x1 a=22 b=$big c=none
{chk_wsum}

# 6. ws::set_max_payload runtime guard (reject invalid, enforce 500 B & 50 B limits)
node $mp_bad0 = Call i64x1 a=15 b=$c0 c=none
node $mp_bad1 = Call i64x1 a=15 b=$cn1 c=none
node $mp_bad2 = Call i64x1 a=15 b=$c64m1 c=none
{chk_mp0}{chk_mp1}{chk_mp2}
# First encode a valid 600 B frame while default limit is 64 MiB
node $c600 = ConstI64 i64x1 const_i64=600
node $ca_we6 = CallArg i64x1 a=$c600 b=$ws_msk
node $w600 = Call i64x1 a=10 b=$ws_flg c=$c0
node $cw6 = Call i64x1 a=21 b=$w600 c=none
# Now lower limit to 500 B -> encode(600) fails (-3), decode(600) fails (-9)
node $c500 = ConstI64 i64x1 const_i64=500
node $mp_set = Call i64x1 a=15 b=$c500 c=none
{chk_mps}
node $ca_we6b = CallArg i64x1 a=$c600 b=$ws_msk
node $we6_bad = Call i64x1 a=10 b=$ws_flg c=$c0
{chk_we6b}
node $ca_wd6b = CallArg i64x1 a=$c0 b=none
node $wd6_bad = Call i64x1 a=11 b=$c0 c=$w600
{chk_wd6b}
# A 100 B frame passes under 500 B limit, then fails under 50 B limit (tests 7-bit length guard!)
node $c100 = ConstI64 i64x1 const_i64=100
node $ca_we1 = CallArg i64x1 a=$c100 b=$ws_msk
node $w100 = Call i64x1 a=10 b=$ws_flg c=$c0
node $cw1 = Call i64x1 a=21 b=$w100 c=none
node $ca_wd1 = CallArg i64x1 a=$c0 b=none
node $wd1_ok = Call i64x1 a=11 b=$c0 c=$w100
{chk_wd1ok}
node $c50 = ConstI64 i64x1 const_i64=50
node $mp_set50 = Call i64x1 a=15 b=$c50 c=none
node $ca_wd1b = CallArg i64x1 a=$c0 b=none
node $wd1_bad = Call i64x1 a=11 b=$c0 c=$w100
{chk_wd1b}

node $c888 = ConstI64 i64x1 const_i64=888
node $end_main = End i64x1 a=$c888 b=1
output $fn_24
"#,
        cl_o = p_cl_hdr.0,
        cl_l = p_cl_hdr.1,
        ch_o = p_chk_hdr.0,
        ch_l = p_chk_hdr.1,
        cm_o = p_chk_mid.0,
        cm_l = p_chk_mid.1,
        ce_o = p_chk_end.0,
        ce_l = p_chk_end.1,
        co_o = p_cl_over.0,
        co_l = p_cl_over.1,
        ko_o = p_chk_over.0,
        ko_l = p_chk_over.1,
        ok_o = p_cl_ok.0,
        ok_l = p_cl_ok.1,
        pt_o = p_path.0,
        pt_l = p_path.1,
        hs_o = p_host.0,
        hs_l = p_host.1,
        chk_l1 = rls_assert_eq("l1", "$l_htx", 4096, 2001),
        chk_l2 = rls_assert_eq("l2", "$l_hrx", 4096, 2002),
        chk_l3 = rls_assert_eq("l3", "$l_hbd", 4096, 2003),
        chk_l4 = rls_assert_eq("l4", "$l_wrx", 4096, 2004),
        chk_l5 = rls_assert_eq("l5", "$l_wtx", 4096, 2005),
        chk_l6 = rls_assert_eq("l6", "$l_wpl", 4096, 2006),
        chk_cons1 = rls_assert_eq("c1", "$cons1", p_cl_hdr.1 as i64 + big_len, 2010),
        chk_st1 = rls_assert_eq("s1", "$st1", 200, 2011),
        chk_bl1 = rls_assert_eq("b1", "$bl1", big_len, 2012),
        chk_sum1 = rls_assert_eq("u1", "$sum1", exp_big_sum, 2013),
        chk_cons2 = rls_assert_eq(
            "c2",
            "$cons2",
            (p_chk_hdr.1 + p_chk_mid.1 + p_chk_end.1) as i64 + big_len,
            2020,
        ),
        chk_st2 = rls_assert_eq("s2", "$st2", 200, 2021),
        chk_bl2 = rls_assert_eq("b2", "$bl2", big_len, 2022),
        chk_sum2 = rls_assert_eq("u2", "$sum2", exp_big_sum, 2023),
        chk_mb0 = rls_assert_eq("mb0", "$mb_bad0", -1, 2030),
        chk_mb1 = rls_assert_eq("mb1", "$mb_bad1", -1, 2031),
        chk_mb2 = rls_assert_eq("mb2", "$mb_bad2", -1, 2032),
        chk_mbs = rls_assert_eq("mbs", "$mb_set", 0, 2033),
        chk_rpco = rls_assert_neg("rpco", "$rp_co", 2034),
        chk_rpko = rls_assert_neg("rpko", "$rp_ko", 2035),
        chk_rfb = rls_assert_eq("rfb", "$rf_bad", -2, 2036),
        chk_rpok = rls_assert_eq("rpok", "$rp_ok", p_cl_ok.1 as i64 + 64, 2037),
        chk_mbrst = rls_assert_eq("mbr", "$mb_rst", 0, 2038),
        chk_wlen = rls_assert_eq("wl", "$wlen", big_len + 14, 2040),
        chk_wcons = rls_assert_eq("wc", "$wcons", big_len + 14, 2041),
        chk_wfin = rls_assert_eq("wf", "$wfin", 1, 2042),
        chk_wop = rls_assert_eq("wo", "$wop", 2, 2043),
        chk_wpl = rls_assert_eq("wp", "$wpl", big_len, 2044),
        chk_wsum = rls_assert_eq("ws", "$wsum", exp_big_sum, 2045),
        chk_mp0 = rls_assert_eq("mp0", "$mp_bad0", -1, 2050),
        chk_mp1 = rls_assert_eq("mp1", "$mp_bad1", -1, 2051),
        chk_mp2 = rls_assert_eq("mp2", "$mp_bad2", -1, 2052),
        chk_mps = rls_assert_eq("mps", "$mp_set", 0, 2053),
        chk_we6b = rls_assert_eq("we6", "$we6_bad", -3, 2054),
        chk_wd6b = rls_assert_eq("wd6", "$wd6_bad", -9, 2055),
        chk_wd1ok = rls_assert_eq("wd1", "$wd1_ok", 106, 2056),
        chk_wd1b = rls_assert_eq("wd1b", "$wd1_bad", -9, 2057),
    );

    let caller = assemble_rls(&caller_rls).map_err(|e| format!("assemble http/ws caller: {e}"))?;
    let report = link_modules(&[httpc_mod, ws_mod, caller], &LinkOptions::default())
        .map_err(|e| format!("link http/ws multi-mib: {e}"))?;
    let summary =
        verify_program(&report.program).map_err(|d| format!("verify linked http/ws: {d}"))?;
    assert!(
        summary.static_cost.is_some(),
        "CAP_NONE linked http_client + ws_frame MUST have finite StaticCostSummary"
    );

    let (t0, _) = run_tier0_stdout(&report.program, "http_ws_mib")?;
    assert_eq!(t0, 888, "Tier 0 multi-MiB HTTP/WS failed at check {t0}");
    let aot = run_aot_i64(&report.program, "http_ws_mib")?;
    assert_eq!(aot, 888, "AOT multi-MiB HTTP/WS failed at check {aot}");
    Ok(())
}
