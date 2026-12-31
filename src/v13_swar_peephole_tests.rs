//! Tests for 1-pass `O(1)` SWAR 4/8-byte peephole fusion, Basic-Block Region-Base Pinning,
//! loop-free `< 32B` `BulkCopy` (zero `vzeroupper`), and zero-spill `SSE2`/`AVX2` `BulkScan`.
//!
//! Verifies:
//! 1. Pattern 1 (4B & 8B Constant Store, including `Sub base 4..1` and `Add(Add(a,b), k)` and
//!    proven `region_index_in_bounds`) emits 32/64-bit `mov` stores and matches `Tier 0`
//!    bit-exact across `len = 0..=24` and OOB traps (`71`), including exact partial writes before
//!    the trapping byte in both forward and reverse store orders.
//! 2. Pattern 2a (4B & 8B `CmpEq` + `MaskAnd` literal match, balanced and chained) and Pattern 2b
//!    (4B & 8B little-endian `BitOr` + `Shl` word load) emit 32/64-bit `cmp`/`mov` and match
//!    `Tier 0` bit-exact across `len = 0..=24`, single-byte mismatches, and OOB trap `71`.
//! 3. Pattern 3 (4B & 8B interleaved `src != dst` and batched loads-first `src == dst` copy)
//!    matches `Tier 0` bit-exact across `len = 0..=24`, forward/backward overlap, and OOB trap
//!    `71` partial writes; interleaved same-slot copy is NOT fused and preserves byte aliasing.
//! 4. Basic-Block Region-Base Pinning reduces redundant `movq (%r15), %r11` loads across
//!    consecutive accesses (and `If` fallthrough) while invalidating on `RegionGrow`/`Call`/`Else`.
//! 5. `BulkCopy < 32B` and zero-spill `BulkScan` match `Tier 0` bit-exact across baseline and
//!    AVX2 (`x86-64-v3`) including traps `70`/`71` and live `f64` XMM preservation.
//! 6. Negative safety checks: control-flow barriers, intervening stores, and base locals modified
//!    in between or by an earlier loop round prevent SWAR fusion and preserve exact `Tier 0`
//!    semantics.

use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use crate::aot::{
    analyze_program_swar_stats, compile_rl_to_executable_with_options,
    compile_shared_lib_elf64_bytes_with_options, compile_to_elf64_bytes_for_target,
    compile_to_elf64_bytes_with_options, generate_c_header, run_compiled_structured_executable,
    AotCompileOptions, AotTarget, TargetCpu, AOT_EXIT_GATHER_OOB,
};
use crate::bytecode::RulProgram;
use crate::engine::{
    execute_tier0_export_call, execute_tier0_interpreter, RuntimeValue, Tier0ExportArg,
};
use crate::transpiler::assemble_rul;
use crate::verifier::{verify_program, verify_shared_library};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
static HAS_LLVM_OBJDUMP: OnceLock<bool> = OnceLock::new();
static HAS_CC: OnceLock<bool> = OnceLock::new();

fn tmp_path(tag: &str, ext: &str) -> PathBuf {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dot_ext = if ext.is_empty() || ext.starts_with('.') {
        ext.to_owned()
    } else {
        format!(".{ext}")
    };
    std::env::temp_dir().join(format!(
        "rul_v13_swar_{tag}_{}_{seq}{dot_ext}",
        std::process::id()
    ))
}

fn has_llvm_objdump() -> bool {
    *HAS_LLVM_OBJDUMP.get_or_init(|| {
        Command::new("llvm-objdump")
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
    })
}

fn has_cc() -> bool {
    *HAS_CC.get_or_init(|| {
        Command::new("cc")
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
    })
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn host_has_avx2() -> bool {
    std::is_x86_feature_detected!("avx2")
}

#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
fn host_has_avx2() -> bool {
    false
}

fn elf64_entry_vaddr(elf: &[u8], tag: &str) -> Result<u64, String> {
    let bytes: [u8; 8] = elf
        .get(24..32)
        .ok_or_else(|| format!("{tag}: ELF64 too short ({} bytes)", elf.len()))?
        .try_into()
        .map_err(|e| format!("{tag}: invalid e_entry slice: {e}"))?;
    let entry = u64::from_le_bytes(bytes);
    if entry == 0 {
        return Err(format!("{tag}: ELF64 e_entry is zero"));
    }
    Ok(entry)
}

fn disassemble_elf(elf: &[u8], tag: &str) -> Result<String, String> {
    let entry = elf64_entry_vaddr(elf, tag)?;
    let path = tmp_path(tag, ".elf");
    fs::write(&path, elf).map_err(|e| format!("{tag}: write temp ELF: {e}"))?;
    let output = Command::new("llvm-objdump")
        .arg("--arch=x86-64")
        .arg(format!("--start-address={entry:#x}"))
        .arg("-d")
        .arg(&path)
        .output();
    let _ = fs::remove_file(&path);
    let output = output.map_err(|e| format!("{tag}: invoke llvm-objdump: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "{tag}: llvm-objdump failed: {}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    let disasm = String::from_utf8_lossy(&output.stdout).into_owned();
    if disasm.trim().is_empty() {
        return Err(format!("{tag}: llvm-objdump produced empty output"));
    }
    for line in disasm.lines() {
        if line.contains("<unknown>") || line.contains("\tud2") || line.contains("(bad)") {
            return Err(format!("{tag}: invalid x86_64 instruction: {line}"));
        }
    }
    Ok(disasm)
}

fn disassemble_shared_so(so_bytes: &[u8], tag: &str) -> Result<String, String> {
    let path = tmp_path(tag, ".so");
    fs::write(&path, so_bytes).map_err(|e| format!("{tag}: write temp SO: {e}"))?;
    let output = Command::new("llvm-objdump")
        .args(["--arch=x86-64", "-d"])
        .arg(&path)
        .output();
    let _ = fs::remove_file(&path);
    let output = output.map_err(|e| format!("{tag}: invoke llvm-objdump SO: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "{tag}: llvm-objdump SO failed: {}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    let disasm = String::from_utf8_lossy(&output.stdout).into_owned();
    for line in disasm.lines() {
        if line.contains("<unknown>") || line.contains("\tud2") || line.contains("(bad)") {
            return Err(format!("{tag}: invalid SO x86_64 instruction: {line}"));
        }
    }
    Ok(disasm)
}

fn compile_and_run_rlfx_host(
    program: &RulProgram,
    opts: AotCompileOptions,
    c_body: &str,
    tag: &str,
) -> Result<String, String> {
    let (so_bytes, _) = compile_shared_lib_elf64_bytes_with_options(program, opts)
        .map_err(|e| format!("{tag}: compile shared lib: {e}"))?;
    if has_llvm_objdump() {
        let _ = disassemble_shared_so(&so_bytes, tag)?;
    }
    let dir = tmp_path(tag, "");
    fs::create_dir_all(&dir).map_err(|e| format!("{tag}: mkdir: {e}"))?;
    let so_path = dir.join("libswar.so");
    let hdr_path = dir.join("libswar.h");
    let c_path = dir.join("host.c");
    let bin_path = dir.join("host");
    fs::write(&so_path, &so_bytes).map_err(|e| format!("{tag}: write so: {e}"))?;
    let hdr = generate_c_header(program).map_err(|e| format!("{tag}: header: {e}"))?;
    fs::write(&hdr_path, hdr).map_err(|e| format!("{tag}: write header: {e}"))?;
    let full_c = format!(
        "#include <stdint.h>\n#include <stdio.h>\n#include <string.h>\n#include \"libswar.h\"\n\
         static void print_hex(const uint8_t *p, size_t n) {{\n\
           for (size_t i = 0; i < n; i++) printf(\"%02x\", p[i]);\n\
         }}\n\
         {c_body}\n"
    );
    fs::write(&c_path, full_c).map_err(|e| format!("{tag}: write C: {e}"))?;
    let cc_out = Command::new("cc")
        .arg("-O1")
        .arg(&c_path)
        .arg(&so_path)
        .arg(format!("-Wl,-rpath,{}", dir.display()))
        .arg("-o")
        .arg(&bin_path)
        .output()
        .map_err(|e| format!("{tag}: cc: {e}"))?;
    if !cc_out.status.success() {
        let _ = fs::remove_dir_all(&dir);
        return Err(format!(
            "{tag}: cc failed: {}",
            String::from_utf8_lossy(&cc_out.stderr)
        ));
    }
    let run = Command::new(&bin_path)
        .output()
        .map_err(|e| format!("{tag}: run host: {e}"))?;
    let _ = fs::remove_dir_all(&dir);
    if !run.status.success() {
        return Err(format!(
            "{tag}: host exited {:?}: {}",
            run.status.code(),
            String::from_utf8_lossy(&run.stderr)
        ));
    }
    Ok(String::from_utf8_lossy(&run.stdout).into_owned())
}

fn tier0_scalar_i64(prog: &RulProgram) -> Result<i64, String> {
    let rep = execute_tier0_interpreter(prog, &[]).map_err(|e| format!("tier0: {e}"))?;
    match rep.output {
        RuntimeValue::TypedScalar(ts) => Ok(ts.bits.cast_signed()),
        other => Err(format!("expected TypedScalar from tier0, got {other:?}")),
    }
}

fn run_host_scalar(prog: &RulProgram, tag: &str) -> Result<i64, String> {
    let exe = tmp_path(tag, "");
    compile_rl_to_executable_with_options(
        prog,
        &exe,
        AotCompileOptions::with_target_cpu(AotTarget::X86_64Linux, TargetCpu::Baseline),
    )
    .map_err(|e| format!("{tag}: compile: {e}"))?;
    let bytes = run_compiled_structured_executable(&exe, &[]).map_err(|e| format!("{tag}: {e}"))?;
    let _ = fs::remove_file(&exe);
    let arr: [u8; 8] = bytes
        .as_slice()
        .try_into()
        .map_err(|_e| format!("{tag}: expected 8-byte output, got {}", bytes.len()))?;
    Ok(i64::from_le_bytes(arr))
}

/// Exit code of the standalone x86_64 Linux executable built from `prog`.
fn run_host_exit_code(prog: &RulProgram, tag: &str) -> Result<Option<i32>, String> {
    let exe = tmp_path(tag, "");
    compile_rl_to_executable_with_options(
        prog,
        &exe,
        AotCompileOptions::with_target_cpu(AotTarget::X86_64Linux, TargetCpu::Baseline),
    )
    .map_err(|e| format!("{tag}: compile: {e}"))?;
    let out = Command::new(&exe).output();
    let _ = fs::remove_file(&exe);
    Ok(out.map_err(|e| format!("{tag}: run: {e}"))?.status.code())
}

fn fmt_c_i64(v: i64) -> String {
    if v == i64::MIN {
        "INT64_MIN".to_owned()
    } else {
        format!("(int64_t){v}LL")
    }
}

fn fmt_hex(buf: &[u8]) -> String {
    let mut s = String::with_capacity(buf.len() * 2);
    for b in buf {
        let _ = write!(s, "{b:02x}");
    }
    s
}

/// Builds an RLFX shared library exercising:
/// - func 0 `st4_fwd(buf, off)`: 4B forward store `"ABCD"` at `off + 0..3`
/// - func 1 `st4_sub(buf, body)`: 4B `Sub body 4..1` store `"\r\n\r\n"` (HTTP header terminator)
/// - func 2 `st4_rev(buf, off)`: 4B reverse store at `off + 3, 2, 1, 0` (checks partial OOB prefix!)
/// - func 3 `st8_fwd(buf, off)`: 8B forward store `"HTTP/1.1"` at `off + 0..7`
/// - func 4 `st8_rev(buf, off)`: 8B reverse store at `off + 7..0`
/// - func 5 `st4_add2(buf, dst, out)`: 4B store with repeated `Add(Add(%dst,%out), k)` (`"\\u00"`)
/// - func 6 `st4_local(buf, off)`: 4B store using constant local `u8` values
fn build_const_store_lib() -> Result<RulProgram, String> {
    let rul = r#"
cap 0x0
c_export 0 func=0 sym="st4_fwd" params=buf_mut(0),i64 ret=i64
c_export 1 func=1 sym="st4_sub" params=buf_mut(0),i64 ret=i64
c_export 2 func=2 sym="st4_rev" params=buf_mut(0),i64 ret=i64
c_export 3 func=3 sym="st8_fwd" params=buf_mut(0),i64 ret=i64
c_export 4 func=4 sym="st8_rev" params=buf_mut(0),i64 ret=i64
c_export 5 func=5 sym="st4_add2" params=buf_mut(0),i64,i64 ret=i64
c_export 6 func=6 sym="st4_local" params=buf_mut(0),i64 ret=i64

proof auto rule=region_decl target=0 lo=0 hi=4096 witness=u8:plain
proof auto rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof auto rule=func_sig target=1 lo=1 hi=i64 witness=i64
proof auto rule=func_sig target=2 lo=1 hi=i64 witness=i64
proof auto rule=func_sig target=3 lo=1 hi=i64 witness=i64
proof auto rule=func_sig target=4 lo=1 hi=i64 witness=i64
proof auto rule=func_sig target=5 lo=2 hi=i64,i64 witness=i64
proof auto rule=func_sig target=6 lo=1 hi=i64 witness=i64
func_region_effect func=0 slot=0 pre=owned post=owned
func_region_effect func=1 slot=0 pre=owned post=owned
func_region_effect func=2 slot=0 pre=owned post=owned
func_region_effect func=3 slot=0 pre=owned post=owned
func_region_effect func=4 slot=0 pre=owned post=owned
func_region_effect func=5 slot=0 pre=owned post=owned
func_region_effect func=6 slot=0 pre=owned post=owned

Func 0
local %off = 0
$b0 = Cast u8x1 65
$b1 = Cast u8x1 66
$b2 = Cast u8x1 67
$b3 = Cast u8x1 68
RegionStore u8x1 0 %off $b0
$p1 = Add %off 1
RegionStore u8x1 0 $p1 $b1
$p2 = Add %off 2
RegionStore u8x1 0 $p2 $b2
$p3 = Add %off 3
RegionStore u8x1 0 $p3 $b3
Return 4
End 0

Func 1
local %body = 0
$cr = Cast u8x1 13
$lf = Cast u8x1 10
$p4 = Sub %body 4
$p3 = Sub %body 3
$p2 = Sub %body 2
$p1 = Sub %body 1
RegionStore u8x1 0 $p4 $cr
RegionStore u8x1 0 $p3 $lf
RegionStore u8x1 0 $p2 $cr
RegionStore u8x1 0 $p1 $lf
Return $p4
End 0

Func 2
local %off = 0
$p3 = Add %off 3
$b3 = Cast u8x1 0x44
RegionStore u8x1 0 $p3 $b3
$p2 = Add %off 2
$b2 = Cast u8x1 0x33
RegionStore u8x1 0 $p2 $b2
$p1 = Add %off 1
$b1 = Cast u8x1 0x22
RegionStore u8x1 0 $p1 $b1
$b0 = Cast u8x1 0x11
RegionStore u8x1 0 %off $b0
Return 42
End 0

Func 3
local %off = 0
$b0 = Cast u8x1 72
$b1 = Cast u8x1 84
$b2 = Cast u8x1 84
$b3 = Cast u8x1 80
$b4 = Cast u8x1 47
$b5 = Cast u8x1 49
$b6 = Cast u8x1 46
$b7 = Cast u8x1 49
RegionStore u8x1 0 %off $b0
$p1 = Add %off 1
RegionStore u8x1 0 $p1 $b1
$p2 = Add %off 2
RegionStore u8x1 0 $p2 $b2
$p3 = Add %off 3
RegionStore u8x1 0 $p3 $b3
$p4 = Add %off 4
RegionStore u8x1 0 $p4 $b4
$p5 = Add %off 5
RegionStore u8x1 0 $p5 $b5
$p6 = Add %off 6
RegionStore u8x1 0 $p6 $b6
$p7 = Add %off 7
RegionStore u8x1 0 $p7 $b7
Return 8
End 0

Func 4
local %off = 0
$p7 = Add %off 7
$b7 = Cast u8x1 0x88
RegionStore u8x1 0 $p7 $b7
$p6 = Add %off 6
$b6 = Cast u8x1 0x77
RegionStore u8x1 0 $p6 $b6
$p5 = Add %off 5
$b5 = Cast u8x1 0x66
RegionStore u8x1 0 $p5 $b5
$p4 = Add %off 4
$b4 = Cast u8x1 0x55
RegionStore u8x1 0 $p4 $b4
$p3 = Add %off 3
$b3 = Cast u8x1 0x44
RegionStore u8x1 0 $p3 $b3
$p2 = Add %off 2
$b2 = Cast u8x1 0x33
RegionStore u8x1 0 $p2 $b2
$p1 = Add %off 1
$b1 = Cast u8x1 0x22
RegionStore u8x1 0 $p1 $b1
$b0 = Cast u8x1 0x11
RegionStore u8x1 0 %off $b0
Return 88
End 0

Func 5
local %dst = 0
local %out = 1
$a0 = Add %dst %out
$c0 = Cast u8x1 92
RegionStore u8x1 0 $a0 $c0
$a1b = Add %dst %out
$a1 = Add $a1b 1
$c1 = Cast u8x1 117
RegionStore u8x1 0 $a1 $c1
$a2b = Add %dst %out
$a2 = Add $a2b 2
$c2 = Cast u8x1 48
RegionStore u8x1 0 $a2 $c2
$a3b = Add %dst %out
$a3 = Add $a3b 3
$c3 = Cast u8x1 48
RegionStore u8x1 0 $a3 $c3
Return 5
End 0

Func 6
local %off = 0
local %c0 = 1
local %c1 = 2
%c0 = Cast u8x1 0xDE
%c1 = Cast u8x1 0xAD
$b2 = Cast u8x1 0xBE
$b3 = Cast u8x1 0xEF
RegionStore u8x1 0 %off %c0
$p1 = Add %off 1
RegionStore u8x1 0 $p1 %c1
$p2 = Add %off 2
RegionStore u8x1 0 $p2 $b2
$p3 = Add %off 3
RegionStore u8x1 0 $p3 $b3
Return 6
End 0
"#;
    let prog = assemble_rul(rul).map_err(|e| format!("assemble const_store: {e}"))?;
    verify_shared_library(&prog).map_err(|e| format!("verify const_store: {e}"))?;
    Ok(prog)
}

#[test]
fn test_swar_const_store_4b_8b_and_trap71_parity() -> Result<(), String> {
    let prog = build_const_store_lib()?;
    let stats = analyze_program_swar_stats(&prog).map_err(|e| e.to_string())?;
    assert_eq!(
        stats.const_store_4, 5,
        "expected 5 4B SWAR const-store sites, got {stats:?}"
    );
    assert_eq!(
        stats.const_store_8, 2,
        "expected 2 8B SWAR const-store sites, got {stats:?}"
    );

    if has_llvm_objdump() {
        let (so, _) = compile_shared_lib_elf64_bytes_with_options(
            &prog,
            AotCompileOptions::with_target_cpu(AotTarget::X86_64Linux, TargetCpu::Baseline),
        )
        .map_err(|e| e.to_string())?;
        let dis = disassemble_shared_so(&so, "swar_const_store_dis")?;
        // 4B SWAR stores emit 32-bit immediate movl (`$0x44434241`, `$0xa0d0a0d`, `$0x3030755c`, `$0xefbeadde`).
        assert!(
            dis.contains("0x44434241") && dis.contains("0xa0d0a0d") && dis.contains("0x3030755c"),
            "expected 32-bit SWAR immediate stores in disassembly"
        );
        // 8B SWAR stores load 64-bit imm (`HTTP/1.1` = 0x312e312f50545448) and store 64-bit qword.
        assert!(
            dis.contains("0x312e312f50545448") && dis.contains("0x8877665544332211"),
            "expected 64-bit SWAR immediate stores in disassembly"
        );
    }

    if !cfg!(all(target_os = "linux", target_arch = "x86_64")) || !has_cc() {
        return Ok(());
    }

    // Sweep len = 0..=24 and boundary offsets including -1, len-7..=len (triggering trap 71 with partial writes!).
    let mut cases: Vec<(usize, usize, i64, i64)> = Vec::new();
    for len in 0usize..=24 {
        let li = i64::try_from(len).unwrap_or(0);
        let mut offs = vec![-1i64, 0, 1, li - 7, li - 4, li - 3, li - 1, li, li + 2];
        offs.sort_unstable();
        offs.dedup();
        for off in offs {
            for fid in 0..7usize {
                let extra = if fid == 5 { 2 } else { 0 };
                cases.push((fid, len, off, extra));
            }
        }
    }
    // Extreme wrapping offsets.
    for fid in 0..7usize {
        cases.push((fid, 16, i64::MAX - 2, 0));
        cases.push((fid, 16, i64::MIN, 0));
    }

    let syms = [
        "st4_fwd",
        "st4_sub",
        "st4_rev",
        "st8_fwd",
        "st8_rev",
        "st4_add2",
        "st4_local",
    ];
    let mut expected = String::new();
    let mut c_cases = String::new();
    for (fid, len, off, extra) in &cases {
        let sym = syms.get(*fid).copied().unwrap_or("st4_fwd");
        let mut buf = vec![0xAAu8; *len];
        let mut args = vec![Tier0ExportArg::BufMut(&mut buf), Tier0ExportArg::I64(*off)];
        if *fid == 5 {
            args.push(Tier0ExportArg::I64(*extra));
        }
        let res = execute_tier0_export_call(&prog, sym, &mut args)
            .map_err(|e| format!("tier0 {sym} len={len} off={off}: {e}"))?;
        drop(args);
        let _ = writeln!(
            expected,
            "{fid}:{len}:{off}:{extra}:st={}:ret={}:buf={}",
            res.status,
            res.bits,
            fmt_hex(&buf)
        );
        if *fid == 5 {
            let _ = writeln!(
                c_cases,
                "  run_add2({fid}, {len}, {}, {});",
                fmt_c_i64(*off),
                fmt_c_i64(*extra)
            );
        } else {
            let _ = writeln!(
                c_cases,
                "  run_one({fid}, {len}, {}, {sym});",
                fmt_c_i64(*off)
            );
        }
    }

    let c_host = format!(
        r#"
typedef rul_abi_result_t (*fn1_t)(rul_slice_mut_t*, int64_t);
static void run_one(int fid, size_t len, int64_t off, fn1_t f) {{
  uint8_t buf[32];
  memset(buf, 0xAA, sizeof(buf));
  rul_slice_mut_t d = {{ buf, len }};
  rul_abi_result_t r = f(&d, off);
  printf("%d:%zu:%lld:0:st=%d:ret=%llu:buf=", fid, len, (long long)off, r.status, (unsigned long long)r.bits);
  print_hex(buf, len);
  printf("\n");
}}
static void run_add2(int fid, size_t len, int64_t a, int64_t b) {{
  uint8_t buf[32];
  memset(buf, 0xAA, sizeof(buf));
  rul_slice_mut_t d = {{ buf, len }};
  rul_abi_result_t r = st4_add2(&d, a, b);
  printf("%d:%zu:%lld:%lld:st=%d:ret=%llu:buf=", fid, len, (long long)a, (long long)b, r.status, (unsigned long long)r.bits);
  print_hex(buf, len);
  printf("\n");
}}
int main(void) {{
{c_cases}
  return 0;
}}
"#
    );

    let actual = compile_and_run_rlfx_host(
        &prog,
        AotCompileOptions::with_target_cpu(AotTarget::X86_64Linux, TargetCpu::Baseline),
        &c_host,
        "swar_const_store_run",
    )?;
    assert_eq!(actual, expected, "SWAR ConstStore Tier 0 != AOT parity");

    // Also verify standalone executable exit code 71 on boundary OOB store.
    let oob_rul = r#"
cap 0x0
proof auto rule=region_decl target=0 lo=0 hi=64 witness=u8:plain
RegionNew u8x1 0 5
$b0 = Cast u8x1 65
$b1 = Cast u8x1 66
$b2 = Cast u8x1 67
$b3 = Cast u8x1 68
RegionStore u8x1 0 3 $b0
RegionStore u8x1 0 4 $b1
RegionStore u8x1 0 5 $b2
RegionStore u8x1 0 6 $b3
$z = ConstI64 i64x1 0
output $z
"#;
    let oob_prog = assemble_rul(oob_rul).map_err(|e| format!("assemble oob: {e}"))?;
    verify_program(&oob_prog).map_err(|e| format!("verify oob: {e}"))?;
    assert_eq!(
        run_host_exit_code(&oob_prog, "swar_store_oob71")?,
        Some(AOT_EXIT_GATHER_OOB),
        "standalone SWAR ConstStore OOB must exit with trap 71"
    );
    Ok(())
}

/// Builds an RLFX shared library exercising Pattern 2a (4B & 8B Literal Match) and Pattern 2b
/// (4B & 8B LE Word Load).
fn build_match_and_load_lib() -> Result<RulProgram, String> {
    let rul = r#"
cap 0x0
c_export 0 func=0 sym="match4_sub" params=buf_ro(0),i64 ret=i64
c_export 1 func=1 sym="match4_add" params=buf_ro(0),i64 ret=i64
c_export 2 func=2 sym="match8_http" params=buf_ro(0),i64 ret=i64
c_export 3 func=3 sym="load4_le" params=buf_ro(0),i64 ret=i64
c_export 4 func=4 sym="load8_le" params=buf_ro(0),i64 ret=i64

proof auto rule=region_decl target=0 lo=0 hi=4096 witness=u8:plain
proof auto rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof auto rule=func_sig target=1 lo=1 hi=i64 witness=i64
proof auto rule=func_sig target=2 lo=1 hi=i64 witness=i64
proof auto rule=func_sig target=3 lo=1 hi=i64 witness=i64
proof auto rule=func_sig target=4 lo=1 hi=i64 witness=i64
func_region_effect func=0 slot=0 pre=leased post=leased
func_region_effect func=1 slot=0 pre=leased post=leased
func_region_effect func=2 slot=0 pre=leased post=leased
func_region_effect func=3 slot=0 pre=leased post=leased
func_region_effect func=4 slot=0 pre=leased post=leased

# Balanced MaskAnd with reverse Sub offsets (tail of an HTTP version: "P/1.")
Func 0
local %end = 0
$v2 = Sub %end 2
$u2 = RegionLoad u8x1 0 $v2
$c2 = Cast $u2
$m2 = CmpEq $c2 46
$v3 = Sub %end 3
$u3 = RegionLoad u8x1 0 $v3
$c3 = Cast $u3
$m3 = CmpEq $c3 49
$m23 = MaskAnd $m2 $m3
$v4 = Sub %end 4
$u4 = RegionLoad u8x1 0 $v4
$c4 = Cast $u4
$m4 = CmpEq $c4 47
$v5 = Sub %end 5
$u5 = RegionLoad u8x1 0 $v5
$c5 = Cast $u5
$m5 = CmpEq $c5 80
$m45 = MaskAnd $m4 $m5
$ok = MaskAnd $m23 $m45
$r = Cast $ok
Return $r
End 0

# Left-associated MaskAnd with Add 0..3 ("GET ")
Func 1
local %off = 0
$u0 = RegionLoad u8x1 0 %off
$c0 = Cast $u0
$m0 = CmpEq $c0 71
$p1 = Add %off 1
$u1 = RegionLoad u8x1 0 $p1
$c1 = Cast $u1
$m1 = CmpEq $c1 69
$a01 = MaskAnd $m0 $m1
$p2 = Add %off 2
$u2 = RegionLoad u8x1 0 $p2
$c2 = Cast $u2
$m2 = CmpEq $c2 84
$a02 = MaskAnd $a01 $m2
$p3 = Add %off 3
$u3 = RegionLoad u8x1 0 $p3
$c3 = Cast $u3
$m3 = CmpEq $c3 32
$a03 = MaskAnd $a02 $m3
$r = Cast $a03
Return $r
End 0

# 8-byte literal match ("HTTP/1.1")
Func 2
local %off = 0
$u0 = RegionLoad u8x1 0 %off
$c0 = Cast $u0
$m0 = CmpEq $c0 72
$p1 = Add %off 1
$u1 = RegionLoad u8x1 0 $p1
$c1 = Cast $u1
$m1 = CmpEq $c1 84
$a01 = MaskAnd $m0 $m1
$p2 = Add %off 2
$u2 = RegionLoad u8x1 0 $p2
$c2 = Cast $u2
$m2 = CmpEq $c2 84
$p3 = Add %off 3
$u3 = RegionLoad u8x1 0 $p3
$c3 = Cast $u3
$m3 = CmpEq $c3 80
$a23 = MaskAnd $m2 $m3
$a03 = MaskAnd $a01 $a23
$p4 = Add %off 4
$u4 = RegionLoad u8x1 0 $p4
$c4 = Cast $u4
$m4 = CmpEq $c4 47
$p5 = Add %off 5
$u5 = RegionLoad u8x1 0 $p5
$c5 = Cast $u5
$m5 = CmpEq $c5 49
$a45 = MaskAnd $m4 $m5
$p6 = Add %off 6
$u6 = RegionLoad u8x1 0 $p6
$c6 = Cast $u6
$m6 = CmpEq $c6 46
$p7 = Add %off 7
$u7 = RegionLoad u8x1 0 $p7
$c7 = Cast $u7
$m7 = CmpEq $c7 49
$a67 = MaskAnd $m6 $m7
$a47 = MaskAnd $a45 $a67
$ok = MaskAnd $a03 $a47
$r = Cast $ok
Return $r
End 0

# 4-byte LE word load: b0 | (b1<<8) | (b2<<16) | (b3<<24)
Func 3
local %off = 0
$u0 = RegionLoad u8x1 0 %off
$b0 = Cast $u0
$p1 = Add %off 1
$u1 = RegionLoad u8x1 0 $p1
$b1 = Cast $u1
$s1 = Shl $b1 8
$o1 = BitOr $b0 $s1
$p2 = Add %off 2
$u2 = RegionLoad u8x1 0 $p2
$b2 = Cast $u2
$s2 = Shl $b2 16
$o2 = BitOr $o1 $s2
$p3 = Add %off 3
$u3 = RegionLoad u8x1 0 $p3
$b3 = Cast $u3
$s3 = Shl $b3 24
$o3 = BitOr $o2 $s3
Return $o3
End 0

# 8-byte LE word load: b0 | (b1<<8) | ... | (b7<<56)
Func 4
local %off = 0
$u0 = RegionLoad u8x1 0 %off
$b0 = Cast $u0
$p1 = Add %off 1
$u1 = RegionLoad u8x1 0 $p1
$b1 = Cast $u1
$s1 = Shl $b1 8
$o1 = BitOr $b0 $s1
$p2 = Add %off 2
$u2 = RegionLoad u8x1 0 $p2
$b2 = Cast $u2
$s2 = Shl $b2 16
$o2 = BitOr $o1 $s2
$p3 = Add %off 3
$u3 = RegionLoad u8x1 0 $p3
$b3 = Cast $u3
$s3 = Shl $b3 24
$o3 = BitOr $o2 $s3
$p4 = Add %off 4
$u4 = RegionLoad u8x1 0 $p4
$b4 = Cast $u4
$s4 = Shl $b4 32
$o4 = BitOr $o3 $s4
$p5 = Add %off 5
$u5 = RegionLoad u8x1 0 $p5
$b5 = Cast $u5
$s5 = Shl $b5 40
$o5 = BitOr $o4 $s5
$p6 = Add %off 6
$u6 = RegionLoad u8x1 0 $p6
$b6 = Cast $u6
$s6 = Shl $b6 48
$o6 = BitOr $o5 $s6
$p7 = Add %off 7
$u7 = RegionLoad u8x1 0 $p7
$b7 = Cast $u7
$s7 = Shl $b7 56
$o7 = BitOr $o6 $s7
Return $o7
End 0
"#;
    let prog = assemble_rul(rul).map_err(|e| format!("assemble match_load: {e}"))?;
    verify_shared_library(&prog).map_err(|e| format!("verify match_load: {e}"))?;
    Ok(prog)
}

#[test]
fn test_swar_literal_match_and_le_load_4b_8b_parity() -> Result<(), String> {
    let prog = build_match_and_load_lib()?;
    let stats = analyze_program_swar_stats(&prog).map_err(|e| e.to_string())?;
    assert_eq!(stats.literal_match_4, 2, "stats={stats:?}");
    assert_eq!(stats.literal_match_8, 1, "stats={stats:?}");
    assert_eq!(stats.le_load_4, 1, "stats={stats:?}");
    assert_eq!(stats.le_load_8, 1, "stats={stats:?}");

    if has_llvm_objdump() {
        let (so, _) = compile_shared_lib_elf64_bytes_with_options(
            &prog,
            AotCompileOptions::with_target_cpu(AotTarget::X86_64Linux, TargetCpu::Baseline),
        )
        .map_err(|e| e.to_string())?;
        let dis = disassemble_shared_so(&so, "swar_match_load_dis")?;
        // "P/1." = 0x2e312f50, "GET " = 0x20544547, "HTTP/1.1" = 0x312e312f50545448
        assert!(
            dis.contains("0x2e312f50")
                && dis.contains("0x20544547")
                && dis.contains("0x312e312f50545448"),
            "expected 4B/8B SWAR literal compare immediates in disassembly"
        );
        assert!(
            dis.contains("movl\t(%r11,") || dis.contains("movl\t(%r11,"),
            "expected 32-bit LE word load in disassembly"
        );
        assert!(
            dis.contains("movq\t(%r11,"),
            "expected 64-bit LE word load in disassembly"
        );
    }

    if !cfg!(all(target_os = "linux", target_arch = "x86_64")) || !has_cc() {
        return Ok(());
    }

    let syms = [
        "match4_sub",
        "match4_add",
        "match8_http",
        "load4_le",
        "load8_le",
    ];
    let base_payload = b"GET /health HTTP/1.1\r\n\xF1\x82";
    let mut expected = String::new();
    let mut c_cases = String::new();

    for len in 0usize..=24 {
        let li = i64::try_from(len).unwrap_or(0);
        let slice = base_payload.get(..len).unwrap_or(base_payload);
        let mut offs = vec![-1i64, 0, 12, li - 7, li - 4, li - 1, li];
        offs.sort_unstable();
        offs.dedup();
        for off in offs {
            for (fid, &sym) in syms.iter().enumerate() {
                let mut args = vec![Tier0ExportArg::BufRo(slice), Tier0ExportArg::I64(off)];
                let res = execute_tier0_export_call(&prog, sym, &mut args)
                    .map_err(|e| format!("tier0 {sym} len={len} off={off}: {e}"))?;
                let _ = writeln!(
                    expected,
                    "p:{fid}:{len}:{off}:st={}:ret={}",
                    res.status, res.bits
                );
                let _ = writeln!(
                    c_cases,
                    "  run_ro({fid}, {len}, (int64_t){off}LL, {sym}, -1);"
                );
            }
        }
    }
    // Single-bit flip at every byte position 0..8 inside "HTTP/1.1" (offset 12) and "GET " (offset 0).
    for flip in 0usize..20 {
        let mut mutated = base_payload.to_vec();
        if let Some(b) = mutated.get_mut(flip) {
            *b ^= 1;
        }
        for (fid, &sym) in syms.iter().enumerate() {
            let off = match fid {
                0 => 20i64, // end=20 -> checks 15..19 ("P/1.")
                1 => 0i64,  // "GET "
                2 => 12i64, // "HTTP/1.1"
                3 => 12i64,
                _ => 12i64,
            };
            let mut args = vec![Tier0ExportArg::BufRo(&mutated), Tier0ExportArg::I64(off)];
            let res = execute_tier0_export_call(&prog, sym, &mut args)
                .map_err(|e| format!("tier0 flip {flip} {sym}: {e}"))?;
            let _ = writeln!(
                expected,
                "f:{fid}:{flip}:{off}:st={}:ret={}",
                res.status, res.bits
            );
            let _ = writeln!(
                c_cases,
                "  run_ro({fid}, 24, (int64_t){off}LL, {sym}, {flip});"
            );
        }
    }

    let c_host = format!(
        r#"
static const uint8_t BASE_PAYLOAD[24] = "GET /health HTTP/1.1\r\n\xf1\x82";
typedef rul_abi_result_t (*fn_ro_t)(const rul_slice_t*, int64_t);
static void run_ro(int fid, size_t len, int64_t off, fn_ro_t f, int flip) {{
  uint8_t buf[24];
  memcpy(buf, BASE_PAYLOAD, 24);
  if (flip >= 0 && flip < 24) buf[flip] ^= 1;
  rul_slice_t d = {{ buf, len }};
  rul_abi_result_t r = f(&d, off);
  if (flip < 0)
    printf("p:%d:%zu:%lld:st=%d:ret=%llu\n", fid, len, (long long)off, r.status, (unsigned long long)r.bits);
  else
    printf("f:%d:%d:%lld:st=%d:ret=%llu\n", fid, flip, (long long)off, r.status, (unsigned long long)r.bits);
}}
int main(void) {{
{c_cases}
  return 0;
}}
"#
    );

    let actual = compile_and_run_rlfx_host(
        &prog,
        AotCompileOptions::with_target_cpu(AotTarget::X86_64Linux, TargetCpu::Baseline),
        &c_host,
        "swar_match_load_run",
    )?;
    assert_eq!(actual, expected, "SWAR Match/Load Tier 0 != AOT parity");
    Ok(())
}

/// Builds an RLFX shared library exercising Pattern 3 (4B & 8B Byte Copy) plus negative aliasing:
/// - func 0 `cp4_inter`: interleaved 4B copy `buf_ro(0) -> buf_mut(1)` (fuses!)
/// - func 1 `cp8_inter`: interleaved 8B copy `buf_ro(0) -> buf_mut(1)` (fuses!)
/// - func 2 `cp4_batch_same`: batched 4 loads then 4 stores on same `buf_mut(1)` (fuses!)
/// - func 3 `cp8_batch_same`: batched 8 loads then 8 stores on same `buf_mut(1)` (fuses!)
/// - func 4 `cp4_alias_same`: interleaved 4B copy on same `buf_mut(1)` (MUST NOT fuse!)
fn build_copy_lib() -> Result<RulProgram, String> {
    let rul = r#"
cap 0x0
c_export 0 func=0 sym="cp4_inter" params=buf_ro(0),buf_mut(1),i64,i64 ret=i64
c_export 1 func=1 sym="cp8_inter" params=buf_ro(0),buf_mut(1),i64,i64 ret=i64
c_export 2 func=2 sym="cp4_batch_same" params=buf_mut(1),i64,i64 ret=i64
c_export 3 func=3 sym="cp8_batch_same" params=buf_mut(1),i64,i64 ret=i64
c_export 4 func=4 sym="cp4_alias_same" params=buf_mut(1),i64,i64 ret=i64

proof auto rule=region_decl target=0 lo=0 hi=4096 witness=u8:plain
proof auto rule=region_decl target=1 lo=0 hi=4096 witness=u8:plain
proof auto rule=func_sig target=0 lo=2 hi=i64,i64 witness=i64
proof auto rule=func_sig target=1 lo=2 hi=i64,i64 witness=i64
proof auto rule=func_sig target=2 lo=2 hi=i64,i64 witness=i64
proof auto rule=func_sig target=3 lo=2 hi=i64,i64 witness=i64
proof auto rule=func_sig target=4 lo=2 hi=i64,i64 witness=i64
func_region_effect func=0 slot=0 pre=leased post=leased
func_region_effect func=0 slot=1 pre=owned post=owned
func_region_effect func=1 slot=0 pre=leased post=leased
func_region_effect func=1 slot=1 pre=owned post=owned
func_region_effect func=2 slot=1 pre=owned post=owned
func_region_effect func=3 slot=1 pre=owned post=owned
func_region_effect func=4 slot=1 pre=owned post=owned

Func 0
local %s = 0
local %d = 1
$v0 = RegionLoad u8x1 0 %s
RegionStore u8x1 1 %d $v0
$s1 = Add %s 1
$v1 = RegionLoad u8x1 0 $s1
$d1 = Add %d 1
RegionStore u8x1 1 $d1 $v1
$s2 = Add %s 2
$v2 = RegionLoad u8x1 0 $s2
$d2 = Add %d 2
RegionStore u8x1 1 $d2 $v2
$s3 = Add %s 3
$v3 = RegionLoad u8x1 0 $s3
$d3 = Add %d 3
RegionStore u8x1 1 $d3 $v3
Return 4
End 0

Func 1
local %s = 0
local %d = 1
$v0 = RegionLoad u8x1 0 %s
RegionStore u8x1 1 %d $v0
$s1 = Add %s 1
$v1 = RegionLoad u8x1 0 $s1
$d1 = Add %d 1
RegionStore u8x1 1 $d1 $v1
$s2 = Add %s 2
$v2 = RegionLoad u8x1 0 $s2
$d2 = Add %d 2
RegionStore u8x1 1 $d2 $v2
$s3 = Add %s 3
$v3 = RegionLoad u8x1 0 $s3
$d3 = Add %d 3
RegionStore u8x1 1 $d3 $v3
$s4 = Add %s 4
$v4 = RegionLoad u8x1 0 $s4
$d4 = Add %d 4
RegionStore u8x1 1 $d4 $v4
$s5 = Add %s 5
$v5 = RegionLoad u8x1 0 $s5
$d5 = Add %d 5
RegionStore u8x1 1 $d5 $v5
$s6 = Add %s 6
$v6 = RegionLoad u8x1 0 $s6
$d6 = Add %d 6
RegionStore u8x1 1 $d6 $v6
$s7 = Add %s 7
$v7 = RegionLoad u8x1 0 $s7
$d7 = Add %d 7
RegionStore u8x1 1 $d7 $v7
Return 8
End 0

Func 2
local %s = 0
local %d = 1
$v0 = RegionLoad u8x1 1 %s
$s1 = Add %s 1
$v1 = RegionLoad u8x1 1 $s1
$s2 = Add %s 2
$v2 = RegionLoad u8x1 1 $s2
$s3 = Add %s 3
$v3 = RegionLoad u8x1 1 $s3
RegionStore u8x1 1 %d $v0
$d1 = Add %d 1
RegionStore u8x1 1 $d1 $v1
$d2 = Add %d 2
RegionStore u8x1 1 $d2 $v2
$d3 = Add %d 3
RegionStore u8x1 1 $d3 $v3
Return 40
End 0

Func 3
local %s = 0
local %d = 1
$v0 = RegionLoad u8x1 1 %s
$s1 = Add %s 1
$v1 = RegionLoad u8x1 1 $s1
$s2 = Add %s 2
$v2 = RegionLoad u8x1 1 $s2
$s3 = Add %s 3
$v3 = RegionLoad u8x1 1 $s3
$s4 = Add %s 4
$v4 = RegionLoad u8x1 1 $s4
$s5 = Add %s 5
$v5 = RegionLoad u8x1 1 $s5
$s6 = Add %s 6
$v6 = RegionLoad u8x1 1 $s6
$s7 = Add %s 7
$v7 = RegionLoad u8x1 1 $s7
RegionStore u8x1 1 %d $v0
$d1 = Add %d 1
RegionStore u8x1 1 $d1 $v1
$d2 = Add %d 2
RegionStore u8x1 1 $d2 $v2
$d3 = Add %d 3
RegionStore u8x1 1 $d3 $v3
$d4 = Add %d 4
RegionStore u8x1 1 $d4 $v4
$d5 = Add %d 5
RegionStore u8x1 1 $d5 $v5
$d6 = Add %d 6
RegionStore u8x1 1 $d6 $v6
$d7 = Add %d 7
RegionStore u8x1 1 $d7 $v7
Return 80
End 0

Func 4
local %s = 0
local %d = 1
$v0 = RegionLoad u8x1 1 %s
RegionStore u8x1 1 %d $v0
$s1 = Add %s 1
$v1 = RegionLoad u8x1 1 $s1
$d1 = Add %d 1
RegionStore u8x1 1 $d1 $v1
$s2 = Add %s 2
$v2 = RegionLoad u8x1 1 $s2
$d2 = Add %d 2
RegionStore u8x1 1 $d2 $v2
$s3 = Add %s 3
$v3 = RegionLoad u8x1 1 $s3
$d3 = Add %d 3
RegionStore u8x1 1 $d3 $v3
Return 99
End 0
"#;
    let prog = assemble_rul(rul).map_err(|e| format!("assemble copy: {e}"))?;
    verify_shared_library(&prog).map_err(|e| format!("verify copy: {e}"))?;
    Ok(prog)
}

#[test]
fn test_swar_byte_copy_4b_8b_and_aliasing_trap71_parity() -> Result<(), String> {
    let prog = build_copy_lib()?;
    let stats = analyze_program_swar_stats(&prog).map_err(|e| e.to_string())?;
    assert_eq!(
        stats.copy_4, 2,
        "expected exactly 2 4B SWAR copies (not interleaved same-slot!), got {stats:?}"
    );
    assert_eq!(stats.copy_8, 2, "expected 2 8B SWAR copies, got {stats:?}");

    if !cfg!(all(target_os = "linux", target_arch = "x86_64")) || !has_cc() {
        return Ok(());
    }

    let mut expected = String::new();
    let mut c_cases = String::new();
    let src_seed: Vec<u8> = (0..24u8).map(|i| 0x10 + i).collect();
    let dst_seed: Vec<u8> = (0..24u8).map(|i| 0xA0 + i).collect();

    // Cross-region 4B & 8B copies across len = 0..=24 and boundary OOB offsets.
    for len in [0usize, 1, 3, 4, 5, 7, 8, 9, 12, 16, 24] {
        let li = i64::try_from(len).unwrap_or(0);
        for &(s_off, d_off) in &[
            (0i64, 0i64),
            (-1, 0),
            (0, -1),
            (li - 3, 0),
            (0, li - 3),
            (li - 7, 0),
            (0, li - 7),
            (li - 1, li - 1),
            (li, 0),
            (0, li),
            (2, 5),
        ] {
            for (fid, sym) in [(0usize, "cp4_inter"), (1usize, "cp8_inter")] {
                let src = src_seed.get(..len).unwrap_or(&src_seed);
                let mut dst = dst_seed.get(..len).unwrap_or(&dst_seed).to_vec();
                let mut args = vec![
                    Tier0ExportArg::BufRo(src),
                    Tier0ExportArg::BufMut(&mut dst),
                    Tier0ExportArg::I64(s_off),
                    Tier0ExportArg::I64(d_off),
                ];
                let res = execute_tier0_export_call(&prog, sym, &mut args)
                    .map_err(|e| format!("tier0 {sym}: {e}"))?;
                drop(args);
                let _ = writeln!(
                    expected,
                    "x:{fid}:{len}:{s_off}:{d_off}:st={}:ret={}:dst={}",
                    res.status,
                    res.bits,
                    fmt_hex(&dst)
                );
                let _ = writeln!(
                    c_cases,
                    "  run_x({fid}, {len}, (int64_t){s_off}LL, (int64_t){d_off}LL, {sym});"
                );
            }
        }
    }

    // Same-slot batched (4B/8B) and interleaved aliasing (4B) copies including forward/backward overlap & OOB.
    for len in [0usize, 3, 4, 6, 8, 10, 16, 24] {
        let li = i64::try_from(len).unwrap_or(0);
        for &(s_off, d_off) in &[
            (2i64, 3i64), // forward overlap distance 1!
            (3, 2),       // backward overlap distance 1!
            (0, 0),
            (-1, 0),
            (0, -1),
            (li - 3, 0),
            (0, li - 3),
            (li - 7, 1),
            (1, li - 7),
        ] {
            for (fid, sym) in [
                (2usize, "cp4_batch_same"),
                (3usize, "cp8_batch_same"),
                (4usize, "cp4_alias_same"),
            ] {
                let mut buf = dst_seed.get(..len).unwrap_or(&dst_seed).to_vec();
                let mut args = vec![
                    Tier0ExportArg::BufMut(&mut buf),
                    Tier0ExportArg::I64(s_off),
                    Tier0ExportArg::I64(d_off),
                ];
                let res = execute_tier0_export_call(&prog, sym, &mut args)
                    .map_err(|e| format!("tier0 {sym}: {e}"))?;
                drop(args);
                let _ = writeln!(
                    expected,
                    "s:{fid}:{len}:{s_off}:{d_off}:st={}:ret={}:dst={}",
                    res.status,
                    res.bits,
                    fmt_hex(&buf)
                );
                let _ = writeln!(
                    c_cases,
                    "  run_s({fid}, {len}, (int64_t){s_off}LL, (int64_t){d_off}LL, {sym});"
                );
            }
        }
    }

    let c_host = format!(
        r#"
typedef rul_abi_result_t (*fn_x_t)(const rul_slice_t*, rul_slice_mut_t*, int64_t, int64_t);
typedef rul_abi_result_t (*fn_s_t)(rul_slice_mut_t*, int64_t, int64_t);
static void run_x(int fid, size_t len, int64_t so, int64_t doff, fn_x_t f) {{
  uint8_t src[24], dst[24];
  for (size_t i = 0; i < 24; i++) {{ src[i] = (uint8_t)(0x10 + i); dst[i] = (uint8_t)(0xA0 + i); }}
  rul_slice_t ds = {{ src, len }};
  rul_slice_mut_t dd = {{ dst, len }};
  rul_abi_result_t r = f(&ds, &dd, so, doff);
  printf("x:%d:%zu:%lld:%lld:st=%d:ret=%llu:dst=", fid, len, (long long)so, (long long)doff, r.status, (unsigned long long)r.bits);
  print_hex(dst, len);
  printf("\n");
}}
static void run_s(int fid, size_t len, int64_t so, int64_t doff, fn_s_t f) {{
  uint8_t buf[24];
  for (size_t i = 0; i < 24; i++) buf[i] = (uint8_t)(0xA0 + i);
  rul_slice_mut_t db = {{ buf, len }};
  rul_abi_result_t r = f(&db, so, doff);
  printf("s:%d:%zu:%lld:%lld:st=%d:ret=%llu:dst=", fid, len, (long long)so, (long long)doff, r.status, (unsigned long long)r.bits);
  print_hex(buf, len);
  printf("\n");
}}
int main(void) {{
{c_cases}
  return 0;
}}
"#
    );

    let actual = compile_and_run_rlfx_host(
        &prog,
        AotCompileOptions::with_target_cpu(AotTarget::X86_64Linux, TargetCpu::Baseline),
        &c_host,
        "swar_copy_run",
    )?;
    assert_eq!(actual, expected, "SWAR Copy Tier 0 != AOT parity");
    Ok(())
}

#[test]
fn test_block_region_base_pinning_reduces_r15_loads_and_preserves_parity() -> Result<(), String> {
    // 6 i64 region loads + stores on slot 0 in one straight basic block (plus If fallthrough),
    // followed by a RegionGrow that forces a fresh reload of region[0].base.
    let rul = r#"
cap 0x0
proof auto rule=region_decl target=0 lo=0 hi=4096 witness=i64:plain
proof auto rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof auto rule=func_sig target=1 lo=0 hi=0 witness=i64
func_region_effect func=0 slot=0 pre=owned post=owned

Func 0
local %i = 0
$a0 = RegionLoad i64x1 0 %i
$p1 = Add %i 1
$a1 = RegionLoad i64x1 0 $p1
$s1 = Add $a0 $a1
$p2 = Add %i 2
$a2 = RegionLoad i64x1 0 $p2
$s2 = Add $s1 $a2
$p3 = Add %i 3
$a3 = RegionLoad i64x1 0 $p3
$s3 = Add $s2 $a3
RegionStore i64x1 0 %i $s3
$gt = CmpGt $s3 0
If $gt
  $a4 = RegionLoad i64x1 0 $p1
  $s4 = Add $s3 $a4
  RegionStore i64x1 0 $p2 $s4
End
# Grow invalidates cached r11 base pointer (buffer may relocate!)
RegionGrow 0 128
$g = RegionLoad i64x1 0 $p2
Return $g
End 0

$entry = Func 1
RegionNew i64x1 0 16
RegionStore i64x1 0 0 10
RegionStore i64x1 0 1 20
RegionStore i64x1 0 2 30
RegionStore i64x1 0 3 40
$res = Call 0(0)
Return $res
End 0
output $entry
"#;
    let prog = assemble_rul(rul).map_err(|e| format!("assemble pin: {e}"))?;
    verify_program(&prog).map_err(|e| format!("verify pin: {e}"))?;

    let (elf, _) = compile_to_elf64_bytes_for_target(&prog, AotTarget::X86_64Linux)
        .map_err(|e| e.to_string())?;
    if has_llvm_objdump() {
        let dis = disassemble_elf(&elf, "swar_base_pin_dis")?;
        // Count `movq (%r15), %r11` loads: without pinning, 6 accesses in func 0 + 4 in main = 10+.
        // With block pinning (and If fallthrough), func 0 needs only 2 (entry + after RegionGrow),
        // and main needs only 1 -> total <= 4!
        let r11_r15_loads = dis
            .lines()
            .filter(|l| l.contains("movq") && l.contains("(%r15)") && l.contains("%r11"))
            .count();
        assert!(
            r11_r15_loads <= 4,
            "expected block base pinning to reduce `movq (%r15), %r11` to <= 4, found {r11_r15_loads}\n{dis}"
        );
    }

    if !cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        return Ok(());
    }
    let expected = tier0_scalar_i64(&prog)?;
    let actual = run_host_scalar(&prog, "swar_base_pin_run")?;
    assert_eq!(actual, expected, "Base pinning Tier 0 != AOT");
    Ok(())
}

#[test]
fn test_bulk_copy_lt32_and_bulk_scan_zero_spill_parity() -> Result<(), String> {
    // Exercises BulkCopy < 32B (0..31B + >=32B + overlap + trap 70/71) and BulkScan (1..4 tests,
    // short < 32B spans inside 64B region, >= 32B spans, live f64 preservation, trap 70/71).
    let rul = r#"
cap DIVERGE
c_export 0 func=0 sym="rul_bcopy" params=buf_ro(0),buf_mut(1),i64,i64,i64 ret=i64
c_export 1 func=1 sym="rul_bcopy_lb19" params=buf_ro(0),buf_mut(1),i64,i64,i64 ret=i64
c_export 2 func=2 sym="rul_bcopy_same" params=buf_mut(1),i64,i64,i64 ret=i64
c_export 3 func=3 sym="bscan4" params=buf_ro(0),i64,i64 ret=i64
c_export 4 func=4 sym="bscan4_lb20" params=buf_ro(0),i64,i64 ret=i64
c_export 5 func=5 sym="bscan4_f64" params=buf_ro(0),i64,i64,f64 ret=i64

proof 1 rule=loop_bound target=0 lo=0 hi=19 witness=0
proof 2 rule=loop_bound target=0 lo=0 hi=20 witness=0
proof auto rule=region_decl target=0 lo=0 hi=4096 witness=u8:plain
proof auto rule=region_decl target=1 lo=0 hi=4096 witness=u8:plain
proof auto rule=func_sig target=0 lo=3 hi=i64,i64,i64 witness=i64
proof auto rule=func_sig target=1 lo=3 hi=i64,i64,i64 witness=i64
proof auto rule=func_sig target=2 lo=3 hi=i64,i64,i64 witness=i64
proof auto rule=func_sig target=3 lo=2 hi=i64,i64 witness=i64
proof auto rule=func_sig target=4 lo=2 hi=i64,i64 witness=i64
proof auto rule=func_sig target=5 lo=3 hi=i64,i64,f64 witness=i64
func_region_effect func=0 slot=0 pre=leased post=leased
func_region_effect func=0 slot=1 pre=owned post=owned
func_region_effect func=1 slot=0 pre=leased post=leased
func_region_effect func=1 slot=1 pre=owned post=owned
func_region_effect func=2 slot=1 pre=owned post=owned
func_region_effect func=3 slot=0 pre=leased post=leased
func_region_effect func=4 slot=0 pre=leased post=leased
func_region_effect func=5 slot=0 pre=leased post=leased

Func 0
local %s = 0
local %d = 1
local %n = 2
local %i = 3
%i = 0
Block
  Loop
    $c = CmpLt %i %n
    $m = MaskNot $c
    BrIf $m 1
    $si = Add %s %i
    $b = RegionLoad u8x1 0 $si
    $di = Add %d %i
    RegionStore u8x1 1 $di $b
    %i = Add %i 1
    Br 0
  End
End
Return %i
End 0

Func 1
local %s = 0
local %d = 1
local %n = 2
local %i = 3
%i = 0
Block
  Loop proof=1
    $c = CmpLt %i %n
    $m = MaskNot $c
    BrIf $m 1
    $si = Add %s %i
    $b = RegionLoad u8x1 0 $si
    $di = Add %d %i
    RegionStore u8x1 1 $di $b
    %i = Add %i 1
    Br 0
  End
End
Return %i
End 0

Func 2
local %s = 0
local %d = 1
local %n = 2
local %i = 3
%i = 0
Block
  Loop
    $c = CmpLt %i %n
    $m = MaskNot $c
    BrIf $m 1
    $si = Add %s %i
    $b = RegionLoad u8x1 1 $si
    $di = Add %d %i
    RegionStore u8x1 1 $di $b
    %i = Add %i 1
    Br 0
  End
End
Return %i
End 0

Func 3
local %off = 0
local %lim = 1
local %i = 2
%i = %off
Block
  Loop
    $c = CmpLt %i %lim
    $m = MaskNot $c
    BrIf $m 1
    $u = RegionLoad u8x1 0 %i
    $b = Cast $u
    $t0 = CmpLt $b 32
    $t1 = CmpEq $b 34
    $t2 = CmpEq $b 92
    $t3 = CmpGt $b 126
    $o01 = MaskOr $t0 $t1
    $o23 = MaskOr $t2 $t3
    $hit = MaskOr $o01 $o23
    If $hit
      Br 2
    End
    %i = Add %i 1
    Br 0
  End
End
Return %i
End 0

Func 4
local %off = 0
local %lim = 1
local %i = 2
%i = %off
Block
  Loop proof=2
    $c = CmpLt %i %lim
    $m = MaskNot $c
    BrIf $m 1
    $u = RegionLoad u8x1 0 %i
    $b = Cast $u
    $t0 = CmpLt $b 32
    $t1 = CmpEq $b 34
    $t2 = CmpEq $b 92
    $t3 = CmpGt $b 126
    $o01 = MaskOr $t0 $t1
    $o23 = MaskOr $t2 $t3
    $hit = MaskOr $o01 $o23
    If $hit
      Br 2
    End
    %i = Add %i 1
    Br 0
  End
End
Return %i
End 0

Func 5
local %off = 0
local %lim = 1
local %fx = 2
local %i = 3
%i = %off
$k15 = ConstF64 f64x1 1.5
$acc = Add f64x1 %fx $k15
Block
  Loop
    $c = CmpLt %i %lim
    $m = MaskNot $c
    BrIf $m 1
    $u = RegionLoad u8x1 0 %i
    $b = Cast $u
    $t0 = CmpLt $b 32
    $t1 = CmpEq $b 34
    $t2 = CmpEq $b 92
    $t3 = CmpGt $b 126
    $o01 = MaskOr $t0 $t1
    $o23 = MaskOr $t2 $t3
    $hit = MaskOr $o01 $o23
    If $hit
      Br 2
    End
    %i = Add %i 1
    Br 0
  End
End
$f_i = Cast i64x1 $acc
$out = Add %i $f_i
Return $out
End 0
"#;
    let prog = assemble_rul(rul).map_err(|e| format!("assemble bulk: {e}"))?;
    verify_shared_library(&prog).map_err(|e| format!("verify bulk: {e}"))?;

    // Check disassembly on Linux x86_64: zero XMM stack spills in the BulkScan stub itself when
    // compiled for a function with no live f64s, and AVX2 stub has both SSE2 <32B & AVX2 >=32B paths.
    if has_llvm_objdump() {
        let scan_only_rul = r#"
cap DIVERGE
proof auto rule=region_decl target=0 lo=0 hi=4096 witness=u8:plain
proof auto rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof auto rule=func_sig target=1 lo=0 hi=0 witness=i64
func_region_effect func=0 slot=0 pre=owned post=owned
Func 0
local %lim = 0
local %i = 1
%i = 0
Block
  Loop
    $c = CmpLt %i %lim
    $m = MaskNot $c
    BrIf $m 1
    $u = RegionLoad u8x1 0 %i
    $b = Cast $u
    $t0 = CmpLt $b 32
    $t1 = CmpEq $b 34
    $t2 = CmpEq $b 92
    $t3 = CmpGt $b 126
    $o01 = MaskOr $t0 $t1
    $o23 = MaskOr $t2 $t3
    $hit = MaskOr $o01 $o23
    If $hit
      Br 2
    End
    %i = Add %i 1
    Br 0
  End
End
Return %i
End 0
$entry = Func 1
RegionNew u8x1 0 64
$r = Call 0(64)
Return $r
End 0
output $entry
"#;
        let scan_only = assemble_rul(scan_only_rul).map_err(|e| format!("asm scan_only: {e}"))?;
        verify_program(&scan_only).map_err(|e| format!("verify scan_only: {e}"))?;
        let (elf_base, _) = compile_to_elf64_bytes_with_options(
            &scan_only,
            AotCompileOptions::with_target_cpu(AotTarget::X86_64Linux, TargetCpu::Baseline),
        )
        .map_err(|e| e.to_string())?;
        let dis_base = disassemble_elf(&elf_base, "bulk_scan_zero_spill_base")?;
        let rsp_xmm_spills = dis_base
            .lines()
            .filter(|l| l.contains("movdqu") && l.contains("%rsp"))
            .count();
        assert_eq!(
            rsp_xmm_spills, 0,
            "Linux BulkScan stub with 0 live f64 must emit 0 XMM stack spills, found {rsp_xmm_spills}\n{dis_base}"
        );
    }

    if !cfg!(all(target_os = "linux", target_arch = "x86_64")) || !has_cc() {
        return Ok(());
    }

    let mut expected = String::new();
    let mut c_cases = String::new();
    let src_data: Vec<u8> = (0..64u8).map(|i| b'a' + (i % 26)).collect();
    let scan_data = b"0123456789abcdefghij\"klmnopqrstuvwxyz0123456789ABC\\DEFGHIJKLMNOP".to_vec();
    assert_eq!(scan_data.len(), 64);

    // Every BulkCopy length 0..=35 + 48 + 64 + OOB trap 71 + LoopBound trap 70.
    let copy_lens: Vec<i64> = (0i64..=35).chain([48, 64]).collect();
    for &n in &copy_lens {
        let mut dst = vec![0xEEu8; 64];
        let mut args = vec![
            Tier0ExportArg::BufRo(&src_data),
            Tier0ExportArg::BufMut(&mut dst),
            Tier0ExportArg::I64(1),
            Tier0ExportArg::I64(2),
            Tier0ExportArg::I64(n),
        ];
        let res = execute_tier0_export_call(&prog, "rul_bcopy", &mut args)
            .map_err(|e| format!("tier0 rul_bcopy n={n}: {e}"))?;
        drop(args);
        let _ = writeln!(
            expected,
            "c0:{n}:st={}:ret={}:dst={}",
            res.status,
            res.bits,
            fmt_hex(&dst)
        );
        let _ = writeln!(c_cases, "  run_c0({n}, 64, 64, 1, 2, rul_bcopy);");
    }
    // OOB trap 71 & LoopBound trap 70 on < 32B and >= 32B copies.
    for &(sl, dl, n, bounded) in &[
        (10usize, 64usize, 25i64, false),
        (64, 13, 25, false),
        (64, 64, 25, true), // loop_bound 19 -> traps 70 after 20 bytes!
        (15, 64, 25, true), // OOB at 15 beats loop_bound 19 -> trap 71!
    ] {
        let sym = if bounded {
            "rul_bcopy_lb19"
        } else {
            "rul_bcopy"
        };
        let mut dst = vec![0xEEu8; dl];
        let mut args = vec![
            Tier0ExportArg::BufRo(src_data.get(..sl).unwrap_or(&src_data)),
            Tier0ExportArg::BufMut(&mut dst),
            Tier0ExportArg::I64(0),
            Tier0ExportArg::I64(0),
            Tier0ExportArg::I64(n),
        ];
        let res = execute_tier0_export_call(&prog, sym, &mut args)
            .map_err(|e| format!("tier0 {sym}: {e}"))?;
        drop(args);
        let _ = writeln!(
            expected,
            "ct:{sl}:{dl}:{n}:{}:st={}:ret={}:dst={}",
            u8::from(bounded),
            res.status,
            res.bits,
            fmt_hex(&dst)
        );
        let _ = writeln!(
            c_cases,
            "  run_ct({sl}, {dl}, {n}, {}, {sym});",
            u8::from(bounded)
        );
    }
    // Same-slot forward & backward overlap for < 32B lengths (1..=31).
    for &(so, doff, n) in &[
        (2i64, 3i64, 20i64),
        (5, 2, 20),
        (4, 5, 11),
        (7, 4, 11),
        (0, 1, 6),
        (3, 1, 6),
    ] {
        let mut buf = src_data.clone();
        let mut args = vec![
            Tier0ExportArg::BufMut(&mut buf),
            Tier0ExportArg::I64(so),
            Tier0ExportArg::I64(doff),
            Tier0ExportArg::I64(n),
        ];
        let res = execute_tier0_export_call(&prog, "rul_bcopy_same", &mut args)
            .map_err(|e| format!("tier0 rul_bcopy_same: {e}"))?;
        drop(args);
        let _ = writeln!(
            expected,
            "cs:{so}:{doff}:{n}:st={}:ret={}:dst={}",
            res.status,
            res.bits,
            fmt_hex(&buf)
        );
        let _ = writeln!(c_cases, "  run_cs({so}, {doff}, {n});");
    }
    // BulkScan 4-test: < 32B spans inside 64B region, < 32B region (24B), >= 32B spans, OOB 71, lb 70, live f64.
    for &(len, off, lim, kind) in &[
        (24usize, 0i64, 24i64, 0u8), // < 32B region, hits '"' at 20
        (24, 0, 19, 0),              // < 32B region, no match
        (64, 0, 25, 0),              // 64B region, n_cap = 25 < 32! hits '"' at 20
        (64, 21, 45, 0),             // 64B region, n_cap = 24 < 32, no match
        (64, 21, 64, 0),             // 64B region, n_cap = 43 >= 32 (AVX2!), hits '\\' at 50
        (64, 51, 70, 0),             // OOB trap 71!
        (64, 21, 60, 1),             // LoopBound 20 -> trap 70!
        (64, 0, 60, 1),              // hits '"' at 20 -> matches before lb 20 back-edge
        (64, 0, 60, 2),              // live f64 preservation across BulkScan
        (64, 21, 64, 2),             // live f64 preservation on >= 32B AVX2 scan
    ] {
        let sym = match kind {
            0 => "bscan4",
            1 => "bscan4_lb20",
            _ => "bscan4_f64",
        };
        let slice = scan_data.get(..len).unwrap_or(&scan_data);
        let mut args = vec![
            Tier0ExportArg::BufRo(slice),
            Tier0ExportArg::I64(off),
            Tier0ExportArg::I64(lim),
        ];
        if kind == 2 {
            args.push(Tier0ExportArg::F64(40.5));
        }
        let res = execute_tier0_export_call(&prog, sym, &mut args)
            .map_err(|e| format!("tier0 {sym}: {e}"))?;
        let _ = writeln!(
            expected,
            "sc:{kind}:{len}:{off}:{lim}:st={}:ret={}",
            res.status, res.bits
        );
        let _ = writeln!(c_cases, "  run_sc({kind}, {len}, {off}, {lim});");
    }

    let c_host = format!(
        r#"
typedef rul_abi_result_t (*fn_c_t)(const rul_slice_t*, rul_slice_mut_t*, int64_t, int64_t, int64_t);
static uint8_t SRC[64];
static const uint8_t SCAN[64] = {{'0','1','2','3','4','5','6','7','8','9','a','b','c','d','e','f','g','h','i','j','\"','k','l','m','n','o','p','q','r','s','t','u','v','w','x','y','z','0','1','2','3','4','5','6','7','8','9','A','B','C','\\','D','E','F','G','H','I','J','K','L','M','N','O','P'}};
static void run_c0(int64_t n, size_t sl, size_t dl, int64_t so, int64_t doff, fn_c_t f) {{
  uint8_t dst[64]; memset(dst, 0xEE, 64);
  rul_slice_t ds = {{ SRC, sl }}; rul_slice_mut_t dd = {{ dst, dl }};
  rul_abi_result_t r = f(&ds, &dd, so, doff, n);
  printf("c0:%lld:st=%d:ret=%llu:dst=", (long long)n, r.status, (unsigned long long)r.bits);
  print_hex(dst, dl); printf("\n");
}}
static void run_ct(size_t sl, size_t dl, int64_t n, int bnd, fn_c_t f) {{
  uint8_t dst[64]; memset(dst, 0xEE, 64);
  rul_slice_t ds = {{ SRC, sl }}; rul_slice_mut_t dd = {{ dst, dl }};
  rul_abi_result_t r = f(&ds, &dd, 0, 0, n);
  printf("ct:%zu:%zu:%lld:%d:st=%d:ret=%llu:dst=", sl, dl, (long long)n, bnd, r.status, (unsigned long long)r.bits);
  print_hex(dst, dl); printf("\n");
}}
static void run_cs(int64_t so, int64_t doff, int64_t n) {{
  uint8_t buf[64]; memcpy(buf, SRC, 64);
  rul_slice_mut_t db = {{ buf, 64 }};
  rul_abi_result_t r = rul_bcopy_same(&db, so, doff, n);
  printf("cs:%lld:%lld:%lld:st=%d:ret=%llu:dst=", (long long)so, (long long)doff, (long long)n, r.status, (unsigned long long)r.bits);
  print_hex(buf, 64); printf("\n");
}}
static void run_sc(int kind, size_t len, int64_t off, int64_t lim) {{
  rul_slice_t ds = {{ SCAN, len }};
  rul_abi_result_t r;
  if (kind == 0) r = bscan4(&ds, off, lim);
  else if (kind == 1) r = bscan4_lb20(&ds, off, lim);
  else r = bscan4_f64(&ds, off, lim, 40.5);
  printf("sc:%d:%zu:%lld:%lld:st=%d:ret=%llu\n", kind, len, (long long)off, (long long)lim, r.status, (unsigned long long)r.bits);
}}
int main(void) {{
  for (size_t i = 0; i < 64; i++) SRC[i] = (uint8_t)('a' + (i % 26));
{c_cases}
  return 0;
}}
"#
    );

    // Verify BOTH Baseline (SSE2) AND x86-64-v3 (AVX2) match Tier 0 bit-exact!
    for (tag, cpu) in [
        ("bulk_base", TargetCpu::Baseline),
        ("bulk_avx2", TargetCpu::X86_64V3),
    ] {
        let actual = compile_and_run_rlfx_host(
            &prog,
            AotCompileOptions::with_target_cpu(AotTarget::X86_64Linux, cpu),
            &c_host,
            tag,
        )?;
        assert_eq!(actual, expected, "{tag}: BulkCopy/BulkScan Tier 0 != AOT");
    }
    Ok(())
}

#[test]
fn test_swar_respects_basic_block_and_store_barriers() -> Result<(), String> {
    // 1. Intervening store between loads -> Pattern 2a MUST NOT fuse (would read stale/wrong byte).
    // 2. Intervening LocalSet on base local -> Pattern 1 MUST NOT fuse.
    // 3. Intervening If block -> Pattern 1 MUST NOT fuse.
    let rul = r#"
cap 0x0
proof auto rule=region_decl target=0 lo=0 hi=64 witness=u8:plain
proof auto rule=func_sig target=0 lo=0 hi=0 witness=i64
proof auto rule=func_sig target=1 lo=0 hi=0 witness=i64
func_region_effect func=0 slot=0 pre=owned post=owned

Func 0
local %off = 0
%off = 0
# Intervening LocalSet on %off between stores: writes bytes 0,1,12,13 (NOT contiguous 0..3!).
$c1 = Cast u8x1 1
$c2 = Cast u8x1 2
$c3 = Cast u8x1 3
$c4 = Cast u8x1 4
RegionStore u8x1 0 %off $c1
$p1 = Add %off 1
RegionStore u8x1 0 $p1 $c2
%off = 10
$p2 = Add %off 2
RegionStore u8x1 0 $p2 $c3
$p3 = Add %off 3
RegionStore u8x1 0 $p3 $c4

# Intervening store between loads: load[0] sees 1, then overwrite [0]=9, then load[1..3].
$u0 = RegionLoad u8x1 0 0
$i0 = Cast $u0
$m0 = CmpEq $i0 1
$c9 = Cast u8x1 9
RegionStore u8x1 0 0 $c9
$u1 = RegionLoad u8x1 0 1
$i1 = Cast $u1
$m1 = CmpEq $i1 2
$u2 = RegionLoad u8x1 0 2
$i2 = Cast $u2
$m2 = CmpEq $i2 0
$u3 = RegionLoad u8x1 0 3
$i3 = Cast $u3
$m3 = CmpEq $i3 0
$a01 = MaskAnd $m0 $m1
$a23 = MaskAnd $m2 $m3
$ok = MaskAnd $a01 $a23
$okr = Cast $ok

$chk0 = RegionLoad u8x1 0 0
$chk0i = Cast $chk0
$chk12 = RegionLoad u8x1 0 12
$chk12i = Cast $chk12
$t0 = Mul $okr 100
$t1 = Add $t0 $chk0i
$t2 = Mul $t1 10
$t3 = Add $t2 $chk12i
Return $t3
End 0

$entry = Func 1
RegionNew u8x1 0 32
$r = Call 0()
Return $r
End 0
output $entry
"#;
    let prog = assemble_rul(rul).map_err(|e| format!("assemble barriers: {e}"))?;
    verify_program(&prog).map_err(|e| format!("verify barriers: {e}"))?;
    let stats = analyze_program_swar_stats(&prog).map_err(|e| e.to_string())?;
    assert_eq!(
        stats.total(),
        0,
        "barriers/LocalSet/intervening store must prevent SWAR fusion, got {stats:?}"
    );
    if !cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        return Ok(());
    }
    let expected = tier0_scalar_i64(&prog)?;
    let actual = run_host_scalar(&prog, "swar_barriers_run")?;
    assert_eq!(actual, expected, "Barrier negative test Tier 0 != AOT");
    Ok(())
}

/// Pattern that runs on the `width` bytes at `%off` in every round of a loop.
#[derive(Clone, Copy, Debug)]
enum LoopPattern {
    ConstStore,
    LiteralMatch,
    LeWordLoad,
    /// Byte copy whose source address is under test.
    CopyFrom,
    /// Byte copy whose destination address is under test.
    CopyTo,
}

/// Builds a loop that runs `pattern` at `%off`, `rounds` times. With `advance`, every round ends by
/// adding `width` to `%off`; without it, nothing in the loop writes `%off`.
///
/// Byte `j` uses the address `Add %off j`, computed inside the loop. `hoisted` replaces the address
/// of byte 0 by an expression evaluated once, before the loop. The region under test holds two
/// advancing rounds, so a third one is out of bounds. Region 0 starts as `1, 2, 3, ..` and region 1
/// as zeros; the result folds every match or word, then the final bytes of region 1.
fn build_loop_pattern(
    pattern: LoopPattern,
    hoisted: Option<&str>,
    advance: bool,
    width: usize,
    rounds: usize,
) -> Result<RulProgram, String> {
    let (len0, len1) = match pattern {
        LoopPattern::ConstStore | LoopPattern::CopyTo => (3 * width, 2 * width),
        _ => (2 * width, 3 * width),
    };
    let mut rul = format!(
        "cap 0x8\n\
         proof auto rule=region_decl target=0 lo=0 hi=64 witness=u8:plain\n\
         proof auto rule=region_decl target=1 lo=0 hi=64 witness=u8:plain\n\
         proof auto rule=func_sig target=0 lo=0 hi=0 witness=i64\n\
         $entry = Func 0\n\
         local %off = 0\nlocal %h = 1\nlocal %i = 2\n\
         RegionNew u8x1 0 {len0}\nRegionNew u8x1 1 {len1}\n\
         %off = 0\n%h = 0\n%i = 0\n\
         Loop\n\
         $n = Add %i 1\n$v = Cast u8x1 $n\nRegionStore u8x1 0 %i $v\n%i = $n\n\
         $more = CmpLt $n {len0}\nBrIf $more 0\n\
         End\n\
         %i = 0\n"
    );
    let _ = match hoisted {
        Some(address) => writeln!(rul, "$a0 = {address}\nLoop"),
        None => writeln!(rul, "Loop\n$a0 = Add %off 0"),
    };
    for j in 0..width {
        if j > 0 {
            let _ = writeln!(rul, "$a{j} = Add %off {j}");
        }
        // Matches and words: `$t{j}` combines the bytes `0..=j`.
        let prev = j.saturating_sub(1);
        let _ = match pattern {
            LoopPattern::ConstStore => writeln!(
                rul,
                "$b{j} = Cast u8x1 {}\nRegionStore u8x1 1 $a{j} $b{j}",
                101 + j
            ),
            LoopPattern::CopyFrom => writeln!(
                rul,
                "$q{j} = Add %off {j}\n$b{j} = RegionLoad u8x1 0 $a{j}\nRegionStore u8x1 1 $q{j} $b{j}"
            ),
            LoopPattern::CopyTo => writeln!(
                rul,
                "$q{j} = Add %off {j}\n$b{j} = RegionLoad u8x1 0 $q{j}\nRegionStore u8x1 1 $a{j} $b{j}"
            ),
            LoopPattern::LiteralMatch if j == 0 => writeln!(
                rul,
                "$b0 = RegionLoad u8x1 0 $a0\n$c0 = Cast $b0\n$t0 = CmpEq $c0 1"
            ),
            LoopPattern::LiteralMatch => writeln!(
                rul,
                "$b{j} = RegionLoad u8x1 0 $a{j}\n$c{j} = Cast $b{j}\n$m{j} = CmpEq $c{j} {}\n\
                 $t{j} = MaskAnd $t{prev} $m{j}",
                j + 1
            ),
            LoopPattern::LeWordLoad if j == 0 => {
                writeln!(rul, "$b0 = RegionLoad u8x1 0 $a0\n$t0 = Cast $b0")
            }
            LoopPattern::LeWordLoad => writeln!(
                rul,
                "$b{j} = RegionLoad u8x1 0 $a{j}\n$c{j} = Cast $b{j}\n$m{j} = Shl $c{j} {}\n\
                 $t{j} = BitOr $t{prev} $m{j}",
                8 * j
            ),
        };
    }
    let last = width - 1;
    let _ = match pattern {
        LoopPattern::LiteralMatch => writeln!(
            rul,
            "$w = Cast $t{last}\n$x = Mul %h 31\n$y = Add $x $w\n%h = $y"
        ),
        LoopPattern::LeWordLoad => {
            writeln!(rul, "$x = Mul %h 31\n$y = Add $x $t{last}\n%h = $y")
        }
        _ => Ok(()),
    };
    if advance {
        let _ = writeln!(rul, "$on = Add %off {width}\n%off = $on");
    }
    let _ = write!(
        rul,
        "$in = Add %i 1\n%i = $in\n$go = CmpLt $in {rounds}\nBrIf $go 0\n\
         End\n\
         %i = 0\n\
         Loop\n\
         $rb = RegionLoad u8x1 1 %i\n$rc = Cast $rb\n$rx = Mul %h 31\n$ry = Add $rx $rc\n%h = $ry\n\
         $rn = Add %i 1\n%i = $rn\n$rm = CmpLt $rn {len1}\nBrIf $rm 0\n\
         End\n\
         Return %h\n\
         End 0\n\
         output $entry\n"
    );
    let prog = assemble_rul(&rul).map_err(|e| format!("assemble {pattern:?}: {e}"))?;
    verify_program(&prog).map_err(|e| format!("verify {pattern:?}: {e}"))?;
    Ok(prog)
}

#[test]
fn test_swar_address_from_before_the_loop() -> Result<(), String> {
    // An address computed before the loop keeps the first value of `%off`. When the loop advances
    // `%off`, that address is no longer next to the ones computed inside from round two on. The
    // write comes after the pattern in program order and reaches it only through the loop back-edge.
    // When the loop leaves `%off` alone, all addresses stay adjacent and must still fuse.
    let patterns = [
        LoopPattern::ConstStore,
        LoopPattern::LiteralMatch,
        LoopPattern::LeWordLoad,
        LoopPattern::CopyFrom,
        LoopPattern::CopyTo,
    ];
    let bases = [
        ("in_loop", None),
        ("add_before", Some("Add %off 0")),
        ("local_get_before", Some("LocalGet %off")),
    ];
    for pattern in patterns {
        for width in [4, 8] {
            for (name, hoisted) in bases {
                for advance in [true, false] {
                    let tag = format!("swar_loop_{pattern:?}_w{width}_{name}_{advance}");
                    let prog = build_loop_pattern(pattern, hoisted, advance, width, 2)?;
                    let stats =
                        analyze_program_swar_stats(&prog).map_err(|e| format!("{tag}: {e}"))?;
                    let (w4, w8) = match pattern {
                        LoopPattern::ConstStore => (stats.const_store_4, stats.const_store_8),
                        LoopPattern::LiteralMatch => (stats.literal_match_4, stats.literal_match_8),
                        LoopPattern::LeWordLoad => (stats.le_load_4, stats.le_load_8),
                        LoopPattern::CopyFrom | LoopPattern::CopyTo => (stats.copy_4, stats.copy_8),
                    };
                    assert_eq!(
                        if width == 8 { w8 } else { w4 },
                        usize::from(hoisted.is_none() || !advance),
                        "{tag}: only addresses that stay adjacent may fuse, got {stats:?}"
                    );
                    if !cfg!(all(target_os = "linux", target_arch = "x86_64")) {
                        continue;
                    }
                    let expected = tier0_scalar_i64(&prog)?;
                    let actual = run_host_scalar(&prog, &tag)?;
                    assert_eq!(actual, expected, "{tag}: Tier 0 != AOT");
                    if !advance {
                        continue;
                    }
                    let oob = build_loop_pattern(pattern, hoisted, advance, width, 3)?;
                    assert!(
                        execute_tier0_interpreter(&oob, &[]).is_err(),
                        "{tag}: Tier 0 must trap in round three"
                    );
                    assert_eq!(
                        run_host_exit_code(&oob, &tag)?,
                        Some(AOT_EXIT_GATHER_OOB),
                        "{tag}: native code must trap in round three"
                    );
                }
            }
        }
    }
    Ok(())
}

/// Builds a program returning `1` iff `region[0..width] == [%k, 2, 3, ..]`, where the region holds
/// `[byte, 2, 3, ..]` and `%k` is an `I64` local set to `k`.
fn build_i64_local_match(k: i64, byte: u8, width: usize) -> Result<RulProgram, String> {
    let mut rul = String::from(
        "cap 0x0\n\
         proof auto rule=region_decl target=0 lo=0 hi=64 witness=u8:plain\n\
         proof auto rule=func_sig target=0 lo=0 hi=0 witness=i64\n\
         $entry = Func 0\n\
         local %k = 0\n\
         RegionNew u8x1 0 32\n",
    );
    for i in 0..width {
        let b = if i == 0 { usize::from(byte) } else { i + 1 };
        let _ = writeln!(rul, "$b{i} = Cast u8x1 {b}\nRegionStore u8x1 0 {i} $b{i}");
    }
    let _ = writeln!(rul, "%k = {k}");
    let _ = writeln!(
        rul,
        "$u0 = RegionLoad u8x1 0 0\n$c0 = Cast $u0\n$a0 = CmpEq $c0 %k"
    );
    for i in 1..width {
        let (prev, b) = (i - 1, i + 1);
        let _ = writeln!(rul, "$u{i} = RegionLoad u8x1 0 {i}\n$c{i} = Cast $u{i}");
        let _ = writeln!(
            rul,
            "$m{i} = CmpEq $c{i} {b}\n$a{i} = MaskAnd $a{prev} $m{i}"
        );
    }
    let _ = writeln!(
        rul,
        "$r = Cast $a{}\nReturn $r\nEnd 0\noutput $entry",
        width - 1
    );
    let prog = assemble_rul(&rul).map_err(|e| format!("assemble i64 local match: {e}"))?;
    verify_program(&prog).map_err(|e| format!("verify i64 local match: {e}"))?;
    Ok(prog)
}

#[test]
fn test_swar_literal_match_i64_local_compares_all_64_bits() -> Result<(), String> {
    // A fused match compares bytes, so an I64 local may stand in for a literal byte only when its
    // value is exactly `0..=255`. Each out-of-range `k` shares its low 8 bits with `byte`, so
    // truncating it would fuse the match and return `1` where Tier 0 returns `0`.
    let cases: [(i64, u8); 9] = [
        (44, 44),
        (45, 44),
        (0, 0),
        (255, 255),
        (300, 44),
        (256, 0),
        (-1, 255),
        (-212, 44),
        (i64::MIN, 0),
    ];
    for width in [4, 8] {
        for (k, byte) in cases {
            let tag = format!("swar_i64_local_w{width}_k{k}");
            let prog = build_i64_local_match(k, byte, width)?;
            let stats = analyze_program_swar_stats(&prog).map_err(|e| format!("{tag}: {e}"))?;
            assert_eq!(
                stats.literal_match_4 + stats.literal_match_8,
                usize::from(u8::try_from(k).is_ok()),
                "{tag}: an I64 local fuses iff it holds 0..=255, got {stats:?}"
            );
            let expected = tier0_scalar_i64(&prog)?;
            assert_eq!(expected, i64::from(k == i64::from(byte)), "{tag}: Tier 0");
            if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
                let actual = run_host_scalar(&prog, &tag)?;
                assert_eq!(actual, expected, "{tag}: Tier 0 != AOT");
            }
        }
    }
    Ok(())
}

#[test]
fn test_swar_u8_locals_keep_cast_truncation() -> Result<(), String> {
    // `Cast u8x1` keeps the low 8 bits, so (unlike an I64 local) a U8 local set from a wide
    // constant is a literal byte and still fuses. `%b` is narrowed from an out-of-range I64 local.
    let rul = r"
cap 0x0
proof auto rule=region_decl target=0 lo=0 hi=64 witness=u8:plain
proof auto rule=func_sig target=0 lo=0 hi=0 witness=i64

$entry = Func 0
local %a = 0
local %k = 1
local %b = 2
RegionNew u8x1 0 32
%a = Cast u8x1 300
$s1 = Cast u8x1 -254
$s2 = Cast u8x1 3
$s3 = Cast u8x1 -1
RegionStore u8x1 0 0 %a
RegionStore u8x1 0 1 $s1
RegionStore u8x1 0 2 $s2
RegionStore u8x1 0 3 $s3
%k = 300
%b = Cast u8x1 %k
$u0 = RegionLoad u8x1 0 0
$m0 = CmpEq $u0 %b
$u1 = RegionLoad u8x1 0 1
$c1 = Cast $u1
$m1 = CmpEq $c1 2
$a1 = MaskAnd $m0 $m1
$u2 = RegionLoad u8x1 0 2
$c2 = Cast $u2
$m2 = CmpEq $c2 3
$a2 = MaskAnd $a1 $m2
$u3 = RegionLoad u8x1 0 3
$c3 = Cast $u3
$m3 = CmpEq $c3 255
$a3 = MaskAnd $a2 $m3
$r = Cast $a3
Return $r
End 0
output $entry
";
    let prog = assemble_rul(rul).map_err(|e| format!("assemble u8 locals: {e}"))?;
    verify_program(&prog).map_err(|e| format!("verify u8 locals: {e}"))?;
    let stats = analyze_program_swar_stats(&prog).map_err(|e| e.to_string())?;
    assert_eq!(stats.const_store_4, 1, "stats={stats:?}");
    let expected = tier0_scalar_i64(&prog)?;
    assert_eq!(expected, 1, "U8 locals must hold the truncated bytes");
    if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        let actual = run_host_scalar(&prog, "swar_u8_locals")?;
        assert_eq!(actual, expected, "U8 locals Tier 0 != AOT");
    }
    Ok(())
}

#[test]
fn test_swar_proven_region_index_in_bounds_zero_checks() -> Result<(), String> {
    // When all W accesses carry `proof=region_index_in_bounds`, SWAR emits ZERO bounds checks.
    let rul = r#"
cap 0x0
proof 1 rule=region_decl target=0 lo=16 hi=64 witness=u8:plain
proof 2 rule=region_index_in_bounds target=0 lo=0 hi=15 witness=0
proof auto rule=func_sig target=0 lo=0 hi=0 witness=i64
proof auto rule=func_sig target=1 lo=0 hi=0 witness=i64
func_region_effect func=0 slot=0 pre=owned post=owned

Func 0
$b0 = Cast u8x1 72
$b1 = Cast u8x1 84
$b2 = Cast u8x1 84
$b3 = Cast u8x1 80
$b4 = Cast u8x1 47
$b5 = Cast u8x1 49
$b6 = Cast u8x1 46
$b7 = Cast u8x1 49
RegionStore u8x1 proof=2 0 0 $b0
RegionStore u8x1 proof=2 0 1 $b1
RegionStore u8x1 proof=2 0 2 $b2
RegionStore u8x1 proof=2 0 3 $b3
RegionStore u8x1 proof=2 0 4 $b4
RegionStore u8x1 proof=2 0 5 $b5
RegionStore u8x1 proof=2 0 6 $b6
RegionStore u8x1 proof=2 0 7 $b7
$u0 = RegionLoad u8x1 proof=2 0 0
$i0 = Cast $u0
$u1 = RegionLoad u8x1 proof=2 0 1
$i1 = Cast $u1
$s1 = Shl $i1 8
$o1 = BitOr $i0 $s1
$u2 = RegionLoad u8x1 proof=2 0 2
$i2 = Cast $u2
$s2 = Shl $i2 16
$o2 = BitOr $o1 $s2
$u3 = RegionLoad u8x1 proof=2 0 3
$i3 = Cast $u3
$s3 = Shl $i3 24
$o3 = BitOr $o2 $s3
$u4 = RegionLoad u8x1 proof=2 0 4
$i4 = Cast $u4
$s4 = Shl $i4 32
$o4 = BitOr $o3 $s4
$u5 = RegionLoad u8x1 proof=2 0 5
$i5 = Cast $u5
$s5 = Shl $i5 40
$o5 = BitOr $o4 $s5
$u6 = RegionLoad u8x1 proof=2 0 6
$i6 = Cast $u6
$s6 = Shl $i6 48
$o6 = BitOr $o5 $s6
$u7 = RegionLoad u8x1 proof=2 0 7
$i7 = Cast $u7
$s7 = Shl $i7 56
$o7 = BitOr $o6 $s7
Return $o7
End 0

$entry = Func 1
RegionNew u8x1 0 16
$r = Call 0()
Return $r
End 0
output $entry
"#;
    let prog = assemble_rul(rul).map_err(|e| format!("assemble proven: {e}"))?;
    verify_program(&prog).map_err(|e| format!("verify proven: {e}"))?;
    let stats = analyze_program_swar_stats(&prog).map_err(|e| e.to_string())?;
    assert_eq!(stats.const_store_8, 1, "stats={stats:?}");
    assert_eq!(stats.le_load_8, 1, "stats={stats:?}");

    let (elf, _) = compile_to_elf64_bytes_for_target(&prog, AotTarget::X86_64Linux)
        .map_err(|e| e.to_string())?;
    if has_llvm_objdump() {
        let dis = disassemble_elf(&elf, "swar_proven_dis")?;
        // Zero `cmpq 0x8(%r15)` bounds checks on proven SWAR 8B store + 8B load!
        let bounds_cmps = dis
            .lines()
            .filter(|l| l.contains("cmpq") && l.contains("0x8(%r15)"))
            .count();
        assert_eq!(
            bounds_cmps, 0,
            "proven SWAR 8B store+load must emit 0 bounds checks, found {bounds_cmps}\n{dis}"
        );
    }

    if !cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        return Ok(());
    }
    let expected = tier0_scalar_i64(&prog)?;
    let actual = run_host_scalar(&prog, "swar_proven_run")?;
    assert_eq!(actual, expected, "Proven SWAR Tier 0 != AOT");
    Ok(())
}

#[test]
fn test_cast_u8_to_i64_elision_zero_redundant_movzbl_and_parity() -> Result<(), String> {
    // Exercises `RegionLoad u8x1 -> Cast i64x1`, `RegionLoad u8x1 -> Cast i64x1 -> LocalSet`,
    // `ConstDataLoad u8x1 -> Cast i64x1`, multi-use `u8 -> i64`, `I64 -> U8` truncation followed
    // by `U8 -> I64`, and wrapping `U8` arithmetic (`Add`/`Sub`/`Mul`/`Shl`) -> `Cast i64x1`.
    let rul = r#"
cap 0x0
data seg 0 "\x00\x01\x7f\x80\xfe\xff\x2a\x55"
proof auto rule=region_decl target=0 lo=0 hi=64 witness=u8:plain
proof auto rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof auto rule=func_sig target=1 lo=0 hi=0 witness=i64
func_region_effect func=0 slot=0 pre=owned post=owned

Func 0
local %i = 0
local %b = 1
local %c = 2
# 1) RegionLoad u8x1 -> Cast i64x1 -> LocalSet %b (direct-local lookthrough: 0 movzbl!)
$u0 = RegionLoad u8x1 0 %i
$i0 = Cast $u0
%b = $i0
# 2) ConstDataLoad u8x1 -> Cast i64x1 -> LocalSet %c
$u1 = ConstDataLoad u8x1 0 %i
$i1 = Cast $u1
%c = $i1
# 3) Multi-use RegionLoad u8x1 -> Cast i64x1 + U8 arithmetic (`Add`/`Mul`/`Shl` wrap mod 256)
$idx2 = Add %i 1
$u2 = RegionLoad u8x1 0 $idx2
$i2 = Cast $u2
$k200 = Cast u8x1 200
$u_add = Add u8x1 $u2 $k200
$i_add = Cast $u_add
$k3 = Cast u8x1 3
$u_mul = Mul u8x1 $u2 $k3
$i_mul = Cast $u_mul
$k2 = Cast u8x1 2
$u_shl = Shl u8x1 $u2 $k2
$i_shl = Cast $u_shl
# 4) Dirty high-bit I64 -> U8 truncation MUST still mask to 0..=255, then U8 -> I64 elides
$dirty = Add %b 65792
$trunc = Cast u8x1 $dirty
$i_trunc = Cast $trunc
$s0 = Add %b %c
$s1 = Add $s0 $i2
$s2 = Add $s1 $i_add
$s3 = Add $s2 $i_mul
$s4 = Add $s3 $i_shl
$s5 = Add $s4 $i_trunc
Return $s5
End 0

$entry = Func 1
RegionNew u8x1 0 16
$v0 = Cast u8x1 0
$v1 = Cast u8x1 1
$v2 = Cast u8x1 127
$v3 = Cast u8x1 128
$v4 = Cast u8x1 254
$v5 = Cast u8x1 255
$v6 = Cast u8x1 42
$v7 = Cast u8x1 85
RegionStore u8x1 0 0 $v0
RegionStore u8x1 0 1 $v1
RegionStore u8x1 0 2 $v2
RegionStore u8x1 0 3 $v3
RegionStore u8x1 0 4 $v4
RegionStore u8x1 0 5 $v5
RegionStore u8x1 0 6 $v6
RegionStore u8x1 0 7 $v7
$r0 = Call 0(0)
$r1 = Call 0(1)
$r2 = Call 0(2)
$r3 = Call 0(3)
$r4 = Call 0(4)
$r5 = Call 0(5)
$r6 = Call 0(6)
$t0 = Add $r0 $r1
$t1 = Add $t0 $r2
$t2 = Add $t1 $r3
$t3 = Add $t2 $r4
$t4 = Add $t3 $r5
$t5 = Add $t4 $r6
Return $t5
End 0
output $entry
"#;
    let prog = assemble_rul(rul).map_err(|e| format!("assemble cast elision: {e}"))?;
    verify_program(&prog).map_err(|e| format!("verify cast elision: {e}"))?;

    let (elf, _) = compile_to_elf64_bytes_for_target(&prog, AotTarget::X86_64Linux)
        .map_err(|e| e.to_string())?;
    if has_llvm_objdump() {
        let dis = disassemble_elf(&elf, "cast_u8_elision_dis")?;
        // Count `movzbl %reg, %reg` where source and destination are the same register.
        let mut same_reg_movzbl = Vec::new();
        for line in dis.lines() {
            if !line.contains("movzbl") || line.contains("(%") {
                continue;
            }
            if let Some(ops) = line.split("movzbl").nth(1) {
                let parts: Vec<&str> = ops.split(',').map(str::trim).collect();
                if let [lhs, rhs] = parts.as_slice() {
                    let norm = |r: &str| -> String {
                        let r = r.trim_start_matches('%');
                        match r {
                            "al" | "eax" | "rax" => "a".to_owned(),
                            "bl" | "ebx" | "rbx" => "b".to_owned(),
                            "cl" | "ecx" | "rcx" => "c".to_owned(),
                            "dl" | "edx" | "rdx" => "d".to_owned(),
                            "sil" | "esi" | "rsi" => "si".to_owned(),
                            "dil" | "edi" | "rdi" => "di".to_owned(),
                            "bpl" | "ebp" | "rbp" => "bp".to_owned(),
                            "spl" | "esp" | "rsp" => "sp".to_owned(),
                            _ => r.trim_end_matches(['b', 'd', 'w']).to_owned(),
                        }
                    };
                    if norm(lhs) == norm(rhs) {
                        same_reg_movzbl.push(line.trim().to_owned());
                    }
                }
            }
        }
        // Only the 1 intentional `I64 -> U8` truncation (`Cast u8x1 $dirty`) may emit a
        // same-reg `movzbl`; every `U8 -> I64` cast (RegionLoad/ConstDataLoad/Add/Mul/Shl/Cast)
        // must emit ZERO redundant `movzbl`.
        assert!(
            same_reg_movzbl.len() <= 1,
            "expected <= 1 same-reg movzbl (only I64->U8 truncation), found {}:\n{:#?}\n{dis}",
            same_reg_movzbl.len(),
            same_reg_movzbl
        );
    }

    if !cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        return Ok(());
    }
    let expected = tier0_scalar_i64(&prog)?;
    let actual = run_host_scalar(&prog, "cast_u8_elision_run")?;
    assert_eq!(actual, expected, "Cast u8->i64 elision Tier 0 != AOT");
    Ok(())
}

#[test]
fn test_bulk_scan_short_1_to_15_masked_sse2_and_trap_parity() -> Result<(), String> {
    // Tests the SSE2 masked 1..=15 byte BulkScan short path (`src_len - pos >= 16`) as well as
    // scalar fallback when `src_len - pos < 16` or `src_len < 16`, `LoopBound` (`1`, `5`, `7`),
    // OOB trap `71`, and a trailing hardware `PROT_NONE` guard page on Linux x86_64.
    let rul = r#"
cap DIVERGE
c_export 0 func=0 sym="scan1_short" params=buf_ro(0),i64,i64 ret=i64
c_export 1 func=1 sym="scan1_lb1" params=buf_ro(0),i64,i64 ret=i64
c_export 2 func=2 sym="scan1_lb7" params=buf_ro(0),i64,i64 ret=i64
c_export 3 func=3 sym="scan4_short" params=buf_ro(0),i64,i64 ret=i64
c_export 4 func=4 sym="scan4_lb5" params=buf_ro(0),i64,i64 ret=i64

proof 1 rule=region_decl target=0 lo=0 hi=4096 witness=u8:plain
proof 2 rule=loop_bound target=0 lo=0 hi=1 witness=0
proof 3 rule=loop_bound target=0 lo=0 hi=7 witness=0
proof 4 rule=loop_bound target=0 lo=0 hi=5 witness=0
proof auto rule=func_sig target=0 lo=2 hi=i64,i64 witness=i64
proof auto rule=func_sig target=1 lo=2 hi=i64,i64 witness=i64
proof auto rule=func_sig target=2 lo=2 hi=i64,i64 witness=i64
proof auto rule=func_sig target=3 lo=2 hi=i64,i64 witness=i64
proof auto rule=func_sig target=4 lo=2 hi=i64,i64 witness=i64
func_region_effect func=0 slot=0 pre=leased post=leased
func_region_effect func=1 slot=0 pre=leased post=leased
func_region_effect func=2 slot=0 pre=leased post=leased
func_region_effect func=3 slot=0 pre=leased post=leased
func_region_effect func=4 slot=0 pre=leased post=leased

Func 0
local %off = 0
local %lim = 1
local %i = 2
%i = %off
Block
  Loop
    $c = CmpLt %i %lim
    $m = MaskNot $c
    BrIf $m 1
    $u = RegionLoad u8x1 0 %i
    $b = Cast $u
    $hit = CmpEq $b 58
    If $hit
      Br 2
    End
    %i = Add %i 1
    Br 0
  End
End
Return %i
End 0

Func 1
local %off = 0
local %lim = 1
local %i = 2
%i = %off
Block
  Loop proof=2
    $c = CmpLt %i %lim
    $m = MaskNot $c
    BrIf $m 1
    $u = RegionLoad u8x1 0 %i
    $b = Cast $u
    $hit = CmpEq $b 58
    If $hit
      Br 2
    End
    %i = Add %i 1
    Br 0
  End
End
Return %i
End 0

Func 2
local %off = 0
local %lim = 1
local %i = 2
%i = %off
Block
  Loop proof=3
    $c = CmpLt %i %lim
    $m = MaskNot $c
    BrIf $m 1
    $u = RegionLoad u8x1 0 %i
    $b = Cast $u
    $hit = CmpEq $b 58
    If $hit
      Br 2
    End
    %i = Add %i 1
    Br 0
  End
End
Return %i
End 0

Func 3
local %off = 0
local %lim = 1
local %i = 2
%i = %off
Block
  Loop
    $c = CmpLt %i %lim
    $m = MaskNot $c
    BrIf $m 1
    $u = RegionLoad u8x1 0 %i
    $b = Cast $u
    $t0 = CmpLt $b 32
    $t1 = CmpEq $b 34
    $t2 = CmpEq $b 92
    $t3 = CmpGt $b 126
    $o01 = MaskOr $t0 $t1
    $o23 = MaskOr $t2 $t3
    $hit = MaskOr $o01 $o23
    If $hit
      Br 2
    End
    %i = Add %i 1
    Br 0
  End
End
Return %i
End 0

Func 4
local %off = 0
local %lim = 1
local %i = 2
%i = %off
Block
  Loop proof=4
    $c = CmpLt %i %lim
    $m = MaskNot $c
    BrIf $m 1
    $u = RegionLoad u8x1 0 %i
    $b = Cast $u
    $t0 = CmpLt $b 32
    $t1 = CmpEq $b 34
    $t2 = CmpEq $b 92
    $t3 = CmpGt $b 126
    $o01 = MaskOr $t0 $t1
    $o23 = MaskOr $t2 $t3
    $hit = MaskOr $o01 $o23
    If $hit
      Br 2
    End
    %i = Add %i 1
    Br 0
  End
End
Return %i
End 0
"#;
    let prog = assemble_rul(rul).map_err(|e| format!("assemble short bulk scan: {e}"))?;
    verify_shared_library(&prog).map_err(|e| format!("verify short bulk scan: {e}"))?;

    if has_llvm_objdump() {
        let (so_base, _) = compile_shared_lib_elf64_bytes_with_options(
            &prog,
            AotCompileOptions::with_target_cpu(AotTarget::X86_64Linux, TargetCpu::Baseline),
        )
        .map_err(|e| e.to_string())?;
        let path = tmp_path("short_scan_so", ".so");
        fs::write(&path, &so_base).map_err(|e| format!("write short_scan_so: {e}"))?;
        let out = Command::new("llvm-objdump")
            .args(["-d", "--no-show-raw-insn"])
            .arg(&path)
            .output()
            .map_err(|e| format!("llvm-objdump short_scan_so: {e}"))?;
        let _ = fs::remove_file(&path);
        if !out.status.success() {
            return Err(format!(
                "llvm-objdump short_scan_so failed: {}",
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        let dis = String::from_utf8_lossy(&out.stdout);
        assert!(
            dis.contains("shll\t%cl, %eax") && dis.contains("andl\t%eax, %r11d"),
            "expected SSE2 masked 1..=15B (1 << n_cap) - 1 mask in BulkScan stub\n{dis}"
        );
        assert!(
            !dis.contains("<unknown>") && !dis.contains("(bad)"),
            "invalid disassembly in BulkScan short-path .so\n{dis}"
        );
    }

    if !cfg!(all(target_os = "linux", target_arch = "x86_64")) || !has_cc() {
        return Ok(());
    }

    let mut expected = String::new();
    let mut c_cases = String::new();

    // 1) Exhaustive `n = 1..=15` in the middle of a 64B buffer (`off = 10`, `src_len - off = 54 >= 16`):
    //    test hit at every offset `0..n`, decoy hit right at `off + n` (MUST be masked out!), and no hit.
    for n in 1usize..=15 {
        let mut hit_positions: Vec<Option<usize>> = (0..n).map(Some).collect();
        hit_positions.push(Some(n)); // decoy byte right after slice!
        hit_positions.push(None); // no hit anywhere
        for &rel_hit in &hit_positions {
            let mut buf = vec![b'A'; 64];
            if let Some(h) = rel_hit {
                if let Some(slot) = buf.get_mut(10 + h) {
                    *slot = b':';
                }
            }
            let off = 10i64;
            let lim = 10i64 + i64::try_from(n).unwrap_or(0);
            for (fid, sym) in [(0u8, "scan1_short"), (2u8, "scan1_lb7")] {
                let mut args = vec![
                    Tier0ExportArg::BufRo(&buf),
                    Tier0ExportArg::I64(off),
                    Tier0ExportArg::I64(lim),
                ];
                let res = execute_tier0_export_call(&prog, sym, &mut args)
                    .map_err(|e| format!("tier0 {sym} n={n} h={rel_hit:?}: {e}"))?;
                drop(args);
                let h_i = rel_hit.map_or(-1i64, |v| i64::try_from(v).unwrap_or(-1));
                let _ = writeln!(
                    expected,
                    "m:{fid}:{n}:{h_i}:st={}:ret={}",
                    res.status, res.bits
                );
                let _ = writeln!(c_cases, "  run_mid({fid}, {n}, {h_i}, {sym});");
            }
        }
    }

    // 2) 4-test scan (`scan4_short`, `scan4_lb5`) across `n = 1..=15` with decoy byte at `off + n`.
    for n in 1usize..=15 {
        for &(rel_hit, needle) in &[
            (0i64, b'"'),
            (i64::try_from(n / 2).unwrap_or(0), b'\\'),
            (i64::try_from(n - 1).unwrap_or(0), 0x0Au8),
            (i64::try_from(n).unwrap_or(0), 0x7Fu8), // decoy right past n!
            (-1i64, b'A'),
        ] {
            let mut buf = vec![b'a'; 64];
            if rel_hit >= 0 {
                if let Some(slot) = buf.get_mut(10 + usize::try_from(rel_hit).unwrap_or(0)) {
                    *slot = needle;
                }
            }
            let off = 10i64;
            let lim = 10i64 + i64::try_from(n).unwrap_or(0);
            for (fid, sym) in [(3u8, "scan4_short"), (4u8, "scan4_lb5")] {
                let mut args = vec![
                    Tier0ExportArg::BufRo(&buf),
                    Tier0ExportArg::I64(off),
                    Tier0ExportArg::I64(lim),
                ];
                let res = execute_tier0_export_call(&prog, sym, &mut args)
                    .map_err(|e| format!("tier0 {sym} n={n}: {e}"))?;
                drop(args);
                let _ = writeln!(
                    expected,
                    "s4:{fid}:{n}:{rel_hit}:{needle}:st={}:ret={}",
                    res.status, res.bits
                );
                let _ = writeln!(c_cases, "  run_s4({fid}, {n}, {rel_hit}, {needle}, {sym});");
            }
        }
    }

    // 3) Tail boundary (`src_len - 16..=src_len`, placed right against a trailing `PROT_NONE` page!),
    //    short regions (`len < 16`), OOB trap `71`, and `LoopBound = 1` trap `70`.
    let tail_cases: &[(usize, i64, i64, i64, u8)] = &[
        // (len, off, lim, colon_pos (-1 = none), func_id: 0=scan1_short, 1=scan1_lb1, 2=scan1_lb7)
        (64, 48, 63, 62, 0), // bytes_left = 16, n_cap = 15 (masked SSE2 right against PROT_NONE!)
        (64, 48, 63, 63, 0), // bytes_left = 16, n_cap = 15, decoy ':' at 63 (masked out!)
        (64, 48, 63, -1, 0), // bytes_left = 16, n_cap = 15, no hit -> lim = 63
        (64, 49, 64, 63, 0), // bytes_left = 15 < 16 -> scalar fallback, hit at 63
        (64, 49, 64, -1, 0), // bytes_left = 15 < 16 -> scalar fallback, no hit
        (64, 49, 68, -1, 0), // bytes_left = 15 < 16 -> OOB trap 71!
        (64, 58, 64, 60, 0), // bytes_left = 6 < 16 -> scalar fallback, hit at 60
        (64, 63, 65, -1, 0), // bytes_left = 1 < 16 -> OOB trap 71!
        (64, 64, 65, -1, 0), // start == src_len -> OOB trap 71!
        (64, -1, 5, -1, 0),  // negative start -> OOB trap 71!
        (64, 10, 10, 10, 0), // trips == 0 -> returns 10
        (64, 10, 8, 10, 0),  // trips < 0 -> returns 10
        (15, 0, 15, 14, 0),  // src_len = 15 < 16 -> scalar fallback, hit
        (15, 0, 16, -1, 0),  // src_len = 15 < 16 -> OOB trap 71!
        (7, 0, 7, 3, 0),     // src_len = 7 < 16 -> scalar fallback
        (0, 0, 1, -1, 0),    // src_len = 0 -> OOB trap 71!
        (64, 10, 20, -1, 1), // LoopBound = 1 -> trap 70!
        (64, 10, 20, 10, 1), // LoopBound = 1, match at iter 0 (before back-edge!)
        (64, 10, 20, 11, 1), // LoopBound = 1, match at iter 1 (exact bound check!)
        (64, 10, 11, -1, 1), // LoopBound = 1, trips = 1 (n_cap == trips == 1!)
        (64, 10, 10, -1, 1), // LoopBound = 1, trips = 0 (exits before body!)
        (64, 55, 70, -1, 2), // OOB at 64 vs LoopBound 7 (at 55+7=62) -> trap 70 beats 71!
        (64, 60, 70, -1, 2), // OOB at 64 beats LoopBound 7 (at 60+7=67) -> trap 71 beats 70!
    ];
    for &(len, off, lim, colon_pos, fid) in tail_cases {
        let mut buf = vec![b'B'; len];
        if colon_pos >= 0 {
            if let Some(slot) = buf.get_mut(usize::try_from(colon_pos).unwrap_or(usize::MAX)) {
                *slot = b':';
            }
        }
        let sym = match fid {
            0 => "scan1_short",
            1 => "scan1_lb1",
            _ => "scan1_lb7",
        };
        let mut args = vec![
            Tier0ExportArg::BufRo(&buf),
            Tier0ExportArg::I64(off),
            Tier0ExportArg::I64(lim),
        ];
        let res = execute_tier0_export_call(&prog, sym, &mut args)
            .map_err(|e| format!("tier0 tail {sym}: {e}"))?;
        drop(args);
        let _ = writeln!(
            expected,
            "t:{fid}:{len}:{off}:{lim}:{colon_pos}:st={}:ret={}",
            res.status, res.bits
        );
        let _ = writeln!(
            c_cases,
            "  run_tail({fid}, {len}, (int64_t){off}LL, (int64_t){lim}LL, (int64_t){colon_pos}LL, {sym});"
        );
    }

    let c_body = format!(
        r#"
#include <sys/mman.h>
#include <unistd.h>

typedef rul_abi_result_t (*scan_fn)(const rul_slice_t*, int64_t, int64_t);

static uint8_t *guard_page_end = NULL;

static void init_guard_arena(void) {{
  long pg = sysconf(_SC_PAGESIZE);
  uint8_t *arena = (uint8_t *)mmap(NULL, (size_t)(3 * pg), PROT_READ | PROT_WRITE,
                                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (arena == MAP_FAILED) _exit(91);
  if (mprotect(arena, (size_t)pg, PROT_NONE) != 0) _exit(92);
  if (mprotect(arena + 2 * pg, (size_t)pg, PROT_NONE) != 0) _exit(93);
  guard_page_end = arena + 2 * pg;
}}

static void run_mid(int fid, size_t n, int64_t h, scan_fn fn) {{
  uint8_t buf[64];
  memset(buf, 'A', 64);
  if (h >= 0 && (size_t)(10 + h) < 64) buf[10 + h] = ':';
  rul_slice_t s = {{ buf, 64 }};
  rul_abi_result_t r = fn(&s, 10, (int64_t)(10 + n));
  printf("m:%d:%zu:%lld:st=%d:ret=%llu\n", fid, n, (long long)h,
         r.status, (unsigned long long)r.bits);
}}

static void run_s4(int fid, size_t n, int64_t h, unsigned needle, scan_fn fn) {{
  uint8_t buf[64];
  memset(buf, 'a', 64);
  if (h >= 0 && (size_t)(10 + h) < 64) buf[10 + h] = (uint8_t)needle;
  rul_slice_t s = {{ buf, 64 }};
  rul_abi_result_t r = fn(&s, 10, (int64_t)(10 + n));
  printf("s4:%d:%zu:%lld:%u:st=%d:ret=%llu\n", fid, n, (long long)h, needle,
         r.status, (unsigned long long)r.bits);
}}

static void run_tail(int fid, size_t len, int64_t off, int64_t lim, int64_t cpos, scan_fn fn) {{
  uint8_t *buf = guard_page_end - len;
  if (len > 0) memset(buf, 'B', len);
  if (cpos >= 0 && (size_t)cpos < len) buf[cpos] = ':';
  rul_slice_t s = {{ buf, len }};
  rul_abi_result_t r = fn(&s, off, lim);
  printf("t:%d:%zu:%lld:%lld:%lld:st=%d:ret=%llu\n", fid, len, (long long)off,
         (long long)lim, (long long)cpos, r.status, (unsigned long long)r.bits);
}}

int main(void) {{
  init_guard_arena();
{c_cases}
  return 0;
}}
"#
    );

    let mut cpus: Vec<(&str, TargetCpu)> = vec![("bulk_short_base", TargetCpu::Baseline)];
    if host_has_avx2() {
        cpus.push(("bulk_short_avx2", TargetCpu::X86_64V3));
    }
    for (tag, cpu) in cpus {
        let actual = compile_and_run_rlfx_host(
            &prog,
            AotCompileOptions::with_target_cpu(AotTarget::X86_64Linux, cpu),
            &c_body,
            tag,
        )?;
        assert_eq!(
            actual, expected,
            "BulkScan 1..=15B masked SSE2 Tier 0 != AOT ({tag})"
        );
    }
    Ok(())
}

#[test]
fn test_bulk_scan_avx2_first16_sse2_probe_no_vzeroupper_and_full_256_parity() -> Result<(), String>
{
    // Verifies R2 BulkScan SSE2-first 16B probe:
    // 1. Disassembly on x86-64-v3 (AVX2) confirms the first-16B probe executes pure SSE2
    //    (`movdqu (%rsi), %xmm0` -> `pmovmskb` -> `bsfl` -> `leaq (%rdi,%r11), %rax` -> `retq`)
    //    STRICTLY BEFORE any `vpbroadcastb`/`vmovdqu %ymm`/`vzeroupper`, and only enters AVX2
    //    when `n_cap >= 48` (`cmpq $0x30, %rdx`) after the first 16 bytes miss.
    // 2. Exhaustive `Tier 0 == Native AOT` parity across lengths `0..=256`, every match position
    //    `0..=255` (first-16B hit, 16..47 hit, 48..255 AVX2 hit & tail32 hit, no-match), plus
    //    `LoopBound` trap `70`, OOB trap `71`, and trailing `PROT_NONE` guard page.
    let rul = r#"
cap DIVERGE
c_export 0 func=0 sym="scan1_256" params=buf_ro(0),i64,i64 ret=i64
c_export 1 func=1 sym="scan4_256" params=buf_ro(0),i64,i64 ret=i64
c_export 2 func=2 sym="scan1_lb48" params=buf_ro(0),i64,i64 ret=i64
c_export 3 func=3 sym="scan4_lb16" params=buf_ro(0),i64,i64 ret=i64

proof 1 rule=region_decl target=0 lo=0 hi=4096 witness=u8:plain
proof 2 rule=loop_bound target=0 lo=0 hi=48 witness=0
proof 3 rule=loop_bound target=0 lo=0 hi=16 witness=0
proof auto rule=func_sig target=0 lo=2 hi=i64,i64 witness=i64
proof auto rule=func_sig target=1 lo=2 hi=i64,i64 witness=i64
proof auto rule=func_sig target=2 lo=2 hi=i64,i64 witness=i64
proof auto rule=func_sig target=3 lo=2 hi=i64,i64 witness=i64
func_region_effect func=0 slot=0 pre=leased post=leased
func_region_effect func=1 slot=0 pre=leased post=leased
func_region_effect func=2 slot=0 pre=leased post=leased
func_region_effect func=3 slot=0 pre=leased post=leased

Func 0
local %off = 0
local %lim = 1
local %i = 2
%i = %off
Block
  Loop
    $c = CmpLt %i %lim
    $m = MaskNot $c
    BrIf $m 1
    $u = RegionLoad u8x1 0 %i
    $b = Cast $u
    $hit = CmpEq $b 13
    If $hit
      Br 2
    End
    %i = Add %i 1
    Br 0
  End
End
Return %i
End 0

Func 1
local %off = 0
local %lim = 1
local %i = 2
%i = %off
Block
  Loop
    $c = CmpLt %i %lim
    $m = MaskNot $c
    BrIf $m 1
    $u = RegionLoad u8x1 0 %i
    $b = Cast $u
    $t0 = CmpLt $b 32
    $t1 = CmpEq $b 34
    $t2 = CmpEq $b 92
    $t3 = CmpGt $b 126
    $o01 = MaskOr $t0 $t1
    $o23 = MaskOr $t2 $t3
    $hit = MaskOr $o01 $o23
    If $hit
      Br 2
    End
    %i = Add %i 1
    Br 0
  End
End
Return %i
End 0

Func 2
local %off = 0
local %lim = 1
local %i = 2
%i = %off
Block
  Loop proof=2
    $c = CmpLt %i %lim
    $m = MaskNot $c
    BrIf $m 1
    $u = RegionLoad u8x1 0 %i
    $b = Cast $u
    $hit = CmpEq $b 13
    If $hit
      Br 2
    End
    %i = Add %i 1
    Br 0
  End
End
Return %i
End 0

Func 3
local %off = 0
local %lim = 1
local %i = 2
%i = %off
Block
  Loop proof=3
    $c = CmpLt %i %lim
    $m = MaskNot $c
    BrIf $m 1
    $u = RegionLoad u8x1 0 %i
    $b = Cast $u
    $t0 = CmpLt $b 32
    $t1 = CmpEq $b 34
    $t2 = CmpEq $b 92
    $t3 = CmpGt $b 126
    $o01 = MaskOr $t0 $t1
    $o23 = MaskOr $t2 $t3
    $hit = MaskOr $o01 $o23
    If $hit
      Br 2
    End
    %i = Add %i 1
    Br 0
  End
End
Return %i
End 0
"#;
    let prog = assemble_rul(rul).map_err(|e| format!("assemble r2 probe: {e}"))?;
    verify_shared_library(&prog).map_err(|e| format!("verify r2 probe: {e}"))?;

    if has_llvm_objdump() {
        let (so_avx2, _) = compile_shared_lib_elf64_bytes_with_options(
            &prog,
            AotCompileOptions::with_target_cpu(AotTarget::X86_64Linux, TargetCpu::X86_64V3),
        )
        .map_err(|e| e.to_string())?;
        let path = tmp_path("r2_probe_avx2", ".so");
        fs::write(&path, &so_avx2).map_err(|e| format!("write r2_probe_avx2: {e}"))?;
        let out = Command::new("llvm-objdump")
            .args(["-d", "--no-show-raw-insn"])
            .arg(&path)
            .output()
            .map_err(|e| format!("llvm-objdump r2_probe_avx2: {e}"))?;
        let _ = fs::remove_file(&path);
        if !out.status.success() {
            return Err(format!(
                "llvm-objdump r2_probe_avx2 failed: {}",
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        let dis = String::from_utf8_lossy(&out.stdout);
        assert!(
            !dis.contains("<unknown>") && !dis.contains("(bad)"),
            "invalid disassembly in R2 AVX2 BulkScan .so\n{dis}"
        );
        // Verify the first-16B SSE2 probe precedes AVX2 (`cmpq $0x30, %rdx` -> `vpbroadcastb` -> `vzeroupper`)
        // and exits directly via `retq` before touching any `ymm` register!
        let lines: Vec<&str> = dis.lines().collect();
        let sse2_probe_idx = lines
            .iter()
            .position(|l| l.contains("movdqu\t(%rsi), %xmm0"))
            .ok_or_else(|| format!("missing SSE2 first-16B probe movdqu\n{dis}"))?;
        let first_ymm_idx = lines
            .iter()
            .position(|l| l.contains("vpbroadcastb") || l.contains("%ymm"))
            .ok_or_else(|| format!("missing AVX2 continuation path\n{dis}"))?;
        assert!(
            sse2_probe_idx < first_ymm_idx,
            "SSE2 first-16B probe (line {sse2_probe_idx}) must come BEFORE AVX2 ymm path (line {first_ymm_idx})"
        );
        let probe_window = lines
            .get(sse2_probe_idx..first_ymm_idx)
            .unwrap_or(&[])
            .join("\n");
        assert!(
            probe_window.contains("bsfl\t%r11d, %r11d")
                && probe_window.contains("retq")
                && probe_window.contains("cmpq\t$0x30, %rdx")
                && !probe_window.contains("vzeroupper")
                && !probe_window.contains("%ymm"),
            "first-16B SSE2 probe window must return via bsfl+retq with 0 ymm/0 vzeroupper and gate AVX2 at 48:\n{probe_window}"
        );
        assert!(
            dis.contains("vzeroupper"),
            "AVX2 >=48B continuation must still emit vzeroupper\n{dis}"
        );
    }

    if !cfg!(all(target_os = "linux", target_arch = "x86_64")) || !has_cc() {
        return Ok(());
    }

    let mut expected = String::new();
    let mut c_cases = String::new();

    // 1) Match at EVERY position `0..=255` + no-match inside a 256B region (n_cap = 256 >= 64!).
    for hit_pos in -1i64..=255 {
        let mut buf = vec![b'X'; 256];
        if hit_pos >= 0 {
            if let Some(slot) = buf.get_mut(usize::try_from(hit_pos).unwrap_or(usize::MAX)) {
                *slot = b'\r';
            }
        }
        let mut args = vec![
            Tier0ExportArg::BufRo(&buf),
            Tier0ExportArg::I64(0),
            Tier0ExportArg::I64(256),
        ];
        let res = execute_tier0_export_call(&prog, "scan1_256", &mut args)
            .map_err(|e| format!("tier0 scan1_256 hit={hit_pos}: {e}"))?;
        drop(args);
        let _ = writeln!(
            expected,
            "p256:{hit_pos}:st={}:ret={}",
            res.status, res.bits
        );
        let _ = writeln!(c_cases, "  run_p256({hit_pos});");
    }

    // 2) Boundary lengths `0..=69` + `96` + `128` + `160` + `256` with hits at key offsets
    //    (0, 7, 15, 16, 17, 31, 32, 47, 48, 63, 64, len-1, none) placed against PROT_NONE.
    let lens: &[usize] = &[
        0, 1, 7, 15, 16, 17, 24, 31, 32, 33, 47, 48, 49, 63, 64, 65, 69, 96, 128, 256,
    ];
    for &len in lens {
        let mut hits: Vec<i64> = vec![-1, 0, 7, 15, 16, 31, 32, 47, 48, 63, 64];
        if len > 0 {
            hits.push(i64::try_from(len - 1).unwrap_or(0));
        }
        hits.retain(|&h| h < 0 || usize::try_from(h).is_ok_and(|u| u < len));
        hits.sort_unstable();
        hits.dedup();
        for hit in hits {
            let mut buf = vec![b'a'; len];
            if hit >= 0 {
                if let Some(slot) = buf.get_mut(usize::try_from(hit).unwrap_or(usize::MAX)) {
                    *slot = b'"';
                }
            }
            for (fid, sym) in [(1u8, "scan4_256"), (3u8, "scan4_lb16")] {
                let mut args = vec![
                    Tier0ExportArg::BufRo(&buf),
                    Tier0ExportArg::I64(0),
                    Tier0ExportArg::I64(i64::try_from(len).unwrap_or(0)),
                ];
                let res = execute_tier0_export_call(&prog, sym, &mut args)
                    .map_err(|e| format!("tier0 {sym} len={len} hit={hit}: {e}"))?;
                drop(args);
                let _ = writeln!(
                    expected,
                    "g:{fid}:{len}:{hit}:st={}:ret={}",
                    res.status, res.bits
                );
                let _ = writeln!(c_cases, "  run_guard({fid}, {len}, {hit}, {sym});");
            }
        }
    }

    // 3) LoopBound = 48 (exact AVX2 threshold!) and OOB trap 71 / trap 70 ordering near tail.
    let edge_cases: &[(usize, i64, i64, i64, u8)] = &[
        (128, 0, 128, 15, 2),  // hit at 15 (SSE2 fast probe) < lb48
        (128, 0, 128, 16, 2),  // hit at 16 (AVX2 1st byte) < lb48
        (128, 0, 128, 47, 2),  // hit at 47 < lb48
        (128, 0, 128, 48, 2),  // hit at 48 == lb48 (exact scalar back-edge check!)
        (128, 0, 128, 49, 2),  // hit at 49 > lb48 -> trap 70!
        (128, 0, 128, -1, 2),  // no hit -> trap 70!
        (128, 0, 48, -1, 2),   // trips == lb48 == 48, no hit -> exits cleanly at 48!
        (128, 60, 140, -1, 0), // OOB at 128 after AVX2 scan -> trap 71!
        (128, 90, 140, -1, 2), // OOB at 128 (38 iters) beats lb48 -> trap 71!
        (128, 70, 140, -1, 2), // lb48 (at 118) beats OOB at 128 -> trap 70!
    ];
    for &(len, off, lim, hit, fid) in edge_cases {
        let mut buf = vec![b'z'; len];
        if hit >= 0 {
            if let Some(slot) = buf.get_mut(usize::try_from(hit).unwrap_or(usize::MAX)) {
                *slot = b'\r';
            }
        }
        let sym = if fid == 0 { "scan1_256" } else { "scan1_lb48" };
        let mut args = vec![
            Tier0ExportArg::BufRo(&buf),
            Tier0ExportArg::I64(off),
            Tier0ExportArg::I64(lim),
        ];
        let res = execute_tier0_export_call(&prog, sym, &mut args)
            .map_err(|e| format!("tier0 edge {sym}: {e}"))?;
        drop(args);
        let _ = writeln!(
            expected,
            "e:{fid}:{len}:{off}:{lim}:{hit}:st={}:ret={}",
            res.status, res.bits
        );
        let _ = writeln!(
            c_cases,
            "  run_edge({fid}, {len}, {off}, {lim}, {hit}, {sym});"
        );
    }

    let c_body = format!(
        r#"
#include <sys/mman.h>
#include <unistd.h>

typedef rul_abi_result_t (*scan_fn)(const rul_slice_t*, int64_t, int64_t);

static uint8_t *guard_page_end = NULL;

static void init_guard_arena(void) {{
  long pg = sysconf(_SC_PAGESIZE);
  uint8_t *arena = (uint8_t *)mmap(NULL, (size_t)(3 * pg), PROT_READ | PROT_WRITE,
                                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (arena == MAP_FAILED) _exit(91);
  if (mprotect(arena, (size_t)pg, PROT_NONE) != 0) _exit(92);
  if (mprotect(arena + 2 * pg, (size_t)pg, PROT_NONE) != 0) _exit(93);
  guard_page_end = arena + 2 * pg;
}}

static void run_p256(int64_t hit) {{
  uint8_t *buf = guard_page_end - 256;
  memset(buf, 'X', 256);
  if (hit >= 0 && hit < 256) buf[hit] = '\r';
  rul_slice_t s = {{ buf, 256 }};
  rul_abi_result_t r = scan1_256(&s, 0, 256);
  printf("p256:%lld:st=%d:ret=%llu\n", (long long)hit, r.status, (unsigned long long)r.bits);
}}

static void run_guard(int fid, size_t len, int64_t hit, scan_fn fn) {{
  uint8_t *buf = guard_page_end - len;
  if (len > 0) memset(buf, 'a', len);
  if (hit >= 0 && (size_t)hit < len) buf[hit] = '"';
  rul_slice_t s = {{ buf, len }};
  rul_abi_result_t r = fn(&s, 0, (int64_t)len);
  printf("g:%d:%zu:%lld:st=%d:ret=%llu\n", fid, len, (long long)hit,
         r.status, (unsigned long long)r.bits);
}}

static void run_edge(int fid, size_t len, int64_t off, int64_t lim, int64_t hit, scan_fn fn) {{
  uint8_t *buf = guard_page_end - len;
  memset(buf, 'z', len);
  if (hit >= 0 && (size_t)hit < len) buf[hit] = '\r';
  rul_slice_t s = {{ buf, len }};
  rul_abi_result_t r = fn(&s, off, lim);
  printf("e:%d:%zu:%lld:%lld:%lld:st=%d:ret=%llu\n", fid, len, (long long)off,
         (long long)lim, (long long)hit, r.status, (unsigned long long)r.bits);
}}

int main(void) {{
  init_guard_arena();
{c_cases}
  return 0;
}}
"#
    );

    let mut cpus: Vec<(&str, TargetCpu)> = vec![("r2_probe_base", TargetCpu::Baseline)];
    if host_has_avx2() {
        cpus.push(("r2_probe_avx2", TargetCpu::X86_64V3));
    }
    for (tag, cpu) in cpus {
        let actual = compile_and_run_rlfx_host(
            &prog,
            AotCompileOptions::with_target_cpu(AotTarget::X86_64Linux, cpu),
            &c_body,
            tag,
        )?;
        assert_eq!(
            actual, expected,
            "R2 BulkScan SSE2-first 16B probe Tier 0 != AOT ({tag})"
        );
    }
    Ok(())
}
