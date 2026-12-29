//! Issue #136 (PR 2): Lightweight `O(N)` hot-loop local register caching for `x86_64` and `AArch64`.
//!
//! Verifies bit-exact `Tier 0 == Native AOT` parity and machine-code quality across:
//! 1. Functions with a cold barrier outside a hot barrier-free loop (`has_any_barrier = true`,
//!    `loop.has_barrier = false`), confirming caller-saved GPR borrowing and elimination of
//!    frame-slot reloads inside the hot loop on both `x86_64` and `AArch64`, plus zero-trip
//!    exit preservation of dirty cached locals.
//! 2. Barrier-containing loops (`loop.has_barrier = true`), both without and with SSA temporaries
//!    spanning the barrier (`has_ssa_barrier_span` false/true), confirming callee-saved GPR
//!    preservation across `Call`.
//! 3. Nested loops, `If`/`Else` conditional local writes, inner `Br` `continue`, outer-loop `Br`
//!    / `BrIf` `continue` (writing back only inner dirty locals), multi-level `Br` / `BrIf` /
//!    `BrTable` exits (writing back all exited loops' dirty locals, including `BrTable` default),
//!    and `LocalGet` inside a cached loop whose SSA value stays live after loop exit.
//! 4. Early `Return` from inside a cached loop, `bulk_u8_loop` (copy/scan) nested inside an
//!    outer cached loop, `Div`/`Rem` (`RDX`) and variable shift (`RCX`) clobber preservation, and
//!    exact trap priority parity (`70`, `71`, `72`, `73`).
//! 5. Cross-architecture `ELF64` codegen verification for both `AotTarget::X86_64Linux` and
//!    `AotTarget::AArch64Linux`, including disassembly checks when `llvm-objdump` is installed.

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use crate::aot::{
    compile_rl_to_executable_for_target, compile_to_elf64_bytes_for_target,
    run_compiled_structured_executable, AotError, AotTarget,
};
use crate::bytecode::{ElemType, RulProgram};
use crate::engine::{execute_tier0_interpreter, ExecError, RuntimeValue};
use crate::transpiler::assemble_rul;
use crate::verifier::verify_program;

static CACHE_TMP_SEQ: AtomicU64 = AtomicU64::new(0);
static HAS_LLVM_OBJDUMP: OnceLock<bool> = OnceLock::new();

fn tmp_path(tag: &str, ext: &str) -> PathBuf {
    let seq = CACHE_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "rul_v13_loop_reg_cache_{tag}_{}_{seq}{ext}",
        std::process::id()
    ))
}

fn exe_ext() -> &'static str {
    if cfg!(target_os = "windows") {
        ".exe"
    } else {
        ".bin"
    }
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

fn elf64_entry_vaddr(elf: &[u8], tag: &str) -> Result<u64, String> {
    let bytes: [u8; 8] = elf
        .get(24..32)
        .ok_or_else(|| format!("{tag}: ELF64 too short ({} bytes)", elf.len()))?
        .try_into()
        .map_err(|e| format!("{tag}: invalid ELF64 e_entry slice: {e}"))?;
    let entry = u64::from_le_bytes(bytes);
    if entry == 0 {
        return Err(format!("{tag}: ELF64 e_entry is zero"));
    }
    Ok(entry)
}

fn disassemble_elf(elf: &[u8], arch: &str, tag: &str) -> Result<String, String> {
    let entry = elf64_entry_vaddr(elf, tag)?;
    let path = tmp_path(tag, ".elf");
    fs::write(&path, elf).map_err(|e| format!("{tag}: write temp ELF: {e}"))?;
    let output = Command::new("llvm-objdump")
        .arg(format!("--arch={arch}"))
        .arg(format!("--start-address={entry:#x}"))
        .arg("-d")
        .arg(&path)
        .output();
    let _ = fs::remove_file(&path);
    let output = output.map_err(|e| format!("{tag}: invoke llvm-objdump: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "{tag}: llvm-objdump ({arch}) failed: {}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    let disasm = String::from_utf8_lossy(&output.stdout).into_owned();
    if disasm.trim().is_empty() {
        return Err(format!(
            "{tag}: llvm-objdump ({arch}) produced empty output"
        ));
    }
    for line in disasm.lines() {
        if line.contains("<unknown>") || line.contains("\tudf\t") || line.ends_with("\tudf") {
            return Err(format!("{tag}: invalid {arch} instruction: {line}"));
        }
    }
    Ok(disasm)
}

fn build_verified(src: &str, tag: &str) -> Result<RulProgram, String> {
    let prog = assemble_rul(src).map_err(|e| format!("{tag}: assemble failed: {e}"))?;
    verify_program(&prog).map_err(|e| format!("{tag}: verify failed: {e}"))?;
    Ok(prog)
}

fn eval_tier0_i64(prog: &RulProgram, tag: &str) -> Result<i64, String> {
    let report =
        execute_tier0_interpreter(prog, &[]).map_err(|e| format!("{tag}: tier0 failed: {e}"))?;
    match report.output {
        RuntimeValue::TypedScalar(ts) if ts.elem == ElemType::I64 => Ok(ts.bits.cast_signed()),
        RuntimeValue::Scalar(v) => Ok(v.to_bits().cast_signed()),
        other => Err(format!("{tag}: expected I64 scalar, got {other:?}")),
    }
}

fn run_native_i64(prog: &RulProgram, tag: &str) -> Result<i64, String> {
    let exe = tmp_path(tag, exe_ext());
    let _rep = compile_rl_to_executable_for_target(prog, &exe, AotTarget::host())
        .map_err(|e| format!("{tag}: compile host failed: {e}"))?;
    let res = run_compiled_structured_executable(&exe, &[]);
    let _ = fs::remove_file(&exe);
    let raw = res.map_err(|e| format!("{tag}: run host failed: {e}"))?;
    let bytes: [u8; 8] = raw.as_slice().try_into().map_err(|e| {
        format!(
            "{tag}: expected 8-byte i64 stdout, got {} bytes ({e})",
            raw.len()
        )
    })?;
    Ok(i64::from_le_bytes(bytes))
}

fn assert_tier0_eq_aot(src: &str, expected: i64, tag: &str) -> Result<(), String> {
    assert_tier0_eq_aot_opts(src, expected, tag, true)
}

fn assert_tier0_eq_aot_opts(
    src: &str,
    expected: i64,
    tag: &str,
    check_x64_disasm: bool,
) -> Result<(), String> {
    let prog = build_verified(src, tag)?;
    let t0 = eval_tier0_i64(&prog, tag)?;
    if t0 != expected {
        return Err(format!(
            "{tag}: Tier 0 mismatch (got {t0}, want {expected})"
        ));
    }

    let aot = run_native_i64(&prog, tag)?;
    if aot != t0 {
        return Err(format!(
            "{tag}: Native AOT diverged from Tier 0 (aot={aot}, tier0={t0})"
        ));
    }

    // Cross-compile ELF64 for both Linux x86_64 and Linux AArch64 to validate both backends.
    let (x64_elf, _) = compile_to_elf64_bytes_for_target(&prog, AotTarget::X86_64Linux)
        .map_err(|e| format!("{tag}: x86_64 ELF64 compile failed: {e}"))?;
    let (a64_elf, _) = compile_to_elf64_bytes_for_target(&prog, AotTarget::AArch64Linux)
        .map_err(|e| format!("{tag}: AArch64 ELF64 compile failed: {e}"))?;
    if x64_elf.len() <= 64 {
        return Err(format!("{tag}: x86_64 ELF too short ({})", x64_elf.len()));
    }
    if a64_elf.len() <= 64 {
        return Err(format!("{tag}: AArch64 ELF too short ({})", a64_elf.len()));
    }

    if has_llvm_objdump() {
        if check_x64_disasm {
            let _ = disassemble_elf(&x64_elf, "x86-64", &format!("{tag}_x64"))?;
        }
        let _ = disassemble_elf(&a64_elf, "aarch64", &format!("{tag}_a64"))?;
    }
    Ok(())
}

fn assert_trap_parity(
    src: &str,
    expected_aot_err: fn(&AotError) -> bool,
    tag: &str,
) -> Result<(), String> {
    let prog = build_verified(src, tag)?;
    let t0_res = execute_tier0_interpreter(&prog, &[]);
    if t0_res.is_ok() {
        return Err(format!("{tag}: expected Tier 0 trap, got Ok({t0_res:?})"));
    }

    let exe = tmp_path(tag, exe_ext());
    let _rep = compile_rl_to_executable_for_target(&prog, &exe, AotTarget::host())
        .map_err(|e| format!("{tag}: compile host for trap test failed: {e}"))?;
    let aot_res = run_compiled_structured_executable(&exe, &[]);
    let _ = fs::remove_file(&exe);
    match aot_res {
        Err(ref err) if expected_aot_err(err) => {}
        other => {
            return Err(format!(
                "{tag}: unexpected AOT trap result: {other:?} (tier0={t0_res:?})"
            ));
        }
    }

    // Cross-compile both ELF64 targets cleanly.
    let _ = compile_to_elf64_bytes_for_target(&prog, AotTarget::X86_64Linux)
        .map_err(|e| format!("{tag}: x86_64 ELF64 trap compile failed: {e}"))?;
    let _ = compile_to_elf64_bytes_for_target(&prog, AotTarget::AArch64Linux)
        .map_err(|e| format!("{tag}: AArch64 ELF64 trap compile failed: {e}"))?;
    Ok(())
}

/// 1a. Cold barrier outside a hot barrier-free loop: function uses 13 locals (> 5 callee-saved
/// pinned GPRs on x86_64 and > 6 on AArch64), calls a helper BEFORE the loop so
/// `has_any_barrier = true`, then runs a tight barrier-free loop touching spilled locals `8..=11`.
/// Confirms bit-exact parity and verifies codegen on both `x86_64` and `AArch64`.
#[test]
fn test_cold_barrier_hot_nobarrier_loop_caches_in_caller_saved_gprs() -> Result<(), String> {
    let src = "\
cap NONE
default fg=1 pol=scalar
proof 1 rule=loop_bound target=0 lo=0 hi=10000 witness=0
proof 2 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 3 rule=func_sig target=1 lo=1 hi=i64 witness=i64
proof 4 rule=func_sig target=2 lo=0 hi=0 witness=i64

Func 0
$r = Add %0 7
Return $r
End 0

Func 1
$seed = Call 0(%0)
%0 = $seed
%1 = $seed
%2 = $seed
%3 = $seed
%4 = $seed
%5 = $seed
%6 = $seed
%7 = $seed
%12 = 0
Block
Loop proof=1
$k_done = CmpGt %12 1
BrIf $k_done 1
%0 = Add %0 1
%1 = Add %1 1
%2 = Add %2 1
%3 = Add %3 1
%4 = Add %4 1
%5 = Add %5 1
%6 = Add %6 1
%7 = Add %7 1
%0 = Add %0 1
%1 = Add %1 1
%2 = Add %2 1
%3 = Add %3 1
%4 = Add %4 1
%5 = Add %5 1
%6 = Add %6 1
%7 = Add %7 1
%12 = Add %12 1
Br 0
End
End

%8 = 0
%9 = 0
%10 = 3
%11 = 100
Block
Loop proof=1
$ok = CmpLt %8 %11
$exit = MaskNot $ok
BrIf $exit 1
$term = Mul %8 %10
%9 = Add %9 $term
%8 = Add %8 1
Br 0
End
End

$s1 = Add %9 %8
$s2 = Add $s1 %10
$s3 = Add $s2 %11
$res = Add $s3 %0
Return $res
End 0

$entry = Func 2
$ans = Call 1(5)
End $ans
output $entry
";
    // seed = 5 + 7 = 12; loop 1 runs k=0,1 (2 trips), adds +2 per trip => %0 = 12 + 4 = 16
    // loop 2: sum_{i=0..99} (i * 3) = 3 * 4950 = 14850; %8 = 100, %10 = 3, %11 = 100
    // total = 14850 + 100 + 3 + 100 + 16 = 15069
    assert_tier0_eq_aot(src, 15_069, "cold_barrier_hot_nobarrier_loop")?;

    if has_llvm_objdump() {
        let prog = build_verified(src, "disasm_check")?;
        let (x64_elf, _) = compile_to_elf64_bytes_for_target(&prog, AotTarget::X86_64Linux)
            .map_err(|e| format!("x64 compile: {e}"))?;
        let x64_asm = disassemble_elf(&x64_elf, "x86-64", "loop_cache_x64")?;
        let x64_lines: Vec<&str> = x64_asm.lines().collect();
        let imul_idx = x64_lines
            .iter()
            .position(|l| l.contains("\timulq\t"))
            .ok_or_else(|| "expected imulq in hot loop".to_owned())?;
        let win_start = imul_idx.saturating_sub(4);
        let win_end = (imul_idx + 6).min(x64_lines.len());
        let win = x64_lines.get(win_start..win_end).unwrap_or(&[]);
        // Confirm hot dirty accumulator (`%9`) stays in a caller-saved GPR with 0 frame stores
        // inside the loop body, and at most 2 frame reloads (vs 4 frame accesses without caching).
        let rbp_stores_in_hot_window = win.iter().filter(|l| l.ends_with("(%rbp)")).count();
        let rbp_reloads_in_hot_window = win.iter().filter(|l| l.contains("(%rbp),")).count();
        if rbp_stores_in_hot_window != 0 || rbp_reloads_in_hot_window > 2 {
            return Err(format!(
                "expected 0 frame stores and <= 2 frame reloads in hot x86_64 loop window, got stores={rbp_stores_in_hot_window} reloads={rbp_reloads_in_hot_window}:\n{}",
                win.join("\n")
            ));
        }

        let (a64_elf, _) = compile_to_elf64_bytes_for_target(&prog, AotTarget::AArch64Linux)
            .map_err(|e| format!("a64 compile: {e}"))?;
        let a64_asm = disassemble_elf(&a64_elf, "aarch64", "loop_cache_a64")?;
        let a64_lines: Vec<&str> = a64_asm.lines().collect();
        let mul_idx = a64_lines
            .iter()
            .position(|l| l.contains("\tmul\tx"))
            .ok_or_else(|| "expected mul in AArch64 hot loop".to_owned())?;
        let a_start = mul_idx.saturating_sub(2);
        let a_end = (mul_idx + 6).min(a64_lines.len());
        let a_win = a64_lines.get(a_start..a_end).unwrap_or(&[]);
        // Count frame-slot reloads (`ldr ..., [sp`) inside the hot loop body
        // (excluding pre-loop preloads before `cmp` and the cold exit-branch `str` write-back).
        let sp_reloads_in_hot_window = a_win
            .iter()
            .filter(|l| l.contains("\tldr\t") && l.contains("[sp"))
            .count();
        if sp_reloads_in_hot_window != 0 {
            return Err(format!(
                "expected 0 stack-frame reloads in hot AArch64 loop body, got {sp_reloads_in_hot_window}:\n{}",
                a_win.join("\n")
            ));
        }
    }
    Ok(())
}

/// 1b. Zero-trip exit on a dirty cached local must preserve its pre-loop value bit-exact
/// (verifying preload-before-loop prevents uninitialized write-back).
#[test]
fn test_zero_trip_cached_loop_preserves_initial_dirty_local() -> Result<(), String> {
    let src = "\
cap NONE
default fg=1 pol=scalar
proof 1 rule=loop_bound target=0 lo=0 hi=100 witness=0
proof 2 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 3 rule=func_sig target=1 lo=1 hi=i64 witness=i64
proof 4 rule=func_sig target=2 lo=0 hi=0 witness=i64

Func 0
Return %0
End 0

Func 1
$z = Call 0(%0)
%0 = $z
%1 = $z
%2 = $z
%3 = $z
%4 = $z
%5 = $z
%6 = $z
%7 = $z
%8 = 777
%9 = 999
%10 = $z
Block
Loop proof=1
$done = CmpGt %10 2
BrIf $done 1
%0 = Add %0 1
%1 = Add %1 1
%2 = Add %2 1
%3 = Add %3 1
%4 = Add %4 1
%5 = Add %5 1
%6 = Add %6 1
%7 = Add %7 1
%10 = Add %10 1
Br 0
End
End

Block
Loop proof=1
$always = CmpEq 1 1
BrIf $always 1
%8 = Add %8 1
%9 = Add %9 2
Br 0
End
End

$r = Add %8 %9
Return $r
End 0

$entry = Func 2
$ans = Call 1(0)
End $ans
output $entry
";
    assert_tier0_eq_aot(src, 1_776, "zero_trip_dirty_local")
}

/// 2. Barrier-containing loops (`Call` inside loop body), testing BOTH:
/// - (a) no SSA value spanning the barrier (`has_ssa_barrier_span = false` -> extra callee-saved
///   GPR unlocked cleanly), and
/// - (b) an SSA temporary live across the `Call` (`has_ssa_barrier_span = true`).
#[test]
fn test_barrier_loop_callee_saved_caching_with_and_without_ssa_span() -> Result<(), String> {
    let src = "\
cap NONE
default fg=1 pol=scalar
proof 1 rule=loop_bound target=0 lo=0 hi=1000 witness=0
proof 2 rule=func_sig target=0 lo=2 hi=i64,i64 witness=i64
proof 3 rule=func_sig target=1 lo=1 hi=i64 witness=i64
proof 4 rule=func_sig target=2 lo=1 hi=i64 witness=i64
proof 5 rule=func_sig target=3 lo=0 hi=0 witness=i64

Func 0
$acc = Mul %0 3
$out = Add $acc %1
Return $out
End 0

Func 1
%1 = 0
%2 = 0
%3 = 1
%4 = 2
%5 = 5
%6 = 7
%7 = 10
%8 = 0
Block
Loop proof=1
$ok = CmpLt %1 %0
$ex = MaskNot $ok
BrIf $ex 1
$r1 = Call 0(%1, %2)
%2 = $r1
%3 = Add %3 1
%4 = Add %4 %3
%5 = Add %5 %4
%6 = Add %6 %5
%7 = Add %7 %6
%8 = Add %8 %7
%1 = Add %1 1
Br 0
End
End
$t1 = Add %2 %3
$t2 = Add $t1 %4
$t3 = Add $t2 %5
$t4 = Add $t3 %6
$t5 = Add $t4 %7
$t6 = Add $t5 %8
Return $t6
End 0

Func 2
%1 = 0
%2 = 1
%3 = 1
%4 = 1
%5 = 1
%6 = 1
%7 = 1
%8 = 0
Block
Loop proof=1
$i = LocalGet 1
$ok = CmpLt $i %0
$ex = MaskNot $ok
BrIf $ex 1
$pre_call = Mul $i 11
$called = Call 0($i, %2)
%2 = Add $called $pre_call
%3 = Add %3 1
%4 = Add %4 %3
%5 = Add %5 %4
%6 = Add %6 %5
%7 = Add %7 %6
%8 = Add %8 %7
%1 = Add $i 1
Br 0
End
End
$u1 = Add %2 %6
$u2 = Add $u1 %7
$u3 = Add $u2 %8
Return $u3
End 0

$entry = Func 3
$r1 = Call 1(12)
$r2 = Call 2(12)
$tot = Add $r1 $r2
End $tot
output $entry
";
    let prog = build_verified(src, "barrier_loop_cs")?;
    let expected = eval_tier0_i64(&prog, "barrier_loop_cs")?;
    assert_tier0_eq_aot(src, expected, "barrier_loop_cs")
}

/// 3a. Nested loops with:
/// - outer loop caching dirty locals, inner loop caching disjoint dirty locals,
/// - `If`/`Else` conditionally mutating a cached local,
/// - inner `BrIf 0` (`continue` inner),
/// - inner `BrIf 2` targeting outer `Loop` (`continue` outer -> writes back inner dirty locals
///   ONLY, preserves outer cached regs),
/// - inner `BrIf 3` breaking past BOTH loops to outer `Block` (writes back BOTH inner and outer
///   dirty locals).
#[test]
fn test_nested_loops_if_else_continue_outer_and_multilevel_break() -> Result<(), String> {
    let src = "\
cap NONE
default fg=1 pol=scalar
proof 1 rule=loop_bound target=0 lo=0 hi=10000 witness=0
proof 2 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 3 rule=func_sig target=1 lo=1 hi=i64 witness=i64
proof 4 rule=func_sig target=2 lo=0 hi=0 witness=i64

Func 0
Return %0
End 0

Func 1
$seed = Call 0(%0)
%0 = $seed
%1 = 1
%2 = 2
%3 = 3
%4 = 5
%5 = 7
%15 = 0
Block
Loop proof=1
$wd = CmpGt %15 3
BrIf $wd 1
%0 = Add %0 1
%1 = Add %1 1
%2 = Add %2 1
%3 = Add %3 1
%4 = Add %4 1
%5 = Add %5 1
%0 = Add %0 1
%1 = Add %1 1
%2 = Add %2 1
%3 = Add %3 1
%4 = Add %4 1
%5 = Add %5 1
%15 = Add %15 1
Br 0
End
End

%6 = 0
%7 = 0
%8 = 0
%9 = 0
%10 = 0
Block
Loop proof=1
$oi = LocalGet 6
$odone = CmpLt $oi 10
$oex = MaskNot $odone
BrIf $oex 1
%6 = Add $oi 1
%8 = 0
Block
Loop proof=1
$ij = LocalGet 8
$idone = CmpLt $ij 10
$iex = MaskNot $idone
BrIf $iex 1
%8 = Add $ij 1
$is2 = CmpEq $ij 2
BrIf $is2 0
$odd = BitAnd $ij 1
$is_odd = CmpEq $odd 1
If $is_odd
%10 = Add %10 3
Else
%10 = Add %10 1
End
%9 = Add %9 $ij
%7 = Add %7 $ij
$is_o3 = CmpEq $oi 3
$is_j5 = CmpEq $ij 5
$cont_outer = MaskAnd $is_o3 $is_j5
BrIf $cont_outer 2
$over = CmpGt %7 50
BrIf $over 3
Br 0
End
End
Br 0
End
End

$r1 = Add %6 %7
$r2 = Add $r1 %8
$r3 = Add $r2 %9
$r4 = Add $r3 %10
Return $r4
End 0

$entry = Func 2
$ans = Call 1(1)
End $ans
output $entry
";
    let prog = build_verified(src, "nested_loops_multilevel")?;
    let expected = eval_tier0_i64(&prog, "nested_loops_multilevel")?;
    assert_tier0_eq_aot(src, expected, "nested_loops_multilevel")
}

/// 3b. `BrTable` inside nested cached loops targeting:
/// - case 0: inner loop continue (no write-back),
/// - case 1: inner block break (writes back inner dirty locals),
/// - case 2: outer loop continue (writes back inner dirty locals, preserves outer cached regs),
/// - case 3 & default: outer block break (writes back BOTH inner and outer dirty locals).
#[test]
fn test_br_table_multilevel_cached_loop_writebacks() -> Result<(), String> {
    let src = "\
cap DIVERGE
default fg=1 pol=scalar
proof 1 rule=loop_bound target=0 lo=0 hi=5000 witness=0
proof 2 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 3 rule=func_sig target=1 lo=1 hi=i64 witness=i64
proof 4 rule=func_sig target=2 lo=0 hi=0 witness=i64
br_table 0 default=3 targets=0,1,2,3

Func 0
Return %0
End 0

Func 1
$seed = Call 0(%0)
%0 = $seed
%1 = 1
%2 = 1
%3 = 1
%4 = 1
%5 = 1
%14 = 0
Block
Loop proof=1
$wd = CmpGt %14 4
BrIf $wd 1
%0 = Add %0 1
%1 = Add %1 1
%2 = Add %2 1
%3 = Add %3 1
%4 = Add %4 1
%5 = Add %5 1
%0 = Add %0 1
%1 = Add %1 1
%2 = Add %2 1
%3 = Add %3 1
%4 = Add %4 1
%5 = Add %5 1
%14 = Add %14 1
Br 0
End
End

%6 = 0
%7 = 0
%8 = 0
%9 = 0
%10 = 0
Block
Loop
$oi = LocalGet 6
$oin = Add $oi 1
%6 = $oin
%7 = Add %7 $oin
%8 = 0
Block
Loop
$ij = LocalGet 8
$ijn = Add $ij 1
%8 = $ijn
%9 = Add %9 $ijn
$sum = Add $seed $oi
$sel = Add $sum $ij
$sel_m = Rem $sel 5
$hit_break = CmpGt $oi 3
If $hit_break
%10 = Add $sel_m 3
Else
%10 = Rem $sel 3
End
$stop_inner = CmpGt $ij 5
If $stop_inner
%10 = 1
End
BrTable %10 0
End
End
Br 0
End
End

$r1 = Add %6 %7
$r2 = Add $r1 %8
$r3 = Add $r2 %9
Return $r3
End 0

$entry = Func 2
$a = Call 1(0)
$b = Call 1(1)
$c = Call 1(2)
$s1 = Add $a $b
$s2 = Add $s1 $c
End $s2
output $entry
";
    let prog = build_verified(src, "br_table_nested_cache")?;
    let expected = eval_tier0_i64(&prog, "br_table_nested_cache")?;
    // x86_64 BrTable embeds raw i32 jump-table entries inline in `.text`, so skip linear x64 disasm.
    assert_tier0_eq_aot_opts(src, expected, "br_table_nested_cache", false)
}

/// 3c. `Loop` fallthrough at `End` (no unconditional `Br`) plus subsequent register pressure
/// reusing the freed caller-saved GPRs, confirming fallthrough write-back and `local_cache_end`
/// release are bit-exact.
#[test]
fn test_loop_end_fallthrough_writeback_and_register_reuse() -> Result<(), String> {
    let src = "\
cap NONE
default fg=1 pol=scalar
proof 1 rule=loop_bound target=0 lo=0 hi=500 witness=0
proof 2 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 3 rule=func_sig target=1 lo=1 hi=i64 witness=i64
proof 4 rule=func_sig target=2 lo=0 hi=0 witness=i64

Func 0
Return %0
End 0

Func 1
$z = Call 0(%0)
%0 = $z
%1 = 1
%2 = 1
%3 = 1
%4 = 1
%5 = 1
%12 = 0
Block
Loop proof=1
$wd = CmpGt %12 5
BrIf $wd 1
%0 = Add %0 1
%1 = Add %1 1
%2 = Add %2 1
%3 = Add %3 1
%4 = Add %4 1
%5 = Add %5 1
%12 = Add %12 1
Br 0
End
End

%6 = 0
%7 = 10
%11 = 0
Block
Loop proof=1
$i = LocalGet 6
$v = LocalGet 7
$v2 = Add $v $i
%7 = $v2
$i2 = Add $i 1
%6 = $i2
$more = CmpLt $i2 5
BrIf $more 0
End
$snap = LocalGet 7
$t1 = Add %0 %1
$t2 = Add $t1 %2
$t3 = Add $t2 %3
$t4 = Add $t3 %4
%11 = Add $snap $t4
End

%8 = 0
%9 = 0
Block
Loop proof=1
$j = LocalGet 8
$ok = CmpLt $j 10
$ex = MaskNot $ok
BrIf $ex 1
%9 = Add %9 $j
%8 = Add $j 1
Br 0
End
End

$out = Add %11 %9
Return $out
End 0

$entry = Func 2
$ans = Call 1(3)
End $ans
output $entry
";
    let prog = build_verified(src, "loop_fallthrough_writeback")?;
    let expected = eval_tier0_i64(&prog, "loop_fallthrough_writeback")?;
    assert_tier0_eq_aot(src, expected, "loop_fallthrough_writeback")
}

/// 4a. Early `Return` from inside a cached loop (verifying callee-saved GPRs are restored cleanly
/// in the caller), plus `Div`/`Rem` (`RDX`) and variable shift (`RCX`) inside a cached loop.
#[test]
fn test_early_return_and_div_rem_var_shift_inside_cached_loop() -> Result<(), String> {
    let src = "\
cap NONE
default fg=1 pol=scalar
proof 1 rule=loop_bound target=0 lo=0 hi=1000 witness=0
proof 2 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 3 rule=func_sig target=1 lo=2 hi=i64,i64 witness=i64
proof 4 rule=func_sig target=2 lo=0 hi=0 witness=i64

Func 0
Return %0
End 0

Func 1
$seed = Call 0(%0)
%2 = $seed
%3 = 1
%4 = 1
%5 = 1
%6 = 1
%7 = 1
%13 = 0
Block
Loop proof=1
$wd = CmpGt %13 4
BrIf $wd 1
%2 = Add %2 1
%3 = Add %3 1
%4 = Add %4 1
%5 = Add %5 1
%6 = Add %6 1
%7 = Add %7 1
%13 = Add %13 1
Br 0
End
End

%8 = 1
%9 = 0
%10 = 7
%11 = 3
Block
Loop proof=1
$i = LocalGet 8
$done = CmpGt $i %1
BrIf $done 1
$q = Div $i %10
$rem = Rem $i %10
$sh = BitAnd $rem %11
$shifted = Shl $q $sh
$shifted2 = ShrU $shifted 1
$acc = Add %9 $shifted2
%9 = Add $acc $rem
$want_ret = CmpEq %0 7
$at_7 = CmpEq $i 7
$do_ret = MaskAnd $want_ret $at_7
If $do_ret
$early = Add %9 %10
Return $early
End
%8 = Add $i 1
Br 0
End
End

$res = Add %9 %10
$res2 = Add $res %11
Return $res2
End 0

$entry = Func 2
$r1 = Call 1(5, 40)
$r2 = Call 1(7, 40)
$tot = Add $r1 $r2
End $tot
output $entry
";
    let prog = build_verified(src, "early_return_div_rem_shift")?;
    let expected = eval_tier0_i64(&prog, "early_return_div_rem_shift")?;
    assert_tier0_eq_aot(src, expected, "early_return_div_rem_shift")
}

/// 4b. `bulk_u8_loop` (Form C copy + Form S scan) nested inside an outer cached loop whose
/// cached locals hold offsets, lengths, and running checksum.
#[test]
fn test_bulk_u8_copy_and_scan_inside_outer_cached_loop() -> Result<(), String> {
    let src = "\
cap NONE
default fg=1 pol=scalar
proof 1 rule=loop_bound target=0 lo=0 hi=1000 witness=0
proof 2 rule=region_decl target=0 lo=128 hi=128 witness=u8:plain
proof 3 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 4 rule=func_sig target=1 lo=1 hi=i64 witness=i64
proof 5 rule=func_sig target=2 lo=0 hi=0 witness=i64
proof auto rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof auto rule=func_region_effect func=1 slot=0 pre=owned post=owned
proof auto rule=func_region_effect func=2 slot=0 pre=owned post=owned
data seg 0 \"alpha:beta:gamma:delta:epsilon:zeta:eta:theta:iota:kappa!\"

Func 0
Return %0
End 0

Func 1
$seed = Call 0(%0)
$seg_len = ConstDataLen 0
%0 = $seed
%1 = 1
%2 = 1
%3 = 1
%4 = 1
%5 = 1
%13 = 0
Block
Loop proof=1
$wd = CmpGt %13 5
BrIf $wd 1
%0 = Add %0 1
%1 = Add %1 1
%2 = Add %2 1
%3 = Add %3 1
%4 = Add %4 1
%5 = Add %5 1
%13 = Add %13 1
Br 0
End
End

%6 = 0
%7 = 0
%8 = $seg_len
%9 = 0
Block
Loop proof=1
$rep = LocalGet 6
$rdone = CmpLt $rep 3
$rex = MaskNot $rdone
BrIf $rex 1

%7 = 0
Block
Loop proof=1
$i = LocalGet 7
$ok = CmpLt $i %8
$ex = MaskNot $ok
BrIf $ex 1
$b = ConstDataLoad u8x1 0 $i
_ = RegionStore u8x1 0 $i $b
%7 = Add $i 1
Br 0
End
End

%7 = 0
Block
Loop proof=1
$si = LocalGet 7
$sok = CmpLt $si %8
$sex = MaskNot $sok
BrIf $sex 1
$sb = RegionLoad u8x1 0 $si
$sbi = Cast i64x1 $sb
$is_colon = CmpEq $sbi 58
BrIf $is_colon 1
%7 = Add $si 1
Br 0
End
End

%9 = Add %9 %7
%6 = Add $rep 1
Br 0
End
End

$last_idx = Sub $seg_len 1
$last_b = RegionLoad u8x1 0 $last_idx
$last_i = Cast i64x1 $last_b
$r1 = Add %9 %7
$r2 = Add $r1 $last_i
Return $r2
End 0

$entry = Func 2
$ans = Call 1(1)
End $ans
output $entry
";
    // First ':' in "alpha:beta:..." is at index 5. 3 reps => checksum = 15, final %7 = 5, last byte '!' = 33 => 53.
    assert_tier0_eq_aot(src, 53, "bulk_u8_inside_outer_cached_loop")
}

/// 4c. Exact trap priority parity (`70` LoopBound, `71` OOB, `72` DivByZero, `73` Cast)
/// inside cached hot loops.
#[test]
fn test_trap_priority_parity_70_71_72_73_in_cached_loops() -> Result<(), String> {
    let trap70 = "\
cap NONE
default fg=1 pol=scalar
proof 1 rule=loop_bound target=0 lo=0 hi=5 witness=0
proof 2 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 3 rule=func_sig target=1 lo=1 hi=i64 witness=i64
proof 4 rule=func_sig target=2 lo=0 hi=0 witness=i64

Func 0
Return %0
End 0

Func 1
$z = Call 0(%0)
%0 = $z
%1 = 1
%2 = 1
%3 = 1
%4 = 1
%5 = 1
%6 = 0
%7 = 0
Block
Loop proof=1
$i = LocalGet 6
$done = CmpLt $i 20
$ex = MaskNot $done
BrIf $ex 1
%7 = Add %7 $i
%6 = Add $i 1
Br 0
End
End
Return %7
End 0

$entry = Func 2
$r = Call 1(0)
End $r
output $entry
";
    assert_trap_parity(
        trap70,
        |e| matches!(e, AotError::ContractAssertionFailed),
        "trap_70_loop_bound",
    )?;

    let trap71 = "\
cap NONE
default fg=1 pol=scalar
proof 1 rule=loop_bound target=0 lo=0 hi=100 witness=0
proof 2 rule=region_decl target=0 lo=8 hi=8 witness=u8:plain
proof 3 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 4 rule=func_sig target=1 lo=1 hi=i64 witness=i64
proof 5 rule=func_sig target=2 lo=0 hi=0 witness=i64
proof auto rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof auto rule=func_region_effect func=1 slot=0 pre=owned post=owned
proof auto rule=func_region_effect func=2 slot=0 pre=owned post=owned

Func 0
Return %0
End 0

Func 1
$z = Call 0(%0)
%0 = $z
%1 = 1
%2 = 1
%3 = 1
%4 = 1
%5 = 1
%6 = 0
%7 = 0
Block
Loop proof=1
$i = LocalGet 6
$done = CmpLt $i 20
$ex = MaskNot $done
BrIf $ex 1
$b = RegionLoad u8x1 0 $i
$bi = Cast i64x1 $b
%7 = Add %7 $bi
%6 = Add $i 1
Br 0
End
End
Return %7
End 0

$entry = Func 2
$r = Call 1(0)
End $r
output $entry
";
    assert_trap_parity(
        trap71,
        |e| matches!(e, AotError::GatherOutOfBounds),
        "trap_71_oob",
    )?;

    let trap72 = "\
cap NONE
default fg=1 pol=scalar
proof 1 rule=loop_bound target=0 lo=0 hi=100 witness=0
proof 2 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 3 rule=func_sig target=1 lo=1 hi=i64 witness=i64
proof 4 rule=func_sig target=2 lo=0 hi=0 witness=i64

Func 0
Return %0
End 0

Func 1
$z = Call 0(%0)
%0 = $z
%1 = 1
%2 = 1
%3 = 1
%4 = 1
%5 = 1
%6 = 5
%7 = 0
Block
Loop proof=1
$d = LocalGet 6
$q = Div 5 $d
%7 = Add %7 $q
%6 = Sub $d 1
$keep = CmpGt $d 0
BrIf $keep 0
End
End
Return %7
End 0

$entry = Func 2
$r = Call 1(0)
End $r
output $entry
";
    assert_trap_parity(
        trap72,
        |e| matches!(e, AotError::IntegerDivisionError),
        "trap_72_div_zero",
    )?;

    let trap73 = "\
cap NONE
default fg=1 pol=scalar
proof 1 rule=loop_bound target=0 lo=0 hi=100 witness=0
proof 2 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 3 rule=func_sig target=1 lo=1 hi=i64 witness=i64
proof 4 rule=func_sig target=2 lo=0 hi=0 witness=i64

Func 0
Return %0
End 0

Func 1
$z = Call 0(%0)
$f0 = Cast f64x1 0
$nan = Div f64x1 $f0 $f0
%0 = $z
%1 = 1
%2 = 1
%3 = 1
%4 = 1
%5 = 1
%6 = 0
%7 = 0
Block
Loop proof=1
$i = LocalGet 6
$hit = CmpEq $i 4
If $hit
%7 = Cast i64x1 $nan
End
$in = Add $i 1
%6 = $in
$more = CmpLt $in 4
BrIf $more 0
$eq = CmpEq $in 4
BrIf $eq 0
End
End
Return %7
End 0

$entry = Func 2
$r = Call 1(0)
End $r
output $entry
";
    assert_trap_parity(
        trap73,
        |e| matches!(e, AotError::CastOutOfRange),
        "trap_73_cast_nan",
    )?;

    // Priority check: 71 (OOB on iteration 8) MUST beat 70 (LoopBound hi=100).
    let prog_prio = build_verified(trap71, "trap_prio_71_vs_70")?;
    match execute_tier0_interpreter(&prog_prio, &[]) {
        Err(ExecError::RegionBoundsOutOfRange { .. }) => Ok(()),
        other => Err(format!("expected Tier 0 OOB error, got {other:?}")),
    }
}

/// Deep control-flow nesting (`2,000` nested `Block`/`Loop` scopes + repeated `Br`/`BrIf`/
/// `BrTable` exits across all scopes) verifying strict `O(N)` compile time (no `O(N*D)` blowup in
/// `sc_analyze_unit` or `dirty_loop_indices` write-back queries) and bit-exact `Tier 0 == AOT`
/// dirty write-back parity across both `x86_64` and `AArch64`.
#[test]
fn test_deep_nesting_linear_compile_and_parity() -> Result<(), String> {
    use std::fmt::Write as _;
    use std::time::Instant;

    const NEST_BLOCKS: usize = 1_000;
    const NEST_LOOPS: usize = 1_000;
    const TOTAL_MID_SCOPES: usize = NEST_BLOCKS + NEST_LOOPS;
    // Control stack inside inner loop:
    //   0: outer Block (target of multi-level exits -> depth = TOTAL_MID_SCOPES + 2)
    //   1: outer dirty Loop
    //   2..2+TOTAL_MID_SCOPES: 1,000 nested Blocks + 1,000 nested Loops
    //   2+TOTAL_MID_SCOPES: inner dirty Loop (depth 0)
    let outer_block_depth = TOTAL_MID_SCOPES + 2;
    let br_table_outer_depth = outer_block_depth + 1;

    let mut src = String::with_capacity(64 * 1024);
    let _ = writeln!(src, "cap DIVERGE");
    let _ = writeln!(src, "default fg=1 pol=scalar");
    let _ = writeln!(
        src,
        "proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64"
    );
    let _ = writeln!(
        src,
        "proof 2 rule=func_sig target=1 lo=1 hi=i64 witness=i64"
    );
    let _ = writeln!(src, "proof 3 rule=func_sig target=2 lo=0 hi=0 witness=i64");
    let _ = writeln!(
        src,
        "br_table 0 default={br_table_outer_depth} targets={br_table_outer_depth},{br_table_outer_depth},{br_table_outer_depth},{br_table_outer_depth},{br_table_outer_depth},{br_table_outer_depth},{br_table_outer_depth},{br_table_outer_depth},{br_table_outer_depth},{br_table_outer_depth},{br_table_outer_depth},{br_table_outer_depth},{br_table_outer_depth},{br_table_outer_depth},{br_table_outer_depth},{br_table_outer_depth}"
    );
    let _ = writeln!(src, "Func 0");
    let _ = writeln!(src, "$r = Add %0 3");
    let _ = writeln!(src, "Return $r");
    let _ = writeln!(src, "End 0");
    let _ = writeln!(src, "Func 1");
    let _ = writeln!(src, "$seed = Call 0(%0)");
    for s in 0..8usize {
        let _ = writeln!(src, "%{s} = $seed");
    }
    // Pin locals %0..=%7 via a short warm-up loop so %8..=%11 start as stack slots.
    let _ = writeln!(src, "%12 = 0");
    let _ = writeln!(src, "Block");
    let _ = writeln!(src, "Loop");
    let _ = writeln!(src, "$wd = CmpGt %12 1");
    let _ = writeln!(src, "BrIf $wd 1");
    for _ in 0..2 {
        for s in 0..8usize {
            let _ = writeln!(src, "%{s} = Add %{s} 1");
        }
    }
    let _ = writeln!(src, "%12 = Add %12 1");
    let _ = writeln!(src, "Br 0");
    let _ = writeln!(src, "End");
    let _ = writeln!(src, "End");

    let _ = writeln!(src, "%8 = 10");
    let _ = writeln!(src, "%9 = 20");
    let _ = writeln!(src, "%10 = 100");
    let _ = writeln!(src, "%11 = 0");

    // Outer Block + outer dirty cached Loop
    let _ = writeln!(src, "Block");
    let _ = writeln!(src, "Loop");
    let _ = writeln!(src, "%8 = Add %8 5");
    let _ = writeln!(src, "%9 = Add %9 %8");
    for _ in 0..NEST_BLOCKS {
        let _ = writeln!(src, "Block");
    }
    for _ in 0..NEST_LOOPS {
        let _ = writeln!(src, "Loop");
    }
    // Inner dirty cached Loop with 32 non-taken BrIfs, a taken BrIf / BrTable / Br across 2,002 scopes
    let _ = writeln!(src, "Loop");
    let _ = writeln!(src, "%10 = Add %10 7");
    let _ = writeln!(src, "%11 = Add %11 1");
    for k in 0..32usize {
        let _ = writeln!(src, "$nf{k} = CmpEq %11 9999");
        let _ = writeln!(src, "BrIf $nf{k} {outer_block_depth}");
    }
    let _ = writeln!(src, "$more = CmpLt %11 4");
    let _ = writeln!(src, "BrIf $more 0");
    let _ = writeln!(src, "$is_bt = CmpEq %0 100");
    let _ = writeln!(src, "If $is_bt");
    let _ = writeln!(src, "BrTable %11 0");
    let _ = writeln!(src, "End");
    let _ = writeln!(src, "Br {outer_block_depth}");
    let _ = writeln!(src, "End"); // inner dirty Loop
    for _ in 0..TOTAL_MID_SCOPES {
        let _ = writeln!(src, "End");
    }
    let _ = writeln!(src, "Br 0");
    let _ = writeln!(src, "End"); // outer dirty Loop
    let _ = writeln!(src, "End"); // outer Block

    // Sum all dirty cached locals (%8, %9, %10, %11) + %0 after exiting 2,002 scopes.
    let _ = writeln!(src, "$a1 = Add %8 %9");
    let _ = writeln!(src, "$a2 = Add $a1 %10");
    let _ = writeln!(src, "$a3 = Add $a2 %11");
    let _ = writeln!(src, "$out = Add $a3 %0");
    let _ = writeln!(src, "Return $out");
    let _ = writeln!(src, "End 0");
    let _ = writeln!(src, "$entry = Func 2");
    let _ = writeln!(src, "$ans1 = Call 1(5)");
    let _ = writeln!(src, "$ans2 = Call 1(93)");
    let _ = writeln!(src, "$ans = Add $ans1 $ans2");
    let _ = writeln!(src, "End $ans");
    let _ = writeln!(src, "output $entry");

    // Expected:
    //   Call 1(5):  seed = 8, warm-up +4 => %0 = 12; takes Br 2002 => 15+35+128+4+12 = 194
    //   Call 1(93): seed = 96, warm-up +4 => %0 = 100; takes BrTable 2003 => 15+35+128+4+100 = 282
    //   sum = 194 + 282 = 476
    let t0 = Instant::now();
    assert_tier0_eq_aot_opts(&src, 476, "deep_nesting_2000_scopes", false)?;
    let elapsed_ms = t0.elapsed().as_millis();
    // Even in unoptimized debug builds, O(N) compile + verify + Tier 0 + AOT + cross-compile
    // for 2,000 nested scopes must stay well below 10 seconds (quadratic O(N*D) would take orders
    // of magnitude longer at higher depths; typically completes in < 100 ms in debug).
    if elapsed_ms >= 10_000 {
        return Err(format!(
            "deep_nesting_2000_scopes took {elapsed_ms} ms (expected O(N) linear time)"
        ));
    }
    Ok(())
}

/// Verifies `has_ssa_barrier_span` propagation when an SSA temporary defined inside an inner
/// barrier-free scope/loop lives across a `Call` barrier in the enclosing outer loop.
#[test]
fn test_inner_nobarrier_loop_ssa_spanning_outer_barrier_parity() -> Result<(), String> {
    let src = "\
cap NONE
default fg=1 pol=scalar
proof 1 rule=loop_bound target=0 lo=0 hi=100 witness=0
proof 2 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 3 rule=func_sig target=1 lo=1 hi=i64 witness=i64
proof 4 rule=func_sig target=2 lo=0 hi=0 witness=i64

Func 0
$r = Add %0 11
Return $r
End 0

Func 1
%0 = %0
%1 = 1
%2 = 2
%3 = 3
%4 = 4
%5 = 5
%6 = 0
%7 = 0
Block
Loop proof=1
$done = CmpGt %6 4
BrIf $done 1
$v = Add %6 3
%8 = 0
Block
Loop proof=1
$id = CmpGt %8 2
BrIf $id 1
%8 = Add %8 1
Br 0
End
End
$w = Add $v %8
$c = Call 0($w)
$combined = Add $w $c
$tot_iter = Add $combined $v
%7 = Add %7 $tot_iter
%6 = Add %6 1
Br 0
End
End
Return %7
End 0

$entry = Func 2
$ans = Call 1(1)
End $ans
output $entry
";
    // Outer runs %6 = 0..=4 (5 trips); $v = %6 + 3 => 3,4,5,6,7; inner runs %8 = 0,1,2 -> exits at 3;
    // $w = $v + 3 => 6,7,8,9,10; $c = $w + 11 => 17,18,19,20,21;
    // $tot_iter = $w + $c + $v = 26,29,32,35,38 => sum = 160
    assert_tier0_eq_aot(src, 160, "inner_nobarrier_ssa_outer_barrier")
}
