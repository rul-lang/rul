//! Issue #129 (Item 1): 32-bit rotate right (`ror`) AOT lowering for `x86_64` and `AArch64`.
//!
//! Verifies bit-exact `Tier 0 == Native AOT` parity across:
//! - Mandatory counterexample `x = 2^32 (4294967296), k = 1` (Tier 0 = `2147483648`, 32-bit `ror`
//!   would wrongly yield `0` -> must NOT lower).
//! - All rotate amounts `k = 1..=31`, both `(ShrU | Shl)` and `(Shl | ShrU)` operand orders, and
//!   both `ShrU`-first and `Shl`-first definition orders.
//! - All `< 2^32` proof sources (`BitAnd` with constant `<= 0xFFFF_FFFF` in either operand order,
//!   `ShrU` by `32..=63`, `Cast` from `u8` and `BoolMask` to `i64`).
//! - Upper-32-bit discard chains: `BitAnd 0xFFFF_FFFF`, `BitXor -> BitAnd 0xFFFF_FFFF`, and
//!   `BitXor -> Add -> BitAnd 0xFFFF_FFFF` (SHA-256 `Sigma0`/`Sigma1`/`t1` shape).
//! - Negative safety guards: unmasked `%local`, control flow between `$x` and `BitOr`, upper 32
//!   bits observed (returned directly, `ShrU 32`, or split into an unmasked second use),
//!   non-complementary shifts, and multi-use shift operands.
//! - Emitted machine-code verification (`rorl` / `ror` on `x86_64`, `ror wD, wN, #k` on `AArch64`)
//!   via `llvm-objdump` when installed.

use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
use crate::aot::{compile_rl_to_executable_for_target, run_compiled_structured_executable};
use crate::aot::{compile_to_elf64_bytes_for_target, AotTarget};
use crate::bytecode::{ElemType, RulProgram};
use crate::engine::{execute_tier0_interpreter, RuntimeValue};
use crate::transpiler::assemble_rul;
use crate::verifier::verify_program;

static ROT_TMP_SEQ: AtomicU64 = AtomicU64::new(0);
static HAS_LLVM_OBJDUMP: OnceLock<bool> = OnceLock::new();

fn tmp_path(tag: &str, ext: &str) -> PathBuf {
    let seq = ROT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "rul_v13_rot_{tag}_{}_{seq}{ext}",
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
    let mut cmd = Command::new("llvm-objdump");
    cmd.arg(format!("--arch={arch}"))
        .arg(format!("--start-address={entry:#x}"))
        .arg("-d")
        .arg(&path);
    let output = cmd.output();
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

fn count_x86_ror32(disasm: &str) -> usize {
    disasm.lines().filter(|l| l.contains("\trorl\t$")).count()
}

fn count_a64_ror32(disasm: &str) -> usize {
    disasm.lines().filter(|l| l.contains("\tror\tw")).count()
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

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn run_native_i64(prog: &RulProgram, target: AotTarget, tag: &str) -> Result<i64, String> {
    let exe = tmp_path(tag, ".bin");
    let _rep = compile_rl_to_executable_for_target(prog, &exe, target)
        .map_err(|e| format!("{tag}: compile {target:?}: {e}"))?;
    let res = run_compiled_structured_executable(&exe, &[]);
    let _ = fs::remove_file(&exe);
    let raw = res.map_err(|e| format!("{tag}: run {target:?}: {e}"))?;
    let bytes: [u8; 8] = raw.as_slice().try_into().map_err(|e| {
        format!(
            "{tag}: expected 8-byte i64 stdout, got {} bytes ({e})",
            raw.len()
        )
    })?;
    Ok(i64::from_le_bytes(bytes))
}

struct CheckSpec<'a> {
    tag: &'a str,
    rul: &'a str,
    expected_val: Option<i64>,
    expected_ror_count: usize,
}

fn verify_case(spec: &CheckSpec<'_>) -> Result<(), String> {
    let prog = assemble_rul(spec.rul)
        .map_err(|e| format!("{}: assemble failed: {e}\n{}", spec.tag, spec.rul))?;
    verify_program(&prog).map_err(|e| format!("{}: verify failed: {e}", spec.tag))?;

    let tier0 = eval_tier0_i64(&prog, spec.tag)?;
    if let Some(want) = spec.expected_val {
        if tier0 != want {
            return Err(format!(
                "{}: tier0 mismatch: got {tier0} ({tier0:#018x}), want {want} ({want:#018x})",
                spec.tag
            ));
        }
    }

    // x86_64 codegen + machine-code inspection + native execution on x86_64 Linux.
    let (x86_elf, _x86_rep) = compile_to_elf64_bytes_for_target(&prog, AotTarget::X86_64Linux)
        .map_err(|e| format!("{}: x86_64 compile failed: {e}", spec.tag))?;
    if has_llvm_objdump() {
        let dis = disassemble_elf(&x86_elf, "x86_64", &format!("{}_x86", spec.tag))?;
        let got = count_x86_ror32(&dis);
        if got != spec.expected_ror_count {
            return Err(format!(
                "{}: x86_64 rorl count mismatch: got {got}, want {}",
                spec.tag, spec.expected_ror_count
            ));
        }
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let aot_val = run_native_i64(&prog, AotTarget::X86_64Linux, &format!("{}_x86", spec.tag))?;
        if aot_val != tier0 {
            return Err(format!(
                "{}: x86_64 AOT != Tier 0: aot={aot_val:#018x}, tier0={tier0:#018x}",
                spec.tag
            ));
        }
    }

    // AArch64 codegen + machine-code inspection + native execution on AArch64 Linux.
    let (a64_elf, _a64_rep) = compile_to_elf64_bytes_for_target(&prog, AotTarget::AArch64Linux)
        .map_err(|e| format!("{}: aarch64 compile failed: {e}", spec.tag))?;
    if has_llvm_objdump() {
        let dis = disassemble_elf(&a64_elf, "aarch64", &format!("{}_a64", spec.tag))?;
        let got = count_a64_ror32(&dis);
        if got != spec.expected_ror_count {
            return Err(format!(
                "{}: aarch64 ror w count mismatch: got {got}, want {}",
                spec.tag, spec.expected_ror_count
            ));
        }
    }
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    {
        let aot_val = run_native_i64(&prog, AotTarget::AArch64Linux, &format!("{}_a64", spec.tag))?;
        if aot_val != tier0 {
            return Err(format!(
                "{}: aarch64 AOT != Tier 0: aot={aot_val:#018x}, tier0={tier0:#018x}",
                spec.tag
            ));
        }
    }

    Ok(())
}

/// Builds a two-function program: func 0 takes 1 `i64` param (`local 0`) with `body` returning
/// `$ret`, and func 1 calls func 0 on `arg` and returns the result.
fn wrap_unary_func(body: &str, arg: i64) -> String {
    format!(
        "proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64\n\
         proof 2 rule=func_sig target=1 lo=0 hi=0 witness=i64\n\
         node $f0 = Func i64x1 a=0 b=0\n\
         {body}\n\
         node $f0_ret = Return i64x1 a=$ret b=0\n\
         node $f0_end = End i64x1 a=0 b=0\n\
         node $f1 = Func i64x1 a=1 b=0\n\
         node $arg = ConstI64 i64x1 const_i64={arg}\n\
         node $call = Call i64x1 a=0 b=$arg c=none\n\
         node $f1_ret = Return i64x1 a=$call b=0\n\
         node $f1_end = End i64x1 a=0 b=0\n\
         output $f1\n"
    )
}

#[test]
fn counterexample_2_pow_32_k1_must_not_mislower() -> Result<(), String> {
    // Mandatory counterexample: x = 2^32 (4294967296), k = 1.
    // Tier 0 computes ((x >> 1) | (x << 31)) & 0xFFFFFFFF = 2147483648 (0x8000_0000).
    // A 32-bit `ror` on x would truncate x to 0 and wrongly produce 0.
    let via_param = wrap_unary_func(
        "node $x = LocalGet i64x1 a=0\n\
         node $c1 = ConstI64 i64x1 const_i64=1\n\
         node $c31 = ConstI64 i64x1 const_i64=31\n\
         node $mask = ConstI64 i64x1 const_i64=4294967295\n\
         node $r = ShrU i64x1 a=$x b=$c1\n\
         node $l = Shl i64x1 a=$x b=$c31\n\
         node $o = BitOr i64x1 a=$r b=$l\n\
         node $ret = BitAnd i64x1 a=$o b=$mask",
        4_294_967_296,
    );
    verify_case(&CheckSpec {
        tag: "counterexample_param_2pow32_k1",
        rul: &via_param,
        expected_val: Some(2_147_483_648),
        expected_ror_count: 0,
    })?;

    // Same counterexample with a direct ConstI64(2^32) (also >= 2^32, must not lower).
    let via_const = "proof 1 rule=func_sig target=0 lo=0 hi=0 witness=i64\n\
         node $f0 = Func i64x1 a=0 b=0\n\
         node $x = ConstI64 i64x1 const_i64=4294967296\n\
         node $c1 = ConstI64 i64x1 const_i64=1\n\
         node $c31 = ConstI64 i64x1 const_i64=31\n\
         node $mask = ConstI64 i64x1 const_i64=4294967295\n\
         node $r = ShrU i64x1 a=$x b=$c1\n\
         node $l = Shl i64x1 a=$x b=$c31\n\
         node $o = BitOr i64x1 a=$r b=$l\n\
         node $ret = BitAnd i64x1 a=$o b=$mask\n\
         node $r0 = Return i64x1 a=$ret b=0\n\
         node $e0 = End i64x1 a=0 b=0\n\
         output $f0\n";
    verify_case(&CheckSpec {
        tag: "counterexample_const_2pow32_k1",
        rul: via_const,
        expected_val: Some(2_147_483_648),
        expected_ror_count: 0,
    })?;

    Ok(())
}

#[test]
fn all_k_1_to_31_and_operand_orders_differential() -> Result<(), String> {
    // Emit all 31 rotate amounts k=1..=31 in one program, alternating:
    // - (ShrU | Shl) vs (Shl | ShrU) operand order to BitOr
    // - ShrU defined before Shl vs Shl defined before ShrU
    // Combine via rolling Add/BitXor across multiple tricky 64-bit inputs so any single bit
    // mismatch on any k causes a test failure.
    let mut rul = String::from(
        "proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64\n\
         proof 2 rule=func_sig target=1 lo=0 hi=0 witness=i64\n\
         node $f0 = Func i64x1 a=0 b=0\n\
         node $p = LocalGet i64x1 a=0\n\
         node $mask = ConstI64 i64x1 const_i64=4294967295\n\
         node $x = BitAnd i64x1 a=$p b=$mask\n\
         node $acc0 = ConstI64 i64x1 const_i64=0\n",
    );
    for k in 1u32..=31 {
        let m = 32 - k;
        let _ = writeln!(rul, "node $ck{k} = ConstI64 i64x1 const_i64={k}");
        let _ = writeln!(rul, "node $cm{k} = ConstI64 i64x1 const_i64={m}");
        if k % 2 == 1 {
            let _ = writeln!(rul, "node $r{k} = ShrU i64x1 a=$x b=$ck{k}");
            let _ = writeln!(rul, "node $l{k} = Shl i64x1 a=$x b=$cm{k}");
        } else {
            // Shl defined BEFORE ShrU.
            let _ = writeln!(rul, "node $l{k} = Shl i64x1 a=$x b=$cm{k}");
            let _ = writeln!(rul, "node $r{k} = ShrU i64x1 a=$x b=$ck{k}");
        }
        if k % 3 == 0 {
            // (Shl | ShrU) order in BitOr.
            let _ = writeln!(rul, "node $o{k} = BitOr i64x1 a=$l{k} b=$r{k}");
        } else {
            // (ShrU | Shl) order in BitOr.
            let _ = writeln!(rul, "node $o{k} = BitOr i64x1 a=$r{k} b=$l{k}");
        }
        let _ = writeln!(rul, "node $m{k} = BitAnd i64x1 a=$o{k} b=$mask");
        let prev = k - 1;
        let _ = writeln!(rul, "node $step{k} = Add i64x1 a=$acc{prev} b=$m{k}");
        let _ = writeln!(rul, "node $acc{k} = BitXor i64x1 a=$step{k} b=$ck{k}");
    }
    rul.push_str(
        "node $f0_ret = Return i64x1 a=$acc31 b=0\n\
         node $f0_end = End i64x1 a=0 b=0\n\
         node $f1 = Func i64x1 a=1 b=0\n",
    );
    let inputs: &[i64] = &[
        0,
        1,
        -1,
        0x1_DEAD_BEEF_i64,
        0x7FFF_FFFF_8000_0001_i64,
        0x1234_5678_9ABC_DEF0_i64,
    ];
    rul.push_str("node $tot0 = ConstI64 i64x1 const_i64=0\n");
    for (i, &inp) in inputs.iter().enumerate() {
        let idx = i + 1;
        let _ = writeln!(rul, "node $in{idx} = ConstI64 i64x1 const_i64={inp}");
        let _ = writeln!(rul, "node $c{idx} = Call i64x1 a=0 b=$in{idx} c=none");
        let _ = writeln!(rul, "node $tot{idx} = Add i64x1 a=$tot{i} b=$c{idx}");
    }
    let last = inputs.len();
    let _ = writeln!(
        rul,
        "node $f1_ret = Return i64x1 a=$tot{last} b=0\n\
         node $f1_end = End i64x1 a=0 b=0\n\
         output $f1"
    );

    verify_case(&CheckSpec {
        tag: "all_k_1_to_31_and_orders",
        rul: &rul,
        expected_val: None,
        expected_ror_count: 31,
    })
}

#[test]
fn all_below_2_32_proof_sources_lower() -> Result<(), String> {
    // 1. BitAnd with mask on LHS (`BitAnd mask %p`) and mask < 2^32 (`0x00FF_FFFF`).
    let bitand_lhs = wrap_unary_func(
        "node $p = LocalGet i64x1 a=0\n\
         node $m24 = ConstI64 i64x1 const_i64=16777215\n\
         node $x = BitAnd i64x1 a=$m24 b=$p\n\
         node $c7 = ConstI64 i64x1 const_i64=7\n\
         node $c25 = ConstI64 i64x1 const_i64=25\n\
         node $mask = ConstI64 i64x1 const_i64=4294967295\n\
         node $r = ShrU i64x1 a=$x b=$c7\n\
         node $l = Shl i64x1 a=$x b=$c25\n\
         node $o = BitOr i64x1 a=$l b=$r\n\
         node $ret = BitAnd i64x1 a=$mask b=$o",
        -0x1234_5678_i64,
    );
    let low24 = u32::try_from((-0x1234_5678_i64).cast_unsigned() & 0x00FF_FFFF)
        .map_err(|e| format!("low24: {e}"))?;
    verify_case(&CheckSpec {
        tag: "proof_bitand_lhs_small_mask",
        rul: &bitand_lhs,
        expected_val: Some(i64::from(low24.rotate_right(7))),
        expected_ror_count: 1,
    })?;

    // 2. ShrU with shift >= 32 (e.g. 32).
    let shru_32 = wrap_unary_func(
        "node $p = LocalGet i64x1 a=0\n\
         node $c32 = ConstI64 i64x1 const_i64=32\n\
         node $x = ShrU i64x1 a=$p b=$c32\n\
         node $c13 = ConstI64 i64x1 const_i64=13\n\
         node $c19 = ConstI64 i64x1 const_i64=19\n\
         node $mask = ConstI64 i64x1 const_i64=4294967295\n\
         node $r = ShrU i64x1 a=$x b=$c13\n\
         node $l = Shl i64x1 a=$x b=$c19\n\
         node $o = BitOr i64x1 a=$r b=$l\n\
         node $ret = BitAnd i64x1 a=$o b=$mask",
        0x55AA_F00D_1234_5678_i64,
    );
    verify_case(&CheckSpec {
        tag: "proof_shru_32",
        rul: &shru_32,
        expected_val: Some(i64::from(0x55AA_F00D_u32.rotate_right(13))),
        expected_ror_count: 1,
    })?;

    // 3. Cast from u8 -> i64 and Cast from BoolMask -> i64.
    let cast_u8_bool = wrap_unary_func(
        "node $p = LocalGet i64x1 a=0\n\
         node $u8v = Cast u8x1 a=$p\n\
         node $xu = Cast i64x1 a=$u8v\n\
         node $c5 = ConstI64 i64x1 const_i64=5\n\
         node $c27 = ConstI64 i64x1 const_i64=27\n\
         node $mask = ConstI64 i64x1 const_i64=4294967295\n\
         node $ru = ShrU i64x1 a=$xu b=$c5\n\
         node $lu = Shl i64x1 a=$xu b=$c27\n\
         node $ou = BitOr i64x1 a=$ru b=$lu\n\
         node $z = ConstI64 i64x1 const_i64=0\n\
         node $cmp = CmpGt maskx1 a=$p b=$z\n\
         node $xb = Cast i64x1 a=$cmp\n\
         node $rb = ShrU i64x1 a=$xb b=$c5\n\
         node $lb = Shl i64x1 a=$xb b=$c27\n\
         node $ob = BitOr i64x1 a=$rb b=$lb\n\
         node $xr = BitXor i64x1 a=$ou b=$ob\n\
         node $ret = BitAnd i64x1 a=$xr b=$mask",
        0x1234_56AB_i64,
    );
    let want_u8_bool = i64::from(0xAB_u32.rotate_right(5) ^ 1_u32.rotate_right(5));
    verify_case(&CheckSpec {
        tag: "proof_cast_u8_and_bool",
        rul: &cast_u8_bool,
        expected_val: Some(want_u8_bool),
        expected_ror_count: 2,
    })?;

    Ok(())
}

#[test]
fn sha256_sigma_bitxor_and_add_chains_lower() -> Result<(), String> {
    // SHA-256 Sigma0(a) = rotr32(a,2) ^ rotr32(a,13) ^ rotr32(a,22)
    // SHA-256 t1 = (h + (rotr32(e,6) ^ rotr32(e,11) ^ rotr32(e,25))) & 0xFFFFFFFF
    let rul = "proof 1 rule=func_sig target=0 lo=2 hi=i64,i64 witness=i64\n\
         proof 2 rule=func_sig target=1 lo=0 hi=0 witness=i64\n\
         node $f0 = Func i64x1 a=0 b=0\n\
         node $p0 = LocalGet i64x1 a=0\n\
         node $p1 = LocalGet i64x1 a=1\n\
         node $mask = ConstI64 i64x1 const_i64=4294967295\n\
         node $a = BitAnd i64x1 a=$p0 b=$mask\n\
         node $e = BitAnd i64x1 a=$p1 b=$mask\n\
         node $c2 = ConstI64 i64x1 const_i64=2\n\
         node $c30 = ConstI64 i64x1 const_i64=30\n\
         node $c13 = ConstI64 i64x1 const_i64=13\n\
         node $c19 = ConstI64 i64x1 const_i64=19\n\
         node $c22 = ConstI64 i64x1 const_i64=22\n\
         node $c10 = ConstI64 i64x1 const_i64=10\n\
         node $a_r2 = ShrU i64x1 a=$a b=$c2\n\
         node $a_l30 = Shl i64x1 a=$a b=$c30\n\
         node $a_o2 = BitOr i64x1 a=$a_r2 b=$a_l30\n\
         node $a_r13 = ShrU i64x1 a=$a b=$c13\n\
         node $a_l19 = Shl i64x1 a=$a b=$c19\n\
         node $a_o13 = BitOr i64x1 a=$a_r13 b=$a_l19\n\
         node $a_r22 = ShrU i64x1 a=$a b=$c22\n\
         node $a_l10 = Shl i64x1 a=$a b=$c10\n\
         node $a_o22 = BitOr i64x1 a=$a_r22 b=$a_l10\n\
         node $s0_a = BitXor i64x1 a=$a_o2 b=$a_o13\n\
         node $s0_b = BitXor i64x1 a=$s0_a b=$a_o22\n\
         node $s0 = BitAnd i64x1 a=$s0_b b=$mask\n\
         node $c6 = ConstI64 i64x1 const_i64=6\n\
         node $c26 = ConstI64 i64x1 const_i64=26\n\
         node $c11 = ConstI64 i64x1 const_i64=11\n\
         node $c21 = ConstI64 i64x1 const_i64=21\n\
         node $c25 = ConstI64 i64x1 const_i64=25\n\
         node $c7 = ConstI64 i64x1 const_i64=7\n\
         node $e_r6 = ShrU i64x1 a=$e b=$c6\n\
         node $e_l26 = Shl i64x1 a=$e b=$c26\n\
         node $e_o6 = BitOr i64x1 a=$e_r6 b=$e_l26\n\
         node $e_r11 = ShrU i64x1 a=$e b=$c11\n\
         node $e_l21 = Shl i64x1 a=$e b=$c21\n\
         node $e_o11 = BitOr i64x1 a=$e_r11 b=$e_l21\n\
         node $e_r25 = ShrU i64x1 a=$e b=$c25\n\
         node $e_l7 = Shl i64x1 a=$e b=$c7\n\
         node $e_o25 = BitOr i64x1 a=$e_r25 b=$e_l7\n\
         node $s1_a = BitXor i64x1 a=$e_o6 b=$e_o11\n\
         node $s1 = BitXor i64x1 a=$s1_a b=$e_o25\n\
         node $sum = Add i64x1 a=$s0 b=$s1\n\
         node $res = BitAnd i64x1 a=$sum b=$mask\n\
         node $ret0 = Return i64x1 a=$res b=0\n\
         node $end0 = End i64x1 a=0 b=0\n\
         node $f1 = Func i64x1 a=1 b=0\n\
         node $va = ConstI64 i64x1 const_i64=7456514042\n\
         node $ve = ConstI64 i64x1 const_i64=1234567890123\n\
         node $call = Call i64x1 a=0 b=$va c=$ve\n\
         node $ret1 = Return i64x1 a=$call b=0\n\
         node $end1 = End i64x1 a=0 b=0\n\
         output $f1\n";

    let a = u32::try_from(7_456_514_042_u64 & 0xFFFF_FFFF).map_err(|e| format!("a: {e}"))?;
    let e = u32::try_from(1_234_567_890_123_u64 & 0xFFFF_FFFF).map_err(|e| format!("e: {e}"))?;
    let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
    let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
    let want = i64::from(s0.wrapping_add(s1));

    verify_case(&CheckSpec {
        tag: "sha256_sigma_bitxor_add",
        rul,
        expected_val: Some(want),
        expected_ror_count: 6,
    })
}

#[test]
fn negative_guards_never_lower() -> Result<(), String> {
    // 1. Reading %local even after a prior LocalSet of a masked value is NOT a proof.
    let via_local = wrap_unary_func(
        "node $p = LocalGet i64x1 a=0\n\
         node $mask = ConstI64 i64x1 const_i64=4294967295\n\
         node $masked = BitAnd i64x1 a=$p b=$mask\n\
         node $set = LocalSet i64x1 a=1 b=$masked\n\
         node $x = LocalGet i64x1 a=1\n\
         node $c6 = ConstI64 i64x1 const_i64=6\n\
         node $c26 = ConstI64 i64x1 const_i64=26\n\
         node $r = ShrU i64x1 a=$x b=$c6\n\
         node $l = Shl i64x1 a=$x b=$c26\n\
         node $o = BitOr i64x1 a=$r b=$l\n\
         node $ret = BitAnd i64x1 a=$o b=$mask",
        0x1_ABCD_EF01_i64,
    );
    verify_case(&CheckSpec {
        tag: "neg_local_no_proof",
        rul: &via_local,
        expected_val: Some(i64::from(0xABCD_EF01_u32.rotate_right(6))),
        expected_ror_count: 0,
    })?;

    // 2. Control-flow opcode (Block/End) between `$x` definition and `BitOr`.
    let ctrl_between = wrap_unary_func(
        "node $p = LocalGet i64x1 a=0\n\
         node $mask = ConstI64 i64x1 const_i64=4294967295\n\
         node $x = BitAnd i64x1 a=$p b=$mask\n\
         node $blk = Block i64x1 a=0 b=0\n\
         node $blk_end = End i64x1 a=0 b=0\n\
         node $c6 = ConstI64 i64x1 const_i64=6\n\
         node $c26 = ConstI64 i64x1 const_i64=26\n\
         node $r = ShrU i64x1 a=$x b=$c6\n\
         node $l = Shl i64x1 a=$x b=$c26\n\
         node $o = BitOr i64x1 a=$r b=$l\n\
         node $ret = BitAnd i64x1 a=$o b=$mask",
        0xDEAD_BEEF_i64,
    );
    verify_case(&CheckSpec {
        tag: "neg_control_between",
        rul: &ctrl_between,
        expected_val: Some(i64::from(0xDEAD_BEEF_u32.rotate_right(6))),
        expected_ror_count: 0,
    })?;

    // 3. Upper 32 bits of `$o` directly observed (returned without BitAnd 0xFFFFFFFF).
    let high_bits_returned = wrap_unary_func(
        "node $p = LocalGet i64x1 a=0\n\
         node $mask = ConstI64 i64x1 const_i64=4294967295\n\
         node $x = BitAnd i64x1 a=$p b=$mask\n\
         node $c6 = ConstI64 i64x1 const_i64=6\n\
         node $c26 = ConstI64 i64x1 const_i64=26\n\
         node $r = ShrU i64x1 a=$x b=$c6\n\
         node $l = Shl i64x1 a=$x b=$c26\n\
         node $ret = BitOr i64x1 a=$r b=$l",
        0xDEAD_BEEF_i64,
    );
    let raw_x = 0xDEAD_BEEF_u64;
    let expected_unmasked_u64 = (raw_x >> 6) | (raw_x << 26);
    let expected_unmasked = expected_unmasked_u64.cast_signed();
    verify_case(&CheckSpec {
        tag: "neg_high_bits_returned",
        rul: &high_bits_returned,
        expected_val: Some(expected_unmasked),
        expected_ror_count: 0,
    })?;

    // 4. Upper 32 bits of `$o` observed via a second use (one masked, one ShrU 32).
    let high_bits_second_use = wrap_unary_func(
        "node $p = LocalGet i64x1 a=0\n\
         node $mask = ConstI64 i64x1 const_i64=4294967295\n\
         node $x = BitAnd i64x1 a=$p b=$mask\n\
         node $c6 = ConstI64 i64x1 const_i64=6\n\
         node $c26 = ConstI64 i64x1 const_i64=26\n\
         node $c32 = ConstI64 i64x1 const_i64=32\n\
         node $r = ShrU i64x1 a=$x b=$c6\n\
         node $l = Shl i64x1 a=$x b=$c26\n\
         node $o = BitOr i64x1 a=$r b=$l\n\
         node $lo = BitAnd i64x1 a=$o b=$mask\n\
         node $hi = ShrU i64x1 a=$o b=$c32\n\
         node $ret = BitXor i64x1 a=$lo b=$hi",
        0xDEAD_BEEF_i64,
    );
    let expected_split =
        ((expected_unmasked_u64 & 0xFFFF_FFFF) ^ (expected_unmasked_u64 >> 32)).cast_signed();
    verify_case(&CheckSpec {
        tag: "neg_high_bits_second_use",
        rul: &high_bits_second_use,
        expected_val: Some(expected_split),
        expected_ror_count: 0,
    })?;

    // 5. Non-complementary shifts (k=6, m=25 -> 6 + 25 = 31 != 32).
    let bad_sum = wrap_unary_func(
        "node $p = LocalGet i64x1 a=0\n\
         node $mask = ConstI64 i64x1 const_i64=4294967295\n\
         node $x = BitAnd i64x1 a=$p b=$mask\n\
         node $c6 = ConstI64 i64x1 const_i64=6\n\
         node $c25 = ConstI64 i64x1 const_i64=25\n\
         node $r = ShrU i64x1 a=$x b=$c6\n\
         node $l = Shl i64x1 a=$x b=$c25\n\
         node $o = BitOr i64x1 a=$r b=$l\n\
         node $ret = BitAnd i64x1 a=$o b=$mask",
        0xDEAD_BEEF_i64,
    );
    verify_case(&CheckSpec {
        tag: "neg_non_complementary_shifts",
        rul: &bad_sum,
        expected_val: None,
        expected_ror_count: 0,
    })?;

    // 6. ShrU used more than once -> must not lower.
    let multi_use_shr = wrap_unary_func(
        "node $p = LocalGet i64x1 a=0\n\
         node $mask = ConstI64 i64x1 const_i64=4294967295\n\
         node $x = BitAnd i64x1 a=$p b=$mask\n\
         node $c6 = ConstI64 i64x1 const_i64=6\n\
         node $c26 = ConstI64 i64x1 const_i64=26\n\
         node $r = ShrU i64x1 a=$x b=$c6\n\
         node $l = Shl i64x1 a=$x b=$c26\n\
         node $o = BitOr i64x1 a=$r b=$l\n\
         node $xr = BitXor i64x1 a=$o b=$r\n\
         node $ret = BitAnd i64x1 a=$xr b=$mask",
        0xDEAD_BEEF_i64,
    );
    verify_case(&CheckSpec {
        tag: "neg_multi_use_shr",
        rul: &multi_use_shr,
        expected_val: None,
        expected_ror_count: 0,
    })?;

    Ok(())
}
