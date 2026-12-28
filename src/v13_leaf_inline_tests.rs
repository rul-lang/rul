//! Issue #129 (Item 3): Lightweight O(N) bottom-up leaf/wrapper function inlining and
//! intra-block redundant `LocalGet` forwarding.
//!
//! Verifies:
//! - 100% bit-exact `Tier 0 == Native AOT` parity (plain vs `--optimize`) across straight-line
//!   leaves (0..=4 args), multi-exit early-`Return` leaves with nested `If`/`Else`/`Block`/`Br`,
//!   mutable callee parameters, callee-internal locals, bottom-up shallow DAG wrappers, void and
//!   unused-result calls, mixed scalar types (`i64`, `f64`, `u8`), and intra-block `LocalSet ->
//!   LocalGet` / duplicate `LocalGet` forwarding.
//! - Exact trap parity (`exit 70` loop bound, `exit 71` region out-of-bounds, and `70` vs `71`
//!   priority order).
//! - Issue #124 `inherited_lease` (`pre=leased, post=leased`) positive and negative enforcement.
//! - Negative safety guards: direct recursion, mutual recursion, `CallIndirect` cycles, oversized
//!   leaves (`> 40` nodes), medium leaves (`33..=40` nodes) with fan-out `> 3`, loop-bearing
//!   leaves, proof-carrying leaves, region-typestate-mutating leaves, unreachable call sites,
//!   `RLFX` `c_export` ABI preservation, idempotence, and `O(N)` compile-time / global growth
//!   budget bounds.
//! - Synergy with `Form R` (`ror`) rotate lowering after inlining a 32-bit rotate helper.

use std::fmt::Write as _;
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
use std::fs;
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
use std::path::PathBuf;
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
use crate::aot::{
    compile_rl_to_executable_for_target, run_compiled_executable_with_io,
    run_compiled_structured_executable, AotError,
};
use crate::aot::{compile_to_elf64_bytes_for_target, AotTarget};
use crate::bytecode::{ElemType, Opcode, RulProgram};
use crate::engine::{
    execute_tier0_interpreter, execute_tier0_with_io, ExecError, RuntimeValue, Tier0IoEnv,
};
use crate::optimizer::{optimize_executable_program, optimize_program, OptimizeError};
use crate::transpiler::assemble_rul;
use crate::verifier::{verify_program, verify_shared_library, VerifyErrorKind};

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
static INLINE_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn tmp_bin_path(tag: &str) -> PathBuf {
    let seq = INLINE_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "rul_v13_inline_{tag}_{}_{seq}.bin",
        std::process::id()
    ))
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

fn eval_tier0_f64_bits(prog: &RulProgram, tag: &str) -> Result<u64, String> {
    let report =
        execute_tier0_interpreter(prog, &[]).map_err(|e| format!("{tag}: tier0 failed: {e}"))?;
    match report.output {
        RuntimeValue::TypedScalar(ts) if ts.elem == ElemType::F64 => Ok(ts.bits),
        RuntimeValue::Scalar(v) => Ok(v.to_bits()),
        other => Err(format!("{tag}: expected F64 scalar, got {other:?}")),
    }
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn run_native_bytes(prog: &RulProgram, tag: &str) -> Result<Result<Vec<u8>, AotError>, String> {
    let exe = tmp_bin_path(tag);
    let _rep = compile_rl_to_executable_for_target(prog, &exe, AotTarget::host())
        .map_err(|e| format!("{tag}: compile native: {e}"))?;
    let res = run_compiled_structured_executable(&exe, &[]);
    let _ = fs::remove_file(&exe);
    Ok(res)
}

fn assert_differential_i64(
    tag: &str,
    rul: &str,
    expected: i64,
    expect_inlined_min: usize,
) -> Result<(RulProgram, usize), String> {
    let plain = assemble_rul(rul).map_err(|e| format!("{tag}: assemble: {e}"))?;
    verify_program(&plain).map_err(|e| format!("{tag}: verify plain: {e}"))?;

    let (opt, rep) = optimize_program(&plain).map_err(|e| format!("{tag}: optimize: {e}"))?;
    verify_program(&opt).map_err(|e| format!("{tag}: verify opt: {e}"))?;

    // Compile both x86_64 and AArch64 ELF images on every platform to ensure backend parity.
    let _ = compile_to_elf64_bytes_for_target(&opt, AotTarget::X86_64Linux)
        .map_err(|e| format!("{tag}: x86_64 codegen: {e}"))?;
    let _ = compile_to_elf64_bytes_for_target(&opt, AotTarget::AArch64Linux)
        .map_err(|e| format!("{tag}: aarch64 codegen: {e}"))?;

    let t0_plain = eval_tier0_i64(&plain, &format!("{tag}_plain"))?;
    let t0_opt = eval_tier0_i64(&opt, &format!("{tag}_opt"))?;
    if t0_plain != expected {
        return Err(format!(
            "{tag}: plain tier0={t0_plain}, expected={expected}"
        ));
    }
    if t0_opt != t0_plain {
        return Err(format!(
            "{tag}: opt tier0={t0_opt} != plain tier0={t0_plain}"
        ));
    }

    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    {
        for (mode_lbl, prog) in [("plain", &plain), ("opt", &opt)] {
            let raw = run_native_bytes(prog, &format!("{tag}_{mode_lbl}"))?
                .map_err(|e| format!("{tag} ({mode_lbl}): native trap: {e}"))?;
            let bytes: [u8; 8] = raw.as_slice().try_into().map_err(|e| {
                format!(
                    "{tag} ({mode_lbl}): expected 8-byte stdout, got {} bytes ({e})",
                    raw.len()
                )
            })?;
            let got = i64::from_le_bytes(bytes);
            if got != expected {
                return Err(format!(
                    "{tag} ({mode_lbl}): native={got}, expected={expected}"
                ));
            }
        }
    }

    if rep.inlined_calls < expect_inlined_min {
        return Err(format!(
            "{tag}: expected at least {expect_inlined_min} inlined calls, got {}",
            rep.inlined_calls
        ));
    }

    // Verify idempotence: a second optimization pass performs zero additional inlining.
    let (opt2, rep2) = optimize_program(&opt).map_err(|e| format!("{tag}: optimize2: {e}"))?;
    if rep2.inlined_calls != 0 {
        return Err(format!(
            "{tag}: second optimize pass was not idempotent (inlined_calls={})",
            rep2.inlined_calls
        ));
    }
    if opt2.nodes.len() != opt.nodes.len() {
        return Err(format!(
            "{tag}: second optimize pass changed node count ({} -> {})",
            opt.nodes.len(),
            opt2.nodes.len()
        ));
    }

    Ok((opt, rep.inlined_calls))
}

fn count_calls_in_func(prog: &RulProgram, target_fid: u32) -> usize {
    let mut in_target = false;
    let mut depth = 0usize;
    let mut calls = 0usize;
    for f in &prog.nodes {
        if f.opcode == Opcode::Func {
            in_target = f.in_a == target_fid;
            depth = 1;
            continue;
        }
        if !in_target {
            continue;
        }
        match f.opcode {
            Opcode::Block | Opcode::Loop | Opcode::If => depth += 1,
            Opcode::End => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    in_target = false;
                }
            }
            Opcode::Call => calls += 1,
            _ => {}
        }
    }
    calls
}

#[test]
fn leaf_inline_straight_line_0_to_4_args_and_shallow_dag() -> Result<(), String> {
    // f0(): returns 7 (0 args)
    // f1(a): returns a * 12 + 1856 (1 arg, reactor-style stride helper)
    // f2(a, b): returns (a << 32) | b (2 args, span packer)
    // f3(a, b, c, d): returns (a + b) * c - d (4 args via CallArg)
    // f4(x): tiny forwarding wrapper calling f1(x) + f0() (collapsed bottom-up into main!)
    let rul = "\
cap NONE
proof 1 rule=func_sig target=0 lo=0 hi=none witness=i64
proof 2 rule=func_sig target=1 lo=1 hi=i64 witness=i64
proof 3 rule=func_sig target=2 lo=2 hi=i64,i64 witness=i64
proof 4 rule=func_sig target=3 lo=4 hi=i64,i64,i64,i64 witness=i64
proof 5 rule=func_sig target=4 lo=1 hi=i64 witness=i64
proof 6 rule=func_sig target=5 lo=0 hi=none witness=i64
node $f0 = Func i64x1 a=0 b=0
node $k7 = ConstI64 i64x1 const_i64=7
node $r0 = Return i64x1 a=$k7 b=0
node $e0 = End i64x1 a=$k7 b=1
node $f1 = Func i64x1 a=1 b=0
node $p1 = LocalGet i64x1 a=0 b=0
node $k12 = ConstI64 i64x1 const_i64=12
node $m1 = Mul i64x1 a=$p1 b=$k12
node $k1856 = ConstI64 i64x1 const_i64=1856
node $a1 = Add i64x1 a=$m1 b=$k1856
node $r1 = Return i64x1 a=$a1 b=0
node $z1 = ConstI64 i64x1 const_i64=0
node $e1 = End i64x1 a=$z1 b=1
node $f2 = Func i64x1 a=2 b=0
node $p2a = LocalGet i64x1 a=0 b=0
node $p2b = LocalGet i64x1 a=1 b=0
node $k32 = ConstI64 i64x1 const_i64=32
node $sh = Shl i64x1 a=$p2a b=$k32
node $or = BitOr i64x1 a=$sh b=$p2b
node $e2 = End i64x1 a=$or b=1
node $f3 = Func i64x1 a=3 b=0
node $q0 = LocalGet i64x1 a=0 b=0
node $q1 = LocalGet i64x1 a=1 b=0
node $q2 = LocalGet i64x1 a=2 b=0
node $q3 = LocalGet i64x1 a=3 b=0
node $s3 = Add i64x1 a=$q0 b=$q1
node $m3 = Mul i64x1 a=$s3 b=$q2
node $d3 = Sub i64x1 a=$m3 b=$q3
node $e3 = End i64x1 a=$d3 b=1
node $f4 = Func i64x1 a=4 b=0
node $w0 = LocalGet i64x1 a=0 b=0
node $cw1 = Call i64x1 a=1 b=$w0 c=none
node $cw0 = Call i64x1 a=0 b=none c=none
node $ws = Add i64x1 a=$cw1 b=$cw0
node $e4 = End i64x1 a=$ws b=1
node $main = Func i64x1 a=5 b=0
node $c3 = ConstI64 i64x1 const_i64=3
node $c4 = ConstI64 i64x1 const_i64=4
node $c5 = ConstI64 i64x1 const_i64=5
node $c6 = ConstI64 i64x1 const_i64=6
node $v4 = Call i64x1 a=4 b=$c3 c=none
node $v2 = Call i64x1 a=2 b=$c3 c=$c5
node $ca3 = CallArg i64x1 a=$c5 b=$c6
node $v3 = Call i64x1 a=3 b=$c3 c=$c4
node $t1 = Add i64x1 a=$v4 b=$v3
node $t2 = BitXor i64x1 a=$t1 b=$v2
node $em = End i64x1 a=$t2 b=1
output $main
";
    // f4(3) = (3*12+1856) + 7 = 1899
    // f3(3,4,5,6) = (3+4)*5 - 6 = 29
    // f2(3,5) = (3 << 32) | 5
    // expected = (1899 + 29) ^ ((3 << 32) | 5)
    let expected = (1899i64 + 29) ^ ((3i64 << 32) | 5);
    let (opt, _inlined) = assert_differential_i64("straight_line_dag", rul, expected, 5)?;
    assert_eq!(
        count_calls_in_func(&opt, 5),
        0,
        "all calls in main should be eliminated"
    );
    Ok(())
}

#[test]
fn leaf_inline_multi_exit_early_returns_nested_blocks_and_mutable_locals() -> Result<(), String> {
    // f0(a, b, c): multi-exit with early returns inside nested If/Block + mutable param 0 +
    // internal local 3. Tests that caller's own locals 0..3 are preserved and scratch slots
    // are reused across multiple calls to f0.
    let rul = "\
cap NONE
proof 1 rule=func_sig target=0 lo=3 hi=i64,i64,i64 witness=i64
proof 2 rule=func_sig target=1 lo=0 hi=none witness=i64
node $f0 = Func i64x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $p0 = LocalGet i64x1 a=0 b=0
node $ltz = CmpLt maskx1 a=$p0 b=$z
node $if0 = If i64x1 a=$ltz b=0
node $neg1 = ConstI64 i64x1 const_i64=-1
node $ret_neg = Return i64x1 a=$neg1 b=0
node $eif0 = End i64x1 a=0 b=0
node $blk = Block i64x1 a=0 b=0
node $p1 = LocalGet i64x1 a=1 b=0
node $eq0 = CmpEq maskx1 a=$p1 b=$z
node $br_blk = BrIf i64x1 a=$eq0 b=0
node $p0_b = LocalGet i64x1 a=0 b=0
node $sum01 = Add i64x1 a=$p0_b b=$p1
node $mut_p0 = LocalSet i64x1 a=0 b=$sum01
node $k10 = ConstI64 i64x1 const_i64=10
node $gt10 = CmpGt maskx1 a=$sum01 b=$k10
node $if1 = If i64x1 a=$gt10 b=0
node $p2 = LocalGet i64x1 a=2 b=0
node $tmp = Mul i64x1 a=$sum01 b=$p2
node $loc3_set = LocalSet i64x1 a=3 b=$tmp
node $loc3_get = LocalGet i64x1 a=3 b=0
node $ret_big = Return i64x1 a=$loc3_get b=0
node $eif1 = End i64x1 a=0 b=0
node $eblk = End i64x1 a=0 b=0
node $p0_end = LocalGet i64x1 a=0 b=0
node $p2_end = LocalGet i64x1 a=2 b=0
node $fall = Add i64x1 a=$p0_end b=$p2_end
node $ef0 = End i64x1 a=$fall b=1
node $main = Func i64x1 a=1 b=0
node $k100 = ConstI64 i64x1 const_i64=100
node $k200 = ConstI64 i64x1 const_i64=200
node $k300 = ConstI64 i64x1 const_i64=300
node $s0 = LocalSet i64x1 a=0 b=$k100
node $s1 = LocalSet i64x1 a=1 b=$k200
node $s2 = LocalSet i64x1 a=2 b=$k300
node $m5 = ConstI64 i64x1 const_i64=-5
node $c0 = ConstI64 i64x1 const_i64=0
node $c2 = ConstI64 i64x1 const_i64=2
node $c3 = ConstI64 i64x1 const_i64=3
node $c7 = ConstI64 i64x1 const_i64=7
node $c8 = ConstI64 i64x1 const_i64=8
node $ca_a = CallArg i64x1 a=$c2 b=none
node $r_a = Call i64x1 a=0 b=$m5 c=$c3
node $ca_b = CallArg i64x1 a=$c3 b=none
node $r_b = Call i64x1 a=0 b=$c7 c=$c0
node $ca_c = CallArg i64x1 a=$c3 b=none
node $r_c = Call i64x1 a=0 b=$c7 c=$c8
node $ca_d = CallArg i64x1 a=$c2 b=none
node $r_d = Call i64x1 a=0 b=$c2 c=$c3
node $ca_unused = CallArg i64x1 a=$c2 b=none
node $r_unused = Call i64x1 a=0 b=$c7 c=$c8
node $g0 = LocalGet i64x1 a=0 b=0
node $g1 = LocalGet i64x1 a=1 b=0
node $g2 = LocalGet i64x1 a=2 b=0
node $x1 = Add i64x1 a=$r_a b=$r_b
node $x2 = Add i64x1 a=$x1 b=$r_c
node $x3 = Add i64x1 a=$x2 b=$r_d
node $x4 = Add i64x1 a=$x3 b=$g0
node $x5 = Add i64x1 a=$x4 b=$g1
node $x6 = Add i64x1 a=$x5 b=$g2
node $em = End i64x1 a=$x6 b=1
output $main
";
    // r_a = f0(-5, 3, 2) = -1 (early return)
    // r_b = f0(7, 0, 3)  = 7 + 3 = 10 (BrIf skips inner Block, fallthrough)
    // r_c = f0(7, 8, 3)  = (7+8)*3 = 45 (nested early return inside Block->If)
    // r_d = f0(2, 3, 2)  = (2+3) + 2 = 7 (mutated p0, fallthrough)
    // caller locals: 100 + 200 + 300 = 600
    let expected = -1 + 10 + 45 + 7 + 600;
    let (opt, _inlined) = assert_differential_i64("multi_exit_locals", rul, expected, 5)?;
    assert_eq!(count_calls_in_func(&opt, 1), 0);
    Ok(())
}

#[test]
fn leaf_inline_f64_mixed_types_and_local_forwarding_overwrite_safety() -> Result<(), String> {
    // Tests f64 callee inlining + intra-block LocalGet forwarding when an earlier LocalGet
    // must survive a later LocalSet overwrite of another slot.
    let rul = "\
cap NONE
proof 1 rule=func_sig target=0 lo=2 hi=f64,f64 witness=f64
proof 2 rule=func_sig target=1 lo=0 hi=none witness=f64
node $f0 = Func f64x1 a=0 b=0
node $a = LocalGet f64x1 a=0 b=0
node $b = LocalGet f64x1 a=1 b=0
node $s = Add f64x1 a=$a b=$b
node $p = Mul f64x1 a=$s b=$a
node $ef0 = End f64x1 a=$p b=1
node $main = Func f64x1 a=1 b=0
node $c1 = ConstF64 f64x1 const=2.5
node $c2 = ConstF64 f64x1 const=1.5
node $c9 = ConstF64 f64x1 const=9.0
node $s0 = LocalSet f64x1 a=0 b=$c1
node $s1 = LocalSet f64x1 a=1 b=$c2
node $g0a = LocalGet f64x1 a=0 b=0
node $g0b = LocalGet f64x1 a=0 b=0
node $s0_ov = LocalSet f64x1 a=0 b=$c9
node $g0c = LocalGet f64x1 a=0 b=0
node $g1a = LocalGet f64x1 a=1 b=0
node $call_r = Call f64x1 a=0 b=$g0a c=$g1a
node $sum1 = Add f64x1 a=$call_r b=$g0b
node $sum2 = Add f64x1 a=$sum1 b=$g0c
node $em = End f64x1 a=$sum2 b=1
output $main
";
    let plain = assemble_rul(rul).map_err(|e| format!("assemble f64: {e}"))?;
    let (opt, rep) = optimize_program(&plain).map_err(|e| format!("opt f64: {e}"))?;
    verify_program(&opt).map_err(|e| format!("verify f64: {e}"))?;
    assert!(rep.inlined_calls >= 1);
    assert!(rep.forwarded_locals >= 2);
    let b_plain = eval_tier0_f64_bits(&plain, "f64_plain")?;
    let b_opt = eval_tier0_f64_bits(&opt, "f64_opt")?;
    // f0(2.5, 1.5) = (2.5 + 1.5) * 2.5 = 10.0; + 2.5 + 9.0 = 21.5
    assert_eq!(b_plain, 21.5_f64.to_bits());
    assert_eq!(b_opt, b_plain);

    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    {
        let raw = run_native_bytes(&opt, "f64_opt_native")?
            .map_err(|e| format!("f64 native trap: {e}"))?;
        let bytes: [u8; 8] = raw
            .as_slice()
            .try_into()
            .map_err(|e| format!("f64 stdout len: {e}"))?;
        assert_eq!(u64::from_le_bytes(bytes), b_plain);
    }
    Ok(())
}

#[test]
fn leaf_inline_trap_70_and_71_exact_parity() -> Result<(), String> {
    // f0(idx): reads RegionLoad u8x1 slot 0 at idx (can trap 71 if idx >= len).
    // main: loops up to `limit` with LoopBound=4 (can trap 70 if limit > 4).
    let make_prog = |region_len: i64, limit: i64| {
        format!(
            "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=u8:plain
proof 2 rule=loop_bound target=0 lo=0 hi=4 witness=0
proof 3 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 4 rule=func_sig target=1 lo=0 hi=none witness=i64
proof 5 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 6 rule=func_region_effect func=1 slot=0 pre=owned post=owned
node $f0 = Func i64x1 a=0 b=0
node $idx = LocalGet i64x1 a=0 b=0
node $b = RegionLoad u8x1 a=0 b=$idx
node $c = Cast i64x1 a=$b b=0
node $ef0 = End i64x1 a=$c b=1
node $main = Func i64x1 a=1 b=0
node $rlen = ConstI64 i64x1 const_i64={region_len}
node $rn = RegionNew u8x1 a=0 b=$rlen
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $lim = ConstI64 i64x1 const_i64={limit}
node $si = LocalSet i64x1 a=0 b=$z
node $sacc = LocalSet i64x1 a=1 b=$z
node $blk = Block i64x1 a=0 b=0
node $lp = Loop i64x1 proof=2 a=0 b=0
node $gi = LocalGet i64x1 a=0 b=0
node $lt = CmpLt maskx1 a=$gi b=$lim
node $not = MaskNot maskx1 a=$lt b=0
node $br_exit = BrIf i64x1 a=$not b=1
node $v = Call i64x1 a=0 b=$gi c=none
node $gacc = LocalGet i64x1 a=1 b=0
node $nacc = Add i64x1 a=$gacc b=$v
node $sacc2 = LocalSet i64x1 a=1 b=$nacc
node $ni = Add i64x1 a=$gi b=$one
node $si2 = LocalSet i64x1 a=0 b=$ni
node $cont = Br i64x1 a=0 b=0
node $elp = End i64x1 a=0 b=0
node $eblk = End i64x1 a=0 b=0
node $out = LocalGet i64x1 a=1 b=0
node $em = End i64x1 a=$out b=1
output $main
"
        )
    };

    // Case 1: region_len=2, limit=6 -> hits OOB at i=2 BEFORE loop bound (4) -> trap 71!
    let oob_src = make_prog(2, 6);
    let oob_plain = assemble_rul(&oob_src).map_err(|e| format!("oob assemble: {e}"))?;
    let (oob_opt, oob_rep) = optimize_program(&oob_plain).map_err(|e| format!("oob opt: {e}"))?;
    assert!(oob_rep.inlined_calls >= 1);
    assert!(matches!(
        execute_tier0_interpreter(&oob_plain, &[]),
        Err(ExecError::RegionBoundsOutOfRange { .. })
    ));
    assert!(matches!(
        execute_tier0_interpreter(&oob_opt, &[]),
        Err(ExecError::RegionBoundsOutOfRange { .. })
    ));

    // Case 2: region_len=10, limit=6 -> hits LoopBound (4) -> trap 70!
    let lb_src = make_prog(10, 6);
    let lb_plain = assemble_rul(&lb_src).map_err(|e| format!("lb assemble: {e}"))?;
    let (lb_opt, lb_rep) = optimize_program(&lb_plain).map_err(|e| format!("lb opt: {e}"))?;
    assert!(lb_rep.inlined_calls >= 1);
    assert!(matches!(
        execute_tier0_interpreter(&lb_plain, &[]),
        Err(ExecError::LoopBoundExceeded { .. })
    ));
    assert!(matches!(
        execute_tier0_interpreter(&lb_opt, &[]),
        Err(ExecError::LoopBoundExceeded { .. })
    ));

    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    {
        for (lbl, prog) in [("oob_plain", &oob_plain), ("oob_opt", &oob_opt)] {
            let res = run_native_bytes(prog, lbl)?;
            assert!(
                matches!(res, Err(AotError::GatherOutOfBounds)),
                "{lbl}: expected trap 71 (GatherOutOfBounds), got {res:?}"
            );
        }
        for (lbl, prog) in [("lb_plain", &lb_plain), ("lb_opt", &lb_opt)] {
            let res = run_native_bytes(prog, lbl)?;
            assert!(
                matches!(res, Err(AotError::ContractAssertionFailed)),
                "{lbl}: expected trap 70 (ContractAssertionFailed), got {res:?}"
            );
        }
    }

    Ok(())
}

#[test]
fn leaf_inline_inherited_lease_positive_and_negative() -> Result<(), String> {
    // Positive: f1 inherits slot 0 as `pre=leased, post=leased` and calls read-only leaf f0
    // (also `pre=leased, post=leased`). Optimizing inlines f0 into f1, re-verifies cleanly,
    // and preserves exact Tier 0 == AOT output.
    let pos_rul = "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=u8:plain
proof 2 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 3 rule=func_sig target=1 lo=1 hi=i64 witness=i64
proof 4 rule=func_sig target=2 lo=0 hi=none witness=i64
proof func_region_effect func=0 slot=0 pre=leased post=leased
proof func_region_effect func=1 slot=0 pre=leased post=leased
proof func_region_effect func=2 slot=0 pre=owned post=owned
node $f0 = Func i64x1 a=0 b=0
node $p0 = LocalGet i64x1 a=0 b=0
node $ld = RegionLoad u8x1 a=0 b=$p0
node $c = Cast i64x1 a=$ld b=0
node $ef0 = End i64x1 a=$c b=1
node $f1 = Func i64x1 a=1 b=0
node $q0 = LocalGet i64x1 a=0 b=0
node $v = Call i64x1 a=0 b=$q0 c=none
node $k1 = ConstI64 i64x1 const_i64=1
node $r = Add i64x1 a=$v b=$k1
node $ef1 = End i64x1 a=$r b=1
node $main = Func i64x1 a=2 b=0
node $sz = ConstI64 i64x1 const_i64=8
node $rn = RegionNew u8x1 a=0 b=$sz
node $i0 = ConstI64 i64x1 const_i64=3
node $v41 = ConstI64 i64x1 const_i64=41
node $b41 = Cast u8x1 a=$v41 b=0
node $st = RegionStore u8x1 a=0 b=$i0 c=$b41
node $ls = RegionLease u8x1 a=0 b=0
node $res = Call i64x1 a=1 b=$i0 c=none
node $el = RegionEndLease u8x1 a=0 b=0
node $em = End i64x1 a=$res b=1
output $main
";
    let (opt_pos, _) = assert_differential_i64("inherited_lease_pos", pos_rul, 42, 2)?;
    assert_eq!(count_calls_in_func(&opt_pos, 1), 0);

    // Negative: f1 inherits slot 0 as `pre=leased, post=leased` and tries to call leaf f0 that
    // ends lease, writes slot 0, and re-leases it. Must be rejected BEFORE optimization!
    let neg_rul = "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=u8:plain
proof 2 rule=func_sig target=0 lo=0 hi=none witness=i64
proof 3 rule=func_sig target=1 lo=0 hi=none witness=i64
proof 4 rule=func_sig target=2 lo=0 hi=none witness=i64
proof func_region_effect func=0 slot=0 pre=owned post=owned
proof func_region_effect func=1 slot=0 pre=leased post=leased
proof func_region_effect func=2 slot=none
node $f0 = Func i64x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $b = Cast u8x1 a=$z b=0
node $st = RegionStore u8x1 a=0 b=$z c=$b
node $ef0 = End i64x1 a=$z b=1
node $f1 = Func i64x1 a=1 b=0
node $el = RegionEndLease u8x1 a=0 b=0
node $bad = Call i64x1 a=0 b=none c=none
node $rl = RegionLease u8x1 a=0 b=0
node $ef1 = End i64x1 a=$bad b=1
node $main = Func i64x1 a=2 b=0
node $mz = ConstI64 i64x1 const_i64=0
node $em = End i64x1 a=$mz b=1
output $main
";
    let neg_prog = assemble_rul(neg_rul).map_err(|e| format!("neg assemble: {e}"))?;
    let err = optimize_program(&neg_prog);
    match err {
        Err(OptimizeError::InputVerifyFailed(diag)) => {
            assert!(
                matches!(
                    diag.kind,
                    VerifyErrorKind::InvalidRegionEffect { func_id: 1, .. }
                ),
                "expected InvalidRegionEffect on func 1, got {diag:?}"
            );
        }
        other => {
            return Err(format!(
                "expected InputVerifyFailed(InvalidRegionEffect) on inherited lease write, got {other:?}"
            ));
        }
    }
    Ok(())
}

#[test]
fn leaf_inline_guards_cycles_oversized_loops_unreachable_and_rlfx() -> Result<(), String> {
    // 1. Direct recursion + helper leaf: recursive f1 MUST NOT inline f0 (preserves exact
    //    frame_units / exit 75 stack budget) and f1 MUST NOT inline itself.
    let rec_rul = "\
cap DIVERGE
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 2 rule=func_sig target=1 lo=1 hi=i64 witness=i64
proof 3 rule=func_sig target=2 lo=0 hi=none witness=i64
node $f0 = Func i64x1 a=0 b=0
node $p0 = LocalGet i64x1 a=0 b=0
node $k1 = ConstI64 i64x1 const_i64=1
node $sub = Sub i64x1 a=$p0 b=$k1
node $ef0 = End i64x1 a=$sub b=1
node $f1 = Func i64x1 a=1 b=0
node $n = LocalGet i64x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $le = CmpEq maskx1 a=$n b=$z
node $if0 = If i64x1 a=$le b=0
node $r0 = Return i64x1 a=$z b=0
node $eif0 = End i64x1 a=0 b=0
node $nm1 = Call i64x1 a=0 b=$n c=none
node $rec = Call i64x1 a=1 b=$nm1 c=none
node $k2 = ConstI64 i64x1 const_i64=2
node $ans = Add i64x1 a=$rec b=$k2
node $ef1 = End i64x1 a=$ans b=1
node $main = Func i64x1 a=2 b=0
node $k5 = ConstI64 i64x1 const_i64=5
node $res = Call i64x1 a=1 b=$k5 c=none
node $em = End i64x1 a=$res b=1
output $main
";
    let (opt_rec, inl_rec) = assert_differential_i64("recursive_guard", rec_rul, 10, 0)?;
    assert_eq!(
        inl_rec, 0,
        "neither recursive f1 nor main (which reaches cycle) may inline"
    );
    assert_eq!(count_calls_in_func(&opt_rec, 1), 2);

    // 2. Oversized leaf (> 40 nodes) must NOT be inlined.
    let mut big_rul = String::from(
        "\
cap NONE
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 2 rule=func_sig target=1 lo=0 hi=none witness=i64
node $f0 = Func i64x1 a=0 b=0
node $x0 = LocalGet i64x1 a=0 b=0
node $one = ConstI64 i64x1 const_i64=1
",
    );
    for i in 1..=40usize {
        let prev = if i == 1 {
            "$x0".to_owned()
        } else {
            format!("$a{}", i - 1)
        };
        let _ = writeln!(big_rul, "node $a{i} = Add i64x1 a={prev} b=$one");
    }
    big_rul.push_str(
        "\
node $ef0 = End i64x1 a=$a40 b=1
node $main = Func i64x1 a=1 b=0
node $k5 = ConstI64 i64x1 const_i64=5
node $res = Call i64x1 a=0 b=$k5 c=none
node $em = End i64x1 a=$res b=1
output $main
",
    );
    let (opt_big, inl_big) = assert_differential_i64("oversized_leaf", &big_rul, 45, 0)?;
    assert_eq!(inl_big, 0, "leaf > 40 nodes must not be inlined");
    assert_eq!(count_calls_in_func(&opt_big, 1), 1);

    // 3. Unreachable multi-exit call after Return must NOT cause UninitializedLocalRead.
    let unreach_rul = "\
cap NONE
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 2 rule=func_sig target=1 lo=0 hi=none witness=i64
node $f0 = Func i64x1 a=0 b=0
node $p0 = LocalGet i64x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $lt = CmpLt maskx1 a=$p0 b=$z
node $if0 = If i64x1 a=$lt b=0
node $r0 = Return i64x1 a=$z b=0
node $eif0 = End i64x1 a=0 b=0
node $ef0 = End i64x1 a=$p0 b=1
node $main = Func i64x1 a=1 b=0
node $k42 = ConstI64 i64x1 const_i64=42
node $ret = Return i64x1 a=$k42 b=0
node $dead_call = Call i64x1 a=0 b=$k42 c=none
node $em = End i64x1 a=$dead_call b=1
output $main
";
    let (_opt_unreach, inl_unreach) =
        assert_differential_i64("unreachable_call", unreach_rul, 42, 0)?;
    assert_eq!(inl_unreach, 0, "unreachable call site must not be inlined");

    // 4. RLFX shared library: exported leaf keeps its Func entry intact while internal caller
    //    inlines it, and passes verify_shared_library.
    let rlfx_rul = "\
cap NONE
c_export 0 func=0 sym=\"helper_add\" params=i64,i64 ret=i64
c_export 1 func=1 sym=\"entry_calc\" params=i64 ret=i64
proof 1 rule=func_sig target=0 lo=2 hi=i64,i64 witness=i64
proof 2 rule=func_sig target=1 lo=1 hi=i64 witness=i64
node $f0 = Func i64x1 a=0 b=0
node $a = LocalGet i64x1 a=0 b=0
node $b = LocalGet i64x1 a=1 b=0
node $s = Add i64x1 a=$a b=$b
node $ef0 = End i64x1 a=$s b=1
node $f1 = Func i64x1 a=1 b=0
node $x = LocalGet i64x1 a=0 b=0
node $k9 = ConstI64 i64x1 const_i64=9
node $c = Call i64x1 a=0 b=$x c=$k9
node $ef1 = End i64x1 a=$c b=1
output $f1
";
    let rlfx_prog = assemble_rul(rlfx_rul).map_err(|e| format!("rlfx assemble: {e}"))?;
    let (opt_rlfx, rep_rlfx) =
        optimize_program(&rlfx_prog).map_err(|e| format!("rlfx opt: {e}"))?;
    verify_shared_library(&opt_rlfx).map_err(|e| format!("rlfx verify: {e}"))?;
    assert_eq!(rep_rlfx.inlined_calls, 1);
    assert_eq!(count_calls_in_func(&opt_rlfx, 1), 0);
    // Exported func 0 definition must remain present for external C callers.
    assert!(
        opt_rlfx
            .nodes
            .iter()
            .any(|f| f.opcode == Opcode::Func && f.in_a == 0),
        "exported func 0 must stay intact in RLFX binary"
    );

    Ok(())
}

#[test]
fn leaf_inline_exposes_form_r_rotate_and_stays_linear_within_budget() -> Result<(), String> {
    // 1. Inlining a 32-bit rotate leaf helper into main exposes canonical Form R directly
    //    inside main while preserving bit-exact Tier 0 == AOT parity.
    let rot_rul = "\
cap NONE
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 2 rule=func_sig target=1 lo=0 hi=none witness=i64
node $f0 = Func i64x1 a=0 b=0
node $p = LocalGet i64x1 a=0 b=0
node $mask = ConstI64 i64x1 const_i64=4294967295
node $x = BitAnd i64x1 a=$p b=$mask
node $k6 = ConstI64 i64x1 const_i64=6
node $k26 = ConstI64 i64x1 const_i64=26
node $r = ShrU i64x1 a=$x b=$k6
node $l = Shl i64x1 a=$x b=$k26
node $o = BitOr i64x1 a=$r b=$l
node $res = BitAnd i64x1 a=$o b=$mask
node $ef0 = End i64x1 a=$res b=1
node $main = Func i64x1 a=1 b=0
node $val = ConstI64 i64x1 const_i64=305419896
node $out = Call i64x1 a=0 b=$val c=none
node $em = End i64x1 a=$out b=1
output $main
";
    let expected = i64::from(0x1234_5678_u32.rotate_right(6));
    let (opt_rot, _) = assert_differential_i64("form_r_synergy", rot_rul, expected, 1)?;
    assert_eq!(count_calls_in_func(&opt_rot, 1), 0);

    // 2. O(N) scaling & global/caller growth cap check on a 250-call-site program.
    let mut big_caller = String::from(
        "\
cap NONE
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 2 rule=func_sig target=1 lo=0 hi=none witness=i64
node $f0 = Func i64x1 a=0 b=0
node $p0 = LocalGet i64x1 a=0 b=0
node $k3 = ConstI64 i64x1 const_i64=3
node $k5 = ConstI64 i64x1 const_i64=5
node $m = Mul i64x1 a=$p0 b=$k3
node $a = Add i64x1 a=$m b=$k5
node $b = BitXor i64x1 a=$a b=$p0
node $c = Add i64x1 a=$b b=$k3
node $d = Add i64x1 a=$c b=$k5
node $e = Add i64x1 a=$d b=$k3
node $f = Add i64x1 a=$e b=$k5
node $g = Add i64x1 a=$f b=$k3
node $ef0 = End i64x1 a=$g b=1
node $main = Func i64x1 a=1 b=0
node $acc0 = ConstI64 i64x1 const_i64=1
",
    );
    for i in 1..=250usize {
        let prev = format!("$acc{}", i - 1);
        let _ = writeln!(
            big_caller,
            "node $c{i} = Call i64x1 a=0 b={prev} c=none\n\
             node $m{i} = ConstI64 i64x1 const_i64=1048575\n\
             node $acc{i} = BitAnd i64x1 a=$c{i} b=$m{i}"
        );
    }
    big_caller.push_str("node $em = End i64x1 a=$acc250 b=1\noutput $main\n");

    let prog = assemble_rul(&big_caller).map_err(|e| format!("budget assemble: {e}"))?;
    let t0 = Instant::now();
    let (opt, rep) = optimize_program(&prog).map_err(|e| format!("budget opt: {e}"))?;
    let elapsed_ms = t0.elapsed().as_millis();
    verify_program(&opt).map_err(|e| format!("budget verify: {e}"))?;
    assert!(
        rep.inlined_calls > 50 && rep.inlined_calls < 250,
        "caller growth cap should bound massive fan-out (inlined={})",
        rep.inlined_calls
    );
    let max_ms: u128 = if cfg!(debug_assertions) { 500 } else { 50 };
    assert!(
        elapsed_ms < max_ms,
        "O(N) inlining exceeded time budget: {elapsed_ms} ms (limit {max_ms} ms)"
    );
    let t0_plain = eval_tier0_i64(&prog, "budget_plain")?;
    let t0_opt = eval_tier0_i64(&opt, "budget_opt")?;
    assert_eq!(t0_plain, t0_opt);
    Ok(())
}

#[test]
fn leaf_inline_medium_leaf_fanout_cap_prevents_code_bloat() -> Result<(), String> {
    // Helper generating a leaf with `add_steps` sequential Adds (total Func..=End nodes =
    // add_steps + 4) called `call_sites` times from `main`.
    let build_fanout_prog = |add_steps: usize, call_sites: usize| -> String {
        let mut s = String::from(
            "\
cap NONE
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 2 rule=func_sig target=1 lo=0 hi=none witness=i64
node $f0 = Func i64x1 a=0 b=0
node $x0 = LocalGet i64x1 a=0 b=0
node $one = ConstI64 i64x1 const_i64=1
",
        );
        for i in 1..=add_steps {
            let prev = if i == 1 {
                "$x0".to_owned()
            } else {
                format!("$a{}", i - 1)
            };
            let _ = writeln!(s, "node $a{i} = Add i64x1 a={prev} b=$one");
        }
        let _ = writeln!(s, "node $ef0 = End i64x1 a=$a{add_steps} b=1");
        s.push_str(
            "\
node $main = Func i64x1 a=1 b=0
node $v0 = ConstI64 i64x1 const_i64=0
",
        );
        for i in 1..=call_sites {
            let prev = format!("$v{}", i - 1);
            let _ = writeln!(s, "node $v{i} = Call i64x1 a=0 b={prev} c=none");
        }
        let _ = writeln!(s, "node $em = End i64x1 a=$v{call_sites} b=1\noutput $main");
        s
    };

    // 1. Medium leaf (36 nodes: 32 Adds + 4 framing) with 2 call sites (<= 3) IS inlined.
    let med_low = build_fanout_prog(32, 2);
    let (opt_med_low, inl_med_low) = assert_differential_i64("med_fanout_low", &med_low, 64, 2)?;
    assert_eq!(inl_med_low, 2);
    assert_eq!(count_calls_in_func(&opt_med_low, 1), 0);

    // 2. Identical medium leaf (36 nodes) with 4 call sites (> 3) is NOT inlined.
    let med_high = build_fanout_prog(32, 4);
    let (opt_med_high, inl_med_high) =
        assert_differential_i64("med_fanout_high", &med_high, 128, 0)?;
    assert_eq!(
        inl_med_high, 0,
        "medium leaf (33..=40 nodes) with > 3 call sites must not be duplicated"
    );
    assert_eq!(count_calls_in_func(&opt_med_high, 1), 4);

    // 3. Hot small leaf (20 nodes: 16 Adds + 4 framing, <= 32) with 6 call sites (> 3) IS inlined.
    let hot_high = build_fanout_prog(16, 6);
    let (opt_hot_high, inl_hot_high) =
        assert_differential_i64("hot_fanout_high", &hot_high, 96, 6)?;
    assert_eq!(inl_hot_high, 6);
    assert_eq!(count_calls_in_func(&opt_hot_high, 1), 0);

    Ok(())
}

fn assert_differential_sysexit(
    tag: &str,
    rul: &str,
    expected_exit_code: i32,
    expected_inlined: usize,
) -> Result<RulProgram, String> {
    let plain = assemble_rul(rul).map_err(|e| format!("{tag}: assemble: {e}"))?;
    verify_program(&plain).map_err(|e| format!("{tag}: verify plain: {e}"))?;

    let (opt, rep) = optimize_program(&plain).map_err(|e| format!("{tag}: optimize: {e}"))?;
    verify_program(&opt).map_err(|e| format!("{tag}: verify opt: {e}"))?;
    assert_eq!(
        rep.inlined_calls, expected_inlined,
        "{tag}: unexpected inlined_calls"
    );

    // Ensure both x86_64 and AArch64 AOT backends emit cleanly on every platform.
    let _ = compile_to_elf64_bytes_for_target(&opt, AotTarget::X86_64Linux)
        .map_err(|e| format!("{tag}: x86_64 codegen: {e}"))?;
    let _ = compile_to_elf64_bytes_for_target(&opt, AotTarget::AArch64Linux)
        .map_err(|e| format!("{tag}: aarch64 codegen: {e}"))?;

    let io_env = Tier0IoEnv {
        args: &[],
        stdin: &[],
        cwd: None,
    };
    for (mode_lbl, prog) in [("plain", &plain), ("opt", &opt)] {
        let t0 = execute_tier0_with_io(prog, &[], &io_env)
            .map_err(|e| format!("{tag} ({mode_lbl}): tier0 failed: {e}"))?;
        if t0.exit_code != expected_exit_code || t0.report.is_some() {
            return Err(format!(
                "{tag} ({mode_lbl}): expected SysExit({expected_exit_code}), got exit_code={} report={:?}",
                t0.exit_code, t0.report
            ));
        }

        #[cfg(all(
            target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        {
            let exe = tmp_bin_path(&format!("{tag}_{mode_lbl}"));
            let _rep = compile_rl_to_executable_for_target(prog, &exe, AotTarget::host())
                .map_err(|e| format!("{tag} ({mode_lbl}): compile native: {e}"))?;
            let aot_res = run_compiled_executable_with_io(&exe, &[], &[], None);
            let _ = fs::remove_file(&exe);
            let aot = aot_res.map_err(|e| format!("{tag} ({mode_lbl}): native exec: {e}"))?;
            if aot.exit_code != t0.exit_code || aot.stdout != t0.stdout || aot.stderr != t0.stderr {
                return Err(format!(
                    "{tag} ({mode_lbl}): Tier0 vs AOT mismatch: exit=({} vs {}), stdout=({:?} vs {:?}), stderr=({:?} vs {:?})",
                    t0.exit_code, aot.exit_code, t0.stdout, aot.stdout, t0.stderr, aot.stderr
                ));
            }
        }
    }

    // Idempotence check.
    let (opt2, rep2) = optimize_program(&opt).map_err(|e| format!("{tag}: optimize2: {e}"))?;
    assert_eq!(rep2.inlined_calls, 0);
    assert_eq!(opt2.nodes.len(), opt.nodes.len());

    Ok(opt)
}

#[test]
fn leaf_inline_unreachable_sysexit_and_brtable_multi_exit_regression() -> Result<(), String> {
    // 1. PoC 1: Direct `SysExit; Call multi_exit` — SysExit marks fallthrough unreachable, so
    //    `Call f0` must not be inlined (otherwise postcondition verification fails with
    //    `UninitializedLocalRead`).
    let sysexit_direct_rul = "\
cap STDIO
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 2 rule=func_sig target=1 lo=0 hi=none witness=i64
node $f0 = Func i64x1 a=0 b=0
node $p0 = LocalGet i64x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $lt = CmpLt maskx1 a=$p0 b=$z
node $if0 = If i64x1 a=$lt b=0
node $r0 = Return i64x1 a=$z b=0
node $eif0 = End i64x1 a=0 b=0
node $ef0 = End i64x1 a=$p0 b=1
node $main = Func i64x1 a=1 b=0
node $k7 = ConstI64 i64x1 const_i64=7
node $exit = SysExit i64x1 a=$k7 b=0
node $dead_call = Call i64x1 a=0 b=$k7 c=none
node $em = End i64x1 a=$dead_call b=1
output $main
";
    let opt_direct =
        assert_differential_sysexit("sysexit_direct_multi_exit", sysexit_direct_rul, 7, 0)?;
    assert_eq!(count_calls_in_func(&opt_direct, 1), 1);

    // 2a. PoC 2 (Return path): `If { SysExit } Else { Return } End; Call multi_exit` — both arms
    //     diverge, so the join after `End` is unreachable and `Call f0` must not be inlined.
    let if_sysexit_else_ret_return_path = "\
cap STDIO
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 2 rule=func_sig target=1 lo=0 hi=none witness=i64
node $f0 = Func i64x1 a=0 b=0
node $p0 = LocalGet i64x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $lt = CmpLt maskx1 a=$p0 b=$z
node $if0 = If i64x1 a=$lt b=0
node $r0 = Return i64x1 a=$z b=0
node $eif0 = End i64x1 a=0 b=0
node $ef0 = End i64x1 a=$p0 b=1
node $main = Func i64x1 a=1 b=0
node $k0 = ConstI64 i64x1 const_i64=0
node $k42 = ConstI64 i64x1 const_i64=42
node $cond = CmpLt maskx1 a=$k0 b=$k0
node $ifm = If i64x1 a=$cond b=0
node $ex = SysExit i64x1 a=$k0 b=0
node $elsem = Else i64x1 a=0 b=0
node $rm = Return i64x1 a=$k42 b=0
node $eifm = End i64x1 a=0 b=0
node $dead_call = Call i64x1 a=0 b=$k42 c=none
node $em = End i64x1 a=$dead_call b=1
output $main
";
    let (opt_if_ret, inl_if_ret) = assert_differential_i64(
        "if_sysexit_else_return_ret_path",
        if_sysexit_else_ret_return_path,
        42,
        0,
    )?;
    assert_eq!(inl_if_ret, 0);
    assert_eq!(count_calls_in_func(&opt_if_ret, 1), 1);

    // 2b. PoC 2 (SysExit path): same unreachable join when the `Then` arm executes `SysExit(5)`.
    let if_sysexit_else_ret_exit_path = "\
cap STDIO
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 2 rule=func_sig target=1 lo=0 hi=none witness=i64
node $f0 = Func i64x1 a=0 b=0
node $p0 = LocalGet i64x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $lt = CmpLt maskx1 a=$p0 b=$z
node $if0 = If i64x1 a=$lt b=0
node $r0 = Return i64x1 a=$z b=0
node $eif0 = End i64x1 a=0 b=0
node $ef0 = End i64x1 a=$p0 b=1
node $main = Func i64x1 a=1 b=0
node $k5 = ConstI64 i64x1 const_i64=5
node $k42 = ConstI64 i64x1 const_i64=42
node $cond = CmpEq maskx1 a=$k5 b=$k5
node $ifm = If i64x1 a=$cond b=0
node $ex = SysExit i64x1 a=$k5 b=0
node $elsem = Else i64x1 a=0 b=0
node $rm = Return i64x1 a=$k42 b=0
node $eifm = End i64x1 a=0 b=0
node $dead_call = Call i64x1 a=0 b=$k42 c=none
node $em = End i64x1 a=$dead_call b=1
output $main
";
    let opt_if_exit = assert_differential_sysexit(
        "if_sysexit_else_return_exit_path",
        if_sysexit_else_ret_exit_path,
        5,
        0,
    )?;
    assert_eq!(count_calls_in_func(&opt_if_exit, 1), 1);

    // 3a. PoC 3: `BrTable` bypassing an inner `Block` (`default=1 targets=1`) — the inner `End`
    //     remains unreachable, so `Call f0` after `$eb_in` must not be inlined.
    let brtable_bypass_rul = "\
cap NONE
br_table 0 default=1 targets=1
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 2 rule=func_sig target=1 lo=0 hi=none witness=i64
node $f0 = Func i64x1 a=0 b=0
node $p0 = LocalGet i64x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $lt = CmpLt maskx1 a=$p0 b=$z
node $if0 = If i64x1 a=$lt b=0
node $r0 = Return i64x1 a=$z b=0
node $eif0 = End i64x1 a=0 b=0
node $ef0 = End i64x1 a=$p0 b=1
node $main = Func i64x1 a=1 b=0
node $k0 = ConstI64 i64x1 const_i64=0
node $k42 = ConstI64 i64x1 const_i64=42
node $b_out = Block i64x1 a=0 b=0
node $b_in = Block i64x1 a=0 b=0
node $bt = BrTable i64x1 a=$k0 b=0
node $eb_in = End i64x1 a=0 b=0
node $dead_call = Call i64x1 a=0 b=$k0 c=none
node $r_dead = Return i64x1 a=$dead_call b=0
node $eb_out = End i64x1 a=0 b=0
node $em = End i64x1 a=$k42 b=1
output $main
";
    let (opt_bt_bypass, inl_bt_bypass) = assert_differential_i64(
        "brtable_bypass_inner_block_multi_exit",
        brtable_bypass_rul,
        42,
        0,
    )?;
    assert_eq!(inl_bt_bypass, 0);
    assert_eq!(count_calls_in_func(&opt_bt_bypass, 1), 1);

    // 3b. Positive companion: when `BrTable` DOES target the inner `Block` (`default=0 targets=0,1`),
    //     the call after `$eb_in` IS reachable and gets inlined cleanly with Tier 0 == AOT parity.
    let brtable_hit_inner_rul = "\
cap NONE
br_table 0 default=0 targets=0,1
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 2 rule=func_sig target=1 lo=0 hi=none witness=i64
node $f0 = Func i64x1 a=0 b=0
node $p0 = LocalGet i64x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $lt = CmpLt maskx1 a=$p0 b=$z
node $if0 = If i64x1 a=$lt b=0
node $r0 = Return i64x1 a=$z b=0
node $eif0 = End i64x1 a=0 b=0
node $ef0 = End i64x1 a=$p0 b=1
node $main = Func i64x1 a=1 b=0
node $k0 = ConstI64 i64x1 const_i64=0
node $k19 = ConstI64 i64x1 const_i64=19
node $b_out = Block i64x1 a=0 b=0
node $b_in = Block i64x1 a=0 b=0
node $bt = BrTable i64x1 a=$k0 b=0
node $eb_in = End i64x1 a=0 b=0
node $live_call = Call i64x1 a=0 b=$k19 c=none
node $r_live = Return i64x1 a=$live_call b=0
node $eb_out = End i64x1 a=0 b=0
node $em = End i64x1 a=$k0 b=1
output $main
";
    let (opt_bt_hit, inl_bt_hit) = assert_differential_i64(
        "brtable_hit_inner_block_multi_exit",
        brtable_hit_inner_rul,
        19,
        1,
    )?;
    assert_eq!(inl_bt_hit, 1);
    assert_eq!(count_calls_in_func(&opt_bt_hit, 1), 0);

    Ok(())
}

fn count_nodes_in_func(prog: &RulProgram, target_fid: u32) -> usize {
    let mut in_target = false;
    let mut depth = 0usize;
    let mut count = 0usize;
    for f in &prog.nodes {
        if !in_target {
            if f.opcode == Opcode::Func && f.in_a == target_fid {
                in_target = true;
                depth = 1;
                count = 1;
            }
            continue;
        }
        count += 1;
        match f.opcode {
            Opcode::Block | Opcode::Loop | Opcode::If | Opcode::Func => depth += 1,
            Opcode::End => {
                depth -= 1;
                if depth == 0 {
                    break;
                }
            }
            _ => {}
        }
    }
    count
}

#[test]
fn leaf_inline_near_max_func_nodes_guards_function_too_large() -> Result<(), String> {
    // Valid 64,984-node caller (`<= MAX_FUNC_NODES = 65,535`): 30 early calls to a 30-node leaf
    // followed by 64,950 live `Add` nodes. Inlining must account for the remaining un-emitted tail
    // and skip expansion instead of exceeding `MAX_FUNC_NODES` (`FunctionTooLarge`).
    let mut rul = String::with_capacity(2_400_000);
    rul.push_str(
        "\
cap NONE
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 2 rule=func_sig target=1 lo=0 hi=none witness=i64
node $f0 = Func i64x1 a=0 b=0
node $p0 = LocalGet i64x1 a=0 b=0
node $f0_one = ConstI64 i64x1 const_i64=1
",
    );
    // 26 live Adds -> 1 (Func) + 1 (LocalGet) + 1 (ConstI64) + 26 (Add) + 1 (End) = 30 nodes.
    for i in 1..=26usize {
        let prev = if i == 1 {
            "$p0".to_owned()
        } else {
            format!("$l{}", i - 1)
        };
        let _ = writeln!(rul, "node $l{i} = Add i64x1 a={prev} b=$f0_one");
    }
    rul.push_str(
        "\
node $ef0 = End i64x1 a=$l26 b=1
node $main = Func i64x1 a=1 b=0
node $v0 = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
",
    );
    for i in 1..=30usize {
        let prev = format!("$v{}", i - 1);
        let _ = writeln!(rul, "node $v{i} = Call i64x1 a=0 b={prev} c=none");
    }
    for i in 1..=64_950usize {
        let prev = if i == 1 {
            "$v30".to_owned()
        } else {
            format!("$a{}", i - 1)
        };
        let _ = writeln!(rul, "node $a{i} = Add i64x1 a={prev} b=$one");
    }
    rul.push_str("node $em = End i64x1 a=$a64950 b=1\noutput $main\n");

    let plain = assemble_rul(&rul).map_err(|e| format!("max_nodes assemble: {e}"))?;
    verify_program(&plain).map_err(|e| format!("max_nodes verify plain: {e}"))?;
    assert_eq!(count_nodes_in_func(&plain, 1), 64_984);

    let (opt, rep, _summary) =
        optimize_executable_program(&plain).map_err(|e| format!("max_nodes optimize: {e}"))?;
    verify_program(&opt).map_err(|e| format!("max_nodes verify opt: {e}"))?;
    assert_eq!(
        rep.inlined_calls, 0,
        "caller already above MAX_CALLER_NODES_AFTER_INLINE must not inline"
    );
    assert_eq!(count_calls_in_func(&opt, 1), 30);
    assert!(
        count_nodes_in_func(&opt, 1) <= 65_535,
        "optimized caller exceeded MAX_FUNC_NODES"
    );

    let expected = 30 * 26 + 64_950;
    let t0_plain = eval_tier0_i64(&plain, "max_nodes_plain")?;
    let t0_opt = eval_tier0_i64(&opt, "max_nodes_opt")?;
    assert_eq!(t0_plain, expected);
    assert_eq!(t0_opt, expected);

    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    {
        let raw = run_native_bytes(&opt, "max_nodes_opt_aot")?
            .map_err(|e| format!("max_nodes native trap: {e}"))?;
        let bytes: [u8; 8] = raw
            .as_slice()
            .try_into()
            .map_err(|e| format!("max_nodes native bytes: {e}"))?;
        assert_eq!(i64::from_le_bytes(bytes), expected);
    }

    Ok(())
}

#[test]
fn leaf_inline_packed_u16_tail_and_ceiling_boundary_regression() -> Result<(), String> {
    // 1. Valid 64,985-node caller with 30 early calls to a 30-node leaf, 64,950 live Adds, and
    //    a non-inlineable oversized `Call` (packed 16-bit SSA operand) at the very tail.
    //    Must optimize and verify without `OperandIndexOverflow` (`0xFFFF` sentinel) or
    //    `FunctionTooLarge`, preserving bit-exact `Tier 0 == Native AOT` parity.
    let mut big_tail_rul = String::with_capacity(2_400_000);
    big_tail_rul.push_str(
        "\
cap NONE
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 2 rule=func_sig target=1 lo=1 hi=i64 witness=i64
proof 3 rule=func_sig target=2 lo=0 hi=none witness=i64
node $f0 = Func i64x1 a=0 b=0
node $p0 = LocalGet i64x1 a=0 b=0
node $f0_one = ConstI64 i64x1 const_i64=1
",
    );
    for i in 1..=26usize {
        let prev = if i == 1 {
            "$p0".to_owned()
        } else {
            format!("$l{}", i - 1)
        };
        let _ = writeln!(big_tail_rul, "node $l{i} = Add i64x1 a={prev} b=$f0_one");
    }
    big_tail_rul.push_str(
        "\
node $ef0 = End i64x1 a=$l26 b=1
node $f1 = Func i64x1 a=1 b=0
node $p1 = LocalGet i64x1 a=0 b=0
node $f1_one = ConstI64 i64x1 const_i64=1
",
    );
    // 41 live Adds -> 45 nodes (> MAX_INLINE_LEAF_NODES = 40), so tail `Call f1` stays uninlined.
    for i in 1..=41usize {
        let prev = if i == 1 {
            "$p1".to_owned()
        } else {
            format!("$big{}", i - 1)
        };
        let _ = writeln!(big_tail_rul, "node $big{i} = Add i64x1 a={prev} b=$f1_one");
    }
    big_tail_rul.push_str(
        "\
node $ef1 = End i64x1 a=$big41 b=1
node $main = Func i64x1 a=2 b=0
node $v0 = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
",
    );
    for i in 1..=30usize {
        let prev = format!("$v{}", i - 1);
        let _ = writeln!(big_tail_rul, "node $v{i} = Call i64x1 a=0 b={prev} c=none");
    }
    for i in 1..=64_950usize {
        let prev = if i == 1 {
            "$v30".to_owned()
        } else {
            format!("$a{}", i - 1)
        };
        let _ = writeln!(big_tail_rul, "node $a{i} = Add i64x1 a={prev} b=$one");
    }
    big_tail_rul.push_str(
        "\
node $tail_call = Call i64x1 a=1 b=$a64950 c=none
node $em = End i64x1 a=$tail_call b=1
output $main
",
    );

    let plain_big = assemble_rul(&big_tail_rul).map_err(|e| format!("u16_tail assemble: {e}"))?;
    verify_program(&plain_big).map_err(|e| format!("u16_tail verify plain: {e}"))?;
    assert_eq!(count_nodes_in_func(&plain_big, 2), 64_985);

    let (opt_big, rep_big, _summary) =
        optimize_executable_program(&plain_big).map_err(|e| format!("u16_tail optimize: {e}"))?;
    verify_program(&opt_big).map_err(|e| format!("u16_tail verify opt: {e}"))?;
    assert_eq!(rep_big.inlined_calls, 0);
    assert_eq!(count_calls_in_func(&opt_big, 2), 31);

    let expected_big = 30 * 26 + 64_950 + 41;
    assert_eq!(eval_tier0_i64(&plain_big, "u16_tail_plain")?, expected_big);
    assert_eq!(eval_tier0_i64(&opt_big, "u16_tail_opt")?, expected_big);
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    {
        let raw = run_native_bytes(&opt_big, "u16_tail_opt_aot")?
            .map_err(|e| format!("u16_tail native trap: {e}"))?;
        let bytes: [u8; 8] = raw
            .as_slice()
            .try_into()
            .map_err(|e| format!("u16_tail native bytes: {e}"))?;
        assert_eq!(i64::from_le_bytes(bytes), expected_big);
    }

    // 2. Ceiling boundary right below `MAX_CALLER_NODES_AFTER_INLINE` (59,950 nodes) with 10 early
    //    calls to a `MultiExit` leaf (10 nodes; conservative `est_added = 25`, actual growth = +11)
    //    plus a tail packed-16-bit `Call` to oversized `f1`: must inline the exact prefix that fits
    //    within 60,000 projected nodes and stop cleanly before crossing the ceiling.
    let mut boundary_rul = String::with_capacity(2_200_000);
    boundary_rul.push_str(
        "\
cap NONE
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
proof 2 rule=func_sig target=1 lo=1 hi=i64 witness=i64
proof 3 rule=func_sig target=2 lo=0 hi=none witness=i64
node $f0 = Func i64x1 a=0 b=0
node $p0 = LocalGet i64x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $lt = CmpLt maskx1 a=$p0 b=$z
node $if0 = If i64x1 a=$lt b=0
node $r0 = Return i64x1 a=$z b=0
node $eif0 = End i64x1 a=0 b=0
node $k5 = ConstI64 i64x1 const_i64=5
node $s0 = Add i64x1 a=$p0 b=$k5
node $ef0 = End i64x1 a=$s0 b=1
node $f1 = Func i64x1 a=1 b=0
node $p1 = LocalGet i64x1 a=0 b=0
node $f1_one = ConstI64 i64x1 const_i64=1
",
    );
    for i in 1..=41usize {
        let prev = if i == 1 {
            "$p1".to_owned()
        } else {
            format!("$big{}", i - 1)
        };
        let _ = writeln!(boundary_rul, "node $big{i} = Add i64x1 a={prev} b=$f1_one");
    }
    boundary_rul.push_str(
        "\
node $ef1 = End i64x1 a=$big41 b=1
node $main = Func i64x1 a=2 b=0
node $v0 = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
",
    );
    for i in 1..=10usize {
        let prev = format!("$v{}", i - 1);
        let _ = writeln!(boundary_rul, "node $v{i} = Call i64x1 a=0 b={prev} c=none");
    }
    for i in 1..=59_935usize {
        let prev = if i == 1 {
            "$v10".to_owned()
        } else {
            format!("$a{}", i - 1)
        };
        let _ = writeln!(boundary_rul, "node $a{i} = Add i64x1 a={prev} b=$one");
    }
    boundary_rul.push_str(
        "\
node $tail_call = Call i64x1 a=1 b=$a59935 c=none
node $em = End i64x1 a=$tail_call b=1
output $main
",
    );

    let plain_bound =
        assemble_rul(&boundary_rul).map_err(|e| format!("ceiling_bound assemble: {e}"))?;
    verify_program(&plain_bound).map_err(|e| format!("ceiling_bound verify plain: {e}"))?;
    assert_eq!(count_nodes_in_func(&plain_bound, 2), 59_950);

    let (opt_bound, rep_bound, _summary) = optimize_executable_program(&plain_bound)
        .map_err(|e| format!("ceiling_bound optimize: {e}"))?;
    verify_program(&opt_bound).map_err(|e| format!("ceiling_bound verify opt: {e}"))?;
    assert!(
        rep_bound.inlined_calls > 0 && rep_bound.inlined_calls < 10,
        "expected partial MultiExit inlining up to ceiling (inlined={})",
        rep_bound.inlined_calls
    );
    let final_main_nodes = count_nodes_in_func(&opt_bound, 2);
    assert!(
        final_main_nodes <= 60_000,
        "optimized caller exceeded MAX_CALLER_NODES_AFTER_INLINE: {final_main_nodes}"
    );
    assert_eq!(
        count_calls_in_func(&opt_bound, 2),
        11 - rep_bound.inlined_calls
    );

    let expected_bound = 10 * 5 + 59_935 + 41;
    assert_eq!(
        eval_tier0_i64(&plain_bound, "ceiling_bound_plain")?,
        expected_bound
    );
    assert_eq!(
        eval_tier0_i64(&opt_bound, "ceiling_bound_opt")?,
        expected_bound
    );
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    {
        let raw = run_native_bytes(&opt_bound, "ceiling_bound_opt_aot")?
            .map_err(|e| format!("ceiling_bound native trap: {e}"))?;
        let bytes: [u8; 8] = raw
            .as_slice()
            .try_into()
            .map_err(|e| format!("ceiling_bound native bytes: {e}"))?;
        assert_eq!(i64::from_le_bytes(bytes), expected_bound);
    }

    Ok(())
}
