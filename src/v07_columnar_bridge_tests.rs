//! Milestone 3c (`v0.7`): Region-as-Arena Columnar SIMD Bridge (`RegionColumn = 0x6A`,
//! `RegionColumnStore = 0x6B`) across single-pass $O(N)$ verifier, `.rul` lossless round-trip,
//! Stage 8 module linker relocation, canonical 8-lane `ReduceSum` (`Tier 0 == ELF64 AOT`
//! bit-for-bit parity), and release AVX2 throughput gate.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::aot::{
    compile_rl_to_executable, compile_to_elf64_bytes, run_compiled_executable,
    run_compiled_scalar_executable, run_compiled_structured_executable, write_arena_data_file,
    AotError, AOT_EXIT_GATHER_OOB,
};
use crate::bytecode::{columnar_func_frame_units, func_frame_units, ElemType, Opcode, RulProgram};
use crate::engine::{
    execute_tier0_interpreter, execute_tier1_stencil, execute_tier2_fused, scalars_equivalent_f64,
    stencil_reduce_sum_f64x8, ExecError, RuntimeValue,
};
use crate::linker::{link_modules, LinkOptions};
use crate::transpiler::{assemble_rul, disassemble_rl, program_to_rul};
use crate::verifier::{verify_module, verify_program, ValueShape, VerifyErrorKind};

static BRIDGE_TEST_SEQ: AtomicU64 = AtomicU64::new(0);

fn test_tmp_path(tag: &str, ext: &str) -> PathBuf {
    let seq = BRIDGE_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "rul_v07_bridge_{tag}_{}_{seq}{ext}",
        std::process::id()
    ))
}

fn run_raw_exit_and_stdout(exe_path: &Path) -> Result<(i32, Vec<u8>), String> {
    // ETXTBSY-safe spawn retry loop for freshly-written temporary executables.
    for attempt in 0..5u32 {
        match Command::new(exe_path)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
        {
            Ok(out) => {
                let code = out.status.code().unwrap_or(-1);
                return Ok((code, out.stdout));
            }
            Err(e) if e.raw_os_error() == Some(26) && attempt < 4 => {
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(e) => return Err(format!("failed to spawn {}: {e}", exe_path.display())),
        }
    }
    Err(format!(
        "ETXTBSY retries exhausted for {}",
        exe_path.display()
    ))
}

fn scalar_f64_of(rv: &RuntimeValue) -> Result<f64, String> {
    match rv {
        RuntimeValue::Scalar(v) => Ok(*v),
        other => Err(format!("expected RuntimeValue::Scalar, got {other:?}")),
    }
}

#[test]
fn test_v07_columnar_bridge_verifier_and_linker() -> Result<(), String> {
    // 1. Positive valid Columnar Kernel Func: read-then-write in-place Fma + BoolMask RegionColumn + ReduceSum,
    //    verifying single-pass O(N) static cost (u64::from(max_len) per columnar op) and columnar stack units.
    let valid_rul = "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=128 witness=f64:plain
proof 2 rule=region_decl target=1 lo=0 hi=128 witness=bool:plain
proof 3 rule=func_sig target=0 lo=2 hi=i64,f64 witness=f64
proof 4 rule=func_sig target=1 lo=0 hi=none witness=f64
proof 5 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 6 rule=func_region_effect func=0 slot=1 pre=leased post=leased
proof 7 rule=func_region_effect func=1 slot=0 pre=owned post=owned
proof 8 rule=func_region_effect func=1 slot=1 pre=owned post=owned
node $f0 = Func f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $n = LocalGet i64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $alpha = LocalGet f64x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=0
node $c1 = ConstF64 f64x1 fg=0 pol=l1 proof=0 tok=pure const=1.5
node $x = RegionColumn f64x4 fg=1 pol=simd proof=0 tok=pure a=0 b=$n
node $m = RegionColumn maskx4 fg=1 pol=simd proof=0 tok=pure a=1 b=$n
node $y = Fma f64x4 fg=1 pol=simd proof=0 tok=pure a=$x b=$alpha c=$c1
node $st = RegionColumnStore f64x4 fg=1 pol=simd proof=0 tok=pure a=0 b=$n c=$y
node $sel = SelectZero f64x4 fg=1 pol=simd proof=0 tok=pure a=$m b=$y
node $sum = ReduceSum f64x1 fg=1 pol=simd proof=0 tok=pure a=$sel b=0
node $ret = Return f64x1 fg=0 pol=l1 proof=0 tok=pure a=$sum b=0
node $f0_end = End f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $f1 = Func f64x1 fg=0 pol=l1 proof=0 tok=pure a=1 b=0
node $len = ConstI64 i64x1 fg=0 pol=l1 proof=0 tok=pure const_i64=4
node $a = ConstF64 f64x1 fg=0 pol=l1 proof=0 tok=pure const=2.0
node $rn0 = RegionNew f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$len
node $rn1 = RegionNew maskx1 fg=0 pol=l1 proof=0 tok=pure a=1 b=$len
node $ls1 = RegionLease maskx1 fg=0 pol=l1 proof=0 tok=pure a=1 b=0
node $res = Call f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=$len c=$a
node $el1 = RegionEndLease maskx1 fg=0 pol=l1 proof=0 tok=pure a=1 b=0
node $r1 = Return f64x1 fg=0 pol=l1 proof=0 tok=pure a=$res b=0
node $f1_end = End f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
output $f1
";
    let prog = assemble_rul(valid_rul).map_err(|e| format!("assemble valid_rul: {e}"))?;
    let summary = verify_program(&prog).map_err(|e| format!("verify valid_rul: {e}"))?;
    assert_eq!(summary.output_shape, ValueShape::Scalar);
    assert_eq!(summary.output_elem, ElemType::F64);
    let cost = summary
        .static_cost
        .ok_or_else(|| "expected StaticCostSummary in CAP_NONE sandbox".to_owned())?;
    // f0 has 6 dynamic columnar ops (RegionColumn x2, Fma, RegionColumnStore, SelectZero, ReduceSum)
    // each charging max_len = 128 -> >= 6 * 128 = 768 steps!
    assert!(
        cost.worst_case_steps >= 6 * 128,
        "expected worst_case_steps >= {}, got {}",
        6 * 128,
        cost.worst_case_steps
    );
    // Stack budget must charge columnar_func_frame_units(12, 1, false) for f0 + func_frame_units(10) for f1.
    let expected_f0_units = columnar_func_frame_units(12, 1, false);
    let expected_f1_units = func_frame_units(10);
    assert!(
        columnar_func_frame_units(24, 1, false) > func_frame_units(24)
            && columnar_func_frame_units(12, 1, true) > func_frame_units(12),
        "larger or math-enabled columnar kernel must charge strictly more stack units than scalar func"
    );
    assert_eq!(
        cost.max_stack_units,
        expected_f0_units + expected_f1_units,
        "max_stack_units must match columnar_func_frame_units(f0) + func_frame_units(f1)"
    );

    // 2. Tier 1 and Tier 2 must fail closed with UnsupportedInColumnarTier on structured/Func programs.
    assert!(matches!(
        execute_tier1_stencil(&prog, &[]),
        Err(ExecError::UnsupportedInColumnarTier)
    ));
    assert!(matches!(
        execute_tier2_fused(&prog, &[]),
        Err(ExecError::UnsupportedInColumnarTier)
    ));

    // 3. Lossless `.rul` <-> `.rl` round-trip (both `b=none` and `b=$len` modes) and disassembly.
    let full_mode_rul = "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=64 witness=f64:plain
proof 2 rule=func_sig target=0 lo=0 hi=none witness=f64
proof 3 rule=func_region_effect func=0 slot=0 pre=owned post=owned
node $f0 = Func f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
node $x = RegionColumn f64x8 fg=1 pol=simd proof=0 tok=pure a=0 b=none
node $st = RegionColumnStore f64x8 fg=1 pol=simd proof=0 tok=pure a=0 b=none c=$x
node $s = ReduceSum f64x1 fg=1 pol=simd proof=0 tok=pure a=$x b=0
node $r = Return f64x1 fg=0 pol=l1 proof=0 tok=pure a=$s b=0
node $e = End f64x1 fg=0 pol=l1 proof=0 tok=pure a=0 b=0
output $f0
";
    for (tag, src) in [("explicit_len", valid_rul), ("full_region", full_mode_rul)] {
        let p1 = assemble_rul(src).map_err(|e| format!("assemble {tag}: {e}"))?;
        let b1 = p1.to_rl_bytes();
        let p1_dec = RulProgram::from_rl_bytes(&b1).map_err(|e| format!("decode {tag}: {e}"))?;
        let rul_rt = program_to_rul(&p1_dec);
        let p2 = assemble_rul(&rul_rt).map_err(|e| format!("re-assemble {tag}: {e}"))?;
        let b2 = p2.to_rl_bytes();
        assert_eq!(b1, b2, "{tag}: lossless .rul <-> .rl round-trip mismatch");
        let disasm = disassemble_rl(&p1_dec);
        assert!(
            disasm.contains("RegionColumn") && disasm.contains("RegionColumnStore"),
            "{tag}: disassemble_rl missing columnar bridge opcodes:\n{disasm}"
        );
    }

    // 4. Negative verifier checks:
    // 4a. RegionColumn / RegionColumnStore outside a Func scope -> InvalidControlFlow.
    let outside_func_cases = [
        "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=16 witness=f64:plain
node $x = RegionColumn f64x4 a=0 b=none
node $s = ReduceSum f64x1 a=$x b=0
output $s
",
        "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=16 witness=f64:plain
node $z = ConstF64 f64x1 const=1.0
node $st = RegionColumnStore f64x4 a=0 b=none c=$z
output $z
",
    ];
    for (i, src) in outside_func_cases.iter().enumerate() {
        let p = assemble_rul(src).map_err(|e| format!("outside_func[{i}]: {e}"))?;
        let err = verify_program(&p)
            .err()
            .ok_or_else(|| format!("outside_func[{i}] should fail verification"))?;
        assert!(
            matches!(err.kind, VerifyErrorKind::InvalidControlFlow(_)),
            "outside_func[{i}]: expected InvalidControlFlow, got {:?}",
            err.kind
        );
    }

    // 4b. Mixing structured control-flow / call / syscall / region-resize opcodes inside a Columnar Kernel Func
    //     (both BEFORE and AFTER RegionColumn) -> InvalidControlFlow.
    let mixed_cases: &[(&str, &str)] = &[
        (
            "Block_before",
            "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=16 witness=f64:plain
proof 2 rule=func_sig target=0 lo=0 hi=none witness=f64
proof 3 rule=func_region_effect func=0 slot=0 pre=owned post=owned
node $f0 = Func f64x1 a=0 b=0
node $blk = Block i64x1 a=0 b=0
node $bend = End i64x1 a=0 b=0
node $x = RegionColumn f64x4 a=0 b=none
node $s = ReduceSum f64x1 a=$x b=0
node $r = Return f64x1 a=$s b=0
node $end = End f64x1 a=0 b=0
output $f0
",
        ),
        (
            "Block_after",
            "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=16 witness=f64:plain
proof 2 rule=func_sig target=0 lo=0 hi=none witness=f64
proof 3 rule=func_region_effect func=0 slot=0 pre=owned post=owned
node $f0 = Func f64x1 a=0 b=0
node $x = RegionColumn f64x4 a=0 b=none
node $s = ReduceSum f64x1 a=$x b=0
node $blk = Block i64x1 a=0 b=0
node $bend = End i64x1 a=0 b=0
node $r = Return f64x1 a=$s b=0
node $end = End f64x1 a=0 b=0
output $f0
",
        ),
        (
            "Loop_after",
            "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=16 witness=f64:plain
proof 2 rule=loop_bound target=0 lo=0 hi=4 witness=0
proof 3 rule=func_sig target=0 lo=0 hi=none witness=f64
proof 4 rule=func_region_effect func=0 slot=0 pre=owned post=owned
node $f0 = Func f64x1 a=0 b=0
node $x = RegionColumn f64x4 a=0 b=none
node $s = ReduceSum f64x1 a=$x b=0
node $lp = Loop i64x1 proof=2 a=0 b=0
node $lend = End i64x1 a=0 b=0
node $r = Return f64x1 a=$s b=0
node $end = End f64x1 a=0 b=0
output $f0
",
        ),
        (
            "If_before",
            "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=16 witness=f64:plain
proof 2 rule=func_sig target=0 lo=0 hi=none witness=f64
proof 3 rule=func_region_effect func=0 slot=0 pre=owned post=owned
node $f0 = Func f64x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $c = CmpEq maskx1 a=$z b=$z
node $if = If i64x1 a=$c b=0
node $iend = End i64x1 a=0 b=0
node $x = RegionColumn f64x4 a=0 b=none
node $s = ReduceSum f64x1 a=$x b=0
node $r = Return f64x1 a=$s b=0
node $end = End f64x1 a=0 b=0
output $f0
",
        ),
        (
            "Call_after",
            "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=16 witness=f64:plain
proof 2 rule=func_sig target=0 lo=0 hi=none witness=f64
proof 3 rule=func_sig target=1 lo=0 hi=none witness=f64
proof 4 rule=func_region_effect func=0 slot=none
proof 5 rule=func_region_effect func=1 slot=0 pre=owned post=owned
node $f0 = Func f64x1 a=0 b=0
node $c = ConstF64 f64x1 const=1.0
node $r0 = Return f64x1 a=$c b=0
node $e0 = End f64x1 a=0 b=0
node $f1 = Func f64x1 a=1 b=0
node $x = RegionColumn f64x4 a=0 b=none
node $s = ReduceSum f64x1 a=$x b=0
node $cl = Call f64x1 a=0 b=none c=none
node $r1 = Return f64x1 a=$s b=0
node $e1 = End f64x1 a=0 b=0
output $f1
",
        ),
        (
            "RegionNew_before",
            "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=16 witness=f64:plain
proof 2 rule=func_sig target=0 lo=0 hi=none witness=f64
proof 3 rule=func_region_effect func=0 slot=0 pre=owned post=owned
node $f0 = Func f64x1 a=0 b=0
node $n = ConstI64 i64x1 const_i64=4
node $rn = RegionNew f64x1 a=0 b=$n
node $x = RegionColumn f64x4 a=0 b=none
node $s = ReduceSum f64x1 a=$x b=0
node $r = Return f64x1 a=$s b=0
node $e0 = End f64x1 a=0 b=0
output $f0
",
        ),
        (
            "RegionGrow_after",
            "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=16 witness=f64:plain
proof 2 rule=func_sig target=0 lo=0 hi=none witness=f64
proof 3 rule=func_region_effect func=0 slot=0 pre=owned post=owned
node $f0 = Func f64x1 a=0 b=0
node $n = ConstI64 i64x1 const_i64=4
node $x = RegionColumn f64x4 a=0 b=none
node $s = ReduceSum f64x1 a=$x b=0
node $rg = RegionGrow i64x1 a=0 b=$n
node $r = Return f64x1 a=$s b=0
node $e0 = End f64x1 a=0 b=0
output $f0
",
        ),
        (
            "SysClockGettime_after",
            "\
cap CLOCK
proof 1 rule=region_decl target=0 lo=0 hi=16 witness=f64:plain
proof 2 rule=func_sig target=0 lo=0 hi=none witness=f64
proof 3 rule=func_region_effect func=0 slot=0 pre=owned post=owned
node $f0 = Func f64x1 a=0 b=0
node $c1 = ConstI64 i64x1 const_i64=1
node $x = RegionColumn f64x4 a=0 b=none
node $s = ReduceSum f64x1 a=$x b=0
node $t = SysClockGettime i64x1 a=$c1 b=0
node $r = Return f64x1 a=$s b=0
node $e0 = End f64x1 a=0 b=0
output $f0
",
        ),
    ];
    for &(tag, src) in mixed_cases {
        let p = assemble_rul(src).map_err(|e| format!("mixed[{tag}]: {e}"))?;
        let err = verify_program(&p)
            .err()
            .ok_or_else(|| format!("mixed[{tag}] should be rejected"))?;
        assert!(
            matches!(err.kind, VerifyErrorKind::InvalidControlFlow(_)),
            "mixed[{tag}]: expected InvalidControlFlow, got {:?}",
            err.kind
        );
    }

    // 4c. Region footprint & typestate checks (`dom(f)`, `MutationUnderLiveLease`, `UseOfMovedRegion`).
    let outside_dom = "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=16 witness=f64:plain
proof 2 rule=func_sig target=0 lo=0 hi=none witness=f64
proof 3 rule=func_region_effect func=0 slot=none
node $f0 = Func f64x1 a=0 b=0
node $x = RegionColumn f64x4 a=0 b=none
node $s = ReduceSum f64x1 a=$x b=0
node $r = Return f64x1 a=$s b=0
node $e0 = End f64x1 a=0 b=0
output $f0
";
    let p_dom = assemble_rul(outside_dom).map_err(|e| format!("outside_dom: {e}"))?;
    assert!(matches!(
        verify_program(&p_dom).err().map(|d| d.kind),
        Some(VerifyErrorKind::RegionOutsideFootprint { slot: 0 })
    ));

    let store_leased = "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=16 witness=f64:plain
proof 2 rule=func_sig target=0 lo=0 hi=none witness=void
proof 3 rule=func_sig target=1 lo=0 hi=none witness=i64
proof 4 rule=func_region_effect func=0 slot=0 pre=leased post=leased
proof 5 rule=func_region_effect func=1 slot=0 pre=owned post=owned
node $f0 = Func i64x1 a=0 b=0
node $x = RegionColumn f64x4 a=0 b=none
node $st = RegionColumnStore f64x4 a=0 b=none c=$x
node $e0 = End i64x1 a=0 b=0
node $f1 = Func i64x1 a=1 b=0
node $z = ConstI64 i64x1 const_i64=0
node $r1 = Return i64x1 a=$z b=0
node $e1 = End i64x1 a=0 b=0
output $f1
";
    let p_leased = assemble_rul(store_leased).map_err(|e| format!("store_leased: {e}"))?;
    assert!(matches!(
        verify_program(&p_leased).err().map(|d| d.kind),
        Some(VerifyErrorKind::MutationUnderLiveLease { slot: 0 })
    ));

    let store_moved = "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=16 witness=f64:plain
proof 2 rule=region_decl target=1 lo=0 hi=16 witness=f64:plain
proof 3 rule=func_sig target=0 lo=0 hi=none witness=void
proof 4 rule=func_sig target=1 lo=0 hi=none witness=i64
proof 5 rule=func_region_effect func=0 slot=0 pre=moved post=moved
proof 6 rule=func_region_effect func=0 slot=1 pre=owned post=owned
proof 7 rule=func_region_effect func=1 slot=0 pre=owned post=owned
proof 8 rule=func_region_effect func=1 slot=1 pre=owned post=owned
node $f0 = Func i64x1 a=0 b=0
node $x = RegionColumn f64x4 a=1 b=none
node $st = RegionColumnStore f64x4 a=0 b=none c=$x
node $e0 = End i64x1 a=0 b=0
node $f1 = Func i64x1 a=1 b=0
node $z = ConstI64 i64x1 const_i64=0
node $r1 = Return i64x1 a=$z b=0
node $e1 = End i64x1 a=0 b=0
output $f1
";
    let p_moved = assemble_rul(store_moved).map_err(|e| format!("store_moved: {e}"))?;
    assert!(matches!(
        verify_program(&p_moved).err().map(|d| d.kind),
        Some(VerifyErrorKind::UseOfMovedRegion { slot: 0 })
    ));

    // 4d. Mismatched `len_key` across RegionColumn / RegionColumnStore / binary ops -> ShapeMismatch.
    let len_key_mismatch = "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=16 witness=f64:plain
proof 2 rule=region_decl target=1 lo=0 hi=16 witness=f64:plain
proof 3 rule=func_sig target=0 lo=2 hi=i64,i64 witness=f64
proof 4 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 5 rule=func_region_effect func=0 slot=1 pre=owned post=owned
node $f0 = Func f64x1 a=0 b=0
node $n0 = LocalGet i64x1 a=0 b=0
node $n1 = LocalGet i64x1 a=1 b=0
node $x = RegionColumn f64x4 a=0 b=$n0
node $y = RegionColumn f64x4 a=1 b=$n1
node $z = Add f64x4 a=$x b=$y
node $s = ReduceSum f64x1 a=$z b=0
node $r = Return f64x1 a=$s b=0
node $e = End f64x1 a=0 b=0
output $f0
";
    let p_len_mis = assemble_rul(len_key_mismatch).map_err(|e| format!("len_key_mismatch: {e}"))?;
    assert!(matches!(
        verify_program(&p_len_mis).err().map(|d| d.kind),
        Some(VerifyErrorKind::ShapeMismatch { .. })
    ));

    // 4e. RegionColumnStore with CompactedRegionCol -> ShapeMismatch.
    let store_compacted = "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=16 witness=f64:plain
proof 2 rule=region_decl target=1 lo=0 hi=16 witness=bool:plain
proof 3 rule=func_sig target=0 lo=0 hi=none witness=void
proof 4 rule=func_sig target=1 lo=0 hi=none witness=i64
proof 5 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 6 rule=func_region_effect func=0 slot=1 pre=leased post=leased
proof 7 rule=func_region_effect func=1 slot=0 pre=owned post=owned
proof 8 rule=func_region_effect func=1 slot=1 pre=owned post=owned
node $f0 = Func i64x1 a=0 b=0
node $x = RegionColumn f64x4 a=0 b=none
node $m = RegionColumn maskx4 a=1 b=none
node $c = FilterCompact f64x4 a=$m b=$x
node $st = RegionColumnStore f64x4 a=0 b=none c=$c
node $e0 = End i64x1 a=0 b=0
node $f1 = Func i64x1 a=1 b=0
node $z = ConstI64 i64x1 const_i64=0
node $r1 = Return i64x1 a=$z b=0
node $e1 = End i64x1 a=0 b=0
output $f1
";
    let p_comp = assemble_rul(store_compacted).map_err(|e| format!("store_compacted: {e}"))?;
    assert!(matches!(
        verify_program(&p_comp).err().map(|d| d.kind),
        Some(VerifyErrorKind::ShapeMismatch { .. })
    ));

    // 4f. Aliasing hazards: RegionColumnStore(slot) before RegionColumn(slot), or double RegionColumnStore(slot).
    let store_then_read = "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=16 witness=f64:plain
proof 2 rule=region_decl target=1 lo=0 hi=16 witness=f64:plain
proof 3 rule=func_sig target=0 lo=0 hi=none witness=f64
proof 4 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 5 rule=func_region_effect func=0 slot=1 pre=owned post=owned
node $f0 = Func f64x1 a=0 b=0
node $x = RegionColumn f64x4 a=1 b=none
node $st = RegionColumnStore f64x4 a=0 b=none c=$x
node $bad = RegionColumn f64x4 a=0 b=none
node $s = ReduceSum f64x1 a=$bad b=0
node $r = Return f64x1 a=$s b=0
node $e = End f64x1 a=0 b=0
output $f0
";
    let p_alias1 = assemble_rul(store_then_read).map_err(|e| format!("store_then_read: {e}"))?;
    assert!(matches!(
        verify_program(&p_alias1).err().map(|d| d.kind),
        Some(VerifyErrorKind::InvalidControlFlow(_))
    ));

    let double_store = "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=16 witness=f64:plain
proof 2 rule=func_sig target=0 lo=0 hi=none witness=f64
proof 3 rule=func_region_effect func=0 slot=0 pre=owned post=owned
node $f0 = Func f64x1 a=0 b=0
node $x = RegionColumn f64x4 a=0 b=none
node $st1 = RegionColumnStore f64x4 a=0 b=none c=$x
node $st2 = RegionColumnStore f64x4 a=0 b=none c=$x
node $s = ReduceSum f64x1 a=$x b=0
node $r = Return f64x1 a=$s b=0
node $e = End f64x1 a=0 b=0
output $f0
";
    let p_alias2 = assemble_rul(double_store).map_err(|e| format!("double_store: {e}"))?;
    assert!(matches!(
        verify_program(&p_alias2).err().map(|d| d.kind),
        Some(VerifyErrorKind::InvalidControlFlow(_))
    ));

    // 5. Stage 8 Linker relocation: link a Columnar Kernel module AFTER `stdlib/vec.rul`
    //    so its region slots 0, 1 shift by `+3` to global slots 3, 4!
    let vec_src = std::fs::read_to_string("stdlib/vec.rul")
        .map_err(|e| format!("read stdlib/vec.rul: {e}"))?;
    let vec_mod = assemble_rul(&vec_src).map_err(|e| format!("assemble stdlib/vec.rul: {e}"))?;
    verify_module(&vec_mod).map_err(|e| format!("verify stdlib/vec.rul: {e}"))?;

    let col_mod_src = "\
cap NONE
export func main 1
proof 1 rule=region_decl target=0 lo=0 hi=32 witness=f64:plain
proof 2 rule=region_decl target=1 lo=0 hi=32 witness=f64:plain
proof 3 rule=loop_bound target=0 lo=0 hi=32 witness=0
proof 4 rule=func_sig target=0 lo=1 hi=i64 witness=f64
proof 5 rule=func_sig target=1 lo=0 hi=none witness=f64
proof 6 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 7 rule=func_region_effect func=0 slot=1 pre=leased post=leased
proof 8 rule=func_region_effect func=1 slot=0 pre=owned post=owned
proof 9 rule=func_region_effect func=1 slot=1 pre=owned post=owned
node $f0 = Func f64x1 a=0 b=0
node $n = LocalGet i64x1 a=0 b=0
node $x = RegionColumn f64x4 a=0 b=$n
node $y = RegionColumn f64x4 a=1 b=$n
node $p = Mul f64x4 a=$x b=$y
node $st = RegionColumnStore f64x4 a=0 b=$n c=$p
node $sum = ReduceSum f64x1 a=$p b=0
node $ret0 = Return f64x1 a=$sum b=0
node $e0 = End f64x1 a=0 b=0
node $f1 = Func f64x1 a=1 b=0
node $len = ConstI64 i64x1 const_i64=5
node $rn0 = RegionNew f64x1 a=0 b=$len
node $rn1 = RegionNew f64x1 a=1 b=$len
node $i0 = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $seti = LocalSet i64x1 a=0 b=$i0
node $c_half = ConstF64 f64x1 const=0.5
node $c_two = ConstF64 f64x1 const=2.25
node $lp = Loop i64x1 proof=3 a=0 b=0
node $iv = LocalGet i64x1 a=0 b=0
node $lt = CmpLt maskx1 a=$iv b=$len
node $if = If i64x1 a=$lt b=0
node $ivf = Cast f64x1 a=$iv b=0
node $vx = Add f64x1 a=$ivf b=$c_half
node $vy = Add f64x1 a=$ivf b=$c_two
node $s0 = RegionStore f64x1 a=0 b=$iv c=$vx
node $s1 = RegionStore f64x1 a=1 b=$iv c=$vy
node $inext = Add i64x1 a=$iv b=$one
node $upd = LocalSet i64x1 a=0 b=$inext
node $br = Br i64x1 a=1 b=0
node $ifend = End i64x1 a=0 b=0
node $lpend = End i64x1 a=0 b=0
node $ls = RegionLease f64x1 a=1 b=0
node $out = Call f64x1 a=0 b=$len c=none
node $els = RegionEndLease f64x1 a=1 b=0
node $r1 = Return f64x1 a=$out b=0
node $e1 = End f64x1 a=0 b=0
output $f1
";
    let col_mod = assemble_rul(col_mod_src).map_err(|e| format!("assemble col_mod: {e}"))?;
    verify_module(&col_mod).map_err(|e| format!("verify col_mod: {e}"))?;

    let link_report = link_modules(
        &[vec_mod, col_mod],
        &LinkOptions {
            entry_export: Some("main".to_owned()),
            capability_mask: None,
        },
    )
    .map_err(|e| format!("link_modules: {e}"))?;
    let linked = link_report.program;
    verify_program(&linked).map_err(|e| format!("verify linked: {e}"))?;

    // Verify Stage 8 shifted RegionColumn slots 0->3, 1->4 and RegionColumnStore slot 0->3
    // while keeping function-relative `len_node = 1` intact!
    let mut saw_col3 = false;
    let mut saw_col4 = false;
    let mut saw_store3 = false;
    for nf in &linked.nodes {
        match nf.opcode {
            Opcode::RegionColumn => {
                assert_eq!(
                    nf.in_b, 1,
                    "RegionColumn len_node must stay function-relative (1)"
                );
                if nf.in_a == 3 {
                    saw_col3 = true;
                } else if nf.in_a == 4 {
                    saw_col4 = true;
                }
            }
            Opcode::RegionColumnStore => {
                let (slot, len_raw) = nf.decode_in_a_u16_pair();
                assert_eq!(
                    len_raw, 1,
                    "RegionColumnStore len_node high 16 bits must stay function-relative (1)"
                );
                if slot == 3 {
                    saw_store3 = true;
                }
            }
            _ => {}
        }
    }
    assert!(
        saw_col3 && saw_col4 && saw_store3,
        "expected relocated slots (3, 4, store 3), got ({saw_col3}, {saw_col4}, {saw_store3})"
    );

    // Execute linked binary through Tier 0 == ELF64 AOT and check exact bit parity!
    let t0 = execute_tier0_interpreter(&linked, &[]).map_err(|e| format!("linked Tier0: {e}"))?;
    let t0_val = scalar_f64_of(&t0.output)?;
    let exe_path = test_tmp_path("linked_col", "");
    let report = compile_rl_to_executable(&linked, &exe_path)
        .map_err(|e| format!("linked AOT compile: {e}"))?;
    assert!(
        report.simd_vectorized,
        "linked Columnar Kernel must set simd_vectorized == true"
    );
    if cfg!(target_arch = "x86_64") {
        assert!(
            report.avx2_vectorized,
            "linked Columnar Kernel must set avx2_vectorized == true on x86_64"
        );
    }
    let aot_res = run_compiled_scalar_executable(&exe_path);
    let _ = std::fs::remove_file(&exe_path);
    let aot_val = aot_res.map_err(|e| format!("linked AOT exec: {e}"))?;
    assert_eq!(
        t0_val.to_bits(),
        aot_val.to_bits(),
        "linked Tier 0 ({t0_val}) != AOT ({aot_val})"
    );
    Ok(())
}

/// Builds a structured program that populates `F64` regions 0 & 1 and `BoolMask` region 2
/// with `n` non-trivial fractional floats, invokes a Columnar Kernel `Func` via `Call` and
/// `CallIndirect` under `RegionLease` (`pre=leased`), and returns the combined `F64` result.
fn build_leased_multiop_program(n: usize) -> Result<RulProgram, String> {
    let max_len = n.max(16);
    let loop_bound = n.saturating_add(2);
    let src = format!(
        "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi={max_len} witness=f64:plain
proof 2 rule=region_decl target=1 lo=0 hi={max_len} witness=f64:plain
proof 3 rule=region_decl target=2 lo=0 hi={max_len} witness=bool:plain
proof 4 rule=loop_bound target=0 lo=0 hi={loop_bound} witness=0
proof 5 rule=func_sig target=0 lo=2 hi=i64,f64 witness=f64
proof 6 rule=func_sig target=1 lo=0 hi=none witness=f64
proof 7 rule=func_region_effect func=0 slot=0 pre=leased post=leased
proof 8 rule=func_region_effect func=0 slot=1 pre=leased post=leased
proof 9 rule=func_region_effect func=0 slot=2 pre=leased post=leased
proof 10 rule=func_region_effect func=1 slot=0 pre=owned post=owned
proof 11 rule=func_region_effect func=1 slot=1 pre=owned post=owned
proof 12 rule=func_region_effect func=1 slot=2 pre=owned post=owned
call_table 0 funcs=0
node $f0 = Func f64x1 a=0 b=0
node $klen = LocalGet i64x1 a=0 b=0
node $scale = LocalGet f64x1 a=1 b=0
node $c_bias = ConstF64 f64x1 const=0.125
node $c_floor_off = ConstF64 f64x1 const=3.75
node $c_thr = ConstF64 f64x1 const=0.25
node $xa = RegionColumn f64x4 a=0 b=$klen
node $xb = RegionColumn f64x4 a=1 b=$klen
node $xm = RegionColumn maskx4 a=2 b=$klen
node $fma1 = Fma f64x4 a=$xa b=$scale c=$xb
node $abs1 = Abs f64x4 a=$fma1 b=0
node $add1 = Add f64x4 a=$abs1 b=$c_bias
node $sq1 = Sqrt f64x4 a=$add1 b=0
node $fl1 = Floor f64x4 a=$sq1 b=0
node $ce1 = Ceil f64x4 a=$sq1 b=0
node $mix = Add f64x4 a=$fl1 b=$ce1
node $mn = Min f64x4 a=$sq1 b=$c_floor_off
node $mx = Max f64x4 a=$mn b=$c_bias
node $val = Add f64x4 a=$mx b=$mix
node $gt = CmpGt maskx4 a=$xa b=$c_thr
node $comb = MaskOr maskx4 a=$gt b=$xm
node $sel = SelectZero f64x4 a=$comb b=$val
node $rsum = ReduceSum f64x1 a=$sel b=0
node $rmax = ReduceMax f64x1 a=$sel b=0
node $rmin = ReduceMin f64x1 a=$sel b=0
node $k_comb = Add f64x1 a=$rsum b=$rmax
node $k_out = Sub f64x1 a=$k_comb b=$rmin
node $ret0 = Return f64x1 a=$k_out b=0
node $e0 = End f64x1 a=0 b=0
node $f1 = Func f64x1 a=1 b=0
node $n = ConstI64 i64x1 const_i64={n}
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $mask3 = ConstI64 i64x1 const_i64=3
node $c_step_a = ConstF64 f64x1 const=0.37123456789
node $c_off_a = ConstF64 f64x1 const=-1.135792468
node $c_step_b = ConstF64 f64x1 const=0.19384726153
node $c_off_b = ConstF64 f64x1 const=0.61803398875
node $c_scale = ConstF64 f64x1 const=1.375
node $rn0 = RegionNew f64x1 a=0 b=$n
node $rn1 = RegionNew f64x1 a=1 b=$n
node $rn2 = RegionNew maskx1 a=2 b=$n
node $si = LocalSet i64x1 a=0 b=$z
node $lp = Loop i64x1 proof=4 a=0 b=0
node $iv = LocalGet i64x1 a=0 b=0
node $lt = CmpLt maskx1 a=$iv b=$n
node $if = If i64x1 a=$lt b=0
node $ivf = Cast f64x1 a=$iv b=0
node $va = Fma f64x1 a=$ivf b=$c_step_a c=$c_off_a
node $vb = Fma f64x1 a=$ivf b=$c_step_b c=$c_off_b
node $m_rem = BitAnd i64x1 a=$iv b=$mask3
node $m_bit = CmpEq maskx1 a=$m_rem b=$z
node $st0 = RegionStore f64x1 a=0 b=$iv c=$va
node $st1 = RegionStore f64x1 a=1 b=$iv c=$vb
node $st2 = RegionStore maskx1 a=2 b=$iv c=$m_bit
node $inext = Add i64x1 a=$iv b=$one
node $upd = LocalSet i64x1 a=0 b=$inext
node $br = Br i64x1 a=1 b=0
node $iend = End i64x1 a=0 b=0
node $lend = End i64x1 a=0 b=0
node $l0 = RegionLease f64x1 a=0 b=0
node $l1 = RegionLease f64x1 a=1 b=0
node $l2 = RegionLease maskx1 a=2 b=0
node $direct = Call f64x1 a=0 b=$n c=$c_scale
node $indir = CallIndirect f64x1 table=0 idx=$z b=$n c=$c_scale
node $u2 = RegionEndLease maskx1 a=2 b=0
node $u1 = RegionEndLease f64x1 a=1 b=0
node $u0 = RegionEndLease f64x1 a=0 b=0
node $tot = Add f64x1 a=$direct b=$indir
node $r1 = Return f64x1 a=$tot b=0
node $e1 = End f64x1 a=0 b=0
output $f1
"
    );
    assemble_rul(&src).map_err(|e| format!("assemble leased_multiop(n={n}): {e}"))
}

/// Builds a program testing in-place `RegionColumnStore` on `Owned` `F64` + `BoolMask` regions
/// (void Columnar Kernel `Func`) followed by a `FilterCompact` -> `ReduceSum` Columnar Kernel!
fn build_inplace_and_filter_program(n: usize) -> Result<RulProgram, String> {
    let max_len = n.max(16);
    let loop_bound = n.saturating_add(2);
    let src = format!(
        "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi={max_len} witness=f64:plain
proof 2 rule=region_decl target=1 lo=0 hi={max_len} witness=bool:plain
proof 3 rule=loop_bound target=0 lo=0 hi={loop_bound} witness=0
proof 4 rule=func_sig target=0 lo=2 hi=f64,f64 witness=void
proof 5 rule=func_sig target=1 lo=0 hi=none witness=f64
proof 6 rule=func_sig target=2 lo=0 hi=none witness=f64
proof 7 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 8 rule=func_region_effect func=0 slot=1 pre=owned post=owned
proof 9 rule=func_region_effect func=1 slot=0 pre=leased post=leased
proof 10 rule=func_region_effect func=1 slot=1 pre=leased post=leased
proof 11 rule=func_region_effect func=2 slot=0 pre=owned post=owned
proof 12 rule=func_region_effect func=2 slot=1 pre=owned post=owned
node $f0 = Func i64x1 a=0 b=0
node $alpha = LocalGet f64x1 a=0 b=0
node $beta = LocalGet f64x1 a=1 b=0
node $thr = ConstF64 f64x1 const=0.5
node $x = RegionColumn f64x4 a=0 b=none
node $y = Fma f64x4 a=$x b=$alpha c=$beta
node $m = CmpGt maskx4 a=$y b=$thr
node $st_x = RegionColumnStore f64x4 a=0 b=none c=$y
node $st_m = RegionColumnStore maskx4 a=1 b=none c=$m
node $e0 = End i64x1 a=0 b=0
node $f1 = Func f64x1 a=1 b=0
node $rx = RegionColumn f64x4 a=0 b=none
node $rm = RegionColumn maskx4 a=1 b=none
node $fc = FilterCompact f64x4 a=$rm b=$rx
node $sum = ReduceSum f64x1 a=$fc b=0
node $ret1 = Return f64x1 a=$sum b=0
node $e1 = End f64x1 a=0 b=0
node $f2 = Func f64x1 a=2 b=0
node $n = ConstI64 i64x1 const_i64={n}
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $step = ConstF64 f64x1 const=0.2718281828459
node $bias = ConstF64 f64x1 const=-0.7320508075688
node $ka = ConstF64 f64x1 const=1.125
node $kb = ConstF64 f64x1 const=0.3125
node $rn0 = RegionNew f64x1 a=0 b=$n
node $rn1 = RegionNew maskx1 a=1 b=$n
node $si = LocalSet i64x1 a=0 b=$z
node $lp = Loop i64x1 proof=3 a=0 b=0
node $iv = LocalGet i64x1 a=0 b=0
node $lt = CmpLt maskx1 a=$iv b=$n
node $if = If i64x1 a=$lt b=0
node $ivf = Cast f64x1 a=$iv b=0
node $vx = Fma f64x1 a=$ivf b=$step c=$bias
node $s0 = RegionStore f64x1 a=0 b=$iv c=$vx
node $inext = Add i64x1 a=$iv b=$one
node $upd = LocalSet i64x1 a=0 b=$inext
node $br = Br i64x1 a=1 b=0
node $iend = End i64x1 a=0 b=0
node $lend = End i64x1 a=0 b=0
node $call_tr = Call i64x1 a=0 b=$ka c=$kb
node $ls0 = RegionLease f64x1 a=0 b=0
node $ls1 = RegionLease maskx1 a=1 b=0
node $fsum = Call f64x1 a=1 b=none c=none
node $el1 = RegionEndLease maskx1 a=1 b=0
node $el0 = RegionEndLease f64x1 a=0 b=0
node $r2 = Return f64x1 a=$fsum b=0
node $e2 = End f64x1 a=0 b=0
output $f2
"
    );
    assemble_rul(&src).map_err(|e| format!("assemble inplace_and_filter(n={n}): {e}"))
}

/// Builds a program exercising vectorized AVX2 `Ln` + `Exp` inside a Columnar Kernel `Func`.
fn build_transcendental_program(n: usize) -> Result<RulProgram, String> {
    let max_len = n.max(16);
    let loop_bound = n.saturating_add(2);
    let src = format!(
        "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi={max_len} witness=f64:plain
proof 2 rule=loop_bound target=0 lo=0 hi={loop_bound} witness=0
proof 3 rule=func_sig target=0 lo=0 hi=none witness=f64
proof 4 rule=func_sig target=1 lo=0 hi=none witness=f64
proof 5 rule=func_region_effect func=0 slot=0 pre=leased post=leased
proof 6 rule=func_region_effect func=1 slot=0 pre=owned post=owned
node $f0 = Func f64x1 a=0 b=0
node $x = RegionColumn f64x4 a=0 b=none
node $lx = Ln f64x4 a=$x b=0
node $c_half = ConstF64 f64x1 const=0.5
node $hlx = Mul f64x4 a=$lx b=$c_half
node $ex = Exp f64x4 a=$hlx b=0
node $sum = ReduceSum f64x1 a=$ex b=0
node $ret0 = Return f64x1 a=$sum b=0
node $e0 = End f64x1 a=0 b=0
node $f1 = Func f64x1 a=1 b=0
node $n = ConstI64 i64x1 const_i64={n}
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $step = ConstF64 f64x1 const=0.05
node $base = ConstF64 f64x1 const=1.0
node $rn0 = RegionNew f64x1 a=0 b=$n
node $si = LocalSet i64x1 a=0 b=$z
node $lp = Loop i64x1 proof=2 a=0 b=0
node $iv = LocalGet i64x1 a=0 b=0
node $lt = CmpLt maskx1 a=$iv b=$n
node $if = If i64x1 a=$lt b=0
node $ivf = Cast f64x1 a=$iv b=0
node $vx = Fma f64x1 a=$ivf b=$step c=$base
node $s0 = RegionStore f64x1 a=0 b=$iv c=$vx
node $inext = Add i64x1 a=$iv b=$one
node $upd = LocalSet i64x1 a=0 b=$inext
node $br = Br i64x1 a=1 b=0
node $iend = End i64x1 a=0 b=0
node $lend = End i64x1 a=0 b=0
node $ls = RegionLease f64x1 a=0 b=0
node $ans = Call f64x1 a=0 b=none c=none
node $el = RegionEndLease f64x1 a=0 b=0
node $r1 = Return f64x1 a=$ans b=0
node $e1 = End f64x1 a=0 b=0
output $f1
"
    );
    assemble_rul(&src).map_err(|e| format!("assemble transcendental(n={n}): {e}"))
}

#[test]
fn test_v07_columnar_bridge_tier0_vs_aot_avx2() -> Result<(), String> {
    // 0. Direct unit sanity check for canonical 8-lane `stencil_reduce_sum_f64x8` tail order.
    let tail_data: Vec<f64> = (0..13)
        .map(|i| (i as f64) * 0.371_234_567_89 - 1.135_792_468)
        .collect();
    let mut expected_acc = [0.0f64; 8];
    for (k, &v) in tail_data.iter().enumerate() {
        if let Some(lane) = expected_acc.get_mut(k & 7) {
            *lane += v;
        }
    }
    let expected_sum = (((expected_acc[0] + expected_acc[1])
        + (expected_acc[2] + expected_acc[3]))
        + (expected_acc[4] + expected_acc[5]))
        + (expected_acc[6] + expected_acc[7]);
    assert_eq!(
        stencil_reduce_sum_f64x8(&tail_data).to_bits(),
        expected_sum.to_bits()
    );

    // 1. Exact bit-for-bit Tier 0 == ELF64 AOT across all required lengths:
    //    0, 1, 3, 4, 5, 7, 8, 9, 13, 1024, 10_003.
    let lengths = [0usize, 1, 3, 4, 5, 7, 8, 9, 13, 1024, 10_003];
    for &n in &lengths {
        // 1a. Leased multi-column AVX2 kernel called via both Call and CallIndirect.
        let prog_leased = build_leased_multiop_program(n)?;
        let t0 = execute_tier0_interpreter(&prog_leased, &[])
            .map_err(|e| format!("leased(n={n}) Tier0: {e}"))?;
        let t0_val = scalar_f64_of(&t0.output)?;
        let exe_path = test_tmp_path(&format!("leased_{n}"), "");
        let report = compile_rl_to_executable(&prog_leased, &exe_path)
            .map_err(|e| format!("leased(n={n}) AOT compile: {e}"))?;
        assert!(
            report.simd_vectorized,
            "leased(n={n}) must set simd_vectorized == true"
        );
        if cfg!(target_arch = "x86_64") {
            assert!(
                report.avx2_vectorized,
                "leased(n={n}) must set avx2_vectorized == true on x86_64"
            );
        }
        let aot_res = run_compiled_scalar_executable(&exe_path);
        let _ = std::fs::remove_file(&exe_path);
        let aot_val = aot_res.map_err(|e| format!("leased(n={n}) AOT exec: {e}"))?;
        assert_eq!(
            t0_val.to_bits(),
            aot_val.to_bits(),
            "leased(n={n}) bit mismatch: Tier0={t0_val} (0x{:016x}) vs AOT={aot_val} (0x{:016x})",
            t0_val.to_bits(),
            aot_val.to_bits()
        );

        // 1b. Owned in-place RegionColumnStore (F64 + BoolMask) -> FilterCompact -> ReduceSum.
        let prog_inplace = build_inplace_and_filter_program(n)?;
        let t0_i = execute_tier0_interpreter(&prog_inplace, &[])
            .map_err(|e| format!("inplace(n={n}) Tier0: {e}"))?;
        let t0_i_val = scalar_f64_of(&t0_i.output)?;
        let exe_i = test_tmp_path(&format!("inplace_{n}"), "");
        let rep_i = compile_rl_to_executable(&prog_inplace, &exe_i)
            .map_err(|e| format!("inplace(n={n}) AOT compile: {e}"))?;
        assert!(
            rep_i.simd_vectorized,
            "inplace(n={n}) must set simd_vectorized == true (from f0 SIMD transform kernel)"
        );
        if cfg!(target_arch = "x86_64") {
            assert!(
                rep_i.avx2_vectorized,
                "inplace(n={n}) must set avx2_vectorized == true on x86_64"
            );
        }
        let aot_i_res = run_compiled_scalar_executable(&exe_i);
        let _ = std::fs::remove_file(&exe_i);
        let aot_i_val = aot_i_res.map_err(|e| format!("inplace(n={n}) AOT exec: {e}"))?;
        assert_eq!(
            t0_i_val.to_bits(),
            aot_i_val.to_bits(),
            "inplace+filter(n={n}) bit mismatch: Tier0={t0_i_val} (0x{:016x}) vs AOT={aot_i_val} (0x{:016x})",
            t0_i_val.to_bits(),
            aot_i_val.to_bits()
        );
    }

    // 2. Vectorized AVX2 `Ln` + `Exp` minimax pipeline (`scalars_equivalent_f64`, 1e-9 relative tolerance).
    for &n in &[0usize, 1, 5, 13, 257] {
        let prog_math = build_transcendental_program(n)?;
        let t0_m = execute_tier0_interpreter(&prog_math, &[])
            .map_err(|e| format!("math(n={n}) Tier0: {e}"))?;
        let t0_m_val = scalar_f64_of(&t0_m.output)?;
        let exe_m = test_tmp_path(&format!("math_{n}"), "");
        let rep_m = compile_rl_to_executable(&prog_math, &exe_m)
            .map_err(|e| format!("math(n={n}) AOT compile: {e}"))?;
        assert!(
            rep_m.simd_vectorized,
            "math(n={n}) must set simd_vectorized == true"
        );
        if cfg!(target_arch = "x86_64") {
            assert!(
                rep_m.avx2_vectorized,
                "math(n={n}) must set avx2_vectorized == true on x86_64"
            );
        }
        let aot_m_res = run_compiled_scalar_executable(&exe_m);
        let _ = std::fs::remove_file(&exe_m);
        let aot_m_val = aot_m_res.map_err(|e| format!("math(n={n}) AOT exec: {e}"))?;
        assert!(
            scalars_equivalent_f64(t0_m_val, aot_m_val),
            "math(n={n}) mismatch: Tier0={t0_m_val} vs AOT={aot_m_val}"
        );
    }

    // 3. Fail-closed runtime slice/length bounds checks (N < 0, N > region.len, 0xFFFF length mismatch)
    //    must trap BEFORE any load/store with `RegionBoundsOutOfRange` / exit 71 and zero stdout!
    let oob_cases: &[(&str, &str)] = &[
        (
            "negative_len",
            "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=16 witness=f64:plain
proof 2 rule=func_sig target=0 lo=1 hi=i64 witness=f64
proof 3 rule=func_sig target=1 lo=0 hi=none witness=f64
proof 4 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 5 rule=func_region_effect func=1 slot=0 pre=owned post=owned
node $f0 = Func f64x1 a=0 b=0
node $n = LocalGet i64x1 a=0 b=0
node $x = RegionColumn f64x4 a=0 b=$n
node $st = RegionColumnStore f64x4 a=0 b=$n c=$x
node $s = ReduceSum f64x1 a=$x b=0
node $r0 = Return f64x1 a=$s b=0
node $e0 = End f64x1 a=0 b=0
node $f1 = Func f64x1 a=1 b=0
node $len = ConstI64 i64x1 const_i64=4
node $neg = ConstI64 i64x1 const_i64=-1
node $rn = RegionNew f64x1 a=0 b=$len
node $res = Call f64x1 a=0 b=$neg c=none
node $r1 = Return f64x1 a=$res b=0
node $e1 = End f64x1 a=0 b=0
output $f1
",
        ),
        (
            "oob_len",
            "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=16 witness=f64:plain
proof 2 rule=func_sig target=0 lo=1 hi=i64 witness=f64
proof 3 rule=func_sig target=1 lo=0 hi=none witness=f64
proof 4 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 5 rule=func_region_effect func=1 slot=0 pre=owned post=owned
node $f0 = Func f64x1 a=0 b=0
node $n = LocalGet i64x1 a=0 b=0
node $x = RegionColumn f64x4 a=0 b=$n
node $st = RegionColumnStore f64x4 a=0 b=$n c=$x
node $s = ReduceSum f64x1 a=$x b=0
node $r0 = Return f64x1 a=$s b=0
node $e0 = End f64x1 a=0 b=0
node $f1 = Func f64x1 a=1 b=0
node $len = ConstI64 i64x1 const_i64=4
node $big = ConstI64 i64x1 const_i64=5
node $rn = RegionNew f64x1 a=0 b=$len
node $res = Call f64x1 a=0 b=$big c=none
node $r1 = Return f64x1 a=$res b=0
node $e1 = End f64x1 a=0 b=0
output $f1
",
        ),
        (
            "full_len_mismatch",
            "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=16 witness=f64:plain
proof 2 rule=region_decl target=1 lo=0 hi=16 witness=f64:plain
proof 3 rule=func_sig target=0 lo=0 hi=none witness=f64
proof 4 rule=func_sig target=1 lo=0 hi=none witness=f64
proof 5 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 6 rule=func_region_effect func=0 slot=1 pre=leased post=leased
proof 7 rule=func_region_effect func=1 slot=0 pre=owned post=owned
proof 8 rule=func_region_effect func=1 slot=1 pre=owned post=owned
node $f0 = Func f64x1 a=0 b=0
node $x = RegionColumn f64x4 a=0 b=none
node $st = RegionColumnStore f64x4 a=0 b=none c=$x
node $y = RegionColumn f64x4 a=1 b=none
node $z = Add f64x4 a=$x b=$y
node $s = ReduceSum f64x1 a=$z b=0
node $r0 = Return f64x1 a=$s b=0
node $e0 = End f64x1 a=0 b=0
node $f1 = Func f64x1 a=1 b=0
node $n4 = ConstI64 i64x1 const_i64=4
node $n5 = ConstI64 i64x1 const_i64=5
node $rn0 = RegionNew f64x1 a=0 b=$n4
node $rn1 = RegionNew f64x1 a=1 b=$n5
node $ls1 = RegionLease f64x1 a=1 b=0
node $res = Call f64x1 a=0 b=none c=none
node $el1 = RegionEndLease f64x1 a=1 b=0
node $r1 = Return f64x1 a=$res b=0
node $e1 = End f64x1 a=0 b=0
output $f1
",
        ),
    ];
    for &(tag, src) in oob_cases {
        let p = assemble_rul(src).map_err(|e| format!("oob[{tag}]: {e}"))?;
        let t0_err = execute_tier0_interpreter(&p, &[])
            .err()
            .ok_or_else(|| format!("oob[{tag}]: Tier 0 should fail with RegionBoundsOutOfRange"))?;
        assert!(
            matches!(t0_err, ExecError::RegionBoundsOutOfRange { .. }),
            "oob[{tag}]: expected RegionBoundsOutOfRange, got {t0_err:?}"
        );
        let exe = test_tmp_path(&format!("oob_{tag}"), "");
        compile_rl_to_executable(&p, &exe).map_err(|e| format!("oob[{tag}] compile: {e}"))?;
        let raw_res = run_raw_exit_and_stdout(&exe);
        let structured_res = run_compiled_structured_executable(&exe, &[]);
        let _ = std::fs::remove_file(&exe);
        let (exit_code, stdout) = raw_res?;
        assert_eq!(
            exit_code, AOT_EXIT_GATHER_OOB,
            "oob[{tag}]: expected exit {AOT_EXIT_GATHER_OOB}, got {exit_code}"
        );
        assert!(
            stdout.is_empty(),
            "oob[{tag}]: expected empty stdout on trap, got {} bytes",
            stdout.len()
        );
        assert!(matches!(structured_res, Err(AotError::GatherOutOfBounds)));
    }

    // 4. Regression tests for `AssertContract` inside Columnar Kernel Funcs:
    //    4a. `AssertContract` on a `Column` operand consumed by `Add`, `RegionColumnStore`, or
    //        `ReduceSum` must fail closed in AOT with `AotError::UnsupportedGraph` (matching
    //        standalone AOT) instead of silently reading an uninitialized slot.
    let col_assert_cases: &[(&str, &str)] = &[
        (
            "assert_col_add_consumer",
            "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=16 witness=f64:plain
proof 2 rule=func_sig target=0 lo=0 hi=none witness=f64
proof 3 rule=func_sig target=1 lo=0 hi=none witness=f64
proof 4 rule=func_region_effect func=0 slot=0 pre=leased post=leased
proof 5 rule=func_region_effect func=1 slot=0 pre=owned post=owned
node $f0 = Func f64x1 a=0 b=0
node $x = RegionColumn f64x4 a=0 b=none
node $chk = AssertContract f64x4 a=$x b=0
node $sum_col = Add f64x4 a=$chk b=$x
node $s = ReduceSum f64x1 a=$sum_col b=0
node $r0 = Return f64x1 a=$s b=0
node $e0 = End f64x1 a=0 b=0
node $f1 = Func f64x1 a=1 b=0
node $n = ConstI64 i64x1 const_i64=16
node $rn = RegionNew f64x1 a=0 b=$n
node $ls = RegionLease f64x1 a=0 b=0
node $res = Call f64x1 a=0 b=none c=none
node $el = RegionEndLease f64x1 a=0 b=0
node $r1 = Return f64x1 a=$res b=0
node $e1 = End f64x1 a=0 b=0
output $f1
",
        ),
        (
            "assert_col_store_consumer",
            "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=16 witness=f64:plain
proof 2 rule=region_decl target=1 lo=0 hi=16 witness=f64:plain
proof 3 rule=func_sig target=0 lo=0 hi=none witness=void
proof 4 rule=func_sig target=1 lo=0 hi=none witness=f64
proof 5 rule=func_region_effect func=0 slot=0 pre=leased post=leased
proof 6 rule=func_region_effect func=0 slot=1 pre=owned post=owned
proof 7 rule=func_region_effect func=1 slot=0 pre=owned post=owned
proof 8 rule=func_region_effect func=1 slot=1 pre=owned post=owned
node $f0 = Func i64x1 a=0 b=0
node $x = RegionColumn f64x4 a=0 b=none
node $chk = AssertContract f64x4 a=$x b=0
node $st = RegionColumnStore f64x4 a=1 b=none c=$chk
node $e0 = End i64x1 a=0 b=0
node $f1 = Func f64x1 a=1 b=0
node $n = ConstI64 i64x1 const_i64=16
node $i1 = ConstI64 i64x1 const_i64=1
node $rn0 = RegionNew f64x1 a=0 b=$n
node $rn1 = RegionNew f64x1 a=1 b=$n
node $ls = RegionLease f64x1 a=0 b=0
node $cl = Call i64x1 a=0 b=none c=none
node $el = RegionEndLease f64x1 a=0 b=0
node $v = RegionLoad f64x1 a=1 b=$i1
node $r1 = Return f64x1 a=$v b=0
node $e1 = End f64x1 a=0 b=0
output $f1
",
        ),
        (
            "assert_col_reduce_consumer",
            "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=16 witness=f64:plain
proof 2 rule=func_sig target=0 lo=0 hi=none witness=f64
proof 3 rule=func_sig target=1 lo=0 hi=none witness=f64
proof 4 rule=func_region_effect func=0 slot=0 pre=leased post=leased
proof 5 rule=func_region_effect func=1 slot=0 pre=owned post=owned
node $f0 = Func f64x1 a=0 b=0
node $x = RegionColumn f64x4 a=0 b=none
node $chk = AssertContract f64x4 a=$x b=0
node $s = ReduceSum f64x1 a=$chk b=0
node $r0 = Return f64x1 a=$s b=0
node $e0 = End f64x1 a=0 b=0
node $f1 = Func f64x1 a=1 b=0
node $n = ConstI64 i64x1 const_i64=16
node $rn = RegionNew f64x1 a=0 b=$n
node $ls = RegionLease f64x1 a=0 b=0
node $res = Call f64x1 a=0 b=none c=none
node $el = RegionEndLease f64x1 a=0 b=0
node $r1 = Return f64x1 a=$res b=0
node $e1 = End f64x1 a=0 b=0
output $f1
",
        ),
    ];
    for &(tag, src) in col_assert_cases {
        let p = assemble_rul(src).map_err(|e| format!("col_assert[{tag}]: {e}"))?;
        verify_program(&p).map_err(|e| format!("col_assert[{tag}] verify: {e}"))?;
        let aot_err = compile_to_elf64_bytes(&p).err().ok_or_else(|| {
            format!("col_assert[{tag}]: AOT must fail closed on column AssertContract")
        })?;
        assert!(
            matches!(aot_err, AotError::UnsupportedGraph(_)),
            "col_assert[{tag}]: expected AotError::UnsupportedGraph, got {aot_err:?}"
        );
    }

    //    4b. Scalar `AssertContract` on a post-reduction `F64` and on a pre-loop `I64` (`-1`)
    //        must match bit-for-bit across Tier 0 == AOT without spurious NaN/Inf traps on `I64`.
    let scalar_assert_rul = "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=16 witness=f64:plain
proof 2 rule=func_sig target=0 lo=1 hi=i64 witness=f64
proof 3 rule=func_sig target=1 lo=0 hi=none witness=f64
proof 4 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 5 rule=func_region_effect func=1 slot=0 pre=owned post=owned
node $f0 = Func f64x1 a=0 b=0
node $neg = LocalGet i64x1 a=0 b=0
node $neg_chk = AssertContract i64x1 a=$neg b=0
node $neg_f = Cast f64x1 a=$neg_chk b=0
node $x = RegionColumn f64x4 a=0 b=none
node $y = Add f64x4 a=$x b=$neg_f
node $s = ReduceSum f64x1 a=$y b=0
node $s_chk = AssertContract f64x1 a=$s b=0
node $r0 = Return f64x1 a=$s_chk b=0
node $e0 = End f64x1 a=0 b=0
node $f1 = Func f64x1 a=1 b=0
node $n = ConstI64 i64x1 const_i64=5
node $m1 = ConstI64 i64x1 const_i64=-1
node $rn = RegionNew f64x1 a=0 b=$n
node $res = Call f64x1 a=0 b=$m1 c=none
node $r1 = Return f64x1 a=$res b=0
node $e1 = End f64x1 a=0 b=0
output $f1
";
    let p_sc_assert =
        assemble_rul(scalar_assert_rul).map_err(|e| format!("scalar_assert assemble: {e}"))?;
    let t0_sc = execute_tier0_interpreter(&p_sc_assert, &[])
        .map_err(|e| format!("scalar_assert Tier0: {e}"))?;
    let t0_sc_val = scalar_f64_of(&t0_sc.output)?;
    let exe_sc = test_tmp_path("scalar_assert", "");
    compile_rl_to_executable(&p_sc_assert, &exe_sc)
        .map_err(|e| format!("scalar_assert AOT compile: {e}"))?;
    let aot_sc_res = run_compiled_scalar_executable(&exe_sc);
    let _ = std::fs::remove_file(&exe_sc);
    let aot_sc_val = aot_sc_res.map_err(|e| format!("scalar_assert AOT exec: {e}"))?;
    assert_eq!(
        t0_sc_val.to_bits(),
        aot_sc_val.to_bits(),
        "scalar_assert mismatch: Tier0={t0_sc_val} vs AOT={aot_sc_val}"
    );
    assert_eq!(aot_sc_val.to_bits(), (-5.0_f64).to_bits());

    Ok(())
}

/// AC-3 release AVX2 bridge throughput gate:
/// Measures steady-state kernel execution over `32,000,000` `F64` elements (`488.3 MiB` across two
/// regions, well within `MAX_REGION_BYTES = 256 MiB` per region), confirming `avx2_vectorized == true`
/// and running within `<= 1.15x` of the equivalent standalone `.rl` AVX2 columnar binary.
#[test]
#[ignore = "release performance benchmark gate (run with --release -- --ignored --nocapture --test-threads=1)"]
fn test_v07_columnar_bridge_avx2_perf_gate() -> Result<(), String> {
    const N: usize = 32_000_000;
    const ITERS: usize = 10;
    const RUNS: usize = 7;

    // 1. Build equivalent standalone `.rl` AVX2 columnar binary over 2 arenas x 32,000,000 F64 (488.3 MiB).
    //    Pipeline: y = fma(a, 1.25, b); z = sqrt(abs(y) + 0.5); w = fma(z, a, b); sum = ReduceSum(w).
    let standalone_rul = format!(
        "\
cap NONE
arena 0 len={N} lane=f64x4 mut=false align=64 ver=1
arena 1 len={N} lane=f64x4 mut=false align=64 ver=1
node $a = ArenaInput f64x4 fg=1 pol=simd proof=0 a=0 b=0
node $b = ArenaInput f64x4 fg=1 pol=simd proof=0 a=1 b=0
node $k125 = ConstF64 f64x1 fg=1 pol=simd proof=0 tok=pure const=1.25
node $k05 = ConstF64 f64x1 fg=1 pol=simd proof=0 tok=pure const=0.5
node $y = Fma f64x4 fg=1 pol=simd proof=0 tok=pure a=$a b=$k125 c=$b
node $abs = Abs f64x4 fg=1 pol=simd proof=0 tok=pure a=$y b=0
node $add = Add f64x4 fg=1 pol=simd proof=0 tok=pure a=$abs b=$k05
node $z = Sqrt f64x4 fg=1 pol=simd proof=0 tok=pure a=$add b=0
node $w = Fma f64x4 fg=1 pol=simd proof=0 tok=pure a=$z b=$a c=$b
node $sum = ReduceSum f64x1 fg=1 pol=simd proof=0 tok=pure a=$w b=0
output $sum
"
    );
    let standalone_prog =
        assemble_rul(&standalone_rul).map_err(|e| format!("assemble standalone_rul: {e}"))?;

    // 2. Build equivalent bridged Columnar Kernel `Func` binary over 2 regions x 32,000,000 F64 (488.3 MiB),
    //    initializing both regions once via an AVX2 `RegionColumnStore` kernel and running `ITERS = 10`
    //    back-to-back invocations of the identical compute kernel inside a bounded `Loop`, timing the
    //    exact 10-invocation loop with `CLOCK_MONOTONIC` (`SysClockGettime`) AND also tracking outer wall time!
    let bridged_rul = format!(
        "\
cap CLOCK
proof 1 rule=region_decl target=0 lo=0 hi={N} witness=f64:plain
proof 2 rule=region_decl target=1 lo=0 hi={N} witness=f64:plain
proof 3 rule=loop_bound target=0 lo=0 hi={ITERS} witness=0
proof 4 rule=func_sig target=0 lo=0 hi=none witness=void
proof 5 rule=func_sig target=1 lo=0 hi=none witness=f64
proof 6 rule=func_sig target=2 lo=0 hi=none witness=i64
proof 7 rule=func_region_effect func=0 slot=0 pre=owned post=owned
proof 8 rule=func_region_effect func=0 slot=1 pre=owned post=owned
proof 9 rule=func_region_effect func=1 slot=0 pre=leased post=leased
proof 10 rule=func_region_effect func=1 slot=1 pre=leased post=leased
proof 11 rule=func_region_effect func=2 slot=0 pre=owned post=owned
proof 12 rule=func_region_effect func=2 slot=1 pre=owned post=owned
node $f0 = Func i64x1 a=0 b=0
node $a0 = RegionColumn f64x4 a=0 b=none
node $b0 = RegionColumn f64x4 a=1 b=none
node $va = ConstF64 f64x1 const=1.5
node $vb = ConstF64 f64x1 const=2.25
node $na = Add f64x4 a=$a0 b=$va
node $nb = Add f64x4 a=$b0 b=$vb
node $sa = RegionColumnStore f64x4 a=0 b=none c=$na
node $sb = RegionColumnStore f64x4 a=1 b=none c=$nb
node $e0 = End i64x1 a=0 b=0
node $f1 = Func f64x1 a=1 b=0
node $ka = RegionColumn f64x4 a=0 b=none
node $kb = RegionColumn f64x4 a=1 b=none
node $k125 = ConstF64 f64x1 const=1.25
node $k05 = ConstF64 f64x1 const=0.5
node $ky = Fma f64x4 a=$ka b=$k125 c=$kb
node $kabs = Abs f64x4 a=$ky b=0
node $kadd = Add f64x4 a=$kabs b=$k05
node $ksq = Sqrt f64x4 a=$kadd b=0
node $kw = Fma f64x4 a=$ksq b=$ka c=$kb
node $ksum = ReduceSum f64x1 a=$kw b=0
node $kret = Return f64x1 a=$ksum b=0
node $e1 = End f64x1 a=0 b=0
node $f2 = Func i64x1 a=2 b=0
node $n = ConstI64 i64x1 const_i64={N}
node $iters = ConstI64 i64x1 const_i64={ITERS}
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $rn0 = RegionNew f64x1 a=0 b=$n
node $rn1 = RegionNew f64x1 a=1 b=$n
node $init = Call i64x1 a=0 b=none c=none
node $ls0 = RegionLease f64x1 a=0 b=0
node $ls1 = RegionLease f64x1 a=1 b=0
node $warm = Call f64x1 a=1 b=none c=none
node $t0 = SysClockGettime i64x1 a=$one b=0
node $si = LocalSet i64x1 a=0 b=$z
node $sacc = LocalSet f64x1 a=1 b=$warm
node $lp = Loop i64x1 proof=3 a=0 b=0
node $iv = LocalGet i64x1 a=0 b=0
node $lt = CmpLt maskx1 a=$iv b=$iters
node $if = If i64x1 a=$lt b=0
node $res = Call f64x1 a=1 b=none c=none
node $acc = LocalGet f64x1 a=1 b=0
node $nacc = Add f64x1 a=$acc b=$res
node $uacc = LocalSet f64x1 a=1 b=$nacc
node $inext = Add i64x1 a=$iv b=$one
node $ui = LocalSet i64x1 a=0 b=$inext
node $br = Br i64x1 a=1 b=0
node $iend = End i64x1 a=0 b=0
node $lend = End i64x1 a=0 b=0
node $t1 = SysClockGettime i64x1 a=$one b=0
node $el1 = RegionEndLease f64x1 a=1 b=0
node $el0 = RegionEndLease f64x1 a=0 b=0
node $dt = Sub i64x1 a=$t1 b=$t0
node $r2 = Return i64x1 a=$dt b=0
node $e2 = End i64x1 a=0 b=0
output $f2
"
    );
    let bridged_prog =
        assemble_rul(&bridged_rul).map_err(|e| format!("assemble bridged_rul: {e}"))?;

    let (_elf_s, rep_s) = compile_to_elf64_bytes(&standalone_prog)
        .map_err(|e| format!("compile standalone bytes: {e}"))?;
    let (_elf_b, rep_b) =
        compile_to_elf64_bytes(&bridged_prog).map_err(|e| format!("compile bridged bytes: {e}"))?;
    assert!(
        rep_s.simd_vectorized,
        "standalone binary must be SIMD vectorized"
    );
    assert!(
        rep_b.simd_vectorized,
        "bridged binary must report simd_vectorized == true in AotCompileReport"
    );
    if cfg!(target_arch = "x86_64") {
        assert!(
            rep_s.avx2_vectorized,
            "standalone binary must be AVX2 vectorized on x86_64"
        );
        assert!(
            rep_b.avx2_vectorized,
            "bridged binary must report avx2_vectorized == true on x86_64"
        );
    }

    let exe_standalone = test_tmp_path("perf_standalone", "");
    let exe_bridged = test_tmp_path("perf_bridged", "");
    let arena_file = test_tmp_path("perf_arenas", ".bin");

    {
        let col_a = vec![1.5_f64; N];
        let col_b = vec![2.25_f64; N];
        write_arena_data_file(&arena_file, &[&col_a, &col_b])
            .map_err(|e| format!("write arena file: {e}"))?;
    }
    compile_rl_to_executable(&standalone_prog, &exe_standalone)
        .map_err(|e| format!("compile standalone exe: {e}"))?;
    compile_rl_to_executable(&bridged_prog, &exe_bridged)
        .map_err(|e| format!("compile bridged exe: {e}"))?;

    // Warm page cache for the standalone arena file once before alternating measurements.
    let warm_standalone_val = run_compiled_executable(&exe_standalone, &arena_file)
        .map_err(|e| format!("warm standalone: {e}"))?;

    let mut min_standalone_ns = u128::MAX;
    let mut min_bridged_loop_per_call_ns = u128::MAX;
    let mut min_bridged_wall_per_call_ns = u128::MAX;

    for _ in 0..RUNS {
        let ts = Instant::now();
        let val = run_compiled_executable(&exe_standalone, &arena_file)
            .map_err(|e| format!("run standalone: {e}"))?;
        let s_ns = ts.elapsed().as_nanos();
        assert_eq!(val.to_bits(), warm_standalone_val.to_bits());
        min_standalone_ns = min_standalone_ns.min(s_ns);

        let tb = Instant::now();
        let out_b = run_compiled_structured_executable(&exe_bridged, &[])
            .map_err(|e| format!("run bridged: {e}"))?;
        let b_wall_ns = tb.elapsed().as_nanos();
        let dt_bytes: [u8; 8] = out_b
            .as_slice()
            .try_into()
            .map_err(|_e| format!("expected 8-byte i64 stdout, got {} bytes", out_b.len()))?;
        let dt_ns = i64::from_le_bytes(dt_bytes);
        let b_loop_per_call = u128::try_from(dt_ns).unwrap_or(u128::MAX) / (ITERS as u128);
        let b_wall_per_call = b_wall_ns / (ITERS as u128);
        min_bridged_loop_per_call_ns = min_bridged_loop_per_call_ns.min(b_loop_per_call);
        min_bridged_wall_per_call_ns = min_bridged_wall_per_call_ns.min(b_wall_per_call);
    }

    let _ = std::fs::remove_file(&exe_standalone);
    let _ = std::fs::remove_file(&exe_bridged);
    let _ = std::fs::remove_file(&arena_file);

    let standalone_ms = (min_standalone_ns as f64) / 1e6;
    let bridged_loop_ms = (min_bridged_loop_per_call_ns as f64) / 1e6;
    let bridged_wall_ms = (min_bridged_wall_per_call_ns as f64) / 1e6;
    let ratio_loop = (min_bridged_loop_per_call_ns as f64) / (min_standalone_ns as f64);
    let ratio_wall = (min_bridged_wall_per_call_ns as f64) / (min_standalone_ns as f64);

    let total_mib = ((N as f64) * 16.0) / (1024.0 * 1024.0);
    println!(
        "[AC-3 AVX2 Bridge Perf Gate] N={N} ({total_mib:.1} MiB), iters={ITERS}, runs={RUNS}: \
         standalone_min={standalone_ms:.3} ms, bridged_steady_min={bridged_loop_ms:.3} ms (ratio={ratio_loop:.4}x), \
         bridged_wall_per_call={bridged_wall_ms:.3} ms (ratio={ratio_wall:.4}x), avx2_vectorized={}",
        rep_b.avx2_vectorized
    );

    assert!(
        min_standalone_ns >= 10_000_000,
        "standalone AVX2 benchmark ({standalone_ms:.3} ms) must take >= 10 ms to avoid timer noise"
    );
    assert!(
        ratio_loop <= 1.15,
        "bridged RegionColumn AVX2 steady-state ({bridged_loop_ms:.3} ms) exceeded 1.15x of standalone ({standalone_ms:.3} ms): {ratio_loop:.4}x"
    );

    Ok(())
}

/// Regression test for proven-constant `RegionLoad` on a 1-byte `BoolMask` region at the exact
/// 4096-byte page boundary (`lo=4096 hi=4096` -> single 4096-byte `mmap` page, `region_index_in_bounds`
/// `lo=0 hi=4096`).
///
/// Verifies both `index = 4095` (final byte of the page; an 8-byte `mov r64, [r11 + 4095]` would
/// read 7 bytes past the end of the page and trigger `SIGSEGV`) and `index = 4094` (storing `false`
/// at `4094` adjacent to `true` at `4095`; an 8-byte load would bleed byte `4095 = 0x01` into bits
/// 8..15 even if the next page happens to be mapped), asserting `Tier 0 == ELF64 AOT` with zero
/// `SIGSEGV` and zero upper-byte corruption.
#[test]
fn test_v07_boolmask_proven_const_region_load_page_boundary() -> Result<(), String> {
    // 1. Direct `BoolMask` proven-constant `RegionLoad` return cases covering both `0` and `1` at
    //    `index = 4094` and `index = 4095` on an exact 4096-byte page (`lo=4096 hi=4096`).
    let direct_cases: &[(&str, bool, bool, usize, u64)] = &[
        ("idx4094_false_next_true", false, true, 4094, 0),
        ("idx4094_true_next_false", true, false, 4094, 1),
        ("idx4095_true_prev_false", false, true, 4095, 1),
        ("idx4095_false_prev_true", true, false, 4095, 0),
    ];

    for &(tag, val_4094, val_4095, load_idx, expected_bits) in direct_cases {
        let v4094_node = if val_4094 { "$m_true" } else { "$m_false" };
        let v4095_node = if val_4095 { "$m_true" } else { "$m_false" };
        let load_idx_node = if load_idx == 4094 { "$i4094" } else { "$i4095" };
        let rul = format!(
            "\
cap NONE
proof 1 rule=region_decl target=0 lo=4096 hi=4096 witness=bool:plain
proof 2 rule=region_index_in_bounds target=0 lo=0 hi=4096 witness=0
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $i4094 = ConstI64 i64x1 const_i64=4094
node $i4095 = ConstI64 i64x1 const_i64=4095
node $m_false = CmpLt maskx1 a=$one b=$z
node $m_true = CmpEq maskx1 a=$z b=$z
node $st_4094 = RegionStore maskx1 proof=2 a=0 b=$i4094 c={v4094_node}
node $st_4095 = RegionStore maskx1 proof=2 a=0 b=$i4095 c={v4095_node}
node $ld = RegionLoad maskx1 proof=2 a=0 b={load_idx_node}
output $ld
"
        );
        let prog = assemble_rul(&rul).map_err(|e| format!("{tag} assemble: {e}"))?;
        let summary = verify_program(&prog).map_err(|e| format!("{tag} verify: {e}"))?;
        assert_eq!(summary.output_elem, ElemType::BoolMask);

        let t0 = execute_tier0_interpreter(&prog, &[]).map_err(|e| format!("{tag} Tier0: {e}"))?;
        let t0_ts = t0
            .output
            .as_typed_scalar()
            .ok_or_else(|| format!("{tag}: expected scalar Tier 0 output, got {:?}", t0.output))?;
        assert_eq!(t0_ts.elem, ElemType::BoolMask);
        assert_eq!(
            t0_ts.bits, expected_bits,
            "{tag}: Tier 0 returned {}, expected {expected_bits}",
            t0_ts.bits
        );

        let exe = test_tmp_path(&format!("boolmask_direct_{tag}"), "");
        compile_rl_to_executable(&prog, &exe).map_err(|e| format!("{tag} AOT compile: {e}"))?;
        let aot_res = run_compiled_structured_executable(&exe, &[]);
        let _ = std::fs::remove_file(&exe);
        let aot_bytes = aot_res.map_err(|e| format!("{tag} AOT exec: {e}"))?;
        let raw: [u8; 8] = aot_bytes.as_slice().try_into().map_err(|_e| {
            format!(
                "{tag}: expected 8-byte stdout from AOT, got {} bytes",
                aot_bytes.len()
            )
        })?;
        let aot_bits = u64::from_le_bytes(raw);
        assert_eq!(
            aot_bits, t0_ts.bits,
            "{tag}: Tier 0 ({}) != AOT (0x{aot_bits:016x}) — possible upper-byte corruption",
            t0_ts.bits
        );
    }

    // 2. Combined single-program differential check exercising `If` (`test r64, r64`), `SelectZero`
    //    (`neg rax; and`), and `Cast i64x1` across both store orientations (`[false, true]` and
    //    `[true, false]`) at `[4094, 4095]` via proven-constant `RegionLoad`.
    let combined_rul = "\
cap NONE
proof 1 rule=region_decl target=0 lo=4096 hi=4096 witness=bool:plain
proof 2 rule=region_index_in_bounds target=0 lo=0 hi=4096 witness=0
node $z = ConstI64 i64x1 const_i64=0
node $k1 = ConstI64 i64x1 const_i64=1
node $k2 = ConstI64 i64x1 const_i64=2
node $k4 = ConstI64 i64x1 const_i64=4
node $k8 = ConstI64 i64x1 const_i64=8
node $k16 = ConstI64 i64x1 const_i64=16
node $k32 = ConstI64 i64x1 const_i64=32
node $k64 = ConstI64 i64x1 const_i64=64
node $k128 = ConstI64 i64x1 const_i64=128
node $k1000 = ConstI64 i64x1 const_i64=1000
node $i4094 = ConstI64 i64x1 const_i64=4094
node $i4095 = ConstI64 i64x1 const_i64=4095
node $m_false = CmpLt maskx1 a=$k1 b=$z
node $m_true = CmpEq maskx1 a=$z b=$z
node $st1_a = RegionStore maskx1 proof=2 a=0 b=$i4094 c=$m_false
node $st1_b = RegionStore maskx1 proof=2 a=0 b=$i4095 c=$m_true
node $ld_4094_f = RegionLoad maskx1 proof=2 a=0 b=$i4094
node $ld_4095_t = RegionLoad maskx1 proof=2 a=0 b=$i4095
node $if1 = If i64x1 a=$ld_4094_f b=0
node $set1_t = LocalSet i64x1 a=0 b=$k1
node $el1 = Else i64x1 a=0 b=0
node $set1_f = LocalSet i64x1 a=0 b=$z
node $end1 = End i64x1 a=0 b=0
node $r1 = LocalGet i64x1 a=0 b=0
node $if2 = If i64x1 a=$ld_4095_t b=0
node $set2_t = LocalSet i64x1 a=1 b=$k2
node $el2 = Else i64x1 a=0 b=0
node $set2_f = LocalSet i64x1 a=1 b=$z
node $end2 = End i64x1 a=0 b=0
node $r2 = LocalGet i64x1 a=1 b=0
node $sel_bleed = SelectZero i64x1 a=$ld_4094_f b=$k1000
node $c1 = Cast i64x1 a=$ld_4094_f b=0
node $c2 = Cast i64x1 a=$ld_4095_t b=0
node $st2_a = RegionStore maskx1 proof=2 a=0 b=$i4094 c=$m_true
node $st2_b = RegionStore maskx1 proof=2 a=0 b=$i4095 c=$m_false
node $ld_4094_t = RegionLoad maskx1 proof=2 a=0 b=$i4094
node $ld_4095_f = RegionLoad maskx1 proof=2 a=0 b=$i4095
node $if3 = If i64x1 a=$ld_4094_t b=0
node $set3_t = LocalSet i64x1 a=2 b=$k4
node $el3 = Else i64x1 a=0 b=0
node $set3_f = LocalSet i64x1 a=2 b=$z
node $end3 = End i64x1 a=0 b=0
node $r3 = LocalGet i64x1 a=2 b=0
node $if4 = If i64x1 a=$ld_4095_f b=0
node $set4_t = LocalSet i64x1 a=3 b=$k8
node $el4 = Else i64x1 a=0 b=0
node $set4_f = LocalSet i64x1 a=3 b=$z
node $end4 = End i64x1 a=0 b=0
node $r4 = LocalGet i64x1 a=3 b=0
node $c3 = Cast i64x1 a=$ld_4094_t b=0
node $c4 = Cast i64x1 a=$ld_4095_f b=0
node $p1 = Mul i64x1 a=$c1 b=$k16
node $p2 = Mul i64x1 a=$c2 b=$k32
node $p3 = Mul i64x1 a=$c3 b=$k64
node $p4 = Mul i64x1 a=$c4 b=$k128
node $s1 = Add i64x1 a=$r1 b=$r2
node $s2 = Add i64x1 a=$s1 b=$r3
node $s3 = Add i64x1 a=$s2 b=$r4
node $s4 = Add i64x1 a=$s3 b=$p1
node $s5 = Add i64x1 a=$s4 b=$p2
node $s6 = Add i64x1 a=$s5 b=$p3
node $s7 = Add i64x1 a=$s6 b=$p4
node $out = Add i64x1 a=$s7 b=$sel_bleed
output $out
";
    let prog = assemble_rul(combined_rul).map_err(|e| format!("combined assemble: {e}"))?;
    verify_program(&prog).map_err(|e| format!("combined verify: {e}"))?;

    let t0 = execute_tier0_interpreter(&prog, &[]).map_err(|e| format!("combined Tier0: {e}"))?;
    let t0_val = t0
        .output
        .as_typed_scalar()
        .and_then(crate::engine::TypedScalar::as_i64)
        .ok_or_else(|| format!("combined: expected i64 Tier 0 output, got {:?}", t0.output))?;
    assert_eq!(t0_val, 102, "combined Tier 0 expected 102, got {t0_val}");

    let exe = test_tmp_path("boolmask_combined", "");
    compile_rl_to_executable(&prog, &exe).map_err(|e| format!("combined AOT compile: {e}"))?;
    let aot_res = run_compiled_structured_executable(&exe, &[]);
    let _ = std::fs::remove_file(&exe);
    let aot_bytes = aot_res.map_err(|e| format!("combined AOT exec: {e}"))?;
    let raw: [u8; 8] = aot_bytes.as_slice().try_into().map_err(|_e| {
        format!(
            "combined: expected 8-byte i64 stdout, got {} bytes",
            aot_bytes.len()
        )
    })?;
    let aot_val = i64::from_le_bytes(raw);
    assert_eq!(
        aot_val, t0_val,
        "combined Tier 0 ({t0_val}) != AOT ({aot_val})"
    );
    Ok(())
}
