//! Regression tests and benchmarks for Issue #84:
//! - AC-1: Single-pass `O(N)` SSA peephole optimizer (`src/optimizer.rs`) — constant pooling,
//!   backward liveness DCE, basic-block `Cmp*`/`MaskNot` sinking, operand/proof remapping,
//!   stdlib equivalence & `ConstI64` reduction ceiling.
//! - AC-2: Generalized basic-block branch fusion in `ScUnitScratch` (`x86_64` and `AArch64`).
//! - AC-3: Canonical `u8x1` bulk copy & equality AOT fast path (`x86_64` and `AArch64`) with
//!   exact trap priority parity (`70`/`71`), overlap safety, and 1 MiB speedup benchmark.

use std::time::Instant;

use crate::aot::{
    compile_rl_to_executable, compile_rl_to_executable_for_target, detect_bulk_u8_loop,
    run_compiled_scalar_executable, run_compiled_structured_executable, sc_analyze_unit,
    AotConstSeg, AotDispatchTables, AotError, AotRegionDecl, AotTarget, BulkByteSrc,
    BulkU8LoopKind, ScProgramFlags, ScUnitScratch, AOT_EXIT_CONTRACT_FAILED, AOT_EXIT_GATHER_OOB,
};
use crate::bytecode::{
    ArenaDescriptor, ElemType, FfiMetadata, NodeFrame, Opcode, ProofEntry, ProofRuleKind,
    RegionRole, RulProgram, ScheduleHint, TokenOp, TypeLane, CAP_NONE,
};
use crate::engine::{
    execute_tier0_interpreter, execute_tier0_interpreter_with_input, ExecError, RuntimeValue,
    TypedScalar,
};
use crate::linker::{link_modules, LinkOptions};
use crate::mcp_catalog::STDLIB_MODULES;
use crate::optimizer::{optimize_program, OptimizeError};
use crate::transpiler::assemble_rul;
use crate::verifier::{verify_module, verify_program, verify_shared_library, VerifyErrorKind};

fn temp_bin_path(tag: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("rul_gh84_{tag}_{}", std::process::id()))
}

fn empty_dispatch_tables() -> AotDispatchTables {
    AotDispatchTables {
        const_segs: Vec::new(),
        br_tables: Vec::new(),
        call_tables: Vec::new(),
        chans: [None; 64],
        task_table_offset: 0,
        shared_trap_code_offset: 0,
        has_task_table: false,
        total_chan_bytes: 0,
        ffi_meta: FfiMetadata::default(),
        pthread_create_got_id: None,
        pthread_join_got_id: None,
        shared_lib: false,
        func_proof_windows: Vec::new(),
    }
}

fn run_aot_output_bytes(
    prog: &RulProgram,
    tag: &str,
    stdin_bytes: &[u8],
) -> Result<Vec<u8>, AotError> {
    let exe = temp_bin_path(tag);
    let _rep = compile_rl_to_executable(prog, &exe)?;
    let res = run_compiled_structured_executable(&exe, stdin_bytes);
    let _ = std::fs::remove_file(&exe);
    res
}

fn run_aot_scalar_i64(prog: &RulProgram, tag: &str, stdin_bytes: &[u8]) -> Result<i64, AotError> {
    let raw = run_aot_output_bytes(prog, tag, stdin_bytes)?;
    let bytes: [u8; 8] = raw.as_slice().try_into().map_err(|_e| {
        AotError::ExecutionFailed(format!(
            "expected 8-byte scalar output, got {} B",
            raw.len()
        ))
    })?;
    Ok(i64::from_le_bytes(bytes))
}

fn run_aot_scalar(prog: &RulProgram, tag: &str) -> Result<i64, AotError> {
    let exe = temp_bin_path(tag);
    let _rep = compile_rl_to_executable(prog, &exe)?;
    let res = run_compiled_scalar_executable(&exe).map(|v| v.to_bits().cast_signed());
    let _ = std::fs::remove_file(&exe);
    res
}

// =========================================================================
// AC-1: Single-Pass O(N) SSA Peephole Optimizer
// =========================================================================

#[test]
fn optimizer_const_pooling_dce_remap_and_stdlib_equivalence() -> Result<(), String> {
    // 1. All embedded stdlib/*.rul modules: verify O(N) speed, >= 55% ConstI64 reduction,
    //    and clean postcondition verification via `verify_module`.
    let mut assembled_stdlib = Vec::with_capacity(STDLIB_MODULES.len());
    for module in STDLIB_MODULES {
        let (name, src) = (module.name, module.source);
        let prog = assemble_rul(src).map_err(|e| format!("assemble stdlib/{name}.rul: {e}"))?;
        assembled_stdlib.push((name, prog));
    }

    let mut total_orig_ci64 = 0usize;
    let mut total_opt_ci64 = 0usize;
    let mut total_orig_nodes = 0usize;
    let mut total_opt_nodes = 0usize;
    let mut total_opt_ns: u128 = 0;

    for (name, prog) in &assembled_stdlib {
        let t0 = Instant::now();
        let (opt_prog, rep) = optimize_program(prog)
            .map_err(|e| format!("optimize_program failed on stdlib/{name}.rul: {e}"))?;
        total_opt_ns = total_opt_ns.saturating_add(t0.elapsed().as_nanos());
        verify_module(&opt_prog)
            .map_err(|e| format!("verify_module failed on optimized stdlib/{name}.rul: {e}"))?;
        assert!(opt_prog.nodes.len() <= prog.nodes.len());
        total_orig_ci64 += rep.original_const_i64;
        total_opt_ci64 += rep.optimized_const_i64;
        total_orig_nodes += rep.original_nodes;
        total_opt_nodes += rep.optimized_nodes;
    }

    assert!(
        total_orig_ci64 > 500,
        "expected substantial stdlib ConstI64 baseline"
    );
    let reduction_pct =
        ((total_orig_ci64.saturating_sub(total_opt_ci64)) as f64 / total_orig_ci64 as f64) * 100.0;
    println!(
        "[GH-84 AC-1] stdlib({} modules): nodes {total_orig_nodes} -> {total_opt_nodes}, ConstI64 {total_orig_ci64} -> {total_opt_ci64} (-{reduction_pct:.2}%), time={} us",
        assembled_stdlib.len(),
        total_opt_ns / 1000
    );
    assert!(
        reduction_pct >= 55.0,
        "ConstI64 reduction across stdlib/*.rul was {reduction_pct:.2}% ({total_orig_ci64} -> {total_opt_ci64}), expected >= 55%"
    );
    assert!(total_opt_nodes < total_orig_nodes);
    let max_ms: u128 = if cfg!(debug_assertions) { 250 } else { 5 };
    assert!(
        total_opt_ns < max_ms * 1_000_000,
        "stdlib combined optimization took {} us (limit {} ms)",
        total_opt_ns / 1000,
        max_ms
    );

    // 2. Bit-identical ConstF64 pooling: preserve -0.0 vs +0.0 and distinct NaN payloads!
    let neg_zero_bits: u64 = (-0.0_f64).to_bits();
    let pos_zero_bits: u64 = 0.0_f64.to_bits();
    let nan_a_bits: u64 = 0x7FF8_0000_0000_0001_u64;
    let nan_b_bits: u64 = 0x7FF8_0000_0000_0002_u64;
    let sched = ScheduleHint::UNFUSED;
    let make_cf = |bits: u64| NodeFrame {
        opcode: Opcode::ConstF64,
        type_lane: TypeLane::F64_SCALAR,
        schedule: sched,
        proof_idx: 0,
        token_op: TokenOp::PURE,
        in_a: (bits & 0xFFFF_FFFF) as u32,
        in_b: (bits >> 32) as u32,
    };
    let make_lset = |slot: u32, val: u32| NodeFrame {
        opcode: Opcode::LocalSet,
        type_lane: TypeLane::F64_SCALAR,
        schedule: sched,
        proof_idx: 0,
        token_op: TokenOp::PURE,
        in_a: slot,
        in_b: val,
    };
    let f64_prog = RulProgram {
        capability_mask: CAP_NONE,
        arenas: Vec::new(),
        proofs: vec![ProofEntry::func_sig(0, &[], Some(ElemType::F64))],
        nodes: vec![
            NodeFrame {
                opcode: Opcode::Func,
                type_lane: TypeLane::F64_SCALAR,
                schedule: sched,
                proof_idx: 0,
                token_op: TokenOp::PURE,
                in_a: 0,
                in_b: 0,
            },
            make_cf(pos_zero_bits),
            make_cf(neg_zero_bits),
            make_cf(pos_zero_bits),
            make_cf(neg_zero_bits),
            make_cf(nan_a_bits),
            make_cf(nan_b_bits),
            make_cf(nan_a_bits),
            make_lset(0, 1),
            make_lset(1, 2),
            make_lset(2, 3),
            make_lset(3, 4),
            make_lset(4, 5),
            make_lset(5, 6),
            make_lset(6, 7),
            NodeFrame {
                opcode: Opcode::End,
                type_lane: TypeLane::F64_SCALAR,
                schedule: sched,
                proof_idx: 0,
                token_op: TokenOp::PURE,
                in_a: 2,
                in_b: 1,
            },
        ],
        output_node: 0,
        const_data: Vec::new(),
        link_meta: Vec::new(),
        ffi_meta: Vec::new(),
        export_meta: Vec::new(),
    };
    let (opt_f64, rep_f64) = optimize_program(&f64_prog).map_err(|e| e.to_string())?;
    assert_eq!(rep_f64.original_const_f64, 7);
    assert_eq!(rep_f64.optimized_const_f64, 4);
    assert_eq!(rep_f64.pooled_constants, 3);
    let r0 = execute_tier0_interpreter(&f64_prog, &[]).map_err(|e| e.to_string())?;
    let r1 = execute_tier0_interpreter(&opt_f64, &[]).map_err(|e| e.to_string())?;
    if let (RuntimeValue::Scalar(v0), RuntimeValue::Scalar(v1)) = (r0.output, r1.output) {
        assert_eq!(v0.to_bits(), neg_zero_bits);
        assert_eq!(v1.to_bits(), neg_zero_bits);
    } else {
        return Err("expected Scalar f64 output".to_owned());
    }

    // 3. DCE + Cmp* / MaskNot(Cmp*) sinking + Tier 0 == AOT equivalence!
    let dce_sink_rul = "\
cap NONE
proof 1 rule=func_sig target=0 lo=0 hi=none witness=i64
node $fn = Func i64x1 a=0 b=0
node $a = ConstI64 i64x1 const_i64=10
node $b = ConstI64 i64x1 const_i64=20
node $dead1 = Add i64x1 a=$a b=$b
node $dead2 = Mul i64x1 a=$dead1 b=$b
node $dead3 = Cast u8x1 a=$dead2
node $dead4 = ConstI64 i64x1 const_i64=999
node $ls0 = LocalSet i64x1 a=0 b=$a
node $lg_dead = LocalGet i64x1 a=0
node $lg0 = LocalGet i64x1 a=0
node $cmp = CmpLt maskx1 a=$lg0 b=$b
node $sep1 = ConstI64 i64x1 const_i64=42
node $sep2 = LocalGet i64x1 a=0
node $if1 = If i64x1 a=$cmp b=0
node $ret1 = Return i64x1 a=$sep1 b=0
node $end1 = End i64x1 a=0 b=0
node $end0 = End i64x1 a=$sep2 b=1
output $fn
";
    let dce_prog = assemble_rul(dce_sink_rul).map_err(|e| e.to_string())?;
    let (opt_dce, rep_dce) = optimize_program(&dce_prog).map_err(|e| e.to_string())?;
    assert!(
        rep_dce.eliminated_dead_nodes >= 5,
        "expected >= 5 dead nodes eliminated, got {}",
        rep_dce.eliminated_dead_nodes
    );
    assert_eq!(
        rep_dce.sunk_branch_cmps, 1,
        "expected CmpLt to sink adjacent to If across pure ConstI64/LocalGet"
    );
    let if_pos = opt_dce
        .nodes
        .iter()
        .position(|f| f.opcode == Opcode::If)
        .ok_or_else(|| "missing If in optimized program".to_owned())?;
    assert!(if_pos > 0);
    assert_eq!(
        opt_dce.nodes.get(if_pos - 1).map(|f| f.opcode),
        Some(Opcode::CmpLt)
    );
    assert_eq!(
        run_aot_scalar(&dce_prog, "dce_orig").map_err(|e| e.to_string())?,
        42
    );
    assert_eq!(
        run_aot_scalar(&opt_dce, "dce_opt").map_err(|e| e.to_string())?,
        42
    );

    // 4. Trapping dead integer Div by zero MUST NOT be eliminated by DCE!
    let trap_div_rul = "\
cap NONE
proof 1 rule=func_sig target=0 lo=0 hi=none witness=i64
node $fn = Func i64x1 a=0 b=0
node $a = ConstI64 i64x1 const_i64=10
node $z = ConstI64 i64x1 const_i64=0
node $dead_div = Div i64x1 a=$a b=$z
node $end = End i64x1 a=$a b=1
output $fn
";
    let trap_prog = assemble_rul(trap_div_rul).map_err(|e| e.to_string())?;
    let (opt_trap, _rep_trap) = optimize_program(&trap_prog).map_err(|e| e.to_string())?;
    assert!(
        opt_trap.nodes.iter().any(|f| f.opcode == Opcode::Div),
        "integer Div (trapping) must NOT be eliminated by DCE"
    );
    assert!(matches!(
        execute_tier0_interpreter(&opt_trap, &[]),
        Err(ExecError::IntegerDivisionError { .. })
    ));

    // 5. Columnar arena DAG with `Gather` + `GatherIndexInBounds.witness_node` remapping!
    let col_prog = RulProgram {
        capability_mask: CAP_NONE,
        arenas: vec![
            ArenaDescriptor {
                arena_id: 0,
                element_count: 8,
                type_lane: TypeLane::F64X8,
                mutable: false,
                alignment: 64,
                initial_version: 1,
            },
            ArenaDescriptor {
                arena_id: 1,
                element_count: 8,
                type_lane: TypeLane::F64X8,
                mutable: false,
                alignment: 64,
                initial_version: 1,
            },
        ],
        proofs: vec![ProofEntry {
            rule_kind: ProofRuleKind::GatherIndexInBounds,
            target_arena: 0,
            bound_lo: 0,
            bound_hi: 8,
            witness_node: 3,
        }],
        nodes: vec![
            NodeFrame::const_f64(2.0, sched),
            NodeFrame::const_f64(3.0, sched),
            NodeFrame {
                opcode: Opcode::ArenaInput,
                type_lane: TypeLane::F64X8,
                schedule: sched,
                proof_idx: 0,
                token_op: TokenOp::read_lease(0, 1),
                in_a: 0,
                in_b: 0,
            },
            NodeFrame {
                opcode: Opcode::ArenaInput,
                type_lane: TypeLane::F64X8,
                schedule: sched,
                proof_idx: 0,
                token_op: TokenOp::read_lease(1, 1),
                in_a: 1,
                in_b: 0,
            },
            NodeFrame {
                opcode: Opcode::Gather,
                type_lane: TypeLane::F64X8,
                schedule: sched,
                proof_idx: 1,
                token_op: TokenOp::PURE,
                in_a: 2,
                in_b: 3,
            },
            NodeFrame {
                opcode: Opcode::ReduceSum,
                type_lane: TypeLane::F64_SCALAR,
                schedule: sched,
                proof_idx: 0,
                token_op: TokenOp::PURE,
                in_a: 4,
                in_b: 0,
            },
        ],
        output_node: 5,
        const_data: Vec::new(),
        link_meta: Vec::new(),
        ffi_meta: Vec::new(),
        export_meta: Vec::new(),
    };
    let (opt_col, rep_col) = optimize_program(&col_prog).map_err(|e| e.to_string())?;
    assert_eq!(rep_col.eliminated_dead_nodes, 2);
    assert_eq!(opt_col.output_node, 3);
    assert_eq!(opt_col.proofs.first().map(|p| p.witness_node), Some(1));
    let target_col = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0];
    let idx_col = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
    let r_orig = execute_tier0_interpreter(&col_prog, &[&target_col, &idx_col])
        .map_err(|e| e.to_string())?;
    let r_opt =
        execute_tier0_interpreter(&opt_col, &[&target_col, &idx_col]).map_err(|e| e.to_string())?;
    assert_eq!(r_orig.output, r_opt.output);

    // 6. RLFX shared-library `RulProgram` optimization + `verify_shared_library`!
    let rlfx_rul = "\
cap NONE
c_export 0 func=0 sym=\"add_const\" params=i64 ret=i64
proof 1 rule=func_sig target=0 lo=1 hi=i64 witness=i64
node $fn = Func i64x1 a=0 b=0
node $x = LocalGet i64x1 a=0
node $c1 = ConstI64 i64x1 const_i64=7
node $c2 = ConstI64 i64x1 const_i64=7
node $s1 = Add i64x1 a=$x b=$c1
node $s2 = Add i64x1 a=$s1 b=$c2
node $dead = Mul i64x1 a=$c1 b=$c2
node $end = End i64x1 a=$s2 b=1
output $fn
";
    let rlfx_prog = assemble_rul(rlfx_rul).map_err(|e| e.to_string())?;
    let (opt_rlfx, rep_rlfx) = optimize_program(&rlfx_prog).map_err(|e| e.to_string())?;
    verify_shared_library(&opt_rlfx).map_err(|e| e.to_string())?;
    assert_eq!(rep_rlfx.pooled_constants, 1);
    assert_eq!(rep_rlfx.eliminated_dead_nodes, 1);

    // 7. Linked stdlib executable (`string` + main) Tier 0 == AOT before & after optimize!
    let main_rul = "\
cap STDIO
export region std.io.in 0
export region std.io.out 1
import func str::utf8_validate 0
import func str::append_input_span 1
proof 1 rule=region_decl target=0 lo=0 hi=134217728 witness=u8:input
proof 2 rule=region_decl target=1 lo=0 hi=268435456 witness=u8:output
proof 3 rule=func_sig target=0 lo=2 hi=i64,i64 witness=i64
proof 4 rule=func_sig target=1 lo=2 hi=i64,i64 witness=i64
proof 5 rule=func_sig target=2 lo=0 hi=none witness=i64
proof 6 rule=func_region_effect func=0 slot=0 pre=leased post=leased
proof 7 rule=func_region_effect func=1 slot=0 pre=leased post=leased
proof 8 rule=func_region_effect func=1 slot=1 pre=owned post=owned
proof 9 rule=func_region_effect func=2 slot=0 pre=owned post=owned
proof 10 rule=func_region_effect func=2 slot=1 pre=owned post=owned
node $fn = Func i64x1 a=2 b=0
node $len = RegionLen i64x1 a=0
node $z = ConstI64 i64x1 const_i64=0
node $lease = RegionLease u8x1 a=0
node $ok = Call i64x1 a=0 b=$z c=$len
node $copied = Call i64x1 a=1 b=$z c=$len
node $end_lease = RegionEndLease u8x1 a=0
node $sum = Add i64x1 a=$ok b=$copied
node $end = End i64x1 a=$sum b=1
output $fn
";
    let str_mod = assemble_rul(include_str!("../stdlib/string.rul")).map_err(|e| e.to_string())?;
    let main_mod = assemble_rul(main_rul).map_err(|e| e.to_string())?;
    let linked =
        link_modules(&[str_mod, main_mod], &LinkOptions::default()).map_err(|e| e.to_string())?;
    let (opt_linked, rep_linked) = optimize_program(&linked.program).map_err(|e| e.to_string())?;
    verify_program(&opt_linked).map_err(|e| e.to_string())?;
    assert!(rep_linked.optimized_nodes < rep_linked.original_nodes);
    let payload = b"Hello Rul v1.2 Optimizer + Bulk Copy!";
    let r0 = execute_tier0_interpreter_with_input(&linked.program, &[], payload)
        .map_err(|e| e.to_string())?;
    let r1 = execute_tier0_interpreter_with_input(&opt_linked, &[], payload)
        .map_err(|e| e.to_string())?;
    let aot_out = run_aot_output_bytes(&opt_linked, "opt_linked_stdlib", payload)
        .map_err(|e| e.to_string())?;
    assert_eq!(r0.output, r1.output);
    assert_eq!(r0.output_bytes, r1.output_bytes);
    assert_eq!(r1.output_bytes.as_deref(), Some(payload.as_slice()));
    assert_eq!(aot_out.as_slice(), payload);
    Ok(())
}

// =========================================================================
// AC-2: Generalized Non-Adjacent Branch Fusion (x86_64 & AArch64)
// =========================================================================

#[test]
fn aot_non_adjacent_branch_fusion_x86_64_and_aarch64() -> Result<(), String> {
    let rul = "\
cap NONE
proof 1 rule=func_sig target=0 lo=0 hi=none witness=i64
node $fn = Func i64x1 a=0 b=0
node $c10 = ConstI64 i64x1 const_i64=10
node $c25 = ConstI64 i64x1 const_i64=25
node $ls0 = LocalSet i64x1 a=0 b=$c10
node $ls1 = LocalSet i64x1 a=1 b=$c25
node $a = LocalGet i64x1 a=0
node $b = LocalGet i64x1 a=1
node $cmp_direct = CmpLt maskx1 a=$a b=$b
node $inter_c = ConstI64 i64x1 const_i64=7
node $inter_add = Add i64x1 a=$a b=$inter_c
node $if_direct = If i64x1 a=$cmp_direct b=0
node $ls2 = LocalSet i64x1 a=0 b=$inter_add
node $end_if1 = End i64x1 a=0 b=0
node $blk = Block i64x1 a=0 b=0
node $x = LocalGet i64x1 a=0
node $c17 = ConstI64 i64x1 const_i64=17
node $cmp_inv = CmpEq maskx1 a=$x b=$c17
node $inter_k = ConstI64 i64x1 const_i64=3
node $not_inv = MaskNot maskx1 a=$cmp_inv
node $inter_mul = Mul i64x1 a=$x b=$inter_k
node $brif_inv = BrIf i64x1 a=$not_inv b=0
node $ls3 = LocalSet i64x1 a=0 b=$inter_mul
node $end_blk = End i64x1 a=0 b=0
node $y = LocalGet i64x1 a=0
node $c100 = ConstI64 i64x1 const_i64=100
node $cmp_blocked = CmpGt maskx1 a=$y b=$c100
node $ls_blocker = LocalSet i64x1 a=1 b=$y
node $if_blocked = If i64x1 a=$cmp_blocked b=0
node $ls4 = LocalSet i64x1 a=0 b=$c100
node $end_if2 = End i64x1 a=0 b=0
node $res = LocalGet i64x1 a=0
node $end_fn = End i64x1 a=$res b=1
output $fn
";
    let prog = assemble_rul(rul).map_err(|e| e.to_string())?;
    verify_program(&prog).map_err(|e| e.to_string())?;

    let scan = ScProgramFlags::scan_program(&prog).map_err(|e| e.to_string())?;
    let mut scratch = ScUnitScratch::new(scan.flags);
    let regions: [Option<AotRegionDecl>; 64] = [None; 64];
    let sig = prog.proofs.first().and_then(|p| p.decode_func_sig());
    let func_sigs = vec![sig];
    let tables = empty_dispatch_tables();
    sc_analyze_unit(
        &prog.nodes,
        &regions,
        &func_sigs,
        &tables,
        sig,
        None,
        &mut scratch,
    )
    .map_err(|e| e.to_string())?;

    let if_positions: Vec<usize> = prog
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(i, f)| (f.opcode == Opcode::If).then_some(i))
        .collect();
    let brif_pos = prog
        .nodes
        .iter()
        .position(|f| f.opcode == Opcode::BrIf)
        .ok_or_else(|| "missing BrIf".to_owned())?;
    assert_eq!(if_positions.len(), 2);

    let if_direct_idx = if_positions.first().copied().unwrap_or(0);
    let if_blocked_idx = if_positions.get(1).copied().unwrap_or(0);

    // 1) Non-adjacent direct `CmpLt` separated by `ConstI64` + `Add` MUST fuse!
    let direct_fused = scratch.is_branch_fused(if_direct_idx);
    assert!(
        matches!(direct_fused, Some((c, false)) if c + 1 < if_direct_idx),
        "expected non-adjacent direct CmpLt fusion at If #{if_direct_idx}, got {direct_fused:?}"
    );
    if let Some((cmp_idx, false)) = direct_fused {
        assert!(scratch.is_node_fused_out(cmp_idx));
    }

    // 2) Non-adjacent inverted `MaskNot(CmpEq)` separated by `ConstI64` + `Mul` MUST fuse!
    let inv_fused = scratch.is_branch_fused(brif_pos);
    assert!(
        matches!(inv_fused, Some((c, true)) if c + 2 < brif_pos),
        "expected non-adjacent inverted MaskNot(CmpEq) fusion at BrIf #{brif_pos}, got {inv_fused:?}"
    );
    if let Some((cmp_idx, true)) = inv_fused {
        assert!(scratch.is_node_fused_out(cmp_idx));
        let not_idx = prog.nodes.get(brif_pos).map_or(0, |f| f.in_a as usize);
        assert!(scratch.is_node_fused_out(not_idx));
    }

    // 3) `CmpGt` separated from `If` by `LocalSet` MUST NOT fuse!
    assert_eq!(
        scratch.is_branch_fused(if_blocked_idx),
        None,
        "must not fuse CmpGt across LocalSet barrier"
    );

    let t0 = execute_tier0_interpreter(&prog, &[]).map_err(|e| e.to_string())?;
    let aot = run_aot_scalar(&prog, "branch_fusion_host").map_err(|e| e.to_string())?;
    assert_eq!(t0.output, RuntimeValue::TypedScalar(TypedScalar::i64(51)));
    assert_eq!(aot, 51);

    for (label, target) in [
        ("a64_linux", AotTarget::AArch64Linux),
        ("a64_macos", AotTarget::AArch64Macos),
        ("x64_win", AotTarget::X86_64Windows),
    ] {
        let out_path = temp_bin_path(&format!("branch_fusion_{label}"));
        let rep = compile_rl_to_executable_for_target(&prog, &out_path, target);
        let _ = std::fs::remove_file(&out_path);
        rep.map_err(|e| format!("non-adjacent branch fusion failed on {label}: {e}"))?;
    }
    Ok(())
}

// =========================================================================
// AC-3: Bulk u8x1 Region Copy & Equality Fast Path + Trap Parity + Benchmark
// =========================================================================

#[expect(
    clippy::too_many_arguments,
    reason = "test program builder parameterizes slot, offsets, length, bound, and scalar override"
)]
fn build_region_to_region_copy_rul(
    src_slot: usize,
    dst_slot: usize,
    src_off: i64,
    dst_off: i64,
    count: i64,
    loop_bound: Option<u32>,
    dst_len: i64,
    force_scalar: bool,
) -> String {
    let cap = if loop_bound.is_some() {
        "STDIO"
    } else {
        "STDIO|DIVERGE"
    };
    let lb_proof = if let Some(b) = loop_bound {
        format!("proof 3 rule=loop_bound target=0 lo=0 hi={b} witness=0\n")
    } else {
        String::new()
    };
    let loop_pidx = if loop_bound.is_some() { 3 } else { 0 };
    let sig_pidx = if loop_bound.is_some() { 4 } else { 3 };
    let val_expr = if force_scalar {
        format!(
            "node $z_u8 = ConstI64 i64x1 const_i64=0\n\
             node $z_b = Cast u8x1 a=$z_u8\n\
             node $b_out = BitXor u8x1 a=$byte b=$z_b\n\
             node $st = RegionStore u8x1 a={dst_slot} b=$didx c=$b_out"
        )
    } else {
        format!("node $st = RegionStore u8x1 a={dst_slot} b=$didx c=$byte")
    };
    format!(
        "\
cap {cap}
proof 1 rule=region_decl target={src_slot} lo=0 hi=4194304 witness=u8:input
proof 2 rule=region_decl target={dst_slot} lo=0 hi=4194304 witness=u8:output
{lb_proof}proof {sig_pidx} rule=func_sig target=0 lo=0 hi=none witness=i64
node $fn = Func i64x1 a=0 b=0
node $dlen = ConstI64 i64x1 const_i64={dst_len}
node $g = RegionGrow i64x1 a={dst_slot} b=$dlen
node $c0 = ConstI64 i64x1 const_i64=0
node $s_off = ConstI64 i64x1 const_i64={src_off}
node $d_off = ConstI64 i64x1 const_i64={dst_off}
node $cnt = ConstI64 i64x1 const_i64={count}
node $ls_i = LocalSet i64x1 a=0 b=$c0
node $ls_lim = LocalSet i64x1 a=1 b=$cnt
node $ls_so = LocalSet i64x1 a=2 b=$s_off
node $ls_do = LocalSet i64x1 a=3 b=$d_off
node $blk = Block i64x1 a=0 b=0
node $lp = Loop i64x1 proof={loop_pidx} a=0 b=0
node $i = LocalGet i64x1 a=0
node $lim = LocalGet i64x1 a=1
node $cmp = CmpLt maskx1 a=$i b=$lim
node $not = MaskNot maskx1 a=$cmp
node $bri = BrIf i64x1 a=$not b=1
node $so = LocalGet i64x1 a=2
node $sidx = Add i64x1 a=$so b=$i
node $byte = RegionLoad u8x1 a={src_slot} b=$sidx
node $do = LocalGet i64x1 a=3
node $didx = Add i64x1 a=$do b=$i
{val_expr}
node $c1 = ConstI64 i64x1 const_i64=1
node $next = Add i64x1 a=$i b=$c1
node $ls_next = LocalSet i64x1 a=0 b=$next
node $br = Br i64x1 a=0 b=0
node $end_lp = End i64x1 a=0 b=0
node $end_blk = End i64x1 a=0 b=0
node $final_i = LocalGet i64x1 a=0
node $end_fn = End i64x1 a=$final_i b=1
output $fn
"
    )
}

fn build_same_slot_copy_rul(src_off: i64, dst_off: i64, count: i64) -> String {
    format!(
        "\
cap STDIO
proof 1 rule=region_decl target=0 lo=0 hi=1048576 witness=u8:input
proof 2 rule=region_decl target=1 lo=0 hi=1048576 witness=u8:output
proof 3 rule=loop_bound target=0 lo=0 hi=100000 witness=0
proof 4 rule=func_sig target=0 lo=0 hi=none witness=i64
node $fn = Func i64x1 a=0 b=0
node $in_len = RegionLen i64x1 a=0
node $g = RegionGrow i64x1 a=1 b=$in_len
node $c0 = ConstI64 i64x1 const_i64=0
node $ls_k = LocalSet i64x1 a=0 b=$c0
node $ls_n = LocalSet i64x1 a=1 b=$in_len
node $blk0 = Block i64x1 a=0 b=0
node $lp0 = Loop i64x1 proof=3 a=0 b=0
node $k = LocalGet i64x1 a=0
node $n = LocalGet i64x1 a=1
node $cmp0 = CmpLt maskx1 a=$k b=$n
node $not0 = MaskNot maskx1 a=$cmp0
node $bri0 = BrIf i64x1 a=$not0 b=1
node $b0 = RegionLoad u8x1 a=0 b=$k
node $st0 = RegionStore u8x1 a=1 b=$k c=$b0
node $c1a = ConstI64 i64x1 const_i64=1
node $k_next = Add i64x1 a=$k b=$c1a
node $ls_kn = LocalSet i64x1 a=0 b=$k_next
node $br0 = Br i64x1 a=0 b=0
node $end_lp0 = End i64x1 a=0 b=0
node $end_blk0 = End i64x1 a=0 b=0
node $so = ConstI64 i64x1 const_i64={src_off}
node $do = ConstI64 i64x1 const_i64={dst_off}
node $cnt = ConstI64 i64x1 const_i64={count}
node $ls_i = LocalSet i64x1 a=0 b=$c0
node $ls_lim = LocalSet i64x1 a=1 b=$cnt
node $ls_so = LocalSet i64x1 a=2 b=$so
node $ls_do = LocalSet i64x1 a=3 b=$do
node $blk1 = Block i64x1 a=0 b=0
node $lp1 = Loop i64x1 proof=3 a=0 b=0
node $i = LocalGet i64x1 a=0
node $lim = LocalGet i64x1 a=1
node $cmp1 = CmpLt maskx1 a=$i b=$lim
node $not1 = MaskNot maskx1 a=$cmp1
node $bri1 = BrIf i64x1 a=$not1 b=1
node $s_base = LocalGet i64x1 a=2
node $sidx = Add i64x1 a=$s_base b=$i
node $b1 = RegionLoad u8x1 a=1 b=$sidx
node $d_base = LocalGet i64x1 a=3
node $didx = Add i64x1 a=$d_base b=$i
node $st1 = RegionStore u8x1 a=1 b=$didx c=$b1
node $c1b = ConstI64 i64x1 const_i64=1
node $i_next = Add i64x1 a=$i b=$c1b
node $ls_in = LocalSet i64x1 a=0 b=$i_next
node $br1 = Br i64x1 a=0 b=0
node $end_lp1 = End i64x1 a=0 b=0
node $end_blk1 = End i64x1 a=0 b=0
node $res = LocalGet i64x1 a=0
node $end_fn = End i64x1 a=$res b=1
output $fn
"
    )
}

fn build_const_data_to_region_copy_rul(
    seg_bytes: &str,
    src_off: i64,
    dst_off: i64,
    count: i64,
    dst_len: i64,
    loop_bound: u32,
) -> String {
    format!(
        "\
cap STDIO
data seg 0 \"{seg_bytes}\"
proof 2 rule=region_decl target=0 lo=0 hi=65536 witness=u8:output
proof 3 rule=loop_bound target=0 lo=0 hi={loop_bound} witness=0
proof 4 rule=func_sig target=0 lo=0 hi=none witness=i64
node $fn = Func i64x1 a=0 b=0
node $dlen = ConstI64 i64x1 const_i64={dst_len}
node $g = RegionGrow i64x1 a=0 b=$dlen
node $c0 = ConstI64 i64x1 const_i64=0
node $so = ConstI64 i64x1 const_i64={src_off}
node $do = ConstI64 i64x1 const_i64={dst_off}
node $cnt = ConstI64 i64x1 const_i64={count}
node $ls_i = LocalSet i64x1 a=0 b=$c0
node $ls_lim = LocalSet i64x1 a=1 b=$cnt
node $ls_so = LocalSet i64x1 a=2 b=$so
node $ls_do = LocalSet i64x1 a=3 b=$do
node $blk = Block i64x1 a=0 b=0
node $lp = Loop i64x1 proof=3 a=0 b=0
node $i = LocalGet i64x1 a=0
node $lim = LocalGet i64x1 a=1
node $cmp = CmpLt maskx1 a=$i b=$lim
node $not = MaskNot maskx1 a=$cmp
node $bri = BrIf i64x1 a=$not b=1
node $s_base = LocalGet i64x1 a=2
node $sidx = Add i64x1 a=$s_base b=$i
node $byte = ConstDataLoad u8x1 a=0 b=$sidx
node $d_base = LocalGet i64x1 a=3
node $didx = Add i64x1 a=$d_base b=$i
node $st = RegionStore u8x1 a=0 b=$didx c=$byte
node $c1 = ConstI64 i64x1 const_i64=1
node $next = Add i64x1 a=$i b=$c1
node $ls_next = LocalSet i64x1 a=0 b=$next
node $br = Br i64x1 a=0 b=0
node $end_lp = End i64x1 a=0 b=0
node $end_blk = End i64x1 a=0 b=0
node $res = LocalGet i64x1 a=0
node $end_fn = End i64x1 a=$res b=1
output $fn
"
    )
}

fn build_byte_eq_rul(a_off: i64, b_off: i64, count: i64) -> String {
    format!(
        "\
cap STDIO
proof 1 rule=region_decl target=0 lo=0 hi=1048576 witness=u8:input
proof 2 rule=loop_bound target=0 lo=0 hi=1000000 witness=0
proof 3 rule=func_sig target=0 lo=0 hi=none witness=i64
node $fn = Func i64x1 a=0 b=0
node $c0 = ConstI64 i64x1 const_i64=0
node $ao = ConstI64 i64x1 const_i64={a_off}
node $bo = ConstI64 i64x1 const_i64={b_off}
node $cnt = ConstI64 i64x1 const_i64={count}
node $ls_i = LocalSet i64x1 a=0 b=$c0
node $ls_lim = LocalSet i64x1 a=1 b=$cnt
node $ls_ao = LocalSet i64x1 a=2 b=$ao
node $ls_bo = LocalSet i64x1 a=3 b=$bo
node $blk = Block i64x1 a=0 b=0
node $lp = Loop i64x1 proof=2 a=0 b=0
node $i = LocalGet i64x1 a=0
node $lim = LocalGet i64x1 a=1
node $cmp = CmpLt maskx1 a=$i b=$lim
node $not = MaskNot maskx1 a=$cmp
node $bri = BrIf i64x1 a=$not b=1
node $a_base = LocalGet i64x1 a=2
node $aidx = Add i64x1 a=$a_base b=$i
node $ba = RegionLoad u8x1 a=0 b=$aidx
node $b_base = LocalGet i64x1 a=3
node $bidx = Add i64x1 a=$b_base b=$i
node $bb = RegionLoad u8x1 a=0 b=$bidx
node $eq = CmpEq maskx1 a=$ba b=$bb
node $neq = MaskNot maskx1 a=$eq
node $if = If i64x1 a=$neq b=0
node $ret_i = Return i64x1 a=$i b=0
node $end_if = End i64x1 a=0 b=0
node $c1 = ConstI64 i64x1 const_i64=1
node $next = Add i64x1 a=$i b=$c1
node $ls_next = LocalSet i64x1 a=0 b=$next
node $br = Br i64x1 a=0 b=0
node $end_lp = End i64x1 a=0 b=0
node $end_blk = End i64x1 a=0 b=0
node $c_eq = ConstI64 i64x1 const_i64=-1
node $end_fn = End i64x1 a=$c_eq b=1
output $fn
"
    )
}

fn build_1mib_bench_rul(iters: i64, force_scalar: bool) -> String {
    let chunk_size: i64 = 1_048_576; // 1 MiB
    let val_expr = if force_scalar {
        "node $z_u8 = ConstI64 i64x1 const_i64=0\n\
         node $z_b = Cast u8x1 a=$z_u8\n\
         node $b_out = BitXor u8x1 a=$byte b=$z_b\n\
         node $st = RegionStore u8x1 a=1 b=$i c=$b_out"
    } else {
        "node $st = RegionStore u8x1 a=1 b=$i c=$byte"
    };
    format!(
        "\
cap DIVERGE
proof 1 rule=region_decl target=0 lo=0 hi=2097152 witness=u8:plain
proof 2 rule=region_decl target=1 lo=0 hi=2097152 witness=u8:plain
proof 3 rule=func_sig target=0 lo=0 hi=none witness=i64
node $fn = Func i64x1 a=0 b=0
node $sz = ConstI64 i64x1 const_i64={chunk_size}
node $g0 = RegionGrow i64x1 a=0 b=$sz
node $g1 = RegionGrow i64x1 a=1 b=$sz
node $seed_idx = ConstI64 i64x1 const_i64=1048575
node $seed_v = ConstI64 i64x1 const_i64=77
node $seed_b = Cast u8x1 a=$seed_v
node $seed_st = RegionStore u8x1 a=0 b=$seed_idx c=$seed_b
node $c0 = ConstI64 i64x1 const_i64=0
node $iters = ConstI64 i64x1 const_i64={iters}
node $ls_rep = LocalSet i64x1 a=2 b=$c0
node $blk_out = Block i64x1 a=0 b=0
node $lp_out = Loop i64x1 a=0 b=0
node $rep = LocalGet i64x1 a=2
node $cmp_o = CmpLt maskx1 a=$rep b=$iters
node $not_o = MaskNot maskx1 a=$cmp_o
node $bri_o = BrIf i64x1 a=$not_o b=1
node $ls_i0 = LocalSet i64x1 a=0 b=$c0
node $blk_in = Block i64x1 a=0 b=0
node $lp_in = Loop i64x1 a=0 b=0
node $i = LocalGet i64x1 a=0
node $cmp_i = CmpLt maskx1 a=$i b=$sz
node $not_i = MaskNot maskx1 a=$cmp_i
node $bri_i = BrIf i64x1 a=$not_i b=1
node $byte = RegionLoad u8x1 a=0 b=$i
{val_expr}
node $c1 = ConstI64 i64x1 const_i64=1
node $next_i = Add i64x1 a=$i b=$c1
node $ls_inext = LocalSet i64x1 a=0 b=$next_i
node $br_in = Br i64x1 a=0 b=0
node $end_lpi = End i64x1 a=0 b=0
node $end_blki = End i64x1 a=0 b=0
node $c1o = ConstI64 i64x1 const_i64=1
node $next_r = Add i64x1 a=$rep b=$c1o
node $ls_rn = LocalSet i64x1 a=2 b=$next_r
node $br_out = Br i64x1 a=0 b=0
node $end_lpo = End i64x1 a=0 b=0
node $end_blko = End i64x1 a=0 b=0
node $chk = RegionLoad u8x1 a=1 b=$seed_idx
node $chk_i = Cast i64x1 a=$chk
node $end_fn = End i64x1 a=$chk_i b=1
output $fn
"
    )
}

#[test]
fn aot_bulk_u8_region_copy_fastpath_and_trap_parity() -> Result<(), String> {
    // 1. Verify O(1) detector recognizes ConstDataLoad->RegionStore both before AND after optimize_program.
    {
        let rul = build_const_data_to_region_copy_rul(
            "0123456789abcdefghijklmnopqrstuvwxyz",
            2,
            3,
            20,
            30,
            100,
        );
        let prog = assemble_rul(&rul).map_err(|e| e.to_string())?;
        let (opt_prog, _) = optimize_program(&prog).map_err(|e| e.to_string())?;
        for p in [&prog, &opt_prog] {
            let scan = ScProgramFlags::scan_program(p).map_err(|e| e.to_string())?;
            let mut scratch = ScUnitScratch::new(scan.flags);
            let mut regions: [Option<AotRegionDecl>; 64] = [None; 64];
            if let Some(slot0) = regions.first_mut() {
                *slot0 = Some(AotRegionDecl {
                    min_len: 0,
                    max_len: 65536,
                    elem: ElemType::U8,
                    role: RegionRole::Output,
                });
            }
            let sig = p.proofs.iter().find_map(|pr| pr.decode_func_sig());
            let func_sigs = vec![sig];
            let mut tables = empty_dispatch_tables();
            tables.const_segs.push(AotConstSeg { offset: 0, len: 36 });
            sc_analyze_unit(
                &p.nodes,
                &regions,
                &func_sigs,
                &tables,
                sig,
                None,
                &mut scratch,
            )
            .map_err(|e| e.to_string())?;
            let loop_idx = p
                .nodes
                .iter()
                .position(|f| f.opcode == Opcode::Loop)
                .ok_or_else(|| "missing Loop".to_owned())?;
            let end_idx = scratch.nodes.get(loop_idx).map_or(0, |n| n.aux as usize);
            let detected = detect_bulk_u8_loop(
                &p.nodes, &scratch, &regions, p, &tables, sig, loop_idx, end_idx,
            );
            assert!(
                matches!(
                    detected.map(|d| d.kind),
                    Some(BulkU8LoopKind::Copy {
                        src: BulkByteSrc::ConstData(0),
                        dst_slot: 0,
                        ..
                    })
                ),
                "expected ConstDataLoad -> RegionStore bulk copy idiom detection"
            );
        }
    }

    // 2. ConstDataLoad -> RegionStore bit-for-bit Tier 0 == AOT across sizes & unaligned offsets.
    let const_payload = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789abcdefghijklmnopqrstuvwxyz+-";
    for (src_off, dst_off, count, dst_len) in [
        (0, 0, 0, 16),
        (0, 0, 1, 16),
        (3, 5, 7, 32),
        (1, 2, 15, 32),
        (0, 0, 16, 32),
        (5, 3, 33, 64),
        (0, 0, 64, 64),
    ] {
        let rul = build_const_data_to_region_copy_rul(
            const_payload,
            src_off,
            dst_off,
            count,
            dst_len,
            1000,
        );
        let prog = assemble_rul(&rul).map_err(|e| e.to_string())?;
        let r0 =
            execute_tier0_interpreter_with_input(&prog, &[], &[]).map_err(|e| e.to_string())?;
        let aout = run_aot_output_bytes(&prog, &format!("cd_cp_{src_off}_{dst_off}_{count}"), &[])
            .map_err(|e| e.to_string())?;
        assert_eq!(
            r0.output,
            RuntimeValue::TypedScalar(TypedScalar::i64(count))
        );
        assert_eq!(r0.output_bytes.as_deref(), Some(aout.as_slice()));
    }

    // ConstData OOB trap (71).
    {
        let rul = build_const_data_to_region_copy_rul(const_payload, 50, 0, 20, 64, 1000);
        let prog = assemble_rul(&rul).map_err(|e| e.to_string())?;
        assert!(matches!(
            execute_tier0_interpreter_with_input(&prog, &[], &[]),
            Err(ExecError::ConstDataOutOfBounds { .. })
        ));
        assert!(matches!(
            run_aot_output_bytes(&prog, "cd_oob", &[]),
            Err(AotError::GatherOutOfBounds)
        ));
    }

    // 3. Distinct-slot RegionLoad -> RegionStore parity across 0 B, 1..15 B, unaligned, 64 KiB, 1 MiB.
    let sizes_and_offsets: &[(usize, i64, i64, i64, i64)] = &[
        (32, 0, 0, 0, 32),
        (32, 0, 0, 1, 32),
        (32, 1, 3, 5, 32),
        (32, 3, 5, 7, 32),
        (32, 2, 1, 8, 32),
        (32, 5, 3, 15, 32),
        (64, 3, 5, 31, 64),
        (64, 1, 7, 32, 64),
        (64, 3, 5, 33, 64),
        (65_536 + 17, 7, 11, 65_536, 65_536 + 17),
    ];
    for &(in_len, src_off, dst_off, count, dst_len) in sizes_and_offsets {
        let input: Vec<u8> = (0..in_len)
            .map(|i| ((i.wrapping_mul(37).wrapping_add(13)) & 0xFF) as u8)
            .collect();
        let rul = build_region_to_region_copy_rul(
            0,
            1,
            src_off,
            dst_off,
            count,
            Some(100_000),
            dst_len,
            false,
        );
        let prog = assemble_rul(&rul).map_err(|e| e.to_string())?;
        let r0 =
            execute_tier0_interpreter_with_input(&prog, &[], &input).map_err(|e| e.to_string())?;
        let aout =
            run_aot_output_bytes(&prog, &format!("rr_cp_{count}_{src_off}_{dst_off}"), &input)
                .map_err(|e| e.to_string())?;
        assert_eq!(
            r0.output,
            RuntimeValue::TypedScalar(TypedScalar::i64(count))
        );
        assert_eq!(r0.output_bytes.as_deref(), Some(aout.as_slice()));
    }

    // 1 MiB unaligned copy parity check.
    {
        let one_mib = 1_048_576usize;
        let input: Vec<u8> = (0..one_mib + 13)
            .map(|i| ((i.wrapping_mul(131).wrapping_add(7)) & 0xFF) as u8)
            .collect();
        let rul = build_region_to_region_copy_rul(
            0,
            1,
            5,
            3,
            one_mib as i64,
            None,
            (one_mib + 13) as i64,
            false,
        );
        let prog = assemble_rul(&rul).map_err(|e| e.to_string())?;
        let aout = run_aot_output_bytes(&prog, "rr_cp_1mib", &input).map_err(|e| e.to_string())?;
        assert_eq!(aout.len(), one_mib + 13);
        assert_eq!(aout.get(0..3), Some(&[0u8, 0, 0][..]));
        assert_eq!(
            aout.get(3..(3 + one_mib)),
            input.get(5..(5 + one_mib)),
            "1 MiB unaligned bulk copy byte mismatch"
        );
    }

    // 4. Same-slot overlapping forward shift (`dst_off > src_off`) & backward shift (`dst_off < src_off`).
    {
        let input: Vec<u8> = (0..64u8).map(|i| i.wrapping_add(1)).collect();
        for (src_off, dst_off, count, tag) in [
            (4, 5, 40, "same_slot_fwd_overlap"),
            (5, 4, 40, "same_slot_bwd_shift"),
            (0, 32, 32, "same_slot_disjoint"),
        ] {
            let rul = build_same_slot_copy_rul(src_off, dst_off, count);
            let prog = assemble_rul(&rul).map_err(|e| e.to_string())?;
            let r0 = execute_tier0_interpreter_with_input(&prog, &[], &input)
                .map_err(|e| e.to_string())?;
            let aout = run_aot_output_bytes(&prog, tag, &input).map_err(|e| e.to_string())?;
            assert_eq!(
                r0.output,
                RuntimeValue::TypedScalar(TypedScalar::i64(count))
            );
            assert_eq!(
                r0.output_bytes.as_deref(),
                Some(aout.as_slice()),
                "{tag}: AOT output diverged from Tier 0"
            );
        }
    }

    // 5. Trap parity & exact trap priority (LoopBound = 70 vs Region OOB = 71).
    let trap_input = vec![0x5Au8; 64];
    let trap_cases = [
        (
            "loop_bound_only",
            Some(10u32),
            20i64,
            64i64,
            AOT_EXIT_CONTRACT_FAILED,
        ),
        (
            "region_oob_only",
            Some(100u32),
            40i64,
            20i64,
            AOT_EXIT_GATHER_OOB,
        ),
        (
            "oob_before_bound",
            Some(25u32),
            40i64,
            10i64,
            AOT_EXIT_GATHER_OOB,
        ),
        (
            "bound_before_oob",
            Some(10u32),
            40i64,
            20i64,
            AOT_EXIT_CONTRACT_FAILED,
        ),
    ];
    for (tag, bound, count, dst_len, expected_code) in trap_cases {
        let rul = build_region_to_region_copy_rul(0, 1, 0, 0, count, bound, dst_len, false);
        let prog = assemble_rul(&rul).map_err(|e| e.to_string())?;
        let t0 = execute_tier0_interpreter_with_input(&prog, &[], &trap_input);
        let aot = run_aot_output_bytes(&prog, tag, &trap_input);
        if expected_code == AOT_EXIT_CONTRACT_FAILED {
            assert!(
                matches!(t0, Err(ExecError::LoopBoundExceeded { .. })),
                "{tag}: expected Tier 0 LoopBoundExceeded, got {t0:?}"
            );
            assert!(
                matches!(aot, Err(AotError::ContractAssertionFailed)),
                "{tag}: expected AOT exit 70 (ContractAssertionFailed), got {aot:?}"
            );
        } else {
            assert!(
                matches!(t0, Err(ExecError::RegionBoundsOutOfRange { .. })),
                "{tag}: expected Tier 0 RegionBoundsOutOfRange, got {t0:?}"
            );
            assert!(
                matches!(aot, Err(AotError::GatherOutOfBounds)),
                "{tag}: expected AOT exit 71 (GatherOutOfBounds), got {aot:?}"
            );
        }
    }

    // 6. Byte-equality bulk loop parity (equal, early/mid/tail mismatch, OOB).
    {
        let mut buf = vec![0u8; 128];
        for (i, b) in buf.iter_mut().enumerate().take(64) {
            *b = (i as u8).wrapping_mul(5).wrapping_add(3);
        }
        for i in 0..64 {
            let v = buf.get(i).copied().unwrap_or(0);
            if let Some(dst) = buf.get_mut(64 + i) {
                *dst = v;
            }
        }
        let eq_rul = build_byte_eq_rul(3, 67, 45);
        let eq_prog = assemble_rul(&eq_rul).map_err(|e| e.to_string())?;
        let r0 =
            execute_tier0_interpreter_with_input(&eq_prog, &[], &buf).map_err(|e| e.to_string())?;
        let av = run_aot_scalar_i64(&eq_prog, "bulk_eq_match", &buf).map_err(|e| e.to_string())?;
        assert_eq!(r0.output, RuntimeValue::TypedScalar(TypedScalar::i64(-1)));
        assert_eq!(av, -1);

        for mismatch_rel in [0usize, 19, 43] {
            let mut bad = buf.clone();
            if let Some(b) = bad.get_mut(67 + mismatch_rel) {
                *b ^= 0xFF;
            }
            let r0m = execute_tier0_interpreter_with_input(&eq_prog, &[], &bad)
                .map_err(|e| e.to_string())?;
            let avm = run_aot_scalar_i64(&eq_prog, &format!("bulk_eq_mis_{mismatch_rel}"), &bad)
                .map_err(|e| e.to_string())?;
            assert_eq!(
                r0m.output,
                RuntimeValue::TypedScalar(TypedScalar::i64(mismatch_rel as i64))
            );
            assert_eq!(avm, mismatch_rel as i64);
        }

        // Early mismatch BEFORE later OOB: buf[0] != buf[100] returns 0 instead of falsely trapping OOB!
        let oob_eq_rul = build_byte_eq_rul(0, 100, 40);
        let oob_eq_prog = assemble_rul(&oob_eq_rul).map_err(|e| e.to_string())?;
        let r_early = execute_tier0_interpreter_with_input(&oob_eq_prog, &[], &buf)
            .map_err(|e| e.to_string())?;
        let av_early = run_aot_scalar_i64(&oob_eq_prog, "bulk_eq_early_before_oob", &buf)
            .map_err(|e| e.to_string())?;
        assert_eq!(
            r_early.output,
            RuntimeValue::TypedScalar(TypedScalar::i64(0))
        );
        assert_eq!(av_early, 0);

        // All 28 in-bounds bytes match (`buf[0..28] == buf[100..128]`), then i=28 hits OOB -> exit 71!
        let mut oob_buf = vec![0x42u8; 128];
        for i in 0..28 {
            if let Some(a) = oob_buf.get_mut(i) {
                *a = i as u8;
            }
            if let Some(b) = oob_buf.get_mut(100 + i) {
                *b = i as u8;
            }
        }
        assert!(matches!(
            execute_tier0_interpreter_with_input(&oob_eq_prog, &[], &oob_buf),
            Err(ExecError::RegionBoundsOutOfRange { .. })
        ));
        assert!(matches!(
            run_aot_scalar_i64(&oob_eq_prog, "bulk_eq_oob", &oob_buf),
            Err(AotError::GatherOutOfBounds)
        ));
    }

    // 7. 1 MiB bulk vs. forced scalar output parity + cross-target compilation parity
    //    (the wall-clock >= 4.0x speedup gate runs in `aot_bulk_u8_region_copy_speedup_gate`).
    {
        let bulk_prog =
            assemble_rul(&build_1mib_bench_rul(64, false)).map_err(|e| e.to_string())?;
        let scalar_prog =
            assemble_rul(&build_1mib_bench_rul(64, true)).map_err(|e| e.to_string())?;
        let bulk_exe = temp_bin_path("bench_1mib_bulk");
        let scalar_exe = temp_bin_path("bench_1mib_scalar");
        compile_rl_to_executable(&bulk_prog, &bulk_exe).map_err(|e| e.to_string())?;
        compile_rl_to_executable(&scalar_prog, &scalar_exe).map_err(|e| e.to_string())?;

        let bulk_res = run_compiled_scalar_executable(&bulk_exe);
        let scalar_res = run_compiled_scalar_executable(&scalar_exe);
        let _ = std::fs::remove_file(&bulk_exe);
        let _ = std::fs::remove_file(&scalar_exe);

        assert_eq!(bulk_res.map_err(|e| e.to_string())?.to_bits(), 77);
        assert_eq!(scalar_res.map_err(|e| e.to_string())?.to_bits(), 77);

        // Cross-target AArch64 Linux/macOS + Windows x64 compilation parity for bulk copy & eq.
        let eq_prog = assemble_rul(&build_byte_eq_rul(0, 64, 32)).map_err(|e| e.to_string())?;
        for (label, target) in [
            ("a64_linux", AotTarget::AArch64Linux),
            ("a64_macos", AotTarget::AArch64Macos),
            ("x64_win", AotTarget::X86_64Windows),
        ] {
            let p_cp = temp_bin_path(&format!("bulk_1mib_cp_{label}"));
            let res_cp = compile_rl_to_executable_for_target(&bulk_prog, &p_cp, target);
            let _ = std::fs::remove_file(&p_cp);
            res_cp.map_err(|e| format!("bulk copy failed on {label}: {e}"))?;

            let p_eq = temp_bin_path(&format!("bulk_eq_{label}"));
            let res_eq = compile_rl_to_executable_for_target(&eq_prog, &p_eq, target);
            let _ = std::fs::remove_file(&p_eq);
            res_eq.map_err(|e| format!("bulk eq failed on {label}: {e}"))?;
        }
    }
    Ok(())
}

/// Release wall-clock speedup benchmark gate for the `64 x 1 MiB` (`64 MiB`) bulk `u8x1` region
/// copy fast path vs. forced scalar loop (split out of the default suite so shared-host jitter
/// never flakes `cargo test`).
#[test]
#[ignore = "release bulk-copy speedup benchmark gate (run with --release -- --ignored --nocapture --test-threads=1)"]
fn aot_bulk_u8_region_copy_speedup_gate() -> Result<(), String> {
    const RUNS: usize = 3;
    let bulk_prog = assemble_rul(&build_1mib_bench_rul(64, false)).map_err(|e| e.to_string())?;
    let scalar_prog = assemble_rul(&build_1mib_bench_rul(64, true)).map_err(|e| e.to_string())?;
    let bulk_exe = temp_bin_path("bench_1mib_bulk_gate");
    let scalar_exe = temp_bin_path("bench_1mib_scalar_gate");
    compile_rl_to_executable(&bulk_prog, &bulk_exe).map_err(|e| e.to_string())?;
    compile_rl_to_executable(&scalar_prog, &scalar_exe).map_err(|e| e.to_string())?;

    let warm_bulk = run_compiled_scalar_executable(&bulk_exe);
    let warm_scalar = run_compiled_scalar_executable(&scalar_exe);
    if warm_bulk.is_err() || warm_scalar.is_err() {
        let _ = std::fs::remove_file(&bulk_exe);
        let _ = std::fs::remove_file(&scalar_exe);
    }
    assert_eq!(warm_bulk.map_err(|e| e.to_string())?.to_bits(), 77);
    assert_eq!(warm_scalar.map_err(|e| e.to_string())?.to_bits(), 77);

    let mut bulk_ns = [0u128; RUNS];
    let mut scalar_ns = [0u128; RUNS];
    for i in 0..RUNS {
        let t0 = Instant::now();
        let b_res = run_compiled_scalar_executable(&bulk_exe);
        let elapsed_b = t0.elapsed().as_nanos();
        if b_res.is_err() {
            let _ = std::fs::remove_file(&bulk_exe);
            let _ = std::fs::remove_file(&scalar_exe);
        }
        assert_eq!(b_res.map_err(|e| e.to_string())?.to_bits(), 77);
        if let Some(slot) = bulk_ns.get_mut(i) {
            *slot = elapsed_b;
        }

        let t1 = Instant::now();
        let s_res = run_compiled_scalar_executable(&scalar_exe);
        let elapsed_s = t1.elapsed().as_nanos();
        if s_res.is_err() {
            let _ = std::fs::remove_file(&bulk_exe);
            let _ = std::fs::remove_file(&scalar_exe);
        }
        assert_eq!(s_res.map_err(|e| e.to_string())?.to_bits(), 77);
        if let Some(slot) = scalar_ns.get_mut(i) {
            *slot = elapsed_s;
        }
    }
    bulk_ns.sort_unstable();
    scalar_ns.sort_unstable();
    let _ = std::fs::remove_file(&bulk_exe);
    let _ = std::fs::remove_file(&scalar_exe);

    let med_bulk = bulk_ns.get(RUNS / 2).copied().unwrap_or(1).max(1);
    let med_scalar = scalar_ns.get(RUNS / 2).copied().unwrap_or(1).max(1);
    let speedup = (med_scalar as f64) / (med_bulk as f64);
    println!(
        "[GH-84 AC-3] 64x1MiB copy: bulk={} us vs scalar={} us -> {speedup:.2}x speedup",
        med_bulk / 1000,
        med_scalar / 1000
    );
    assert!(
        speedup >= 4.0,
        "1 MiB bulk copy speedup was {speedup:.2}x (bulk={} us vs scalar={} us), expected >= 4.0x",
        med_bulk / 1000,
        med_scalar / 1000
    );
    Ok(())
}

// =========================================================================
// Verifier Repair Regressions (Trap-Preserving Cast DCE, Upfront Verify,
// and Bounded Bulk-Eq LoopBound Parity)
// =========================================================================

#[test]
fn optimizer_preserves_dead_trapping_float_to_int_casts() -> Result<(), String> {
    // 1. Dead `Cast i64x1` / `Cast u8x1` of `ConstF64` carrying an `i64x1` `type_lane` tag.
    let const_f64_mislabelled_rul = "\
cap NONE
proof 1 rule=func_sig target=0 lo=0 hi=none witness=i64
node $fn = Func i64x1 a=0 b=0
node $huge = ConstF64 i64x1 const=1e30
node $dead_cast = Cast i64x1 a=$huge
node $ret = ConstI64 i64x1 const_i64=7
node $end = End i64x1 a=$ret b=1
output $fn
";
    let p1 = assemble_rul(const_f64_mislabelled_rul).map_err(|e| e.to_string())?;
    verify_program(&p1).map_err(|e| e.to_string())?;
    let (opt1, _rep1) = optimize_program(&p1).map_err(|e| e.to_string())?;
    assert!(
        opt1.nodes.iter().any(|f| f.opcode == Opcode::Cast),
        "dead trapping F64->I64 Cast from ConstF64 (tagged i64x1) must NOT be eliminated"
    );
    assert!(matches!(
        execute_tier0_interpreter(&opt1, &[]),
        Err(ExecError::CastOutOfRange { .. })
    ));
    assert!(matches!(
        run_aot_scalar(&opt1, "dead_cast_const_f64"),
        Err(AotError::CastOutOfRange)
    ));

    // 2. Dead `Cast u8x1` of `ConstF64` tagged `i64x1`.
    let const_f64_u8_rul = "\
cap NONE
proof 1 rule=func_sig target=0 lo=0 hi=none witness=i64
node $fn = Func i64x1 a=0 b=0
node $huge = ConstF64 i64x1 const=300.0
node $dead_cast = Cast u8x1 a=$huge
node $ret = ConstI64 i64x1 const_i64=7
node $end = End i64x1 a=$ret b=1
output $fn
";
    let p2 = assemble_rul(const_f64_u8_rul).map_err(|e| e.to_string())?;
    verify_program(&p2).map_err(|e| e.to_string())?;
    let (opt2, _rep2) = optimize_program(&p2).map_err(|e| e.to_string())?;
    assert!(
        opt2.nodes.iter().any(|f| f.opcode == Opcode::Cast),
        "dead trapping F64->U8 Cast from ConstF64 (tagged i64x1) must NOT be eliminated"
    );
    assert!(matches!(
        execute_tier0_interpreter(&opt2, &[]),
        Err(ExecError::CastOutOfRange { .. })
    ));
    assert!(matches!(
        run_aot_scalar(&opt2, "dead_cast_const_f64_u8"),
        Err(AotError::CastOutOfRange)
    ));

    // 3. Dead `Cast i64x1` of `Div i64x1` operating on `F64` (0.0 / 0.0 = NaN).
    let div_nan_rul = "\
cap NONE
proof 1 rule=func_sig target=0 lo=0 hi=none witness=i64
node $fn = Func i64x1 a=0 b=0
node $z = ConstF64 f64x1 const=0.0
node $nan = Div i64x1 a=$z b=$z
node $dead_cast = Cast i64x1 a=$nan
node $ret = ConstI64 i64x1 const_i64=42
node $end = End i64x1 a=$ret b=1
output $fn
";
    let p3 = assemble_rul(div_nan_rul).map_err(|e| e.to_string())?;
    verify_program(&p3).map_err(|e| e.to_string())?;
    let (opt3, _rep3) = optimize_program(&p3).map_err(|e| e.to_string())?;
    assert!(
        opt3.nodes.iter().any(|f| f.opcode == Opcode::Cast),
        "dead trapping F64->I64 Cast from F64 Div (tagged i64x1) must NOT be eliminated"
    );
    assert!(matches!(
        execute_tier0_interpreter(&opt3, &[]),
        Err(ExecError::CastOutOfRange { .. })
    ));
    assert!(matches!(
        run_aot_scalar(&opt3, "dead_cast_div_nan"),
        Err(AotError::CastOutOfRange)
    ));
    Ok(())
}

#[test]
fn optimizer_rejects_invalid_inputs_with_dead_pure_errors() -> Result<(), String> {
    // 1. Dead `LocalGet` of uninitialized local slot 7.
    let uninit_rul = "\
cap NONE
proof 1 rule=func_sig target=0 lo=0 hi=none witness=i64
node $fn = Func i64x1 a=0 b=0
node $bad = LocalGet i64x1 a=7
node $ret = ConstI64 i64x1 const_i64=1
node $end = End i64x1 a=$ret b=1
output $fn
";
    let p_uninit = assemble_rul(uninit_rul).map_err(|e| e.to_string())?;
    assert!(matches!(
        optimize_program(&p_uninit),
        Err(OptimizeError::InputVerifyFailed(d))
            if matches!(d.kind, VerifyErrorKind::UninitializedLocalRead { slot: 7 })
    ));

    // 2. Dead `Add i64x1` mixing `I64` and `F64`.
    let mismatch_rul = "\
cap NONE
proof 1 rule=func_sig target=0 lo=0 hi=none witness=i64
node $fn = Func i64x1 a=0 b=0
node $ci = ConstI64 i64x1 const_i64=1
node $cf = ConstF64 f64x1 const=2.0
node $bad = Add i64x1 a=$ci b=$cf
node $end = End i64x1 a=$ci b=1
output $fn
";
    let p_mismatch = assemble_rul(mismatch_rul).map_err(|e| e.to_string())?;
    assert!(matches!(
        optimize_program(&p_mismatch),
        Err(OptimizeError::InputVerifyFailed(d))
            if matches!(
                d.kind,
                VerifyErrorKind::ElementTypeMismatch {
                    expected: ElemType::I64,
                    actual: ElemType::F64
                }
            )
    ));
    Ok(())
}

#[test]
fn aot_bulk_eq_loop_bound_parity_when_if_continues() -> Result<(), String> {
    let check_detected = |prog: &RulProgram| -> Result<Option<BulkU8LoopKind>, String> {
        let scan = ScProgramFlags::scan_program(prog).map_err(|e| e.to_string())?;
        let mut scratch = ScUnitScratch::new(scan.flags);
        let mut regions: [Option<AotRegionDecl>; 64] = [None; 64];
        if let Some(slot0) = regions.first_mut() {
            *slot0 = Some(AotRegionDecl {
                min_len: 0,
                max_len: 1_048_576,
                elem: ElemType::U8,
                role: RegionRole::Input,
            });
        }
        let sig = prog.proofs.iter().find_map(|pr| pr.decode_func_sig());
        let func_sigs = vec![sig];
        let tables = empty_dispatch_tables();
        sc_analyze_unit(
            &prog.nodes,
            &regions,
            &func_sigs,
            &tables,
            sig,
            None,
            &mut scratch,
        )
        .map_err(|e| e.to_string())?;
        let loop_idx = prog
            .nodes
            .iter()
            .position(|f| f.opcode == Opcode::Loop)
            .ok_or_else(|| "missing Loop".to_owned())?;
        let end_idx = scratch.nodes.get(loop_idx).map_or(0, |n| n.aux as usize);
        Ok(detect_bulk_u8_loop(
            &prog.nodes,
            &scratch,
            &regions,
            prog,
            &tables,
            sig,
            loop_idx,
            end_idx,
        )
        .map(|d| d.kind))
    };

    // 1. Bounded `If (!eq)` body modifies `limit` (`local[1] = 105`) and continues looping
    //    (LoopBound hi=100, mismatch at byte 95 -> 105 iterations > 100 -> must trap exit 70!).
    let modify_limit_rul = "\
cap STDIO
proof 1 rule=region_decl target=0 lo=0 hi=1048576 witness=u8:input
proof 2 rule=loop_bound target=0 lo=0 hi=100 witness=0
proof 3 rule=func_sig target=0 lo=0 hi=none witness=i64
node $fn = Func i64x1 a=0 b=0
node $c0 = ConstI64 i64x1 const_i64=0
node $c100 = ConstI64 i64x1 const_i64=100
node $c128 = ConstI64 i64x1 const_i64=128
node $c105 = ConstI64 i64x1 const_i64=105
node $ls_i = LocalSet i64x1 a=0 b=$c0
node $ls_lim = LocalSet i64x1 a=1 b=$c100
node $ls_ao = LocalSet i64x1 a=2 b=$c0
node $ls_bo = LocalSet i64x1 a=3 b=$c128
node $blk = Block i64x1 a=0 b=0
node $lp = Loop i64x1 proof=2 a=0 b=0
node $i = LocalGet i64x1 a=0
node $lim = LocalGet i64x1 a=1
node $cmp = CmpLt maskx1 a=$i b=$lim
node $not = MaskNot maskx1 a=$cmp
node $bri = BrIf i64x1 a=$not b=1
node $a_base = LocalGet i64x1 a=2
node $aidx = Add i64x1 a=$a_base b=$i
node $ba = RegionLoad u8x1 a=0 b=$aidx
node $b_base = LocalGet i64x1 a=3
node $bidx = Add i64x1 a=$b_base b=$i
node $bb = RegionLoad u8x1 a=0 b=$bidx
node $eq = CmpEq maskx1 a=$ba b=$bb
node $neq = MaskNot maskx1 a=$eq
node $if = If i64x1 a=$neq b=0
node $ls_bump = LocalSet i64x1 a=1 b=$c105
node $end_if = End i64x1 a=0 b=0
node $c1 = ConstI64 i64x1 const_i64=1
node $next = Add i64x1 a=$i b=$c1
node $ls_next = LocalSet i64x1 a=0 b=$next
node $br = Br i64x1 a=0 b=0
node $end_lp = End i64x1 a=0 b=0
node $end_blk = End i64x1 a=0 b=0
node $res = LocalGet i64x1 a=0
node $end_fn = End i64x1 a=$res b=1
output $fn
";
    let prog_lim = assemble_rul(modify_limit_rul).map_err(|e| e.to_string())?;
    verify_program(&prog_lim).map_err(|e| e.to_string())?;
    assert!(
        check_detected(&prog_lim)?.is_none(),
        "If (!eq) body that falls through must NOT be detected as bulk Eq"
    );
    let mut buf1 = vec![0x2Au8; 256];
    if let Some(b) = buf1.get_mut(128 + 95) {
        *b = 0x99;
    }
    assert!(matches!(
        execute_tier0_interpreter_with_input(&prog_lim, &[], &buf1),
        Err(ExecError::LoopBoundExceeded { .. })
    ));
    assert!(matches!(
        run_aot_scalar_i64(&prog_lim, "bulk_eq_mod_limit", &buf1),
        Err(AotError::ContractAssertionFailed)
    ));

    // 2. Bounded `If (!eq)` body resets `i` (`local[0] = 0`) once and continues looping
    //    (LoopBound hi=60, mismatch at byte 40 -> 100 back-edges > 60 -> must trap exit 70!).
    let reset_i_rul = "\
cap STDIO
proof 1 rule=region_decl target=0 lo=0 hi=1048576 witness=u8:input
proof 2 rule=loop_bound target=0 lo=0 hi=60 witness=0
proof 3 rule=func_sig target=0 lo=0 hi=none witness=i64
node $fn = Func i64x1 a=0 b=0
node $c0 = ConstI64 i64x1 const_i64=0
node $c1_init = ConstI64 i64x1 const_i64=1
node $c60 = ConstI64 i64x1 const_i64=60
node $c128 = ConstI64 i64x1 const_i64=128
node $ls_i = LocalSet i64x1 a=0 b=$c0
node $ls_lim = LocalSet i64x1 a=1 b=$c60
node $ls_ao = LocalSet i64x1 a=2 b=$c0
node $ls_bo = LocalSet i64x1 a=3 b=$c128
node $ls_flag = LocalSet i64x1 a=4 b=$c0
node $blk = Block i64x1 a=0 b=0
node $lp = Loop i64x1 proof=2 a=0 b=0
node $i = LocalGet i64x1 a=0
node $lim = LocalGet i64x1 a=1
node $cmp = CmpLt maskx1 a=$i b=$lim
node $not = MaskNot maskx1 a=$cmp
node $bri = BrIf i64x1 a=$not b=1
node $a_base = LocalGet i64x1 a=2
node $aidx = Add i64x1 a=$a_base b=$i
node $ba = RegionLoad u8x1 a=0 b=$aidx
node $b_base = LocalGet i64x1 a=3
node $bidx = Add i64x1 a=$b_base b=$i
node $bb = RegionLoad u8x1 a=0 b=$bidx
node $eq = CmpEq maskx1 a=$ba b=$bb
node $neq = MaskNot maskx1 a=$eq
node $if = If i64x1 a=$neq b=0
node $fl = LocalGet i64x1 a=4
node $is_zero = CmpEq maskx1 a=$fl b=$c0
node $if_once = If i64x1 a=$is_zero b=0
node $ls_setfl = LocalSet i64x1 a=4 b=$c1_init
node $ls_reset = LocalSet i64x1 a=0 b=$c0
node $br_loop = Br i64x1 a=2 b=0
node $end_once = End i64x1 a=0 b=0
node $end_if = End i64x1 a=0 b=0
node $c1 = ConstI64 i64x1 const_i64=1
node $next = Add i64x1 a=$i b=$c1
node $ls_next = LocalSet i64x1 a=0 b=$next
node $br = Br i64x1 a=0 b=0
node $end_lp = End i64x1 a=0 b=0
node $end_blk = End i64x1 a=0 b=0
node $res = LocalGet i64x1 a=4
node $end_fn = End i64x1 a=$res b=1
output $fn
";
    let prog_rst = assemble_rul(reset_i_rul).map_err(|e| e.to_string())?;
    verify_program(&prog_rst).map_err(|e| e.to_string())?;
    assert!(
        check_detected(&prog_rst)?.is_none(),
        "If (!eq) body that resets i and branches to Loop must NOT be detected as bulk Eq"
    );
    let mut buf2 = vec![0x33u8; 256];
    if let Some(b) = buf2.get_mut(128 + 40) {
        *b = 0x77;
    }
    assert!(matches!(
        execute_tier0_interpreter_with_input(&prog_rst, &[], &buf2),
        Err(ExecError::LoopBoundExceeded { .. })
    ));
    assert!(matches!(
        run_aot_scalar_i64(&prog_rst, "bulk_eq_reset_i", &buf2),
        Err(AotError::ContractAssertionFailed)
    ));

    // 3. Positive control: bounded `If (!eq)` that unconditionally exits the enclosing `Block`
    //    via `Br 2` IS still detected as `BulkU8LoopKind::Eq` and matches Tier 0 == AOT.
    let br2_exit_rul = "\
cap STDIO
proof 1 rule=region_decl target=0 lo=0 hi=1048576 witness=u8:input
proof 2 rule=loop_bound target=0 lo=0 hi=100 witness=0
proof 3 rule=func_sig target=0 lo=0 hi=none witness=i64
node $fn = Func i64x1 a=0 b=0
node $c0 = ConstI64 i64x1 const_i64=0
node $c_neg1 = ConstI64 i64x1 const_i64=-1
node $c45 = ConstI64 i64x1 const_i64=45
node $c128 = ConstI64 i64x1 const_i64=128
node $ls_i = LocalSet i64x1 a=0 b=$c0
node $ls_lim = LocalSet i64x1 a=1 b=$c45
node $ls_ao = LocalSet i64x1 a=2 b=$c0
node $ls_bo = LocalSet i64x1 a=3 b=$c128
node $ls_out = LocalSet i64x1 a=4 b=$c_neg1
node $blk = Block i64x1 a=0 b=0
node $lp = Loop i64x1 proof=2 a=0 b=0
node $i = LocalGet i64x1 a=0
node $lim = LocalGet i64x1 a=1
node $cmp = CmpLt maskx1 a=$i b=$lim
node $not = MaskNot maskx1 a=$cmp
node $bri = BrIf i64x1 a=$not b=1
node $a_base = LocalGet i64x1 a=2
node $aidx = Add i64x1 a=$a_base b=$i
node $ba = RegionLoad u8x1 a=0 b=$aidx
node $b_base = LocalGet i64x1 a=3
node $bidx = Add i64x1 a=$b_base b=$i
node $bb = RegionLoad u8x1 a=0 b=$bidx
node $eq = CmpEq maskx1 a=$ba b=$bb
node $neq = MaskNot maskx1 a=$eq
node $if = If i64x1 a=$neq b=0
node $ls_hit = LocalSet i64x1 a=4 b=$i
node $br_exit = Br i64x1 a=2 b=0
node $end_if = End i64x1 a=0 b=0
node $c1 = ConstI64 i64x1 const_i64=1
node $next = Add i64x1 a=$i b=$c1
node $ls_next = LocalSet i64x1 a=0 b=$next
node $br = Br i64x1 a=0 b=0
node $end_lp = End i64x1 a=0 b=0
node $end_blk = End i64x1 a=0 b=0
node $res = LocalGet i64x1 a=4
node $end_fn = End i64x1 a=$res b=1
output $fn
";
    let prog_br2 = assemble_rul(br2_exit_rul).map_err(|e| e.to_string())?;
    verify_program(&prog_br2).map_err(|e| e.to_string())?;
    assert!(
        matches!(check_detected(&prog_br2)?, Some(BulkU8LoopKind::Eq { .. })),
        "If (!eq) body ending with unconditional `Br 2` should still match BulkU8LoopKind::Eq"
    );
    let mut buf3 = vec![0x41u8; 256];
    let r_eq =
        execute_tier0_interpreter_with_input(&prog_br2, &[], &buf3).map_err(|e| e.to_string())?;
    let a_eq =
        run_aot_scalar_i64(&prog_br2, "bulk_eq_br2_match", &buf3).map_err(|e| e.to_string())?;
    assert_eq!(r_eq.output, RuntimeValue::TypedScalar(TypedScalar::i64(-1)));
    assert_eq!(a_eq, -1);

    if let Some(b) = buf3.get_mut(128 + 27) {
        *b = 0x55;
    }
    let r_mis =
        execute_tier0_interpreter_with_input(&prog_br2, &[], &buf3).map_err(|e| e.to_string())?;
    let a_mis =
        run_aot_scalar_i64(&prog_br2, "bulk_eq_br2_mis", &buf3).map_err(|e| e.to_string())?;
    assert_eq!(
        r_mis.output,
        RuntimeValue::TypedScalar(TypedScalar::i64(27))
    );
    assert_eq!(a_mis, 27);
    Ok(())
}
