//! Regression, adversarial, differential, and concurrency test suite for Discussion #68 Phase 2
//! (`VerifiedProgram` verify-once / execute-many handle in `src/engine.rs`):
//! - AC-1: `verified_program_fail_closed_static_rejection_and_api_invariants`
//! - AC-2: `verified_program_exhaustive_columnar_parity_and_ieee754_edge_cases`
//! - AC-3: `verified_program_structured_io_regions_and_state_isolation`
//! - AC-4: `verified_program_adversarial_runtime_bounds_and_contracts_every_call`
//! - AC-5: `verified_program_concurrent_multithread_reuse_and_zero_verify_tax`
//! - AC-6: `verified_program_deterministic_differential_fuzz_against_uncached_tiers`
//! - AC-7: `verified_program_binary_rl_roundtrip_and_optimizer_interop`

use std::sync::Arc;

use crate::bytecode::{
    ExecPolicy, Opcode, ProofEntry, ProofRuleKind, RulProgram, ScheduleHint, TypeLane, CAP_NONE,
};
use crate::engine::{
    execute_tier0_interpreter, execute_tier0_interpreter_with_input, execute_tier0_with_io,
    execute_tier1_stencil, execute_tier2_fused, execute_tier2_with_zonemap, ArenaZoneMap,
    ExecError, RuntimeValue, Tier0IoEnv, VerifiedProgram,
};
use crate::optimizer::optimize_program;
use crate::transpiler::{assemble_rul, SymbolicGraphBuilder};
use crate::verifier::{verify_module, verify_program};

const fn assert_send_sync<T: Send + Sync>() {}

fn assert_runtime_value_bit_exact(actual: &RuntimeValue, expected: &RuntimeValue, ctx: &str) {
    match (actual, expected) {
        (RuntimeValue::Scalar(a), RuntimeValue::Scalar(b)) => {
            if a.is_nan() && b.is_nan() {
                return;
            }
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{ctx}: scalar bit mismatch: actual={a:?} ({:#018x}) vs expected={b:?} ({:#018x})",
                a.to_bits(),
                b.to_bits(),
            );
        }
        (RuntimeValue::TypedScalar(a), RuntimeValue::TypedScalar(b)) => {
            assert_eq!(a, b, "{ctx}: typed scalar mismatch");
        }
        (RuntimeValue::ColumnF64(a), RuntimeValue::ColumnF64(b)) => {
            assert_eq!(a.len(), b.len(), "{ctx}: vector length mismatch");
            for (idx, (&av, &bv)) in a.iter().zip(b.iter()).enumerate() {
                if av.is_nan() && bv.is_nan() {
                    continue;
                }
                assert_eq!(
                    av.to_bits(),
                    bv.to_bits(),
                    "{ctx}: vector[{idx}] bit mismatch: {av:?} vs {bv:?}"
                );
            }
        }
        (RuntimeValue::ColumnMask(a), RuntimeValue::ColumnMask(b)) => {
            assert_eq!(a, b, "{ctx}: mask mismatch");
        }
        _ => {
            assert_eq!(actual, expected, "{ctx}: RuntimeValue variant mismatch");
        }
    }
}

fn build_predicated_sum_squares(
    n: u32,
    threshold: f64,
    policy: ExecPolicy,
) -> Result<RulProgram, String> {
    let mut b = SymbolicGraphBuilder::new(CAP_NONE);
    let a0 = b.add_arena(n, TypeLane::F64X8, false);
    let sched = ScheduleHint {
        fusion_group: 1,
        policy,
    };
    let _ = b.emit_arena_input("$amount", a0, 1, sched);
    let _ = b.emit_const_f64("$thr", threshold, sched);
    let _ = b.emit_binary_op(
        "$mask",
        Opcode::CmpGt,
        TypeLane::MASKX8,
        "$amount",
        "$thr",
        sched,
    );
    let _ = b.emit_binary_op(
        "$sq",
        Opcode::Mul,
        TypeLane::F64X8,
        "$amount",
        "$amount",
        sched,
    );
    let _ = b.emit_binary_op(
        "$sel",
        Opcode::SelectZero,
        TypeLane::F64X8,
        "$mask",
        "$sq",
        sched,
    );
    let _ = b.emit_unary_op(
        "$out",
        Opcode::ReduceSum,
        TypeLane::F64_SCALAR,
        "$sel",
        sched,
    );
    b.finish("$out").map_err(|e| e.to_string())
}

fn build_multi_arena_fma_multi_reduce(n: u32, policy: ExecPolicy) -> Result<RulProgram, String> {
    let mut b = SymbolicGraphBuilder::new(CAP_NONE);
    let a0 = b.add_arena(n, TypeLane::F64X8, false);
    let a1 = b.add_arena(n, TypeLane::F64X8, false);
    let a2 = b.add_arena(n, TypeLane::F64X8, false);
    let sched = ScheduleHint {
        fusion_group: 1,
        policy,
    };
    let _ = b.emit_arena_input("$x", a0, 1, sched);
    let _ = b.emit_arena_input("$y", a1, 1, sched);
    let _ = b.emit_arena_input("$z", a2, 1, sched);
    // Dead node interleaved before live arithmetic to verify liveness caching parity.
    let _ = b.emit_binary_op(
        "$dead_prod",
        Opcode::Mul,
        TypeLane::F64X8,
        "$x",
        "$z",
        sched,
    );
    let _ = b.emit_fma_op("$fma", TypeLane::F64X8, "$x", "$y", "$z", sched);
    let _ = b.emit_unary_op(
        "$sum",
        Opcode::ReduceSum,
        TypeLane::F64_SCALAR,
        "$fma",
        sched,
    );
    let _ = b.emit_unary_op(
        "$max",
        Opcode::ReduceMax,
        TypeLane::F64_SCALAR,
        "$fma",
        sched,
    );
    let _ = b.emit_unary_op(
        "$min",
        Opcode::ReduceMin,
        TypeLane::F64_SCALAR,
        "$fma",
        sched,
    );
    let _ = b.emit_binary_op(
        "$span",
        Opcode::Sub,
        TypeLane::F64_SCALAR,
        "$max",
        "$min",
        sched,
    );
    let _ = b.emit_binary_op(
        "$out",
        Opcode::Add,
        TypeLane::F64_SCALAR,
        "$sum",
        "$span",
        sched,
    );
    b.finish("$out").map_err(|e| e.to_string())
}

fn build_gather_pipeline(n: u32) -> Result<RulProgram, String> {
    let mut b = SymbolicGraphBuilder::new(CAP_NONE);
    let a0 = b.add_arena(n, TypeLane::F64X8, false);
    let a1 = b.add_arena(n, TypeLane::F64X8, false);
    let p_gather = b.add_proof(ProofEntry {
        rule_kind: ProofRuleKind::GatherIndexInBounds,
        target_arena: u16::try_from(a0).map_err(|e| e.to_string())?,
        bound_lo: 0,
        bound_hi: n,
        witness_node: 1,
    });
    let sched = ScheduleHint::fused_simd(1);
    let _ = b.emit_arena_input("$table", a0, 1, sched);
    let _ = b.emit_arena_input("$idx", a1, 1, sched);
    let _ = b.emit_gather("$gathered", "$table", "$idx", p_gather, sched);
    let _ = b.emit_unary_op(
        "$out",
        Opcode::ReduceSum,
        TypeLane::F64_SCALAR,
        "$gathered",
        sched,
    );
    b.finish("$out").map_err(|e| e.to_string())
}

fn build_filter_compact_pipeline(n: u32, threshold: f64) -> Result<RulProgram, String> {
    let mut b = SymbolicGraphBuilder::new(CAP_NONE);
    let a0 = b.add_arena(n, TypeLane::F64X8, false);
    let sched = ScheduleHint::fused_simd(1);
    let _ = b.emit_arena_input("$x", a0, 1, sched);
    let _ = b.emit_const_f64("$thr", threshold, sched);
    let _ = b.emit_binary_op("$m", Opcode::CmpGt, TypeLane::MASKX8, "$x", "$thr", sched);
    let _ = b.emit_binary_op(
        "$fc",
        Opcode::FilterCompact,
        TypeLane::F64X8,
        "$m",
        "$x",
        sched,
    );
    let _ = b.emit_unary_op(
        "$out",
        Opcode::ReduceSum,
        TypeLane::F64_SCALAR,
        "$fc",
        sched,
    );
    b.finish("$out").map_err(|e| e.to_string())
}

// ============================================================================
// AC-1: Fail-Closed Static Rejection & Handle API Invariants
// ============================================================================

#[test]
fn verified_program_fail_closed_static_rejection_and_api_invariants() -> Result<(), String> {
    // VerifiedProgram must be Send + Sync for lock-free sharing via Arc<VerifiedProgram>.
    assert_send_sync::<VerifiedProgram>();

    // 1. Corrupted output_node out of bounds -> exact same VerifyDiagnostic as verify_program.
    let mut bad_output = build_predicated_sum_squares(32, 5.0, ExecPolicy::SimdStream)?;
    bad_output.output_node = 999;
    let ref_err = verify_program(&bad_output).err();
    let vp_err = VerifiedProgram::verify(bad_output).err();
    assert!(ref_err.is_some());
    assert_eq!(vp_err, ref_err);

    // 2. Non-dominating SSA operand (self-reference / cycle) -> rejected identically.
    let mut bad_ssa = build_predicated_sum_squares(32, 5.0, ExecPolicy::SimdStream)?;
    if let Some(node) = bad_ssa.nodes.get_mut(2) {
        node.in_a = 2;
    }
    let ref_err = verify_program(&bad_ssa).err();
    let vp_err = VerifiedProgram::verify(bad_ssa).err();
    assert!(ref_err.is_some());
    assert_eq!(vp_err, ref_err);

    // 3. Capability escalation (SysWrite under CAP_NONE) -> rejected identically.
    let bad_cap_rul = "\
cap NONE
proof 1 rule=region_decl target=0 lo=8 hi=8 witness=u8:plain
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $w = SysWrite i64x1 a=$one b=0 c=$z d=$one
output $w
";
    let bad_cap = assemble_rul(bad_cap_rul).map_err(|e| e.to_string())?;
    let ref_err = verify_program(&bad_cap).err();
    let vp_err = VerifiedProgram::verify(bad_cap).err();
    assert!(ref_err.is_some());
    assert_eq!(vp_err, ref_err);

    // 4. Unresolved stdlib module passes `verify_module` but MUST fail closed in `VerifiedProgram::verify`.
    let unresolved_mod =
        assemble_rul(include_str!("../stdlib/string.rul")).map_err(|e| e.to_string())?;
    assert!(
        verify_module(&unresolved_mod).is_ok(),
        "stdlib/string.rul must be a valid library module before linking"
    );
    let ref_err = verify_program(&unresolved_mod).err();
    let vp_err = VerifiedProgram::verify(unresolved_mod).err();
    assert!(ref_err.is_some());
    assert_eq!(vp_err, ref_err);

    // 5. Missing Gather proof -> rejected identically.
    let mut bad_gather = build_gather_pipeline(16)?;
    bad_gather.proofs.clear();
    let ref_err = verify_program(&bad_gather).err();
    let vp_err = VerifiedProgram::verify(bad_gather).err();
    assert!(ref_err.is_some());
    assert_eq!(vp_err, ref_err);

    // 6. Accessors, Clone, and into_program ownership round-trip preserve exact .rl bytes.
    let good = build_predicated_sum_squares(64, 10.0, ExecPolicy::SimdStream)?;
    let expected_bytes = good.to_rl_bytes();
    let expected_summary = verify_program(&good).map_err(|e| e.to_string())?;
    let verified = VerifiedProgram::verify(good).map_err(|e| e.to_string())?;
    assert!(verified.has_l1_tile_plan());
    assert_eq!(verified.summary(), &expected_summary);
    assert_eq!(verified.program().to_rl_bytes(), expected_bytes);
    let _ = verified.verify_ns();

    let cloned = verified.clone();
    assert_eq!(cloned.summary(), verified.summary());
    let reclaimed = verified.into_program();
    assert_eq!(reclaimed.to_rl_bytes(), expected_bytes);
    Ok(())
}

// ============================================================================
// AC-2: Exhaustive Columnar Parity, Tile Boundaries, MultiCore & IEEE-754 Edge Cases
// ============================================================================

#[test]
fn verified_program_exhaustive_columnar_parity_and_ieee754_edge_cases() -> Result<(), String> {
    // 1. Non-tile-aligned lengths across L1_TILE_LEN = 1024 boundaries (SIMD & MultiCore).
    for &n in &[1u32, 7, 8, 9, 1023, 1024, 1025, 2500] {
        for policy in [ExecPolicy::SimdStream, ExecPolicy::MultiCore] {
            let prog = build_predicated_sum_squares(n, 50.0, policy)?;
            let vp = VerifiedProgram::verify(prog.clone()).map_err(|e| e.to_string())?;
            assert!(vp.has_l1_tile_plan());

            // Three distinct data regimes exercising zone-map all-skip, all-pass, and mixed tiles.
            let all_low: Vec<f64> = (0..n).map(|i| -10.0 - f64::from(i % 7)).collect();
            let all_high: Vec<f64> = (0..n).map(|i| 100.0 + f64::from(i % 13)).collect();
            let mixed: Vec<f64> = (0..n)
                .map(|i| {
                    if i < 1024 {
                        5.0
                    } else if i < 2048 {
                        90.0 + f64::from(i % 11)
                    } else {
                        f64::from(i % 100)
                    }
                })
                .collect();

            for (label, col) in [
                ("all_low", &all_low),
                ("all_high", &all_high),
                ("mixed", &mixed),
            ] {
                let zm = ArenaZoneMap::build(col);
                let ref_t0 = execute_tier0_interpreter(&prog, &[col]).map_err(|e| e.to_string())?;
                let ref_t1 = execute_tier1_stencil(&prog, &[col]).map_err(|e| e.to_string())?;
                let ref_t2 = execute_tier2_fused(&prog, &[col]).map_err(|e| e.to_string())?;
                let ref_t2_zm = execute_tier2_with_zonemap(&prog, &[col], Some(&zm))
                    .map_err(|e| e.to_string())?;

                let vp_t0 = vp.execute_tier0(&[col]).map_err(|e| e.to_string())?;
                let vp_t1 = vp.execute_tier1(&[col]).map_err(|e| e.to_string())?;
                let vp_t2 = vp.execute_tier2(&[col]).map_err(|e| e.to_string())?;
                let vp_t2_zm = vp
                    .execute_tier2_with_zonemap(&[col], Some(&zm))
                    .map_err(|e| e.to_string())?;

                let ctx = format!("n={n} policy={policy:?} regime={label}");
                assert_runtime_value_bit_exact(&vp_t0.output, &ref_t0.output, &format!("{ctx} t0"));
                assert_runtime_value_bit_exact(&vp_t1.output, &ref_t1.output, &format!("{ctx} t1"));
                assert_runtime_value_bit_exact(&vp_t2.output, &ref_t2.output, &format!("{ctx} t2"));
                assert_runtime_value_bit_exact(
                    &vp_t2_zm.output,
                    &ref_t2_zm.output,
                    &format!("{ctx} t2_zm"),
                );

                for rep in [&vp_t0, &vp_t1, &vp_t2, &vp_t2_zm] {
                    assert_eq!(rep.telemetry.verify_ns, 0, "{ctx}: verify_ns must be 0");
                    assert_eq!(rep.telemetry.elements_processed, n as usize);
                }
                assert_eq!(vp_t2.telemetry.intermediate_bytes_allocated, 0);
                assert_eq!(vp_t2_zm.telemetry.intermediate_bytes_allocated, 0);
            }
        }
    }

    // 2. Multi-arena FMA + dead-node + multi-reduction post-reduce scalar DAG.
    for policy in [ExecPolicy::SimdStream, ExecPolicy::MultiCore] {
        let n = 1_537u32;
        let prog = build_multi_arena_fma_multi_reduce(n, policy)?;
        let vp = VerifiedProgram::verify(prog.clone()).map_err(|e| e.to_string())?;
        assert!(vp.has_l1_tile_plan());

        let x: Vec<f64> = (0..n).map(|i| f64::from(i % 29) * 0.5 - 7.0).collect();
        let y: Vec<f64> = (0..n).map(|i| f64::from(i % 19) * 0.25 + 1.0).collect();
        let z: Vec<f64> = (0..n).map(|i| f64::from(i % 37) - 18.0).collect();
        let inputs: [&[f64]; 3] = [&x, &y, &z];

        let ref_t0 = execute_tier0_interpreter(&prog, &inputs).map_err(|e| e.to_string())?;
        let ref_t1 = execute_tier1_stencil(&prog, &inputs).map_err(|e| e.to_string())?;
        let ref_t2 = execute_tier2_fused(&prog, &inputs).map_err(|e| e.to_string())?;

        let vp_t0 = vp.execute_tier0(&inputs).map_err(|e| e.to_string())?;
        let vp_t1 = vp.execute_tier1(&inputs).map_err(|e| e.to_string())?;
        let vp_t2 = vp.execute_tier2(&inputs).map_err(|e| e.to_string())?;

        assert_runtime_value_bit_exact(&vp_t0.output, &ref_t0.output, "fma t0");
        assert_runtime_value_bit_exact(&vp_t1.output, &ref_t1.output, "fma t1");
        assert_runtime_value_bit_exact(&vp_t2.output, &ref_t2.output, "fma t2");
        assert_eq!(vp_t2.telemetry.verify_ns, 0);
        assert_eq!(vp_t2.telemetry.intermediate_bytes_allocated, 0);
    }

    // 3. IEEE-754 adversarial values: +0.0, -0.0, NaN, +/-Infinity, subnormals, large values.
    let ieee_vals = [
        0.0f64,
        -0.0,
        f64::MIN_POSITIVE / 2.0,
        -f64::MIN_POSITIVE / 2.0,
        1.0,
        -1.0,
        50.0,
        50.000_000_1,
        1e150,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        42.5,
        -42.5,
        99.9,
        123.456,
    ];
    let n_ieee = u32::try_from(ieee_vals.len()).map_err(|e| e.to_string())?;
    let prog_ieee = build_predicated_sum_squares(n_ieee, 50.0, ExecPolicy::SimdStream)?;
    let vp_ieee = VerifiedProgram::verify(prog_ieee.clone()).map_err(|e| e.to_string())?;
    let zm_ieee = ArenaZoneMap::build(&ieee_vals);
    for (tag, zm) in [("no_zm", None), ("with_zm", Some(&zm_ieee))] {
        let ref_t0 =
            execute_tier0_interpreter(&prog_ieee, &[&ieee_vals]).map_err(|e| e.to_string())?;
        let ref_t1 = execute_tier1_stencil(&prog_ieee, &[&ieee_vals]).map_err(|e| e.to_string())?;
        let ref_t2 =
            execute_tier2_with_zonemap(&prog_ieee, &[&ieee_vals], zm).map_err(|e| e.to_string())?;

        let vp_t0 = vp_ieee
            .execute_tier0(&[&ieee_vals])
            .map_err(|e| e.to_string())?;
        let vp_t1 = vp_ieee
            .execute_tier1(&[&ieee_vals])
            .map_err(|e| e.to_string())?;
        let vp_t2 = vp_ieee
            .execute_tier2_with_zonemap(&[&ieee_vals], zm)
            .map_err(|e| e.to_string())?;

        assert_runtime_value_bit_exact(&vp_t0.output, &ref_t0.output, &format!("ieee {tag} t0"));
        assert_runtime_value_bit_exact(&vp_t1.output, &ref_t1.output, &format!("ieee {tag} t1"));
        assert_runtime_value_bit_exact(&vp_t2.output, &ref_t2.output, &format!("ieee {tag} t2"));
        assert_eq!(vp_t2.telemetry.verify_ns, 0);
    }

    // 4. FilterCompact & Gather Tier-1 fallback pipelines (`has_l1_tile_plan() == false`).
    let fc_prog = build_filter_compact_pipeline(64, 15.0)?;
    let fc_vp = VerifiedProgram::verify(fc_prog.clone()).map_err(|e| e.to_string())?;
    assert!(!fc_vp.has_l1_tile_plan());
    let fc_data: Vec<f64> = (0..64u32).map(f64::from).collect();
    let fc_ref = execute_tier2_fused(&fc_prog, &[&fc_data]).map_err(|e| e.to_string())?;
    let fc_act = fc_vp
        .execute_tier2(&[&fc_data])
        .map_err(|e| e.to_string())?;
    assert_runtime_value_bit_exact(&fc_act.output, &fc_ref.output, "filter_compact t2");
    assert_eq!(fc_act.telemetry.verify_ns, 0);

    let g_prog = build_gather_pipeline(32)?;
    let g_vp = VerifiedProgram::verify(g_prog.clone()).map_err(|e| e.to_string())?;
    assert!(!g_vp.has_l1_tile_plan());
    let table: Vec<f64> = (0..32u32).map(|i| f64::from(i) * 3.5).collect();
    let indices: Vec<f64> = (0..32u32).map(|i| f64::from((i * 7) % 32)).collect();
    let g_ref = execute_tier2_fused(&g_prog, &[&table, &indices]).map_err(|e| e.to_string())?;
    let g_act = g_vp
        .execute_tier2(&[&table, &indices])
        .map_err(|e| e.to_string())?;
    assert_runtime_value_bit_exact(&g_act.output, &g_ref.output, "gather t2");
    assert_eq!(g_act.telemetry.verify_ns, 0);
    Ok(())
}

// ============================================================================
// AC-3: Structured Control-Flow, Input/Output Regions, Tier0IoEnv & State Isolation
// ============================================================================

#[test]
fn verified_program_structured_io_regions_and_state_isolation() -> Result<(), String> {
    // 1. Structured local + RegionRole::Input -> RegionRole::Output repeated with distinct payloads.
    let region_rul = "\
cap NONE
proof 1 rule=region_decl target=0 lo=0 hi=16 witness=u8:input
proof 2 rule=region_decl target=1 lo=0 hi=16 witness=u8:output
proof 3 rule=loop_bound target=0 lo=0 hi=16 witness=0
node $n = RegionLen i64x1 a=0 b=0
node $out_reg = RegionNew u8x1 a=1 b=$n
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $set_i = LocalSet i64x1 a=0 b=$z
node $blk = Block i64x1 a=0 b=0
node $lp = Loop i64x1 proof=3 a=0 b=0
node $i = LocalGet i64x1 a=0 b=0
node $lt = CmpLt maskx1 a=$i b=$n
node $done = MaskNot maskx1 a=$lt b=0
node $brk = BrIf i64x1 a=$done b=1
node $b = RegionLoad u8x1 a=0 b=$i
node $bi = Cast i64x1 a=$b b=0
node $bi1 = Add i64x1 a=$bi b=$one
node $b1 = Cast u8x1 a=$bi1 b=0
node $st = RegionStore u8x1 a=1 b=$i c=$b1
node $ni = Add i64x1 a=$i b=$one
node $si2 = LocalSet i64x1 a=0 b=$ni
node $cont = Br i64x1 a=0 b=0
node $end_lp = End i64x1 a=0 b=0
node $end_blk = End i64x1 a=0 b=0
output $n
";
    let reg_prog = assemble_rul(region_rul).map_err(|e| e.to_string())?;
    let reg_vp = VerifiedProgram::verify(reg_prog.clone()).map_err(|e| e.to_string())?;
    assert!(!reg_vp.has_l1_tile_plan());

    // Execute across multiple distinct payload sizes to prove zero cross-call region state leakage.
    for payload in [
        &b""[..],
        &b"A"[..],
        &b"hello-rul"[..],
        &b"0123456789abcdef"[..],
    ] {
        let expected = execute_tier0_interpreter_with_input(&reg_prog, &[], payload)
            .map_err(|e| e.to_string())?;
        let actual = reg_vp
            .execute_tier0_with_input(&[], payload)
            .map_err(|e| e.to_string())?;
        assert_runtime_value_bit_exact(&actual.output, &expected.output, "region io scalar");
        assert_eq!(actual.output_bytes, expected.output_bytes);
        assert_eq!(actual.telemetry.verify_ns, 0);

        let io_env = Tier0IoEnv {
            args: &[],
            stdin: payload,
            cwd: None,
        };
        let io_expected =
            execute_tier0_with_io(&reg_prog, &[], &io_env).map_err(|e| e.to_string())?;
        let io_actual = reg_vp
            .execute_tier0_with_io(&[], &io_env)
            .map_err(|e| e.to_string())?;
        assert_eq!(io_actual.exit_code, 0);
        assert_eq!(io_actual.stdout, io_expected.stdout);
        assert_eq!(io_actual.stderr, io_expected.stderr);
        let (Some(act_rep), Some(exp_rep)) = (&io_actual.report, &io_expected.report) else {
            return Err("expected normal-return Tier0IoReport::report to be Some".to_owned());
        };
        assert_runtime_value_bit_exact(&act_rep.output, &exp_rep.output, "region io_env scalar");
        assert_eq!(act_rep.output_bytes, exp_rep.output_bytes);
        assert_eq!(act_rep.telemetry.verify_ns, 0);
    }

    // Input exceeding max_len=16 must still fail closed on every call.
    let oversized = [b'x'; 17];
    assert!(matches!(
        reg_vp.execute_tier0_with_input(&[], &oversized),
        Err(ExecError::RegionAllocationFailed { .. })
    ));

    // Subsequent valid call after failed oversized call must still succeed cleanly.
    let after_err = reg_vp
        .execute_tier0_with_input(&[], b"abc")
        .map_err(|e| e.to_string())?;
    assert_eq!(after_err.output_bytes.as_deref(), Some(&b"bcd"[..]));

    // Structured programs must fail closed on Tier 1 and Tier 2.
    assert!(matches!(
        reg_vp.execute_tier1(&[]),
        Err(ExecError::UnsupportedInColumnarTier)
    ));
    assert!(matches!(
        reg_vp.execute_tier2(&[]),
        Err(ExecError::UnsupportedInColumnarTier)
    ));
    assert!(matches!(
        reg_vp.execute_tier2_with_zonemap(&[], None),
        Err(ExecError::UnsupportedInColumnarTier)
    ));

    // 2. CAP_STDIO program via execute_tier0_with_io (SysArgv + SysWrite + SysExit).
    let io_rul = "\
cap STDIO
proof 1 rule=region_decl target=0 lo=16 hi=16 witness=u8:plain
proof 2 rule=func_sig target=0 lo=0 hi=0 witness=i64
proof 3 rule=func_region_effect func=0 slot=0 pre=owned post=owned
node $f0 = Func i64x1 a=0 b=0
node $z = ConstI64 i64x1 const_i64=0
node $one = ConstI64 i64x1 const_i64=1
node $max = ConstI64 i64x1 const_i64=16
node $n = SysArgv i64x1 a=$z b=0 c=$z d=$max
node $w = SysWrite i64x1 a=$one b=0 c=$z d=$n
node $code = ConstI64 i64x1 const_i64=7
node $ex = SysExit i64x1 a=$code b=0
node $e0 = End i64x1 a=0 b=0
output $f0
";
    let io_prog = assemble_rul(io_rul).map_err(|e| e.to_string())?;
    let io_vp = VerifiedProgram::verify(io_prog.clone()).map_err(|e| e.to_string())?;
    for arg in [&b"alpha"[..], &b"beta-42"[..], &b"gamma"[..]] {
        let args = [arg.to_vec()];
        let env = Tier0IoEnv {
            args: &args,
            stdin: &[],
            cwd: None,
        };
        let expected = execute_tier0_with_io(&io_prog, &[], &env).map_err(|e| e.to_string())?;
        let actual = io_vp
            .execute_tier0_with_io(&[], &env)
            .map_err(|e| e.to_string())?;
        assert_eq!(actual.exit_code, expected.exit_code);
        assert_eq!(actual.stdout, arg);
        assert_eq!(actual.stdout, expected.stdout);
        assert_eq!(actual.stderr, expected.stderr);
        assert!(actual.report.is_none());
    }
    Ok(())
}

// ============================================================================
// AC-4: Adversarial Runtime Bounds & Fail-Closed Contracts on Every Call
// ============================================================================

#[test]
fn verified_program_adversarial_runtime_bounds_and_contracts_every_call() -> Result<(), String> {
    let n = 32u32;
    let prog = build_predicated_sum_squares(n, 10.0, ExecPolicy::SimdStream)?;
    let vp = VerifiedProgram::verify(prog.clone()).map_err(|e| e.to_string())?;

    let valid = vec![20.0f64; n as usize];
    let short = vec![20.0f64; 10];
    let long = vec![20.0f64; (n as usize) + 5];
    let io_env = Tier0IoEnv::default();

    // Missing arena rejected across all execution tiers.
    assert!(matches!(
        vp.execute_tier0(&[]),
        Err(ExecError::MissingArenaInput(0))
    ));
    assert!(matches!(
        vp.execute_tier0_with_input(&[], &[]),
        Err(ExecError::MissingArenaInput(0))
    ));
    assert!(matches!(
        vp.execute_tier0_with_io(&[], &io_env),
        Err(ExecError::MissingArenaInput(0))
    ));
    assert!(matches!(
        vp.execute_tier1(&[]),
        Err(ExecError::MissingArenaInput(0))
    ));
    assert!(matches!(
        vp.execute_tier2(&[]),
        Err(ExecError::MissingArenaInput(0))
    ));
    assert!(matches!(
        vp.execute_tier2_with_zonemap(&[], None),
        Err(ExecError::MissingArenaInput(0))
    ));

    // Both short and long slices rejected across all tiers.
    for bad_slice in [&short[..], &long[..]] {
        assert!(matches!(
            vp.execute_tier0(&[bad_slice]),
            Err(ExecError::ArenaLengthMismatch { .. })
        ));
        assert!(matches!(
            vp.execute_tier1(&[bad_slice]),
            Err(ExecError::ArenaLengthMismatch { .. })
        ));
        assert!(matches!(
            vp.execute_tier2(&[bad_slice]),
            Err(ExecError::ArenaLengthMismatch { .. })
        ));
    }

    // Valid -> invalid -> valid sequence must keep the handle pristine.
    let r1 = vp.execute_tier2(&[&valid]).map_err(|e| e.to_string())?;
    assert!(vp.execute_tier2(&[&short]).is_err());
    let r2 = vp.execute_tier2(&[&valid]).map_err(|e| e.to_string())?;
    assert_runtime_value_bit_exact(&r1.output, &r2.output, "valid-invalid-valid");

    // Gather out-of-bounds runtime checks (negative, >= bound_hi, NaN) must still fire.
    let g_prog = build_gather_pipeline(8)?;
    let g_vp = VerifiedProgram::verify(g_prog).map_err(|e| e.to_string())?;
    let table = [1.0f64; 8];
    for bad_idx_val in [-1.0f64, 8.0, 999.0, f64::NAN] {
        let mut idx = [0.0f64; 8];
        if let Some(slot) = idx.get_mut(3) {
            *slot = bad_idx_val;
        }
        assert!(matches!(
            g_vp.execute_tier0(&[&table, &idx]),
            Err(ExecError::GatherIndexOutOfBounds { .. })
        ));
        assert!(matches!(
            g_vp.execute_tier1(&[&table, &idx]),
            Err(ExecError::GatherIndexOutOfBounds { .. })
        ));
        assert!(matches!(
            g_vp.execute_tier2(&[&table, &idx]),
            Err(ExecError::GatherIndexOutOfBounds { .. })
        ));
    }

    // AssertContract runtime trap on NaN/Inf must still fire identically.
    let mut b = SymbolicGraphBuilder::new(CAP_NONE);
    let a0 = b.add_arena(8, TypeLane::F64X8, false);
    let sched = ScheduleHint::fused_simd(1);
    let _ = b.emit_arena_input("$x", a0, 1, sched);
    let _ = b.emit_unary_op("$sum", Opcode::ReduceSum, TypeLane::F64_SCALAR, "$x", sched);
    let _ = b.emit_unary_op(
        "$checked",
        Opcode::AssertContract,
        TypeLane::F64_SCALAR,
        "$sum",
        sched,
    );
    let c_prog = b.finish("$checked").map_err(|e| e.to_string())?;
    let c_vp = VerifiedProgram::verify(c_prog.clone()).map_err(|e| e.to_string())?;
    let ok_vals = [1.0f64; 8];
    let nan_vals = [1.0, 2.0, f64::NAN, 4.0, 5.0, 6.0, 7.0, 8.0];
    let ok_ref = execute_tier0_interpreter(&c_prog, &[&ok_vals]).map_err(|e| e.to_string())?;
    let ok_act = c_vp.execute_tier0(&[&ok_vals]).map_err(|e| e.to_string())?;
    assert_runtime_value_bit_exact(&ok_act.output, &ok_ref.output, "assert_contract ok");
    assert!(matches!(
        c_vp.execute_tier0(&[&nan_vals]),
        Err(ExecError::ContractAssertionFailed { .. })
    ));
    assert!(matches!(
        c_vp.execute_tier1(&[&nan_vals]),
        Err(ExecError::ContractAssertionFailed { .. })
    ));
    Ok(())
}

// ============================================================================
// AC-5: Multi-Threaded Shared Reuse & Zero Re-Verification Tax
// ============================================================================

#[test]
fn verified_program_concurrent_multithread_reuse_and_zero_verify_tax() -> Result<(), String> {
    let n = 2_048u32;
    let prog = build_predicated_sum_squares(n, 50.0, ExecPolicy::SimdStream)?;
    let shared = Arc::new(VerifiedProgram::verify(prog.clone()).map_err(|e| e.to_string())?);
    let expected_summary = shared.summary().clone();
    let initial_verify_ns = shared.verify_ns();

    std::thread::scope(|s| -> Result<(), String> {
        let mut handles = Vec::with_capacity(4);
        for tid in 0u32..4 {
            let vp = Arc::clone(&shared);
            let prog_ref = &prog;
            handles.push(s.spawn(move || -> Result<(), String> {
                for iter in 0u32..16 {
                    let base = f64::from((tid * 17 + iter * 5) % 100);
                    let data: Vec<f64> = (0..n)
                        .map(|i| base + f64::from((i + tid) % 40) - 10.0)
                        .collect();
                    let zm = ArenaZoneMap::build(&data);
                    let expected = execute_tier2_with_zonemap(prog_ref, &[&data], Some(&zm))
                        .map_err(|e| e.to_string())?;
                    let actual = vp
                        .execute_tier2_with_zonemap(&[&data], Some(&zm))
                        .map_err(|e| e.to_string())?;
                    assert_runtime_value_bit_exact(
                        &actual.output,
                        &expected.output,
                        &format!("tid={tid} iter={iter}"),
                    );
                    assert_eq!(actual.telemetry.verify_ns, 0);
                    assert_eq!(actual.telemetry.intermediate_bytes_allocated, 0);
                }
                Ok(())
            }));
        }
        for h in handles {
            match h.join() {
                Ok(res) => res?,
                Err(_) => return Err("worker thread panicked".to_owned()),
            }
        }
        Ok(())
    })?;

    // 500 hot-loop executions accumulate zero verification time and preserve handle metadata.
    let small_n = 64u32;
    let small_prog = build_predicated_sum_squares(small_n, 25.0, ExecPolicy::SimdStream)?;
    let small_vp = VerifiedProgram::verify(small_prog).map_err(|e| e.to_string())?;
    let small_data: Vec<f64> = (0..small_n).map(f64::from).collect();
    let mut sum_verify_ns = 0u64;
    for _ in 0..500 {
        let rep = small_vp
            .execute_tier2(&[&small_data])
            .map_err(|e| e.to_string())?;
        sum_verify_ns = sum_verify_ns.saturating_add(rep.telemetry.verify_ns);
    }
    assert_eq!(sum_verify_ns, 0);
    assert_eq!(shared.summary(), &expected_summary);
    assert_eq!(shared.verify_ns(), initial_verify_ns);
    Ok(())
}

// ============================================================================
// AC-6: Deterministic Differential Fuzzing Against Uncached Tiers
// ============================================================================

struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            return 0;
        }
        usize::try_from(self.next_u64() % (bound as u64)).unwrap_or(0)
    }
}

#[test]
fn verified_program_deterministic_differential_fuzz_against_uncached_tiers() -> Result<(), String> {
    let mut rng = XorShift64(0x5EED_6802_1300_CAFE);
    let lengths = [8u32, 16, 63, 64, 1025];
    let bin_ops = [Opcode::Add, Opcode::Sub, Opcode::Mul];
    let cmp_ops = [Opcode::CmpGt, Opcode::CmpLt];
    let red_ops = [Opcode::ReduceSum, Opcode::ReduceMax, Opcode::ReduceMin];

    for case in 0..120usize {
        let n = *lengths.get(rng.next_usize(lengths.len())).unwrap_or(&64);
        let two_arenas = (rng.next_u64() & 1) == 1;
        let use_multicore = (rng.next_u64() & 2) == 2;
        let use_filter_compact = (rng.next_u64() & 7) == 0;
        let policy = if use_multicore {
            ExecPolicy::MultiCore
        } else {
            ExecPolicy::SimdStream
        };
        let sched = ScheduleHint {
            fusion_group: 1,
            policy,
        };

        let mut b = SymbolicGraphBuilder::new(CAP_NONE);
        let a0 = b.add_arena(n, TypeLane::F64X8, false);
        let _ = b.emit_arena_input("$a0", a0, 1, sched);
        let mut vec_syms = vec!["$a0".to_owned()];
        if two_arenas {
            let a1 = b.add_arena(n, TypeLane::F64X8, false);
            let _ = b.emit_arena_input("$a1", a1, 1, sched);
            vec_syms.push("$a1".to_owned());
        }

        let thr = f64::from(i32::try_from(rng.next_usize(40)).unwrap_or(10) - 10);
        let _ = b.emit_const_f64("$thr", thr, sched);

        let depth = 1 + rng.next_usize(4);
        for step in 0..depth {
            let lhs = vec_syms
                .get(rng.next_usize(vec_syms.len()))
                .cloned()
                .unwrap_or_else(|| "$a0".to_owned());
            let rhs = vec_syms
                .get(rng.next_usize(vec_syms.len()))
                .cloned()
                .unwrap_or_else(|| "$a0".to_owned());
            let op = *bin_ops
                .get(rng.next_usize(bin_ops.len()))
                .unwrap_or(&Opcode::Add);
            let sym = format!("$v{step}");
            let _ = b.emit_binary_op(&sym, op, TypeLane::F64X8, &lhs, &rhs, sched);
            vec_syms.push(sym);
        }

        let cmp_op = *cmp_ops
            .get(rng.next_usize(cmp_ops.len()))
            .unwrap_or(&Opcode::CmpGt);
        let pred_src = vec_syms
            .first()
            .cloned()
            .unwrap_or_else(|| "$a0".to_owned());
        let val_src = vec_syms.last().cloned().unwrap_or_else(|| "$a0".to_owned());
        let _ = b.emit_binary_op("$mask", cmp_op, TypeLane::MASKX8, &pred_src, "$thr", sched);
        let masked_sym = if use_filter_compact {
            let _ = b.emit_binary_op(
                "$filtered",
                Opcode::FilterCompact,
                TypeLane::F64X8,
                "$mask",
                &val_src,
                sched,
            );
            "$filtered"
        } else {
            let _ = b.emit_binary_op(
                "$filtered",
                Opcode::SelectZero,
                TypeLane::F64X8,
                "$mask",
                &val_src,
                sched,
            );
            "$filtered"
        };
        let red_op = *red_ops
            .get(rng.next_usize(red_ops.len()))
            .unwrap_or(&Opcode::ReduceSum);
        let _ = b.emit_unary_op("$out", red_op, TypeLane::F64_SCALAR, masked_sym, sched);
        let prog = b.finish("$out").map_err(|e| e.to_string())?;

        let vp = VerifiedProgram::verify(prog.clone()).map_err(|e| e.to_string())?;
        assert_eq!(vp.has_l1_tile_plan(), !use_filter_compact);

        let col0: Vec<f64> = (0..n)
            .map(|_| f64::from(i32::try_from(rng.next_usize(60)).unwrap_or(0) - 20) * 0.5)
            .collect();
        let col1: Vec<f64> = (0..n)
            .map(|_| f64::from(i32::try_from(rng.next_usize(30)).unwrap_or(0) - 10) * 0.25)
            .collect();
        let inputs: Vec<&[f64]> = if two_arenas {
            vec![&col0, &col1]
        } else {
            vec![&col0]
        };
        let zm = ArenaZoneMap::build(&col0);

        let ref_t0 = execute_tier0_interpreter(&prog, &inputs).map_err(|e| e.to_string())?;
        let ref_t1 = execute_tier1_stencil(&prog, &inputs).map_err(|e| e.to_string())?;
        let ref_t2 =
            execute_tier2_with_zonemap(&prog, &inputs, Some(&zm)).map_err(|e| e.to_string())?;

        let vp_t0 = vp.execute_tier0(&inputs).map_err(|e| e.to_string())?;
        let vp_t1 = vp.execute_tier1(&inputs).map_err(|e| e.to_string())?;
        let vp_t2 = vp
            .execute_tier2_with_zonemap(&inputs, Some(&zm))
            .map_err(|e| e.to_string())?;

        let ctx = format!("fuzz case={case} n={n} fc={use_filter_compact} mc={use_multicore}");
        assert_runtime_value_bit_exact(&vp_t0.output, &ref_t0.output, &format!("{ctx} t0"));
        assert_runtime_value_bit_exact(&vp_t1.output, &ref_t1.output, &format!("{ctx} t1"));
        assert_runtime_value_bit_exact(&vp_t2.output, &ref_t2.output, &format!("{ctx} t2"));
        assert_eq!(vp_t0.telemetry.verify_ns, 0);
        assert_eq!(vp_t1.telemetry.verify_ns, 0);
        assert_eq!(vp_t2.telemetry.verify_ns, 0);
    }
    Ok(())
}

// ============================================================================
// AC-7: Binary `.rl` Round-Trip & v1.3 SSA Peephole Optimizer Interop
// ============================================================================

#[test]
fn verified_program_binary_rl_roundtrip_and_optimizer_interop() -> Result<(), String> {
    let rul_src = "\
cap NONE
arena 0 len=128 lane=f64x8 mut=false align=64 ver=1
node $a0 = ArenaInput f64x8 fg=1 pol=simd proof=0 tok=read(0,1) a=0 b=0
node $c1 = ConstF64 f64x1 fg=1 pol=simd proof=0 tok=pure const=25.0
node $c2 = ConstF64 f64x1 fg=1 pol=simd proof=0 tok=pure const=25.0
node $dead = Mul f64x8 fg=1 pol=simd proof=0 tok=pure a=$a0 b=$c2
node $mask = CmpGt maskx8 fg=1 pol=simd proof=0 tok=pure a=$a0 b=$c1
node $sq = Mul f64x8 fg=1 pol=simd proof=0 tok=pure a=$a0 b=$a0
node $sel = SelectZero f64x8 fg=1 pol=simd proof=0 tok=pure a=$mask b=$sq
node $out = ReduceSum f64x1 fg=1 pol=simd proof=0 tok=pure a=$sel b=0
output $out
";
    let orig = assemble_rul(rul_src).map_err(|e| e.to_string())?;
    let (opt_prog, _opt_report) = optimize_program(&orig).map_err(|e| e.to_string())?;
    assert!(
        opt_prog.nodes.len() < orig.nodes.len(),
        "optimizer should eliminate dead node and pool duplicate ConstF64"
    );

    let bytes = opt_prog.to_rl_bytes();
    let decoded = RulProgram::from_rl_bytes(&bytes).map_err(|e| e.to_string())?;
    let verified = VerifiedProgram::verify(decoded).map_err(|e| e.to_string())?;
    assert!(verified.has_l1_tile_plan());

    let data: Vec<f64> = (0..128u32).map(|i| f64::from(i) * 0.5).collect();
    let ref_orig = execute_tier2_fused(&orig, &[&data]).map_err(|e| e.to_string())?;
    let act_t0 = verified
        .execute_tier0(&[&data])
        .map_err(|e| e.to_string())?;
    let act_t2 = verified
        .execute_tier2(&[&data])
        .map_err(|e| e.to_string())?;

    assert_runtime_value_bit_exact(&act_t0.output, &ref_orig.output, "opt+rl roundtrip t0");
    assert_runtime_value_bit_exact(&act_t2.output, &ref_orig.output, "opt+rl roundtrip t2");
    assert_eq!(act_t0.telemetry.verify_ns, 0);
    assert_eq!(act_t2.telemetry.verify_ns, 0);
    assert_eq!(act_t2.telemetry.intermediate_bytes_allocated, 0);
    Ok(())
}
