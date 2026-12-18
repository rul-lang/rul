//! Regression, soundness, differential, and concurrency test suite for Discussion #68 Phase 4
//! (Multi-column `ArenaZoneMap` pruning in `src/engine.rs`):
//! - AC-1: `zonemap_multicolumn_arena_gt_zero_and_all_cmp_opcodes_parity`
//! - AC-2: `zonemap_mask_and_mask_or_nested_and_partial_zonemaps`
//! - AC-3: `zonemap_multi_reduction_sum_max_min_and_post_reduce_dag`
//! - AC-4: `zonemap_ieee754_nan_inf_signed_zero_and_arena_mutate_soundness`
//! - AC-5: `zonemap_arena_slice_unaligned_and_malformed_zonemap_fail_safe`
//! - AC-6: `zonemap_verified_program_multicore_and_concurrent_reuse`
//! - AC-7: `zonemap_deterministic_differential_fuzz_multicolumn_predicates`
//! - AC-8: `zonemap_signed_zero_corrupted_bounds_hybrid_masks_and_count_star`

use std::sync::Arc;

use crate::bytecode::{
    ExecPolicy, Opcode, ProofEntry, ProofRuleKind, RulProgram, ScheduleHint, TypeLane, CAP_NONE,
};
use crate::engine::{
    execute_tier0_interpreter, execute_tier1_stencil, execute_tier2_fused,
    execute_tier2_with_zonemap, execute_tier2_with_zonemaps, ArenaZoneMap, RuntimeValue,
    VerifiedProgram, L1_TILE_LEN,
};
use crate::transpiler::SymbolicGraphBuilder;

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

fn assert_all_tiers_match(
    prog: &RulProgram,
    vp: &VerifiedProgram,
    inputs: &[&[f64]],
    zonemaps: &[Option<&ArenaZoneMap>],
    ctx: &str,
) -> Result<(), String> {
    let ref_t0 = execute_tier0_interpreter(prog, inputs).map_err(|e| e.to_string())?;
    let ref_t1 = execute_tier1_stencil(prog, inputs).map_err(|e| e.to_string())?;
    let ref_t2 = execute_tier2_fused(prog, inputs).map_err(|e| e.to_string())?;
    let act_t2 = execute_tier2_with_zonemaps(prog, inputs, zonemaps).map_err(|e| e.to_string())?;
    let act_vp = vp
        .execute_tier2_with_zonemaps(inputs, zonemaps)
        .map_err(|e| e.to_string())?;

    assert_runtime_value_bit_exact(&act_t2.output, &ref_t0.output, &format!("{ctx} t2 vs t0"));
    assert_runtime_value_bit_exact(&act_t2.output, &ref_t1.output, &format!("{ctx} t2 vs t1"));
    assert_runtime_value_bit_exact(
        &act_t2.output,
        &ref_t2.output,
        &format!("{ctx} t2 vs t2_nozm"),
    );
    assert_runtime_value_bit_exact(
        &act_vp.output,
        &ref_t2.output,
        &format!("{ctx} vp vs t2_nozm"),
    );
    assert_eq!(act_vp.telemetry.verify_ns, 0, "{ctx}: verify_ns must be 0");
    assert_eq!(
        act_t2.telemetry.intermediate_bytes_allocated, 0,
        "{ctx}: zero intermediate bytes"
    );
    assert_eq!(
        act_vp.telemetry.intermediate_bytes_allocated, 0,
        "{ctx}: zero intermediate bytes (vp)"
    );
    Ok(())
}

// ============================================================================
// AC-1: Arena > 0 Fast-Predicated Kernel & All Comparison Opcodes / Operand Orders
// ============================================================================

#[test]
fn zonemap_multicolumn_arena_gt_zero_and_all_cmp_opcodes_parity() -> Result<(), String> {
    let n = (L1_TILE_LEN * 4) as u32;
    let sched = ScheduleHint::fused_simd(1);

    // 1. Fast-predicated kernel targeting Arena(1) (not Arena(0)) with 3 of 4 tiles skippable.
    let mut b = SymbolicGraphBuilder::new(CAP_NONE);
    let _a0 = b.add_arena(n, TypeLane::F64X8, false);
    let a1 = b.add_arena(n, TypeLane::F64X8, false);
    let _ = b.emit_arena_input("$col1", a1, 1, sched);
    let _ = b.emit_const_f64("$thr", 50.0, sched);
    let _ = b.emit_binary_op(
        "$m",
        Opcode::CmpGt,
        TypeLane::MASKX8,
        "$col1",
        "$thr",
        sched,
    );
    let _ = b.emit_binary_op("$sq", Opcode::Mul, TypeLane::F64X8, "$col1", "$col1", sched);
    let _ = b.emit_binary_op(
        "$sel",
        Opcode::SelectZero,
        TypeLane::F64X8,
        "$m",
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
    let prog_a1 = b.finish("$out").map_err(|e| e.to_string())?;
    let vp_a1 = VerifiedProgram::verify(prog_a1.clone()).map_err(|e| e.to_string())?;

    let col0 = vec![1.0f64; n as usize];
    let col1: Vec<f64> = (0..n as usize)
        .map(|i| {
            if i / L1_TILE_LEN == 2 {
                80.0 + (i % 7) as f64
            } else {
                10.0
            }
        })
        .collect();
    let zm0 = ArenaZoneMap::build(&col0);
    let zm1 = ArenaZoneMap::build(&col1);

    assert_eq!(vp_a1.count_prunable_tiles(&[Some(&zm0), Some(&zm1)]), 3);
    assert_eq!(vp_a1.count_prunable_tiles(&[None, Some(&zm1)]), 3);
    assert_eq!(vp_a1.count_prunable_tiles(&[Some(&zm0), None]), 0);
    assert_all_tiers_match(
        &prog_a1,
        &vp_a1,
        &[&col0, &col1],
        &[None, Some(&zm1)],
        "fast_a1",
    )?;

    // 2. General multi-column single predicates: CmpGt, CmpLt, CmpEq (both operand orders)
    //    filtering Arena(1) while reducing Arena(0).
    let cmp_cases: [(&str, Opcode, bool, f64, usize); 6] = [
        ("col_gt_c", Opcode::CmpGt, false, 50.0, 3),
        ("col_lt_c", Opcode::CmpLt, false, 5.0, 3),
        ("col_eq_c", Opcode::CmpEq, false, 99.0, 3),
        ("c_gt_col", Opcode::CmpGt, true, 5.0, 3),
        ("c_lt_col", Opcode::CmpLt, true, 50.0, 3),
        ("c_eq_col", Opcode::CmpEq, true, 99.0, 3),
    ];
    for (name, op, const_lhs, thr, expected_skips) in cmp_cases {
        let mut cb = SymbolicGraphBuilder::new(CAP_NONE);
        let ca0 = cb.add_arena(n, TypeLane::F64X8, false);
        let ca1 = cb.add_arena(n, TypeLane::F64X8, false);
        let _ = cb.emit_arena_input("$val", ca0, 1, sched);
        let _ = cb.emit_arena_input("$key", ca1, 1, sched);
        let _ = cb.emit_const_f64("$thr", thr, sched);
        if const_lhs {
            let _ = cb.emit_binary_op("$m", op, TypeLane::MASKX8, "$thr", "$key", sched);
        } else {
            let _ = cb.emit_binary_op("$m", op, TypeLane::MASKX8, "$key", "$thr", sched);
        }
        let _ = cb.emit_binary_op(
            "$sel",
            Opcode::SelectZero,
            TypeLane::F64X8,
            "$m",
            "$val",
            sched,
        );
        let _ = cb.emit_unary_op(
            "$out",
            Opcode::ReduceSum,
            TypeLane::F64_SCALAR,
            "$sel",
            sched,
        );
        let p = cb.finish("$out").map_err(|e| e.to_string())?;
        let vp = VerifiedProgram::verify(p.clone()).map_err(|e| e.to_string())?;

        // Only tile 1 satisfies the predicate; tiles 0, 2, 3 sit in [10.0, 20.0].
        let keys: Vec<f64> = (0..n as usize)
            .map(|i| {
                if i / L1_TILE_LEN == 1 {
                    match op {
                        Opcode::CmpGt if !const_lhs => 75.0,
                        Opcode::CmpLt if const_lhs => 75.0,
                        Opcode::CmpLt if !const_lhs => 1.0,
                        Opcode::CmpGt if const_lhs => 1.0,
                        _ => 99.0,
                    }
                } else {
                    10.0 + (i % 11) as f64
                }
            })
            .collect();
        let vals: Vec<f64> = (0..n as usize).map(|i| (i % 23) as f64 + 0.5).collect();
        let zm_k = ArenaZoneMap::build(&keys);
        assert_eq!(
            vp.count_prunable_tiles(&[None, Some(&zm_k)]),
            expected_skips,
            "{name}: expected {expected_skips} prunable tiles"
        );
        assert_all_tiers_match(&p, &vp, &[&vals, &keys], &[None, Some(&zm_k)], name)?;
    }

    // 3. Cross-column predicates: CmpGt(a0, a1), CmpLt(a0, a1), CmpEq(a0, a1).
    for (name, op) in [
        ("cross_gt", Opcode::CmpGt),
        ("cross_lt", Opcode::CmpLt),
        ("cross_eq", Opcode::CmpEq),
    ] {
        let mut xb = SymbolicGraphBuilder::new(CAP_NONE);
        let xa0 = xb.add_arena(n, TypeLane::F64X8, false);
        let xa1 = xb.add_arena(n, TypeLane::F64X8, false);
        let _ = xb.emit_arena_input("$a", xa0, 1, sched);
        let _ = xb.emit_arena_input("$b", xa1, 1, sched);
        let _ = xb.emit_binary_op("$m", op, TypeLane::MASKX8, "$a", "$b", sched);
        let _ = xb.emit_binary_op("$prod", Opcode::Mul, TypeLane::F64X8, "$a", "$b", sched);
        let _ = xb.emit_binary_op(
            "$sel",
            Opcode::SelectZero,
            TypeLane::F64X8,
            "$m",
            "$prod",
            sched,
        );
        let _ = xb.emit_unary_op(
            "$out",
            Opcode::ReduceSum,
            TypeLane::F64_SCALAR,
            "$sel",
            sched,
        );
        let p = xb.finish("$out").map_err(|e| e.to_string())?;
        let vp = VerifiedProgram::verify(p.clone()).map_err(|e| e.to_string())?;

        // Tile 0: a in [1,5], b in [10,15] (a < b)
        // Tile 1: a in [20,25], b in [10,15] (a > b)
        // Tile 2: a in [10,12], b in [10,12] (overlap)
        // Tile 3: a in [50,55], b in [100,105] (a < b)
        let a_col: Vec<f64> = (0..n as usize)
            .map(|i| match i / L1_TILE_LEN {
                0 => 1.0 + (i % 5) as f64,
                1 => 20.0 + (i % 6) as f64,
                2 => 10.0 + (i % 3) as f64,
                _ => 50.0 + (i % 6) as f64,
            })
            .collect();
        let b_col: Vec<f64> = (0..n as usize)
            .map(|i| match i / L1_TILE_LEN {
                0 => 10.0 + (i % 6) as f64,
                1 => 10.0 + (i % 6) as f64,
                2 => 10.0 + ((i + 1) % 3) as f64,
                _ => 100.0 + (i % 6) as f64,
            })
            .collect();
        let zm_a = ArenaZoneMap::build(&a_col);
        let zm_b = ArenaZoneMap::build(&b_col);
        let expected_skips = match op {
            Opcode::CmpGt => 2, // tiles 0 and 3 have max_a <= min_b
            Opcode::CmpLt => 1, // tile 1 has min_a >= max_b
            Opcode::CmpEq => 3, // tiles 0, 1, 3 are disjoint
            _ => 0,
        };
        assert_eq!(
            vp.count_prunable_tiles(&[Some(&zm_a), Some(&zm_b)]),
            expected_skips,
            "{name}: unexpected skip count"
        );
        // Without one of the zone maps, cross-column predicate cannot prune.
        assert_eq!(vp.count_prunable_tiles(&[Some(&zm_a), None]), 0);
        assert_all_tiers_match(
            &p,
            &vp,
            &[&a_col, &b_col],
            &[Some(&zm_a), Some(&zm_b)],
            name,
        )?;
    }

    Ok(())
}

// ============================================================================
// AC-2: MaskAnd, MaskOr, Nested 3-Arena Predicates & Partial/Sparse Zone Maps
// ============================================================================

#[test]
fn zonemap_mask_and_mask_or_nested_and_partial_zonemaps() -> Result<(), String> {
    let n = (L1_TILE_LEN * 4) as u32;
    let sched = ScheduleHint::fused_simd(1);

    // 1. MaskAnd(CmpGt(a0, 50.0), CmpLt(a1, 10.0)):
    //    Tile 0: a0=10 (fail a0), a1=5  (pass a1) -> skip via a0
    //    Tile 1: a0=80 (pass a0), a1=20 (fail a1) -> skip via a1
    //    Tile 2: a0=10 (fail a0), a1=20 (fail a1) -> skip via either
    //    Tile 3: a0=80 (pass a0), a1=5  (pass a1) -> active
    let mut b_and = SymbolicGraphBuilder::new(CAP_NONE);
    let a0 = b_and.add_arena(n, TypeLane::F64X8, false);
    let a1 = b_and.add_arena(n, TypeLane::F64X8, false);
    let a2 = b_and.add_arena(n, TypeLane::F64X8, false);
    let _ = b_and.emit_arena_input("$c0", a0, 1, sched);
    let _ = b_and.emit_arena_input("$c1", a1, 1, sched);
    let _ = b_and.emit_arena_input("$v", a2, 1, sched);
    let _ = b_and.emit_const_f64("$t0", 50.0, sched);
    let _ = b_and.emit_const_f64("$t1", 10.0, sched);
    let _ = b_and.emit_binary_op("$m0", Opcode::CmpGt, TypeLane::MASKX8, "$c0", "$t0", sched);
    let _ = b_and.emit_binary_op("$m1", Opcode::CmpLt, TypeLane::MASKX8, "$c1", "$t1", sched);
    let _ = b_and.emit_binary_op("$m", Opcode::MaskAnd, TypeLane::MASKX8, "$m0", "$m1", sched);
    let _ = b_and.emit_binary_op(
        "$sel",
        Opcode::SelectZero,
        TypeLane::F64X8,
        "$m",
        "$v",
        sched,
    );
    let _ = b_and.emit_unary_op(
        "$out",
        Opcode::ReduceSum,
        TypeLane::F64_SCALAR,
        "$sel",
        sched,
    );
    let prog_and = b_and.finish("$out").map_err(|e| e.to_string())?;
    let vp_and = VerifiedProgram::verify(prog_and.clone()).map_err(|e| e.to_string())?;

    let c0: Vec<f64> = (0..n as usize)
        .map(|i| match i / L1_TILE_LEN {
            1 | 3 => 80.0 + (i % 5) as f64,
            _ => 10.0 + (i % 5) as f64,
        })
        .collect();
    let c1: Vec<f64> = (0..n as usize)
        .map(|i| match i / L1_TILE_LEN {
            0 | 3 => 5.0 + (i % 3) as f64,
            _ => 20.0 + (i % 5) as f64,
        })
        .collect();
    let v: Vec<f64> = (0..n as usize).map(|i| (i % 31) as f64 + 1.0).collect();
    let zm0 = ArenaZoneMap::build(&c0);
    let zm1 = ArenaZoneMap::build(&c1);

    assert_eq!(vp_and.count_prunable_tiles(&[Some(&zm0), Some(&zm1)]), 3);
    assert_eq!(vp_and.count_prunable_tiles(&[Some(&zm0), None]), 2); // tiles 0, 2
    assert_eq!(vp_and.count_prunable_tiles(&[Some(&zm0)]), 2); // shorter zonemap slice
    assert_eq!(vp_and.count_prunable_tiles(&[None, Some(&zm1)]), 2); // tiles 1, 2
    assert_eq!(vp_and.count_prunable_tiles(&[]), 0);

    for (tag, zms) in [
        ("and_both", &[Some(&zm0), Some(&zm1)][..]),
        ("and_only_a0", &[Some(&zm0), None][..]),
        ("and_short_a0", &[Some(&zm0)][..]),
        ("and_only_a1", &[None, Some(&zm1)][..]),
        ("and_empty", &[][..]),
    ] {
        assert_all_tiers_match(&prog_and, &vp_and, &[&c0, &c1, &v], zms, tag)?;
    }

    // 2. MaskOr(CmpGt(a0, 50.0), CmpLt(a1, 10.0)):
    //    Only tile 2 fails BOTH predicates! Partial zone maps must prune 0 tiles.
    let mut b_or = SymbolicGraphBuilder::new(CAP_NONE);
    let oa0 = b_or.add_arena(n, TypeLane::F64X8, false);
    let oa1 = b_or.add_arena(n, TypeLane::F64X8, false);
    let oa2 = b_or.add_arena(n, TypeLane::F64X8, false);
    let _ = b_or.emit_arena_input("$c0", oa0, 1, sched);
    let _ = b_or.emit_arena_input("$c1", oa1, 1, sched);
    let _ = b_or.emit_arena_input("$v", oa2, 1, sched);
    let _ = b_or.emit_const_f64("$t0", 50.0, sched);
    let _ = b_or.emit_const_f64("$t1", 10.0, sched);
    let _ = b_or.emit_binary_op("$m0", Opcode::CmpGt, TypeLane::MASKX8, "$c0", "$t0", sched);
    let _ = b_or.emit_binary_op("$m1", Opcode::CmpLt, TypeLane::MASKX8, "$c1", "$t1", sched);
    let _ = b_or.emit_binary_op("$m", Opcode::MaskOr, TypeLane::MASKX8, "$m0", "$m1", sched);
    let _ = b_or.emit_binary_op(
        "$sel",
        Opcode::SelectZero,
        TypeLane::F64X8,
        "$m",
        "$v",
        sched,
    );
    let _ = b_or.emit_unary_op(
        "$out",
        Opcode::ReduceSum,
        TypeLane::F64_SCALAR,
        "$sel",
        sched,
    );
    let prog_or = b_or.finish("$out").map_err(|e| e.to_string())?;
    let vp_or = VerifiedProgram::verify(prog_or.clone()).map_err(|e| e.to_string())?;

    assert_eq!(vp_or.count_prunable_tiles(&[Some(&zm0), Some(&zm1)]), 1); // tile 2 only
    assert_eq!(vp_or.count_prunable_tiles(&[Some(&zm0), None]), 0);
    assert_eq!(vp_or.count_prunable_tiles(&[None, Some(&zm1)]), 0);
    assert_all_tiers_match(
        &prog_or,
        &vp_or,
        &[&c0, &c1, &v],
        &[Some(&zm0), Some(&zm1)],
        "or_both",
    )?;
    assert_all_tiers_match(
        &prog_or,
        &vp_or,
        &[&c0, &c1, &v],
        &[Some(&zm0), None],
        "or_partial",
    )?;

    // 3. Nested 3-arena predicate: MaskAnd(MaskOr(CmpGt(a0, 50), CmpEq(a1, 5)), CmpLt(a2, 20)).
    let mut b_nest = SymbolicGraphBuilder::new(CAP_NONE);
    let na0 = b_nest.add_arena(n, TypeLane::F64X8, false);
    let na1 = b_nest.add_arena(n, TypeLane::F64X8, false);
    let na2 = b_nest.add_arena(n, TypeLane::F64X8, false);
    let _ = b_nest.emit_arena_input("$c0", na0, 1, sched);
    let _ = b_nest.emit_arena_input("$c1", na1, 1, sched);
    let _ = b_nest.emit_arena_input("$c2", na2, 1, sched);
    let _ = b_nest.emit_const_f64("$t0", 50.0, sched);
    let _ = b_nest.emit_const_f64("$t1", 5.0, sched);
    let _ = b_nest.emit_const_f64("$t2", 20.0, sched);
    let _ = b_nest.emit_binary_op("$m0", Opcode::CmpGt, TypeLane::MASKX8, "$c0", "$t0", sched);
    let _ = b_nest.emit_binary_op("$m1", Opcode::CmpEq, TypeLane::MASKX8, "$c1", "$t1", sched);
    let _ = b_nest.emit_binary_op(
        "$mor",
        Opcode::MaskOr,
        TypeLane::MASKX8,
        "$m0",
        "$m1",
        sched,
    );
    let _ = b_nest.emit_binary_op("$m2", Opcode::CmpLt, TypeLane::MASKX8, "$c2", "$t2", sched);
    let _ = b_nest.emit_binary_op(
        "$m",
        Opcode::MaskAnd,
        TypeLane::MASKX8,
        "$mor",
        "$m2",
        sched,
    );
    let _ = b_nest.emit_binary_op(
        "$sel",
        Opcode::SelectZero,
        TypeLane::F64X8,
        "$m",
        "$c2",
        sched,
    );
    let _ = b_nest.emit_unary_op(
        "$out",
        Opcode::ReduceSum,
        TypeLane::F64_SCALAR,
        "$sel",
        sched,
    );
    let prog_nest = b_nest.finish("$out").map_err(|e| e.to_string())?;
    let vp_nest = VerifiedProgram::verify(prog_nest.clone()).map_err(|e| e.to_string())?;

    // Tile 0: mor=true (c1==5), c2=50 (fail m2) -> skip via m2
    // Tile 1: mor=true (c0>50), c2=5 (pass m2)  -> active
    // Tile 2: mor=false (c0=10, c1=20), c2=5    -> skip via mor
    // Tile 3: mor=true (c0>50), c2=30 (fail m2) -> skip via m2
    let c2: Vec<f64> = (0..n as usize)
        .map(|i| match i / L1_TILE_LEN {
            0 => 50.0,
            1 | 2 => 5.0 + (i % 4) as f64,
            _ => 30.0,
        })
        .collect();
    let zm2 = ArenaZoneMap::build(&c2);
    assert_eq!(
        vp_nest.count_prunable_tiles(&[Some(&zm0), Some(&zm1), Some(&zm2)]),
        3
    );
    assert_all_tiers_match(
        &prog_nest,
        &vp_nest,
        &[&c0, &c1, &c2],
        &[Some(&zm0), Some(&zm1), Some(&zm2)],
        "nested_3col",
    )?;
    Ok(())
}

// ============================================================================
// AC-3: Multi-Reduction (ReduceSum + ReduceMax + ReduceMin) Fold Semantics
// ============================================================================

#[test]
fn zonemap_multi_reduction_sum_max_min_and_post_reduce_dag() -> Result<(), String> {
    // Verify that skipping tiles folds 0.0 into ReduceMax and ReduceMin (NOT -inf / +inf!).
    for (label, n, policy) in [
        (
            "simd_3tiles",
            (L1_TILE_LEN * 3) as u32,
            ExecPolicy::SimdStream,
        ),
        (
            "multicore_18tiles",
            (L1_TILE_LEN * 18) as u32,
            ExecPolicy::MultiCore,
        ),
    ] {
        let sched = ScheduleHint {
            fusion_group: 1,
            policy,
        };
        let mut b = SymbolicGraphBuilder::new(CAP_NONE);
        let a0 = b.add_arena(n, TypeLane::F64X8, false);
        let a1 = b.add_arena(n, TypeLane::F64X8, false);
        let _ = b.emit_arena_input("$k", a0, 1, sched);
        let _ = b.emit_arena_input("$v", a1, 1, sched);
        let _ = b.emit_const_f64("$thr", 100.0, sched);
        let _ = b.emit_binary_op("$m", Opcode::CmpGt, TypeLane::MASKX8, "$k", "$thr", sched);
        let _ = b.emit_binary_op(
            "$sel",
            Opcode::SelectZero,
            TypeLane::F64X8,
            "$m",
            "$v",
            sched,
        );
        let _ = b.emit_unary_op(
            "$sum",
            Opcode::ReduceSum,
            TypeLane::F64_SCALAR,
            "$sel",
            sched,
        );
        let _ = b.emit_unary_op(
            "$max",
            Opcode::ReduceMax,
            TypeLane::F64_SCALAR,
            "$sel",
            sched,
        );
        let _ = b.emit_unary_op(
            "$min",
            Opcode::ReduceMin,
            TypeLane::F64_SCALAR,
            "$sel",
            sched,
        );
        let _ = b.emit_binary_op(
            "$s1",
            Opcode::Add,
            TypeLane::F64_SCALAR,
            "$sum",
            "$max",
            sched,
        );
        let _ = b.emit_binary_op(
            "$out",
            Opcode::Sub,
            TypeLane::F64_SCALAR,
            "$s1",
            "$min",
            sched,
        );
        let prog = b.finish("$out").map_err(|e| e.to_string())?;
        let vp = VerifiedProgram::verify(prog.clone()).map_err(|e| e.to_string())?;

        let total_tiles = (n as usize).div_ceil(L1_TILE_LEN);

        // Regime A: ALL tiles skipped -> sum=0, max=0, min=0 -> out=0 (must NOT be -inf/+inf/NaN).
        let k_none = vec![10.0f64; n as usize];
        let v_neg = vec![-7.5f64; n as usize];
        let zm_none = ArenaZoneMap::build(&k_none);
        assert_eq!(vp.count_prunable_tiles(&[Some(&zm_none)]), total_tiles);
        assert_all_tiers_match(
            &prog,
            &vp,
            &[&k_none, &v_neg],
            &[Some(&zm_none)],
            &format!("{label}_all_skip"),
        )?;

        // Regime B: 1 active tile with strictly negative values + remaining tiles skipped.
        // Active tile has v=-5.0, skipped tiles contribute 0.0 -> max MUST be 0.0, min MUST be -5.0.
        let k_one: Vec<f64> = (0..n as usize)
            .map(|i| if i / L1_TILE_LEN == 1 { 200.0 } else { 10.0 })
            .collect();
        let zm_one = ArenaZoneMap::build(&k_one);
        assert_eq!(vp.count_prunable_tiles(&[Some(&zm_one)]), total_tiles - 1);
        assert_all_tiers_match(
            &prog,
            &vp,
            &[&k_one, &v_neg],
            &[Some(&zm_one)],
            &format!("{label}_neg_active"),
        )?;

        // Regime C: 1 active tile with strictly positive values + remaining tiles skipped.
        // Active tile has v=+9.0, skipped tiles contribute 0.0 -> min MUST be 0.0, max MUST be +9.0.
        let v_pos = vec![9.0f64; n as usize];
        assert_all_tiers_match(
            &prog,
            &vp,
            &[&k_one, &v_pos],
            &[Some(&zm_one)],
            &format!("{label}_pos_active"),
        )?;
    }
    Ok(())
}

// ============================================================================
// AC-4: IEEE-754 NaN / Inf / Signed Zero & ArenaMutate Soundness
// ============================================================================

#[test]
fn zonemap_ieee754_nan_inf_signed_zero_and_arena_mutate_soundness() -> Result<(), String> {
    let sched = ScheduleHint::fused_simd(1);

    // 1. Regression for NaN inside an otherwise above-threshold tile on fast_predicated path:
    //    tile = [100.0, NaN, 200.0, 100.0, ...], thr = 50.0.
    //    All-Pass MUST NOT run unconditionally on a tile containing NaN (NaN > 50.0 is false -> 0.0).
    let n = 16u32;
    let mut b = SymbolicGraphBuilder::new(CAP_NONE);
    let a0 = b.add_arena(n, TypeLane::F64X8, false);
    let _ = b.emit_arena_input("$x", a0, 1, sched);
    let _ = b.emit_const_f64("$thr", 50.0, sched);
    let _ = b.emit_binary_op("$m", Opcode::CmpGt, TypeLane::MASKX8, "$x", "$thr", sched);
    let _ = b.emit_binary_op("$sq", Opcode::Mul, TypeLane::F64X8, "$x", "$x", sched);
    let _ = b.emit_binary_op(
        "$sel",
        Opcode::SelectZero,
        TypeLane::F64X8,
        "$m",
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
    let prog_fast = b.finish("$out").map_err(|e| e.to_string())?;
    let vp_fast = VerifiedProgram::verify(prog_fast.clone()).map_err(|e| e.to_string())?;

    let mut nan_above = vec![100.0f64; n as usize];
    if let Some(slot) = nan_above.get_mut(1) {
        *slot = f64::NAN;
    }
    if let Some(slot) = nan_above.get_mut(2) {
        *slot = 200.0;
    }
    let zm_built = ArenaZoneMap::build(&nan_above);
    assert!(zm_built.tile_has_nan(0));
    assert_all_tiers_match(
        &prog_fast,
        &vp_fast,
        &[&nan_above],
        &[Some(&zm_built)],
        "nan_above_build",
    )?;

    // `from_tile_bounds` conservatively disables All-Pass when NaN presence is unknown.
    let zm_conservative = ArenaZoneMap::from_tile_bounds(zm_built.tile_bounds.clone());
    assert!(zm_conservative.tile_has_nan(0));
    assert_all_tiers_match(
        &prog_fast,
        &vp_fast,
        &[&nan_above],
        &[Some(&zm_conservative)],
        "nan_above_from_bounds",
    )?;

    // `from_tile_bounds_no_nan` on genuinely NaN-free data enables full All-Pass.
    let clean_above = vec![100.0f64; n as usize];
    let zm_clean = ArenaZoneMap::from_tile_bounds_no_nan(vec![(100.0, 100.0)]);
    assert!(!zm_clean.tile_has_nan(0));
    assert_all_tiers_match(
        &prog_fast,
        &vp_fast,
        &[&clean_above],
        &[Some(&zm_clean)],
        "clean_from_bounds_no_nan",
    )?;

    // 2. All-NaN tile + +/-0.0 + +/-Infinity + subnormals across multi-column CmpGt/CmpLt/CmpEq.
    let n2 = (L1_TILE_LEN * 3) as u32;
    let mut b2 = SymbolicGraphBuilder::new(CAP_NONE);
    let xa0 = b2.add_arena(n2, TypeLane::F64X8, false);
    let xa1 = b2.add_arena(n2, TypeLane::F64X8, false);
    let _ = b2.emit_arena_input("$c0", xa0, 1, sched);
    let _ = b2.emit_arena_input("$c1", xa1, 1, sched);
    let _ = b2.emit_const_f64("$z", 0.0, sched);
    let _ = b2.emit_binary_op("$m0", Opcode::CmpEq, TypeLane::MASKX8, "$c0", "$z", sched);
    let _ = b2.emit_binary_op("$m1", Opcode::CmpGt, TypeLane::MASKX8, "$c1", "$z", sched);
    let _ = b2.emit_binary_op("$m", Opcode::MaskAnd, TypeLane::MASKX8, "$m0", "$m1", sched);
    let _ = b2.emit_binary_op(
        "$sel",
        Opcode::SelectZero,
        TypeLane::F64X8,
        "$m",
        "$c1",
        sched,
    );
    let _ = b2.emit_unary_op(
        "$out",
        Opcode::ReduceSum,
        TypeLane::F64_SCALAR,
        "$sel",
        sched,
    );
    let prog_ieee = b2.finish("$out").map_err(|e| e.to_string())?;
    let vp_ieee = VerifiedProgram::verify(prog_ieee.clone()).map_err(|e| e.to_string())?;

    // Tile 0: all NaN -> provably all-false (skip!)
    // Tile 1: -0.0 in c0 (equals +0.0!), positive finite in c1 -> MUST NOT skip
    // Tile 2: +Inf/-Inf in c0, subnormal in c1 -> c0 == 0.0 fails -> skip!
    let c0_ieee: Vec<f64> = (0..n2 as usize)
        .map(|i| match i / L1_TILE_LEN {
            0 => f64::NAN,
            1 => -0.0,
            _ => {
                if i % 2 == 0 {
                    f64::INFINITY
                } else {
                    f64::NEG_INFINITY
                }
            }
        })
        .collect();
    let c1_ieee: Vec<f64> = (0..n2 as usize)
        .map(|i| match i / L1_TILE_LEN {
            0 => f64::NAN,
            1 => 2.5,
            _ => f64::MIN_POSITIVE / 2.0,
        })
        .collect();
    let zm_c0 = ArenaZoneMap::build(&c0_ieee);
    let zm_c1 = ArenaZoneMap::build(&c1_ieee);
    assert_eq!(
        vp_ieee.count_prunable_tiles(&[Some(&zm_c0), Some(&zm_c1)]),
        1
    ); // tile 0 (all-NaN); tile 2 spans [-Inf, +Inf] which straddles 0.0
    assert_all_tiers_match(
        &prog_ieee,
        &vp_ieee,
        &[&c0_ieee, &c1_ieee],
        &[Some(&zm_c0), Some(&zm_c1)],
        "ieee_all_nan_neg_zero",
    )?;

    // 3. ConstF64(NaN) threshold: every comparison with NaN is false -> all tiles prunable, output 0.0.
    let mut b_nan = SymbolicGraphBuilder::new(CAP_NONE);
    let na0 = b_nan.add_arena(n, TypeLane::F64X8, false);
    let _ = b_nan.emit_arena_input("$x", na0, 1, sched);
    let _ = b_nan.emit_const_f64("$nan", f64::NAN, sched);
    let _ = b_nan.emit_binary_op("$m", Opcode::CmpGt, TypeLane::MASKX8, "$x", "$nan", sched);
    let _ = b_nan.emit_binary_op(
        "$sel",
        Opcode::SelectZero,
        TypeLane::F64X8,
        "$m",
        "$x",
        sched,
    );
    let _ = b_nan.emit_unary_op(
        "$out",
        Opcode::ReduceSum,
        TypeLane::F64_SCALAR,
        "$sel",
        sched,
    );
    let prog_nan_thr = b_nan.finish("$out").map_err(|e| e.to_string())?;
    let vp_nan_thr = VerifiedProgram::verify(prog_nan_thr.clone()).map_err(|e| e.to_string())?;
    assert_eq!(vp_nan_thr.count_prunable_tiles(&[Some(&zm_clean)]), 1);
    assert_all_tiers_match(
        &prog_nan_thr,
        &vp_nan_thr,
        &[&clean_above],
        &[Some(&zm_clean)],
        "nan_threshold",
    )?;

    // 4. ArenaMutate soundness: mutated column values exceed pre-mutation input bounds;
    //    pruner MUST NOT apply stale input zone map to the mutated column!
    let mut bm = SymbolicGraphBuilder::new(CAP_NONE);
    let ma0 = bm.add_arena(n, TypeLane::F64X8, true);
    let _ = bm.emit_arena_input("$orig", ma0, 1, sched);
    let _ = bm.emit_const_f64("$delta", 100.0, sched);
    let _ = bm.emit_binary_op(
        "$bumped",
        Opcode::Add,
        TypeLane::F64X8,
        "$orig",
        "$delta",
        sched,
    );
    let _ = bm.emit_mutate("$mutated", ma0, 1, "$bumped", sched);
    let _ = bm.emit_const_f64("$thr", 50.0, sched);
    let _ = bm.emit_binary_op(
        "$m",
        Opcode::CmpGt,
        TypeLane::MASKX8,
        "$mutated",
        "$thr",
        sched,
    );
    let _ = bm.emit_binary_op(
        "$sel",
        Opcode::SelectZero,
        TypeLane::F64X8,
        "$m",
        "$mutated",
        sched,
    );
    let _ = bm.emit_unary_op(
        "$out",
        Opcode::ReduceSum,
        TypeLane::F64_SCALAR,
        "$sel",
        sched,
    );
    let prog_mut = bm.finish("$out").map_err(|e| e.to_string())?;
    let vp_mut = VerifiedProgram::verify(prog_mut.clone()).map_err(|e| e.to_string())?;

    let low_input = vec![1.0f64; n as usize]; // pre-mutation max is 1.0 <= 50.0, post-mutation is 101.0 > 50.0!
    let zm_low = ArenaZoneMap::build(&low_input);
    assert_eq!(vp_mut.count_prunable_tiles(&[Some(&zm_low)]), 0);
    assert_all_tiers_match(
        &prog_mut,
        &vp_mut,
        &[&low_input],
        &[Some(&zm_low)],
        "arena_mutate",
    )?;
    Ok(())
}

// ============================================================================
// AC-5: Unaligned ArenaSlice, Malformed/Truncated Zone Maps & Backward Compat
// ============================================================================

#[test]
fn zonemap_arena_slice_unaligned_and_malformed_zonemap_fail_safe() -> Result<(), String> {
    let n = (L1_TILE_LEN * 4) as u32;
    let sched = ScheduleHint::fused_simd(1);

    // 1. Unaligned ArenaSlice [500..3000) spanning zone-map blocks 0, 1, 2:
    //    - Execution tile 0 = [500..1524) spans blocks 0 and 1
    //    - Execution tile 1 = [1524..2548) spans blocks 1 and 2
    //    - Execution tile 2 = [2548..3000) lies inside block 2
    //    Place high values ONLY in block 0 (indices 0..1024), low values in blocks 1..3.
    //    Then execution tile 0 merges blocks 0..=1 (cannot skip), while tiles 1 and 2 merge
    //    blocks 1..=2 and 2..=2 (both all-low -> MUST skip cleanly!).
    let mut b = SymbolicGraphBuilder::new(CAP_NONE);
    let a0 = b.add_arena(n, TypeLane::F64X8, false);
    let a1 = b.add_arena(n, TypeLane::F64X8, false);
    let p_s0 = b.add_proof(ProofEntry {
        rule_kind: ProofRuleKind::SliceBounds,
        target_arena: u16::try_from(a0).map_err(|e| e.to_string())?,
        bound_lo: 500,
        bound_hi: 3000,
        witness_node: 0,
    });
    let p_s1 = b.add_proof(ProofEntry {
        rule_kind: ProofRuleKind::SliceBounds,
        target_arena: u16::try_from(a1).map_err(|e| e.to_string())?,
        bound_lo: 500,
        bound_hi: 3000,
        witness_node: 0,
    });
    let _ = b.emit_arena_input("$k_raw", a0, 1, sched);
    let _ = b.emit_arena_input("$v_raw", a1, 1, sched);
    let _ = b.emit_slice("$k", "$k_raw", p_s0, sched);
    let _ = b.emit_slice("$v", "$v_raw", p_s1, sched);
    let _ = b.emit_const_f64("$thr", 50.0, sched);
    let _ = b.emit_binary_op("$m", Opcode::CmpGt, TypeLane::MASKX8, "$k", "$thr", sched);
    let _ = b.emit_binary_op(
        "$sel",
        Opcode::SelectZero,
        TypeLane::F64X8,
        "$m",
        "$v",
        sched,
    );
    let _ = b.emit_unary_op(
        "$out",
        Opcode::ReduceSum,
        TypeLane::F64_SCALAR,
        "$sel",
        sched,
    );
    let prog_slice = b.finish("$out").map_err(|e| e.to_string())?;
    let vp_slice = VerifiedProgram::verify(prog_slice.clone()).map_err(|e| e.to_string())?;

    let k_col: Vec<f64> = (0..n as usize)
        .map(|i| if i < L1_TILE_LEN { 80.0 } else { 5.0 })
        .collect();
    let v_col: Vec<f64> = (0..n as usize).map(|i| (i % 19) as f64 + 1.0).collect();
    let zm_k = ArenaZoneMap::build(&k_col);
    assert_eq!(vp_slice.count_prunable_tiles(&[Some(&zm_k)]), 2);
    assert_all_tiers_match(
        &prog_slice,
        &vp_slice,
        &[&k_col, &v_col],
        &[Some(&zm_k)],
        "unaligned_slice",
    )?;

    // 2. Malformed / truncated / empty zone maps must fail safe without panicking or skipping uncovered tiles.
    let truncated_zm = ArenaZoneMap::from_tile_bounds(vec![(0.0, 1.0)]); // covers only block 0, missing 1..3
    let empty_zm = ArenaZoneMap::from_tile_bounds(Vec::new());
    let nan_bound_zm = ArenaZoneMap::from_tile_bounds(vec![(f64::NAN, 1.0); 4]);

    assert_eq!(vp_slice.count_prunable_tiles(&[Some(&truncated_zm)]), 0);
    assert_eq!(vp_slice.count_prunable_tiles(&[Some(&empty_zm)]), 0);
    assert_eq!(vp_slice.count_prunable_tiles(&[Some(&nan_bound_zm)]), 0);
    for (tag, zm) in [
        ("truncated_zm", &truncated_zm),
        ("empty_zm", &empty_zm),
        ("nan_bound_zm", &nan_bound_zm),
    ] {
        assert_all_tiers_match(&prog_slice, &vp_slice, &[&k_col, &v_col], &[Some(zm)], tag)?;
    }

    // 3. Backward compatibility: legacy single-zonemap APIs match multi-zonemap APIs bit-for-bit.
    let legacy_free = execute_tier2_with_zonemap(&prog_slice, &[&k_col, &v_col], Some(&zm_k))
        .map_err(|e| e.to_string())?;
    let multi_free = execute_tier2_with_zonemaps(&prog_slice, &[&k_col, &v_col], &[Some(&zm_k)])
        .map_err(|e| e.to_string())?;
    let legacy_vp = vp_slice
        .execute_tier2_with_zonemap(&[&k_col, &v_col], Some(&zm_k))
        .map_err(|e| e.to_string())?;
    let multi_vp = vp_slice
        .execute_tier2_with_zonemaps(&[&k_col, &v_col], &[Some(&zm_k)])
        .map_err(|e| e.to_string())?;
    assert_runtime_value_bit_exact(&legacy_free.output, &multi_free.output, "compat free");
    assert_runtime_value_bit_exact(&legacy_vp.output, &multi_vp.output, "compat vp");
    assert_eq!(legacy_vp.telemetry.verify_ns, 0);
    assert_eq!(multi_vp.telemetry.verify_ns, 0);
    Ok(())
}

// ============================================================================
// AC-6: VerifiedProgram MultiCore Multi-Column Pruning & Concurrent Reuse
// ============================================================================

#[test]
fn zonemap_verified_program_multicore_and_concurrent_reuse() -> Result<(), String> {
    let n = (L1_TILE_LEN * 20) as u32;
    let sched = ScheduleHint {
        fusion_group: 1,
        policy: ExecPolicy::MultiCore,
    };

    let mut b = SymbolicGraphBuilder::new(CAP_NONE);
    let a0 = b.add_arena(n, TypeLane::F64X8, false);
    let a1 = b.add_arena(n, TypeLane::F64X8, false);
    let a2 = b.add_arena(n, TypeLane::F64X8, false);
    let _ = b.emit_arena_input("$c0", a0, 1, sched);
    let _ = b.emit_arena_input("$c1", a1, 1, sched);
    let _ = b.emit_arena_input("$v", a2, 1, sched);
    let _ = b.emit_const_f64("$t0", 100.0, sched);
    let _ = b.emit_const_f64("$t1", 5.0, sched);
    let _ = b.emit_binary_op("$m0", Opcode::CmpGt, TypeLane::MASKX8, "$c0", "$t0", sched);
    let _ = b.emit_binary_op("$m1", Opcode::CmpLt, TypeLane::MASKX8, "$c1", "$t1", sched);
    let _ = b.emit_binary_op("$m", Opcode::MaskAnd, TypeLane::MASKX8, "$m0", "$m1", sched);
    let _ = b.emit_binary_op(
        "$sel",
        Opcode::SelectZero,
        TypeLane::F64X8,
        "$m",
        "$v",
        sched,
    );
    let _ = b.emit_unary_op(
        "$out",
        Opcode::ReduceSum,
        TypeLane::F64_SCALAR,
        "$sel",
        sched,
    );
    let prog = b.finish("$out").map_err(|e| e.to_string())?;
    let shared = Arc::new(VerifiedProgram::verify(prog.clone()).map_err(|e| e.to_string())?);

    // 1. MultiCore execution with 18/20 tiles prunable across two predicate columns.
    let c0: Vec<f64> = (0..n as usize)
        .map(|i| {
            if matches!(i / L1_TILE_LEN, 3 | 17) {
                150.0
            } else {
                10.0
            }
        })
        .collect();
    let c1: Vec<f64> = (0..n as usize)
        .map(|i| {
            if matches!(i / L1_TILE_LEN, 3 | 17) {
                2.0
            } else {
                50.0
            }
        })
        .collect();
    let v: Vec<f64> = (0..n as usize).map(|i| (i % 13) as f64 + 1.0).collect();
    let zm0 = ArenaZoneMap::build(&c0);
    let zm1 = ArenaZoneMap::build(&c1);
    assert_eq!(shared.count_prunable_tiles(&[Some(&zm0), Some(&zm1)]), 18);
    assert_all_tiers_match(
        &prog,
        &shared,
        &[&c0, &c1, &v],
        &[Some(&zm0), Some(&zm1)],
        "mc_20tiles",
    )?;

    // 2. Concurrent multi-thread sharing of one Arc<VerifiedProgram> with distinct zone maps.
    let small_n = (L1_TILE_LEN * 4) as u32;
    let small_sched = ScheduleHint::fused_simd(1);
    let mut sb = SymbolicGraphBuilder::new(CAP_NONE);
    let sa0 = sb.add_arena(small_n, TypeLane::F64X8, false);
    let sa1 = sb.add_arena(small_n, TypeLane::F64X8, false);
    let _ = sb.emit_arena_input("$x", sa0, 1, small_sched);
    let _ = sb.emit_arena_input("$y", sa1, 1, small_sched);
    let _ = sb.emit_const_f64("$tx", 50.0, small_sched);
    let _ = sb.emit_const_f64("$ty", 10.0, small_sched);
    let _ = sb.emit_binary_op(
        "$mx",
        Opcode::CmpGt,
        TypeLane::MASKX8,
        "$x",
        "$tx",
        small_sched,
    );
    let _ = sb.emit_binary_op(
        "$my",
        Opcode::CmpLt,
        TypeLane::MASKX8,
        "$y",
        "$ty",
        small_sched,
    );
    let _ = sb.emit_binary_op(
        "$m",
        Opcode::MaskAnd,
        TypeLane::MASKX8,
        "$mx",
        "$my",
        small_sched,
    );
    let _ = sb.emit_binary_op(
        "$sel",
        Opcode::SelectZero,
        TypeLane::F64X8,
        "$m",
        "$x",
        small_sched,
    );
    let _ = sb.emit_unary_op(
        "$out",
        Opcode::ReduceSum,
        TypeLane::F64_SCALAR,
        "$sel",
        small_sched,
    );
    let s_prog = sb.finish("$out").map_err(|e| e.to_string())?;
    let s_shared = Arc::new(VerifiedProgram::verify(s_prog.clone()).map_err(|e| e.to_string())?);

    std::thread::scope(|s| -> Result<(), String> {
        let mut handles = Vec::with_capacity(4);
        for tid in 0usize..4 {
            let vp = Arc::clone(&s_shared);
            let prog_ref = &s_prog;
            handles.push(s.spawn(move || -> Result<(), String> {
                for iter in 0usize..16 {
                    let active_tile = (tid + iter) % 4;
                    let x: Vec<f64> = (0..small_n as usize)
                        .map(|i| {
                            if i / L1_TILE_LEN == active_tile {
                                60.0 + ((i + tid) % 15) as f64
                            } else {
                                5.0
                            }
                        })
                        .collect();
                    let y: Vec<f64> = (0..small_n as usize)
                        .map(|i| {
                            if i / L1_TILE_LEN == active_tile {
                                2.0 + (iter % 5) as f64
                            } else {
                                25.0
                            }
                        })
                        .collect();
                    let zmx = ArenaZoneMap::build(&x);
                    let zmy = ArenaZoneMap::build(&y);
                    assert_eq!(vp.count_prunable_tiles(&[Some(&zmx), Some(&zmy)]), 3);
                    let ref_rep =
                        execute_tier2_fused(prog_ref, &[&x, &y]).map_err(|e| e.to_string())?;
                    let act_rep = vp
                        .execute_tier2_with_zonemaps(&[&x, &y], &[Some(&zmx), Some(&zmy)])
                        .map_err(|e| e.to_string())?;
                    assert_runtime_value_bit_exact(
                        &act_rep.output,
                        &ref_rep.output,
                        &format!("tid={tid} iter={iter}"),
                    );
                    assert_eq!(act_rep.telemetry.verify_ns, 0);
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
    Ok(())
}

// ============================================================================
// AC-7: Deterministic Differential Fuzzing Across Multi-Column Predicates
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
fn zonemap_deterministic_differential_fuzz_multicolumn_predicates() -> Result<(), String> {
    let mut rng = XorShift64(0x5EED_6804_1310_BEEF);
    let lengths = [7u32, 64, 1024, 1025, 2500];
    let cmp_ops = [Opcode::CmpGt, Opcode::CmpLt, Opcode::CmpEq];
    let red_ops = [Opcode::ReduceSum, Opcode::ReduceMax, Opcode::ReduceMin];
    let mut total_pruned_tiles = 0usize;

    for case in 0..120usize {
        let n = *lengths.get(rng.next_usize(lengths.len())).unwrap_or(&1025);
        let use_or = (rng.next_u64() & 1) == 1;
        let use_cross_col = (rng.next_u64() & 3) == 0;
        let op0 = *cmp_ops
            .get(rng.next_usize(cmp_ops.len()))
            .unwrap_or(&Opcode::CmpGt);
        let op1 = *cmp_ops
            .get(rng.next_usize(cmp_ops.len()))
            .unwrap_or(&Opcode::CmpLt);
        let red_op = *red_ops
            .get(rng.next_usize(red_ops.len()))
            .unwrap_or(&Opcode::ReduceSum);
        let sched = ScheduleHint::fused_simd(1);

        let mut b = SymbolicGraphBuilder::new(CAP_NONE);
        let a0 = b.add_arena(n, TypeLane::F64X8, false);
        let a1 = b.add_arena(n, TypeLane::F64X8, false);
        let a2 = b.add_arena(n, TypeLane::F64X8, false);
        let _ = b.emit_arena_input("$c0", a0, 1, sched);
        let _ = b.emit_arena_input("$c1", a1, 1, sched);
        let _ = b.emit_arena_input("$v", a2, 1, sched);

        let t0 = f64::from(i32::try_from(rng.next_usize(40)).unwrap_or(10) - 10);
        let t1 = f64::from(i32::try_from(rng.next_usize(40)).unwrap_or(10) - 10);
        let _ = b.emit_const_f64("$t0", t0, sched);
        let _ = b.emit_const_f64("$t1", t1, sched);

        if use_cross_col {
            let _ = b.emit_binary_op("$m0", op0, TypeLane::MASKX8, "$c0", "$c1", sched);
        } else {
            let _ = b.emit_binary_op("$m0", op0, TypeLane::MASKX8, "$c0", "$t0", sched);
        }
        let _ = b.emit_binary_op("$m1", op1, TypeLane::MASKX8, "$c1", "$t1", sched);
        let logic_op = if use_or {
            Opcode::MaskOr
        } else {
            Opcode::MaskAnd
        };
        let _ = b.emit_binary_op("$m", logic_op, TypeLane::MASKX8, "$m0", "$m1", sched);
        let _ = b.emit_binary_op(
            "$sel",
            Opcode::SelectZero,
            TypeLane::F64X8,
            "$m",
            "$v",
            sched,
        );
        let _ = b.emit_unary_op("$out", red_op, TypeLane::F64_SCALAR, "$sel", sched);
        let prog = b.finish("$out").map_err(|e| e.to_string())?;
        let vp = VerifiedProgram::verify(prog.clone()).map_err(|e| e.to_string())?;

        // Generate clustered per-tile values with occasional NaNs to exercise both skip and active tiles.
        let num_tiles = (n as usize).div_ceil(L1_TILE_LEN);
        let mut c0 = Vec::with_capacity(n as usize);
        let mut c1 = Vec::with_capacity(n as usize);
        let mut v = Vec::with_capacity(n as usize);
        for t in 0..num_tiles {
            let base0 = f64::from(i32::try_from(rng.next_usize(50)).unwrap_or(0) - 15);
            let base1 = f64::from(i32::try_from(rng.next_usize(50)).unwrap_or(0) - 15);
            let inject_nan = (rng.next_u64() & 7) == 0;
            let start = t * L1_TILE_LEN;
            let end = (start + L1_TILE_LEN).min(n as usize);
            for i in start..end {
                let off = f64::from(i32::try_from(rng.next_usize(5)).unwrap_or(0));
                if inject_nan && i == start {
                    c0.push(f64::NAN);
                    c1.push(base1 + off);
                } else {
                    c0.push(base0 + off);
                    c1.push(base1 + off);
                }
                v.push(f64::from(i32::try_from(rng.next_usize(20)).unwrap_or(0) - 10) * 0.5);
            }
        }

        let zm0 = ArenaZoneMap::build(&c0);
        let zm1 = ArenaZoneMap::build(&c1);
        let mask_mode = rng.next_usize(3);
        let zms: Vec<Option<&ArenaZoneMap>> = match mask_mode {
            0 => vec![Some(&zm0), Some(&zm1)],
            1 => vec![Some(&zm0), None],
            _ => vec![None, Some(&zm1)],
        };

        total_pruned_tiles = total_pruned_tiles.saturating_add(vp.count_prunable_tiles(&zms));
        assert_all_tiers_match(
            &prog,
            &vp,
            &[&c0, &c1, &v],
            &zms,
            &format!("fuzz case={case} n={n} or={use_or} cross={use_cross_col}"),
        )?;
        let bloom0 = ArenaZoneMap::build_with_bloom(&c0);
        let bloom1 = ArenaZoneMap::build_with_bloom(&c1);
        let maps = [
            (mask_mode != 2).then_some(&bloom0),
            (mask_mode != 1).then_some(&bloom1),
        ];
        assert_all_tiers_match(
            &prog,
            &vp,
            &[&c0, &c1, &v],
            &maps,
            &format!("Bloom case={case}"),
        )?;
    }

    assert!(
        total_pruned_tiles > 0,
        "differential fuzz campaign must actually exercise tile pruning"
    );
    Ok(())
}

// ============================================================================
// AC-8: Signed-Zero ReduceMax, Corrupted/Inverted Bounds, Hybrid Masks & COUNT(*)
// ============================================================================

#[test]
fn zonemap_signed_zero_corrupted_bounds_hybrid_masks_and_count_star() -> Result<(), String> {
    let n = (L1_TILE_LEN * 2) as u32;
    let sched = ScheduleHint::fused_simd(1);

    // S1: ReduceMax signed-zero bit-exact parity:
    //     Tile 0 active with SelectZero(true, -0.0) -> acc = -0.0.
    //     Tile 1 skipped (all-false -> +0.0): active loop tests `0.0 > -0.0` (false), keeping -0.0.
    let mut b_sz = SymbolicGraphBuilder::new(CAP_NONE);
    let sza0 = b_sz.add_arena(n, TypeLane::F64X8, false);
    let sza1 = b_sz.add_arena(n, TypeLane::F64X8, false);
    let _ = b_sz.emit_arena_input("$k", sza0, 1, sched);
    let _ = b_sz.emit_arena_input("$v", sza1, 1, sched);
    let _ = b_sz.emit_const_f64("$thr", 50.0, sched);
    let _ = b_sz.emit_binary_op("$m", Opcode::CmpGt, TypeLane::MASKX8, "$k", "$thr", sched);
    let _ = b_sz.emit_binary_op(
        "$sel",
        Opcode::SelectZero,
        TypeLane::F64X8,
        "$m",
        "$v",
        sched,
    );
    let _ = b_sz.emit_unary_op(
        "$out",
        Opcode::ReduceMax,
        TypeLane::F64_SCALAR,
        "$sel",
        sched,
    );
    let prog_sz = b_sz.finish("$out").map_err(|e| e.to_string())?;
    let vp_sz = VerifiedProgram::verify(prog_sz.clone()).map_err(|e| e.to_string())?;

    let k_sz: Vec<f64> = (0..n as usize)
        .map(|i| if i < L1_TILE_LEN { 100.0 } else { 1.0 })
        .collect();
    let v_sz = vec![-0.0f64; n as usize];
    let zm_sz = ArenaZoneMap::build(&k_sz);
    assert_eq!(vp_sz.count_prunable_tiles(&[Some(&zm_sz)]), 1);
    assert_all_tiers_match(
        &prog_sz,
        &vp_sz,
        &[&k_sz, &v_sz],
        &[Some(&zm_sz)],
        "signed_zero_max",
    )?;

    // S2: Corrupted (NaN) and inverted (min > max, non-all-NaN) external bounds must fail closed
    //     on BOTH fast_predicated AND general multi-column pruning paths.
    let mut b_fast = SymbolicGraphBuilder::new(CAP_NONE);
    let fa0 = b_fast.add_arena(n, TypeLane::F64X8, false);
    let _ = b_fast.emit_arena_input("$x", fa0, 1, sched);
    let _ = b_fast.emit_const_f64("$thr", 50.0, sched);
    let _ = b_fast.emit_binary_op("$m", Opcode::CmpGt, TypeLane::MASKX8, "$x", "$thr", sched);
    let _ = b_fast.emit_binary_op(
        "$sel",
        Opcode::SelectZero,
        TypeLane::F64X8,
        "$m",
        "$x",
        sched,
    );
    let _ = b_fast.emit_unary_op(
        "$out",
        Opcode::ReduceSum,
        TypeLane::F64_SCALAR,
        "$sel",
        sched,
    );
    let prog_fast = b_fast.finish("$out").map_err(|e| e.to_string())?;
    let vp_fast = VerifiedProgram::verify(prog_fast.clone()).map_err(|e| e.to_string())?;

    let mut b_eq = SymbolicGraphBuilder::new(CAP_NONE);
    let ea0 = b_eq.add_arena(n, TypeLane::F64X8, false);
    let ea1 = b_eq.add_arena(n, TypeLane::F64X8, false);
    let _ = b_eq.emit_arena_input("$k", ea0, 1, sched);
    let _ = b_eq.emit_arena_input("$v", ea1, 1, sched);
    let _ = b_eq.emit_const_f64("$target", 30.0, sched);
    let _ = b_eq.emit_binary_op(
        "$m",
        Opcode::CmpEq,
        TypeLane::MASKX8,
        "$k",
        "$target",
        sched,
    );
    let _ = b_eq.emit_binary_op(
        "$sel",
        Opcode::SelectZero,
        TypeLane::F64X8,
        "$m",
        "$v",
        sched,
    );
    let _ = b_eq.emit_unary_op(
        "$out",
        Opcode::ReduceSum,
        TypeLane::F64_SCALAR,
        "$sel",
        sched,
    );
    let prog_eq = b_eq.finish("$out").map_err(|e| e.to_string())?;
    let vp_eq = VerifiedProgram::verify(prog_eq.clone()).map_err(|e| e.to_string())?;

    let data_hi = vec![100.0f64; n as usize];
    let data_30 = vec![30.0f64; n as usize];
    let nan_bound = ArenaZoneMap::from_tile_bounds(vec![(f64::NAN, 1.0), (1.0, f64::NAN)]);
    let inverted_bound = ArenaZoneMap::from_tile_bounds(vec![(50.0, 10.0), (80.0, 5.0)]);

    for (tag, bad_zm) in [
        ("nan_bound", &nan_bound),
        ("inverted_bound", &inverted_bound),
    ] {
        assert_eq!(
            vp_fast.count_prunable_tiles(&[Some(bad_zm)]),
            0,
            "fast {tag}"
        );
        assert_all_tiers_match(
            &prog_fast,
            &vp_fast,
            &[&data_hi],
            &[Some(bad_zm)],
            &format!("fast_{tag}"),
        )?;
        assert_eq!(vp_eq.count_prunable_tiles(&[Some(bad_zm)]), 0, "eq {tag}");
        assert_all_tiers_match(
            &prog_eq,
            &vp_eq,
            &[&data_30, &data_hi],
            &[Some(bad_zm)],
            &format!("eq_{tag}"),
        )?;
    }

    // S3: Hybrid MaskAnd(prunable, non-prunable) prunes via the known branch;
    //     Hybrid MaskOr(prunable, non-prunable) must fail closed (0 pruned tiles).
    for (name, is_or, expected_skips) in
        [("hybrid_and", false, 1usize), ("hybrid_or", true, 0usize)]
    {
        let mut bh = SymbolicGraphBuilder::new(CAP_NONE);
        let ha0 = bh.add_arena(n, TypeLane::F64X8, false);
        let ha1 = bh.add_arena(n, TypeLane::F64X8, false);
        let _ = bh.emit_arena_input("$a", ha0, 1, sched);
        let _ = bh.emit_arena_input("$b", ha1, 1, sched);
        let _ = bh.emit_const_f64("$t0", 50.0, sched);
        let _ = bh.emit_const_f64("$t1", 100.0, sched);
        let _ = bh.emit_binary_op(
            "$m_known",
            Opcode::CmpGt,
            TypeLane::MASKX8,
            "$a",
            "$t0",
            sched,
        );
        let _ = bh.emit_binary_op("$sum_ab", Opcode::Add, TypeLane::F64X8, "$a", "$b", sched);
        let _ = bh.emit_binary_op(
            "$m_unknown",
            Opcode::CmpGt,
            TypeLane::MASKX8,
            "$sum_ab",
            "$t1",
            sched,
        );
        let op = if is_or {
            Opcode::MaskOr
        } else {
            Opcode::MaskAnd
        };
        let _ = bh.emit_binary_op("$m", op, TypeLane::MASKX8, "$m_known", "$m_unknown", sched);
        let _ = bh.emit_binary_op(
            "$sel",
            Opcode::SelectZero,
            TypeLane::F64X8,
            "$m",
            "$b",
            sched,
        );
        let _ = bh.emit_unary_op(
            "$out",
            Opcode::ReduceSum,
            TypeLane::F64_SCALAR,
            "$sel",
            sched,
        );
        let p = bh.finish("$out").map_err(|e| e.to_string())?;
        let vp = VerifiedProgram::verify(p.clone()).map_err(|e| e.to_string())?;

        // Tile 0: a=10 (known fails), b=200 (a+b=210 > 100, unknown passes!)
        // Tile 1: a=80 (known passes), b=50 (a+b=130 > 100)
        let a_col: Vec<f64> = (0..n as usize)
            .map(|i| if i < L1_TILE_LEN { 10.0 } else { 80.0 })
            .collect();
        let b_col: Vec<f64> = (0..n as usize)
            .map(|i| if i < L1_TILE_LEN { 200.0 } else { 50.0 })
            .collect();
        let zm_a = ArenaZoneMap::build(&a_col);
        assert_eq!(
            vp.count_prunable_tiles(&[Some(&zm_a)]),
            expected_skips,
            "{name}"
        );
        assert_all_tiers_match(&p, &vp, &[&a_col, &b_col], &[Some(&zm_a)], name)?;
    }

    // S4: SQL COUNT(*) pattern: SelectZero(MaskAnd(CmpGt(c0, 50), CmpLt(c1, 10)), ConstF64(1.0)).
    let mut bc = SymbolicGraphBuilder::new(CAP_NONE);
    let ca0 = bc.add_arena(n, TypeLane::F64X8, false);
    let ca1 = bc.add_arena(n, TypeLane::F64X8, false);
    let _ = bc.emit_arena_input("$c0", ca0, 1, sched);
    let _ = bc.emit_arena_input("$c1", ca1, 1, sched);
    let _ = bc.emit_const_f64("$t0", 50.0, sched);
    let _ = bc.emit_const_f64("$t1", 10.0, sched);
    let _ = bc.emit_const_f64("$one", 1.0, sched);
    let _ = bc.emit_binary_op("$m0", Opcode::CmpGt, TypeLane::MASKX8, "$c0", "$t0", sched);
    let _ = bc.emit_binary_op("$m1", Opcode::CmpLt, TypeLane::MASKX8, "$c1", "$t1", sched);
    let _ = bc.emit_binary_op("$m", Opcode::MaskAnd, TypeLane::MASKX8, "$m0", "$m1", sched);
    let _ = bc.emit_binary_op(
        "$sel",
        Opcode::SelectZero,
        TypeLane::F64X8,
        "$m",
        "$one",
        sched,
    );
    let _ = bc.emit_unary_op(
        "$out",
        Opcode::ReduceSum,
        TypeLane::F64_SCALAR,
        "$sel",
        sched,
    );
    let prog_cnt = bc.finish("$out").map_err(|e| e.to_string())?;
    let vp_cnt = VerifiedProgram::verify(prog_cnt.clone()).map_err(|e| e.to_string())?;

    let c0_cnt: Vec<f64> = (0..n as usize)
        .map(|i| if i < L1_TILE_LEN { 10.0 } else { 75.0 })
        .collect();
    let c1_cnt: Vec<f64> = (0..n as usize)
        .map(|i| if i % 2 == 0 { 5.0 } else { 20.0 })
        .collect();
    let zm_c0 = ArenaZoneMap::build(&c0_cnt);
    let zm_c1 = ArenaZoneMap::build(&c1_cnt);
    assert_eq!(
        vp_cnt.count_prunable_tiles(&[Some(&zm_c0), Some(&zm_c1)]),
        1
    );
    assert_all_tiers_match(
        &prog_cnt,
        &vp_cnt,
        &[&c0_cnt, &c1_cnt],
        &[Some(&zm_c0), Some(&zm_c1)],
        "count_star",
    )?;
    Ok(())
}

#[test]
#[ignore = "Release 1M-row multi-column zone-map speedup measurement; run with cargo test --release zonemap_multicolumn_1m_release_speedup -- --ignored --nocapture"]
fn zonemap_multicolumn_1m_release_speedup() -> Result<(), String> {
    let n = 1_000_000u32;
    let sched = ScheduleHint::fused_simd(1);
    let mut b = SymbolicGraphBuilder::new(CAP_NONE);
    let a0 = b.add_arena(n, TypeLane::F64X8, false);
    let a1 = b.add_arena(n, TypeLane::F64X8, false);
    let a2 = b.add_arena(n, TypeLane::F64X8, false);
    let _ = b.emit_arena_input("$c0", a0, 1, sched);
    let _ = b.emit_arena_input("$c1", a1, 1, sched);
    let _ = b.emit_arena_input("$v", a2, 1, sched);
    let _ = b.emit_const_f64("$t0", 50.0, sched);
    let _ = b.emit_const_f64("$t1", 10.0, sched);
    let _ = b.emit_binary_op("$m0", Opcode::CmpGt, TypeLane::MASKX8, "$c0", "$t0", sched);
    let _ = b.emit_binary_op("$m1", Opcode::CmpLt, TypeLane::MASKX8, "$c1", "$t1", sched);
    let _ = b.emit_binary_op("$m", Opcode::MaskAnd, TypeLane::MASKX8, "$m0", "$m1", sched);
    let _ = b.emit_binary_op(
        "$sel",
        Opcode::SelectZero,
        TypeLane::F64X8,
        "$m",
        "$v",
        sched,
    );
    let _ = b.emit_unary_op(
        "$out",
        Opcode::ReduceSum,
        TypeLane::F64_SCALAR,
        "$sel",
        sched,
    );
    let prog = b.finish("$out").map_err(|e| e.to_string())?;
    let vp = VerifiedProgram::verify(prog).map_err(|e| e.to_string())?;

    // ~95% tiles skipped (only 1 of every 20 tiles matches both predicates).
    let c0: Vec<f64> = (0..n as usize)
        .map(|i| {
            if (i / L1_TILE_LEN).is_multiple_of(20) {
                80.0
            } else {
                10.0
            }
        })
        .collect();
    let c1: Vec<f64> = (0..n as usize)
        .map(|i| {
            if (i / L1_TILE_LEN).is_multiple_of(20) {
                5.0
            } else {
                25.0
            }
        })
        .collect();
    let v: Vec<f64> = (0..n as usize).map(|i| (i % 17) as f64 + 1.0).collect();
    let zm0 = ArenaZoneMap::build(&c0);
    let zm1 = ArenaZoneMap::build(&c1);
    let zms = [Some(&zm0), Some(&zm1)];
    let pruned = vp.count_prunable_tiles(&zms);
    let total_tiles = (n as usize).div_ceil(L1_TILE_LEN);

    // Warmup + median over 21 iterations.
    let ref_rep = vp
        .execute_tier2(&[&c0, &c1, &v])
        .map_err(|e| e.to_string())?;
    let act_rep = vp
        .execute_tier2_with_zonemaps(&[&c0, &c1, &v], &zms)
        .map_err(|e| e.to_string())?;
    assert_runtime_value_bit_exact(&act_rep.output, &ref_rep.output, "1m_bench");

    let mut no_zm_ns = Vec::with_capacity(21);
    let mut with_zm_ns = Vec::with_capacity(21);
    for _ in 0..21 {
        let r0 = vp
            .execute_tier2(&[&c0, &c1, &v])
            .map_err(|e| e.to_string())?;
        let r1 = vp
            .execute_tier2_with_zonemaps(&[&c0, &c1, &v], &zms)
            .map_err(|e| e.to_string())?;
        no_zm_ns.push(r0.telemetry.exec_ns);
        with_zm_ns.push(r1.telemetry.exec_ns);
    }
    no_zm_ns.sort_unstable();
    with_zm_ns.sort_unstable();
    let med_no = no_zm_ns.get(10).copied().unwrap_or(1);
    let med_zm = with_zm_ns.get(10).copied().unwrap_or(1).max(1);
    let speedup = (med_no as f64) / (med_zm as f64);
    eprintln!(
        "1M-row MaskAnd ({pruned}/{total_tiles} tiles pruned): no_zm={med_no}ns, with_zm={med_zm}ns, speedup={speedup:.2}x"
    );
    assert!(pruned >= 900, "expected >= 900 pruned tiles, got {pruned}");
    assert!(
        med_zm < med_no,
        "expected zone-map execution ({med_zm}ns) faster than full scan ({med_no}ns)"
    );
    Ok(())
}

// Count matching rows so an erroneous skip is observable even for signed zero.
fn count_eq_program(
    n: u32,
    key: f64,
    const_lhs: bool,
    window: Option<(u32, u32)>,
    sched: ScheduleHint,
) -> Result<RulProgram, crate::transpiler::TranspileError> {
    let mut b = SymbolicGraphBuilder::new(CAP_NONE);
    let arena = b.add_arena(n, TypeLane::F64X8, false);
    b.emit_arena_input("$raw", arena, 1, sched)?;
    let col = if let Some((bound_lo, bound_hi)) = window {
        let proof = b.add_proof(ProofEntry {
            rule_kind: ProofRuleKind::SliceBounds,
            target_arena: 0,
            bound_lo,
            bound_hi,
            witness_node: 0,
        });
        b.emit_slice("$slice", "$raw", proof, sched)?;
        "$slice"
    } else {
        "$raw"
    };
    b.emit_const_f64("$key", key, sched)?;
    b.emit_const_f64("$one", 1.0, sched)?;
    let (lhs, rhs) = if const_lhs {
        ("$key", col)
    } else {
        (col, "$key")
    };
    b.emit_binary_op("$mask", Opcode::CmpEq, TypeLane::MASKX8, lhs, rhs, sched)?;
    b.emit_binary_op(
        "$sel",
        Opcode::SelectZero,
        TypeLane::F64X8,
        "$mask",
        "$one",
        sched,
    )?;
    b.emit_unary_op(
        "$out",
        Opcode::ReduceSum,
        TypeLane::F64_SCALAR,
        "$sel",
        sched,
    )?;
    b.finish("$out")
}

#[test]
fn zonemap_bloom_ieee_equality_and_both_operand_orders() -> Result<(), String> {
    let mut keys = Vec::new();
    for pair in [
        [-4.0, 4.0],
        [-0.0, f64::NAN],
        [f64::NAN; 2],
        [f64::NEG_INFINITY, f64::INFINITY],
    ] {
        keys.extend(pair.into_iter().cycle().take(L1_TILE_LEN));
    }
    keys.extend([0.0; 7]);
    let plain = ArenaZoneMap::build(&keys);
    let bloom = ArenaZoneMap::build_with_bloom(&keys);
    assert_eq!(plain.tile_bounds, bloom.tile_bounds);
    assert_eq!(bloom, ArenaZoneMap::build_with_bloom(&keys));
    for i in 0..5 {
        assert_eq!(plain.tile_has_nan(i), bloom.tile_has_nan(i));
    }
    for (key, bounds_skips, bloom_skips) in [
        (0.0, 1, 3),
        (-0.0, 1, 3),
        (f64::NAN, 5, 5),
        (f64::NEG_INFINITY, 4, 4),
        (f64::INFINITY, 4, 4),
    ] {
        for lhs in [false, true] {
            let prog = count_eq_program(
                keys.len() as u32,
                key,
                lhs,
                None,
                ScheduleHint::fused_simd(1),
            )
            .map_err(|e| e.to_string())?;
            let vp = VerifiedProgram::verify(prog.clone()).map_err(|e| e.to_string())?;
            let ctx = format!("key={key:?} const_lhs={lhs}");
            assert_eq!(
                vp.count_prunable_tiles(&[Some(&plain)]),
                bounds_skips,
                "{ctx}"
            );
            assert_eq!(
                vp.count_prunable_tiles(&[Some(&bloom)]),
                bloom_skips,
                "{ctx}"
            );
            assert_all_tiers_match(&prog, &vp, &[&keys], &[Some(&bloom)], &ctx)?;
            let rep = vp
                .execute_tier2_with_zonemap(&[&keys], Some(&bloom))
                .map_err(|e| e.to_string())?;
            let expected = keys.iter().filter(|&&x| x == key).count() as f64;
            assert_runtime_value_bit_exact(&rep.output, &RuntimeValue::Scalar(expected), &ctx);
        }
    }
    Ok(())
}

#[test]
fn zonemap_bloom_unaligned_slice_needs_every_block() -> Result<(), String> {
    // Execution tiles span blocks (0,1), (1,2), (2,3). Only the middle can skip.
    let keys: Vec<_> = (0..4096)
        .map(|i| match i {
            700 | 3456 => 0.0,
            _ if i % 2 == 0 => -4.0,
            _ => 4.0,
        })
        .collect();
    let prog = count_eq_program(
        4096,
        0.0,
        false,
        Some((500, 3520)),
        ScheduleHint::fused_simd(1),
    )
    .map_err(|e| e.to_string())?;
    let vp = VerifiedProgram::verify(prog.clone()).map_err(|e| e.to_string())?;
    let bloom = ArenaZoneMap::build_with_bloom(&keys);
    // The partial last block is missing the second hit, even though it has bounds.
    let partial = ArenaZoneMap::build_with_bloom(keys.get(..3456).ok_or("short fixture")?);
    let mut truncated = bloom.clone();
    truncated.tile_bounds.truncate(2);
    let mut invalid = bloom.clone();
    *invalid.tile_bounds.get_mut(1).ok_or("missing block")? = (2.0, -2.0);
    for (zm, skips, ctx) in [
        (&bloom, 1, "both sides"),
        (&partial, 1, "short final block"),
        (&truncated, 0, "missing bounds"),
        (&invalid, 0, "corrupt bounds"),
        (
            &ArenaZoneMap::from_tile_bounds(bloom.tile_bounds.clone()),
            0,
            "external bounds",
        ),
        (
            &ArenaZoneMap::from_tile_bounds_no_nan(bloom.tile_bounds.clone()),
            0,
            "external clean bounds",
        ),
    ] {
        assert_eq!(vp.count_prunable_tiles(&[Some(zm)]), skips, "{ctx}");
        assert_all_tiers_match(&prog, &vp, &[&keys], &[Some(zm)], ctx)?;
    }
    Ok(())
}

// Every block spans [0, 2048]. Only every twentieth block contains the odd key 63.
fn sparse_point_keys(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| {
            let tile = i / L1_TILE_LEN;
            match i % L1_TILE_LEN {
                0 => 0.0,
                1 => 2048.0,
                2 if tile.is_multiple_of(20) => 63.0,
                _ => (2 * ((i % 32 * 17 + tile) % 1024)) as f64,
            }
        })
        .collect()
}

#[test]
fn zonemap_bloom_multicore_and_saturated_blocks() -> Result<(), String> {
    let mut keys = sparse_point_keys(40 * L1_TILE_LEN);
    // A dense block without the key can pass both bit tests. The exact
    // comparison must still execute on every possible match.
    keys.extend((0..1024).map(|i| f64::from(i) + 0.5));
    let sched = ScheduleHint {
        fusion_group: 1,
        policy: ExecPolicy::MultiCore,
    };
    let prog =
        count_eq_program(keys.len() as u32, 63.0, false, None, sched).map_err(|e| e.to_string())?;
    let vp = VerifiedProgram::verify(prog.clone()).map_err(|e| e.to_string())?;
    let plain = ArenaZoneMap::build(&keys);
    let bloom = ArenaZoneMap::build_with_bloom(&keys);
    assert_eq!(vp.count_prunable_tiles(&[Some(&plain)]), 0);
    let skips = vp.count_prunable_tiles(&[Some(&bloom)]);
    assert!((30..=38).contains(&skips), "unexpected skips: {skips}");
    assert_all_tiers_match(&prog, &vp, &[&keys], &[Some(&bloom)], "multicore")?;
    let rep = vp
        .execute_tier2_with_zonemap(&[&keys], Some(&bloom))
        .map_err(|e| e.to_string())?;
    assert_runtime_value_bit_exact(&rep.output, &RuntimeValue::Scalar(2.0), "two hits");

    // Standalone AOT has no zone maps and provides an independent exact scan.
    let base = std::env::temp_dir().join(format!("rul_bloom_{}", std::process::id()));
    let exe = base.with_extension(crate::aot::AotTarget::host().executable_extension());
    let data = base.with_extension("bin");
    crate::aot::compile_rl_to_executable(&prog, &exe).map_err(|e| e.to_string())?;
    crate::aot::write_arena_data_file(&data, &[&keys]).map_err(|e| e.to_string())?;
    let aot = crate::aot::run_compiled_executable(&exe, &data);
    let _ = std::fs::remove_file(exe);
    let _ = std::fs::remove_file(data);
    assert_eq!(aot.map_err(|e| e.to_string())?, 2.0);
    Ok(())
}

#[test]
#[ignore = "manual release measurement of build cost and repeated point lookups"]
fn zonemap_bloom_1m() -> Result<(), String> {
    use std::time::Instant;
    let keys = sparse_point_keys(1_000_000);
    let prog = count_eq_program(
        keys.len() as u32,
        63.0,
        false,
        None,
        ScheduleHint::fused_simd(1),
    )
    .map_err(|e| e.to_string())?;
    let vp = VerifiedProgram::verify(prog).map_err(|e| e.to_string())?;
    let total = keys.len().div_ceil(L1_TILE_LEN);
    let measure = |name: &str, build: fn(&[f64]) -> ArenaZoneMap| -> Result<usize, String> {
        let zm = build(&keys);
        let skips = vp.count_prunable_tiles(&[Some(&zm)]);
        let query = || {
            vp.execute_tier2_with_zonemap(&[&keys], Some(&zm))
                .map_err(|e| e.to_string())
        };
        let warm = query()?;
        assert_runtime_value_bit_exact(
            &warm.output,
            &RuntimeValue::Scalar(49.0),
            "1m point lookup",
        );
        let mut build_ns = [0; 21];
        let mut query_ns = [0; 21];
        for ns in &mut build_ns {
            let start = Instant::now();
            let map = std::hint::black_box(build(&keys));
            *ns = start.elapsed().as_nanos();
            drop(map);
        }
        for ns in &mut query_ns {
            let rep = query()?;
            assert_runtime_value_bit_exact(&rep.output, &warm.output, "repeat lookup");
            *ns = rep.telemetry.exec_ns;
        }
        build_ns.sort_unstable();
        query_ns.sort_unstable();
        let build_med = build_ns.get(10).ok_or("missing build median")?;
        let query_med = query_ns.get(10).ok_or("missing query median")?;
        eprintln!("1M CmpEq {name}, median of 21: build={build_med}ns query={query_med}ns skipped={skips}/{total}");
        Ok(skips)
    };
    assert_eq!(measure("min/max", ArenaZoneMap::build)?, 0);
    let skips = measure("Bloom", ArenaZoneMap::build_with_bloom)?;
    assert!((800..=total - 49).contains(&skips));
    Ok(())
}
