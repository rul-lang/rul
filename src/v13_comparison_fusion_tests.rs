//! Regression, IEEE-754 soundness, differential, provider, and concurrency tests for
//! Discussion #68 `L1TilePlan` comparison fusion (`>=`/`<=` via `MaskOr(CmpGt|CmpLt, CmpEq)`,
//! `CmpLt`, and reversed constant-on-LHS operand orders) with zero new opcodes and zero `.rl`
//! wire changes:
//! - AC-1: `comparison_fusion_gt_ge_lt_le_and_reversed_orders_match_all_tiers`
//! - AC-2: `comparison_fusion_non_matching_or_mismatched_patterns_fall_back_soundly`
//! - AC-3: `comparison_fusion_ieee754_nan_inf_signed_zero_and_all_nan_tile_soundness`
//! - AC-4: `comparison_fusion_corrupted_bounds_and_unknown_nan_bounds_fail_safe`
//! - AC-5: `comparison_fusion_skips_pruned_tiles_in_tile_decode_provider`
//! - AC-6: `comparison_fusion_all_value_exprs_and_multicore_concurrent_reuse`
//! - AC-7: `comparison_fusion_seeded_differential_fuzz_unaligned_lengths`
//! - AC-8 (manual): `comparison_fusion_1m_release_speedup` (`#[ignore]`)
//!
//! Tile-fold parity (#134):
//! - `tile_fold_parity_zoned_unzoned_provider_on_heavy_cancellation`
//! - `tile_fold_parity_ieee754_specials_and_unaligned_lengths`
//! - `tile_fold_parity_multicore_zoned_and_unzoned`

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use crate::bytecode::{ExecPolicy, Opcode, RulProgram, ScheduleHint, TypeLane, CAP_NONE};
use crate::engine::{
    execute_tier0_interpreter, execute_tier1_stencil, execute_tier2_fused,
    execute_tier2_with_zonemaps, ArenaZoneMap, RuntimeValue, TileDecodeError, TileDecodeProvider,
    VerifiedProgram, L1_TILE_LEN,
};
use crate::transpiler::SymbolicGraphBuilder;

#[derive(Debug, Clone, Copy)]
enum CmpKind {
    Gt,
    Ge,
    Lt,
    Le,
}

#[derive(Debug, Clone, Copy)]
enum ValKind {
    Identity,
    Square,
    MulConst(f64),
    DivConst(f64),
    AddConst(f64),
}

fn assert_scalar_bit_exact(actual: &RuntimeValue, expected: &RuntimeValue, ctx: &str) {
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

    assert_scalar_bit_exact(&act_t2.output, &ref_t0.output, &format!("{ctx} t2 vs t0"));
    assert_scalar_bit_exact(&act_t2.output, &ref_t1.output, &format!("{ctx} t2 vs t1"));
    assert_scalar_bit_exact(
        &act_t2.output,
        &ref_t2.output,
        &format!("{ctx} t2 vs t2_nozm"),
    );
    assert_scalar_bit_exact(
        &act_vp.output,
        &ref_t2.output,
        &format!("{ctx} vp vs t2_nozm"),
    );
    assert_eq!(act_vp.telemetry.verify_ns, 0, "{ctx}: verify_ns must be 0");
    assert_eq!(
        act_t2.telemetry.intermediate_bytes_allocated, 0,
        "{ctx}: zero intermediate bytes"
    );
    Ok(())
}

#[derive(Debug, Clone, Copy)]
struct CmpProgSpec {
    len: u32,
    arena_count: usize,
    target_arena: usize,
    kind: CmpKind,
    val_kind: ValKind,
    cmp_thr: f64,
    eq_thr: f64,
    const_on_lhs: bool,
    eq_first_in_or: bool,
}

fn build_cmp_program(spec: CmpProgSpec) -> Result<RulProgram, String> {
    let CmpProgSpec {
        len,
        arena_count,
        target_arena,
        kind,
        val_kind,
        cmp_thr,
        eq_thr,
        const_on_lhs,
        eq_first_in_or,
    } = spec;
    let sched = ScheduleHint::fused_simd(1);
    let mut b = SymbolicGraphBuilder::new(CAP_NONE);
    let mut target_handle = 0u32;
    for i in 0..arena_count {
        let h = b.add_arena(len, TypeLane::F64X8, false);
        if i == target_arena {
            target_handle = h;
        }
    }
    let _ = b.emit_arena_input("$x", target_handle, 1, sched);
    let _ = b.emit_const_f64("$thr", cmp_thr, sched);

    let emit_cmp = |builder: &mut SymbolicGraphBuilder, name: &str, op: Opcode, thr_name: &str| {
        if const_on_lhs {
            let _ = builder.emit_binary_op(name, op, TypeLane::MASKX8, thr_name, "$x", sched);
        } else {
            let _ = builder.emit_binary_op(name, op, TypeLane::MASKX8, "$x", thr_name, sched);
        }
    };

    match kind {
        CmpKind::Gt => emit_cmp(&mut b, "$m", Opcode::CmpGt, "$thr"),
        CmpKind::Lt => emit_cmp(&mut b, "$m", Opcode::CmpLt, "$thr"),
        CmpKind::Ge | CmpKind::Le => {
            let main_op = if matches!(kind, CmpKind::Ge) {
                Opcode::CmpGt
            } else {
                Opcode::CmpLt
            };
            let _ = b.emit_const_f64("$eq_thr", eq_thr, sched);
            emit_cmp(&mut b, "$m_main", main_op, "$thr");
            emit_cmp(&mut b, "$m_eq", Opcode::CmpEq, "$eq_thr");
            if eq_first_in_or {
                let _ = b.emit_binary_op(
                    "$m",
                    Opcode::MaskOr,
                    TypeLane::MASKX8,
                    "$m_eq",
                    "$m_main",
                    sched,
                );
            } else {
                let _ = b.emit_binary_op(
                    "$m",
                    Opcode::MaskOr,
                    TypeLane::MASKX8,
                    "$m_main",
                    "$m_eq",
                    sched,
                );
            }
        }
    }

    let val_name = match val_kind {
        ValKind::Identity => "$x",
        ValKind::Square => {
            let _ = b.emit_binary_op("$v", Opcode::Mul, TypeLane::F64X8, "$x", "$x", sched);
            "$v"
        }
        ValKind::MulConst(k) => {
            let _ = b.emit_const_f64("$k", k, sched);
            let _ = b.emit_binary_op("$v", Opcode::Mul, TypeLane::F64X8, "$x", "$k", sched);
            "$v"
        }
        ValKind::DivConst(k) => {
            let _ = b.emit_const_f64("$k", k, sched);
            let _ = b.emit_binary_op("$v", Opcode::Div, TypeLane::F64X8, "$x", "$k", sched);
            "$v"
        }
        ValKind::AddConst(k) => {
            let _ = b.emit_const_f64("$k", k, sched);
            let _ = b.emit_binary_op("$v", Opcode::Add, TypeLane::F64X8, "$x", "$k", sched);
            "$v"
        }
    };

    let _ = b.emit_binary_op(
        "$sel",
        Opcode::SelectZero,
        TypeLane::F64X8,
        "$m",
        val_name,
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

struct CountingProvider {
    data: Vec<f64>,
    decoded_tiles: AtomicUsize,
}

impl TileDecodeProvider for CountingProvider {
    fn decode_tile(
        &self,
        _arena_id: usize,
        tile_start: usize,
        out: &mut [f64],
    ) -> Result<(), TileDecodeError> {
        self.decoded_tiles.fetch_add(1, Ordering::Relaxed);
        let end = tile_start.saturating_add(out.len());
        let src = self
            .data
            .get(tile_start..end)
            .ok_or_else(|| TileDecodeError::new("tile out of bounds"))?;
        out.copy_from_slice(src);
        Ok(())
    }
}

// ============================================================================
// AC-1: All 4 Comparison Shapes + Reversed Operand / MaskOr Orders
// ============================================================================

#[test]
fn comparison_fusion_gt_ge_lt_le_and_reversed_orders_match_all_tiers() -> Result<(), String> {
    let tiles = 4usize;
    let n = tiles * L1_TILE_LEN;
    let len_u32 = u32::try_from(n).map_err(|e| e.to_string())?;
    let mut x = vec![0.0f64; n];
    for tile in 0..tiles {
        let base = tile * L1_TILE_LEN;
        let fill = match tile {
            0 => 5.0,
            1 => 10.0,
            2 => 20.0,
            _ => 50.0,
        };
        if let Some(dst) = x.get_mut(base..base + L1_TILE_LEN) {
            dst.fill(fill);
        }
    }
    let dummy = vec![0.0f64; n];
    let zm_x = ArenaZoneMap::build(&x);

    // (kind, const_lhs, eq_first, expected_skips_at_10)
    // With const_on_lhs=true, `10 > x` == `x < 10` (skips tiles 1, 2, 3), etc.
    let cases = [
        (CmpKind::Gt, false, false, 2usize), // x > 10: skips 5, 10
        (CmpKind::Ge, false, false, 1),      // x >= 10: skips 5
        (CmpKind::Ge, false, true, 1),       // (x == 10) || (x > 10): skips 5
        (CmpKind::Lt, false, false, 3),      // x < 10: skips 10, 20, 50
        (CmpKind::Le, false, false, 2),      // x <= 10: skips 20, 50
        (CmpKind::Le, false, true, 2),       // (x == 10) || (x < 10): skips 20, 50
        (CmpKind::Gt, true, false, 3),       // 10 > x (== x < 10): skips 10, 20, 50
        (CmpKind::Ge, true, false, 2),       // 10 >= x (== x <= 10): skips 20, 50
        (CmpKind::Lt, true, true, 2),        // 10 < x (== x > 10): skips 5, 10
        (CmpKind::Le, true, true, 1),        // 10 <= x (== x >= 10): skips 5
    ];

    for (idx, (kind, const_lhs, eq_first, expected_skips)) in cases.into_iter().enumerate() {
        let target_arena = idx % 2;
        let prog = build_cmp_program(CmpProgSpec {
            len: len_u32,
            arena_count: 2,
            target_arena,
            kind,
            val_kind: ValKind::Square,
            cmp_thr: 10.0,
            eq_thr: 10.0,
            const_on_lhs: const_lhs,
            eq_first_in_or: eq_first,
        })?;
        let vp = VerifiedProgram::verify(prog.clone()).map_err(|e| e.to_string())?;
        let (inputs, zms): ([&[f64]; 2], [Option<&ArenaZoneMap>; 2]) = if target_arena == 0 {
            ([&x, &dummy], [Some(&zm_x), None])
        } else {
            ([&dummy, &x], [None, Some(&zm_x)])
        };
        assert_eq!(
            vp.count_prunable_tiles(&zms),
            expected_skips,
            "case {idx} ({kind:?}, const_lhs={const_lhs}, eq_first={eq_first})"
        );
        assert_all_tiers_match(&prog, &vp, &inputs, &zms, &format!("ac1_{idx}"))?;
    }
    Ok(())
}

// ============================================================================
// AC-2: Non-Matching / Mismatched Patterns Fall Back Soundly
// ============================================================================

#[test]
fn comparison_fusion_non_matching_or_mismatched_patterns_fall_back_soundly() -> Result<(), String> {
    let n = L1_TILE_LEN * 3;
    let len_u32 = u32::try_from(n).map_err(|e| e.to_string())?;
    let x: Vec<f64> = (0..n).map(|i| (i / L1_TILE_LEN) as f64 * 10.0).collect();
    let y: Vec<f64> = vec![7.0; n];
    let zm_x = ArenaZoneMap::build(&x);
    let zm_y = ArenaZoneMap::build(&y);

    // 1. Mismatched thresholds: (x > 20.0) || (x == 10.0) — must stay exact!
    let p_mismatch_thr = build_cmp_program(CmpProgSpec {
        len: len_u32,
        arena_count: 1,
        target_arena: 0,
        kind: CmpKind::Ge,
        val_kind: ValKind::Identity,
        cmp_thr: 20.0,
        eq_thr: 10.0,
        const_on_lhs: false,
        eq_first_in_or: false,
    })?;
    let vp_mt = VerifiedProgram::verify(p_mismatch_thr.clone()).map_err(|e| e.to_string())?;
    assert_eq!(vp_mt.count_prunable_tiles(&[Some(&zm_x)]), 2); // tiles 0 (0.0) and 2 (20.0) skip; tile 1 (10.0) stays
    assert_all_tiers_match(
        &p_mismatch_thr,
        &vp_mt,
        &[&x],
        &[Some(&zm_x)],
        "mismatch_thr",
    )?;

    // 2. Different arenas inside MaskOr: (x > 10.0) || (y == 10.0)
    let sched = ScheduleHint::fused_simd(1);
    let mut b = SymbolicGraphBuilder::new(CAP_NONE);
    let ax = b.add_arena(len_u32, TypeLane::F64X8, false);
    let ay = b.add_arena(len_u32, TypeLane::F64X8, false);
    let _ = b.emit_arena_input("$x", ax, 1, sched);
    let _ = b.emit_arena_input("$y", ay, 1, sched);
    let _ = b.emit_const_f64("$t", 10.0, sched);
    let _ = b.emit_binary_op("$mg", Opcode::CmpGt, TypeLane::MASKX8, "$x", "$t", sched);
    let _ = b.emit_binary_op("$me", Opcode::CmpEq, TypeLane::MASKX8, "$y", "$t", sched);
    let _ = b.emit_binary_op("$m", Opcode::MaskOr, TypeLane::MASKX8, "$mg", "$me", sched);
    let _ = b.emit_binary_op("$s", Opcode::SelectZero, TypeLane::F64X8, "$m", "$x", sched);
    let _ = b.emit_unary_op("$out", Opcode::ReduceSum, TypeLane::F64_SCALAR, "$s", sched);
    let p_diff_arena = b.finish("$out").map_err(|e| e.to_string())?;
    let vp_da = VerifiedProgram::verify(p_diff_arena.clone()).map_err(|e| e.to_string())?;
    assert_eq!(vp_da.count_prunable_tiles(&[Some(&zm_x), Some(&zm_y)]), 2);
    assert_all_tiers_match(
        &p_diff_arena,
        &vp_da,
        &[&x, &y],
        &[Some(&zm_x), Some(&zm_y)],
        "diff_arena",
    )?;
    Ok(())
}

// ============================================================================
// AC-3: IEEE-754 NaN, All-NaN, +/-Inf, +/-0.0 Soundness
// ============================================================================

#[test]
fn comparison_fusion_ieee754_nan_inf_signed_zero_and_all_nan_tile_soundness() -> Result<(), String>
{
    let tiles = 6usize;
    let n = tiles * L1_TILE_LEN;
    let len_u32 = u32::try_from(n).map_err(|e| e.to_string())?;
    let mut x = vec![0.0f64; n];
    // Tile 0: all NaN -> sentinel (+inf, -inf) must skip even for threshold = +/-inf!
    if let Some(d) = x.get_mut(0..L1_TILE_LEN) {
        d.fill(f64::NAN);
    }
    // Tile 1: 100.0 with a single NaN -> must NEVER take all-pass shortcut!
    if let Some(d) = x.get_mut(L1_TILE_LEN..2 * L1_TILE_LEN) {
        d.fill(100.0);
        if let Some(slot) = d.get_mut(9) {
            *slot = f64::NAN;
        }
    }
    // Tile 2: -inf
    if let Some(d) = x.get_mut(2 * L1_TILE_LEN..3 * L1_TILE_LEN) {
        d.fill(f64::NEG_INFINITY);
    }
    // Tile 3: alternating -0.0 and +0.0
    if let Some(d) = x.get_mut(3 * L1_TILE_LEN..4 * L1_TILE_LEN) {
        for (i, slot) in d.iter_mut().enumerate() {
            *slot = if i % 2 == 0 { -0.0 } else { 0.0 };
        }
    }
    // Tile 4: +inf
    if let Some(d) = x.get_mut(4 * L1_TILE_LEN..5 * L1_TILE_LEN) {
        d.fill(f64::INFINITY);
    }
    // Tile 5: subnormal positive
    if let Some(d) = x.get_mut(5 * L1_TILE_LEN..6 * L1_TILE_LEN) {
        d.fill(f64::from_bits(1));
    }

    let zm = ArenaZoneMap::build(&x);
    let thresholds = [f64::NEG_INFINITY, -0.0, 0.0, f64::INFINITY, f64::NAN];
    for (ti, &thr) in thresholds.iter().enumerate() {
        for kind in [CmpKind::Gt, CmpKind::Ge, CmpKind::Lt, CmpKind::Le] {
            let eq_thr = if thr == -0.0 { 0.0 } else { thr };
            let prog = build_cmp_program(CmpProgSpec {
                len: len_u32,
                arena_count: 1,
                target_arena: 0,
                kind,
                val_kind: ValKind::Identity,
                cmp_thr: thr,
                eq_thr,
                const_on_lhs: false,
                eq_first_in_or: false,
            })?;
            let vp = VerifiedProgram::verify(prog.clone()).map_err(|e| e.to_string())?;
            if thr.is_nan() {
                assert_eq!(vp.count_prunable_tiles(&[Some(&zm)]), tiles);
            } else {
                // Tile 0 (all NaN) must always be skippable.
                assert!(
                    vp.count_prunable_tiles(&[Some(&zm)]) >= 1,
                    "all-NaN tile must skip for {kind:?} thr={thr}"
                );
            }
            assert_all_tiers_match(
                &prog,
                &vp,
                &[&x],
                &[Some(&zm)],
                &format!("ieee_{ti}_{kind:?}"),
            )?;
        }
    }
    Ok(())
}

// ============================================================================
// AC-4: Corrupted / Unknown-NaN External Zone-Map Bounds Fail Safe
// ============================================================================

#[test]
fn comparison_fusion_corrupted_bounds_and_unknown_nan_bounds_fail_safe() -> Result<(), String> {
    let n = L1_TILE_LEN * 2;
    let len_u32 = u32::try_from(n).map_err(|e| e.to_string())?;
    let mut x = vec![50.0f64; n];
    if let Some(s) = x.get_mut(11) {
        *s = f64::NAN;
    }

    // Corrupted bounds (NaN / inverted non-sentinel) must skip 0 tiles and stay exact.
    let zm_bad = ArenaZoneMap::from_tile_bounds(vec![(f64::NAN, 1.0), (20.0, 5.0)]);
    // Unknown-NaN bounds covering [50, 50] must NOT take all-pass shortcut on NaN tile 0.
    let zm_unknown = ArenaZoneMap::from_tile_bounds(vec![(50.0, 50.0), (50.0, 50.0)]);

    for kind in [CmpKind::Ge, CmpKind::Le] {
        let thr = if matches!(kind, CmpKind::Ge) {
            10.0
        } else {
            100.0
        };
        let prog = build_cmp_program(CmpProgSpec {
            len: len_u32,
            arena_count: 1,
            target_arena: 0,
            kind,
            val_kind: ValKind::Square,
            cmp_thr: thr,
            eq_thr: thr,
            const_on_lhs: false,
            eq_first_in_or: false,
        })?;
        let vp = VerifiedProgram::verify(prog.clone()).map_err(|e| e.to_string())?;
        assert_eq!(vp.count_prunable_tiles(&[Some(&zm_bad)]), 0);
        assert_all_tiers_match(&prog, &vp, &[&x], &[Some(&zm_bad)], "bad_zm")?;
        assert_all_tiers_match(&prog, &vp, &[&x], &[Some(&zm_unknown)], "unknown_nan_zm")?;
    }
    Ok(())
}

// ============================================================================
// AC-5: TileDecodeProvider Skips Pruned Tiles Strictly Before Decode
// ============================================================================

#[test]
fn comparison_fusion_skips_pruned_tiles_in_tile_decode_provider() -> Result<(), String> {
    let tiles = 4usize;
    let n = tiles * L1_TILE_LEN;
    let len_u32 = u32::try_from(n).map_err(|e| e.to_string())?;
    let mut x = vec![0.0f64; n];
    for tile in 0..tiles {
        let base = tile * L1_TILE_LEN;
        let fill = match tile {
            0 => 5.0,
            1 => 10.0,
            2 => 20.0,
            _ => 50.0,
        };
        if let Some(d) = x.get_mut(base..base + L1_TILE_LEN) {
            d.fill(fill);
        }
    }
    let zm = ArenaZoneMap::build(&x);
    let empty: [f64; 0] = [];

    for (kind, expected_decoded) in [
        (CmpKind::Ge, 3usize), // tile 0 (5.0) pruned
        (CmpKind::Le, 2),      // tiles 2 (20.0) & 3 (50.0) pruned
        (CmpKind::Lt, 1),      // tiles 1, 2, 3 pruned
    ] {
        let prog = build_cmp_program(CmpProgSpec {
            len: len_u32,
            arena_count: 1,
            target_arena: 0,
            kind,
            val_kind: ValKind::Square,
            cmp_thr: 10.0,
            eq_thr: 10.0,
            const_on_lhs: false,
            eq_first_in_or: false,
        })?;
        let vp = VerifiedProgram::verify(prog.clone()).map_err(|e| e.to_string())?;
        let provider = CountingProvider {
            data: x.clone(),
            decoded_tiles: AtomicUsize::new(0),
        };
        let got = vp
            .execute_tier2_with_tile_providers(&[&empty], &[Some(&zm)], &[Some(&provider)])
            .map_err(|e| e.to_string())?;
        let expected = execute_tier0_interpreter(&prog, &[&x]).map_err(|e| e.to_string())?;
        assert_scalar_bit_exact(&got.output, &expected.output, &format!("prov_{kind:?}"));
        assert_eq!(
            provider.decoded_tiles.load(Ordering::Relaxed),
            expected_decoded
        );
    }
    Ok(())
}

// ============================================================================
// AC-6: All Value Expressions + Multicore & Concurrent Handle Reuse
// ============================================================================

#[test]
fn comparison_fusion_all_value_exprs_and_multicore_concurrent_reuse() -> Result<(), String> {
    let n = L1_TILE_LEN * 20;
    let len_u32 = u32::try_from(n).map_err(|e| e.to_string())?;
    let x: Vec<f64> = (0..n).map(|i| ((i / L1_TILE_LEN) as f64) - 5.0).collect();
    let zm = ArenaZoneMap::build(&x);

    let vals = [
        ValKind::Identity,
        ValKind::Square,
        ValKind::MulConst(2.5),
        ValKind::DivConst(4.0),
        ValKind::AddConst(1.25),
    ];
    for (vi, &vk) in vals.iter().enumerate() {
        let prog = build_cmp_program(CmpProgSpec {
            len: len_u32,
            arena_count: 1,
            target_arena: 0,
            kind: CmpKind::Ge,
            val_kind: vk,
            cmp_thr: 3.0,
            eq_thr: 3.0,
            const_on_lhs: false,
            eq_first_in_or: vi % 2 == 1,
        })?;
        let vp = Arc::new(VerifiedProgram::verify(prog.clone()).map_err(|e| e.to_string())?);
        assert_all_tiers_match(&prog, &vp, &[&x], &[Some(&zm)], &format!("val_{vi}"))?;

        if vi == 1 {
            let expected = vp
                .execute_tier2_with_zonemaps(&[&x], &[Some(&zm)])
                .map_err(|e| e.to_string())?;
            let x_ref = x.as_slice();
            let zm_ref = &zm;
            std::thread::scope(|s| -> Result<(), String> {
                let mut threads = Vec::new();
                for _ in 0..4 {
                    let h = Arc::clone(&vp);
                    threads.push(
                        s.spawn(move || h.execute_tier2_with_zonemaps(&[x_ref], &[Some(zm_ref)])),
                    );
                }
                for t in threads {
                    let out = t
                        .join()
                        .map_err(|payload| format!("worker panicked: {payload:?}"))?
                        .map_err(|e| e.to_string())?;
                    assert_scalar_bit_exact(&out.output, &expected.output, "concurrent");
                }
                Ok(())
            })?;
        }
    }
    Ok(())
}

// ============================================================================
// AC-7: Deterministic Seeded Differential Fuzzing (Unaligned Lengths)
// ============================================================================

#[test]
fn comparison_fusion_seeded_differential_fuzz_unaligned_lengths() -> Result<(), String> {
    let mut seed = 0xC05F_0510_7E57_1234u64;
    let mut next_u64 = || -> u64 {
        seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };

    let n = L1_TILE_LEN * 3 + 173;
    let len_u32 = u32::try_from(n).map_err(|e| e.to_string())?;
    let mut x = vec![0.0f64; n];
    for slot in &mut x {
        let r = next_u64();
        *slot = match r % 23 {
            0 => f64::NAN,
            1 => -0.0,
            2 => 0.0,
            3 => f64::INFINITY,
            4 => f64::NEG_INFINITY,
            _ => ((r % 16) as f64) - 8.0,
        };
    }
    let zm = ArenaZoneMap::build(&x);
    let kinds = [CmpKind::Gt, CmpKind::Ge, CmpKind::Lt, CmpKind::Le];
    let thrs = [-10.0, -0.0, 0.0, 4.0, f64::INFINITY, f64::NAN];
    for case in 0..24usize {
        let kind = kinds.get(case % 4).copied().unwrap_or(CmpKind::Gt);
        let thr = thrs.get(case % 6).copied().unwrap_or(0.0);
        let prog = build_cmp_program(CmpProgSpec {
            len: len_u32,
            arena_count: 1,
            target_arena: 0,
            kind,
            val_kind: ValKind::Identity,
            cmp_thr: thr,
            eq_thr: thr,
            const_on_lhs: case % 3 == 0,
            eq_first_in_or: case % 5 == 0,
        })?;
        let vp = VerifiedProgram::verify(prog.clone()).map_err(|e| e.to_string())?;
        assert_all_tiers_match(&prog, &vp, &[&x], &[Some(&zm)], &format!("fuzz_{case}"))?;
    }
    Ok(())
}

// ============================================================================
// AC-8: Manual 1M-Row Release Speedup Measurement (No Wall-Clock Assertions)
// ============================================================================

#[test]
#[ignore = "manual release benchmark; run with cargo test --release --lib comparison_fusion_1m_release_speedup -- --ignored --nocapture"]
fn comparison_fusion_1m_release_speedup() -> Result<(), String> {
    let n = 1_000_000usize;
    let len_u32 = u32::try_from(n).map_err(|e| e.to_string())?;
    let mut x = vec![0.0f64; n];
    // Deterministic integer-valued f64s spanning [0.0, 982.0] across 977 tiles (exact in IEEE-754).
    for (i, slot) in x.iter_mut().enumerate() {
        *slot = (i / L1_TILE_LEN) as f64 + (i % 7) as f64;
    }
    let zm = ArenaZoneMap::build(&x);
    let runs = 7usize;

    let median_us = |mut samples: Vec<u128>| -> u128 {
        samples.sort_unstable();
        samples.get(samples.len() / 2).copied().unwrap_or(0)
    };

    for (label, kind, thr) in [
        ("gt_high_sel95_skip", CmpKind::Gt, 925.0),
        ("ge_high_sel95_skip", CmpKind::Ge, 925.0),
        ("lt_low_sel95_skip", CmpKind::Lt, 50.0),
        ("le_low_sel95_skip", CmpKind::Le, 50.0),
        ("ge_mid_50pct", CmpKind::Ge, 488.0),
        ("le_mid_50pct", CmpKind::Le, 488.0),
    ] {
        let prog = build_cmp_program(CmpProgSpec {
            len: len_u32,
            arena_count: 1,
            target_arena: 0,
            kind,
            val_kind: ValKind::Square,
            cmp_thr: thr,
            eq_thr: thr,
            const_on_lhs: false,
            eq_first_in_or: false,
        })?;
        let vp = VerifiedProgram::verify(prog.clone()).map_err(|e| e.to_string())?;
        let expected = execute_tier0_interpreter(&prog, &[&x]).map_err(|e| e.to_string())?;

        // Warm-up + correctness parity gate before timing.
        let r_nozm = vp
            .execute_tier2_with_zonemaps(&[&x], &[None])
            .map_err(|e| e.to_string())?;
        let r_zm = vp
            .execute_tier2_with_zonemaps(&[&x], &[Some(&zm)])
            .map_err(|e| e.to_string())?;
        assert_scalar_bit_exact(&r_nozm.output, &expected.output, &format!("{label}_nozm"));
        assert_scalar_bit_exact(&r_zm.output, &expected.output, &format!("{label}_zm"));

        let mut nozm_us = Vec::with_capacity(runs);
        let mut zm_us = Vec::with_capacity(runs);
        for _ in 0..runs {
            let t0 = std::time::Instant::now();
            let o0 = vp
                .execute_tier2_with_zonemaps(&[&x], &[None])
                .map_err(|e| e.to_string())?;
            nozm_us.push(t0.elapsed().as_nanos());
            std::hint::black_box(o0.output);

            let t1 = std::time::Instant::now();
            let o1 = vp
                .execute_tier2_with_zonemaps(&[&x], &[Some(&zm)])
                .map_err(|e| e.to_string())?;
            zm_us.push(t1.elapsed().as_nanos());
            std::hint::black_box(o1.output);
        }
        let m_nozm_ns = median_us(nozm_us);
        let m_zm_ns = median_us(zm_us);
        let skipped = vp.count_prunable_tiles(&[Some(&zm)]);
        println!(
            "{label}: nozm={:.2}us zm={:.2}us skipped={skipped}/{} speedup_zm={:.2}x",
            m_nozm_ns as f64 / 1000.0,
            m_zm_ns as f64 / 1000.0,
            n.div_ceil(L1_TILE_LEN),
            m_nozm_ns as f64 / m_zm_ns.max(1) as f64
        );
    }
    Ok(())
}

// ============================================================================
// #134: Zoned, Unzoned, and Provider-Backed Reductions Fold Tile by Tile
// ============================================================================

/// Two full 262,144-row blocks plus an unaligned tail.
const TILE_FOLD_ROWS: usize = 262_144 * 2 + 17;

const TILE_FOLD_VALS: [ValKind; 5] = [
    ValKind::Identity,
    ValKind::Square,
    ValKind::MulConst(2.5),
    ValKind::DivConst(3.0),
    ValKind::AddConst(1.25),
];

/// `1e15` / `-1e15` cancel at stride 7; the small inexact values in between make
/// the result depend on the order in which partial sums are folded.
fn cancelling_data(len: usize) -> Vec<f64> {
    (0..len)
        .map(|i| match i % 14 {
            0 => 1e15,
            7 => -1e15,
            k => k as f64 + 0.1,
        })
        .collect()
}

/// Runs the unzoned, zoned, and provider-backed paths and returns one line per
/// path whose result differs from the zoned one in any bit. NaN results only
/// need to be NaN on every path.
fn tile_fold_mismatches(
    x: &[f64],
    kind: CmpKind,
    val_kind: ValKind,
    thr: f64,
    policy: ExecPolicy,
) -> Result<Vec<String>, String> {
    let mut prog = build_cmp_program(CmpProgSpec {
        len: u32::try_from(x.len()).map_err(|e| e.to_string())?,
        arena_count: 1,
        target_arena: 0,
        kind,
        val_kind,
        cmp_thr: thr,
        eq_thr: thr,
        const_on_lhs: false,
        eq_first_in_or: false,
    })?;
    for frame in &mut prog.nodes {
        frame.schedule.policy = policy;
    }
    let vp = VerifiedProgram::verify(prog).map_err(|e| e.to_string())?;
    let zm = ArenaZoneMap::build(x);
    let scalar = |output: RuntimeValue| match output {
        RuntimeValue::Scalar(v) => Ok(v),
        other => Err(format!("expected a scalar output, got {other:?}")),
    };

    let zoned = scalar(
        vp.execute_tier2_with_zonemaps(&[x], &[Some(&zm)])
            .map_err(|e| e.to_string())?
            .output,
    )?;
    let unzoned = scalar(
        vp.execute_tier2_with_zonemaps(&[x], &[None])
            .map_err(|e| e.to_string())?
            .output,
    )?;
    let provider = CountingProvider {
        data: x.to_vec(),
        decoded_tiles: AtomicUsize::new(0),
    };
    let empty: [f64; 0] = [];
    let mut provided = Vec::new();
    for (name, zonemap) in [("provider", None), ("provider+zonemap", Some(&zm))] {
        let out = vp
            .execute_tier2_with_tile_providers(&[&empty], &[zonemap], &[Some(&provider)])
            .map_err(|e| e.to_string())?;
        provided.push((name, scalar(out.output)?));
    }

    // Providers always decode and fold on the calling thread, so they are only
    // comparable with the zoned path when that path is single-core too.
    if policy == ExecPolicy::MultiCore {
        provided.clear();
    }

    Ok(std::iter::once(("unzoned", unzoned))
        .chain(provided)
        .filter(|&(_, v)| v.to_bits() != zoned.to_bits() && !(v.is_nan() && zoned.is_nan()))
        .map(|(name, v)| {
            format!(
                "{kind:?}/{val_kind:?} thr={thr:?} len={} {name}={v:?} zoned={zoned:?} ({} ULP)",
                x.len(),
                v.to_bits().abs_diff(zoned.to_bits()),
            )
        })
        .collect())
}

#[test]
fn tile_fold_parity_zoned_unzoned_provider_on_heavy_cancellation() -> Result<(), String> {
    let x = cancelling_data(TILE_FOLD_ROWS);
    let mut mismatches = Vec::new();
    for (kind, thr) in [
        (CmpKind::Gt, 0.0),
        (CmpKind::Ge, 1.1),
        (CmpKind::Lt, 5.0),
        (CmpKind::Le, 6.1),
    ] {
        for val_kind in TILE_FOLD_VALS {
            let policy = ExecPolicy::SimdStream;
            mismatches.extend(tile_fold_mismatches(&x, kind, val_kind, thr, policy)?);
        }
    }
    assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
    Ok(())
}

#[test]
fn tile_fold_parity_ieee754_specials_and_unaligned_lengths() -> Result<(), String> {
    let mut mismatches = Vec::new();
    for len in [
        1,
        7,
        L1_TILE_LEN - 1,
        L1_TILE_LEN + 1,
        L1_TILE_LEN * 3 + 173,
    ] {
        let plain = cancelling_data(len);
        let mut specials = plain.clone();
        for (i, slot) in specials.iter_mut().enumerate() {
            match i % 101 {
                3 => *slot = f64::NAN,
                5 => *slot = f64::INFINITY,
                11 => *slot = f64::NEG_INFINITY,
                13 => *slot = -0.0,
                _ => {}
            }
        }
        let negative_zeros = vec![-0.0f64; len];
        for x in [&plain, &specials, &negative_zeros] {
            for kind in [CmpKind::Gt, CmpKind::Ge, CmpKind::Lt, CmpKind::Le] {
                // The infinite thresholds cover both all-pass and all-skip tiles.
                for thr in [f64::NEG_INFINITY, -0.0, 5.0, f64::INFINITY, f64::NAN] {
                    for val_kind in TILE_FOLD_VALS {
                        let policy = ExecPolicy::SimdStream;
                        mismatches.extend(tile_fold_mismatches(x, kind, val_kind, thr, policy)?);
                    }
                }
            }
        }
    }
    assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
    Ok(())
}

#[test]
fn tile_fold_parity_multicore_zoned_and_unzoned() -> Result<(), String> {
    // Well above the 16-tile threshold that selects the multicore kernel.
    let x = cancelling_data(TILE_FOLD_ROWS);
    let mut mismatches = Vec::new();
    for (kind, thr) in [
        (CmpKind::Gt, 0.0),
        (CmpKind::Ge, 1.1),
        (CmpKind::Lt, 5.0),
        (CmpKind::Le, 6.1),
    ] {
        for val_kind in TILE_FOLD_VALS {
            let policy = ExecPolicy::MultiCore;
            mismatches.extend(tile_fold_mismatches(&x, kind, val_kind, thr, policy)?);
        }
    }
    assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
    Ok(())
}
