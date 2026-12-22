//! Regression, invariant, differential, and concurrency test suite for Discussion #68
//! Gap E (per-tile decode provider on `VerifiedProgram` in `src/engine.rs`):
//! - AC-1: `tile_provider_fast_path_pruning_zero_and_partial_decode`
//! - AC-2: `tile_provider_bloom_tier_gates_decode_after_bounds_pass`
//! - AC-3: `tile_provider_general_path_exact_survivor_calls_in_order`
//! - AC-4: `tile_provider_error_aborts_fail_closed`
//! - AC-5: `tile_provider_arena_slice_straddling_blocks_and_partial_tiles`
//! - AC-6: `tile_provider_multicore_and_concurrent_reuse_sync`
//! - AC-7: `tile_provider_tier1_fallback_fails_closed`
//! - AC-8: `tile_provider_empty_slice_skips_placeholder_allocation`
//! - AC-9: `tile_provider_error_on_fast_and_multicore_paths`
//! - AC-10: `tile_provider_unsliced_tail_tile`
//!
//! The central invariant (Tymon's constraint #4 on Discussion #68): the decode
//! callback fires strictly after a tile survives both pruning tiers — `(min, max)`
//! zone-map bounds and the per-tile Bloom filter — so pruned tiles incur zero
//! decode work, and each surviving `(arena, tile)` is decoded exactly once.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use crate::bytecode::{
    ExecPolicy, Opcode, ProofEntry, ProofRuleKind, RulProgram, ScheduleHint, TypeLane, CAP_NONE,
};
use crate::engine::{
    execute_tier0_interpreter, execute_tier2_fused, execute_tier2_with_tile_providers,
    execute_tier2_with_zonemaps, ArenaZoneMap, ExecError, RuntimeValue, TileDecodeError,
    TileDecodeProvider, VerifiedProgram, L1_TILE_LEN,
};
use crate::transpiler::SymbolicGraphBuilder;

/// Decode provider serving tiles from in-memory columns and recording every
/// invocation as `(arena_id, tile_start, out_len)` in call order.
struct CountingProvider {
    columns: Vec<Vec<f64>>,
    calls: Mutex<Vec<(usize, usize, usize)>>,
    total: AtomicUsize,
}

impl CountingProvider {
    fn new(columns: Vec<Vec<f64>>) -> Self {
        Self {
            columns,
            calls: Mutex::new(Vec::new()),
            total: AtomicUsize::new(0),
        }
    }

    fn calls(&self) -> Vec<(usize, usize, usize)> {
        self.calls.lock().map(|c| c.clone()).unwrap_or_default()
    }
}

impl TileDecodeProvider for CountingProvider {
    fn decode_tile(
        &self,
        arena_id: usize,
        tile_start: usize,
        out: &mut [f64],
    ) -> Result<(), TileDecodeError> {
        self.total.fetch_add(1, Ordering::SeqCst);
        if let Ok(mut calls) = self.calls.lock() {
            calls.push((arena_id, tile_start, out.len()));
        }
        let col = self
            .columns
            .get(arena_id)
            .ok_or_else(|| TileDecodeError::new(format!("unknown arena {arena_id}")))?;
        let src = col
            .get(tile_start..tile_start + out.len())
            .ok_or_else(|| TileDecodeError::new("tile range out of bounds"))?;
        out.copy_from_slice(src);
        Ok(())
    }
}

/// Provider that decodes every tile except `fail_start`, which it rejects.
struct FailingProvider {
    columns: Vec<Vec<f64>>,
    fail_start: usize,
    calls: Mutex<Vec<usize>>,
}

impl TileDecodeProvider for FailingProvider {
    fn decode_tile(
        &self,
        arena_id: usize,
        tile_start: usize,
        out: &mut [f64],
    ) -> Result<(), TileDecodeError> {
        if let Ok(mut calls) = self.calls.lock() {
            calls.push(tile_start);
        }
        if tile_start == self.fail_start {
            return Err(TileDecodeError::new("synthetic codec failure"));
        }
        let col = self
            .columns
            .get(arena_id)
            .ok_or_else(|| TileDecodeError::new(format!("unknown arena {arena_id}")))?;
        let src = col
            .get(tile_start..tile_start + out.len())
            .ok_or_else(|| TileDecodeError::new("tile range out of bounds"))?;
        out.copy_from_slice(src);
        Ok(())
    }
}

fn assert_scalar_bit_exact(actual: &RuntimeValue, expected: &RuntimeValue, ctx: &str) {
    match (actual, expected) {
        (RuntimeValue::Scalar(a), RuntimeValue::Scalar(b)) => {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{ctx}: scalar bit mismatch: {a:?} vs {b:?}"
            );
        }
        _ => {
            assert_eq!(
                actual, expected,
                "{ctx}: expected scalar outputs, got {actual:?} vs {expected:?}"
            );
        }
    }
}

/// Builds `ReduceSum(SelectZero(CmpGt(col, thr), col))` — the exact-edge shape that
/// takes the fast-predicated kernel.
fn build_fast_program(n: u32, thr: f64) -> Result<RulProgram, String> {
    let sched = ScheduleHint::fused_simd(1);
    let mut b = SymbolicGraphBuilder::new(CAP_NONE);
    let a0 = b.add_arena(n, TypeLane::F64X8, false);
    let _ = b.emit_arena_input("$col", a0, 1, sched);
    let _ = b.emit_const_f64("$thr", thr, sched);
    let _ = b.emit_binary_op("$m", Opcode::CmpGt, TypeLane::MASKX8, "$col", "$thr", sched);
    let _ = b.emit_binary_op(
        "$sel",
        Opcode::SelectZero,
        TypeLane::F64X8,
        "$m",
        "$col",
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

/// Builds `ReduceSum(SelectZero(CmpGt(col, thr), col)) + ReduceMax(SelectZero(CmpGt(col, thr), col))`
/// with the two branches reading the same arena through two distinct `ArenaInput`
/// nodes. Two reductions keep the program on the general tile evaluator, and the
/// duplicated input node exercises the once-per-`(arena, tile)` decode dedup.
fn build_general_program(n: u32, thr: f64) -> Result<RulProgram, String> {
    let sched = ScheduleHint::fused_simd(1);
    let mut b = SymbolicGraphBuilder::new(CAP_NONE);
    let a0 = b.add_arena(n, TypeLane::F64X8, false);
    let _ = b.emit_arena_input("$col_a", a0, 1, sched);
    let _ = b.emit_arena_input("$col_b", a0, 1, sched);
    let _ = b.emit_const_f64("$thr", thr, sched);
    let _ = b.emit_binary_op(
        "$m",
        Opcode::CmpGt,
        TypeLane::MASKX8,
        "$col_a",
        "$thr",
        sched,
    );
    let _ = b.emit_binary_op(
        "$sel_a",
        Opcode::SelectZero,
        TypeLane::F64X8,
        "$m",
        "$col_a",
        sched,
    );
    let _ = b.emit_binary_op(
        "$sel_b",
        Opcode::SelectZero,
        TypeLane::F64X8,
        "$m",
        "$col_b",
        sched,
    );
    let _ = b.emit_unary_op(
        "$sum",
        Opcode::ReduceSum,
        TypeLane::F64_SCALAR,
        "$sel_a",
        sched,
    );
    let _ = b.emit_unary_op(
        "$max",
        Opcode::ReduceMax,
        TypeLane::F64_SCALAR,
        "$sel_b",
        sched,
    );
    let _ = b.emit_binary_op(
        "$out",
        Opcode::Add,
        TypeLane::F64_SCALAR,
        "$sum",
        "$max",
        sched,
    );
    b.finish("$out").map_err(|e| e.to_string())
}

/// Builds `ReduceSum(SelectZero(CmpEq(col, key), col)) + ReduceMax(SelectZero(CmpEq(col, key), col))`
/// (general path; the `CmpEq` root mask becomes a Bloom-aware `EqPoint` prune expr).
fn build_eq_program(n: u32, key: f64) -> Result<RulProgram, String> {
    let sched = ScheduleHint::fused_simd(1);
    let mut b = SymbolicGraphBuilder::new(CAP_NONE);
    let a0 = b.add_arena(n, TypeLane::F64X8, false);
    let _ = b.emit_arena_input("$col", a0, 1, sched);
    let _ = b.emit_const_f64("$key", key, sched);
    let _ = b.emit_binary_op("$m", Opcode::CmpEq, TypeLane::MASKX8, "$col", "$key", sched);
    let _ = b.emit_binary_op(
        "$sel",
        Opcode::SelectZero,
        TypeLane::F64X8,
        "$m",
        "$col",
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
    let _ = b.emit_binary_op(
        "$out",
        Opcode::Add,
        TypeLane::F64_SCALAR,
        "$sum",
        "$max",
        sched,
    );
    b.finish("$out").map_err(|e| e.to_string())
}

// ============================================================================
// AC-1: Fast-predicated kernel — pruned tiles are never decoded; surviving tiles
// decode exactly once, in ascending order; results bit-identical to plain paths.
// ============================================================================

#[test]
fn tile_provider_fast_path_pruning_zero_and_partial_decode() -> Result<(), String> {
    let tiles = 4usize;
    let n = (L1_TILE_LEN * tiles) as u32;
    let thr = 50.0;
    let prog = build_fast_program(n, thr)?;
    let vp = VerifiedProgram::verify(prog.clone()).map_err(|e| e.to_string())?;

    // Tiles 0 and 3 sit entirely below the threshold (zone-map skippable), tile 1 is
    // entirely above it (all-pass), tile 2 is mixed. Integer-valued data keeps every
    // summation order exact, so all paths must agree bit-for-bit.
    let col: Vec<f64> = (0..n as usize)
        .map(|i| match i / L1_TILE_LEN {
            0 => 10.0,
            1 => 80.0 + (i % 5) as f64,
            2 => (i % 97) as f64,
            _ => 20.0,
        })
        .collect();
    let zm = ArenaZoneMap::build(&col);
    let placeholder = vec![f64::NAN; n as usize];

    // 1. Partial prune: exactly the two surviving tiles decode, in order.
    let provider = CountingProvider::new(vec![col.clone()]);
    let providers: [Option<&dyn TileDecodeProvider>; 1] = [Some(&provider)];
    let report = vp
        .execute_tier2_with_tile_providers(&[&placeholder], &[Some(&zm)], &providers)
        .map_err(|e| e.to_string())?;
    assert_eq!(
        provider.calls(),
        vec![
            (0, L1_TILE_LEN, L1_TILE_LEN),
            (0, 2 * L1_TILE_LEN, L1_TILE_LEN)
        ],
        "fast path must decode exactly the surviving tiles, once each, in order"
    );
    let plain_zm =
        execute_tier2_with_zonemaps(&prog, &[&col], &[Some(&zm)]).map_err(|e| e.to_string())?;
    assert_scalar_bit_exact(
        &report.output,
        &plain_zm.output,
        "fast provider vs plain zm",
    );
    let plain_fused = execute_tier2_fused(&prog, &[&col]).map_err(|e| e.to_string())?;
    assert_scalar_bit_exact(
        &report.output,
        &plain_fused.output,
        "fast provider vs fused",
    );
    let ref_t0 = execute_tier0_interpreter(&prog, &[&col]).map_err(|e| e.to_string())?;
    assert_scalar_bit_exact(&report.output, &ref_t0.output, "fast provider vs tier0");
    assert_eq!(report.telemetry.verify_ns, 0, "verify-once must hold");

    // 2. Full prune: a zone map whose every tile is below the threshold means the
    // provider is never invoked and the result is the empty reduction.
    let low_col = vec![10.0f64; n as usize];
    let low_zm = ArenaZoneMap::build(&low_col);
    let provider2 = CountingProvider::new(vec![low_col]);
    let providers2: [Option<&dyn TileDecodeProvider>; 1] = [Some(&provider2)];
    let report2 = vp
        .execute_tier2_with_tile_providers(&[&placeholder], &[Some(&low_zm)], &providers2)
        .map_err(|e| e.to_string())?;
    assert_eq!(
        provider2.total.load(Ordering::SeqCst),
        0,
        "fully pruned query must not decode"
    );
    assert_scalar_bit_exact(
        &report2.output,
        &RuntimeValue::Scalar(0.0),
        "fully pruned fast-path result",
    );

    // 3. No zone map: nothing can prune, so every tile decodes exactly once.
    let provider3 = CountingProvider::new(vec![col.clone()]);
    let providers3: [Option<&dyn TileDecodeProvider>; 1] = [Some(&provider3)];
    let report3 = execute_tier2_with_tile_providers(&prog, &[&placeholder], &[], &providers3)
        .map_err(|e| e.to_string())?;
    assert_eq!(
        provider3.calls().len(),
        tiles,
        "no zonemap => all tiles decode"
    );
    assert_scalar_bit_exact(
        &report3.output,
        &plain_fused.output,
        "fast provider no-zm vs fused",
    );
    Ok(())
}

// ============================================================================
// AC-2: Bloom tier — a key inside every tile's (min, max) range but absent from
// every tile's Bloom filter prunes all tiles with zero decodes; the same query
// against a bounds-only zone map decodes every tile.
// ============================================================================

#[test]
fn tile_provider_bloom_tier_gates_decode_after_bounds_pass() -> Result<(), String> {
    let tiles = 4usize;
    let n = (L1_TILE_LEN * tiles) as u32;
    let key = 42.0;
    let prog = build_eq_program(n, key)?;
    let vp = VerifiedProgram::verify(prog.clone()).map_err(|e| e.to_string())?;

    // Low-cardinality tiles over {0, 25, 50, 75, 100}: 42.0 lies inside every tile's
    // (min, max) bounds (bounds tier cannot prune) but is a member of no tile, so
    // only the Bloom tier can prove absence.
    let distinct = [0.0f64, 25.0, 50.0, 75.0, 100.0];
    let col: Vec<f64> = (0..n as usize)
        .map(|i| distinct.get(i % distinct.len()).copied().unwrap_or(0.0))
        .collect();
    let placeholder = vec![f64::NAN; n as usize];

    let zm_bloom = ArenaZoneMap::build_with_bloom(&col);
    assert_eq!(
        vp.count_prunable_tiles(&[Some(&zm_bloom)]),
        tiles,
        "test setup: Bloom must prune every tile"
    );
    let provider = CountingProvider::new(vec![col.clone()]);
    let providers: [Option<&dyn TileDecodeProvider>; 1] = [Some(&provider)];
    let report = vp
        .execute_tier2_with_tile_providers(&[&placeholder], &[Some(&zm_bloom)], &providers)
        .map_err(|e| e.to_string())?;
    assert_eq!(
        provider.total.load(Ordering::SeqCst),
        0,
        "Bloom-pruned tiles must incur zero decode work"
    );
    assert_scalar_bit_exact(
        &report.output,
        &RuntimeValue::Scalar(0.0),
        "Bloom-pruned result is the empty reduction",
    );

    // Control: bounds-only zone map (no Bloom) cannot prune the same query, so all
    // tiles survive and decode; the result is unchanged (the key is truly absent).
    let zm_bounds = ArenaZoneMap::build(&col);
    assert_eq!(vp.count_prunable_tiles(&[Some(&zm_bounds)]), 0);
    let provider2 = CountingProvider::new(vec![col.clone()]);
    let providers2: [Option<&dyn TileDecodeProvider>; 1] = [Some(&provider2)];
    let report2 = vp
        .execute_tier2_with_tile_providers(&[&placeholder], &[Some(&zm_bounds)], &providers2)
        .map_err(|e| e.to_string())?;
    assert_eq!(
        provider2.calls().len(),
        tiles,
        "bounds-only map cannot prune => every tile decodes"
    );
    assert_scalar_bit_exact(
        &report2.output,
        &report.output,
        "bloom vs bounds-only result",
    );

    // Positive control: the key is present in exactly one tile; only that tile's
    // Bloom filter admits it, so exactly one tile decodes.
    let mut col_hit = col.clone();
    if let Some(slot) = col_hit.get_mut(2 * L1_TILE_LEN + 7) {
        *slot = key;
    }
    let zm_hit = ArenaZoneMap::build_with_bloom(&col_hit);
    let provider3 = CountingProvider::new(vec![col_hit.clone()]);
    let providers3: [Option<&dyn TileDecodeProvider>; 1] = [Some(&provider3)];
    let report3 = vp
        .execute_tier2_with_tile_providers(&[&placeholder], &[Some(&zm_hit)], &providers3)
        .map_err(|e| e.to_string())?;
    assert_eq!(
        provider3.calls(),
        vec![(0, 2 * L1_TILE_LEN, L1_TILE_LEN)],
        "only the Bloom-admitted tile may decode"
    );
    let plain_hit = execute_tier2_with_zonemaps(&prog, &[&col_hit], &[Some(&zm_hit)])
        .map_err(|e| e.to_string())?;
    assert_scalar_bit_exact(&report3.output, &plain_hit.output, "bloom hit vs plain");
    Ok(())
}

// ============================================================================
// AC-3: General tile evaluator — exactly the surviving tiles decode, once per
// (arena, tile) even when two `ArenaInput` nodes read the same arena, in
// ascending tile order; provider-arena input values are never read.
// ============================================================================

#[test]
fn tile_provider_general_path_exact_survivor_calls_in_order() -> Result<(), String> {
    let n = (L1_TILE_LEN * 4) as u32;
    let thr = 50.0;
    let prog = build_general_program(n, thr)?;
    let vp = VerifiedProgram::verify(prog.clone()).map_err(|e| e.to_string())?;

    // Tiles 0 and 2 are entirely <= thr (pruned), tiles 1 and 3 contain values > thr.
    let col: Vec<f64> = (0..n as usize)
        .map(|i| match i / L1_TILE_LEN {
            0 => 10.0,
            1 => (i % 89) as f64 + 1.0,
            2 => 30.0,
            _ => (i % 61) as f64 + 40.0,
        })
        .collect();
    let zm = ArenaZoneMap::build(&col);
    assert_eq!(
        vp.count_prunable_tiles(&[Some(&zm)]),
        2,
        "test setup: two tiles prune"
    );

    // Placeholder input is pure NaN: if the engine read even one element of the
    // provider-backed arena from `inputs`, the result would be poisoned.
    let placeholder = vec![f64::NAN; n as usize];
    let provider = CountingProvider::new(vec![col.clone()]);
    let providers: [Option<&dyn TileDecodeProvider>; 1] = [Some(&provider)];
    let report = vp
        .execute_tier2_with_tile_providers(&[&placeholder], &[Some(&zm)], &providers)
        .map_err(|e| e.to_string())?;
    assert_eq!(
        provider.calls(),
        vec![
            (0, L1_TILE_LEN, L1_TILE_LEN),
            (0, 3 * L1_TILE_LEN, L1_TILE_LEN)
        ],
        "exactly the surviving tiles decode, once per (arena, tile), in order"
    );
    let plain =
        execute_tier2_with_zonemaps(&prog, &[&col], &[Some(&zm)]).map_err(|e| e.to_string())?;
    assert_scalar_bit_exact(
        &report.output,
        &plain.output,
        "general provider vs plain zm",
    );
    let ref_t0 = execute_tier0_interpreter(&prog, &[&col]).map_err(|e| e.to_string())?;
    assert_scalar_bit_exact(&report.output, &ref_t0.output, "general provider vs tier0");

    // Empty / all-`None` provider slices are bit-identical to the pre-existing path.
    let via_empty = vp
        .execute_tier2_with_tile_providers(&[&col], &[Some(&zm)], &[])
        .map_err(|e| e.to_string())?;
    assert_scalar_bit_exact(&via_empty.output, &plain.output, "empty providers == plain");
    let none_providers: [Option<&dyn TileDecodeProvider>; 1] = [None];
    let via_none = vp
        .execute_tier2_with_tile_providers(&[&col], &[Some(&zm)], &none_providers)
        .map_err(|e| e.to_string())?;
    assert_scalar_bit_exact(&via_none.output, &plain.output, "None provider == plain");
    Ok(())
}

// ============================================================================
// AC-4: Provider error — execution aborts fail-closed with
// `ExecError::TileDecodeFailed` naming the arena and tile; no result is produced
// and no later tile is decoded.
// ============================================================================

#[test]
fn tile_provider_error_aborts_fail_closed() -> Result<(), String> {
    let n = (L1_TILE_LEN * 4) as u32;
    let prog = build_general_program(n, 50.0)?;
    let vp = VerifiedProgram::verify(prog.clone()).map_err(|e| e.to_string())?;
    let col: Vec<f64> = (0..n as usize).map(|i| (i % 89) as f64 + 1.0).collect();
    let placeholder = vec![f64::NAN; n as usize];

    let provider = FailingProvider {
        columns: vec![col],
        fail_start: L1_TILE_LEN,
        calls: Mutex::new(Vec::new()),
    };
    let providers: [Option<&dyn TileDecodeProvider>; 1] = [Some(&provider)];
    let err = match vp.execute_tier2_with_tile_providers(&[&placeholder], &[], &providers) {
        Ok(report) => {
            return Err(format!(
                "provider failure must abort execution, got {report:?}"
            ));
        }
        Err(e) => e,
    };
    match err {
        ExecError::TileDecodeFailed {
            arena_id,
            tile_start,
            message,
        } => {
            assert_eq!(arena_id, 0);
            assert_eq!(tile_start, L1_TILE_LEN);
            assert_eq!(message, "synthetic codec failure");
        }
        other => {
            return Err(format!("expected TileDecodeFailed, got {other:?}"));
        }
    }
    assert_eq!(
        provider.calls.lock().map(|c| c.clone()).unwrap_or_default(),
        vec![0, L1_TILE_LEN],
        "decoding stops at the failing tile; no later tile is touched"
    );
    Ok(())
}

// ============================================================================
// AC-5: Unaligned `ArenaSlice` window [500..3000) — execution tiles straddle
// physical zone-map blocks; pruning merges block bounds conservatively, decode
// receives absolute tile offsets and exact (partial) tile lengths.
// ============================================================================

#[test]
fn tile_provider_arena_slice_straddling_blocks_and_partial_tiles() -> Result<(), String> {
    let n = (L1_TILE_LEN * 4) as u32;
    let sched = ScheduleHint::fused_simd(1);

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
    let prog = b.finish("$out").map_err(|e| e.to_string())?;
    let vp = VerifiedProgram::verify(prog.clone()).map_err(|e| e.to_string())?;

    // High keys only in physical block 0; execution tiles are [500..1524),
    // [1524..2548), [2548..3000). Tile 0 straddles blocks 0..=1 (merged bounds
    // include the high block => survives); tiles 1 and 2 merge all-low blocks
    // (=> pruned). The provider serves the key arena only; values stay plain.
    let k_col: Vec<f64> = (0..n as usize)
        .map(|i| if i < L1_TILE_LEN { 80.0 } else { 5.0 })
        .collect();
    let v_col: Vec<f64> = (0..n as usize).map(|i| (i % 19) as f64 + 1.0).collect();
    let zm_k = ArenaZoneMap::build(&k_col);
    assert_eq!(
        vp.count_prunable_tiles(&[Some(&zm_k)]),
        2,
        "test setup: two tiles prune"
    );
    let placeholder = vec![f64::NAN; n as usize];

    let provider = CountingProvider::new(vec![k_col.clone(), v_col.clone()]);
    let providers: [Option<&dyn TileDecodeProvider>; 2] = [Some(&provider), None];
    let report = vp
        .execute_tier2_with_tile_providers(&[&placeholder, &v_col], &[Some(&zm_k)], &providers)
        .map_err(|e| e.to_string())?;
    assert_eq!(
        provider.calls(),
        vec![(0, 500, L1_TILE_LEN)],
        "only the straddling survivor tile decodes, at its absolute offset"
    );
    let plain = execute_tier2_with_zonemaps(&prog, &[&k_col, &v_col], &[Some(&zm_k)])
        .map_err(|e| e.to_string())?;
    assert_scalar_bit_exact(&report.output, &plain.output, "slice provider vs plain");
    let ref_t0 = execute_tier0_interpreter(&prog, &[&k_col, &v_col]).map_err(|e| e.to_string())?;
    assert_scalar_bit_exact(&report.output, &ref_t0.output, "slice provider vs tier0");

    // Without a zone map nothing prunes: all three execution tiles decode,
    // including the trailing partial tile of length 452.
    let provider2 = CountingProvider::new(vec![k_col.clone(), v_col.clone()]);
    let providers2: [Option<&dyn TileDecodeProvider>; 2] = [Some(&provider2), None];
    let report2 = vp
        .execute_tier2_with_tile_providers(&[&placeholder, &v_col], &[], &providers2)
        .map_err(|e| e.to_string())?;
    assert_eq!(
        provider2.calls(),
        vec![
            (0, 500, L1_TILE_LEN),
            (0, 500 + L1_TILE_LEN, L1_TILE_LEN),
            (0, 500 + 2 * L1_TILE_LEN, 452),
        ],
        "window tiles decode with absolute offsets and exact partial length"
    );
    assert_scalar_bit_exact(
        &report2.output,
        &plain.output,
        "slice provider no-zm vs plain",
    );
    Ok(())
}

// ============================================================================
// AC-6: MultiCore general path + concurrent reuse — the `Sync` provider is
// shared across tile workers and across threads executing one `VerifiedProgram`;
// invocation totals stay exact and results stay bit-identical.
// ============================================================================

#[test]
fn tile_provider_multicore_and_concurrent_reuse_sync() -> Result<(), String> {
    fn assert_sync<T: Sync + ?Sized>() {}
    assert_sync::<VerifiedProgram>();
    assert_sync::<CountingProvider>();
    assert_sync::<dyn TileDecodeProvider>();

    // --- Multicore general path (20 tiles, MultiCore schedule) ---
    let tiles = 20usize;
    let n = (L1_TILE_LEN * tiles) as u32;
    let sched = ScheduleHint {
        fusion_group: 1,
        policy: ExecPolicy::MultiCore,
    };
    let mut b = SymbolicGraphBuilder::new(CAP_NONE);
    let a0 = b.add_arena(n, TypeLane::F64X8, false);
    let a1 = b.add_arena(n, TypeLane::F64X8, false);
    let _ = b.emit_arena_input("$k", a0, 1, sched);
    let _ = b.emit_arena_input("$v", a1, 1, sched);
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
    let _ = b.emit_binary_op(
        "$out",
        Opcode::Add,
        TypeLane::F64_SCALAR,
        "$sum",
        "$max",
        sched,
    );
    let prog = b.finish("$out").map_err(|e| e.to_string())?;
    let vp = VerifiedProgram::verify(prog.clone()).map_err(|e| e.to_string())?;

    // Even tiles are all-low on the key column (pruned); odd tiles are mixed.
    let k_col: Vec<f64> = (0..n as usize)
        .map(|i| {
            if (i / L1_TILE_LEN).is_multiple_of(2) {
                10.0
            } else {
                (i % 89) as f64 + 1.0
            }
        })
        .collect();
    let v_col: Vec<f64> = (0..n as usize).map(|i| (i % 37) as f64 + 1.0).collect();
    let zm_k = ArenaZoneMap::build(&k_col);
    let placeholder = vec![f64::NAN; n as usize];

    let provider = CountingProvider::new(vec![k_col.clone(), v_col.clone()]);
    let providers: [Option<&dyn TileDecodeProvider>; 2] = [Some(&provider), Some(&provider)];
    let report = vp
        .execute_tier2_with_tile_providers(
            &[&placeholder, &placeholder],
            &[Some(&zm_k), None],
            &providers,
        )
        .map_err(|e| e.to_string())?;
    let survivors = tiles / 2;
    assert_eq!(
        provider.total.load(Ordering::SeqCst),
        survivors * 2,
        "multicore: each surviving tile decodes each provider arena exactly once"
    );
    let plain = execute_tier2_with_zonemaps(&prog, &[&k_col, &v_col], &[Some(&zm_k), None])
        .map_err(|e| e.to_string())?;
    assert_scalar_bit_exact(&report.output, &plain.output, "multicore provider vs plain");

    // --- Concurrent reuse of one program + one provider from 4 threads ---
    let small_prog = build_general_program((L1_TILE_LEN * 4) as u32, 50.0)?;
    let small_vp = VerifiedProgram::verify(small_prog.clone()).map_err(|e| e.to_string())?;
    let small_col: Vec<f64> = (0..L1_TILE_LEN * 4)
        .map(|i| match i / L1_TILE_LEN {
            0 => 10.0,
            1 => (i % 89) as f64 + 1.0,
            2 => 30.0,
            _ => (i % 61) as f64 + 40.0,
        })
        .collect();
    let small_zm = ArenaZoneMap::build(&small_col);
    let shared = CountingProvider::new(vec![small_col.clone()]);
    let shared_providers: [Option<&dyn TileDecodeProvider>; 1] = [Some(&shared)];
    let small_placeholder = vec![f64::NAN; L1_TILE_LEN * 4];
    let expected = small_vp
        .execute_tier2_with_tile_providers(
            &[&small_placeholder],
            &[Some(&small_zm)],
            &shared_providers,
        )
        .map_err(|e| e.to_string())?;
    let per_run_calls = shared.total.load(Ordering::SeqCst);
    assert_eq!(per_run_calls, 2, "test setup: two surviving tiles per run");

    let vp_ref = &small_vp;
    let providers_ref = &shared_providers;
    let zm_ref = &small_zm;
    let ph_ref = &small_placeholder;
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for _ in 0..4 {
            handles.push(s.spawn(move || {
                vp_ref.execute_tier2_with_tile_providers(&[ph_ref], &[Some(zm_ref)], providers_ref)
            }));
        }
        for h in handles {
            let rep = h
                .join()
                .map_err(|_join_err| "worker thread panicked".to_string())?
                .map_err(|e| e.to_string())?;
            assert_scalar_bit_exact(&rep.output, &expected.output, "concurrent reuse result");
        }
        Ok::<(), String>(())
    })?;
    assert_eq!(
        shared.total.load(Ordering::SeqCst),
        per_run_calls * 5,
        "concurrent runs decode the same surviving tiles independently"
    );
    Ok(())
}

// ============================================================================
// AC-7: Tier 1 fallback fail-closed when any provider is supplied, plus
// `TileDecodeError` (`Display` + `Error`) and `TileDecodeRequiresL1Plan` Display.
// ============================================================================

#[test]
fn tile_provider_tier1_fallback_fails_closed() -> Result<(), String> {
    fn assert_std_error<T: std::error::Error + fmt::Display>() {}
    use std::fmt;
    assert_std_error::<TileDecodeError>();
    let sample_err = TileDecodeError::new("corrupt tile header");
    assert_eq!(sample_err.to_string(), "corrupt tile header");
    assert!(
        ExecError::TileDecodeRequiresL1Plan
            .to_string()
            .contains("L1 tile plan"),
        "Display must clearly state the missing L1 tile plan"
    );

    // FilterCompact has no Tier 2 L1 tile plan (`has_l1_tile_plan() == false`).
    let n = 64u32;
    let sched = ScheduleHint::fused_simd(1);
    let mut b = SymbolicGraphBuilder::new(CAP_NONE);
    let a0 = b.add_arena(n, TypeLane::F64X8, false);
    let _ = b.emit_arena_input("$x", a0, 1, sched);
    let _ = b.emit_const_f64("$thr", 15.0, sched);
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
    let prog = b.finish("$out").map_err(|e| e.to_string())?;
    let vp = VerifiedProgram::verify(prog.clone()).map_err(|e| e.to_string())?;
    assert!(
        !vp.has_l1_tile_plan(),
        "test setup: FilterCompact has no L1 plan"
    );

    let data: Vec<f64> = (0..n).map(f64::from).collect();
    let placeholder = vec![f64::NAN; n as usize];
    let provider = CountingProvider::new(vec![data.clone()]);
    let providers: [Option<&dyn TileDecodeProvider>; 1] = [Some(&provider)];

    // Both `&[]` and full-length placeholder slices must fail closed via both entrypoints.
    for (label, input_slice) in [
        ("vp empty slice", &[][..]),
        ("vp nan placeholder", placeholder.as_slice()),
    ] {
        let err = vp.execute_tier2_with_tile_providers(&[input_slice], &[], &providers);
        assert_eq!(
            err,
            Err(ExecError::TileDecodeRequiresL1Plan),
            "{label} must fail closed"
        );
    }
    let free_err = execute_tier2_with_tile_providers(&prog, &[&[]], &[], &providers);
    assert_eq!(free_err, Err(ExecError::TileDecodeRequiresL1Plan));
    assert_eq!(
        provider.total.load(Ordering::SeqCst),
        0,
        "provider must never be invoked without an L1 tile plan"
    );

    // Empty / all-`None` providers keep the pre-existing Tier 1 fallback path.
    let expected = execute_tier0_interpreter(&prog, &[&data]).map_err(|e| e.to_string())?;
    let via_empty = vp
        .execute_tier2_with_tile_providers(&[&data], &[], &[])
        .map_err(|e| e.to_string())?;
    assert_scalar_bit_exact(&via_empty.output, &expected.output, "tier1 empty providers");
    let none_providers: [Option<&dyn TileDecodeProvider>; 1] = [None];
    let via_none = vp
        .execute_tier2_with_tile_providers(&[&data], &[], &none_providers)
        .map_err(|e| e.to_string())?;
    assert_scalar_bit_exact(&via_none.output, &expected.output, "tier1 None provider");
    Ok(())
}

// ============================================================================
// AC-8: Empty `&[]` input slices skip full-column placeholder allocations on
// fast-predicated, general, and MultiCore paths, while non-empty wrong-length
// slices still fail closed with `ArenaLengthMismatch`.
// ============================================================================

#[test]
fn tile_provider_empty_slice_skips_placeholder_allocation() -> Result<(), String> {
    let tiles = 4usize;
    let n = (L1_TILE_LEN * tiles) as u32;
    let col: Vec<f64> = (0..n as usize)
        .map(|i| match i / L1_TILE_LEN {
            0 => 10.0,
            1 => (i % 89) as f64 + 1.0,
            2 => 30.0,
            _ => (i % 61) as f64 + 40.0,
        })
        .collect();
    let zm = ArenaZoneMap::build(&col);

    // 1. Fast-predicated path with `&[]`.
    let fast_prog = build_fast_program(n, 50.0)?;
    let fast_vp = VerifiedProgram::verify(fast_prog.clone()).map_err(|e| e.to_string())?;
    let fast_provider = CountingProvider::new(vec![col.clone()]);
    let fast_providers: [Option<&dyn TileDecodeProvider>; 1] = [Some(&fast_provider)];
    let fast_rep = fast_vp
        .execute_tier2_with_tile_providers(&[&[]], &[Some(&zm)], &fast_providers)
        .map_err(|e| e.to_string())?;
    let fast_plain = execute_tier2_with_zonemaps(&fast_prog, &[&col], &[Some(&zm)])
        .map_err(|e| e.to_string())?;
    assert_scalar_bit_exact(&fast_rep.output, &fast_plain.output, "fast empty slice");
    assert_eq!(fast_rep.telemetry.elements_processed, n as usize);
    assert_eq!(
        fast_provider.calls(),
        vec![
            (0, L1_TILE_LEN, L1_TILE_LEN),
            (0, 3 * L1_TILE_LEN, L1_TILE_LEN),
        ]
    );

    // Non-empty wrong-length slice still fails closed even with a provider.
    let bad = [0.0f64; 7];
    let bad_err = fast_vp.execute_tier2_with_tile_providers(&[&bad], &[Some(&zm)], &fast_providers);
    assert_eq!(
        bad_err,
        Err(ExecError::ArenaLengthMismatch {
            arena_id: 0,
            expected: n as usize,
            actual: 7,
        })
    );

    // 2. General path with `&[]`.
    let gen_prog = build_general_program(n, 50.0)?;
    let gen_vp = VerifiedProgram::verify(gen_prog.clone()).map_err(|e| e.to_string())?;
    let gen_provider = CountingProvider::new(vec![col.clone()]);
    let gen_providers: [Option<&dyn TileDecodeProvider>; 1] = [Some(&gen_provider)];
    let gen_rep = gen_vp
        .execute_tier2_with_tile_providers(&[&[]], &[Some(&zm)], &gen_providers)
        .map_err(|e| e.to_string())?;
    let gen_plain =
        execute_tier2_with_zonemaps(&gen_prog, &[&col], &[Some(&zm)]).map_err(|e| e.to_string())?;
    assert_scalar_bit_exact(&gen_rep.output, &gen_plain.output, "general empty slice");
    assert_eq!(gen_rep.telemetry.elements_processed, n as usize);

    // 3. MultiCore path with empty slices on both arenas.
    let mc_tiles = 20usize;
    let mc_n = (L1_TILE_LEN * mc_tiles) as u32;
    let sched = ScheduleHint {
        fusion_group: 1,
        policy: ExecPolicy::MultiCore,
    };
    let mut b = SymbolicGraphBuilder::new(CAP_NONE);
    let a0 = b.add_arena(mc_n, TypeLane::F64X8, false);
    let a1 = b.add_arena(mc_n, TypeLane::F64X8, false);
    let _ = b.emit_arena_input("$k", a0, 1, sched);
    let _ = b.emit_arena_input("$v", a1, 1, sched);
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
    let _ = b.emit_binary_op(
        "$out",
        Opcode::Add,
        TypeLane::F64_SCALAR,
        "$sum",
        "$max",
        sched,
    );
    let mc_prog = b.finish("$out").map_err(|e| e.to_string())?;
    let mc_vp = VerifiedProgram::verify(mc_prog.clone()).map_err(|e| e.to_string())?;
    let k_col: Vec<f64> = (0..mc_n as usize)
        .map(|i| {
            if (i / L1_TILE_LEN).is_multiple_of(2) {
                10.0
            } else {
                (i % 89) as f64 + 1.0
            }
        })
        .collect();
    let v_col: Vec<f64> = (0..mc_n as usize).map(|i| (i % 37) as f64 + 1.0).collect();
    let zm_k = ArenaZoneMap::build(&k_col);
    let mc_provider = CountingProvider::new(vec![k_col.clone(), v_col.clone()]);
    let mc_providers: [Option<&dyn TileDecodeProvider>; 2] =
        [Some(&mc_provider), Some(&mc_provider)];
    let mc_rep = mc_vp
        .execute_tier2_with_tile_providers(&[&[], &[]], &[Some(&zm_k), None], &mc_providers)
        .map_err(|e| e.to_string())?;
    let mc_plain = execute_tier2_with_zonemaps(&mc_prog, &[&k_col, &v_col], &[Some(&zm_k), None])
        .map_err(|e| e.to_string())?;
    assert_scalar_bit_exact(&mc_rep.output, &mc_plain.output, "multicore empty slice");
    assert_eq!(mc_rep.telemetry.elements_processed, (mc_n as usize) * 2);
    assert_eq!(mc_provider.total.load(Ordering::SeqCst), mc_tiles);
    Ok(())
}

// ============================================================================
// AC-9: `TileDecodeFailed` propagates cleanly on fast-predicated and MultiCore
// paths without returning a partial result or letting cancel hide the root error.
// ============================================================================

#[test]
fn tile_provider_error_on_fast_and_multicore_paths() -> Result<(), String> {
    // 1. Fast-predicated path stops at failing tile 1.
    let n = (L1_TILE_LEN * 4) as u32;
    let fast_prog = build_fast_program(n, 50.0)?;
    let fast_vp = VerifiedProgram::verify(fast_prog).map_err(|e| e.to_string())?;
    let col: Vec<f64> = (0..n as usize).map(|i| (i % 89) as f64 + 1.0).collect();
    let fast_fail = FailingProvider {
        columns: vec![col],
        fail_start: L1_TILE_LEN,
        calls: Mutex::new(Vec::new()),
    };
    let fast_providers: [Option<&dyn TileDecodeProvider>; 1] = [Some(&fast_fail)];
    let fast_err = fast_vp.execute_tier2_with_tile_providers(&[&[]], &[], &fast_providers);
    assert_eq!(
        fast_err,
        Err(ExecError::TileDecodeFailed {
            arena_id: 0,
            tile_start: L1_TILE_LEN,
            message: "synthetic codec failure".to_string(),
        })
    );
    assert_eq!(
        fast_fail
            .calls
            .lock()
            .map(|c| c.clone())
            .unwrap_or_default(),
        vec![0, L1_TILE_LEN],
        "fast path must stop decoding at the failing tile"
    );

    // 2. MultiCore path returns the real `TileDecodeFailed` (never a sibling cancel message).
    let mc_tiles = 20usize;
    let mc_n = (L1_TILE_LEN * mc_tiles) as u32;
    let sched = ScheduleHint {
        fusion_group: 1,
        policy: ExecPolicy::MultiCore,
    };
    let mut b = SymbolicGraphBuilder::new(CAP_NONE);
    let a0 = b.add_arena(mc_n, TypeLane::F64X8, false);
    let _ = b.emit_arena_input("$col_a", a0, 1, sched);
    let _ = b.emit_arena_input("$col_b", a0, 1, sched);
    let _ = b.emit_const_f64("$thr", 50.0, sched);
    let _ = b.emit_binary_op(
        "$m",
        Opcode::CmpGt,
        TypeLane::MASKX8,
        "$col_a",
        "$thr",
        sched,
    );
    let _ = b.emit_binary_op(
        "$sel_a",
        Opcode::SelectZero,
        TypeLane::F64X8,
        "$m",
        "$col_a",
        sched,
    );
    let _ = b.emit_binary_op(
        "$sel_b",
        Opcode::SelectZero,
        TypeLane::F64X8,
        "$m",
        "$col_b",
        sched,
    );
    let _ = b.emit_unary_op(
        "$sum",
        Opcode::ReduceSum,
        TypeLane::F64_SCALAR,
        "$sel_a",
        sched,
    );
    let _ = b.emit_unary_op(
        "$max",
        Opcode::ReduceMax,
        TypeLane::F64_SCALAR,
        "$sel_b",
        sched,
    );
    let _ = b.emit_binary_op(
        "$out",
        Opcode::Add,
        TypeLane::F64_SCALAR,
        "$sum",
        "$max",
        sched,
    );
    let mc_prog = b.finish("$out").map_err(|e| e.to_string())?;
    let mc_vp = VerifiedProgram::verify(mc_prog).map_err(|e| e.to_string())?;
    let mc_col: Vec<f64> = (0..mc_n as usize).map(|i| (i % 89) as f64 + 1.0).collect();
    let fail_start = 11 * L1_TILE_LEN;
    let mc_fail = FailingProvider {
        columns: vec![mc_col],
        fail_start,
        calls: Mutex::new(Vec::new()),
    };
    let mc_providers: [Option<&dyn TileDecodeProvider>; 1] = [Some(&mc_fail)];
    let mc_err = mc_vp.execute_tier2_with_tile_providers(&[&[]], &[], &mc_providers);
    assert_eq!(
        mc_err,
        Err(ExecError::TileDecodeFailed {
            arena_id: 0,
            tile_start: fail_start,
            message: "synthetic codec failure".to_string(),
        })
    );
    let total_calls = mc_fail.calls.lock().map(|c| c.len()).unwrap_or(usize::MAX);
    assert!(
        total_calls <= mc_tiles,
        "multicore failure must not decode more than once per tile (got {total_calls})"
    );
    Ok(())
}

// ============================================================================
// AC-10: Un-sliced column with a trailing partial tile (`n % 1024 != 0`) decodes
// exact tile lengths `[1024, 1024, 373]` with an empty `&[]` input slice.
// ============================================================================

#[test]
fn tile_provider_unsliced_tail_tile() -> Result<(), String> {
    let tail = 373usize;
    let n_usize = L1_TILE_LEN * 2 + tail;
    let n = u32::try_from(n_usize).map_err(|e| e.to_string())?;
    let col: Vec<f64> = (0..n_usize)
        .map(|i| match i / L1_TILE_LEN {
            0 => (i % 79) as f64 + 10.0,
            1 => 5.0,
            _ => (i % 67) as f64 + 20.0,
        })
        .collect();
    let zm = ArenaZoneMap::build(&col);

    // 1. Fast-predicated path: no zone map decodes `[1024, 1024, 373]`; zone map prunes tile 1.
    let fast_prog = build_fast_program(n, 50.0)?;
    let fast_vp = VerifiedProgram::verify(fast_prog.clone()).map_err(|e| e.to_string())?;
    let fp_all = CountingProvider::new(vec![col.clone()]);
    let fp_all_ps: [Option<&dyn TileDecodeProvider>; 1] = [Some(&fp_all)];
    let fast_all_rep = fast_vp
        .execute_tier2_with_tile_providers(&[&[]], &[], &fp_all_ps)
        .map_err(|e| e.to_string())?;
    assert_eq!(
        fp_all.calls(),
        vec![
            (0, 0, L1_TILE_LEN),
            (0, L1_TILE_LEN, L1_TILE_LEN),
            (0, 2 * L1_TILE_LEN, tail),
        ]
    );
    let fast_plain = execute_tier2_with_zonemaps(&fast_prog, &[&col], &[Some(&zm)])
        .map_err(|e| e.to_string())?;
    let fast_t0 = execute_tier0_interpreter(&fast_prog, &[&col]).map_err(|e| e.to_string())?;
    assert_scalar_bit_exact(&fast_all_rep.output, &fast_plain.output, "fast tail no-zm");
    assert_scalar_bit_exact(&fast_all_rep.output, &fast_t0.output, "fast tail vs tier0");

    let fp_zm = CountingProvider::new(vec![col.clone()]);
    let fp_zm_ps: [Option<&dyn TileDecodeProvider>; 1] = [Some(&fp_zm)];
    let fast_zm_rep = fast_vp
        .execute_tier2_with_tile_providers(&[&[]], &[Some(&zm)], &fp_zm_ps)
        .map_err(|e| e.to_string())?;
    assert_eq!(
        fp_zm.calls(),
        vec![(0, 0, L1_TILE_LEN), (0, 2 * L1_TILE_LEN, tail)]
    );
    assert_scalar_bit_exact(&fast_zm_rep.output, &fast_plain.output, "fast tail zm");

    // 2. General path with zone map decodes only tile 0 and the tail tile.
    let gen_prog = build_general_program(n, 50.0)?;
    let gen_vp = VerifiedProgram::verify(gen_prog.clone()).map_err(|e| e.to_string())?;
    let gp = CountingProvider::new(vec![col.clone()]);
    let gp_ps: [Option<&dyn TileDecodeProvider>; 1] = [Some(&gp)];
    let gen_rep = gen_vp
        .execute_tier2_with_tile_providers(&[&[]], &[Some(&zm)], &gp_ps)
        .map_err(|e| e.to_string())?;
    assert_eq!(
        gp.calls(),
        vec![(0, 0, L1_TILE_LEN), (0, 2 * L1_TILE_LEN, tail)]
    );
    let gen_plain =
        execute_tier2_with_zonemaps(&gen_prog, &[&col], &[Some(&zm)]).map_err(|e| e.to_string())?;
    let gen_t0 = execute_tier0_interpreter(&gen_prog, &[&col]).map_err(|e| e.to_string())?;
    assert_scalar_bit_exact(&gen_rep.output, &gen_plain.output, "general tail zm");
    assert_scalar_bit_exact(&gen_rep.output, &gen_t0.output, "general tail vs tier0");
    Ok(())
}
