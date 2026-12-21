//! Regression, invariant, differential, and concurrency test suite for Discussion #68
//! Gap E (per-tile decode provider on `VerifiedProgram` in `src/engine.rs`):
//! - AC-1: `tile_provider_fast_path_pruning_zero_and_partial_decode`
//! - AC-2: `tile_provider_bloom_tier_gates_decode_after_bounds_pass`
//! - AC-3: `tile_provider_general_path_exact_survivor_calls_in_order`
//! - AC-4: `tile_provider_error_aborts_fail_closed`
//! - AC-5: `tile_provider_arena_slice_straddling_blocks_and_partial_tiles`
//! - AC-6: `tile_provider_multicore_and_concurrent_reuse_sync`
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
