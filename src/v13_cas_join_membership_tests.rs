//! Discussion #68, Gaps D & C (drive-order item 3, Tymon's 2026-12-16
//! constraints): pair-emitting hash join and constant-set membership (`IN`)
//! in `src/cas.rs` — `exec_hash_join_pairs_{i64,f64}` and
//! `exec_set_membership_{i64,f64}`.
//!
//! Coverage:
//! - Catalog registration of the four new intrinsics (11 total).
//! - Hand-computed cases: empty sides, no matches, duplicate keys on both
//!   sides (full cross product, left-row-major order), output exactly at
//!   capacity, overflow by one (fail-closed `-2` with an exact emitted
//!   prefix), mismatched output slices (`-3`).
//! - Canonical `f64` keys: `-0.0` / `+0.0` cross-matching, `NaN` keys and
//!   values never matching (not even `NaN` vs `NaN`), `±Inf` matching
//!   itself only.
//! - Differential: every primitive against a naive $O(N \cdot M)$ nested
//!   loop reference over deterministic splitmix64-randomized inputs,
//!   comparing the return code and every emitted cell exactly (output
//!   order is part of the contract).

use crate::cas::{
    builtin_intrinsics, exec_hash_join_pairs_f64, exec_hash_join_pairs_i64, exec_hash_join_sum_i64,
    exec_set_membership_f64, exec_set_membership_i64, lookup_intrinsic_by_hash,
    lookup_intrinsic_by_name, IntrinsicKind, HASH_JOIN_ERR_MISMATCH, HASH_JOIN_ERR_OVERFLOW,
    SET_MEMBERSHIP_ERR_OVERFLOW,
};

/// Deterministic splitmix64 PRNG (no external crates, stable across runs).
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, bound: u64) -> u64 {
        self.next_u64() % bound.max(1)
    }
}

/// Naive $O(L \cdot R)$ reference join (i64): left-row-major, right
/// matches in ascending right-index order — the documented output order.
fn naive_join_i64(keys_left: &[i64], keys_right: &[i64]) -> Vec<(i64, i64)> {
    let mut out = Vec::new();
    for (l, &lk) in keys_left.iter().enumerate() {
        for (r, &rk) in keys_right.iter().enumerate() {
            if lk == rk {
                out.push((
                    i64::try_from(l).unwrap_or(-1),
                    i64::try_from(r).unwrap_or(-1),
                ));
            }
        }
    }
    out
}

/// Naive reference join (f64). IEEE `==` already gives the canonical
/// semantics: `-0.0 == +0.0`, `NaN != NaN`, `±Inf == ±Inf`.
fn naive_join_f64(keys_left: &[f64], keys_right: &[f64]) -> Vec<(i64, i64)> {
    let mut out = Vec::new();
    for (l, &lk) in keys_left.iter().enumerate() {
        for (r, &rk) in keys_right.iter().enumerate() {
            if lk == rk {
                out.push((
                    i64::try_from(l).unwrap_or(-1),
                    i64::try_from(r).unwrap_or(-1),
                ));
            }
        }
    }
    out
}

/// Naive $O(N \cdot S)$ reference membership (i64).
fn naive_membership_i64(values: &[i64], set: &[i64]) -> Vec<i64> {
    let mut out = Vec::new();
    for (i, &v) in values.iter().enumerate() {
        if set.contains(&v) {
            out.push(i64::try_from(i).unwrap_or(-1));
        }
    }
    out
}

/// Naive reference membership (f64), IEEE `==` semantics as above.
fn naive_membership_f64(values: &[f64], set: &[f64]) -> Vec<i64> {
    let mut out = Vec::new();
    for (i, &v) in values.iter().enumerate() {
        if set.contains(&v) {
            out.push(i64::try_from(i).unwrap_or(-1));
        }
    }
    out
}

/// Runs the i64 join with the given capacity and returns
/// `(code, pairs_written_prefix)`.
fn run_join_i64(keys_left: &[i64], keys_right: &[i64], cap: usize) -> (i64, Vec<(i64, i64)>) {
    let mut out_l = vec![i64::MIN; cap];
    let mut out_r = vec![i64::MIN; cap];
    let code = exec_hash_join_pairs_i64(keys_left, keys_right, &mut out_l, &mut out_r);
    let n = if code >= 0 {
        usize::try_from(code).unwrap_or(0)
    } else {
        cap
    };
    let pairs: Vec<(i64, i64)> = out_l
        .iter()
        .zip(out_r.iter())
        .take(n)
        .map(|(&a, &b)| (a, b))
        .collect();
    (code, pairs)
}

/// F64 twin of [`run_join_i64`].
fn run_join_f64(keys_left: &[f64], keys_right: &[f64], cap: usize) -> (i64, Vec<(i64, i64)>) {
    let mut out_l = vec![i64::MIN; cap];
    let mut out_r = vec![i64::MIN; cap];
    let code = exec_hash_join_pairs_f64(keys_left, keys_right, &mut out_l, &mut out_r);
    let n = if code >= 0 {
        usize::try_from(code).unwrap_or(0)
    } else {
        cap
    };
    let pairs: Vec<(i64, i64)> = out_l
        .iter()
        .zip(out_r.iter())
        .take(n)
        .map(|(&a, &b)| (a, b))
        .collect();
    (code, pairs)
}

/// Runs the i64 membership scan with the given capacity.
fn run_membership_i64(values: &[i64], set: &[i64], cap: usize) -> (i64, Vec<i64>) {
    let mut out = vec![i64::MIN; cap];
    let code = exec_set_membership_i64(values, set, &mut out);
    let n = if code >= 0 {
        usize::try_from(code).unwrap_or(0)
    } else {
        cap
    };
    (code, out.iter().take(n).copied().collect())
}

/// F64 twin of [`run_membership_i64`].
fn run_membership_f64(values: &[f64], set: &[f64], cap: usize) -> (i64, Vec<i64>) {
    let mut out = vec![i64::MIN; cap];
    let code = exec_set_membership_f64(values, set, &mut out);
    let n = if code >= 0 {
        usize::try_from(code).unwrap_or(0)
    } else {
        cap
    };
    (code, out.iter().take(n).copied().collect())
}

#[test]
fn cas_join_membership_catalog_registration() {
    assert_eq!(builtin_intrinsics().len(), 11);
    let cases = [
        ("std::hash_join_pairs_i64", IntrinsicKind::HashJoinPairsI64),
        ("std::hash_join_pairs_f64", IntrinsicKind::HashJoinPairsF64),
        ("std::set_membership_i64", IntrinsicKind::SetMembershipI64),
        ("std::set_membership_f64", IntrinsicKind::SetMembershipF64),
    ];
    for (name, kind) in cases {
        let desc = lookup_intrinsic_by_name(name);
        assert!(desc.is_some(), "missing intrinsic {name}");
        if let Some(d) = desc {
            assert_eq!(d.kind, kind);
            assert_eq!(lookup_intrinsic_by_hash(d.hash), Some(d));
        }
    }
}

#[test]
fn cas_hash_join_pairs_i64_hand_cases() {
    // Empty sides.
    assert_eq!(run_join_i64(&[], &[1, 2], 4), (0, vec![]));
    assert_eq!(run_join_i64(&[1, 2], &[], 4), (0, vec![]));
    assert_eq!(run_join_i64(&[], &[], 0), (0, vec![]));

    // No matches.
    assert_eq!(run_join_i64(&[1, 2, 3], &[4, 5], 4), (0, vec![]));

    // Basic matches, left-row-major order.
    let (code, pairs) = run_join_i64(&[10, 20, 10], &[20, 10], 8);
    assert_eq!(code, 3);
    assert_eq!(pairs, vec![(0, 1), (1, 0), (2, 1)]);

    // Duplicate keys on both sides: full cross product per left row.
    let (code, pairs) = run_join_i64(&[7, 7], &[7, 7, 7], 8);
    assert_eq!(code, 6);
    assert_eq!(pairs, vec![(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]);

    // Negative and extreme keys.
    let (code, pairs) = run_join_i64(&[-1, i64::MIN, i64::MAX], &[i64::MAX, -1], 8);
    assert_eq!(code, 2);
    assert_eq!(pairs, vec![(0, 1), (2, 0)]);
}

#[test]
fn cas_hash_join_pairs_capacity_and_mismatch() {
    let left = [7_i64, 7];
    let right = [7_i64, 7, 7];
    let full = naive_join_i64(&left, &right);
    assert_eq!(full.len(), 6);

    // Exactly at capacity: success.
    let (code, pairs) = run_join_i64(&left, &right, 6);
    assert_eq!(code, 6);
    assert_eq!(pairs, full);

    // Overflow by one: fail-closed -2, emitted prefix is exact.
    let (code, pairs) = run_join_i64(&left, &right, 5);
    assert_eq!(code, HASH_JOIN_ERR_OVERFLOW);
    let expected_prefix: Vec<(i64, i64)> = full.iter().take(5).copied().collect();
    assert_eq!(pairs, expected_prefix);

    // Zero capacity with matches pending: -2, nothing written.
    let (code, pairs) = run_join_i64(&left, &right, 0);
    assert_eq!(code, HASH_JOIN_ERR_OVERFLOW);
    assert_eq!(pairs, vec![]);

    // Zero capacity and no matches: success 0.
    assert_eq!(run_join_i64(&[1], &[2], 0), (0, vec![]));

    // Mismatched output slices: -3 (both variants).
    let mut out_l = vec![0_i64; 4];
    let mut out_r = vec![0_i64; 3];
    assert_eq!(
        exec_hash_join_pairs_i64(&[1], &[1], &mut out_l, &mut out_r),
        HASH_JOIN_ERR_MISMATCH
    );
    assert_eq!(
        exec_hash_join_pairs_f64(&[1.0], &[1.0], &mut out_l, &mut out_r),
        HASH_JOIN_ERR_MISMATCH
    );
}

#[test]
fn cas_hash_join_pairs_f64_canonical_keys() {
    // -0.0 / +0.0 cross-matching in both directions.
    assert_eq!(run_join_f64(&[-0.0], &[0.0], 2), (1, vec![(0, 0)]));
    assert_eq!(run_join_f64(&[0.0], &[-0.0], 2), (1, vec![(0, 0)]));
    assert_eq!(
        run_join_f64(&[-0.0, 0.0], &[-0.0], 4),
        (2, vec![(0, 0), (1, 0)])
    );

    // NaN never matches, not even NaN.
    assert_eq!(run_join_f64(&[f64::NAN], &[f64::NAN], 2), (0, vec![]));
    assert_eq!(
        run_join_f64(&[f64::NAN, 1.5], &[1.5, f64::NAN], 4),
        (1, vec![(1, 0)])
    );

    // ±Inf matches itself only.
    assert_eq!(
        run_join_f64(&[f64::INFINITY], &[f64::INFINITY], 2),
        (1, vec![(0, 0)])
    );
    assert_eq!(
        run_join_f64(&[f64::NEG_INFINITY], &[f64::INFINITY], 2),
        (0, vec![])
    );
    assert_eq!(
        run_join_f64(
            &[f64::NEG_INFINITY, f64::INFINITY],
            &[f64::INFINITY, f64::NEG_INFINITY],
            4
        ),
        (2, vec![(0, 1), (1, 0)])
    );

    // Fractional keys and duplicates.
    let (code, pairs) = run_join_f64(&[0.75, -2.5, 0.75], &[0.75, 0.75], 8);
    assert_eq!(code, 4);
    assert_eq!(pairs, vec![(0, 0), (0, 1), (2, 0), (2, 1)]);
}

#[test]
fn cas_set_membership_hand_cases() {
    // i64: basic, duplicates in the set collapse, order is scan order.
    assert_eq!(
        run_membership_i64(&[5, 1, 5, 9, 1], &[1, 5, 5], 8),
        (4, vec![0, 1, 2, 4])
    );
    // Empty set / empty values / no members.
    assert_eq!(run_membership_i64(&[1, 2], &[], 4), (0, vec![]));
    assert_eq!(run_membership_i64(&[], &[1], 4), (0, vec![]));
    assert_eq!(run_membership_i64(&[1, 2], &[3], 4), (0, vec![]));
    // Extreme keys.
    assert_eq!(
        run_membership_i64(&[i64::MIN, 0, i64::MAX], &[i64::MAX, i64::MIN], 4),
        (2, vec![0, 2])
    );

    // i64 overflow: exact capacity succeeds, one less fails closed with
    // an exact prefix.
    let values = [1_i64, 2, 3, 4];
    let set = [4_i64, 3, 2, 1];
    assert_eq!(run_membership_i64(&values, &set, 4), (4, vec![0, 1, 2, 3]));
    let (code, prefix) = run_membership_i64(&values, &set, 3);
    assert_eq!(code, SET_MEMBERSHIP_ERR_OVERFLOW);
    assert_eq!(prefix, vec![0, 1, 2]);
    assert_eq!(
        run_membership_i64(&values, &set, 0),
        (SET_MEMBERSHIP_ERR_OVERFLOW, vec![])
    );

    // f64: -0.0 is a member of {+0.0} and vice versa.
    assert_eq!(run_membership_f64(&[-0.0], &[0.0], 2), (1, vec![0]));
    assert_eq!(run_membership_f64(&[0.0], &[-0.0], 2), (1, vec![0]));
    // NaN in the set matches nothing; a NaN value is never a member.
    assert_eq!(run_membership_f64(&[f64::NAN], &[f64::NAN], 2), (0, vec![]));
    assert_eq!(
        run_membership_f64(&[f64::NAN, 2.5], &[2.5, f64::NAN], 4),
        (1, vec![1])
    );
    // ±Inf matches itself only.
    assert_eq!(
        run_membership_f64(&[f64::INFINITY, f64::NEG_INFINITY], &[f64::INFINITY], 4),
        (1, vec![0])
    );
    // f64 overflow parity with the i64 variant.
    let (code, prefix) = run_membership_f64(&[1.0, 2.0, 3.0], &[3.0, 2.0, 1.0], 2);
    assert_eq!(code, SET_MEMBERSHIP_ERR_OVERFLOW);
    assert_eq!(prefix, vec![0, 1]);
}

#[test]
fn cas_join_membership_differential_randomized() {
    let mut rng = SplitMix64(0x68_6a_70_31);

    // i64 join: small key domain -> heavy duplication and cross products.
    for _case in 0..24 {
        let l_len = usize::try_from(rng.below(40)).unwrap_or(0);
        let r_len = usize::try_from(rng.below(40)).unwrap_or(0);
        let left: Vec<i64> = (0..l_len)
            .map(|_| i64::try_from(rng.below(9)).unwrap_or(0) - 4)
            .collect();
        let right: Vec<i64> = (0..r_len)
            .map(|_| i64::try_from(rng.below(9)).unwrap_or(0) - 4)
            .collect();
        let expected = naive_join_i64(&left, &right);
        let (code, pairs) = run_join_i64(&left, &right, expected.len());
        assert_eq!(code, i64::try_from(expected.len()).unwrap_or(-1));
        assert_eq!(pairs, expected);
        if !expected.is_empty() {
            let (code, prefix) = run_join_i64(&left, &right, expected.len() - 1);
            assert_eq!(code, HASH_JOIN_ERR_OVERFLOW);
            let exp_prefix: Vec<(i64, i64)> =
                expected.iter().take(expected.len() - 1).copied().collect();
            assert_eq!(prefix, exp_prefix);
        }
    }

    // Large-ish i64 join: 5,000 x 3,000 over a 500-key domain.
    let big_left: Vec<i64> = (0..5_000)
        .map(|_| i64::try_from(rng.below(500)).unwrap_or(0))
        .collect();
    let big_right: Vec<i64> = (0..3_000)
        .map(|_| i64::try_from(rng.below(500)).unwrap_or(0))
        .collect();
    let expected = naive_join_i64(&big_left, &big_right);
    let (code, pairs) = run_join_i64(&big_left, &big_right, expected.len());
    assert_eq!(code, i64::try_from(expected.len()).unwrap_or(-1));
    assert_eq!(pairs, expected);

    // f64 join: pool mixes fractions, signed zeros, ±Inf and NaN.
    let pool: [f64; 10] = [
        -0.0,
        0.0,
        0.75,
        -2.5,
        1.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        42.25,
        -0.75,
    ];
    for _case in 0..24 {
        let l_len = usize::try_from(rng.below(30)).unwrap_or(0);
        let r_len = usize::try_from(rng.below(30)).unwrap_or(0);
        let pick = |rng: &mut SplitMix64| -> f64 {
            let idx = usize::try_from(rng.below(10)).unwrap_or(0);
            pool.get(idx).copied().unwrap_or(0.0)
        };
        let left: Vec<f64> = (0..l_len).map(|_| pick(&mut rng)).collect();
        let right: Vec<f64> = (0..r_len).map(|_| pick(&mut rng)).collect();
        let expected = naive_join_f64(&left, &right);
        let (code, pairs) = run_join_f64(&left, &right, expected.len());
        assert_eq!(code, i64::try_from(expected.len()).unwrap_or(-1));
        assert_eq!(pairs, expected);
    }

    // Membership differential, both key types.
    for _case in 0..24 {
        let n_len = usize::try_from(rng.below(60)).unwrap_or(0);
        let s_len = usize::try_from(rng.below(20)).unwrap_or(0);
        let values: Vec<i64> = (0..n_len)
            .map(|_| i64::try_from(rng.below(12)).unwrap_or(0) - 6)
            .collect();
        let set: Vec<i64> = (0..s_len)
            .map(|_| i64::try_from(rng.below(12)).unwrap_or(0) - 6)
            .collect();
        let expected = naive_membership_i64(&values, &set);
        let (code, idx) = run_membership_i64(&values, &set, expected.len());
        assert_eq!(code, i64::try_from(expected.len()).unwrap_or(-1));
        assert_eq!(idx, expected);
        if !expected.is_empty() {
            let (code, prefix) = run_membership_i64(&values, &set, expected.len() - 1);
            assert_eq!(code, SET_MEMBERSHIP_ERR_OVERFLOW);
            let exp_prefix: Vec<i64> = expected.iter().take(expected.len() - 1).copied().collect();
            assert_eq!(prefix, exp_prefix);
        }
    }
    for _case in 0..24 {
        let n_len = usize::try_from(rng.below(40)).unwrap_or(0);
        let s_len = usize::try_from(rng.below(12)).unwrap_or(0);
        let pick = |rng: &mut SplitMix64| -> f64 {
            let idx = usize::try_from(rng.below(10)).unwrap_or(0);
            pool.get(idx).copied().unwrap_or(0.0)
        };
        let values: Vec<f64> = (0..n_len).map(|_| pick(&mut rng)).collect();
        let set: Vec<f64> = (0..s_len).map(|_| pick(&mut rng)).collect();
        let expected = naive_membership_f64(&values, &set);
        let (code, idx) = run_membership_f64(&values, &set, expected.len());
        assert_eq!(code, i64::try_from(expected.len()).unwrap_or(-1));
        assert_eq!(idx, expected);
    }
}

/// Regression for the PR #107 review: the old low-bit Fibonacci mask put
/// every exact-integer f64 (and shifted i64) key into bucket 0. A genuine
/// 64-bit avalanche must spread them across the table.
#[test]
fn cas_table_index_avalanche_spreads_f64_and_shifted_i64_keys() {
    const MASK: usize = 65_535;
    let f64_buckets: std::collections::BTreeSet<usize> = (0..10_000_u32)
        .map(|i| crate::cas::cas_table_index(f64::from(i).to_bits(), MASK))
        .collect();
    assert!(
        f64_buckets.len() >= 9_000,
        "f64 integer keys only filled {} / 65536 buckets",
        f64_buckets.len()
    );

    let packed_buckets: std::collections::BTreeSet<usize> = (0..1_024_u64)
        .map(|i| crate::cas::cas_table_index((i << 32) | (i << 16), MASK))
        .collect();
    assert!(
        packed_buckets.len() >= 950,
        "shifted i64 keys only filled {} / 65536 buckets",
        packed_buckets.len()
    );
}

/// Large all-distinct f64 key domain: catches the pathological O(R^2) bucket-0
/// probing path functionally as well as the direct bucket-distribution test.
#[test]
fn cas_large_distinct_integer_f64_join_and_membership() {
    let n = 5_000_usize;
    let keys: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let mut out_l = vec![-1_i64; n];
    let mut out_r = vec![-1_i64; n];
    let code = exec_hash_join_pairs_f64(&keys, &keys, &mut out_l, &mut out_r);
    assert_eq!(code, i64::try_from(n).unwrap_or(-1));
    for (i, (&l, &r)) in out_l.iter().zip(out_r.iter()).enumerate() {
        assert_eq!((l, r), (i as i64, i as i64));
    }

    let mut out_idx = vec![-1_i64; n];
    let code = exec_set_membership_f64(&keys, &keys, &mut out_idx);
    assert_eq!(code, i64::try_from(n).unwrap_or(-1));
    for (i, &slot) in out_idx.iter().enumerate() {
        assert_eq!(slot, i as i64);
    }
}

/// Regression for issue #112: the legacy hash_join_sum_i64 slot function used
/// only the low bits of `key * FIB`, so keys shifted left (or round numbers)
/// collapsed into a single probing chain. Both loops now use the avalanche helper.
#[test]
fn cas_hash_join_sum_i64_shifted_keys_spread_and_sum_correctly() {
    const MASK: usize = 65_535;
    let shifted_buckets: std::collections::BTreeSet<usize> = (0..10_000_u64)
        .map(|i| crate::cas::cas_table_index(i << 32, MASK))
        .collect();
    assert!(
        shifted_buckets.len() >= 9_000,
        "i<<32 keys only filled {} / 65536 buckets",
        shifted_buckets.len()
    );

    // Results must be unchanged after routing build and probe through cas_table_index.
    let n = 5_000_i64;
    let keys_left: Vec<i64> = (0..n).map(|i| i << 32).collect();
    let vals_left: Vec<i64> = (1..=n).collect();
    let keys_right: Vec<i64> = keys_left.iter().rev().copied().collect();
    assert_eq!(
        exec_hash_join_sum_i64(&keys_left, &vals_left, &keys_right),
        n * (n + 1) / 2
    );
}
