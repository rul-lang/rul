//! Content-Addressed Store (`rul-cas`) & Multi-Type Verified Intrinsics (`I64`, `U8`, `F64`).
//!
//! Replaces traditional source-code package managers with a zero-dependency,
//! content-addressed registry of verified 64-bit hashes and high-throughput
//! multi-type columnar operators (`SortI64Asc`, `HashJoinSumI64`, `GroupByBucketSumI64`,
//! `GroupBySegmentedI64` / `GroupBySegmentedF64`, `HashJoinPairsI64` / `HashJoinPairsF64`,
//! `SetMembershipI64` / `SetMembershipF64`, `SimdScanCountByteU8`).

use std::collections::BTreeMap;
use std::fmt;

use crate::bytecode::RulProgram;
use crate::verifier::{verify_program, VerifiedSummary, VerifyDiagnostic};

const FNV_OFFSET_BASIS_64: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME_64: u64 = 0x0100_0000_01b3;

/// Deterministic 64-bit content-addressed identifier for a verified `.rl` graph or intrinsic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CasHash(pub u64);

impl CasHash {
    /// Computes the FNV-1a 64-bit hash of an arbitrary byte slice (e.g., an intrinsic name).
    #[must_use]
    pub const fn from_bytes(mut bytes: &[u8]) -> Self {
        let mut hash = FNV_OFFSET_BASIS_64;
        while let [first, rest @ ..] = bytes {
            hash ^= *first as u64;
            hash = hash.wrapping_mul(FNV_PRIME_64);
            bytes = rest;
        }
        Self(hash)
    }

    /// Computes the deterministic 64-bit hash of a canonical intrinsic symbol name.
    #[must_use]
    pub const fn from_name(name: &str) -> Self {
        Self::from_bytes(name.as_bytes())
    }

    /// Computes the deterministic 64-bit content hash of a `.rl` binary program.
    #[must_use]
    pub fn from_program(program: &RulProgram) -> Self {
        Self(program.compute_graph_hash())
    }
}

impl fmt::Display for CasHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "0x{:016x}", self.0)
    }
}

/// Built-in verified multi-type columnar and byte-stream intrinsics (`I64`, `U8`, `F64`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntrinsicKind {
    /// Sort a columnar `i64` slice in ascending order (`std::sort_i64_asc`).
    SortI64Asc,
    /// Equi-join `keys_left: &[i64]` (with `vals_left: &[i64]`) against `keys_right: &[i64]`
    /// and accumulate the joined sum (`std::hash_join_sum_i64`).
    HashJoinSumI64,
    /// Group `vals: &[i64]` by `keys: &[i64]` modulo bucket count and sum each bucket
    /// (`std::group_by_bucket_sum_i64`).
    GroupByBucketSumI64,
    /// Segmented group-by over a sorted `i64` key column (`std::group_by_segmented_i64`),
    /// the `src/cas.rs` twin of `stdlib/group_by.rul` (Discussion #78).
    GroupBySegmentedI64,
    /// Segmented group-by over a sorted `f64` key column (`std::group_by_segmented_f64`),
    /// the `src/cas.rs` twin of `stdlib/group_by.rul` (Discussion #78).
    GroupBySegmentedF64,
    /// Pair-emitting equi-join over `i64` key columns into a caller-supplied
    /// bounded pair buffer (`std::hash_join_pairs_i64`, Discussion #68 Gap D).
    HashJoinPairsI64,
    /// Pair-emitting equi-join over `f64` key columns with canonical
    /// `-0.0` / `NaN` key handling (`std::hash_join_pairs_f64`, Discussion #68 Gap D).
    HashJoinPairsF64,
    /// Constant-set membership (`col IN (set)`) over an `i64` column, emitting
    /// matching row indices into a caller-supplied bounded buffer
    /// (`std::set_membership_i64`, Discussion #68 Gap C).
    SetMembershipI64,
    /// Constant-set membership over an `f64` column with canonical
    /// `-0.0` / `NaN` handling (`std::set_membership_f64`, Discussion #68 Gap C).
    SetMembershipF64,
    /// Scan a raw `u8` byte slice (`&[u8]`) and count occurrences of a target byte
    /// (`std::simd_scan_byte_u8`).
    SimdScanCountByteU8,
    /// Compute the deterministic 64-bit FNV-1a digest of a `u8` byte slice
    /// (`std::fnv1a_hash_u8`).
    Fnv1aHashU8,
}

/// Metadata for a content-addressed verified intrinsic in `rul-cas`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IntrinsicDescriptor {
    /// Deterministic 64-bit content-addressed hash.
    pub hash: CasHash,
    /// Canonical symbol name (e.g. `"std::hash_join_sum_i64"`).
    pub name: &'static str,
    /// Type signature in Rul columnar notation.
    pub signature: &'static str,
    /// Underlying intrinsic implementation kind.
    pub kind: IntrinsicKind,
}

const BUILTIN_INTRINSICS: [IntrinsicDescriptor; 11] = [
    IntrinsicDescriptor {
        hash: CasHash::from_name("std::sort_i64_asc"),
        name: "std::sort_i64_asc",
        signature: "(col: i64x8) -> i64x8",
        kind: IntrinsicKind::SortI64Asc,
    },
    IntrinsicDescriptor {
        hash: CasHash::from_name("std::hash_join_sum_i64"),
        name: "std::hash_join_sum_i64",
        signature: "(keys_l: i64x8, vals_l: i64x8, keys_r: i64x8) -> i64x1",
        kind: IntrinsicKind::HashJoinSumI64,
    },
    IntrinsicDescriptor {
        hash: CasHash::from_name("std::group_by_bucket_sum_i64"),
        name: "std::group_by_bucket_sum_i64",
        signature: "(keys: i64x8, vals: i64x8, buckets: u32) -> i64x8",
        kind: IntrinsicKind::GroupByBucketSumI64,
    },
    IntrinsicDescriptor {
        hash: CasHash::from_name("std::group_by_segmented_i64"),
        name: "std::group_by_segmented_i64",
        signature: "(keys: i64x8, vals: i64x8) -> (keys: i64x8, counts: i64x8, sums: i64x8, mins: i64x8, maxs: i64x8)",
        kind: IntrinsicKind::GroupBySegmentedI64,
    },
    IntrinsicDescriptor {
        hash: CasHash::from_name("std::group_by_segmented_f64"),
        name: "std::group_by_segmented_f64",
        signature: "(keys: f64x8, vals: f64x8) -> (keys: f64x8, counts: i64x8, sums: f64x8, mins: f64x8, maxs: f64x8)",
        kind: IntrinsicKind::GroupBySegmentedF64,
    },
    IntrinsicDescriptor {
        hash: CasHash::from_name("std::hash_join_pairs_i64"),
        name: "std::hash_join_pairs_i64",
        signature: "(keys_l: i64x8, keys_r: i64x8) -> (idx_l: i64x8, idx_r: i64x8)",
        kind: IntrinsicKind::HashJoinPairsI64,
    },
    IntrinsicDescriptor {
        hash: CasHash::from_name("std::hash_join_pairs_f64"),
        name: "std::hash_join_pairs_f64",
        signature: "(keys_l: f64x8, keys_r: f64x8) -> (idx_l: i64x8, idx_r: i64x8)",
        kind: IntrinsicKind::HashJoinPairsF64,
    },
    IntrinsicDescriptor {
        hash: CasHash::from_name("std::set_membership_i64"),
        name: "std::set_membership_i64",
        signature: "(col: i64x8, set: i64x8) -> i64x8",
        kind: IntrinsicKind::SetMembershipI64,
    },
    IntrinsicDescriptor {
        hash: CasHash::from_name("std::set_membership_f64"),
        name: "std::set_membership_f64",
        signature: "(col: f64x8, set: f64x8) -> i64x8",
        kind: IntrinsicKind::SetMembershipF64,
    },
    IntrinsicDescriptor {
        hash: CasHash::from_name("std::simd_scan_byte_u8"),
        name: "std::simd_scan_byte_u8",
        signature: "(bytes: u8x64, needle: u8) -> i64x1",
        kind: IntrinsicKind::SimdScanCountByteU8,
    },
    IntrinsicDescriptor {
        hash: CasHash::from_name("std::fnv1a_hash_u8"),
        name: "std::fnv1a_hash_u8",
        signature: "(bytes: u8x64) -> u64x1",
        kind: IntrinsicKind::Fnv1aHashU8,
    },
];

/// Returns the static catalog of built-in content-addressed intrinsics.
#[must_use]
pub const fn builtin_intrinsics() -> &'static [IntrinsicDescriptor] {
    &BUILTIN_INTRINSICS
}

/// Looks up a built-in intrinsic by its 64-bit [`CasHash`].
#[must_use]
pub fn lookup_intrinsic_by_hash(hash: CasHash) -> Option<IntrinsicDescriptor> {
    BUILTIN_INTRINSICS.iter().copied().find(|d| d.hash == hash)
}

/// Looks up a built-in intrinsic by its canonical name (e.g., `"std::hash_join_sum_i64"`).
#[must_use]
pub fn lookup_intrinsic_by_name(name: &str) -> Option<IntrinsicDescriptor> {
    let target = CasHash::from_name(name);
    lookup_intrinsic_by_hash(target)
}

/// Executes `std::sort_i64_asc` on an `i64` column, returning a sorted column.
#[must_use]
pub fn exec_sort_i64_asc(input: &[i64]) -> Vec<i64> {
    let mut out = input.to_vec();
    out.sort_unstable();
    out
}

/// Executes `std::hash_join_sum_i64` (`SELECT SUM(l.val) FROM left l JOIN right r ON l.key = r.key`)
/// using a cache-friendly open-addressed power-of-two hash table with zero external dependencies.
#[must_use]
pub fn exec_hash_join_sum_i64(keys_left: &[i64], vals_left: &[i64], keys_right: &[i64]) -> i64 {
    let n = keys_left.len().min(vals_left.len());
    if n == 0 || keys_right.is_empty() {
        return 0;
    }

    let cap = (n.saturating_mul(2)).next_power_of_two().max(16);
    let mask = cap - 1;
    let mut occupied = vec![false; cap];
    let mut slot_keys = vec![0_i64; cap];
    let mut slot_sums = vec![0_i64; cap];

    for (&k, &v) in keys_left.iter().zip(vals_left.iter()).take(n) {
        let mut idx = (k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) as usize & mask;
        for _ in 0..cap {
            let is_occ = occupied.get(idx).copied().unwrap_or(false);
            if !is_occ {
                if let Some(occ_ref) = occupied.get_mut(idx) {
                    *occ_ref = true;
                }
                if let Some(k_ref) = slot_keys.get_mut(idx) {
                    *k_ref = k;
                }
                if let Some(s_ref) = slot_sums.get_mut(idx) {
                    *s_ref = v;
                }
                break;
            } else if slot_keys.get(idx).copied() == Some(k) {
                if let Some(s_ref) = slot_sums.get_mut(idx) {
                    *s_ref = s_ref.wrapping_add(v);
                }
                break;
            }
            idx = (idx + 1) & mask;
        }
    }

    let mut total_joined_sum: i64 = 0;
    for &probe_key in keys_right {
        let mut idx = (probe_key as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) as usize & mask;
        for _ in 0..cap {
            let is_occ = occupied.get(idx).copied().unwrap_or(false);
            if !is_occ {
                break;
            }
            if slot_keys.get(idx).copied() == Some(probe_key) {
                let matched_val = slot_sums.get(idx).copied().unwrap_or(0);
                total_joined_sum = total_joined_sum.wrapping_add(matched_val);
                break;
            }
            idx = (idx + 1) & mask;
        }
    }

    total_joined_sum
}

/// Executes `std::group_by_bucket_sum_i64`, aggregating `vals` into `bucket_count` buckets
/// indexed by `key.rem_euclid(bucket_count)`.
#[must_use]
pub fn exec_group_by_bucket_sum_i64(keys: &[i64], vals: &[i64], bucket_count: usize) -> Vec<i64> {
    let buckets = bucket_count.clamp(1, 65_536);
    let mut agg = vec![0_i64; buckets];
    let buckets_i64 = i64::try_from(buckets).unwrap_or(1);

    for (&k, &v) in keys.iter().zip(vals.iter()) {
        let b = usize::try_from(k.rem_euclid(buckets_i64)).unwrap_or(0);
        if let Some(slot) = agg.get_mut(b) {
            *slot = slot.wrapping_add(v);
        }
    }
    agg
}

/// Error code returned by the segmented group-by primitives (and by
/// `stdlib/group_by.rul`) when the key column is not sorted ascending
/// (Discussion #78, Option A fail-closed in-pass sortedness check).
pub const GROUP_BY_ERR_UNSORTED: i64 = -1;

/// Error code returned when the number of distinct groups exceeds the
/// declared output capacity `G_max` (fail-closed, never truncation).
pub const GROUP_BY_ERR_OVERFLOW: i64 = -2;

/// Error code returned on slice length mismatch, or on a `NaN` key in the
/// `f64` variant.
pub const GROUP_BY_ERR_MISMATCH: i64 = -3;

/// The five caller-provided output slices of the segmented group-by
/// primitives, in canonical order: keys, counts, sums, mins, maxs.
type GroupByOutsI64<'a> = (
    &'a mut [i64],
    &'a mut [i64],
    &'a mut [i64],
    &'a mut [i64],
    &'a mut [i64],
);

/// F64-keyed twin of [`GroupByOutsI64`] (counts stay `i64`).
type GroupByOutsF64<'a> = (
    &'a mut [f64],
    &'a mut [i64],
    &'a mut [f64],
    &'a mut [f64],
    &'a mut [f64],
);

/// Writes one completed group at index `g`. Callers guarantee `g < cap`
/// (the overflow check runs before any flush that could pass `cap`), and
/// the five output slices were length-validated to a common `cap`, so the
/// `get_mut` misses cannot occur; they keep the write panic-free under
/// the crate's `deny(clippy::indexing_slicing)` rule.
#[inline]
fn flush_group_i64(
    (out_keys, out_counts, out_sums, out_mins, out_maxs): GroupByOutsI64<'_>,
    g: usize,
    key: i64,
    cnt: i64,
    sum: i64,
    mn: i64,
    mx: i64,
) {
    if let (Some(k), Some(c), Some(s), Some(lo), Some(hi)) = (
        out_keys.get_mut(g),
        out_counts.get_mut(g),
        out_sums.get_mut(g),
        out_mins.get_mut(g),
        out_maxs.get_mut(g),
    ) {
        *k = key;
        *c = cnt;
        *s = sum;
        *lo = mn;
        *hi = mx;
    }
}

/// F64 twin of [`flush_group_i64`].
#[inline]
fn flush_group_f64(
    (out_keys, out_counts, out_sums, out_mins, out_maxs): GroupByOutsF64<'_>,
    g: usize,
    key: f64,
    cnt: i64,
    sum: f64,
    mn: f64,
    mx: f64,
) {
    if let (Some(k), Some(c), Some(s), Some(lo), Some(hi)) = (
        out_keys.get_mut(g),
        out_counts.get_mut(g),
        out_sums.get_mut(g),
        out_mins.get_mut(g),
        out_maxs.get_mut(g),
    ) {
        *k = key;
        *c = cnt;
        *s = sum;
        *lo = mn;
        *hi = mx;
    }
}

/// Executes `std::group_by_segmented_i64`: single-pass segmented group-by over
/// a **sorted** `i64` key column (Discussion #78, Option A + C semantics,
/// twin of `stdlib/group_by.rul`'s `grp::group_by_i64`).
///
/// Writes the `G` distinct keys (ascending) and per-group `count` / `sum` /
/// `min` / `max` into the caller-provided output slices, whose common length
/// is the declared capacity `G_max`, and returns `G >= 0`. Sortedness is a
/// caller precondition checked fail-closed in the same single $O(N)$ pass
/// (one comparison per row): the first out-of-order key aborts with
/// [`GROUP_BY_ERR_UNSORTED`]. More distinct groups than `G_max` aborts with
/// [`GROUP_BY_ERR_OVERFLOW`] (never truncation). `vals.len() != keys.len()`,
/// or output slices of differing lengths, return [`GROUP_BY_ERR_MISMATCH`].
/// On an error return the output slices may hold a prefix of completed
/// groups; only the return code is meaningful.
///
/// Sums accumulate with wrapping `i64` arithmetic, matching the Rul `Add`
/// opcode. Composite keys are the caller's job: pack dictionary IDs
/// most-significant-first into one `i64` (e.g. `(src << 32) | (dst << 16) |
/// kind`), which preserves lexicographic order under a single comparison.
///
/// Time $O(N)$, extra space $O(1)$ beyond the caller's output slices.
#[must_use]
pub fn exec_group_by_segmented_i64(
    keys: &[i64],
    vals: &[i64],
    out_keys: &mut [i64],
    out_counts: &mut [i64],
    out_sums: &mut [i64],
    out_mins: &mut [i64],
    out_maxs: &mut [i64],
) -> i64 {
    if vals.len() != keys.len() {
        return GROUP_BY_ERR_MISMATCH;
    }
    let cap = out_keys.len();
    if out_counts.len() != cap
        || out_sums.len() != cap
        || out_mins.len() != cap
        || out_maxs.len() != cap
    {
        return GROUP_BY_ERR_MISMATCH;
    }
    let mut g: usize = 0;
    let mut started = false;
    let mut cur: i64 = 0;
    let mut cnt: i64 = 0;
    let mut sum: i64 = 0;
    let mut mn: i64 = 0;
    let mut mx: i64 = 0;
    let mut prev: i64 = 0;
    for (i, (&k, &v)) in keys.iter().zip(vals.iter()).enumerate() {
        if i > 0 && k < prev {
            return GROUP_BY_ERR_UNSORTED;
        }
        prev = k;
        if !started || k != cur {
            if started {
                flush_group_i64(
                    (out_keys, out_counts, out_sums, out_mins, out_maxs),
                    g,
                    cur,
                    cnt,
                    sum,
                    mn,
                    mx,
                );
                g += 1;
            }
            if g >= cap {
                return GROUP_BY_ERR_OVERFLOW;
            }
            cur = k;
            cnt = 1;
            sum = v;
            mn = v;
            mx = v;
            started = true;
        } else {
            cnt = cnt.wrapping_add(1);
            sum = sum.wrapping_add(v);
            if v < mn {
                mn = v;
            }
            if v > mx {
                mx = v;
            }
        }
    }
    if started {
        flush_group_i64(
            (out_keys, out_counts, out_sums, out_mins, out_maxs),
            g,
            cur,
            cnt,
            sum,
            mn,
            mx,
        );
        g += 1;
    }
    i64::try_from(g).unwrap_or(i64::MAX)
}

/// Executes `std::group_by_segmented_f64`: single-pass segmented group-by over
/// a **sorted** `f64` key column (Discussion #78, Option A + C semantics,
/// twin of `stdlib/group_by.rul`'s `grp::group_by_f64`).
///
/// Same contract as [`exec_group_by_segmented_i64`], with two `f64`
/// specifics: a `NaN` key anywhere in the column aborts with
/// [`GROUP_BY_ERR_MISMATCH`] (checked per row in the same pass), and
/// within-segment summation is pinned to **strictly ascending index order**
/// (sequential accumulation, no tree/lane folding), so grouped `f64` sums are
/// bit-exact against a sequential reference on every tier (Discussion #78,
/// Q5). `-0.0` and `0.0` keys compare equal and form one group; the emitted
/// group key is canonicalized as `k + 0.0`, so a group whose first key is
/// `-0.0` emits `+0.0` (matching the `stdlib/group_by.rul` twin, and the
/// `-0.0 -> +0.0` canonicalization downstream hash consumers apply).
/// `NaN` *values* are not rejected: they poison their group's sum (IEEE)
/// and are ignored by `min` / `max` unless one seeds the group.
///
/// Time $O(N)$, extra space $O(1)$ beyond the caller's output slices.
#[must_use]
pub fn exec_group_by_segmented_f64(
    keys: &[f64],
    vals: &[f64],
    out_keys: &mut [f64],
    out_counts: &mut [i64],
    out_sums: &mut [f64],
    out_mins: &mut [f64],
    out_maxs: &mut [f64],
) -> i64 {
    if vals.len() != keys.len() {
        return GROUP_BY_ERR_MISMATCH;
    }
    let cap = out_keys.len();
    if out_counts.len() != cap
        || out_sums.len() != cap
        || out_mins.len() != cap
        || out_maxs.len() != cap
    {
        return GROUP_BY_ERR_MISMATCH;
    }
    let mut g: usize = 0;
    let mut started = false;
    let mut cur: f64 = 0.0;
    let mut cnt: i64 = 0;
    let mut sum: f64 = 0.0;
    let mut mn: f64 = 0.0;
    let mut mx: f64 = 0.0;
    let mut prev: f64 = 0.0;
    for (i, (&k, &v)) in keys.iter().zip(vals.iter()).enumerate() {
        if k.is_nan() {
            return GROUP_BY_ERR_MISMATCH;
        }
        if i > 0 && k < prev {
            return GROUP_BY_ERR_UNSORTED;
        }
        prev = k;
        if !started || k != cur {
            if started {
                flush_group_f64(
                    (out_keys, out_counts, out_sums, out_mins, out_maxs),
                    g,
                    cur,
                    cnt,
                    sum,
                    mn,
                    mx,
                );
                g += 1;
            }
            if g >= cap {
                return GROUP_BY_ERR_OVERFLOW;
            }
            // Canonicalize the emitted key: -0.0 + 0.0 == +0.0, every
            // other (non-NaN) key is unchanged by + 0.0.
            cur = k + 0.0;
            cnt = 1;
            sum = v;
            mn = v;
            mx = v;
            started = true;
        } else {
            cnt = cnt.wrapping_add(1);
            sum += v;
            if v < mn {
                mn = v;
            }
            if v > mx {
                mx = v;
            }
        }
    }
    if started {
        flush_group_f64(
            (out_keys, out_counts, out_sums, out_mins, out_maxs),
            g,
            cur,
            cnt,
            sum,
            mn,
            mx,
        );
        g += 1;
    }
    i64::try_from(g).unwrap_or(i64::MAX)
}

/// Counts the distinct keys of a **sorted** `i64` key column in one pass —
/// the `count_distinct` companion of [`exec_group_by_segmented_i64`]: for a
/// sorted column the distinct count equals the group count `G` that the
/// segmented scan would return, computed here without materializing groups.
///
/// Returns `G >= 0`, or [`GROUP_BY_ERR_UNSORTED`] on the first out-of-order
/// key. Time $O(N)$, space $O(1)$.
#[must_use]
pub fn exec_count_distinct_sorted_i64(keys: &[i64]) -> i64 {
    let mut distinct: i64 = 0;
    let mut prev: i64 = 0;
    for (i, &k) in keys.iter().enumerate() {
        if i > 0 {
            if k < prev {
                return GROUP_BY_ERR_UNSORTED;
            }
            if k != prev {
                distinct = distinct.wrapping_add(1);
            }
        } else {
            distinct = 1;
        }
        prev = k;
    }
    distinct
}

/// Counts the distinct keys of a **sorted** `f64` key column in one pass —
/// the `count_distinct` companion of [`exec_group_by_segmented_f64`].
///
/// Returns `G >= 0`, [`GROUP_BY_ERR_UNSORTED`] on the first out-of-order
/// key, or [`GROUP_BY_ERR_MISMATCH`] on a `NaN` key. `-0.0` and `0.0` count
/// as one distinct key. Time $O(N)$, space $O(1)$.
#[must_use]
pub fn exec_count_distinct_sorted_f64(keys: &[f64]) -> i64 {
    let mut distinct: i64 = 0;
    let mut prev: f64 = 0.0;
    for (i, &k) in keys.iter().enumerate() {
        if k.is_nan() {
            return GROUP_BY_ERR_MISMATCH;
        }
        if i > 0 {
            if k < prev {
                return GROUP_BY_ERR_UNSORTED;
            }
            if k != prev {
                distinct = distinct.wrapping_add(1);
            }
        } else {
            distinct = 1;
        }
        prev = k;
    }
    distinct
}

/// Error code returned by the pair-emitting hash join primitives when the
/// number of joined pairs exceeds the caller-supplied output capacity
/// (fail-closed, never truncation — same `-2` convention as
/// [`GROUP_BY_ERR_OVERFLOW`]).
pub const HASH_JOIN_ERR_OVERFLOW: i64 = -2;

/// Error code returned by the pair-emitting hash join primitives when the
/// two output slices have differing lengths (same `-3` convention as
/// [`GROUP_BY_ERR_MISMATCH`]).
pub const HASH_JOIN_ERR_MISMATCH: i64 = -3;

/// Error code returned by the constant-set membership primitives when the
/// number of matching rows exceeds the caller-supplied output capacity
/// (fail-closed, never truncation).
pub const SET_MEMBERSHIP_ERR_OVERFLOW: i64 = -2;

/// Deterministic SplitMix64 finalizer for canonical key-bit patterns.
///
/// A raw `bits * FIB & mask` only depends on the low `log2(cap)` bits of
/// the input. IEEE-754 `f64` patterns keep sign/exponent/mantissa in the
/// high bits, so exact integers, dyadic fractions, `±0.0` and `±Inf` all
/// have zero low bits and collided in bucket 0. The finalizer avalanche-mixes
/// every input bit across the low bits (same on every platform and run —
/// no `RandomState`), so join/membership results stay bit-exact reproducible.
#[inline]
fn cas_mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Table slot for a canonical key-bit pattern (avalanche-mixed before masking).
#[inline]
pub(crate) fn cas_table_index(bits: u64, mask: usize) -> usize {
    cas_mix64(bits) as usize & mask
}

/// Canonical hash/equality bits of an `f64` join/set key. `-0.0 + 0.0 ==
/// +0.0`, so canonicalizing with `k + 0.0` (the PR #105 approach) makes
/// `-0.0` and `+0.0` hash and compare identically; every other non-`NaN`
/// key (including `±Inf`) is unchanged. Callers exclude `NaN` before this:
/// `NaN` never matches, not even itself.
#[inline]
fn cas_f64_key_bits(key: f64) -> u64 {
    (key + 0.0).to_bits()
}

/// Open-addressed power-of-two hash index over canonical key bits, mapping
/// each distinct build-side key to the head of a singly linked chain of
/// build-side row indices (the `next` array). Internal allocation is
/// $O(R)$ in the build-side row count — the same table style as
/// `exec_hash_join_sum_i64` — while all *output* stays in the caller's
/// bounded buffers.
struct CasKeyIndex {
    occupied: Vec<bool>,
    slot_bits: Vec<u64>,
    slot_head: Vec<i64>,
    next: Vec<i64>,
    mask: usize,
}

impl CasKeyIndex {
    /// Builds the index over the `(row_idx[t], row_bits[t])` build-side
    /// entries, with `next` sized for `n_rows` total build-side rows.
    /// Entries are inserted in descending row order and prepended to their
    /// key's chain, so every chain reads in ascending row-index order.
    fn build(row_idx: &[usize], row_bits: &[u64], n_rows: usize) -> Self {
        let cap = (row_bits.len().saturating_mul(2))
            .next_power_of_two()
            .max(16);
        let mask = cap - 1;
        let mut occupied = vec![false; cap];
        let mut slot_bits = vec![0_u64; cap];
        let mut slot_head = vec![-1_i64; cap];
        let mut next = vec![-1_i64; n_rows];
        for t in (0..row_bits.len()).rev() {
            let (Some(&bits), Some(&row)) = (row_bits.get(t), row_idx.get(t)) else {
                continue;
            };
            let row_i64 = i64::try_from(row).unwrap_or(-1);
            if row_i64 < 0 {
                continue;
            }
            let mut idx = cas_table_index(bits, mask);
            for _ in 0..cap {
                let is_occ = occupied.get(idx).copied().unwrap_or(false);
                if !is_occ {
                    if let Some(o) = occupied.get_mut(idx) {
                        *o = true;
                    }
                    if let Some(b) = slot_bits.get_mut(idx) {
                        *b = bits;
                    }
                    if let Some(h) = slot_head.get_mut(idx) {
                        *h = row_i64;
                    }
                    break;
                }
                if slot_bits.get(idx).copied() == Some(bits) {
                    let old_head = slot_head.get(idx).copied().unwrap_or(-1);
                    if let Some(n) = next.get_mut(row) {
                        *n = old_head;
                    }
                    if let Some(h) = slot_head.get_mut(idx) {
                        *h = row_i64;
                    }
                    break;
                }
                idx = (idx + 1) & mask;
            }
        }
        Self {
            occupied,
            slot_bits,
            slot_head,
            next,
            mask,
        }
    }

    /// Returns the head build-side row of `bits`' chain, or `-1` if absent.
    fn chain_head(&self, bits: u64) -> i64 {
        let mut idx = cas_table_index(bits, self.mask);
        for _ in 0..=self.mask {
            let is_occ = self.occupied.get(idx).copied().unwrap_or(false);
            if !is_occ {
                return -1;
            }
            if self.slot_bits.get(idx).copied() == Some(bits) {
                return self.slot_head.get(idx).copied().unwrap_or(-1);
            }
            idx = (idx + 1) & self.mask;
        }
        -1
    }

    /// Returns the next build-side row after `row` in its chain, or `-1`.
    fn next(&self, row: i64) -> i64 {
        usize::try_from(row)
            .ok()
            .and_then(|r| self.next.get(r).copied())
            .unwrap_or(-1)
    }
}

/// Open-addressed power-of-two hash set over canonical key bits (the
/// membership twin of [`CasKeyIndex`], without row chains).
struct CasKeySet {
    occupied: Vec<bool>,
    slot_bits: Vec<u64>,
    mask: usize,
}

impl CasKeySet {
    /// Builds the set over canonical key bits; duplicates collapse.
    fn build(bits_slice: &[u64]) -> Self {
        let cap = (bits_slice.len().saturating_mul(2))
            .next_power_of_two()
            .max(16);
        let mask = cap - 1;
        let mut occupied = vec![false; cap];
        let mut slot_bits = vec![0_u64; cap];
        for &bits in bits_slice {
            let mut idx = cas_table_index(bits, mask);
            for _ in 0..cap {
                let is_occ = occupied.get(idx).copied().unwrap_or(false);
                if !is_occ {
                    if let Some(o) = occupied.get_mut(idx) {
                        *o = true;
                    }
                    if let Some(b) = slot_bits.get_mut(idx) {
                        *b = bits;
                    }
                    break;
                }
                if slot_bits.get(idx).copied() == Some(bits) {
                    break;
                }
                idx = (idx + 1) & mask;
            }
        }
        Self {
            occupied,
            slot_bits,
            mask,
        }
    }

    /// Returns `true` if `bits` is in the set.
    fn contains(&self, bits: u64) -> bool {
        let mut idx = cas_table_index(bits, self.mask);
        for _ in 0..=self.mask {
            let is_occ = self.occupied.get(idx).copied().unwrap_or(false);
            if !is_occ {
                return false;
            }
            if self.slot_bits.get(idx).copied() == Some(bits) {
                return true;
            }
            idx = (idx + 1) & self.mask;
        }
        false
    }
}

/// Emits one probe row's whole match chain into the bounded pair buffers.
/// Returns [`HASH_JOIN_ERR_OVERFLOW`] before writing past the buffers'
/// common capacity; pairs already emitted stay emitted (only the return
/// code is meaningful on an error return, mirroring the group-by contract).
#[inline]
fn emit_join_chain(
    index: &CasKeyIndex,
    head: i64,
    left_row: usize,
    out_left_idx: &mut [i64],
    out_right_idx: &mut [i64],
    written: &mut usize,
) -> Result<(), i64> {
    let mut row = head;
    while row >= 0 {
        if *written >= out_left_idx.len() {
            return Err(HASH_JOIN_ERR_OVERFLOW);
        }
        let w = *written;
        if let (Some(lo), Some(ro)) = (out_left_idx.get_mut(w), out_right_idx.get_mut(w)) {
            *lo = i64::try_from(left_row).unwrap_or(i64::MAX);
            *ro = row;
        }
        *written += 1;
        row = index.next(row);
    }
    Ok(())
}

/// Executes `std::hash_join_pairs_i64`: pair-emitting equi-join
/// (`SELECT l.idx, r.idx FROM left l JOIN right r ON l.key = r.key`,
/// Discussion #68 Gap D — the pair-emitting generalization of
/// `exec_hash_join_sum_i64`).
///
/// Builds a deterministic open-addressed hash index over the **right**
/// keys and probes it with the left keys in order, writing each joined
/// `(left_idx, right_idx)` pair into the caller-supplied output slices,
/// whose common length is the declared capacity. Output order is fully
/// deterministic: **left-row-major** — left rows ascending, and for each
/// left row its right matches in ascending right-index order. Duplicate
/// keys on both sides emit the full cross product.
///
/// Returns the pair count `P >= 0`. More pairs than the output capacity
/// aborts with [`HASH_JOIN_ERR_OVERFLOW`] (fail-closed, never truncation);
/// output slices of differing lengths return [`HASH_JOIN_ERR_MISMATCH`].
/// On an error return the output slices may hold a prefix of the pairs;
/// only the return code is meaningful.
///
/// Time $O(L + R + P)$ expected, extra space $O(R)$ for the hash index.
#[must_use]
pub fn exec_hash_join_pairs_i64(
    keys_left: &[i64],
    keys_right: &[i64],
    out_left_idx: &mut [i64],
    out_right_idx: &mut [i64],
) -> i64 {
    if out_left_idx.len() != out_right_idx.len() {
        return HASH_JOIN_ERR_MISMATCH;
    }
    if keys_left.is_empty() || keys_right.is_empty() {
        return 0;
    }
    let row_idx: Vec<usize> = (0..keys_right.len()).collect();
    let row_bits: Vec<u64> = keys_right.iter().map(|&k| k as u64).collect();
    let index = CasKeyIndex::build(&row_idx, &row_bits, keys_right.len());
    let mut written: usize = 0;
    for (l, &k) in keys_left.iter().enumerate() {
        let head = index.chain_head(k as u64);
        if emit_join_chain(&index, head, l, out_left_idx, out_right_idx, &mut written).is_err() {
            return HASH_JOIN_ERR_OVERFLOW;
        }
    }
    i64::try_from(written).unwrap_or(i64::MAX)
}

/// Executes `std::hash_join_pairs_f64`: pair-emitting equi-join over `f64`
/// key columns (Discussion #68 Gap D).
///
/// Same contract and deterministic left-row-major output order as
/// [`exec_hash_join_pairs_i64`], with canonical `f64` key handling per
/// Tymon's Discussion #68 constraint: keys are canonicalized with
/// `k + 0.0` before hashing and equality, so `-0.0` and `+0.0` match each
/// other; `NaN` keys on either side never match anything (they are
/// excluded from the build index and skipped on probe); `±Inf` keys match
/// themselves. Errors: [`HASH_JOIN_ERR_OVERFLOW`] / [`HASH_JOIN_ERR_MISMATCH`].
///
/// Time $O(L + R + P)$ expected, extra space $O(R)$ for the hash index.
#[must_use]
pub fn exec_hash_join_pairs_f64(
    keys_left: &[f64],
    keys_right: &[f64],
    out_left_idx: &mut [i64],
    out_right_idx: &mut [i64],
) -> i64 {
    if out_left_idx.len() != out_right_idx.len() {
        return HASH_JOIN_ERR_MISMATCH;
    }
    if keys_left.is_empty() || keys_right.is_empty() {
        return 0;
    }
    let mut row_idx: Vec<usize> = Vec::with_capacity(keys_right.len());
    let mut row_bits: Vec<u64> = Vec::with_capacity(keys_right.len());
    for (j, &k) in keys_right.iter().enumerate() {
        if !k.is_nan() {
            row_idx.push(j);
            row_bits.push(cas_f64_key_bits(k));
        }
    }
    if row_bits.is_empty() {
        return 0;
    }
    let index = CasKeyIndex::build(&row_idx, &row_bits, keys_right.len());
    let mut written: usize = 0;
    for (l, &k) in keys_left.iter().enumerate() {
        if k.is_nan() {
            continue;
        }
        let head = index.chain_head(cas_f64_key_bits(k));
        if emit_join_chain(&index, head, l, out_left_idx, out_right_idx, &mut written).is_err() {
            return HASH_JOIN_ERR_OVERFLOW;
        }
    }
    i64::try_from(written).unwrap_or(i64::MAX)
}

/// Executes `std::set_membership_i64`: constant-set membership
/// (`col IN (set)`, Discussion #68 Gap C) over an `i64` column.
///
/// Builds a deterministic open-addressed hash set over the constant set
/// (duplicates in the set collapse) and scans `values` once in order,
/// writing the row index of every member into the caller-supplied
/// `out_idx`, whose length is the declared capacity. Emitted indices are
/// strictly ascending (single forward scan). Returns the match count
/// `M >= 0`; more matches than the output capacity aborts with
/// [`SET_MEMBERSHIP_ERR_OVERFLOW`] (fail-closed, never truncation). On an
/// error return `out_idx` may hold a prefix of the indices; only the
/// return code is meaningful.
///
/// Time $O(N + S)$ expected, extra space $O(S)$ for the hash set.
#[must_use]
pub fn exec_set_membership_i64(values: &[i64], set: &[i64], out_idx: &mut [i64]) -> i64 {
    if values.is_empty() || set.is_empty() {
        return 0;
    }
    let set_bits: Vec<u64> = set.iter().map(|&k| k as u64).collect();
    let table = CasKeySet::build(&set_bits);
    let mut written: usize = 0;
    for (i, &v) in values.iter().enumerate() {
        if table.contains(v as u64) {
            if written >= out_idx.len() {
                return SET_MEMBERSHIP_ERR_OVERFLOW;
            }
            if let Some(slot) = out_idx.get_mut(written) {
                *slot = i64::try_from(i).unwrap_or(i64::MAX);
            }
            written += 1;
        }
    }
    i64::try_from(written).unwrap_or(i64::MAX)
}

/// Executes `std::set_membership_f64`: constant-set membership
/// (`col IN (set)`, Discussion #68 Gap C) over an `f64` column.
///
/// Same contract as [`exec_set_membership_i64`], with canonical `f64`
/// handling: set members and values are canonicalized with `k + 0.0`
/// before hashing and equality, so `-0.0` and `+0.0` are the same member;
/// a `NaN` in the set matches nothing and a `NaN` value is never a
/// member; `±Inf` matches itself. Errors: [`SET_MEMBERSHIP_ERR_OVERFLOW`].
///
/// Time $O(N + S)$ expected, extra space $O(S)$ for the hash set.
#[must_use]
pub fn exec_set_membership_f64(values: &[f64], set: &[f64], out_idx: &mut [i64]) -> i64 {
    if values.is_empty() || set.is_empty() {
        return 0;
    }
    let set_bits: Vec<u64> = set
        .iter()
        .filter(|k| !k.is_nan())
        .map(|&k| cas_f64_key_bits(k))
        .collect();
    if set_bits.is_empty() {
        return 0;
    }
    let table = CasKeySet::build(&set_bits);
    let mut written: usize = 0;
    for (i, &v) in values.iter().enumerate() {
        if !v.is_nan() && table.contains(cas_f64_key_bits(v)) {
            if written >= out_idx.len() {
                return SET_MEMBERSHIP_ERR_OVERFLOW;
            }
            if let Some(slot) = out_idx.get_mut(written) {
                *slot = i64::try_from(i).unwrap_or(i64::MAX);
            }
            written += 1;
        }
    }
    i64::try_from(written).unwrap_or(i64::MAX)
}

/// Executes `std::simd_scan_byte_u8` over a `u8` byte slice (`U8x64` 64-byte chunks),
/// counting occurrences of `needle`.
#[must_use]
pub fn exec_simd_scan_count_byte_u8(bytes: &[u8], needle: u8) -> i64 {
    let mut count: i64 = 0;
    for chunk in bytes.chunks(64) {
        let mut local: i64 = 0;
        for &b in chunk {
            local += i64::from(b == needle);
        }
        count = count.wrapping_add(local);
    }
    count
}

/// Entry stored inside [`RulCasStore`], pairing a verified `.rl` program with its static summary.
#[derive(Debug, Clone, PartialEq)]
pub struct VerifiedCasEntry {
    /// Content hash of the `.rl` binary graph.
    pub hash: CasHash,
    /// Verified `.rl` program.
    pub program: RulProgram,
    /// Static verification certificate summary.
    pub summary: VerifiedSummary,
}

/// Errors returned by [`RulCasStore::insert_verified`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CasError {
    /// Program failed $O(N)$ linear verification before admission.
    VerificationFailed(VerifyDiagnostic),
    /// A distinct program is already stored under the same 64-bit [`CasHash`].
    HashCollision {
        /// Colliding 64-bit content hash.
        hash: CasHash,
    },
}

impl fmt::Display for CasError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::VerificationFailed(diag) => write!(f, "CAS verification failed: {diag}"),
            Self::HashCollision { hash } => {
                write!(f, "CAS hash collision for distinct program at {hash}")
            }
        }
    }
}

impl std::error::Error for CasError {}

/// In-memory Content-Addressed Store (`rul-cas`) that only admits statically verified `.rl` graphs.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RulCasStore {
    entries: BTreeMap<CasHash, VerifiedCasEntry>,
}

impl RulCasStore {
    /// Creates an empty content-addressed store.
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }

    /// Verifies `program` in $O(N)$ and inserts it into the content-addressed store under its
    /// 64-bit graph hash.
    ///
    /// Re-inserting an identical program is idempotent. Attempting to insert a distinct program
    /// whose 64-bit hash collides with an existing entry is rejected with [`CasError::HashCollision`].
    ///
    /// # Errors
    /// Returns [`CasError::VerificationFailed`] if the program fails linear verification,
    /// or [`CasError::HashCollision`] if a non-equal program already occupies the same [`CasHash`].
    pub fn insert_verified(&mut self, program: RulProgram) -> Result<CasHash, CasError> {
        let summary = verify_program(&program).map_err(CasError::VerificationFailed)?;
        let hash = CasHash::from_program(&program);
        if let Some(existing) = self.entries.get(&hash) {
            if existing.program == program {
                return Ok(hash);
            }
            return Err(CasError::HashCollision { hash });
        }
        self.entries.insert(
            hash,
            VerifiedCasEntry {
                hash,
                program,
                summary,
            },
        );
        Ok(hash)
    }

    #[cfg(test)]
    pub(crate) fn insert_with_forced_hash_for_test(
        &mut self,
        forced_hash: CasHash,
        program: RulProgram,
        summary: VerifiedSummary,
    ) {
        self.entries.insert(
            forced_hash,
            VerifiedCasEntry {
                hash: forced_hash,
                program,
                summary,
            },
        );
    }

    /// Retrieves a verified `.rl` entry by its 64-bit [`CasHash`].
    #[must_use]
    pub fn get(&self, hash: CasHash) -> Option<&VerifiedCasEntry> {
        self.entries.get(&hash)
    }

    /// Returns the number of verified `.rl` graphs stored.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no `.rl` graphs are stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}
