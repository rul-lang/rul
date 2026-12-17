//! Content-Addressed Store (`rul-cas`) & Multi-Type Verified Intrinsics (`I64`, `U8`, `F64`).
//!
//! Replaces traditional source-code package managers with a zero-dependency,
//! content-addressed registry of verified 64-bit hashes and high-throughput
//! multi-type columnar operators (`SortI64Asc`, `HashJoinSumI64`, `GroupByBucketSumI64`,
//! `SimdScanCountByteU8`).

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

const BUILTIN_INTRINSICS: [IntrinsicDescriptor; 7] = [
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
