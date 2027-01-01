//! 3-Tier Execution Engine, L1-Cache Tile Vector Evaluator, Zone-Map Skipping,
//! and Hardware Telemetry for Rul (`.rl`) programs.
//!
//! - **Tier 0 (`execute_tier0_interpreter`)**: Zero-Copy Reference Columnar Interpreter (Golden Oracle).
//! - **Tier 1 (`execute_tier1_stencil`)**: Dead-Node-Eliminated 8-Lane SIMD Vector Stencil Engine.
//! - **Tier 2 (`execute_tier2_fused`)**: Exact-DAG L1-Cache Tile Engine (`1,024` elements/tile = `8 KB`),
//!   with **Auto-MultiCore Parallelism (`ExecPolicy::MultiCore`)** and **Zone-Map Block Skipping**.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, VecDeque};
#[cfg(unix)]
use std::ffi::OsStr;
use std::fmt;
use std::fs::{self, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::net::{
    Ipv4Addr, Ipv6Addr, SocketAddr, SocketAddrV4, SocketAddrV6, TcpListener, TcpStream, UdpSocket,
};
#[cfg(unix)]
use std::os::unix::ffi::OsStrExt;
#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};
#[cfg(unix)]
use std::os::unix::net::UnixStream;
#[cfg(windows)]
use std::os::windows::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStderr};
#[cfg(any(unix, windows))]
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
#[cfg(not(target_family = "wasm"))]
use std::sync::OnceLock;
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::thread::JoinHandle;
use std::time::Duration;
#[cfg(not(target_family = "wasm"))]
use std::time::{Instant, SystemTime, UNIX_EPOCH};

// Monotonic clock abstraction for engine timing.
//
// `Instant::now()` panics on `wasm32-unknown-unknown` ("time not implemented
// on this platform"), yet the public execution entry points read a monotonic
// clock unconditionally for telemetry (`verify_ns` / `exec_ns`), so every
// engine monotonic read goes through `monotonic_now()`. On wasm targets
// there is no monotonic clock source: the stub instant never advances, so
// measured durations read as zero and Tier-0 wait deadlines expire
// immediately instead of panicking or blocking forever.
#[cfg(not(target_family = "wasm"))]
fn monotonic_now() -> Instant {
    Instant::now()
}

#[cfg(target_family = "wasm")]
fn monotonic_now() -> MonotonicInstant {
    MonotonicInstant
}

/// Zero-advance stand-in for [`Instant`] on wasm targets, providing the
/// small surface the engine uses (`elapsed`, `checked_add`,
/// `saturating_duration_since`, and ordering against other stub instants).
#[cfg(target_family = "wasm")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct MonotonicInstant;

#[cfg(target_family = "wasm")]
impl MonotonicInstant {
    fn elapsed(&self) -> Duration {
        Duration::ZERO
    }

    fn checked_add(&self, _duration: Duration) -> Option<Self> {
        Some(*self)
    }

    fn saturating_duration_since(&self, _earlier: Self) -> Duration {
        Duration::ZERO
    }
}

#[cfg(any(unix, windows))]
use crate::aot::compile_ffi_bridge_worker_elf64;
use crate::aot::{
    AOT_EXIT_CAST_ERR, AOT_EXIT_CONTRACT_FAILED, AOT_EXIT_GATHER_OOB, AOT_EXIT_INDIRECT_CALL_OOB,
    AOT_EXIT_INT_DIV_ERR, AOT_EXIT_REGION_OOM, AOT_EXIT_STACK_OVERFLOW,
};
#[cfg(unix)]
use crate::bytecode::SYS_O_NONBLOCK;
use crate::bytecode::{
    columnar_func_frame_units, func_frame_units, resolve_func_proof_table_index,
    validate_c_abi_slice_bounds_and_non_overlap, CAbiSliceCheck, ChanKind, ElemType, ExecPolicy,
    ExportParamKind, ExportRetKind, FfiBufMode, FfiMetadata, FfiParamKind, FfiRetKind, FuncSigInfo,
    NodeFrame, Opcode, ProofEntry, ProofRuleKind, RegionRole, RulProgram, ScheduleHint,
    ALLOWED_EPOLL_CREATE_FLAGS, ALLOWED_EPOLL_EVENTS, ALLOWED_EVENTFD_FLAGS, ALLOWED_OPEN_FLAGS,
    ALLOWED_SOCK_FLAGS, ALLOWED_STAT_FLAGS, CALL_ARG_SENTINEL, CAP_FS_READ, CAP_FS_WRITE, CAP_NET,
    CAP_STDIO, MAX_CALL_DEPTH, MAX_CHAN_SLOTS, MAX_C_EXPORT_ARITY, MAX_LIVE_TASKS,
    MAX_REGION_SLOTS, MAX_STACK_UNITS, RUL_ABI_OK, SYS_AF_INET, SYS_AF_INET6, SYS_AT_FDCWD,
    SYS_AT_SYMLINK_NOFOLLOW, SYS_EFD_NONBLOCK, SYS_EPOLLERR, SYS_EPOLLHUP, SYS_EPOLLIN,
    SYS_EPOLLOUT, SYS_EPOLL_CTL_ADD, SYS_EPOLL_CTL_DEL, SYS_EPOLL_CTL_MOD, SYS_EPOLL_MAX_EVENTS,
    SYS_MAX_PATH_BYTES, SYS_O_APPEND, SYS_O_CREAT, SYS_O_RDONLY, SYS_O_RDWR, SYS_O_TRUNC,
    SYS_O_WRONLY, SYS_SOCKADDR_IN6_LEN, SYS_SOCKADDR_IN_LEN, SYS_SOCKOPT_REUSEADDR,
    SYS_SOCKOPT_REUSEPORT, SYS_SOCKOPT_TCP_NODELAY, SYS_SOCK_DGRAM, SYS_SOCK_NONBLOCK,
    SYS_SOCK_STREAM,
};
#[cfg(not(target_family = "wasm"))]
use crate::bytecode::{SYS_CLOCK_MONOTONIC, SYS_CLOCK_REALTIME};
#[cfg(any(unix, windows))]
use crate::bytecode::{SYS_O_DIRECTORY, SYS_O_EXCL};
use crate::verifier::{verify_program, verify_shared_library, VerifiedSummary, VerifyDiagnostic};

/// L1-Cache Tile width (`1,024` `f64` elements = `8 KB`, fitting comfortably inside 32–48 KB L1d).
pub const L1_TILE_LEN: usize = 1024;

/// Two 128-bit partitions, one bit per partition for each non-NaN value.
type TileBloom = [u64; 4];

#[derive(Debug, Clone, PartialEq)]
struct BloomIndex {
    // A partial final block only describes the elements present at build time.
    len: usize,
    tiles: Vec<TileBloom>,
}

/// Compute the two bit positions once per constant in the pruning plan.
#[derive(Debug, Clone, Copy)]
struct BloomProbe([u8; 2]);

impl BloomProbe {
    fn new(key: f64) -> Self {
        // IEEE equality treats both signs of zero as the same key. Mix the full
        // representation (SplitMix64 finalizer), including the exponent and sign.
        let mut x = if key == 0.0 { 0 } else { key.to_bits() };
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        let [a, b, ..] = (x ^ (x >> 31)).to_le_bytes();
        Self([a & 127, b | 128])
    }

    fn masks(self) -> impl Iterator<Item = (usize, u64)> {
        self.0
            .into_iter()
            .map(|bit| (usize::from(bit / 64), 1_u64 << (bit % 64)))
    }

    fn insert(self, tile: &mut TileBloom) {
        for (word, mask) in self.masks() {
            if let Some(bits) = tile.get_mut(word) {
                *bits |= mask;
            }
        }
    }

    fn excludes(self, tile: &TileBloom) -> bool {
        self.masks()
            .any(|(word, mask)| tile.get(word).is_some_and(|bits| bits & mask == 0))
    }
}

/// Precomputed `(min, max)` zone-map summary per [`L1_TILE_LEN`] block of an `Arena` column.
///
/// Allows the Rul engine to skip entire 1,024-element blocks in $O(1)$ when a filter
/// threshold cannot be satisfied, beating sequential C loops that must scan 100% of RAM.
///
/// Use [`Self::build_with_bloom`] for equality lookups on low-cardinality tiles.
/// Keep the map in sync with the entire underlying column, including when querying
/// a slice. Rebuild it after changes. Editing [`Self::tile_bounds`] alone cannot
/// update the internal NaN flags or optional Bloom filters, both compared by `PartialEq`.
#[derive(Debug, Clone, PartialEq)]
pub struct ArenaZoneMap {
    /// `(min, max)` pair for each `1,024`-element tile.
    pub tile_bounds: Vec<(f64, f64)>,
    /// Per-tile `NaN` presence flag (`true` if any element in the tile is `NaN`, or unknown).
    ///
    /// Note that `NaN` comparisons (`NaN > t`, `NaN < t`, `NaN == t`) are always `false` in
    /// IEEE-754, so tile **skip** (all-false) remains sound when `has_nan` is `true`, whereas
    /// unconditional **all-pass** fast paths must be disabled when a tile may contain `NaN`.
    tile_has_nan: Vec<bool>,
    bloom: Option<BloomIndex>,
}

impl ArenaZoneMap {
    /// Builds a zone map for a columnar `f64` slice in one streaming scan.
    #[must_use]
    pub fn build(slice: &[f64]) -> Self {
        Self::build_impl::<false>(slice)
    }

    /// Builds bounds and a deterministic 256-bit Bloom filter per block in one pass.
    ///
    /// Costs 32 additional bytes per block. Tier 2 checks both bit positions only
    /// after min/max admits a `CmpEq` constant. A possible match still runs the
    /// exact comparison. High-cardinality blocks may saturate, reducing the benefit.
    /// Use [`Self::build`] to avoid hashing and filter storage.
    #[must_use]
    pub fn build_with_bloom(slice: &[f64]) -> Self {
        Self::build_impl::<true>(slice)
    }

    fn build_impl<const WITH_BLOOM: bool>(slice: &[f64]) -> Self {
        let tile_count = slice.len().div_ceil(L1_TILE_LEN);
        let mut tile_bounds = Vec::with_capacity(tile_count);
        let mut tile_has_nan = Vec::with_capacity(tile_count);
        let mut bloom = WITH_BLOOM.then(|| BloomIndex {
            len: slice.len(),
            tiles: Vec::with_capacity(tile_count),
        });
        for tile in slice.chunks(L1_TILE_LEN) {
            let mut bits = TileBloom::default();
            let mut min_v = f64::INFINITY;
            let mut max_v = f64::NEG_INFINITY;
            let mut has_nan = false;
            for &x in tile {
                if x.is_nan() {
                    has_nan = true;
                } else {
                    if x < min_v {
                        min_v = x;
                    }
                    if x > max_v {
                        max_v = x;
                    }
                    if WITH_BLOOM {
                        BloomProbe::new(x).insert(&mut bits);
                    }
                }
            }
            tile_bounds.push((min_v, max_v));
            tile_has_nan.push(has_nan);
            if let Some(index) = &mut bloom {
                index.tiles.push(bits);
            }
        }
        Self {
            tile_bounds,
            tile_has_nan,
            bloom,
        }
    }

    /// Constructs a zone map from precomputed `(min, max)` tile bounds.
    ///
    /// Conservatively marks tiles as potentially containing `NaN` so all-false tile skipping
    /// remains 100% IEEE-754 sound while unconditional all-pass fast paths are disabled.
    #[must_use]
    pub fn from_tile_bounds(tile_bounds: Vec<(f64, f64)>) -> Self {
        let tile_has_nan = vec![true; tile_bounds.len()];
        Self {
            tile_bounds,
            tile_has_nan,
            bloom: None,
        }
    }

    /// Constructs a zone map from precomputed `(min, max)` tile bounds for a column known to
    /// contain no `NaN` values, enabling both all-false tile skipping and unconditional all-pass.
    #[must_use]
    pub fn from_tile_bounds_no_nan(tile_bounds: Vec<(f64, f64)>) -> Self {
        let tile_has_nan = vec![false; tile_bounds.len()];
        Self {
            tile_bounds,
            tile_has_nan,
            bloom: None,
        }
    }

    /// Returns `true` if tile `tile_idx` contains (or may conservatively contain) a `NaN` value.
    #[must_use]
    pub fn tile_has_nan(&self, tile_idx: usize) -> bool {
        self.tile_has_nan.get(tile_idx).copied().unwrap_or(true)
    }

    /// Returns `true` if `(min_v, max_v)` is a sound tile bound pair: neither value is `NaN`,
    /// and either `min_v <= max_v` (normal tile) or `(min_v, max_v) == (+inf, -inf)` (all-`NaN`
    /// tile produced by [`Self::build`]). Rejects corrupted `NaN` or inverted external bounds.
    #[inline]
    fn is_valid_tile_bounds(min_v: f64, max_v: f64) -> bool {
        !min_v.is_nan()
            && !max_v.is_nan()
            && (min_v <= max_v || (min_v == f64::INFINITY && max_v == f64::NEG_INFINITY))
    }

    /// Returns the sound merged `(min, max)` bounds covering element range `[start..end)`.
    ///
    /// Returns `None` if `start >= end`, any covered `L1_TILE_LEN` block is missing from
    /// `self.tile_bounds`, or any covered block carries invalid (`NaN` or inverted) bounds
    /// (failing safe without pruning).
    fn bounds_for_range(&self, start: usize, end: usize) -> Option<(f64, f64)> {
        if start >= end {
            return None;
        }
        let first_block = start / L1_TILE_LEN;
        let last_block = (end - 1) / L1_TILE_LEN;
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        for block_idx in first_block..=last_block {
            let &(b_min, b_max) = self.tile_bounds.get(block_idx)?;
            if !Self::is_valid_tile_bounds(b_min, b_max) {
                return None;
            }
            if b_min < min_v {
                min_v = b_min;
            }
            if b_max > max_v {
                max_v = b_max;
            }
        }
        Some((min_v, max_v))
    }

    fn excludes_key(&self, start: usize, end: usize, key: f64, probe: BloomProbe) -> bool {
        if self.bloom.as_ref().is_some_and(|index| end > index.len) {
            return false;
        }
        let Some((min, max)) = self.bounds_for_range(start, end) else {
            return false;
        };
        if key.is_nan() || key < min || key > max {
            return true;
        }
        // An unaligned ArenaSlice can straddle two physical blocks. Every
        // covered block must rule out the key before we can skip the tile.
        let Some(index) = &self.bloom else {
            return false;
        };
        index
            .tiles
            .get(start / L1_TILE_LEN..=(end - 1) / L1_TILE_LEN)
            .is_some_and(|tiles| tiles.iter().all(|tile| probe.excludes(tile)))
    }
}

/// Failure reported by a [`TileDecodeProvider`] when a tile cannot be decoded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TileDecodeError {
    /// Human-readable failure description supplied by the provider.
    pub message: String,
}

impl TileDecodeError {
    /// Constructs a [`TileDecodeError`] from a provider-supplied failure description.
    #[must_use]
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for TileDecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for TileDecodeError {}

/// Caller-supplied per-tile decode provider for compressed arena columns
/// (Discussion #68, Gap E).
///
/// Tier 2 kernels read raw `f64` slices; a column store that keeps tiles compressed
/// (Delta/Gorilla/LZ4, …) registers one provider per encoded arena via
/// [`execute_tier2_with_tile_providers`] or [`VerifiedProgram::execute_tier2_with_tile_providers`]
/// instead of materializing a fully decoded column in RAM. Codec implementations stay
/// entirely outside the `.rl` format and the Tier 2 inner loops: the engine only ever
/// calls [`Self::decode_tile`] at an [`L1_TILE_LEN`] tile boundary.
///
/// # Invocation invariant
///
/// The callback fires **strictly after** the tile has survived every pruning tier that
/// applies to the running plan — the `(min, max)` zone-map bounds and the per-tile Bloom
/// filter, both evaluated by the tile prune plan (and, for the exact-edge predicated
/// kernel, the zone-map bound check) — so a pruned tile incurs **zero** decode work.
/// Each `(arena_id, tile_start)` pair is decoded at most once per execution, in
/// ascending `tile_start` order on any single thread. For unaligned `ArenaSlice` ranges,
/// `decode_tile` is invoked at execution tile boundaries (`domain_start + k * L1_TILE_LEN`,
/// which need not be multiples of `1024`).
///
/// # Input slices
///
/// For a provider-backed arena, the matching `inputs` slice may be empty (`&[]`) so
/// callers do not allocate a full-column placeholder buffer; length is derived from
/// `ArenaDescriptor.element_count`. If a non-empty slice is supplied, its length is
/// still validated against `ArenaDescriptor.element_count`, and its element values are
/// never read. Arenas without a provider are read from `inputs` exactly as before, and
/// executions without any provider are bit-identical to the pre-existing paths.
///
/// # Plan requirement
///
/// Providers apply only to programs with a Tier 2 `L1TilePlan`. Supplying any `Some`
/// provider when no L1 tile plan exists fails closed with
/// [`ExecError::TileDecodeRequiresL1Plan`] instead of falling back to Tier 1.
///
/// # Thread safety
///
/// The `Sync` supertrait lets one provider be shared across the Tier 2 multicore
/// tile workers and across concurrent executions of a shared [`VerifiedProgram`];
/// implementations must therefore be safe to call from multiple threads at once
/// (e.g. stateless decoders, or counters behind atomics).
pub trait TileDecodeProvider: Sync {
    /// Decodes elements `[tile_start..tile_start + out.len())` of arena `arena_id`
    /// into `out`, filling every element of `out`.
    ///
    /// `out.len()` is the surviving tile's length (`<= L1_TILE_LEN`; smaller only for
    /// a trailing partial tile or an [`Opcode::ArenaSlice`](crate::bytecode::Opcode)
    /// window edge). Returning `Err` aborts execution fail-closed with
    /// [`ExecError::TileDecodeFailed`]; no partial result is produced.
    ///
    /// # Errors
    /// Returns [`TileDecodeError`] if the tile cannot be decoded.
    fn decode_tile(
        &self,
        arena_id: usize,
        tile_start: usize,
        out: &mut [f64],
    ) -> Result<(), TileDecodeError>;
}

/// Typed scalar output pairing its static [`ElemType`] with its exact 64-bit little-endian bit pattern.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TypedScalar {
    /// Element primitive type (`F64`, `I64`, `BoolMask`, or `U8`).
    pub elem: ElemType,
    /// Raw 64-bit little-endian bit pattern.
    pub bits: u64,
}

impl TypedScalar {
    /// Constructs a [`TypedScalar`] holding an `f64`.
    #[must_use]
    pub const fn f64(val: f64) -> Self {
        Self {
            elem: ElemType::F64,
            bits: val.to_bits(),
        }
    }

    /// Constructs a [`TypedScalar`] holding an `i64`.
    #[must_use]
    pub const fn i64(val: i64) -> Self {
        #[expect(
            clippy::cast_sign_loss,
            reason = "preserving exact two's-complement 64-bit pattern of i64"
        )]
        let bits = val as u64;
        Self {
            elem: ElemType::I64,
            bits,
        }
    }

    /// Constructs a [`TypedScalar`] holding a zero-extended `u8`.
    #[must_use]
    pub const fn u8(val: u8) -> Self {
        Self {
            elem: ElemType::U8,
            bits: val as u64,
        }
    }

    /// Constructs a [`TypedScalar`] holding a `BoolMask` (`0` or `1`).
    #[must_use]
    pub const fn bool_mask(val: bool) -> Self {
        Self {
            elem: ElemType::BoolMask,
            bits: val as u64,
        }
    }

    /// Returns the value as `f64` if `self.elem == ElemType::F64`.
    #[must_use]
    pub const fn as_f64(self) -> Option<f64> {
        if matches!(self.elem, ElemType::F64) {
            Some(f64::from_bits(self.bits))
        } else {
            None
        }
    }

    /// Returns the value as `i64` if `self.elem == ElemType::I64`.
    #[must_use]
    pub const fn as_i64(self) -> Option<i64> {
        if matches!(self.elem, ElemType::I64) {
            #[expect(
                clippy::cast_possible_wrap,
                reason = "restoring exact two's-complement i64 from its 64-bit pattern"
            )]
            Some(self.bits as i64)
        } else {
            None
        }
    }

    /// Returns the value as `u8` if `self.elem == ElemType::U8`.
    #[must_use]
    pub const fn as_u8(self) -> Option<u8> {
        if matches!(self.elem, ElemType::U8) {
            Some((self.bits & 0xFF) as u8)
        } else {
            None
        }
    }

    /// Returns the value as `bool` if `self.elem == ElemType::BoolMask`.
    #[must_use]
    pub const fn as_bool(self) -> Option<bool> {
        if matches!(self.elem, ElemType::BoolMask) {
            Some(self.bits != 0)
        } else {
            None
        }
    }
}

/// Runtime value produced by evaluating a node in the `.rl` graph.
#[derive(Debug, Clone, PartialEq)]
pub enum RuntimeValue {
    /// A single scalar `f64` result.
    Scalar(f64),
    /// A typed non-`f64` scalar result (`I64`, `U8`, or `BoolMask`) with exact 64-bit pattern.
    TypedScalar(TypedScalar),
    /// A columnar `f64` vector.
    ColumnF64(Vec<f64>),
    /// A columnar boolean mask.
    ColumnMask(Vec<bool>),
}

impl RuntimeValue {
    /// Returns this runtime value as a [`TypedScalar`] if it is any scalar variant (`F64`, `I64`, `U8`, or `BoolMask`).
    #[must_use]
    pub const fn as_typed_scalar(&self) -> Option<TypedScalar> {
        match self {
            Self::Scalar(v) => Some(TypedScalar::f64(*v)),
            Self::TypedScalar(ts) => Some(*ts),
            Self::ColumnF64(_) | Self::ColumnMask(_) => None,
        }
    }
}

/// Internal zero-copy evaluation value used by Tier 0 and Tier 1.
#[derive(Debug, Clone, Copy)]
struct Tier0FfiBuf {
    slot: usize,
    mode: FfiBufMode,
    /// `None` represents the explicit C `NULL` sentinel (`off == -1 && len == 0` for `PtrRo`/`PtrMut`).
    slice: Option<(usize, usize)>,
}

#[derive(Debug, Clone)]
enum EvalValue<'a> {
    Unused,
    Scalar(f64),
    ScalarI64(i64),
    ScalarU8(u8),
    ScalarMask(bool),
    FfiBuf(Tier0FfiBuf),
    ColumnF64(Cow<'a, [f64]>),
    ColumnMask(Vec<bool>),
}

impl EvalValue<'_> {
    fn into_owned(self) -> EvalValue<'static> {
        match self {
            Self::Unused => EvalValue::Unused,
            Self::Scalar(v) => EvalValue::Scalar(v),
            Self::ScalarI64(v) => EvalValue::ScalarI64(v),
            Self::ScalarU8(v) => EvalValue::ScalarU8(v),
            Self::ScalarMask(v) => EvalValue::ScalarMask(v),
            Self::FfiBuf(b) => EvalValue::FfiBuf(b),
            Self::ColumnF64(c) => EvalValue::ColumnF64(Cow::Owned(c.into_owned())),
            Self::ColumnMask(m) => EvalValue::ColumnMask(m),
        }
    }

    fn into_runtime_value(self, node_idx: u32) -> Result<RuntimeValue, ExecError> {
        match self {
            Self::Scalar(v) => Ok(RuntimeValue::Scalar(v)),
            Self::ScalarI64(v) => Ok(RuntimeValue::TypedScalar(TypedScalar::i64(v))),
            Self::ScalarU8(v) => Ok(RuntimeValue::TypedScalar(TypedScalar::u8(v))),
            Self::ScalarMask(b) => Ok(RuntimeValue::TypedScalar(TypedScalar::bool_mask(b))),
            Self::ColumnF64(cow) => Ok(RuntimeValue::ColumnF64(cow.into_owned())),
            Self::ColumnMask(m) => Ok(RuntimeValue::ColumnMask(m)),
            Self::Unused | Self::FfiBuf(_) => Err(ExecError::InvalidOperandState(node_idx)),
        }
    }
}

/// Hardware performance telemetry returned to the AI Agent as a reward vector.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HardwareTelemetry {
    /// Time spent in the single-pass $O(N)$ verifier (nanoseconds).
    pub verify_ns: u64,
    /// Time spent executing the graph (nanoseconds).
    pub exec_ns: u64,
    /// Number of input column elements processed.
    pub elements_processed: usize,
    /// Effective memory read bandwidth achieved (`GB/s`).
    pub effective_bandwidth_gbps: f64,
    /// Intermediate heap bytes allocated during pipeline execution (`0` when L1-tiled/fused!).
    pub intermediate_bytes_allocated: usize,
    /// Normalized reward score for the AI Agent's `ScheduleHint` mutation loop.
    pub reward_score: f64,
}

/// Result of executing a verified `.rl` program.
#[derive(Debug, Clone, PartialEq)]
pub struct ExecutionReport {
    /// Primary scalar or columnar output value.
    pub output: RuntimeValue,
    /// Byte output collected from the declared output region, if any.
    pub output_bytes: Option<Vec<u8>>,
    /// Telemetry feedback for the AI Agent.
    pub telemetry: HardwareTelemetry,
}

/// Errors that can occur during `.rl` program execution.
#[derive(Debug, Clone, PartialEq)]
pub enum ExecError {
    /// Program failed $O(N)$ static verification before execution.
    VerificationFailed(VerifyDiagnostic),
    /// Missing runtime input data for declared `arena_id`.
    MissingArenaInput(u32),
    /// Input column length does not match `ArenaDescriptor.element_count`.
    ArenaLengthMismatch {
        /// Arena ID.
        arena_id: u32,
        /// Expected element count from header.
        expected: usize,
        /// Actual slice length provided.
        actual: usize,
    },
    /// A caller-supplied [`TileDecodeProvider`] failed to decode a tile; execution aborted
    /// fail-closed without producing a (partial) result.
    TileDecodeFailed {
        /// Arena whose tile failed to decode.
        arena_id: u32,
        /// Element offset of the failing tile within its arena.
        tile_start: usize,
        /// Provider-supplied failure description.
        message: String,
    },
    /// A [`TileDecodeProvider`] was supplied for a program that has no Tier 2 `L1TilePlan`
    /// and therefore cannot run with tile providers without falling back to Tier 1.
    TileDecodeRequiresL1Plan,
    /// Invalid operand value type at node index.
    InvalidOperandState(u32),
    /// Indirect `Gather` index violated the proven `[0..bound_hi)` refinement range.
    GatherIndexOutOfBounds {
        /// Offending `Gather` node index.
        node_idx: u32,
        /// Observed out-of-bounds index value.
        index: f64,
        /// Proven upper bound (`bound_hi`).
        bound_hi: u32,
    },
    /// Output contract assertion (`AssertContract`) failed (e.g., NaN or infinite output).
    ContractAssertionFailed {
        /// Offending node index.
        node_idx: u32,
        /// Observed scalar value.
        observed: f64,
    },
    /// Structured control-flow or typed scalar local opcode is unsupported in columnar Tier 1 / Tier 2.
    UnsupportedInColumnarTier,
    /// Bounded `Loop` (`ProofRuleKind::LoopBound`) exceeded its declared `bound_hi` back-edge limit.
    LoopBoundExceeded {
        /// Offending `Loop` header node index.
        loop_node: u32,
        /// Maximum permitted back-edge iterations (`bound_hi`).
        limit: u32,
    },
    /// Checked integer division or remainder by zero or `i64::MIN / -1` (`AOT_EXIT_INT_DIV_ERR = 72`).
    IntegerDivisionError {
        /// Offending `Div` or `Rem` node index.
        node_idx: u32,
    },
    /// Float-to-integer `Cast` received `NaN`, infinity, or an out-of-range value (`AOT_EXIT_CAST_ERR = 73`).
    CastOutOfRange {
        /// Offending `Cast` node index.
        node_idx: u32,
    },
    /// Region allocation, reset, growth, or input pre-fill exceeded `[min_len, max_len]` or failed (`AOT_EXIT_REGION_OOM = 74`).
    RegionAllocationFailed {
        /// Target region slot.
        slot: u32,
    },
    /// `RegionLoad` or `RegionStore` index fell outside `0..len` (`AOT_EXIT_GATHER_OOB = 71`).
    RegionBoundsOutOfRange {
        /// Offending `RegionLoad` or `RegionStore` node index.
        node_idx: u32,
        /// Target region slot.
        slot: u32,
        /// Observed index value.
        index: i64,
        /// Current region length.
        len: usize,
    },
    /// Function call exceeded [`MAX_CALL_DEPTH`] (4096) or [`MAX_STACK_UNITS`] (`1 << 20`) (`AOT_EXIT_STACK_OVERFLOW = 75`).
    CallDepthExceeded {
        /// Attempted live activation count (entry function included).
        call_depth: u32,
        /// Attempted live ISA stack frame units sum.
        stack_units: u32,
    },
    /// `ConstDataLoad` byte offset fell outside `[0, seg_len - elem_bytes]` (`AOT_EXIT_GATHER_OOB = 71`).
    ConstDataOutOfBounds {
        /// Offending `ConstDataLoad` node index.
        node_idx: u32,
        /// Target constant-data segment identifier.
        seg_id: u32,
        /// Observed byte offset index.
        index: i64,
        /// Byte length of the target constant-data segment.
        seg_len: u32,
    },
    /// `CallIndirect` index fell outside `0..entry_count` (`AOT_EXIT_INDIRECT_CALL_OOB = 76`).
    IndirectCallOutOfBounds {
        /// Offending `CallIndirect` node index.
        node_idx: u32,
        /// Target `CallTable` identifier.
        table_id: u32,
        /// Observed table index.
        index: i64,
        /// Entry count of the target `CallTable`.
        entry_count: u32,
    },
    /// Opcode is verified by the static verifier but not yet implemented in this execution tier.
    UnsupportedOpcode(Opcode),
    /// Out-of-process `Tier 0` FFI bridge worker failed to spawn, link, or complete a foreign call.
    FfiBridgeFailed(String),
}

impl fmt::Display for ExecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::VerificationFailed(diag) => write!(f, "{diag}"),
            Self::MissingArenaInput(id) => write!(f, "missing input slice for arena #{id}"),
            Self::ArenaLengthMismatch {
                arena_id,
                expected,
                actual,
            } => write!(
                f,
                "arena #{arena_id} length mismatch: expected {expected}, got {actual}"
            ),
            Self::TileDecodeFailed {
                arena_id,
                tile_start,
                message,
            } => write!(
                f,
                "tile decode failed for arena #{arena_id} at element {tile_start}: {message}"
            ),
            Self::TileDecodeRequiresL1Plan => f.write_str(
                "tile decode provider requires a Tier 2 L1 tile plan; program cannot fall back to Tier 1",
            ),
            Self::InvalidOperandState(idx) => write!(f, "invalid operand state at node #{idx}"),
            Self::GatherIndexOutOfBounds {
                node_idx,
                index,
                bound_hi,
            } => write!(
                f,
                "gather index out of bounds at node #{node_idx}: index={index}, bound_hi={bound_hi}"
            ),
            Self::ContractAssertionFailed { node_idx, observed } => write!(
                f,
                "contract assertion failed at node #{node_idx}: observed {observed}"
            ),
            Self::UnsupportedInColumnarTier => write!(
                f,
                "structured control flow and typed scalar locals are unsupported in columnar Tier 1 / Tier 2"
            ),
            Self::LoopBoundExceeded { loop_node, limit } => write!(
                f,
                "loop bound exceeded at Loop node #{loop_node}: back-edge limit {limit} exhausted"
            ),
            Self::IntegerDivisionError { node_idx } => write!(
                f,
                "integer division or remainder error at node #{node_idx}"
            ),
            Self::CastOutOfRange { node_idx } => {
                write!(f, "float-to-integer cast out of range at node #{node_idx}")
            }
            Self::RegionAllocationFailed { slot } => {
                write!(f, "region allocation or length constraint failed for slot #{slot}")
            }
            Self::RegionBoundsOutOfRange {
                node_idx,
                slot,
                index,
                len,
            } => write!(
                f,
                "region bounds out of range at node #{node_idx} (slot #{slot}): index={index}, len={len}"
            ),
            Self::CallDepthExceeded {
                call_depth,
                stack_units,
            } => write!(
                f,
                "call stack guard exceeded (depth={call_depth}/{MAX_CALL_DEPTH}, stack_units={stack_units}/{MAX_STACK_UNITS})"
            ),
            Self::ConstDataOutOfBounds {
                node_idx,
                seg_id,
                index,
                seg_len,
            } => write!(
                f,
                "const data load out of bounds at node #{node_idx} (seg #{seg_id}): index={index}, seg_len={seg_len}"
            ),
            Self::IndirectCallOutOfBounds {
                node_idx,
                table_id,
                index,
                entry_count,
            } => write!(
                f,
                "indirect call index out of bounds at node #{node_idx} (table #{table_id}): index={index}, entry_count={entry_count}"
            ),
            Self::UnsupportedOpcode(op) => {
                write!(f, "opcode {op:?} is not yet supported in this execution tier")
            }
            Self::FfiBridgeFailed(msg) => write!(f, "Tier 0 FFI bridge failure: {msg}"),
        }
    }
}

impl std::error::Error for ExecError {}

fn validate_inputs(program: &RulProgram, inputs: &[&[f64]]) -> Result<usize, ExecError> {
    validate_inputs_with_providers(program, inputs, &[])
}

fn validate_inputs_with_providers(
    program: &RulProgram,
    inputs: &[&[f64]],
    providers: &[Option<&dyn TileDecodeProvider>],
) -> Result<usize, ExecError> {
    let mut total_elements = 0usize;
    for desc in &program.arenas {
        let arena_idx = desc.arena_id as usize;
        let slice = inputs
            .get(arena_idx)
            .copied()
            .ok_or(ExecError::MissingArenaInput(desc.arena_id))?;
        let expected = desc.element_count as usize;
        let has_provider = providers.get(arena_idx).copied().flatten().is_some();
        if !(has_provider && slice.is_empty()) && slice.len() != expected {
            return Err(ExecError::ArenaLengthMismatch {
                arena_id: desc.arena_id,
                expected,
                actual: slice.len(),
            });
        }
        total_elements = total_elements.saturating_add(expected);
    }
    Ok(total_elements)
}

fn build_telemetry(
    verify_ns: u64,
    exec_ns: u64,
    elements_processed: usize,
    intermediate_bytes_allocated: usize,
) -> HardwareTelemetry {
    let bytes_read = (elements_processed as f64) * 8.0;
    let seconds = (exec_ns.max(1) as f64) * 1e-9;
    let effective_bandwidth_gbps = (bytes_read / seconds) / 1e9;
    let alloc_penalty = 1.0 + (intermediate_bytes_allocated as f64) / (bytes_read.max(1.0));
    let reward_score = effective_bandwidth_gbps / alloc_penalty;
    HardwareTelemetry {
        verify_ns,
        exec_ns,
        elements_processed,
        effective_bandwidth_gbps,
        intermediate_bytes_allocated,
        reward_score,
    }
}

/// Computes exact backward DAG reachability starting from `program.output_node`.
///
/// Any dead node not connected to `output_node` is marked `false` and never evaluated.
#[must_use]
pub fn compute_live_nodes(program: &RulProgram) -> Vec<bool> {
    let n = program.nodes.len();
    if program.uses_structured_control_or_locals() {
        return vec![true; n];
    }
    let mut live = vec![false; n];
    if let Some(slot) = live.get_mut(program.output_node as usize) {
        *slot = true;
    }
    for idx in (0..n).rev() {
        let is_live = live.get(idx).copied().unwrap_or(false);
        if !is_live {
            continue;
        }
        let Some(frame) = program.nodes.get(idx) else {
            continue;
        };
        match frame.opcode {
            Opcode::ArenaInput
            | Opcode::ConstF64
            | Opcode::ConstI64
            | Opcode::LocalGet
            | Opcode::Block
            | Opcode::Loop
            | Opcode::Br
            | Opcode::RegionLen
            | Opcode::RegionFree
            | Opcode::RegionLease
            | Opcode::RegionEndLease
            | Opcode::RegionMove
            | Opcode::RegionDrop
            | Opcode::Func
            | Opcode::Return
            | Opcode::Call
            | Opcode::CallArg
            | Opcode::ConstDataLen
            | Opcode::CallIndirect
            | Opcode::SysArgc
            | Opcode::ChanSend
            | Opcode::ChanTrySend
            | Opcode::ChanRecv
            | Opcode::ChanTryRecv
            | Opcode::ChanRecvVal
            | Opcode::ChanClose
            | Opcode::TaskSpawn
            | Opcode::TaskSelf
            | Opcode::SysCpuCount
            | Opcode::FfiBuf
            | Opcode::FfiCall => {}
            Opcode::ChanBindEventfd => {
                if let Some(b) = live.get_mut(frame.in_b as usize) {
                    *b = true;
                }
            }
            Opcode::ArenaSlice
            | Opcode::Abs
            | Opcode::Sqrt
            | Opcode::Floor
            | Opcode::Ceil
            | Opcode::Ln
            | Opcode::Exp
            | Opcode::MaskNot
            | Opcode::Cast
            | Opcode::ReduceSum
            | Opcode::ReduceMax
            | Opcode::ReduceMin
            | Opcode::RingEnqueue
            | Opcode::AssertContract
            | Opcode::If
            | Opcode::BrIf
            | Opcode::BrTable
            | Opcode::SysOpenAt
            | Opcode::SysClose
            | Opcode::SysClockGettime
            | Opcode::SysExit
            | Opcode::SysEpollCreate
            | Opcode::TaskJoin => {
                if let Some(a) = live.get_mut(frame.in_a as usize) {
                    *a = true;
                }
            }
            Opcode::SysArgv
            | Opcode::SysRead
            | Opcode::SysWrite
            | Opcode::SysBind
            | Opcode::SysConnect
            | Opcode::SysGetsockname
            | Opcode::SysSendTo
            | Opcode::SysRecvFrom => {
                let (a_node, _slot) = frame.decode_in_a_u16_pair();
                let (c_node, d_node) = frame.decode_u16_pair();
                for n_idx in [a_node, c_node, d_node] {
                    if let Some(slot) = live.get_mut(n_idx as usize) {
                        *slot = true;
                    }
                }
            }
            Opcode::SysSocket | Opcode::SysSetsockopt | Opcode::SysEpollCtl => {
                let (a_node, b_node) = frame.decode_in_a_u16_pair();
                for n_idx in [a_node, b_node, frame.in_b] {
                    if let Some(slot) = live.get_mut(n_idx as usize) {
                        *slot = true;
                    }
                }
            }
            Opcode::SysAccept => {
                let sentinel = u32::from(CALL_ARG_SENTINEL);
                let (fd_node, _addr_slot) = frame.decode_in_a_u16_pair();
                let (addr_off, flags_node) = frame.decode_u16_pair();
                for n_idx in [fd_node, flags_node] {
                    if let Some(slot) = live.get_mut(n_idx as usize) {
                        *slot = true;
                    }
                }
                if addr_off != sentinel {
                    if let Some(slot) = live.get_mut(addr_off as usize) {
                        *slot = true;
                    }
                }
            }
            Opcode::SysEpollWait => {
                let (epfd_node, _out_slot) = frame.decode_in_a_u16_pair();
                for n_idx in [epfd_node, frame.in_b] {
                    if let Some(slot) = live.get_mut(n_idx as usize) {
                        *slot = true;
                    }
                }
            }
            Opcode::SysListen | Opcode::SysEventfd => {
                for n_idx in [frame.in_a, frame.in_b] {
                    if let Some(slot) = live.get_mut(n_idx as usize) {
                        *slot = true;
                    }
                }
            }
            Opcode::SysStat => {
                let (fd_node, _path_slot) = frame.decode_in_a_u16_pair();
                let (_out_slot, out_off) = frame.decode_u16_pair();
                for n_idx in [fd_node, out_off] {
                    if let Some(slot) = live.get_mut(n_idx as usize) {
                        *slot = true;
                    }
                }
            }
            Opcode::ArenaMutate
            | Opcode::LocalSet
            | Opcode::ConstDataLoad
            | Opcode::RegionNew
            | Opcode::RegionGrow
            | Opcode::RegionLoad => {
                if let Some(b) = live.get_mut(frame.in_b as usize) {
                    *b = true;
                }
            }
            Opcode::RegionStore => {
                let (idx_node, val_node) = frame.decode_u16_pair();
                if let Some(a) = live.get_mut(idx_node as usize) {
                    *a = true;
                }
                if let Some(b) = live.get_mut(val_node as usize) {
                    *b = true;
                }
            }
            Opcode::RegionColumn => {
                if frame.in_b != u32::from(CALL_ARG_SENTINEL) {
                    if let Some(b) = live.get_mut(frame.in_b as usize) {
                        *b = true;
                    }
                }
            }
            Opcode::RegionColumnStore => {
                let (_slot, len_raw) = frame.decode_in_a_u16_pair();
                if len_raw != u32::from(CALL_ARG_SENTINEL) {
                    if let Some(a) = live.get_mut(len_raw as usize) {
                        *a = true;
                    }
                }
                if let Some(b) = live.get_mut(frame.in_b as usize) {
                    *b = true;
                }
            }
            Opcode::Else | Opcode::End => {
                if frame.in_b != 0 {
                    if let Some(a) = live.get_mut(frame.in_a as usize) {
                        *a = true;
                    }
                }
            }
            Opcode::Add
            | Opcode::Sub
            | Opcode::Mul
            | Opcode::Div
            | Opcode::Rem
            | Opcode::BitAnd
            | Opcode::BitOr
            | Opcode::BitXor
            | Opcode::Shl
            | Opcode::ShrU
            | Opcode::ShrS
            | Opcode::Min
            | Opcode::Max
            | Opcode::CmpGt
            | Opcode::CmpLt
            | Opcode::CmpEq
            | Opcode::CmpLtU
            | Opcode::MaskAnd
            | Opcode::MaskOr
            | Opcode::SelectZero
            | Opcode::FilterCompact
            | Opcode::Gather => {
                if let Some(a) = live.get_mut(frame.in_a as usize) {
                    *a = true;
                }
                if let Some(b) = live.get_mut(frame.in_b as usize) {
                    *b = true;
                }
            }
            Opcode::Fma => {
                let (in_b, in_c) = frame.decode_fma_bc();
                if let Some(a) = live.get_mut(frame.in_a as usize) {
                    *a = true;
                }
                if let Some(b) = live.get_mut(in_b as usize) {
                    *b = true;
                }
                if let Some(c) = live.get_mut(in_c as usize) {
                    *c = true;
                }
            }
        }
    }
    live
}

/// **Tier 0 — Zero-Copy Reference Columnar & Structured Control-Flow Interpreter (Golden Oracle)**.
///
/// Verifies the `.rl` program in $O(N)$ and evaluates each node sequentially using
/// zero-copy `Cow<'a, [f64]>` borrows on `ArenaInput` and `ArenaSlice`, or executes
/// structured WASM-style control flow, 64 typed scalar local slots, and declared regions.
///
/// # Errors
/// Returns [`ExecError`] if verification, input binding, loop bounds, region bounds/allocation, integer division, casts, or contract assertions fail.
pub fn execute_tier0_interpreter(
    program: &RulProgram,
    inputs: &[&[f64]],
) -> Result<ExecutionReport, ExecError> {
    execute_tier0_interpreter_with_input(program, inputs, &[])
}

/// Host I/O environment supplied to [`execute_tier0_with_io`].
#[derive(Debug, Clone, Copy, Default)]
pub struct Tier0IoEnv<'a> {
    /// User process arguments (excluding `argv[0]`), exposed via `SysArgc` and `SysArgv`.
    pub args: &'a [Vec<u8>],
    /// Buffered standard input stream (`fd 0`), exposed via `SysRead(0, ...)` (or `RegionRole::Input`).
    pub stdin: &'a [u8],
    /// Optional working directory for resolving relative paths under `AT_FDCWD`.
    pub cwd: Option<&'a Path>,
}

/// Execution result returned by [`execute_tier0_with_io`].
#[derive(Debug, Clone, PartialEq)]
pub struct Tier0IoReport {
    /// Normal completion report, or `None` when terminated early via `SysExit(code)`.
    pub report: Option<ExecutionReport>,
    /// Captured standard output (`fd 1`) bytes written via `SysWrite(1, ...)`.
    pub stdout: Vec<u8>,
    /// Captured standard error (`fd 2`) bytes written via `SysWrite(2, ...)`.
    pub stderr: Vec<u8>,
    /// Process exit code (`0` on normal return, or clamped `0..=63` on `SysExit`).
    pub exit_code: i32,
}

/// Clamps a `SysExit` code to `0..=63` so user exit codes never collide with ISA trap codes `70..=76`.
#[must_use]
pub(crate) const fn clamp_sys_exit_code(code: i64) -> i32 {
    if code <= 0 {
        0
    } else if code > 63 {
        63
    } else {
        #[expect(clippy::cast_possible_truncation, reason = "clamped to 1..=63")]
        {
            code as i32
        }
    }
}

/// Maximum number of open file descriptors (`0..1024`) in `Tier0FdTable`.
const MAX_TIER0_FDS: usize = 1024;
/// Number of allocatable user file descriptor slots (`3..1024`).
const MAX_TIER0_USER_FDS: usize = MAX_TIER0_FDS - 3;
/// Number of initial yield-only epoll poll iterations before sleeping in `Condvar::wait_timeout`,
/// avoiding coarse OS timer ticks (e.g. Windows 15.625 ms) on active loopback keep-alive traffic
/// while keeping idle/stalled sockets at 0% CPU spin.
const TIER0_EPOLL_FAST_POLLS: u32 = 32;

#[derive(Debug)]
enum Tier0Socket {
    Unbound {
        domain: i64,
        is_dgram: bool,
        nonblocking: bool,
        reuseaddr: bool,
        reuseport: bool,
        nodelay: bool,
    },
    TcpListener {
        listener: Arc<TcpListener>,
        probe_lock: Arc<Mutex<()>>,
        local_addr: SocketAddr,
        domain: i64,
        nonblocking: bool,
        shared_reuseport: bool,
        nodelay: bool,
        listening: bool,
        pending_accepted: VecDeque<(TcpStream, SocketAddr)>,
    },
    TcpStream {
        stream: Arc<TcpStream>,
        domain: i64,
        nonblocking: bool,
        /// Set when a non-blocking connect finished: the first `SysConnect` afterwards reports
        /// success (`0`) like Linux `SS_CONNECTING -> SS_CONNECTED`; later calls get `-EISCONN`.
        connect_unreported: bool,
    },
    /// Non-blocking TCP `connect(2)` in flight (`SOCK_NONBLOCK` + `SysConnect`).
    ///
    /// A bounded worker thread performs the blocking handshake and reports the result over
    /// `rx`; `SysEpollWait` / `SysConnect` poll it without ever blocking the interpreter.
    TcpConnecting {
        domain: i64,
        reuseaddr: bool,
        reuseport: bool,
        nodelay: bool,
        rx: std::sync::mpsc::Receiver<std::io::Result<TcpStream>>,
        /// Negative errno once the handshake failed (kept until the caller observes it).
        failed: Option<i64>,
    },
    Udp {
        socket: Arc<UdpSocket>,
        probe_lock: Arc<Mutex<()>>,
        local_addr: SocketAddr,
        domain: i64,
        nonblocking: bool,
        shared_reuseport: bool,
        connected: bool,
    },
}

/// Progress of a [`Tier0Socket::TcpConnecting`] handshake.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConnectProgress {
    /// The socket is not (or no longer) in the connecting state.
    NotConnecting,
    /// The handshake is still in flight.
    Pending,
    /// The handshake finished; the socket was promoted to [`Tier0Socket::TcpStream`].
    Established,
    /// The handshake failed with this negative errno.
    Failed(i64),
}

/// Upper bound for one background non-blocking `connect` attempt (keeps worker threads finite).
const TIER0_CONNECT_TIMEOUT: Duration = Duration::from_secs(60);
/// Maximum number of simultaneously running background connect workers per process.
const TIER0_MAX_CONNECT_WORKERS: usize = 256;
static TIER0_CONNECT_WORKERS: AtomicUsize = AtomicUsize::new(0);

/// Decrements the live worker counter when the worker thread ends (also on unwind).
struct ConnectWorkerGuard;

impl Drop for ConnectWorkerGuard {
    fn drop(&mut self) {
        TIER0_CONNECT_WORKERS.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Starts a background TCP connect; `Err` carries a negative errno (`-EAGAIN` when saturated).
fn spawn_tier0_connect(
    target: SocketAddr,
) -> Result<std::sync::mpsc::Receiver<std::io::Result<TcpStream>>, i64> {
    let prev = TIER0_CONNECT_WORKERS.fetch_add(1, Ordering::AcqRel);
    if prev >= TIER0_MAX_CONNECT_WORKERS {
        TIER0_CONNECT_WORKERS.fetch_sub(1, Ordering::AcqRel);
        return Err(-11); // -EAGAIN
    }
    let (tx, rx) = std::sync::mpsc::channel();
    let spawned = std::thread::Builder::new()
        .name("rul-tier0-connect".into())
        .spawn(move || {
            let _guard = ConnectWorkerGuard;
            let res = TcpStream::connect_timeout(&target, TIER0_CONNECT_TIMEOUT);
            // The receiver is gone when the socket was closed meanwhile; drop the stream then.
            let _ = tx.send(res);
        });
    match spawned {
        Ok(_) => Ok(rx),
        Err(_) => {
            TIER0_CONNECT_WORKERS.fetch_sub(1, Ordering::AcqRel);
            Err(-11) // -EAGAIN
        }
    }
}

impl Tier0Socket {
    const fn domain(&self) -> i64 {
        match self {
            Self::Unbound { domain, .. }
            | Self::TcpListener { domain, .. }
            | Self::TcpStream { domain, .. }
            | Self::TcpConnecting { domain, .. }
            | Self::Udp { domain, .. } => *domain,
        }
    }

    /// Polls an in-flight non-blocking connect and promotes it to a stream when it finished.
    fn advance_connect(&mut self) -> ConnectProgress {
        let (stream, domain, nodelay) = match self {
            Self::TcpConnecting {
                rx,
                failed,
                domain,
                nodelay,
                ..
            } => {
                if let Some(errno) = *failed {
                    return ConnectProgress::Failed(errno);
                }
                match rx.try_recv() {
                    Ok(Ok(stream)) => (stream, *domain, *nodelay),
                    Ok(Err(e)) => {
                        let errno = io_err_to_neg_errno(&e);
                        *failed = Some(errno);
                        return ConnectProgress::Failed(errno);
                    }
                    Err(std::sync::mpsc::TryRecvError::Empty) => return ConnectProgress::Pending,
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        *failed = Some(-103); // -ECONNABORTED
                        return ConnectProgress::Failed(-103);
                    }
                }
            }
            _ => return ConnectProgress::NotConnecting,
        };
        if let Err(e) = stream.set_nonblocking(true) {
            let errno = io_err_to_neg_errno(&e);
            if let Self::TcpConnecting { failed, .. } = self {
                *failed = Some(errno);
            }
            return ConnectProgress::Failed(errno);
        }
        if nodelay {
            let _ = stream.set_nodelay(true);
        }
        *self = Self::TcpStream {
            stream: Arc::new(stream),
            domain,
            nonblocking: true,
            connect_unreported: true,
        };
        ConnectProgress::Established
    }

    const fn expected_addr_len(&self) -> usize {
        if self.domain() == SYS_AF_INET6 {
            SYS_SOCKADDR_IN6_LEN
        } else {
            SYS_SOCKADDR_IN_LEN
        }
    }
}

#[derive(Debug)]
struct Tier0FileState {
    file: Arc<std::fs::File>,
    path: PathBuf,
    is_dir: bool,
    can_read: bool,
    can_write: bool,
}

#[derive(Debug, Default)]
struct Tier0Epoll {
    /// Registered target virtual FDs -> `(interested_events, user_token, fd_id)`.
    watches: BTreeMap<i64, (u32, i64, u64)>,
}

#[derive(Debug)]
struct Tier0EventfdState {
    counter: u64,
    closed: bool,
}

#[derive(Debug)]
struct Tier0Eventfd {
    nonblocking: bool,
    state: Mutex<Tier0EventfdState>,
    cv: Condvar,
    epoll_wake: Arc<(Mutex<u64>, Condvar)>,
}

impl Tier0Eventfd {
    fn new(initval: u64, nonblocking: bool, epoll_wake: Arc<(Mutex<u64>, Condvar)>) -> Self {
        Self {
            nonblocking,
            state: Mutex::new(Tier0EventfdState {
                counter: initval,
                closed: false,
            }),
            cv: Condvar::new(),
            epoll_wake,
        }
    }

    fn notify_epoll(&self) {
        let (lock, cv) = &*self.epoll_wake;
        let mut seq = lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *seq = seq.wrapping_add(1);
        cv.notify_all();
    }

    fn signal_one(&self) {
        let mut g = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if g.closed {
            return;
        }
        if g.counter < u64::MAX - 1 {
            g.counter += 1;
            self.cv.notify_all();
            drop(g);
            self.notify_epoll();
        }
    }

    fn probe_readiness(&self) -> u32 {
        let g = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut mask = 0u32;
        if g.counter > 0 {
            mask |= u32::try_from(SYS_EPOLLIN).unwrap_or(1);
        }
        if g.counter < u64::MAX - 1 {
            mask |= u32::try_from(SYS_EPOLLOUT).unwrap_or(4);
        }
        mask
    }

    fn read_u64(&self, shared: &Tier0SharedRuntime) -> Result<Result<u64, i64>, ()> {
        let mut g = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while g.counter == 0 {
            if shared.is_terminated() {
                return Err(());
            }
            if self.nonblocking {
                return Ok(Err(-11)); // -EAGAIN
            }
            g = self
                .cv
                .wait(g)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        let val = g.counter;
        g.counter = 0;
        self.cv.notify_all();
        drop(g);
        self.notify_epoll();
        Ok(Ok(val))
    }

    fn write_u64(&self, add: u64, shared: &Tier0SharedRuntime) -> Result<Result<(), i64>, ()> {
        if add == u64::MAX {
            return Ok(Err(-22)); // -EINVAL
        }
        let max_counter = u64::MAX - 1;
        let mut g = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while add > max_counter - g.counter {
            if shared.is_terminated() {
                return Err(());
            }
            if self.nonblocking {
                return Ok(Err(-11)); // -EAGAIN
            }
            g = self
                .cv
                .wait(g)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        g.counter += add;
        if add > 0 {
            self.cv.notify_all();
            drop(g);
            self.notify_epoll();
        }
        Ok(Ok(()))
    }

    fn mark_closed(&self) {
        let mut g = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        g.closed = true;
        self.cv.notify_all();
        drop(g);
        self.notify_epoll();
    }
}

#[derive(Debug, Clone)]
enum Tier0FdHandle {
    File(Arc<Tier0FileState>),
    Socket(Arc<Mutex<Tier0Socket>>),
    Epoll(Arc<Mutex<Tier0Epoll>>),
    Eventfd(Arc<Tier0Eventfd>),
}

type ReuseTcpMap = HashMap<(i64, SocketAddr), Vec<(Weak<TcpListener>, Arc<Mutex<()>>)>>;
type ReuseUdpMap = HashMap<(i64, SocketAddr), Vec<(Weak<UdpSocket>, Arc<Mutex<()>>)>>;

#[derive(Debug)]
pub(crate) struct Tier0FdTable {
    args: Vec<Vec<u8>>,
    stdin: Mutex<(Vec<u8>, usize)>,
    stdout: Mutex<Vec<u8>>,
    stderr: Mutex<Vec<u8>>,
    cwd: Option<PathBuf>,
    next_fd_id: AtomicU64,
    slots: Mutex<Vec<Option<(u64, Tier0FdHandle)>>>,
    epoll_wake: Arc<(Mutex<u64>, Condvar)>,
    reuseport_tcp: Mutex<ReuseTcpMap>,
    reuseport_udp: Mutex<ReuseUdpMap>,
}

impl Tier0FdTable {
    fn new(io_env: &Tier0IoEnv<'_>, stdin_consumed_by_input_region: bool) -> Self {
        let cursor = if stdin_consumed_by_input_region {
            io_env.stdin.len()
        } else {
            0
        };
        Self {
            args: io_env.args.to_vec(),
            stdin: Mutex::new((io_env.stdin.to_vec(), cursor)),
            stdout: Mutex::new(Vec::new()),
            stderr: Mutex::new(Vec::new()),
            cwd: io_env.cwd.map(Path::to_path_buf),
            next_fd_id: AtomicU64::new(1),
            slots: Mutex::new(Vec::new()),
            epoll_wake: Arc::new((Mutex::new(0u64), Condvar::new())),
            reuseport_tcp: Mutex::new(HashMap::new()),
            reuseport_udp: Mutex::new(HashMap::new()),
        }
    }

    fn take_stdout(&self) -> Vec<u8> {
        let mut g = self
            .stdout
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        std::mem::take(&mut *g)
    }

    fn take_stderr(&self) -> Vec<u8> {
        let mut g = self
            .stderr
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        std::mem::take(&mut *g)
    }

    fn has_free_slot(&self) -> bool {
        let slots = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        slots.iter().any(Option::is_none) || slots.len() < MAX_TIER0_USER_FDS
    }

    fn alloc_insert(&self, handle: Tier0FdHandle) -> Option<i64> {
        let mut slots = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let id = self.next_fd_id.fetch_add(1, Ordering::Relaxed);
        if let Some(pos) = slots.iter().position(Option::is_none) {
            if let Some(s) = slots.get_mut(pos) {
                *s = Some((id, handle));
            }
            Some(i64::try_from(pos + 3).unwrap_or(-24))
        } else if slots.len() < MAX_TIER0_USER_FDS {
            let pos = slots.len();
            slots.push(Some((id, handle)));
            Some(i64::try_from(pos + 3).unwrap_or(-24))
        } else {
            None
        }
    }

    fn get_slot(&self, fd: i64) -> Option<(u64, Tier0FdHandle)> {
        if fd < 3 {
            return None;
        }
        let idx = usize::try_from(fd - 3).ok()?;
        let slots = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        slots.get(idx).and_then(Option::as_ref).cloned()
    }

    fn resolve_path(&self, dirfd: i64, path_bytes: &[u8]) -> Result<PathBuf, i64> {
        #[cfg(not(any(unix, windows)))]
        let (os_path, is_abs) = {
            // No platform path encoding on this target (e.g.
            // wasm32-unknown-unknown): paths are plain UTF-8.
            let Ok(s) = std::str::from_utf8(path_bytes) else {
                return Err(-22); // -EINVAL
            };
            (Path::new(s), path_bytes.first() == Some(&b'/'))
        };
        #[cfg(unix)]
        let (os_path, is_abs) = (
            OsStr::from_bytes(path_bytes),
            path_bytes.first() == Some(&b'/'),
        );
        #[cfg(windows)]
        let (os_path, is_abs) = {
            let Ok(s) = std::str::from_utf8(path_bytes) else {
                return Err(-22); // -EINVAL
            };
            let abs = path_bytes.first() == Some(&b'/')
                || path_bytes.first() == Some(&b'\\')
                || (path_bytes.len() >= 2 && path_bytes.get(1) == Some(&b':'));
            (Path::new(s), abs)
        };
        if is_abs {
            return Ok(PathBuf::from(os_path));
        }
        if dirfd == SYS_AT_FDCWD {
            if let Some(cwd) = &self.cwd {
                Ok(cwd.join(os_path))
            } else {
                Ok(PathBuf::from(os_path))
            }
        } else if dirfd < 0 {
            Err(-9) // -EBADF
        } else if dirfd < 3 {
            Err(-20) // -ENOTDIR
        } else {
            let Some((_, handle)) = self.get_slot(dirfd) else {
                return Err(-9);
            };
            let Tier0FdHandle::File(file_st) = handle else {
                return Err(-20);
            };
            if !file_st.is_dir {
                return Err(-20);
            }
            Ok(file_st.path.join(os_path))
        }
    }

    fn resolve_socket(&self, fd: i64) -> Result<Arc<Mutex<Tier0Socket>>, i64> {
        if fd < 0 {
            return Err(-9); // -EBADF
        }
        if fd <= 2 {
            return Err(-88); // -ENOTSOCK
        }
        let Some((_, handle)) = self.get_slot(fd) else {
            return Err(-9); // -EBADF
        };
        match handle {
            Tier0FdHandle::Socket(sock) => Ok(sock),
            Tier0FdHandle::File(_) | Tier0FdHandle::Epoll(_) | Tier0FdHandle::Eventfd(_) => {
                Err(-88) // -ENOTSOCK
            }
        }
    }

    fn resolve_epoll(&self, epfd: i64) -> Result<Arc<Mutex<Tier0Epoll>>, i64> {
        if epfd < 0 {
            return Err(-9); // -EBADF
        }
        if epfd <= 2 {
            return Err(-22); // -EINVAL
        }
        let Some((_, handle)) = self.get_slot(epfd) else {
            return Err(-9); // -EBADF
        };
        match handle {
            Tier0FdHandle::Epoll(ep) => Ok(ep),
            _ => Err(-22), // -EINVAL
        }
    }

    fn resolve_eventfd(&self, fd: i64) -> Result<Arc<Tier0Eventfd>, i64> {
        if fd < 0 {
            return Err(-9); // -EBADF
        }
        if fd <= 2 {
            return Err(-22); // -EINVAL
        }
        let Some((_, handle)) = self.get_slot(fd) else {
            return Err(-9); // -EBADF
        };
        match handle {
            Tier0FdHandle::Eventfd(ev) => Ok(ev),
            _ => Err(-22), // -EINVAL
        }
    }

    fn has_non_listening_tcp_bound_at(&self, target: SocketAddr) -> bool {
        let sockets: Vec<Arc<Mutex<Tier0Socket>>> = {
            let slots = self
                .slots
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            slots
                .iter()
                .flatten()
                .filter_map(|(_, h)| match h {
                    Tier0FdHandle::Socket(s) => Some(Arc::clone(s)),
                    _ => None,
                })
                .collect()
        };
        let mut saw_non_listening = false;
        for sock_arc in sockets {
            let g = sock_arc
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Tier0Socket::TcpListener {
                local_addr,
                listening,
                ..
            } = &*g
            else {
                continue;
            };
            if local_addr.port() != target.port() {
                continue;
            }
            let addr_matches = match (*local_addr, target) {
                (SocketAddr::V4(l), SocketAddr::V4(t)) => {
                    l.ip() == t.ip() || l.ip().is_unspecified()
                }
                (SocketAddr::V6(l), SocketAddr::V6(t)) => {
                    l.ip() == t.ip() || l.ip().is_unspecified()
                }
                _ => false,
            };
            if !addr_matches {
                continue;
            }
            if *listening {
                return false;
            }
            saw_non_listening = true;
        }
        saw_non_listening
    }

    fn notify_all_for_termination(&self) {
        {
            let (lock, cv) = &*self.epoll_wake;
            let mut seq = lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *seq = seq.wrapping_add(1);
            cv.notify_all();
        }
        let evs: Vec<Arc<Tier0Eventfd>> = {
            let slots = self
                .slots
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            slots
                .iter()
                .flatten()
                .filter_map(|(_, h)| match h {
                    Tier0FdHandle::Eventfd(ev) => Some(Arc::clone(ev)),
                    _ => None,
                })
                .collect()
        };
        for ev in evs {
            ev.cv.notify_all();
        }
    }

    fn close_fd(&self, fd: i64) -> i64 {
        if fd < 0 {
            return -9; // -EBADF
        }
        if fd <= 2 {
            return -1; // -EPERM (protect standard streams from reuse)
        }
        let Ok(idx) = usize::try_from(fd - 3) else {
            return -9;
        };
        let (removed, epolls) = {
            let mut slots = self
                .slots
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(slot) = slots.get_mut(idx) else {
                return -9;
            };
            let removed = slot.take();
            if removed.is_none() {
                return -9;
            }
            let epolls: Vec<Arc<Mutex<Tier0Epoll>>> = slots
                .iter()
                .flatten()
                .filter_map(|(_, h)| match h {
                    Tier0FdHandle::Epoll(ep) => Some(Arc::clone(ep)),
                    _ => None,
                })
                .collect();
            (removed, epolls)
        };
        if let Some((closed_id, handle)) = removed {
            if let Tier0FdHandle::Eventfd(ev) = handle {
                ev.mark_closed();
            }
            // Match Linux epoll semantics: closing the last reference removes fd from all epoll sets.
            for ep_arc in epolls {
                let mut ep = ep_arc
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(&(_, _, w_id)) = ep.watches.get(&fd) {
                    if w_id == closed_id {
                        ep.watches.remove(&fd);
                    }
                }
            }
            0
        } else {
            -9
        }
    }
}

fn decode_sockaddr_for_domain(domain: i64, bytes: &[u8]) -> Result<SocketAddr, i64> {
    if domain == SYS_AF_INET {
        if bytes.len() != SYS_SOCKADDR_IN_LEN {
            return Err(-22); // -EINVAL
        }
        let (Some(&b0), Some(&b1), Some(&b2), Some(&b3)) =
            (bytes.first(), bytes.get(1), bytes.get(2), bytes.get(3))
        else {
            return Err(-22);
        };
        let (Some(&b4), Some(&b5), Some(&b6), Some(&b7)) =
            (bytes.get(4), bytes.get(5), bytes.get(6), bytes.get(7))
        else {
            return Err(-22);
        };
        let family = u16::from_le_bytes([b0, b1]);
        if i64::from(family) != SYS_AF_INET {
            return Err(-22);
        }
        let port = u16::from_be_bytes([b2, b3]);
        Ok(SocketAddr::V4(SocketAddrV4::new(
            Ipv4Addr::new(b4, b5, b6, b7),
            port,
        )))
    } else if domain == SYS_AF_INET6 {
        if bytes.len() != SYS_SOCKADDR_IN6_LEN {
            return Err(-22); // -EINVAL
        }
        let (Some(&b0), Some(&b1), Some(&b2), Some(&b3)) =
            (bytes.first(), bytes.get(1), bytes.get(2), bytes.get(3))
        else {
            return Err(-22);
        };
        let family = u16::from_le_bytes([b0, b1]);
        if i64::from(family) != SYS_AF_INET6 {
            return Err(-22);
        }
        let port = u16::from_be_bytes([b2, b3]);
        let flow_bytes: [u8; 4] = bytes
            .get(4..8)
            .and_then(|s| s.try_into().ok())
            .ok_or(-22_i64)?;
        let addr_bytes: [u8; 16] = bytes
            .get(8..24)
            .and_then(|s| s.try_into().ok())
            .ok_or(-22_i64)?;
        let scope_bytes: [u8; 4] = bytes
            .get(24..28)
            .and_then(|s| s.try_into().ok())
            .ok_or(-22_i64)?;
        Ok(SocketAddr::V6(SocketAddrV6::new(
            Ipv6Addr::from(addr_bytes),
            port,
            u32::from_be_bytes(flow_bytes),
            u32::from_le_bytes(scope_bytes),
        )))
    } else {
        Err(-97) // -EAFNOSUPPORT
    }
}

fn encode_sockaddr(addr: SocketAddr, dst: &mut [u8], zero_pad_28: bool) -> usize {
    match addr {
        SocketAddr::V4(v4) => {
            let mut raw = [0u8; SYS_SOCKADDR_IN6_LEN];
            if let Some(s) = raw.get_mut(0..2) {
                s.copy_from_slice(&2u16.to_le_bytes());
            }
            if let Some(s) = raw.get_mut(2..4) {
                s.copy_from_slice(&v4.port().to_be_bytes());
            }
            if let Some(s) = raw.get_mut(4..8) {
                s.copy_from_slice(&v4.ip().octets());
            }
            let write_len = if zero_pad_28 {
                SYS_SOCKADDR_IN6_LEN
            } else {
                SYS_SOCKADDR_IN_LEN
            };
            if let (Some(d), Some(src)) = (dst.get_mut(..write_len), raw.get(..write_len)) {
                d.copy_from_slice(src);
            }
            SYS_SOCKADDR_IN_LEN
        }
        SocketAddr::V6(v6) => {
            let mut raw = [0u8; SYS_SOCKADDR_IN6_LEN];
            if let Some(s) = raw.get_mut(0..2) {
                s.copy_from_slice(&10u16.to_le_bytes());
            }
            if let Some(s) = raw.get_mut(2..4) {
                s.copy_from_slice(&v6.port().to_be_bytes());
            }
            if let Some(s) = raw.get_mut(4..8) {
                s.copy_from_slice(&v6.flowinfo().to_be_bytes());
            }
            if let Some(s) = raw.get_mut(8..24) {
                s.copy_from_slice(&v6.ip().octets());
            }
            if let Some(s) = raw.get_mut(24..28) {
                s.copy_from_slice(&v6.scope_id().to_le_bytes());
            }
            if let Some(d) = dst.get_mut(..SYS_SOCKADDR_IN6_LEN) {
                d.copy_from_slice(&raw);
            }
            SYS_SOCKADDR_IN6_LEN
        }
    }
}

fn probe_tier0_socket_readiness(sock: &mut Tier0Socket, interested: u32) -> u32 {
    let want_in = (interested & 1) != 0;
    let want_out = (interested & 4) != 0;
    match sock.advance_connect() {
        // In-flight connect: not writable yet (Linux `tcp_poll` in SYN_SENT reports nothing).
        ConnectProgress::Pending => return 0,
        // Failed connect: EPOLLERR | EPOLLHUP (plus EPOLLOUT when requested, like Linux).
        ConnectProgress::Failed(_) => return 8 | 16 | if want_out { 4 } else { 0 },
        // Established promotes to `TcpStream`: fall through to the regular probe (EPOLLOUT).
        ConnectProgress::Established | ConnectProgress::NotConnecting => {}
    }
    match sock {
        Tier0Socket::TcpConnecting { .. } => 0,
        // Linux `tcp_poll` asserts EPOLLHUP (16) for TCP sockets in TCP_CLOSE
        // (fresh, bound-not-listening, or after failed connect), while `datagram_poll` returns 0
        // (and EPOLLOUT if requested on UDP).
        Tier0Socket::Unbound {
            is_dgram: false, ..
        } => 16 | if want_out { 4 } else { 0 },
        Tier0Socket::Unbound { is_dgram: true, .. } => {
            if want_out {
                4
            } else {
                0
            }
        }
        Tier0Socket::TcpListener {
            listener,
            probe_lock,
            listening,
            nonblocking,
            shared_reuseport,
            pending_accepted,
            ..
        } => {
            if !*listening {
                return 16; // EPOLLHUP (TCP_CLOSE: bound but not listening)
            }
            if !want_in {
                return 0;
            }
            if !pending_accepted.is_empty() {
                return 1; // EPOLLIN
            }
            let res = if *shared_reuseport {
                let _guard = probe_lock
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                listener.accept()
            } else if *nonblocking {
                listener.accept()
            } else {
                let _guard = probe_lock
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let _ = listener.set_nonblocking(true);
                let r = listener.accept();
                let _ = listener.set_nonblocking(false);
                r
            };
            match res {
                Ok((stream, peer)) => {
                    pending_accepted.push_back((stream, peer));
                    1 // EPOLLIN
                }
                Err(e) if e.kind() == ErrorKind::WouldBlock => 0,
                Err(_) => 8, // EPOLLERR
            }
        }
        Tier0Socket::TcpStream {
            stream,
            nonblocking,
            ..
        } => {
            if !*nonblocking {
                let _ = stream.set_nonblocking(true);
            }
            let mut byte = [0u8; 1];
            let res = stream.peek(&mut byte);
            if !*nonblocking {
                let _ = stream.set_nonblocking(false);
            }
            tcp_stream_peek_epoll_events(&res, want_in, want_out)
        }
        Tier0Socket::Udp {
            socket,
            probe_lock,
            nonblocking,
            shared_reuseport,
            ..
        } => {
            let mut ev = if want_out { 4 } else { 0 };
            if !want_in {
                return ev;
            }
            let mut byte = [0u8; 1];
            let res = if *shared_reuseport {
                let _guard = probe_lock
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                socket.peek_from(&mut byte)
            } else if *nonblocking {
                socket.peek_from(&mut byte)
            } else {
                let _guard = probe_lock
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let _ = socket.set_nonblocking(true);
                let r = socket.peek_from(&mut byte);
                let _ = socket.set_nonblocking(false);
                r
            };
            match res {
                Ok(_) => ev | 1, // EPOLLIN
                #[cfg(windows)]
                Err(e) if e.raw_os_error() == Some(10040) => ev | 1, // WSAEMSGSIZE: >1B datagram queued
                Err(e) if e.kind() == ErrorKind::WouldBlock => ev,
                Err(_) => {
                    ev |= 8; // EPOLLERR
                    ev
                }
            }
        }
    }
}

fn tcp_stream_peek_epoll_events(
    res: &std::io::Result<usize>,
    want_in: bool,
    want_out: bool,
) -> u32 {
    let mut ev = if want_out { 4 } else { 0 };
    match res {
        Ok(_) => {
            // Both available data (`Ok(n > 0)`) and peer TCP FIN (`Ok(0)` in TCP_CLOSE_WAIT)
            // assert EPOLLIN (1) on Linux `tcp_poll`.
            if want_in {
                ev |= 1;
            }
            ev
        }
        Err(e) if e.kind() == ErrorKind::WouldBlock => ev,
        Err(e)
            if matches!(
                e.kind(),
                ErrorKind::ConnectionReset | ErrorKind::ConnectionAborted
            ) =>
        {
            ev | (if want_in { 1 } else { 0 }) | 8 | 16
        }
        Err(_) => ev | 8, // EPOLLERR
    }
}

fn io_err_to_neg_errno(err: &std::io::Error) -> i64 {
    #[cfg(target_os = "windows")]
    {
        crate::aot_windows::windows_io_err_to_neg_errno(err)
    }
    #[cfg(target_os = "macos")]
    {
        let raw = err.raw_os_error().unwrap_or(5);
        -i64::from(crate::aot_macos::darwin_errno_to_portable(raw))
    }
    #[cfg(all(not(target_os = "macos"), not(target_os = "windows")))]
    {
        let raw = err.raw_os_error().unwrap_or(5);
        -i64::from(raw)
    }
}

pub(crate) fn check_region_slice_bounds(
    node_idx: u32,
    slot: u32,
    off: i64,
    len: i64,
    region_len: usize,
) -> Result<(usize, usize), ExecError> {
    let oob = |index: i64| ExecError::RegionBoundsOutOfRange {
        node_idx,
        slot,
        index,
        len: region_len,
    };
    let Ok(off_u) = usize::try_from(off) else {
        return Err(oob(off));
    };
    let Ok(len_u) = usize::try_from(len) else {
        return Err(oob(len));
    };
    let Some(end_u) = off_u.checked_add(len_u) else {
        return Err(oob(i64::MAX));
    };
    if end_u > region_len {
        return Err(oob(i64::try_from(end_u).unwrap_or(i64::MAX)));
    }
    Ok((off_u, end_u))
}

fn validate_path_bytes(path_bytes: &[u8]) -> Result<(), i64> {
    if path_bytes.is_empty() {
        return Err(-2); // -ENOENT
    }
    if path_bytes.len() >= SYS_MAX_PATH_BYTES {
        return Err(-36); // -ENAMETOOLONG
    }
    if path_bytes.contains(&0) {
        return Err(-22); // -EINVAL
    }
    Ok(())
}

fn write_stat_fields(meta: &std::fs::Metadata, out_slice: &mut [i64]) {
    #[cfg(not(any(unix, windows)))]
    let fields: [i64; 8] = [
        // No platform stat metadata on this target (e.g.
        // wasm32-unknown-unknown): report the portable subset (size, a
        // synthesized mode, and a single hard link) and zero the rest.
        i64::try_from(meta.len()).unwrap_or(i64::MAX),
        if meta.is_dir() { 0o040_755 } else { 0o100_644 },
        0,
        0,
        0,
        0,
        1,
        0,
    ];
    #[cfg(unix)]
    let fields: [i64; 8] = {
        #[expect(
            clippy::cast_possible_wrap,
            reason = "Linux stat u64 fields bit-cast canonically into I64"
        )]
        [
            meta.size() as i64,
            i64::from(meta.mode()),
            meta.mtime(),
            meta.mtime_nsec(),
            meta.ino() as i64,
            meta.dev() as i64,
            meta.nlink() as i64,
            (i64::from(meta.uid()) << 32) | i64::from(meta.gid()),
        ]
    };
    #[cfg(windows)]
    let fields: [i64; 8] = {
        let ft = meta.file_type();
        let mode: i64 = if ft.is_symlink() {
            0o120_777
        } else if ft.is_dir() {
            0o040_755
        } else {
            0o100_644
        };
        let (mtime_sec, mtime_nsec) = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map_or((0i64, 0i64), |d| {
                (
                    i64::try_from(d.as_secs()).unwrap_or(0),
                    i64::from(d.subsec_nanos()),
                )
            });
        let size = i64::try_from(meta.len()).unwrap_or(i64::MAX);
        [size, mode, mtime_sec, mtime_nsec, 0, 0, 1, 0]
    };
    if let Some(dst) = out_slice.get_mut(..8) {
        dst.copy_from_slice(&fields);
    }
}

enum SysEvalOutcome {
    Value(i64),
    Exit(i32),
    Terminated,
}

#[expect(
    clippy::too_many_lines,
    reason = "unified Tier 0 reference semantics for v0.7/v0.8 OS syscall opcodes"
)]
fn eval_sys_op_tier0<'a>(
    program: &RulProgram,
    frame: &NodeFrame,
    node_idx: u32,
    values: &[EvalValue<'a>],
    regions: &mut [Option<Tier0Region>; MAX_REGION_SLOTS],
    pending_call_args: &mut Option<(u32, u32)>,
    shared: &Tier0SharedRuntime,
) -> Result<SysEvalOutcome, ExecError> {
    let fd_table = &*shared.fd_table;
    let get_i64 = |idx_u32: u32| -> Result<i64, ExecError> {
        let v = values
            .get(idx_u32 as usize)
            .ok_or(ExecError::InvalidOperandState(node_idx))?;
        let EvalValue::ScalarI64(n) = *v else {
            return Err(ExecError::InvalidOperandState(node_idx));
        };
        Ok(n)
    };

    match frame.opcode {
        Opcode::SysArgc => {
            let argc = i64::try_from(fd_table.args.len()).unwrap_or(i64::MAX);
            Ok(SysEvalOutcome::Value(argc))
        }
        Opcode::SysCpuCount => {
            let n = std::thread::available_parallelism()
                .map_or(1, |p| i64::try_from(p.get()).unwrap_or(1))
                .max(1);
            Ok(SysEvalOutcome::Value(n))
        }
        Opcode::SysEventfd => {
            let initval = get_i64(frame.in_a)?;
            let flags = get_i64(frame.in_b)?;
            if initval < 0 || initval > i64::from(u32::MAX) {
                return Ok(SysEvalOutcome::Value(-22)); // -EINVAL
            }
            if (flags & !ALLOWED_EVENTFD_FLAGS) != 0 {
                return Ok(SysEvalOutcome::Value(-22)); // -EINVAL
            }
            let nonblocking = (flags & SYS_EFD_NONBLOCK) != 0;
            #[expect(clippy::cast_sign_loss, reason = "initval validated in 0..=u32::MAX")]
            let init_u64 = initval as u64;
            let ev = Arc::new(Tier0Eventfd::new(
                init_u64,
                nonblocking,
                Arc::clone(&fd_table.epoll_wake),
            ));
            match fd_table.alloc_insert(Tier0FdHandle::Eventfd(ev)) {
                Some(vfd) => Ok(SysEvalOutcome::Value(vfd)),
                None => Ok(SysEvalOutcome::Value(-24)), // -EMFILE
            }
        }
        Opcode::SysArgv => {
            let (arg_idx_node, dst_slot) = frame.decode_in_a_u16_pair();
            let (dst_off_node, max_len_node) = frame.decode_u16_pair();
            let arg_idx = get_i64(arg_idx_node)?;
            let dst_off = get_i64(dst_off_node)?;
            let max_len = get_i64(max_len_node)?;
            let region = regions
                .get_mut(dst_slot as usize)
                .and_then(Option::as_mut)
                .ok_or(ExecError::RegionAllocationFailed { slot: dst_slot })?;
            let RegionStorage::U8(buf) = &mut region.storage else {
                return Err(ExecError::InvalidOperandState(node_idx));
            };
            let (start, end) =
                check_region_slice_bounds(node_idx, dst_slot, dst_off, max_len, buf.len())?;
            let Ok(idx_u) = usize::try_from(arg_idx) else {
                return Ok(SysEvalOutcome::Value(-22)); // -EINVAL
            };
            let Some(arg_bytes) = fd_table.args.get(idx_u) else {
                return Ok(SysEvalOutcome::Value(-22)); // -EINVAL
            };
            let cap_len = end - start;
            if arg_bytes.len() > cap_len {
                return Ok(SysEvalOutcome::Value(-34)); // -ERANGE (zero bytes written)
            }
            if let Some(dst) = buf.get_mut(start..start + arg_bytes.len()) {
                dst.copy_from_slice(arg_bytes);
            }
            Ok(SysEvalOutcome::Value(
                i64::try_from(arg_bytes.len()).unwrap_or(i64::MAX),
            ))
        }
        Opcode::SysOpenAt => {
            let Some((raw_a, raw_b)) = pending_call_args.take() else {
                return Err(ExecError::InvalidOperandState(node_idx));
            };
            let path_off_node = raw_a & 0xFFFF;
            let path_len_node = raw_a >> 16;
            let flags_node = raw_b & 0xFFFF;
            let mode_node = raw_b >> 16;

            let dirfd = get_i64(frame.in_a)?;
            let path_slot = frame.in_b;
            let path_off = get_i64(path_off_node)?;
            let path_len = get_i64(path_len_node)?;
            let flags = get_i64(flags_node)?;
            let mode = get_i64(mode_node)?;

            let path_bytes: Vec<u8> = {
                let region = regions
                    .get(path_slot as usize)
                    .and_then(Option::as_ref)
                    .ok_or(ExecError::RegionAllocationFailed { slot: path_slot })?;
                let RegionStorage::U8(buf) = &region.storage else {
                    return Err(ExecError::InvalidOperandState(node_idx));
                };
                let (start, end) =
                    check_region_slice_bounds(node_idx, path_slot, path_off, path_len, buf.len())?;
                buf.get(start..end)
                    .ok_or(ExecError::RegionBoundsOutOfRange {
                        node_idx,
                        slot: path_slot,
                        index: path_off,
                        len: buf.len(),
                    })?
                    .to_vec()
            };

            let acc = flags & 3;
            if (flags & !ALLOWED_OPEN_FLAGS) != 0 || acc == 3 {
                return Ok(SysEvalOutcome::Value(-22)); // -EINVAL
            }
            let needs_read = acc == SYS_O_RDONLY || acc == SYS_O_RDWR;
            let needs_write = acc == SYS_O_WRONLY
                || acc == SYS_O_RDWR
                || (flags & (SYS_O_CREAT | SYS_O_TRUNC | SYS_O_APPEND)) != 0;
            if needs_read && (program.capability_mask & CAP_FS_READ) == 0 {
                return Ok(SysEvalOutcome::Value(-1)); // -EPERM
            }
            if needs_write && (program.capability_mask & CAP_FS_WRITE) == 0 {
                return Ok(SysEvalOutcome::Value(-1)); // -EPERM
            }
            if let Err(errno) = validate_path_bytes(&path_bytes) {
                return Ok(SysEvalOutcome::Value(errno));
            }
            if !fd_table.has_free_slot() {
                return Ok(SysEvalOutcome::Value(-24)); // -EMFILE
            }
            let full_path = match fd_table.resolve_path(dirfd, &path_bytes) {
                Ok(p) => p,
                Err(errno) => return Ok(SysEvalOutcome::Value(errno)),
            };

            #[cfg(unix)]
            let file = {
                let mut opts = OpenOptions::new();
                match acc {
                    SYS_O_RDONLY => {
                        opts.read(true);
                    }
                    SYS_O_WRONLY => {
                        opts.write(true);
                    }
                    SYS_O_RDWR => {
                        opts.read(true).write(true);
                    }
                    _ => return Ok(SysEvalOutcome::Value(-22)),
                }
                #[cfg(target_os = "macos")]
                let extra_flags: i64 = {
                    let mut df: i64 = 0;
                    if (flags & SYS_O_CREAT) != 0 {
                        df |= crate::aot_macos::DARWIN_O_CREAT as i64;
                    }
                    if (flags & SYS_O_EXCL) != 0 {
                        df |= crate::aot_macos::DARWIN_O_EXCL as i64;
                    }
                    if (flags & SYS_O_TRUNC) != 0 {
                        df |= crate::aot_macos::DARWIN_O_TRUNC as i64;
                    }
                    if (flags & SYS_O_APPEND) != 0 {
                        df |= crate::aot_macos::DARWIN_O_APPEND as i64;
                    }
                    if (flags & SYS_O_NONBLOCK) != 0 {
                        df |= crate::aot_macos::DARWIN_O_NONBLOCK as i64;
                    }
                    if (flags & SYS_O_DIRECTORY) != 0 {
                        df |= crate::aot_macos::DARWIN_O_DIRECTORY as i64;
                    }
                    df
                };
                #[cfg(not(target_os = "macos"))]
                let extra_flags: i64 = {
                    let mut lf = flags
                        & (SYS_O_CREAT | SYS_O_EXCL | SYS_O_TRUNC | SYS_O_APPEND | SYS_O_NONBLOCK);
                    if (flags & SYS_O_DIRECTORY) != 0 {
                        #[cfg(target_arch = "aarch64")]
                        {
                            lf |= 0x4000;
                        }
                        #[cfg(not(target_arch = "aarch64"))]
                        {
                            lf |= SYS_O_DIRECTORY;
                        }
                    }
                    lf
                };
                let extra_i32 = extra_flags as i32;
                opts.custom_flags(extra_i32);
                #[expect(
                    clippy::cast_sign_loss,
                    reason = "mode masked to 0o7777 permission bits"
                )]
                let mode_u32 = (mode & 0o7777) as u32;
                opts.mode(mode_u32);

                match opts.open(&full_path) {
                    Ok(f) => f,
                    Err(e) => return Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e))),
                }
            };
            #[cfg(windows)]
            let file = {
                let _ = mode;
                let want_dir = (flags & SYS_O_DIRECTORY) != 0;
                let has_creat = (flags & SYS_O_CREAT) != 0;
                let has_excl = (flags & SYS_O_EXCL) != 0;
                let has_trunc = (flags & SYS_O_TRUNC) != 0;
                let has_append = (flags & SYS_O_APPEND) != 0;
                let existing_meta = fs::metadata(&full_path).ok();
                if let Some(ref em) = existing_meta {
                    if has_creat && has_excl {
                        return Ok(SysEvalOutcome::Value(-17)); // -EEXIST
                    }
                    if em.is_dir() {
                        if needs_write {
                            return Ok(SysEvalOutcome::Value(-21)); // -EISDIR
                        }
                        let mut dir_opts = OpenOptions::new();
                        dir_opts.read(true).custom_flags(0x0200_0000); // FILE_FLAG_BACKUP_SEMANTICS
                        match dir_opts.open(&full_path) {
                            Ok(f) => f,
                            Err(e) => return Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e))),
                        }
                    } else if want_dir {
                        return Ok(SysEvalOutcome::Value(-20)); // -ENOTDIR
                    } else if has_trunc && has_append {
                        // Rust's Windows stdlib rejects `truncate(true) + append(true)` without
                        // `create_new(true)`. Truncate/create via a transient `GENERIC_WRITE`
                        // handle first, then open with atomic `append(true)` (`FILE_APPEND_DATA`).
                        let mut trunc_opts = OpenOptions::new();
                        trunc_opts.write(true).create(has_creat).truncate(true);
                        if let Err(e) = trunc_opts.open(&full_path) {
                            return Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e)));
                        }
                        let mut opts = OpenOptions::new();
                        if acc != SYS_O_WRONLY {
                            opts.read(true);
                        }
                        opts.append(true);
                        match opts.open(&full_path) {
                            Ok(f) => f,
                            Err(e) => return Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e))),
                        }
                    } else {
                        let mut opts = OpenOptions::new();
                        match acc {
                            SYS_O_RDONLY => {
                                opts.read(true);
                                if has_creat || has_trunc {
                                    opts.write(true);
                                }
                            }
                            SYS_O_WRONLY => {
                                opts.write(true);
                            }
                            SYS_O_RDWR => {
                                opts.read(true).write(true);
                            }
                            _ => return Ok(SysEvalOutcome::Value(-22)),
                        }
                        if has_creat {
                            opts.create(true);
                        }
                        if has_trunc {
                            opts.truncate(true);
                        }
                        if has_append {
                            opts.append(true);
                        }
                        match opts.open(&full_path) {
                            Ok(f) => f,
                            Err(e) => return Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e))),
                        }
                    }
                } else if want_dir {
                    return Ok(SysEvalOutcome::Value(-2)); // -ENOENT
                } else if has_trunc && has_append && !(has_creat && has_excl) {
                    if !has_creat {
                        return Ok(SysEvalOutcome::Value(-2)); // -ENOENT
                    }
                    let mut trunc_opts = OpenOptions::new();
                    trunc_opts.write(true).create(true).truncate(true);
                    if let Err(e) = trunc_opts.open(&full_path) {
                        return Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e)));
                    }
                    let mut opts = OpenOptions::new();
                    if acc != SYS_O_WRONLY {
                        opts.read(true);
                    }
                    opts.append(true);
                    match opts.open(&full_path) {
                        Ok(f) => f,
                        Err(e) => return Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e))),
                    }
                } else {
                    let mut opts = OpenOptions::new();
                    match acc {
                        SYS_O_RDONLY => {
                            opts.read(true);
                            if has_creat || has_trunc {
                                opts.write(true);
                            }
                        }
                        SYS_O_WRONLY => {
                            opts.write(true);
                        }
                        SYS_O_RDWR => {
                            opts.read(true).write(true);
                        }
                        _ => return Ok(SysEvalOutcome::Value(-22)),
                    }
                    if has_creat && has_excl {
                        opts.create_new(true);
                    } else if has_creat {
                        opts.create(true);
                    }
                    if has_trunc {
                        opts.truncate(true);
                    }
                    if has_append {
                        opts.append(true);
                    }
                    match opts.open(&full_path) {
                        Ok(f) => f,
                        Err(e) => return Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e))),
                    }
                }
            };
            #[cfg(not(any(unix, windows)))]
            let file = {
                let _ = mode;
                // No host filesystem integration on this target (e.g.
                // wasm32-unknown-unknown): the open simply fails and the
                // error is mapped to a negative errno as on other targets.
                match OpenOptions::new().read(true).write(true).open(&full_path) {
                    Ok(f) => f,
                    Err(e) => return Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e))),
                }
            };
            let is_dir = file.metadata().map(|m| m.is_dir()).unwrap_or(false);
            let stored_path = if full_path.is_absolute() {
                full_path
            } else {
                std::env::current_dir().map_or(full_path.clone(), |d| d.join(&full_path))
            };
            let Some(fd) = fd_table.alloc_insert(Tier0FdHandle::File(Arc::new(Tier0FileState {
                file: Arc::new(file),
                path: stored_path,
                is_dir,
                can_read: acc == SYS_O_RDONLY || acc == SYS_O_RDWR,
                can_write: acc == SYS_O_WRONLY || acc == SYS_O_RDWR,
            }))) else {
                return Ok(SysEvalOutcome::Value(-24)); // -EMFILE
            };
            Ok(SysEvalOutcome::Value(fd))
        }
        Opcode::SysRead => {
            let (fd_node, dst_slot) = frame.decode_in_a_u16_pair();
            let (dst_off_node, len_node) = frame.decode_u16_pair();
            let fd = get_i64(fd_node)?;
            let dst_off = get_i64(dst_off_node)?;
            let len = get_i64(len_node)?;

            let region = regions
                .get_mut(dst_slot as usize)
                .and_then(Option::as_mut)
                .ok_or(ExecError::RegionAllocationFailed { slot: dst_slot })?;
            let RegionStorage::U8(buf) = &mut region.storage else {
                return Err(ExecError::InvalidOperandState(node_idx));
            };
            let (start, end) =
                check_region_slice_bounds(node_idx, dst_slot, dst_off, len, buf.len())?;

            if fd < 0 || fd == 1 || fd == 2 {
                return Ok(SysEvalOutcome::Value(-9)); // -EBADF
            }
            if fd == 0 {
                if (program.capability_mask & CAP_STDIO) == 0 {
                    return Ok(SysEvalOutcome::Value(-1)); // -EPERM
                }
                let mut stdin_g = fd_table
                    .stdin
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let avail = stdin_g.0.get(stdin_g.1..).unwrap_or(&[]);
                let to_copy = avail.len().min(end - start);
                if let (Some(dst), Some(src)) =
                    (buf.get_mut(start..start + to_copy), avail.get(..to_copy))
                {
                    dst.copy_from_slice(src);
                }
                stdin_g.1 = stdin_g.1.saturating_add(to_copy);
                return Ok(SysEvalOutcome::Value(
                    i64::try_from(to_copy).unwrap_or(i64::MAX),
                ));
            }
            if (program.capability_mask & (CAP_FS_READ | CAP_NET)) == 0 {
                return Ok(SysEvalOutcome::Value(-1)); // -EPERM
            }
            let Some((_, handle)) = fd_table.get_slot(fd) else {
                return Ok(SysEvalOutcome::Value(-9)); // -EBADF
            };
            let Some(dst) = buf.get_mut(start..end) else {
                return Err(ExecError::RegionBoundsOutOfRange {
                    node_idx,
                    slot: dst_slot,
                    index: dst_off,
                    len: buf.len(),
                });
            };
            match handle {
                Tier0FdHandle::File(file_st) => {
                    if (program.capability_mask & CAP_FS_READ) == 0 {
                        return Ok(SysEvalOutcome::Value(-1)); // -EPERM
                    }
                    if !file_st.can_read {
                        return Ok(SysEvalOutcome::Value(-9)); // -EBADF
                    }
                    if file_st.is_dir {
                        return Ok(SysEvalOutcome::Value(-21)); // -EISDIR
                    }
                    match (&*file_st.file).read(dst) {
                        Ok(n) => Ok(SysEvalOutcome::Value(i64::try_from(n).unwrap_or(i64::MAX))),
                        Err(e) => Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e))),
                    }
                }
                Tier0FdHandle::Socket(sock_arc) => {
                    if (program.capability_mask & CAP_NET) == 0 {
                        return Ok(SysEvalOutcome::Value(-1)); // -EPERM
                    }
                    enum ReadTarget {
                        Tcp(Arc<TcpStream>),
                        Udp(Arc<UdpSocket>, Option<Arc<Mutex<()>>>, bool),
                        Err(i64),
                    }
                    let target = {
                        let mut sock = sock_arc
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        let _ = sock.advance_connect();
                        match &*sock {
                            Tier0Socket::TcpStream { stream, .. } => {
                                ReadTarget::Tcp(Arc::clone(stream))
                            }
                            Tier0Socket::TcpConnecting { .. } => ReadTarget::Err(-107), // -ENOTCONN
                            Tier0Socket::Udp {
                                socket,
                                probe_lock,
                                nonblocking,
                                shared_reuseport,
                                ..
                            } => ReadTarget::Udp(
                                Arc::clone(socket),
                                if *shared_reuseport {
                                    Some(Arc::clone(probe_lock))
                                } else {
                                    None
                                },
                                *shared_reuseport && !*nonblocking,
                            ),
                            Tier0Socket::Unbound {
                                is_dgram: true,
                                nonblocking: true,
                                ..
                            } => ReadTarget::Err(-11),
                            Tier0Socket::Unbound { .. } | Tier0Socket::TcpListener { .. } => {
                                ReadTarget::Err(-107)
                            }
                        }
                    };
                    match target {
                        ReadTarget::Tcp(stream) => match (&*stream).read(dst) {
                            Ok(n) => {
                                Ok(SysEvalOutcome::Value(i64::try_from(n).unwrap_or(i64::MAX)))
                            }
                            Err(e) => Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e))),
                        },
                        ReadTarget::Udp(socket, shared_lock, emulate_blocking) => loop {
                            let recv_res = if let Some(ref lk) = shared_lock {
                                let _guard =
                                    lk.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                                socket.recv(dst)
                            } else {
                                socket.recv(dst)
                            };
                            match recv_res {
                                Ok(n) => {
                                    break Ok(SysEvalOutcome::Value(
                                        i64::try_from(n).unwrap_or(i64::MAX),
                                    ));
                                }
                                Err(e) if emulate_blocking && e.kind() == ErrorKind::WouldBlock => {
                                    if shared.is_terminated() {
                                        break Ok(SysEvalOutcome::Terminated);
                                    }
                                    if fd_table.resolve_socket(fd).is_err() {
                                        break Ok(SysEvalOutcome::Value(-9));
                                    }
                                    std::thread::sleep(Duration::from_millis(1));
                                }
                                Err(e) => {
                                    break Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e)));
                                }
                            }
                        },
                        ReadTarget::Err(errno) => Ok(SysEvalOutcome::Value(errno)),
                    }
                }
                Tier0FdHandle::Epoll(_) => {
                    if (program.capability_mask & CAP_NET) == 0 {
                        return Ok(SysEvalOutcome::Value(-1)); // -EPERM
                    }
                    Ok(SysEvalOutcome::Value(-22)) // -EINVAL
                }
                Tier0FdHandle::Eventfd(ev) => {
                    if (program.capability_mask & CAP_NET) == 0 {
                        return Ok(SysEvalOutcome::Value(-1)); // -EPERM
                    }
                    if dst.len() < 8 {
                        return Ok(SysEvalOutcome::Value(-22)); // -EINVAL
                    }
                    match ev.read_u64(shared) {
                        Err(()) => Ok(SysEvalOutcome::Terminated),
                        Ok(Err(errno)) => Ok(SysEvalOutcome::Value(errno)),
                        Ok(Ok(val)) => {
                            if let Some(d8) = dst.get_mut(..8) {
                                d8.copy_from_slice(&val.to_le_bytes());
                            }
                            Ok(SysEvalOutcome::Value(8))
                        }
                    }
                }
            }
        }
        Opcode::SysWrite => {
            let (fd_node, src_slot) = frame.decode_in_a_u16_pair();
            let (src_off_node, len_node) = frame.decode_u16_pair();
            let fd = get_i64(fd_node)?;
            let src_off = get_i64(src_off_node)?;
            let len = get_i64(len_node)?;

            let region = regions
                .get(src_slot as usize)
                .and_then(Option::as_ref)
                .ok_or(ExecError::RegionAllocationFailed { slot: src_slot })?;
            let RegionStorage::U8(buf) = &region.storage else {
                return Err(ExecError::InvalidOperandState(node_idx));
            };
            let (start, end) =
                check_region_slice_bounds(node_idx, src_slot, src_off, len, buf.len())?;
            let src = buf
                .get(start..end)
                .ok_or(ExecError::RegionBoundsOutOfRange {
                    node_idx,
                    slot: src_slot,
                    index: src_off,
                    len: buf.len(),
                })?;

            if fd <= 0 {
                return Ok(SysEvalOutcome::Value(-9)); // -EBADF
            }
            if fd == 1 || fd == 2 {
                if (program.capability_mask & CAP_STDIO) == 0 {
                    return Ok(SysEvalOutcome::Value(-1)); // -EPERM
                }
                if fd == 1 {
                    let mut out_g = fd_table
                        .stdout
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    out_g.extend_from_slice(src);
                } else {
                    let mut err_g = fd_table
                        .stderr
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    err_g.extend_from_slice(src);
                }
                return Ok(SysEvalOutcome::Value(
                    i64::try_from(src.len()).unwrap_or(i64::MAX),
                ));
            }
            if (program.capability_mask & (CAP_FS_WRITE | CAP_NET)) == 0 {
                return Ok(SysEvalOutcome::Value(-1)); // -EPERM
            }
            let Some((_, handle)) = fd_table.get_slot(fd) else {
                return Ok(SysEvalOutcome::Value(-9)); // -EBADF
            };
            match handle {
                Tier0FdHandle::File(file_st) => {
                    if (program.capability_mask & CAP_FS_WRITE) == 0 {
                        return Ok(SysEvalOutcome::Value(-1)); // -EPERM
                    }
                    if !file_st.can_write {
                        return Ok(SysEvalOutcome::Value(-9)); // -EBADF
                    }
                    match (&*file_st.file).write(src) {
                        Ok(n) => Ok(SysEvalOutcome::Value(i64::try_from(n).unwrap_or(i64::MAX))),
                        Err(e) => Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e))),
                    }
                }
                Tier0FdHandle::Socket(sock_arc) => {
                    if (program.capability_mask & CAP_NET) == 0 {
                        return Ok(SysEvalOutcome::Value(-1)); // -EPERM
                    }
                    enum WriteTarget {
                        Tcp(Arc<TcpStream>),
                        Udp(Arc<UdpSocket>, Option<Arc<Mutex<()>>>, bool),
                        Err(i64),
                    }
                    let target = {
                        let mut sock = sock_arc
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        let _ = sock.advance_connect();
                        match &*sock {
                            Tier0Socket::TcpStream { stream, .. } => {
                                WriteTarget::Tcp(Arc::clone(stream))
                            }
                            Tier0Socket::TcpConnecting {
                                failed: Some(_), ..
                            } => WriteTarget::Err(-32), // -EPIPE
                            Tier0Socket::TcpConnecting { .. } => WriteTarget::Err(-11), // -EAGAIN
                            Tier0Socket::Udp {
                                socket,
                                probe_lock,
                                nonblocking,
                                shared_reuseport,
                                connected: true,
                                ..
                            } => WriteTarget::Udp(
                                Arc::clone(socket),
                                if *shared_reuseport {
                                    Some(Arc::clone(probe_lock))
                                } else {
                                    None
                                },
                                *shared_reuseport && !*nonblocking,
                            ),
                            Tier0Socket::Udp {
                                connected: false, ..
                            }
                            | Tier0Socket::Unbound { is_dgram: true, .. } => WriteTarget::Err(-89),
                            Tier0Socket::Unbound { .. } | Tier0Socket::TcpListener { .. } => {
                                WriteTarget::Err(-32)
                            }
                        }
                    };
                    match target {
                        WriteTarget::Tcp(stream) => match (&*stream).write(src) {
                            Ok(n) => {
                                Ok(SysEvalOutcome::Value(i64::try_from(n).unwrap_or(i64::MAX)))
                            }
                            Err(e) => Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e))),
                        },
                        WriteTarget::Udp(socket, shared_lock, emulate_blocking) => loop {
                            let send_res = if let Some(ref lk) = shared_lock {
                                let _guard =
                                    lk.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                                socket.send(src)
                            } else {
                                socket.send(src)
                            };
                            match send_res {
                                Ok(n) => {
                                    break Ok(SysEvalOutcome::Value(
                                        i64::try_from(n).unwrap_or(i64::MAX),
                                    ));
                                }
                                Err(e) if emulate_blocking && e.kind() == ErrorKind::WouldBlock => {
                                    if shared.is_terminated() {
                                        break Ok(SysEvalOutcome::Terminated);
                                    }
                                    if fd_table.resolve_socket(fd).is_err() {
                                        break Ok(SysEvalOutcome::Value(-9));
                                    }
                                    std::thread::sleep(Duration::from_millis(1));
                                }
                                Err(e) => {
                                    break Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e)));
                                }
                            }
                        },
                        WriteTarget::Err(errno) => Ok(SysEvalOutcome::Value(errno)),
                    }
                }
                Tier0FdHandle::Epoll(_) => {
                    if (program.capability_mask & CAP_NET) == 0 {
                        return Ok(SysEvalOutcome::Value(-1)); // -EPERM
                    }
                    Ok(SysEvalOutcome::Value(-22)) // -EINVAL
                }
                Tier0FdHandle::Eventfd(ev) => {
                    if (program.capability_mask & CAP_NET) == 0 {
                        return Ok(SysEvalOutcome::Value(-1)); // -EPERM
                    }
                    if src.len() != 8 {
                        return Ok(SysEvalOutcome::Value(-22)); // -EINVAL
                    }
                    let Ok(arr): Result<[u8; 8], _> = src.try_into() else {
                        return Ok(SysEvalOutcome::Value(-22));
                    };
                    let add_val = u64::from_le_bytes(arr);
                    match ev.write_u64(add_val, shared) {
                        Err(()) => Ok(SysEvalOutcome::Terminated),
                        Ok(Err(errno)) => Ok(SysEvalOutcome::Value(errno)),
                        Ok(Ok(())) => Ok(SysEvalOutcome::Value(8)),
                    }
                }
            }
        }
        Opcode::SysClose => {
            let fd = get_i64(frame.in_a)?;
            Ok(SysEvalOutcome::Value(fd_table.close_fd(fd)))
        }
        Opcode::SysStat => {
            let (fd_or_dirfd_node, path_slot_raw) = frame.decode_in_a_u16_pair();
            let (out_slot, out_off_node) = frame.decode_u16_pair();
            let fd_or_dirfd = get_i64(fd_or_dirfd_node)?;
            let out_off = get_i64(out_off_node)?;
            let is_fd_mode = path_slot_raw == u32::from(CALL_ARG_SENTINEL);
            let call_arg = pending_call_args.take();

            let (path_bytes_opt, flags) = if is_fd_mode {
                let fl = if let Some((_raw_a, raw_b)) = call_arg {
                    if raw_b == u32::from(CALL_ARG_SENTINEL) {
                        0
                    } else {
                        get_i64(raw_b)?
                    }
                } else {
                    0
                };
                (None, fl)
            } else {
                let Some((raw_a, raw_b)) = call_arg else {
                    return Err(ExecError::InvalidOperandState(node_idx));
                };
                let path_off = get_i64(raw_a & 0xFFFF)?;
                let path_len = get_i64(raw_a >> 16)?;
                let fl = get_i64(raw_b)?;
                let region = regions
                    .get(path_slot_raw as usize)
                    .and_then(Option::as_ref)
                    .ok_or(ExecError::RegionAllocationFailed {
                        slot: path_slot_raw,
                    })?;
                let RegionStorage::U8(buf) = &region.storage else {
                    return Err(ExecError::InvalidOperandState(node_idx));
                };
                let (start, end) = check_region_slice_bounds(
                    node_idx,
                    path_slot_raw,
                    path_off,
                    path_len,
                    buf.len(),
                )?;
                let pb = buf
                    .get(start..end)
                    .ok_or(ExecError::RegionBoundsOutOfRange {
                        node_idx,
                        slot: path_slot_raw,
                        index: path_off,
                        len: buf.len(),
                    })?
                    .to_vec();
                (Some(pb), fl)
            };

            // Validate output region bounds BEFORE any host syscall.
            let out_start = {
                let out_reg = regions
                    .get(out_slot as usize)
                    .and_then(Option::as_ref)
                    .ok_or(ExecError::RegionAllocationFailed { slot: out_slot })?;
                let RegionStorage::I64(out_vec) = &out_reg.storage else {
                    return Err(ExecError::InvalidOperandState(node_idx));
                };
                let (s, _e) =
                    check_region_slice_bounds(node_idx, out_slot, out_off, 8, out_vec.len())?;
                s
            };

            let meta_res = if let Some(path_bytes) = path_bytes_opt {
                if (flags & !ALLOWED_STAT_FLAGS) != 0 {
                    return Ok(SysEvalOutcome::Value(-22)); // -EINVAL
                }
                if let Err(errno) = validate_path_bytes(&path_bytes) {
                    return Ok(SysEvalOutcome::Value(errno));
                }
                let full_path = match fd_table.resolve_path(fd_or_dirfd, &path_bytes) {
                    Ok(p) => p,
                    Err(errno) => return Ok(SysEvalOutcome::Value(errno)),
                };
                if (flags & SYS_AT_SYMLINK_NOFOLLOW) != 0 {
                    std::fs::symlink_metadata(&full_path)
                } else {
                    std::fs::metadata(&full_path)
                }
            } else {
                if flags != 0 {
                    return Ok(SysEvalOutcome::Value(-22)); // -EINVAL
                }
                if fd_or_dirfd < 3 {
                    return Ok(SysEvalOutcome::Value(-9)); // -EBADF
                }
                let Some((_, handle)) = fd_table.get_slot(fd_or_dirfd) else {
                    return Ok(SysEvalOutcome::Value(-9)); // -EBADF
                };
                let Tier0FdHandle::File(file_st) = handle else {
                    return Ok(SysEvalOutcome::Value(-9)); // -EBADF
                };
                file_st.file.metadata()
            };

            let meta = match meta_res {
                Ok(m) => m,
                Err(e) => return Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e))),
            };
            let out_reg = regions
                .get_mut(out_slot as usize)
                .and_then(Option::as_mut)
                .ok_or(ExecError::RegionAllocationFailed { slot: out_slot })?;
            let RegionStorage::I64(out_vec) = &mut out_reg.storage else {
                return Err(ExecError::InvalidOperandState(node_idx));
            };
            if let Some(dst) = out_vec.get_mut(out_start..out_start + 8) {
                write_stat_fields(&meta, dst);
            }
            Ok(SysEvalOutcome::Value(0))
        }
        Opcode::SysClockGettime => {
            let clock_id = get_i64(frame.in_a)?;
            // Wasm targets have no clock source — both `SystemTime::now()`
            // and `Instant::now()` panic on `wasm32-unknown-unknown` — so
            // the emulated syscall reports -ENOSYS there instead of reading
            // a host clock.
            #[cfg(target_family = "wasm")]
            let ns = {
                let _ = clock_id;
                -38 // -ENOSYS
            };
            #[cfg(not(target_family = "wasm"))]
            let ns = {
                static MONOTONIC_EPOCH: OnceLock<Instant> = OnceLock::new();
                match clock_id {
                    SYS_CLOCK_REALTIME => match SystemTime::now().duration_since(UNIX_EPOCH) {
                        Ok(d) => i64::try_from(d.as_nanos()).unwrap_or(i64::MAX),
                        Err(_) => -22,
                    },
                    SYS_CLOCK_MONOTONIC => {
                        let origin = MONOTONIC_EPOCH.get_or_init(Instant::now);
                        i64::try_from(origin.elapsed().as_nanos()).unwrap_or(i64::MAX)
                    }
                    _ => -22, // -EINVAL
                }
            };
            Ok(SysEvalOutcome::Value(ns))
        }
        Opcode::SysExit => {
            let code = get_i64(frame.in_a)?;
            Ok(SysEvalOutcome::Exit(clamp_sys_exit_code(code)))
        }
        Opcode::SysSocket => {
            let (domain_node, type_node) = frame.decode_in_a_u16_pair();
            let domain = get_i64(domain_node)?;
            let sock_type = get_i64(type_node)?;
            let flags = get_i64(frame.in_b)?;

            if domain != SYS_AF_INET && domain != SYS_AF_INET6 {
                return Ok(SysEvalOutcome::Value(-97)); // -EAFNOSUPPORT
            }
            if (flags & !ALLOWED_SOCK_FLAGS) != 0 {
                return Ok(SysEvalOutcome::Value(-22)); // -EINVAL
            }
            let base_type = sock_type & !ALLOWED_SOCK_FLAGS;
            if base_type != SYS_SOCK_STREAM && base_type != SYS_SOCK_DGRAM {
                return Ok(SysEvalOutcome::Value(-22)); // -EINVAL
            }
            let effective_flags = (sock_type & ALLOWED_SOCK_FLAGS) | flags;
            let nonblocking = (effective_flags & SYS_SOCK_NONBLOCK) != 0;
            let Some(vfd) = fd_table.alloc_insert(Tier0FdHandle::Socket(Arc::new(Mutex::new(
                Tier0Socket::Unbound {
                    domain,
                    is_dgram: base_type == SYS_SOCK_DGRAM,
                    nonblocking,
                    reuseaddr: false,
                    reuseport: false,
                    nodelay: false,
                },
            )))) else {
                return Ok(SysEvalOutcome::Value(-24)); // -EMFILE
            };
            Ok(SysEvalOutcome::Value(vfd))
        }
        Opcode::SysSetsockopt => {
            let (fd_node, opt_kind_node) = frame.decode_in_a_u16_pair();
            let fd = get_i64(fd_node)?;
            let opt_kind = get_i64(opt_kind_node)?;
            let val = get_i64(frame.in_b)?;

            let sock_arc = match fd_table.resolve_socket(fd) {
                Ok(s) => s,
                Err(errno) => return Ok(SysEvalOutcome::Value(errno)),
            };
            let mut sock = sock_arc
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let enable = val != 0;
            match opt_kind {
                SYS_SOCKOPT_REUSEADDR => {
                    if let Tier0Socket::Unbound { reuseaddr, .. } = &mut *sock {
                        *reuseaddr = enable;
                    }
                    Ok(SysEvalOutcome::Value(0))
                }
                SYS_SOCKOPT_REUSEPORT => {
                    if let Tier0Socket::Unbound { reuseport, .. } = &mut *sock {
                        *reuseport = enable;
                    }
                    Ok(SysEvalOutcome::Value(0))
                }
                SYS_SOCKOPT_TCP_NODELAY => match &mut *sock {
                    Tier0Socket::Unbound { is_dgram: true, .. } | Tier0Socket::Udp { .. } => {
                        Ok(SysEvalOutcome::Value(-95)) // -EOPNOTSUPP
                    }
                    Tier0Socket::Unbound { nodelay, .. }
                    | Tier0Socket::TcpConnecting { nodelay, .. }
                    | Tier0Socket::TcpListener { nodelay, .. } => {
                        *nodelay = enable;
                        Ok(SysEvalOutcome::Value(0))
                    }
                    Tier0Socket::TcpStream { stream, .. } => match stream.set_nodelay(enable) {
                        Ok(()) => Ok(SysEvalOutcome::Value(0)),
                        Err(e) => Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e))),
                    },
                },
                _ => Ok(SysEvalOutcome::Value(-92)), // -ENOPROTOOPT
            }
        }
        Opcode::SysBind => {
            let (fd_node, addr_slot) = frame.decode_in_a_u16_pair();
            let (addr_off_node, addr_len_node) = frame.decode_u16_pair();
            let fd = get_i64(fd_node)?;
            let addr_off = get_i64(addr_off_node)?;
            let addr_len = get_i64(addr_len_node)?;

            let addr_bytes: Vec<u8> = {
                let region = regions
                    .get(addr_slot as usize)
                    .and_then(Option::as_ref)
                    .ok_or(ExecError::RegionAllocationFailed { slot: addr_slot })?;
                let RegionStorage::U8(buf) = &region.storage else {
                    return Err(ExecError::InvalidOperandState(node_idx));
                };
                let (start, end) =
                    check_region_slice_bounds(node_idx, addr_slot, addr_off, addr_len, buf.len())?;
                buf.get(start..end)
                    .ok_or(ExecError::RegionBoundsOutOfRange {
                        node_idx,
                        slot: addr_slot,
                        index: addr_off,
                        len: buf.len(),
                    })?
                    .to_vec()
            };

            let sock_arc = match fd_table.resolve_socket(fd) {
                Ok(s) => s,
                Err(errno) => return Ok(SysEvalOutcome::Value(errno)),
            };
            let mut sock = sock_arc
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let target_addr = match decode_sockaddr_for_domain(sock.domain(), &addr_bytes) {
                Ok(a) => a,
                Err(errno) => return Ok(SysEvalOutcome::Value(errno)),
            };
            let Tier0Socket::Unbound {
                domain,
                is_dgram,
                nonblocking,
                reuseport,
                nodelay,
                ..
            } = *sock
            else {
                return Ok(SysEvalOutcome::Value(-22)); // -EINVAL (already bound)
            };

            if is_dgram {
                let (udp_arc, probe_lock, local_addr) = if reuseport {
                    let mut map = fd_table
                        .reuseport_udp
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    let existing = if target_addr.port() != 0 {
                        map.get_mut(&(domain, target_addr)).and_then(|list| {
                            list.retain(|(w, _)| w.strong_count() > 0);
                            list.iter()
                                .find_map(|(w, lk)| w.upgrade().map(|s| (s, Arc::clone(lk))))
                        })
                    } else {
                        None
                    };
                    if let Some((existing_udp, lk)) = existing {
                        let la = match existing_udp.local_addr() {
                            Ok(a) => a,
                            Err(e) => return Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e))),
                        };
                        (existing_udp, lk, la)
                    } else {
                        let udp = match UdpSocket::bind(target_addr) {
                            Ok(u) => u,
                            Err(e) => return Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e))),
                        };
                        if let Err(e) = udp.set_nonblocking(true) {
                            return Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e)));
                        }
                        let la = match udp.local_addr() {
                            Ok(a) => a,
                            Err(e) => return Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e))),
                        };
                        let arc = Arc::new(udp);
                        let lk = Arc::new(Mutex::new(()));
                        map.entry((domain, la))
                            .or_default()
                            .push((Arc::downgrade(&arc), Arc::clone(&lk)));
                        (arc, lk, la)
                    }
                } else {
                    let udp = match UdpSocket::bind(target_addr) {
                        Ok(u) => u,
                        Err(e) => return Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e))),
                    };
                    if let Err(e) = udp.set_nonblocking(nonblocking) {
                        return Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e)));
                    }
                    let la = match udp.local_addr() {
                        Ok(a) => a,
                        Err(e) => return Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e))),
                    };
                    (Arc::new(udp), Arc::new(Mutex::new(())), la)
                };
                *sock = Tier0Socket::Udp {
                    socket: udp_arc,
                    probe_lock,
                    local_addr,
                    domain,
                    nonblocking,
                    shared_reuseport: reuseport,
                    connected: false,
                };
            } else {
                let (listener_arc, probe_lock, local_addr) = if reuseport {
                    let mut map = fd_table
                        .reuseport_tcp
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    let existing = if target_addr.port() != 0 {
                        map.get_mut(&(domain, target_addr)).and_then(|list| {
                            list.retain(|(w, _)| w.strong_count() > 0);
                            list.iter()
                                .find_map(|(w, lk)| w.upgrade().map(|l| (l, Arc::clone(lk))))
                        })
                    } else {
                        None
                    };
                    if let Some((existing_l, lk)) = existing {
                        let la = match existing_l.local_addr() {
                            Ok(a) => a,
                            Err(e) => return Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e))),
                        };
                        (existing_l, lk, la)
                    } else {
                        let listener = match TcpListener::bind(target_addr) {
                            Ok(l) => l,
                            Err(e) => return Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e))),
                        };
                        if let Err(e) = listener.set_nonblocking(true) {
                            return Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e)));
                        }
                        let la = match listener.local_addr() {
                            Ok(a) => a,
                            Err(e) => return Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e))),
                        };
                        let arc = Arc::new(listener);
                        let lk = Arc::new(Mutex::new(()));
                        map.entry((domain, la))
                            .or_default()
                            .push((Arc::downgrade(&arc), Arc::clone(&lk)));
                        (arc, lk, la)
                    }
                } else {
                    let listener = match TcpListener::bind(target_addr) {
                        Ok(l) => l,
                        Err(e) => return Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e))),
                    };
                    if let Err(e) = listener.set_nonblocking(nonblocking) {
                        return Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e)));
                    }
                    let la = match listener.local_addr() {
                        Ok(a) => a,
                        Err(e) => return Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e))),
                    };
                    (Arc::new(listener), Arc::new(Mutex::new(())), la)
                };
                *sock = Tier0Socket::TcpListener {
                    listener: listener_arc,
                    probe_lock,
                    local_addr,
                    domain,
                    nonblocking,
                    shared_reuseport: reuseport,
                    nodelay,
                    listening: false,
                    pending_accepted: VecDeque::new(),
                };
            }
            Ok(SysEvalOutcome::Value(0))
        }
        Opcode::SysListen => {
            let fd = get_i64(frame.in_a)?;
            let _backlog = get_i64(frame.in_b)?;
            let sock_arc = match fd_table.resolve_socket(fd) {
                Ok(s) => s,
                Err(errno) => return Ok(SysEvalOutcome::Value(errno)),
            };
            let mut sock = sock_arc
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match &mut *sock {
                Tier0Socket::TcpListener { listening, .. } => {
                    *listening = true;
                    Ok(SysEvalOutcome::Value(0))
                }
                Tier0Socket::Unbound {
                    domain,
                    is_dgram: false,
                    nonblocking,
                    nodelay,
                    ..
                } => {
                    let any_addr = if *domain == SYS_AF_INET6 {
                        SocketAddr::V6(SocketAddrV6::new(Ipv6Addr::UNSPECIFIED, 0, 0, 0))
                    } else {
                        SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, 0))
                    };
                    let listener = match TcpListener::bind(any_addr) {
                        Ok(l) => l,
                        Err(e) => return Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e))),
                    };
                    if let Err(e) = listener.set_nonblocking(*nonblocking) {
                        return Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e)));
                    }
                    let local_addr = match listener.local_addr() {
                        Ok(a) => a,
                        Err(e) => return Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e))),
                    };
                    *sock = Tier0Socket::TcpListener {
                        listener: Arc::new(listener),
                        probe_lock: Arc::new(Mutex::new(())),
                        local_addr,
                        domain: *domain,
                        nonblocking: *nonblocking,
                        shared_reuseport: false,
                        nodelay: *nodelay,
                        listening: true,
                        pending_accepted: VecDeque::new(),
                    };
                    Ok(SysEvalOutcome::Value(0))
                }
                Tier0Socket::Unbound { is_dgram: true, .. } | Tier0Socket::Udp { .. } => {
                    Ok(SysEvalOutcome::Value(-95)) // -EOPNOTSUPP
                }
                Tier0Socket::TcpStream { .. } | Tier0Socket::TcpConnecting { .. } => {
                    Ok(SysEvalOutcome::Value(-22)) // -EINVAL
                }
            }
        }
        Opcode::SysAccept => {
            let sentinel = u32::from(CALL_ARG_SENTINEL);
            let (fd_node, addr_slot_raw) = frame.decode_in_a_u16_pair();
            let (addr_off_node, flags_node) = frame.decode_u16_pair();
            let fd = get_i64(fd_node)?;
            let flags = get_i64(flags_node)?;

            let addr_dest = if addr_slot_raw == sentinel {
                None
            } else {
                let addr_off = get_i64(addr_off_node)?;
                let region = regions
                    .get(addr_slot_raw as usize)
                    .and_then(Option::as_ref)
                    .ok_or(ExecError::RegionAllocationFailed {
                        slot: addr_slot_raw,
                    })?;
                let RegionStorage::U8(buf) = &region.storage else {
                    return Err(ExecError::InvalidOperandState(node_idx));
                };
                let (start, _end) = check_region_slice_bounds(
                    node_idx,
                    addr_slot_raw,
                    addr_off,
                    i64::try_from(SYS_SOCKADDR_IN6_LEN).unwrap_or(28),
                    buf.len(),
                )?;
                Some((addr_slot_raw, start))
            };

            if (flags & !ALLOWED_SOCK_FLAGS) != 0 {
                return Ok(SysEvalOutcome::Value(-22)); // -EINVAL
            }
            let (accepted_stream, peer_addr, domain, inherited_nodelay) = {
                let sock_arc = match fd_table.resolve_socket(fd) {
                    Ok(s) => s,
                    Err(errno) => return Ok(SysEvalOutcome::Value(errno)),
                };
                enum AcceptAction {
                    Immediate(TcpStream, SocketAddr, i64, bool),
                    Blocking(Arc<TcpListener>, Option<Arc<Mutex<()>>>, i64, bool, bool),
                    Err(i64),
                }
                let action = {
                    let mut sock = sock_arc
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    match &mut *sock {
                        Tier0Socket::TcpListener {
                            listener,
                            probe_lock,
                            domain,
                            nonblocking,
                            shared_reuseport,
                            nodelay,
                            listening: true,
                            pending_accepted,
                            ..
                        } => {
                            if !fd_table.has_free_slot() {
                                AcceptAction::Err(-24) // -EMFILE
                            } else if let Some((st, pa)) = pending_accepted.pop_front() {
                                AcceptAction::Immediate(st, pa, *domain, *nodelay)
                            } else {
                                AcceptAction::Blocking(
                                    Arc::clone(listener),
                                    if *shared_reuseport {
                                        Some(Arc::clone(probe_lock))
                                    } else {
                                        None
                                    },
                                    *domain,
                                    *nodelay,
                                    *shared_reuseport && !*nonblocking,
                                )
                            }
                        }
                        Tier0Socket::Unbound { is_dgram: true, .. } | Tier0Socket::Udp { .. } => {
                            AcceptAction::Err(-95) // -EOPNOTSUPP
                        }
                        Tier0Socket::TcpListener {
                            listening: false, ..
                        }
                        | Tier0Socket::Unbound { .. }
                        | Tier0Socket::TcpConnecting { .. }
                        | Tier0Socket::TcpStream { .. } => AcceptAction::Err(-22), // -EINVAL
                    }
                };
                match action {
                    AcceptAction::Immediate(st, pa, dom, nd) => (st, pa, dom, nd),
                    AcceptAction::Blocking(listener, shared_lock, dom, nd, emulate_blocking) => {
                        loop {
                            let accept_res = if let Some(ref lk) = shared_lock {
                                let _guard =
                                    lk.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                                listener.accept()
                            } else {
                                listener.accept()
                            };
                            match accept_res {
                                Ok((st, pa)) => break (st, pa, dom, nd),
                                Err(e) if emulate_blocking && e.kind() == ErrorKind::WouldBlock => {
                                    if shared.is_terminated() {
                                        return Ok(SysEvalOutcome::Terminated);
                                    }
                                    if fd_table.resolve_socket(fd).is_err() {
                                        return Ok(SysEvalOutcome::Value(-9));
                                    }
                                    {
                                        let mut sock = sock_arc
                                            .lock()
                                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                                        if let Tier0Socket::TcpListener {
                                            pending_accepted, ..
                                        } = &mut *sock
                                        {
                                            if let Some((st, pa)) = pending_accepted.pop_front() {
                                                break (st, pa, dom, nd);
                                            }
                                        }
                                    }
                                    std::thread::sleep(Duration::from_millis(1));
                                }
                                Err(e) => {
                                    return Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e)));
                                }
                            }
                        }
                    }
                    AcceptAction::Err(errno) => return Ok(SysEvalOutcome::Value(errno)),
                }
            };

            let child_nonblocking = (flags & SYS_SOCK_NONBLOCK) != 0;
            if let Err(e) = accepted_stream.set_nonblocking(child_nonblocking) {
                return Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e)));
            }
            if inherited_nodelay {
                let _ = accepted_stream.set_nodelay(true);
            }
            if let Some((slot, start)) = addr_dest {
                let region = regions
                    .get_mut(slot as usize)
                    .and_then(Option::as_mut)
                    .ok_or(ExecError::RegionAllocationFailed { slot })?;
                let RegionStorage::U8(buf) = &mut region.storage else {
                    return Err(ExecError::InvalidOperandState(node_idx));
                };
                if let Some(dst) = buf.get_mut(start..start + SYS_SOCKADDR_IN6_LEN) {
                    let _ = encode_sockaddr(peer_addr, dst, true);
                }
            }
            let Some(vfd) = fd_table.alloc_insert(Tier0FdHandle::Socket(Arc::new(Mutex::new(
                Tier0Socket::TcpStream {
                    stream: Arc::new(accepted_stream),
                    domain,
                    nonblocking: child_nonblocking,
                    connect_unreported: false,
                },
            )))) else {
                return Ok(SysEvalOutcome::Value(-24)); // -EMFILE
            };
            Ok(SysEvalOutcome::Value(vfd))
        }
        Opcode::SysConnect => {
            let (fd_node, addr_slot) = frame.decode_in_a_u16_pair();
            let (addr_off_node, addr_len_node) = frame.decode_u16_pair();
            let fd = get_i64(fd_node)?;
            let addr_off = get_i64(addr_off_node)?;
            let addr_len = get_i64(addr_len_node)?;

            let addr_bytes: Vec<u8> = {
                let region = regions
                    .get(addr_slot as usize)
                    .and_then(Option::as_ref)
                    .ok_or(ExecError::RegionAllocationFailed { slot: addr_slot })?;
                let RegionStorage::U8(buf) = &region.storage else {
                    return Err(ExecError::InvalidOperandState(node_idx));
                };
                let (start, end) =
                    check_region_slice_bounds(node_idx, addr_slot, addr_off, addr_len, buf.len())?;
                buf.get(start..end)
                    .ok_or(ExecError::RegionBoundsOutOfRange {
                        node_idx,
                        slot: addr_slot,
                        index: addr_off,
                        len: buf.len(),
                    })?
                    .to_vec()
            };

            let sock_arc = match fd_table.resolve_socket(fd) {
                Ok(s) => s,
                Err(errno) => return Ok(SysEvalOutcome::Value(errno)),
            };
            // A previously started non-blocking connect reports its state on the next call
            // (Linux `__inet_stream_connect`): -EALREADY while pending, the saved -errno once
            // after a failure (the socket is then reusable), -EISCONN once established.
            {
                let mut sock = sock_arc
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                match sock.advance_connect() {
                    ConnectProgress::NotConnecting => {}
                    ConnectProgress::Pending => return Ok(SysEvalOutcome::Value(-114)), // -EALREADY
                    ConnectProgress::Established => {
                        if let Tier0Socket::TcpStream {
                            connect_unreported, ..
                        } = &mut *sock
                        {
                            *connect_unreported = false;
                        }
                        return Ok(SysEvalOutcome::Value(0));
                    }
                    ConnectProgress::Failed(errno) => {
                        if let Tier0Socket::TcpConnecting {
                            domain,
                            reuseaddr,
                            reuseport,
                            nodelay,
                            ..
                        } = &*sock
                        {
                            let restored = Tier0Socket::Unbound {
                                domain: *domain,
                                is_dgram: false,
                                nonblocking: true,
                                reuseaddr: *reuseaddr,
                                reuseport: *reuseport,
                                nodelay: *nodelay,
                            };
                            *sock = restored;
                        }
                        return Ok(SysEvalOutcome::Value(errno));
                    }
                }
            }
            let (domain, is_tcp_connect) = {
                let sock = sock_arc
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let is_tcp = matches!(
                    &*sock,
                    Tier0Socket::Unbound {
                        is_dgram: false,
                        ..
                    }
                );
                (sock.domain(), is_tcp)
            };
            let target_addr = match decode_sockaddr_for_domain(domain, &addr_bytes) {
                Ok(a) => a,
                Err(errno) => return Ok(SysEvalOutcome::Value(errno)),
            };
            if is_tcp_connect && fd_table.has_non_listening_tcp_bound_at(target_addr) {
                return Ok(SysEvalOutcome::Value(-111)); // -ECONNREFUSED
            }

            let mut sock = sock_arc
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match &mut *sock {
                Tier0Socket::Unbound {
                    domain,
                    is_dgram: false,
                    nonblocking,
                    reuseaddr,
                    reuseport,
                    nodelay,
                } => {
                    let dom = *domain;
                    let nb = *nonblocking;
                    let nd = *nodelay;
                    if nb {
                        // POSIX: connect(2) on `SOCK_NONBLOCK` returns -EINPROGRESS immediately;
                        // the handshake completes in a bounded background worker.
                        let rx = match spawn_tier0_connect(target_addr) {
                            Ok(rx) => rx,
                            Err(errno) => return Ok(SysEvalOutcome::Value(errno)),
                        };
                        *sock = Tier0Socket::TcpConnecting {
                            domain: dom,
                            reuseaddr: *reuseaddr,
                            reuseport: *reuseport,
                            nodelay: nd,
                            rx,
                            failed: None,
                        };
                        return Ok(SysEvalOutcome::Value(-115)); // -EINPROGRESS
                    }
                    drop(sock);
                    let stream = match TcpStream::connect(target_addr) {
                        Ok(s) => s,
                        Err(e) => return Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e))),
                    };
                    if let Err(e) = stream.set_nonblocking(nb) {
                        return Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e)));
                    }
                    if nd {
                        let _ = stream.set_nodelay(true);
                    }
                    let mut sock_re = sock_arc
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    *sock_re = Tier0Socket::TcpStream {
                        stream: Arc::new(stream),
                        domain: dom,
                        nonblocking: nb,
                        connect_unreported: false,
                    };
                    Ok(SysEvalOutcome::Value(0))
                }
                Tier0Socket::Unbound {
                    domain,
                    is_dgram: true,
                    nonblocking,
                    ..
                } => {
                    let any_addr = if *domain == SYS_AF_INET6 {
                        SocketAddr::V6(SocketAddrV6::new(Ipv6Addr::UNSPECIFIED, 0, 0, 0))
                    } else {
                        SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, 0))
                    };
                    let udp = match UdpSocket::bind(any_addr) {
                        Ok(u) => u,
                        Err(e) => return Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e))),
                    };
                    if let Err(e) = udp.connect(target_addr) {
                        return Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e)));
                    }
                    if let Err(e) = udp.set_nonblocking(*nonblocking) {
                        return Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e)));
                    }
                    let local_addr = match udp.local_addr() {
                        Ok(a) => a,
                        Err(e) => return Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e))),
                    };
                    *sock = Tier0Socket::Udp {
                        socket: Arc::new(udp),
                        probe_lock: Arc::new(Mutex::new(())),
                        local_addr,
                        domain: *domain,
                        nonblocking: *nonblocking,
                        shared_reuseport: false,
                        connected: true,
                    };
                    Ok(SysEvalOutcome::Value(0))
                }
                Tier0Socket::Udp {
                    socket,
                    probe_lock,
                    shared_reuseport,
                    connected,
                    ..
                } => {
                    let conn_res = if *shared_reuseport {
                        let _guard = probe_lock
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        socket.connect(target_addr)
                    } else {
                        socket.connect(target_addr)
                    };
                    match conn_res {
                        Ok(()) => {
                            *connected = true;
                            Ok(SysEvalOutcome::Value(0))
                        }
                        Err(e) => Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e))),
                    }
                }
                Tier0Socket::TcpStream {
                    connect_unreported, ..
                } => {
                    if std::mem::take(connect_unreported) {
                        Ok(SysEvalOutcome::Value(0))
                    } else {
                        Ok(SysEvalOutcome::Value(-106)) // -EISCONN
                    }
                }
                Tier0Socket::TcpListener { .. } | Tier0Socket::TcpConnecting { .. } => {
                    Ok(SysEvalOutcome::Value(-22)) // -EINVAL
                }
            }
        }
        Opcode::SysGetsockname => {
            let (fd_node, addr_slot) = frame.decode_in_a_u16_pair();
            let (addr_off_node, max_len_node) = frame.decode_u16_pair();
            let fd = get_i64(fd_node)?;
            let addr_off = get_i64(addr_off_node)?;
            let max_len = get_i64(max_len_node)?;

            let (start, end) = {
                let region = regions
                    .get(addr_slot as usize)
                    .and_then(Option::as_ref)
                    .ok_or(ExecError::RegionAllocationFailed { slot: addr_slot })?;
                let RegionStorage::U8(buf) = &region.storage else {
                    return Err(ExecError::InvalidOperandState(node_idx));
                };
                check_region_slice_bounds(node_idx, addr_slot, addr_off, max_len, buf.len())?
            };

            let (local_addr, expected_len) = {
                let sock_arc = match fd_table.resolve_socket(fd) {
                    Ok(s) => s,
                    Err(errno) => return Ok(SysEvalOutcome::Value(errno)),
                };
                let mut sock = sock_arc
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let _ = sock.advance_connect();
                let exp = sock.expected_addr_len();
                if end - start < exp {
                    return Ok(SysEvalOutcome::Value(-22)); // -EINVAL
                }
                let addr = match &*sock {
                    Tier0Socket::Unbound { domain, .. }
                    | Tier0Socket::TcpConnecting { domain, .. } => {
                        if *domain == SYS_AF_INET6 {
                            SocketAddr::V6(SocketAddrV6::new(Ipv6Addr::UNSPECIFIED, 0, 0, 0))
                        } else {
                            SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, 0))
                        }
                    }
                    Tier0Socket::TcpListener { local_addr, .. }
                    | Tier0Socket::Udp { local_addr, .. } => *local_addr,
                    Tier0Socket::TcpStream { stream, .. } => match stream.local_addr() {
                        Ok(a) => a,
                        Err(e) => return Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e))),
                    },
                };
                (addr, exp)
            };

            let region = regions
                .get_mut(addr_slot as usize)
                .and_then(Option::as_mut)
                .ok_or(ExecError::RegionAllocationFailed { slot: addr_slot })?;
            let RegionStorage::U8(buf) = &mut region.storage else {
                return Err(ExecError::InvalidOperandState(node_idx));
            };
            if let Some(dst) = buf.get_mut(start..start + expected_len) {
                let _ = encode_sockaddr(local_addr, dst, false);
            }
            Ok(SysEvalOutcome::Value(
                i64::try_from(expected_len).unwrap_or(16),
            ))
        }
        Opcode::SysSendTo => {
            let sentinel = u32::from(CALL_ARG_SENTINEL);
            let Some((raw_a, raw_b)) = pending_call_args.take() else {
                return Err(ExecError::InvalidOperandState(node_idx));
            };
            let addr_slot_raw = raw_a & 0xFFFF;
            let addr_off_node = raw_a >> 16;
            let addr_len_node = raw_b;

            let (fd_node, buf_slot) = frame.decode_in_a_u16_pair();
            let (buf_off_node, buf_len_node) = frame.decode_u16_pair();
            let fd = get_i64(fd_node)?;
            let buf_off = get_i64(buf_off_node)?;
            let buf_len = get_i64(buf_len_node)?;

            let payload: Vec<u8> = {
                let region = regions
                    .get(buf_slot as usize)
                    .and_then(Option::as_ref)
                    .ok_or(ExecError::RegionAllocationFailed { slot: buf_slot })?;
                let RegionStorage::U8(buf) = &region.storage else {
                    return Err(ExecError::InvalidOperandState(node_idx));
                };
                let (start, end) =
                    check_region_slice_bounds(node_idx, buf_slot, buf_off, buf_len, buf.len())?;
                buf.get(start..end)
                    .ok_or(ExecError::RegionBoundsOutOfRange {
                        node_idx,
                        slot: buf_slot,
                        index: buf_off,
                        len: buf.len(),
                    })?
                    .to_vec()
            };

            let addr_bytes_opt: Option<Vec<u8>> = if addr_slot_raw == sentinel {
                None
            } else {
                let addr_off = get_i64(addr_off_node)?;
                let addr_len = get_i64(addr_len_node)?;
                let region = regions
                    .get(addr_slot_raw as usize)
                    .and_then(Option::as_ref)
                    .ok_or(ExecError::RegionAllocationFailed {
                        slot: addr_slot_raw,
                    })?;
                let RegionStorage::U8(buf) = &region.storage else {
                    return Err(ExecError::InvalidOperandState(node_idx));
                };
                let (start, end) = check_region_slice_bounds(
                    node_idx,
                    addr_slot_raw,
                    addr_off,
                    addr_len,
                    buf.len(),
                )?;
                Some(
                    buf.get(start..end)
                        .ok_or(ExecError::RegionBoundsOutOfRange {
                            node_idx,
                            slot: addr_slot_raw,
                            index: addr_off,
                            len: buf.len(),
                        })?
                        .to_vec(),
                )
            };

            let sock_arc = match fd_table.resolve_socket(fd) {
                Ok(s) => s,
                Err(errno) => return Ok(SysEvalOutcome::Value(errno)),
            };
            enum SendAction {
                UdpTo(Arc<UdpSocket>, Option<Arc<Mutex<()>>>, SocketAddr, bool),
                UdpConn(Arc<UdpSocket>, Option<Arc<Mutex<()>>>, bool),
                Tcp(Arc<TcpStream>),
                Err(i64),
            }
            let action = {
                let mut sock = sock_arc
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let target_opt = if let Some(ref ab) = addr_bytes_opt {
                    match decode_sockaddr_for_domain(sock.domain(), ab) {
                        Ok(a) => Some(a),
                        Err(errno) => return Ok(SysEvalOutcome::Value(errno)),
                    }
                } else {
                    None
                };
                let _ = sock.advance_connect();

                match (&mut *sock, target_opt) {
                    (sock_ref @ Tier0Socket::Unbound { is_dgram: true, .. }, Some(target)) => {
                        let (domain, nonblocking) = match *sock_ref {
                            Tier0Socket::Unbound {
                                domain,
                                nonblocking,
                                ..
                            } => (domain, nonblocking),
                            _ => (SYS_AF_INET, false),
                        };
                        let any_addr = if domain == SYS_AF_INET6 {
                            SocketAddr::V6(SocketAddrV6::new(Ipv6Addr::UNSPECIFIED, 0, 0, 0))
                        } else {
                            SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, 0))
                        };
                        let udp = match UdpSocket::bind(any_addr) {
                            Ok(u) => u,
                            Err(e) => return Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e))),
                        };
                        if let Err(e) = udp.set_nonblocking(nonblocking) {
                            return Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e)));
                        }
                        let local_addr = match udp.local_addr() {
                            Ok(a) => a,
                            Err(e) => return Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e))),
                        };
                        let udp_arc = Arc::new(udp);
                        *sock_ref = Tier0Socket::Udp {
                            socket: Arc::clone(&udp_arc),
                            probe_lock: Arc::new(Mutex::new(())),
                            local_addr,
                            domain,
                            nonblocking,
                            shared_reuseport: false,
                            connected: false,
                        };
                        SendAction::UdpTo(udp_arc, None, target, false)
                    }
                    (
                        Tier0Socket::Udp {
                            socket,
                            probe_lock,
                            nonblocking,
                            shared_reuseport,
                            ..
                        },
                        Some(target),
                    ) => SendAction::UdpTo(
                        Arc::clone(socket),
                        if *shared_reuseport {
                            Some(Arc::clone(probe_lock))
                        } else {
                            None
                        },
                        target,
                        *shared_reuseport && !*nonblocking,
                    ),
                    (
                        Tier0Socket::Udp {
                            socket,
                            probe_lock,
                            nonblocking,
                            shared_reuseport,
                            connected: true,
                            ..
                        },
                        None,
                    ) => SendAction::UdpConn(
                        Arc::clone(socket),
                        if *shared_reuseport {
                            Some(Arc::clone(probe_lock))
                        } else {
                            None
                        },
                        *shared_reuseport && !*nonblocking,
                    ),
                    (
                        Tier0Socket::Udp {
                            connected: false, ..
                        }
                        | Tier0Socket::Unbound { is_dgram: true, .. },
                        None,
                    ) => SendAction::Err(-89), // -EDESTADDRREQ
                    (Tier0Socket::TcpStream { stream, .. }, _) => {
                        SendAction::Tcp(Arc::clone(stream))
                    }
                    (Tier0Socket::TcpConnecting { failed: None, .. }, _) => {
                        SendAction::Err(-11) // -EAGAIN
                    }
                    (Tier0Socket::TcpConnecting { .. }, _) => SendAction::Err(-32), // -EPIPE
                    (Tier0Socket::Unbound { .. } | Tier0Socket::TcpListener { .. }, _) => {
                        SendAction::Err(-107) // -ENOTCONN
                    }
                }
            };
            match action {
                SendAction::UdpTo(udp, shared_lock, target, emulate_blocking) => loop {
                    let send_res = if let Some(ref lk) = shared_lock {
                        let _guard = lk.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                        udp.send_to(&payload, target)
                    } else {
                        udp.send_to(&payload, target)
                    };
                    match send_res {
                        Ok(n) => {
                            break Ok(SysEvalOutcome::Value(i64::try_from(n).unwrap_or(i64::MAX)));
                        }
                        Err(e) if emulate_blocking && e.kind() == ErrorKind::WouldBlock => {
                            if shared.is_terminated() {
                                break Ok(SysEvalOutcome::Terminated);
                            }
                            if fd_table.resolve_socket(fd).is_err() {
                                break Ok(SysEvalOutcome::Value(-9));
                            }
                            std::thread::sleep(Duration::from_millis(1));
                        }
                        Err(e) => break Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e))),
                    }
                },
                SendAction::UdpConn(udp, shared_lock, emulate_blocking) => loop {
                    let send_res = if let Some(ref lk) = shared_lock {
                        let _guard = lk.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                        udp.send(&payload)
                    } else {
                        udp.send(&payload)
                    };
                    match send_res {
                        Ok(n) => {
                            break Ok(SysEvalOutcome::Value(i64::try_from(n).unwrap_or(i64::MAX)));
                        }
                        Err(e) if emulate_blocking && e.kind() == ErrorKind::WouldBlock => {
                            if shared.is_terminated() {
                                break Ok(SysEvalOutcome::Terminated);
                            }
                            if fd_table.resolve_socket(fd).is_err() {
                                break Ok(SysEvalOutcome::Value(-9));
                            }
                            std::thread::sleep(Duration::from_millis(1));
                        }
                        Err(e) => break Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e))),
                    }
                },
                SendAction::Tcp(stream) => match (&*stream).write(&payload) {
                    Ok(n) => Ok(SysEvalOutcome::Value(i64::try_from(n).unwrap_or(i64::MAX))),
                    Err(e) => Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e))),
                },
                SendAction::Err(errno) => Ok(SysEvalOutcome::Value(errno)),
            }
        }
        Opcode::SysRecvFrom => {
            let sentinel = u32::from(CALL_ARG_SENTINEL);
            let Some((raw_a, raw_b)) = pending_call_args.take() else {
                return Err(ExecError::InvalidOperandState(node_idx));
            };
            let addr_slot_raw = raw_a & 0xFFFF;
            let addr_off_node = raw_a >> 16;
            let addr_max_len_node = raw_b;

            let (fd_node, buf_slot) = frame.decode_in_a_u16_pair();
            let (buf_off_node, buf_len_node) = frame.decode_u16_pair();
            let fd = get_i64(fd_node)?;
            let buf_off = get_i64(buf_off_node)?;
            let buf_len = get_i64(buf_len_node)?;

            let (buf_start, buf_end) = {
                let region = regions
                    .get(buf_slot as usize)
                    .and_then(Option::as_ref)
                    .ok_or(ExecError::RegionAllocationFailed { slot: buf_slot })?;
                let RegionStorage::U8(buf) = &region.storage else {
                    return Err(ExecError::InvalidOperandState(node_idx));
                };
                check_region_slice_bounds(node_idx, buf_slot, buf_off, buf_len, buf.len())?
            };

            let addr_dest = if addr_slot_raw == sentinel {
                None
            } else {
                let addr_off = get_i64(addr_off_node)?;
                let addr_max_len = get_i64(addr_max_len_node)?;
                let region = regions
                    .get(addr_slot_raw as usize)
                    .and_then(Option::as_ref)
                    .ok_or(ExecError::RegionAllocationFailed {
                        slot: addr_slot_raw,
                    })?;
                let RegionStorage::U8(buf) = &region.storage else {
                    return Err(ExecError::InvalidOperandState(node_idx));
                };
                let (a_start, a_end) = check_region_slice_bounds(
                    node_idx,
                    addr_slot_raw,
                    addr_off,
                    addr_max_len,
                    buf.len(),
                )?;
                Some((addr_slot_raw, a_start, a_end - a_start))
            };

            let mut recv_buf = vec![0u8; buf_end - buf_start];
            let (n_read, peer_opt, expected_addr_len) = {
                let sock_arc = match fd_table.resolve_socket(fd) {
                    Ok(s) => s,
                    Err(errno) => return Ok(SysEvalOutcome::Value(errno)),
                };
                enum RecvAction {
                    Udp(Arc<UdpSocket>, Option<Arc<Mutex<()>>>, usize, bool),
                    Tcp(Arc<TcpStream>, usize),
                    Err(i64),
                }
                let action = {
                    let mut sock = sock_arc
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    let _ = sock.advance_connect();
                    let exp_len = sock.expected_addr_len();
                    if let Some((_, _, cap)) = addr_dest {
                        if cap < exp_len {
                            return Ok(SysEvalOutcome::Value(-22)); // -EINVAL
                        }
                    }
                    match &*sock {
                        Tier0Socket::Udp {
                            socket,
                            probe_lock,
                            nonblocking,
                            shared_reuseport,
                            ..
                        } => RecvAction::Udp(
                            Arc::clone(socket),
                            if *shared_reuseport {
                                Some(Arc::clone(probe_lock))
                            } else {
                                None
                            },
                            exp_len,
                            *shared_reuseport && !*nonblocking,
                        ),
                        Tier0Socket::TcpStream { stream, .. } => {
                            RecvAction::Tcp(Arc::clone(stream), exp_len)
                        }
                        Tier0Socket::Unbound {
                            is_dgram: true,
                            nonblocking: true,
                            ..
                        } => RecvAction::Err(-11),
                        Tier0Socket::Unbound { .. }
                        | Tier0Socket::TcpConnecting { .. }
                        | Tier0Socket::TcpListener { .. } => RecvAction::Err(-107),
                    }
                };
                match action {
                    RecvAction::Udp(socket, shared_lock, exp_len, emulate_blocking) => loop {
                        let recv_res = if let Some(ref lk) = shared_lock {
                            let _guard =
                                lk.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                            socket.recv_from(&mut recv_buf)
                        } else {
                            socket.recv_from(&mut recv_buf)
                        };
                        match recv_res {
                            Ok((n, peer)) => break (n, Some(peer), exp_len),
                            Err(e) if emulate_blocking && e.kind() == ErrorKind::WouldBlock => {
                                if shared.is_terminated() {
                                    return Ok(SysEvalOutcome::Terminated);
                                }
                                if fd_table.resolve_socket(fd).is_err() {
                                    return Ok(SysEvalOutcome::Value(-9));
                                }
                                std::thread::sleep(Duration::from_millis(1));
                            }
                            Err(e) => return Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e))),
                        }
                    },
                    RecvAction::Tcp(stream, exp_len) => match (&*stream).read(&mut recv_buf) {
                        Ok(n) => (n, stream.peer_addr().ok(), exp_len),
                        Err(e) => return Ok(SysEvalOutcome::Value(io_err_to_neg_errno(&e))),
                    },
                    RecvAction::Err(errno) => return Ok(SysEvalOutcome::Value(errno)),
                }
            };

            {
                let region = regions
                    .get_mut(buf_slot as usize)
                    .and_then(Option::as_mut)
                    .ok_or(ExecError::RegionAllocationFailed { slot: buf_slot })?;
                let RegionStorage::U8(buf) = &mut region.storage else {
                    return Err(ExecError::InvalidOperandState(node_idx));
                };
                if let (Some(dst), Some(src)) = (
                    buf.get_mut(buf_start..buf_start + n_read),
                    recv_buf.get(..n_read),
                ) {
                    dst.copy_from_slice(src);
                }
            }
            if let (Some((a_slot, a_start, _)), Some(peer)) = (addr_dest, peer_opt) {
                let region = regions
                    .get_mut(a_slot as usize)
                    .and_then(Option::as_mut)
                    .ok_or(ExecError::RegionAllocationFailed { slot: a_slot })?;
                let RegionStorage::U8(buf) = &mut region.storage else {
                    return Err(ExecError::InvalidOperandState(node_idx));
                };
                if let Some(dst) = buf.get_mut(a_start..a_start + expected_addr_len) {
                    let _ = encode_sockaddr(peer, dst, false);
                }
            }
            Ok(SysEvalOutcome::Value(
                i64::try_from(n_read).unwrap_or(i64::MAX),
            ))
        }
        Opcode::SysEpollCreate => {
            let flags = get_i64(frame.in_a)?;
            if (flags & !ALLOWED_EPOLL_CREATE_FLAGS) != 0 {
                return Ok(SysEvalOutcome::Value(-22)); // -EINVAL
            }
            let Some(vfd) = fd_table.alloc_insert(Tier0FdHandle::Epoll(Arc::new(Mutex::new(
                Tier0Epoll::default(),
            )))) else {
                return Ok(SysEvalOutcome::Value(-24)); // -EMFILE
            };
            Ok(SysEvalOutcome::Value(vfd))
        }
        Opcode::SysEpollCtl => {
            let Some((events_node, token_node)) = pending_call_args.take() else {
                return Err(ExecError::InvalidOperandState(node_idx));
            };
            let (epfd_node, op_node) = frame.decode_in_a_u16_pair();
            let epfd = get_i64(epfd_node)?;
            let op = get_i64(op_node)?;
            let fd = get_i64(frame.in_b)?;
            let events = get_i64(events_node)?;
            let token = get_i64(token_node)?;

            let ep_arc = match fd_table.resolve_epoll(epfd) {
                Ok(e) => e,
                Err(errno) => return Ok(SysEvalOutcome::Value(errno)),
            };

            // Validate target fd (Socket or Eventfd).
            if fd < 0 {
                return Ok(SysEvalOutcome::Value(-9)); // -EBADF
            }
            if fd <= 2 || fd == epfd {
                return Ok(SysEvalOutcome::Value(-22)); // -EINVAL
            }
            let Some((fd_id, target_handle)) = fd_table.get_slot(fd) else {
                return Ok(SysEvalOutcome::Value(-9)); // -EBADF
            };
            if !matches!(
                target_handle,
                Tier0FdHandle::Socket(_) | Tier0FdHandle::Eventfd(_)
            ) {
                return Ok(SysEvalOutcome::Value(-22)); // -EINVAL
            }

            if op != SYS_EPOLL_CTL_ADD && op != SYS_EPOLL_CTL_DEL && op != SYS_EPOLL_CTL_MOD {
                return Ok(SysEvalOutcome::Value(-22)); // -EINVAL
            }
            if op != SYS_EPOLL_CTL_DEL && (events & !ALLOWED_EPOLL_EVENTS) != 0 {
                return Ok(SysEvalOutcome::Value(-22)); // -EINVAL
            }

            #[expect(
                clippy::cast_sign_loss,
                clippy::cast_possible_truncation,
                reason = "events masked to ALLOWED_EPOLL_EVENTS (0x1D)"
            )]
            let events_u32 = events as u32;
            let ret = {
                let mut ep = ep_arc
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                match op {
                    SYS_EPOLL_CTL_ADD => {
                        if let std::collections::btree_map::Entry::Vacant(e) = ep.watches.entry(fd)
                        {
                            e.insert((events_u32, token, fd_id));
                            0
                        } else {
                            -17 // -EEXIST
                        }
                    }
                    SYS_EPOLL_CTL_DEL => {
                        if ep.watches.remove(&fd).is_some() {
                            0
                        } else {
                            -2 // -ENOENT
                        }
                    }
                    SYS_EPOLL_CTL_MOD => {
                        if let Some(slot) = ep.watches.get_mut(&fd) {
                            *slot = (events_u32, token, fd_id);
                            0
                        } else {
                            -2 // -ENOENT
                        }
                    }
                    _ => -22,
                }
            };
            if ret == 0 {
                // Wake any peer thread currently blocked in SysEpollWait so it re-reads live watches.
                let (lock, cv) = &*fd_table.epoll_wake;
                let mut seq = lock
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                *seq = seq.wrapping_add(1);
                cv.notify_all();
            }
            Ok(SysEvalOutcome::Value(ret))
        }
        Opcode::SysEpollWait => {
            let Some((max_events_node, timeout_ms_node)) = pending_call_args.take() else {
                return Err(ExecError::InvalidOperandState(node_idx));
            };
            let (epfd_node, out_slot) = frame.decode_in_a_u16_pair();
            let epfd = get_i64(epfd_node)?;
            let out_off = get_i64(frame.in_b)?;
            let max_events = get_i64(max_events_node)?;
            let timeout_ms = get_i64(timeout_ms_node)?;

            if !(1..=SYS_EPOLL_MAX_EVENTS).contains(&max_events) {
                return Ok(SysEvalOutcome::Value(-22)); // -EINVAL
            }
            let out_start = {
                let out_reg = regions
                    .get(out_slot as usize)
                    .and_then(Option::as_ref)
                    .ok_or(ExecError::RegionAllocationFailed { slot: out_slot })?;
                let RegionStorage::I64(out_vec) = &out_reg.storage else {
                    return Err(ExecError::InvalidOperandState(node_idx));
                };
                let (s, _e) = check_region_slice_bounds(
                    node_idx,
                    out_slot,
                    out_off,
                    max_events.saturating_mul(2),
                    out_vec.len(),
                )?;
                s
            };

            let ep_arc = match fd_table.resolve_epoll(epfd) {
                Ok(e) => e,
                Err(errno) => return Ok(SysEvalOutcome::Value(errno)),
            };

            let batch_cap = usize::try_from(max_events.min(64)).unwrap_or(64);
            let deadline = if timeout_ms > 0 {
                #[expect(clippy::cast_sign_loss, reason = "timeout_ms > 0 checked above")]
                let ms = timeout_ms as u64;
                monotonic_now().checked_add(Duration::from_millis(ms))
            } else {
                None
            };

            let mut ready: Vec<(i64, i64)> = Vec::new();
            let err_hup_mask = u32::try_from(SYS_EPOLLERR | SYS_EPOLLHUP).unwrap_or(24);
            let mut fast_polls: u32 = 0;
            loop {
                if shared.is_terminated() {
                    return Ok(SysEvalOutcome::Terminated);
                }
                let wake_seq = {
                    let (lock, _) = &*fd_table.epoll_wake;
                    *lock
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                };
                let watches: Vec<(i64, u32, i64, u64)> = {
                    let ep = ep_arc
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    ep.watches
                        .iter()
                        .map(|(&wfd, &(ev, tok, fid))| (wfd, ev, tok, fid))
                        .collect()
                };

                ready.clear();
                let mut has_socket_watch = false;
                for &(wfd, interested, token, watched_id) in &watches {
                    if ready.len() >= batch_cap {
                        break;
                    }
                    let Some((cur_id, handle)) = fd_table.get_slot(wfd) else {
                        continue;
                    };
                    if cur_id != watched_id {
                        continue;
                    }
                    let ev = match handle {
                        Tier0FdHandle::Socket(sock_arc) => {
                            has_socket_watch = true;
                            let mut sock = sock_arc
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            probe_tier0_socket_readiness(&mut sock, interested)
                        }
                        Tier0FdHandle::Eventfd(evfd) => evfd.probe_readiness(),
                        Tier0FdHandle::File(_) | Tier0FdHandle::Epoll(_) => 0,
                    };
                    let masked = ev & (interested | err_hup_mask);
                    if masked != 0 {
                        ready.push((i64::from(masked), token));
                    }
                }
                if !ready.is_empty() || timeout_ms == 0 {
                    break;
                }
                if let Some(dl) = deadline {
                    if monotonic_now() >= dl {
                        break;
                    }
                }
                let (lock, cv) = &*fd_table.epoll_wake;
                let g = lock
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if *g == wake_seq && !shared.is_terminated() {
                    if !has_socket_watch {
                        if let Some(dl) = deadline {
                            let rem = dl.saturating_duration_since(monotonic_now());
                            let _ = cv
                                .wait_timeout(g, rem)
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                        } else {
                            drop(
                                cv.wait(g)
                                    .unwrap_or_else(std::sync::PoisonError::into_inner),
                            );
                        }
                    } else if fast_polls < TIER0_EPOLL_FAST_POLLS {
                        fast_polls += 1;
                        drop(g);
                        std::thread::yield_now();
                    } else {
                        let slice = deadline.map_or(Duration::from_millis(1), |dl| {
                            dl.saturating_duration_since(monotonic_now())
                                .min(Duration::from_millis(1))
                        });
                        let _ = cv
                            .wait_timeout(g, slice)
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                    }
                }
            }

            let out_reg = regions
                .get_mut(out_slot as usize)
                .and_then(Option::as_mut)
                .ok_or(ExecError::RegionAllocationFailed { slot: out_slot })?;
            let RegionStorage::I64(out_vec) = &mut out_reg.storage else {
                return Err(ExecError::InvalidOperandState(node_idx));
            };
            for (i, &(ev, tok)) in ready.iter().enumerate() {
                if let Some(slot_ev) = out_vec.get_mut(out_start + i * 2) {
                    *slot_ev = ev;
                }
                if let Some(slot_tok) = out_vec.get_mut(out_start + i * 2 + 1) {
                    *slot_tok = tok;
                }
            }
            Ok(SysEvalOutcome::Value(
                i64::try_from(ready.len()).unwrap_or(i64::MAX),
            ))
        }
        _ => Err(ExecError::InvalidOperandState(node_idx)),
    }
}

/// **Tier 0 — Reference Interpreter with Full Process I/O Environment (`args`, `stdin`, `stdout`, `stderr`, `cwd`, `SysExit`)**.
///
/// Executes any verified `.rl` program including v0.7/v0.8 `Sys*` and `Task*` opcodes using 100% safe Rust `std`
/// with a deterministic virtual FD table (`fd 0 = stdin`, `fd 1 = stdout`, `fd 2 = stderr`,
/// `fd 3..1024 = lowest-free-slot files/sockets/epoll/eventfd`).
///
/// # Errors
/// Returns [`ExecError`] if static verification or execution fails (including fail-closed
/// [`ExecError::RegionBoundsOutOfRange`] on out-of-bounds region slices).
pub fn execute_tier0_with_io(
    program: &RulProgram,
    inputs: &[&[f64]],
    io_env: &Tier0IoEnv<'_>,
) -> Result<Tier0IoReport, ExecError> {
    let t_verify = monotonic_now();
    verify_program(program).map_err(ExecError::VerificationFailed)?;
    let verify_ns = u64::try_from(t_verify.elapsed().as_nanos()).unwrap_or(u64::MAX);

    execute_tier0_verified_with_io(program, inputs, io_env, verify_ns)
}

fn execute_tier0_verified_with_io(
    program: &RulProgram,
    inputs: &[&[f64]],
    io_env: &Tier0IoEnv<'_>,
    verify_ns: u64,
) -> Result<Tier0IoReport, ExecError> {
    let elements_processed = validate_inputs(program, inputs)?;
    let has_input_region = program.input_region_max_len().is_some();
    let input_region_bytes: &[u8] = if has_input_region { io_env.stdin } else { &[] };
    let fd_table = Arc::new(Tier0FdTable::new(io_env, has_input_region));

    let t_exec = monotonic_now();
    if program.uses_structured_control_or_locals() {
        let (values, intermediate_bytes, output_bytes, early_exit) =
            eval_structured_tier0_with_io(program, inputs, input_region_bytes, &fd_table)?;
        let exec_ns = u64::try_from(t_exec.elapsed().as_nanos()).unwrap_or(u64::MAX);
        if let Some(exit_code) = early_exit {
            return Ok(Tier0IoReport {
                report: None,
                stdout: fd_table.take_stdout(),
                stderr: fd_table.take_stderr(),
                exit_code,
            });
        }
        let out_eval = values
            .get(program.output_node as usize)
            .cloned()
            .ok_or(ExecError::InvalidOperandState(program.output_node))?;
        let output = out_eval.into_runtime_value(program.output_node)?;
        Ok(Tier0IoReport {
            report: Some(ExecutionReport {
                output,
                output_bytes,
                telemetry: build_telemetry(
                    verify_ns,
                    exec_ns,
                    elements_processed,
                    intermediate_bytes,
                ),
            }),
            stdout: fd_table.take_stdout(),
            stderr: fd_table.take_stderr(),
            exit_code: 0,
        })
    } else {
        let mut vals: Vec<EvalValue<'_>> = Vec::with_capacity(program.nodes.len());
        let mut inter_bytes = 0usize;
        let proof_window = default_proof_window(program);
        for (idx, frame) in program.nodes.iter().enumerate() {
            let node_idx = u32::try_from(idx).unwrap_or(u32::MAX);
            let val = eval_node_tier0(
                program,
                frame,
                node_idx,
                inputs,
                &vals,
                proof_window,
                &mut inter_bytes,
            )?;
            vals.push(val);
        }
        let exec_ns = u64::try_from(t_exec.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let out_eval = vals
            .get(program.output_node as usize)
            .cloned()
            .ok_or(ExecError::InvalidOperandState(program.output_node))?;
        let output = out_eval.into_runtime_value(program.output_node)?;
        Ok(Tier0IoReport {
            report: Some(ExecutionReport {
                output,
                output_bytes: None,
                telemetry: build_telemetry(verify_ns, exec_ns, elements_processed, inter_bytes),
            }),
            stdout: fd_table.take_stdout(),
            stderr: fd_table.take_stderr(),
            exit_code: 0,
        })
    }
}

/// **Tier 0 — Reference Interpreter with Caller-Supplied Byte Input Region**.
///
/// Pre-fills the declared `RegionRole::Input` region (if any) with `input_bytes` before node `#0`,
/// and returns any declared `RegionRole::Output` region's bytes in [`ExecutionReport::output_bytes`].
///
/// # Errors
/// Returns [`ExecError`] if verification or execution fails, including [`ExecError::RegionAllocationFailed`]
/// if `input_bytes.len()` exceeds the input region's declared `max_len`.
pub fn execute_tier0_interpreter_with_input(
    program: &RulProgram,
    inputs: &[&[f64]],
    input_bytes: &[u8],
) -> Result<ExecutionReport, ExecError> {
    let t_verify = monotonic_now();
    verify_program(program).map_err(ExecError::VerificationFailed)?;
    let verify_ns = u64::try_from(t_verify.elapsed().as_nanos()).unwrap_or(u64::MAX);

    execute_tier0_verified_with_input(program, inputs, input_bytes, verify_ns)
}

fn execute_tier0_verified_with_input(
    program: &RulProgram,
    inputs: &[&[f64]],
    input_bytes: &[u8],
    verify_ns: u64,
) -> Result<ExecutionReport, ExecError> {
    let elements_processed = validate_inputs(program, inputs)?;

    let t_exec = monotonic_now();
    let (values, intermediate_bytes, output_bytes) = if program.uses_structured_control_or_locals()
    {
        eval_structured_tier0(program, inputs, input_bytes)?
    } else {
        let mut vals: Vec<EvalValue<'_>> = Vec::with_capacity(program.nodes.len());
        let mut inter_bytes = 0usize;
        let proof_window = default_proof_window(program);
        for (idx, frame) in program.nodes.iter().enumerate() {
            let node_idx = u32::try_from(idx).unwrap_or(u32::MAX);
            let val = eval_node_tier0(
                program,
                frame,
                node_idx,
                inputs,
                &vals,
                proof_window,
                &mut inter_bytes,
            )?;
            vals.push(val);
        }
        (vals, inter_bytes, None)
    };

    let exec_ns = u64::try_from(t_exec.elapsed().as_nanos()).unwrap_or(u64::MAX);
    let out_eval = values
        .get(program.output_node as usize)
        .cloned()
        .ok_or(ExecError::InvalidOperandState(program.output_node))?;
    let output = out_eval.into_runtime_value(program.output_node)?;

    Ok(ExecutionReport {
        output,
        output_bytes,
        telemetry: build_telemetry(verify_ns, exec_ns, elements_processed, intermediate_bytes),
    })
}

#[derive(Debug, Clone)]
enum RegionStorage {
    U8(Vec<u8>),
    I64(Vec<i64>),
    F64(Vec<f64>),
    BoolMask(Vec<bool>),
}

impl RegionStorage {
    const fn empty(elem: ElemType) -> Self {
        match elem {
            ElemType::U8 => Self::U8(Vec::new()),
            ElemType::I64 => Self::I64(Vec::new()),
            ElemType::F64 => Self::F64(Vec::new()),
            ElemType::BoolMask => Self::BoolMask(Vec::new()),
        }
    }

    fn alloc_zeroed(elem: ElemType, len: usize, slot: u32) -> Result<Self, ExecError> {
        match elem {
            ElemType::U8 => {
                let mut v = Vec::new();
                v.try_reserve_exact(len)
                    .map_err(|_e| ExecError::RegionAllocationFailed { slot })?;
                v.resize(len, 0);
                Ok(Self::U8(v))
            }
            ElemType::I64 => {
                let mut v = Vec::new();
                v.try_reserve_exact(len)
                    .map_err(|_e| ExecError::RegionAllocationFailed { slot })?;
                v.resize(len, 0);
                Ok(Self::I64(v))
            }
            ElemType::F64 => {
                let mut v = Vec::new();
                v.try_reserve_exact(len)
                    .map_err(|_e| ExecError::RegionAllocationFailed { slot })?;
                v.resize(len, 0.0);
                Ok(Self::F64(v))
            }
            ElemType::BoolMask => {
                let mut v = Vec::new();
                v.try_reserve_exact(len)
                    .map_err(|_e| ExecError::RegionAllocationFailed { slot })?;
                v.resize(len, false);
                Ok(Self::BoolMask(v))
            }
        }
    }

    fn alloc_u8_from_slice(bytes: &[u8], slot: u32) -> Result<Self, ExecError> {
        let mut v = Vec::new();
        v.try_reserve_exact(bytes.len())
            .map_err(|_e| ExecError::RegionAllocationFailed { slot })?;
        v.extend_from_slice(bytes);
        Ok(Self::U8(v))
    }

    fn len(&self) -> usize {
        match self {
            Self::U8(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::F64(v) => v.len(),
            Self::BoolMask(v) => v.len(),
        }
    }

    fn reset_zeroed(&mut self, new_len: usize, slot: u32) -> Result<(), ExecError> {
        match self {
            Self::U8(v) => {
                if new_len > v.capacity() {
                    *v = Vec::new();
                    v.try_reserve_exact(new_len)
                        .map_err(|_e| ExecError::RegionAllocationFailed { slot })?;
                    v.resize(new_len, 0);
                } else {
                    v.clear();
                    v.resize(new_len, 0);
                }
            }
            Self::I64(v) => {
                if new_len > v.capacity() {
                    *v = Vec::new();
                    v.try_reserve_exact(new_len)
                        .map_err(|_e| ExecError::RegionAllocationFailed { slot })?;
                    v.resize(new_len, 0);
                } else {
                    v.clear();
                    v.resize(new_len, 0);
                }
            }
            Self::F64(v) => {
                if new_len > v.capacity() {
                    *v = Vec::new();
                    v.try_reserve_exact(new_len)
                        .map_err(|_e| ExecError::RegionAllocationFailed { slot })?;
                    v.resize(new_len, 0.0);
                } else {
                    v.clear();
                    v.resize(new_len, 0.0);
                }
            }
            Self::BoolMask(v) => {
                if new_len > v.capacity() {
                    *v = Vec::new();
                    v.try_reserve_exact(new_len)
                        .map_err(|_e| ExecError::RegionAllocationFailed { slot })?;
                    v.resize(new_len, false);
                } else {
                    v.clear();
                    v.resize(new_len, false);
                }
            }
        }
        Ok(())
    }

    fn grow_zeroed(&mut self, add_len: usize, slot: u32) -> Result<(), ExecError> {
        match self {
            Self::U8(v) => {
                v.try_reserve(add_len)
                    .map_err(|_e| ExecError::RegionAllocationFailed { slot })?;
                v.resize(v.len() + add_len, 0);
            }
            Self::I64(v) => {
                v.try_reserve(add_len)
                    .map_err(|_e| ExecError::RegionAllocationFailed { slot })?;
                v.resize(v.len() + add_len, 0);
            }
            Self::F64(v) => {
                v.try_reserve(add_len)
                    .map_err(|_e| ExecError::RegionAllocationFailed { slot })?;
                v.resize(v.len() + add_len, 0.0);
            }
            Self::BoolMask(v) => {
                v.try_reserve(add_len)
                    .map_err(|_e| ExecError::RegionAllocationFailed { slot })?;
                v.resize(v.len() + add_len, false);
            }
        }
        Ok(())
    }

    fn free_storage(&mut self) {
        match self {
            Self::U8(v) => {
                v.clear();
                v.shrink_to_fit();
            }
            Self::I64(v) => {
                v.clear();
                v.shrink_to_fit();
            }
            Self::F64(v) => {
                v.clear();
                v.shrink_to_fit();
            }
            Self::BoolMask(v) => {
                v.clear();
                v.shrink_to_fit();
            }
        }
    }
}

#[derive(Debug, Clone)]
struct Tier0Region {
    min_len: usize,
    max_len: usize,
    storage: RegionStorage,
    pinned: bool,
}

enum Tier0ChanMsg {
    Scalar(i64),
    Region(RegionStorage),
}

struct Tier0ChanInner {
    capacity: usize,
    kind: ChanKind,
    elem: ElemType,
    closed: bool,
    queue: VecDeque<Tier0ChanMsg>,
    wakeup_eventfd: Option<Arc<Tier0Eventfd>>,
}

struct Tier0Chan {
    inner: Mutex<Tier0ChanInner>,
    not_empty: Condvar,
    not_full: Condvar,
}

#[derive(Debug, Clone)]
enum Tier0Termination {
    Exit(i32),
    Trap(ExecError),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tier0TaskState {
    Free,
    Spawning,
    Running,
    Joining,
}

struct Tier0TaskSlotInner {
    state: Tier0TaskState,
    gen: u32,
    done: bool,
    ret_val: i64,
    join_handle: Option<JoinHandle<()>>,
}

struct Tier0TaskSlot {
    inner: Mutex<Tier0TaskSlotInner>,
    cv: Condvar,
}

impl Tier0TaskSlot {
    fn new() -> Self {
        Self {
            inner: Mutex::new(Tier0TaskSlotInner {
                state: Tier0TaskState::Free,
                gen: 1,
                done: false,
                ret_val: 0,
                join_handle: None,
            }),
            cv: Condvar::new(),
        }
    }
}

#[cfg(any(unix, windows))]
static TIER0_FFI_WORKER_SEQ: AtomicU64 = AtomicU64::new(0);

/// Out-of-process dynamically linked multi-threaded FFI bridge server owned by a single `Tier 0`
/// run.
///
/// Isolates foreign C state/crashes outside the zero-unsafe Rust host while spawning one persistent
/// OS worker thread (`pthread` over `AF_UNIX` on Unix; `CreateThread` over authenticated loopback
/// `127.0.0.1:0` TCP on Windows) inside the bridge process per connected `Tier 0` thread.
struct Tier0FfiBridge {
    child: Mutex<Child>,
    sock_dir: PathBuf,
    #[cfg(unix)]
    sock_path: PathBuf,
    #[cfg(windows)]
    tcp_port: u16,
    #[cfg(windows)]
    session_token: [u8; 8],
    exe_path: PathBuf,
    stderr_pipe: Mutex<Option<ChildStderr>>,
}

/// Per-thread dedicated stream connection bound 1-to-1 to a persistent OS thread inside
/// [`Tier0FfiBridge`].
struct Tier0FfiConn {
    #[cfg(unix)]
    stream: UnixStream,
    #[cfg(windows)]
    stream: TcpStream,
    #[cfg(not(any(unix, windows)))]
    stream: std::io::Cursor<Vec<u8>>,
    bridge: Arc<Tier0FfiBridge>,
}

type FfiWritebackBuffers = [Option<Vec<u8>>; 6];

impl Tier0FfiBridge {
    // The FFI bridge worker is a native helper process connected over a
    // Unix socket / TCP stream, so it cannot exist on targets with neither
    // (e.g. wasm32-unknown-unknown): report a clean error instead.
    #[cfg(not(any(unix, windows)))]
    fn spawn(_ffi_meta: &FfiMetadata) -> Result<Arc<Self>, ExecError> {
        Err(ExecError::FfiBridgeFailed(
            "Tier-0 FFI bridge is not available on this target".to_owned(),
        ))
    }

    #[cfg(not(any(unix, windows)))]
    fn connect(self: &Arc<Self>) -> Result<Tier0FfiConn, ExecError> {
        Err(ExecError::FfiBridgeFailed(
            "Tier-0 FFI bridge is not available on this target".to_owned(),
        ))
    }

    #[cfg(unix)]
    fn spawn(ffi_meta: &FfiMetadata) -> Result<Arc<Self>, ExecError> {
        let elf_bytes = compile_ffi_bridge_worker_elf64(ffi_meta)
            .map_err(|e| ExecError::FfiBridgeFailed(format!("worker ELF64 build failed: {e}")))?;
        let seq = TIER0_FFI_WORKER_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let ts_short = (ts & 0xFFFF_FFFF) as u32;
        let tmp_dir = std::env::temp_dir();
        let candidate_dir = tmp_dir.join(format!("rul_ffi_{pid}_{seq}_{ts_short:x}"));
        let candidate_sock = candidate_dir.join("s");
        let (sock_dir, sock_path) = if candidate_sock.as_os_str().as_bytes().len() <= 102 {
            (candidate_dir, candidate_sock)
        } else {
            let dir = PathBuf::from(format!("/tmp/rf_{pid}_{seq}_{ts_short:x}"));
            let sock = dir.join("s");
            (dir, sock)
        };
        let tmp_path = sock_dir.join("w.tmp");
        let exe_path = sock_dir.join("w.elf");
        fs::DirBuilder::new()
            .mode(0o700)
            .create(&sock_dir)
            .map_err(|e| {
                ExecError::FfiBridgeFailed(format!("create FFI bridge socket dir failed: {e}"))
            })?;
        fs::set_permissions(&sock_dir, fs::Permissions::from_mode(0o700)).map_err(|e| {
            let _ = fs::remove_dir(&sock_dir);
            ExecError::FfiBridgeFailed(format!("chmod 0700 FFI bridge socket dir failed: {e}"))
        })?;

        {
            let mut f = OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o700)
                .open(&tmp_path)
                .map_err(|e| {
                    let _ = fs::remove_dir(&sock_dir);
                    ExecError::FfiBridgeFailed(format!("create worker temp binary failed: {e}"))
                })?;
            f.write_all(&elf_bytes).map_err(|e| {
                let _ = fs::remove_file(&tmp_path);
                let _ = fs::remove_dir(&sock_dir);
                ExecError::FfiBridgeFailed(format!("write worker temp binary failed: {e}"))
            })?;
            f.flush().map_err(|e| {
                let _ = fs::remove_file(&tmp_path);
                let _ = fs::remove_dir(&sock_dir);
                ExecError::FfiBridgeFailed(format!("flush worker temp binary failed: {e}"))
            })?;
        }
        fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o700)).map_err(|e| {
            let _ = fs::remove_file(&tmp_path);
            let _ = fs::remove_dir(&sock_dir);
            ExecError::FfiBridgeFailed(format!("chmod 0700 worker temp binary failed: {e}"))
        })?;
        fs::rename(&tmp_path, &exe_path).map_err(|e| {
            let _ = fs::remove_file(&tmp_path);
            let _ = fs::remove_dir(&sock_dir);
            ExecError::FfiBridgeFailed(format!("rename worker temp binary failed: {e}"))
        })?;

        let mut attempt = 0u32;
        let mut child = loop {
            match Command::new(&exe_path)
                .arg(&sock_path)
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
            {
                Ok(c) => break c,
                Err(e) if e.raw_os_error() == Some(26) && attempt < 200 => {
                    attempt += 1;
                    std::thread::sleep(Duration::from_micros(250));
                }
                Err(e) => {
                    let _ = fs::remove_file(&exe_path);
                    let _ = fs::remove_file(&sock_path);
                    let _ = fs::remove_dir(&sock_dir);
                    return Err(ExecError::FfiBridgeFailed(format!(
                        "spawn FFI bridge worker failed: {e}"
                    )));
                }
            }
        };
        // On Linux, unlink immediately after successful execve so no temp binary can survive a host
        // crash. On macOS, keep `exe_path` until `Drop` so XNU lazy code-signing page-ins never
        // race an unlinked file.
        #[cfg(not(target_os = "macos"))]
        let _ = fs::remove_file(&exe_path);

        let stderr_pipe = Mutex::new(child.stderr.take());
        let Some(mut stdout) = child.stdout.take() else {
            let _ = child.kill();
            let _ = child.wait();
            let _ = fs::remove_file(&exe_path);
            let _ = fs::remove_file(&sock_path);
            let _ = fs::remove_dir(&sock_dir);
            return Err(ExecError::FfiBridgeFailed(
                "FFI bridge worker missing stdout pipe".to_owned(),
            ));
        };

        // Wait for the bridge server's single `'R'` ready byte indicating `bind()` + `listen()` succeeded.
        let mut ready = [0u8; 1];
        if let Err(e) = stdout.read_exact(&mut ready) {
            let _ = child.kill();
            let _ = child.wait();
            let stderr_note = Self::drain_stderr(&stderr_pipe);
            let _ = fs::remove_file(&exe_path);
            let _ = fs::remove_file(&sock_path);
            let _ = fs::remove_dir(&sock_dir);
            return Err(ExecError::FfiBridgeFailed(format!(
                "FFI bridge worker failed before AF_UNIX listen ready: {e}{stderr_note}"
            )));
        }
        if ready[0] != b'R' {
            let _ = child.kill();
            let _ = child.wait();
            let stderr_note = Self::drain_stderr(&stderr_pipe);
            let _ = fs::remove_file(&exe_path);
            let _ = fs::remove_file(&sock_path);
            let _ = fs::remove_dir(&sock_dir);
            return Err(ExecError::FfiBridgeFailed(format!(
                "FFI bridge worker sent unexpected ready byte {:#x}{stderr_note}",
                ready[0]
            )));
        }
        drop(stdout);

        Ok(Arc::new(Self {
            child: Mutex::new(child),
            sock_dir,
            sock_path,
            exe_path,
            stderr_pipe,
        }))
    }

    #[cfg(windows)]
    fn spawn(ffi_meta: &FfiMetadata) -> Result<Arc<Self>, ExecError> {
        let pe_bytes = compile_ffi_bridge_worker_elf64(ffi_meta)
            .map_err(|e| ExecError::FfiBridgeFailed(format!("worker PE32+ build failed: {e}")))?;
        let seq = TIER0_FFI_WORKER_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let ts_short = (ts & 0xFFFF_FFFF) as u32;
        let sock_dir = std::env::temp_dir().join(format!("rul_ffi_{pid}_{seq}_{ts_short:x}"));
        let tmp_path = sock_dir.join("w.tmp");
        let exe_path = sock_dir.join("w.exe");
        fs::create_dir(&sock_dir).map_err(|e| {
            ExecError::FfiBridgeFailed(format!("create FFI bridge temp dir failed: {e}"))
        })?;
        {
            let mut f = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp_path)
                .map_err(|e| {
                    let _ = fs::remove_dir(&sock_dir);
                    ExecError::FfiBridgeFailed(format!("create worker temp binary failed: {e}"))
                })?;
            f.write_all(&pe_bytes).map_err(|e| {
                let _ = fs::remove_file(&tmp_path);
                let _ = fs::remove_dir(&sock_dir);
                ExecError::FfiBridgeFailed(format!("write worker temp binary failed: {e}"))
            })?;
            f.flush().map_err(|e| {
                let _ = fs::remove_file(&tmp_path);
                let _ = fs::remove_dir(&sock_dir);
                ExecError::FfiBridgeFailed(format!("flush worker temp binary failed: {e}"))
            })?;
        }
        fs::rename(&tmp_path, &exe_path).map_err(|e| {
            let _ = fs::remove_file(&tmp_path);
            let _ = fs::remove_dir(&sock_dir);
            ExecError::FfiBridgeFailed(format!("rename worker temp binary failed: {e}"))
        })?;

        // Derive an 8-byte per-session token via SplitMix64 mixing of time, PID, and sequence.
        let mut z = (ts as u64)
            ^ (u64::from(pid).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            ^ (seq.wrapping_add(1).wrapping_mul(0xBF58_476D_1CE4_E5B9));
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let session_token = z.to_be_bytes();
        let token_hex = format!("{z:016x}");

        let mut child = Command::new(&exe_path)
            .arg(&token_hex)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| {
                let _ = fs::remove_file(&exe_path);
                let _ = fs::remove_dir(&sock_dir);
                ExecError::FfiBridgeFailed(format!("spawn FFI bridge worker failed: {e}"))
            })?;

        let stderr_pipe = Mutex::new(child.stderr.take());
        let Some(mut stdout) = child.stdout.take() else {
            let _ = child.kill();
            let _ = child.wait();
            let _ = fs::remove_file(&exe_path);
            let _ = fs::remove_dir(&sock_dir);
            return Err(ExecError::FfiBridgeFailed(
                "FFI bridge worker missing stdout pipe".to_owned(),
            ));
        };

        // Read 3-byte ready banner `[b'R', port_be_hi, port_be_lo]`.
        let mut ready = [0u8; 3];
        if let Err(e) = stdout.read_exact(&mut ready) {
            let _ = child.kill();
            let _ = child.wait();
            let stderr_note = Self::drain_stderr(&stderr_pipe);
            let _ = fs::remove_file(&exe_path);
            let _ = fs::remove_dir(&sock_dir);
            return Err(ExecError::FfiBridgeFailed(format!(
                "FFI bridge worker failed before loopback TCP listen ready: {e}{stderr_note}"
            )));
        }
        if ready[0] != b'R' {
            let _ = child.kill();
            let _ = child.wait();
            let stderr_note = Self::drain_stderr(&stderr_pipe);
            let _ = fs::remove_file(&exe_path);
            let _ = fs::remove_dir(&sock_dir);
            return Err(ExecError::FfiBridgeFailed(format!(
                "FFI bridge worker sent unexpected ready byte {:#x}{stderr_note}",
                ready[0]
            )));
        }
        let tcp_port = u16::from_be_bytes([ready[1], ready[2]]);
        drop(stdout);

        Ok(Arc::new(Self {
            child: Mutex::new(child),
            sock_dir,
            tcp_port,
            session_token,
            exe_path,
            stderr_pipe,
        }))
    }

    #[cfg(unix)]
    fn connect(self: &Arc<Self>) -> Result<Tier0FfiConn, ExecError> {
        let stream = UnixStream::connect(&self.sock_path).map_err(|e| {
            let stderr_note = self.collect_stderr_note();
            ExecError::FfiBridgeFailed(format!(
                "connect to FFI bridge AF_UNIX socket failed: {e}{stderr_note}"
            ))
        })?;
        Ok(Tier0FfiConn {
            stream,
            bridge: Arc::clone(self),
        })
    }

    #[cfg(windows)]
    fn connect(self: &Arc<Self>) -> Result<Tier0FfiConn, ExecError> {
        let mut stream = TcpStream::connect((Ipv4Addr::LOCALHOST, self.tcp_port)).map_err(|e| {
            let stderr_note = self.collect_stderr_note();
            ExecError::FfiBridgeFailed(format!(
                "connect to FFI bridge loopback TCP port {} failed: {e}{stderr_note}",
                self.tcp_port
            ))
        })?;
        let _ = stream.set_nodelay(true);
        stream.write_all(&self.session_token).map_err(|e| {
            let stderr_note = self.collect_stderr_note();
            ExecError::FfiBridgeFailed(format!(
                "write FFI bridge session token failed: {e}{stderr_note}"
            ))
        })?;
        Ok(Tier0FfiConn {
            stream,
            bridge: Arc::clone(self),
        })
    }

    fn drain_stderr(stderr_pipe: &Mutex<Option<ChildStderr>>) -> String {
        let mut msg = String::new();
        let taken = stderr_pipe
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some(mut err_pipe) = taken {
            let mut s = String::new();
            let _ = err_pipe.read_to_string(&mut s);
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                msg.push_str(" (worker stderr: ");
                msg.push_str(trimmed);
                msg.push(')');
            }
        }
        msg
    }

    fn collect_stderr_note(&self) -> String {
        let exited = {
            let mut child = self
                .child
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            matches!(child.try_wait(), Ok(Some(_)))
        };
        if exited {
            Self::drain_stderr(&self.stderr_pipe)
        } else {
            String::new()
        }
    }
}

impl Tier0FfiConn {
    fn invoke(
        &mut self,
        ffi_id: u16,
        arg_kinds: &[u8; 6],
        arg_vals: &[u64; 6],
        payloads: &FfiWritebackBuffers,
    ) -> Result<(u64, FfiWritebackBuffers), ExecError> {
        let mut hdr = [0u8; 64];
        if let Some(dst) = hdr.get_mut(0..2) {
            dst.copy_from_slice(&ffi_id.to_le_bytes());
        }
        if let Some(dst) = hdr.get_mut(2..8) {
            dst.copy_from_slice(arg_kinds);
        }
        for (i, &val) in arg_vals.iter().enumerate() {
            let off = 8 + i * 8;
            if let Some(dst) = hdr.get_mut(off..off + 8) {
                dst.copy_from_slice(&val.to_le_bytes());
            }
        }
        self.stream.write_all(&hdr).map_err(|e| {
            let stderr_note = self.bridge.collect_stderr_note();
            ExecError::FfiBridgeFailed(format!("write FFI request header failed: {e}{stderr_note}"))
        })?;
        for (i, &kind) in arg_kinds.iter().enumerate() {
            if kind == 2 || kind == 3 {
                if let Some(Some(bytes)) = payloads.get(i) {
                    self.stream.write_all(bytes).map_err(|e| {
                        let stderr_note = self.bridge.collect_stderr_note();
                        ExecError::FfiBridgeFailed(format!(
                            "write FFI request payload arg#{i} failed: {e}{stderr_note}"
                        ))
                    })?;
                }
            }
        }
        self.stream.flush().map_err(|e| {
            let stderr_note = self.bridge.collect_stderr_note();
            ExecError::FfiBridgeFailed(format!("flush FFI request socket failed: {e}{stderr_note}"))
        })?;

        let mut ret_buf = [0u8; 8];
        if let Err(e) = self.stream.read_exact(&mut ret_buf) {
            let stderr_note = self.bridge.collect_stderr_note();
            return Err(ExecError::FfiBridgeFailed(format!(
                "read FFI response return value failed: {e}{stderr_note}"
            )));
        }
        let raw_ret = u64::from_le_bytes(ret_buf);

        let mut updated: [Option<Vec<u8>>; 6] = [None, None, None, None, None, None];
        for (i, &kind) in arg_kinds.iter().enumerate() {
            if kind == 3 {
                let byte_len =
                    usize::try_from(arg_vals.get(i).copied().unwrap_or(0)).map_err(|_e| {
                        ExecError::FfiBridgeFailed("PtrMut response length overflow".to_owned())
                    })?;
                let mut buf = vec![0u8; byte_len];
                if let Err(e) = self.stream.read_exact(&mut buf) {
                    let stderr_note = self.bridge.collect_stderr_note();
                    return Err(ExecError::FfiBridgeFailed(format!(
                        "read FFI PtrMut writeback arg#{i} failed: {e}{stderr_note}"
                    )));
                }
                if let Some(slot) = updated.get_mut(i) {
                    *slot = Some(buf);
                }
            }
        }
        Ok((raw_ret, updated))
    }
}

impl Drop for Tier0FfiBridge {
    fn drop(&mut self) {
        // Send a clean process-wide shutdown header (`ffi_id = 0xFFFF`).
        #[cfg(unix)]
        if let Ok(mut ctrl) = UnixStream::connect(&self.sock_path) {
            let mut shutdown_hdr = [0u8; 64];
            shutdown_hdr[0] = 0xFF;
            shutdown_hdr[1] = 0xFF;
            let _ = ctrl.write_all(&shutdown_hdr);
            let _ = ctrl.flush();
        }
        #[cfg(windows)]
        if let Ok(mut ctrl) = TcpStream::connect((Ipv4Addr::LOCALHOST, self.tcp_port)) {
            let _ = ctrl.write_all(&self.session_token);
            let mut shutdown_hdr = [0u8; 64];
            shutdown_hdr[0] = 0xFF;
            shutdown_hdr[1] = 0xFF;
            let _ = ctrl.write_all(&shutdown_hdr);
            let _ = ctrl.flush();
        }
        let child = self
            .child
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut exited = false;
        for _ in 0..40 {
            match child.try_wait() {
                Ok(Some(_)) => {
                    exited = true;
                    break;
                }
                Ok(None) => std::thread::sleep(Duration::from_micros(250)),
                Err(_) => break,
            }
        }
        if !exited {
            let _ = child.kill();
            let _ = child.wait();
        }
        #[cfg(unix)]
        let _ = fs::remove_file(&self.sock_path);
        let _ = fs::remove_file(&self.exe_path);
        let _ = fs::remove_dir(&self.sock_dir);
    }
}

/// Validates `FfiBuf` slice bounds `(off, len)` against `region_len` without integer overflow.
///
/// Returns:
/// - `Ok(None)` for the explicit C `NULL` sentinel (`off == -1 && len == 0`) on `PtrRo`/`PtrMut`;
/// - `Ok(Some((off_u, len_u)))` when `0 <= off`, `0 <= len`, `off + len <= region_len`, and
///   (`mode != PtrNul || len_u > 0`);
/// - `Err(bad_index)` otherwise.
pub(crate) fn validate_ffi_buf_slice_bounds(
    mode: FfiBufMode,
    off: i64,
    len: i64,
    region_len: usize,
) -> Result<Option<(usize, usize)>, i64> {
    if mode != FfiBufMode::PtrNul && off == -1 && len == 0 {
        return Ok(None);
    }
    if off < 0 {
        return Err(off);
    }
    if len < 0 {
        return Err(len);
    }
    let off_u = usize::try_from(off).map_err(|_e| off)?;
    let len_u = usize::try_from(len).map_err(|_e| len)?;
    let end_u = off_u.checked_add(len_u).ok_or(off)?;
    if end_u > region_len {
        return Err(off);
    }
    if mode == FfiBufMode::PtrNul && len_u == 0 {
        return Err(0);
    }
    Ok(Some((off_u, len_u)))
}

fn eval_ffi_buf_tier0(
    frame: &NodeFrame,
    node_idx: u32,
    values: &[EvalValue<'_>],
    regions: &[Option<Tier0Region>],
) -> Result<EvalValue<'static>, ExecError> {
    let (slot_raw, mode_raw) = frame.decode_in_a_u16_pair();
    let (off_node, len_node) = frame.decode_u16_pair();
    let mode = u16::try_from(mode_raw)
        .ok()
        .and_then(FfiBufMode::from_u16)
        .ok_or(ExecError::InvalidOperandState(node_idx))?;
    let slot = slot_raw as usize;
    let region = regions
        .get(slot)
        .and_then(Option::as_ref)
        .ok_or(ExecError::RegionAllocationFailed { slot: slot_raw })?;
    let EvalValue::ScalarI64(off) = values
        .get(off_node as usize)
        .ok_or(ExecError::InvalidOperandState(node_idx))?
    else {
        return Err(ExecError::InvalidOperandState(node_idx));
    };
    let EvalValue::ScalarI64(len) = values
        .get(len_node as usize)
        .ok_or(ExecError::InvalidOperandState(node_idx))?
    else {
        return Err(ExecError::InvalidOperandState(node_idx));
    };
    let region_len = region.storage.len();
    let oob = |index: i64| ExecError::RegionBoundsOutOfRange {
        node_idx,
        slot: slot_raw,
        index,
        len: region_len,
    };

    let Some((off_u, len_u)) =
        validate_ffi_buf_slice_bounds(mode, *off, *len, region_len).map_err(oob)?
    else {
        return Ok(EvalValue::FfiBuf(Tier0FfiBuf {
            slot,
            mode,
            slice: None,
        }));
    };
    let end_u = off_u.checked_add(len_u).ok_or_else(|| oob(*off))?;

    if mode == FfiBufMode::PtrNul {
        let RegionStorage::U8(bytes) = &region.storage else {
            return Err(ExecError::InvalidOperandState(node_idx));
        };
        let slice = bytes.get(off_u..end_u).ok_or_else(|| oob(*off))?;
        if slice.last() != Some(&0) {
            return Err(oob(off.saturating_add(len.saturating_sub(1))));
        }
        let prefix = slice
            .get(..len_u.saturating_sub(1))
            .ok_or_else(|| oob(*off))?;
        if let Some(pos) = prefix.iter().position(|&b| b == 0) {
            return Err(oob(off.saturating_add(i64::try_from(pos).unwrap_or(0))));
        }
    }

    Ok(EvalValue::FfiBuf(Tier0FfiBuf {
        slot,
        mode,
        slice: Some((off_u, len_u)),
    }))
}

#[expect(
    clippy::too_many_lines,
    reason = "marshals all 0..=6 typed FFI arguments and PtrMut writebacks across out-of-process Tier 0 bridge"
)]
fn eval_ffi_call_tier0(
    frame: &NodeFrame,
    node_idx: u32,
    values: &[EvalValue<'_>],
    regions: &mut [Option<Tier0Region>],
    pending_call_args: &mut Option<(u32, u32)>,
    shared_runtime: &Arc<Tier0SharedRuntime>,
    ffi_conn: &mut Option<Tier0FfiConn>,
) -> Result<EvalValue<'static>, ExecError> {
    let (ffi_id_raw, arg0_raw) = frame.decode_in_a_u16_pair();
    let (arg1_raw, arg2_raw) = frame.decode_u16_pair();
    let ffi_id =
        u16::try_from(ffi_id_raw).map_err(|_e| ExecError::InvalidOperandState(node_idx))?;
    let imp = shared_runtime
        .ffi_meta
        .imports
        .get(ffi_id_raw as usize)
        .ok_or(ExecError::InvalidOperandState(node_idx))?;

    let sentinel = u32::from(CALL_ARG_SENTINEL);
    let mut arg_nodes: [Option<usize>; 6] = [None; 6];
    if arg0_raw != sentinel {
        arg_nodes[0] = Some(arg0_raw as usize);
    }
    if arg1_raw != sentinel {
        arg_nodes[1] = Some(arg1_raw as usize);
    }
    if arg2_raw != sentinel {
        arg_nodes[2] = Some(arg2_raw as usize);
    }
    if let Some((raw_a, raw_b)) = pending_call_args.take() {
        let arg3_raw = raw_a & 0xFFFF;
        let arg4_raw = raw_a >> 16;
        let arg5_raw = raw_b & 0xFFFF;
        if arg3_raw != sentinel {
            arg_nodes[3] = Some(arg3_raw as usize);
        }
        if arg4_raw != sentinel {
            arg_nodes[4] = Some(arg4_raw as usize);
        }
        if arg5_raw != sentinel {
            arg_nodes[5] = Some(arg5_raw as usize);
        }
    }

    let mut arg_kinds = [0u8; 6];
    let mut arg_vals = [0u64; 6];
    let mut payloads: [Option<Vec<u8>>; 6] = [None, None, None, None, None, None];
    let mut mut_targets: [Option<(usize, usize, usize)>; 6] = [None; 6];

    let arity = usize::from(imp.arity);
    for i in 0..arity {
        let param = imp
            .params
            .get(i)
            .copied()
            .ok_or(ExecError::InvalidOperandState(node_idx))?;
        let arg_node = arg_nodes
            .get(i)
            .copied()
            .flatten()
            .ok_or(ExecError::InvalidOperandState(node_idx))?;
        let val = values
            .get(arg_node)
            .ok_or(ExecError::InvalidOperandState(node_idx))?;
        match param {
            FfiParamKind::I64 => {
                let EvalValue::ScalarI64(v) = *val else {
                    return Err(ExecError::InvalidOperandState(node_idx));
                };
                if let Some(k) = arg_kinds.get_mut(i) {
                    *k = 0;
                }
                if let Some(dst) = arg_vals.get_mut(i) {
                    #[expect(
                        clippy::cast_sign_loss,
                        reason = "exact two's-complement 64-bit ABI bit pattern"
                    )]
                    {
                        *dst = v as u64;
                    }
                }
            }
            FfiParamKind::F64 => {
                let EvalValue::Scalar(v) = *val else {
                    return Err(ExecError::InvalidOperandState(node_idx));
                };
                if let Some(k) = arg_kinds.get_mut(i) {
                    *k = 0;
                }
                if let Some(dst) = arg_vals.get_mut(i) {
                    *dst = v.to_bits();
                }
            }
            FfiParamKind::PtrRo | FfiParamKind::PtrNul | FfiParamKind::PtrMut => {
                let EvalValue::FfiBuf(buf_desc) = *val else {
                    return Err(ExecError::InvalidOperandState(node_idx));
                };
                let Some((off, len)) = buf_desc.slice else {
                    // Explicit C NULL pointer (`off == -1 && len == 0`).
                    if let Some(k) = arg_kinds.get_mut(i) {
                        *k = 0;
                    }
                    if let Some(dst) = arg_vals.get_mut(i) {
                        *dst = 0;
                    }
                    continue;
                };
                if len == 0 {
                    // Valid non-NULL empty slice.
                    if let Some(k) = arg_kinds.get_mut(i) {
                        *k = 1;
                    }
                    if let Some(dst) = arg_vals.get_mut(i) {
                        *dst = 0;
                    }
                    continue;
                }
                let reg = regions.get(buf_desc.slot).and_then(Option::as_ref).ok_or(
                    ExecError::RegionAllocationFailed {
                        slot: u32::try_from(buf_desc.slot).unwrap_or(u32::MAX),
                    },
                )?;
                let end = off
                    .checked_add(len)
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                let raw_bytes: Vec<u8> = match &reg.storage {
                    RegionStorage::U8(bytes) => bytes
                        .get(off..end)
                        .ok_or(ExecError::InvalidOperandState(node_idx))?
                        .to_vec(),
                    RegionStorage::I64(elems) => {
                        let slice = elems
                            .get(off..end)
                            .ok_or(ExecError::InvalidOperandState(node_idx))?;
                        let mut out = Vec::with_capacity(len.saturating_mul(8));
                        for &e in slice {
                            out.extend_from_slice(&e.to_le_bytes());
                        }
                        out
                    }
                    RegionStorage::F64(_) | RegionStorage::BoolMask(_) => {
                        return Err(ExecError::InvalidOperandState(node_idx));
                    }
                };
                let kind = if buf_desc.mode == FfiBufMode::PtrMut {
                    if let Some(mt) = mut_targets.get_mut(i) {
                        *mt = Some((buf_desc.slot, off, len));
                    }
                    3u8
                } else {
                    2u8
                };
                let byte_len = u64::try_from(raw_bytes.len())
                    .map_err(|_e| ExecError::InvalidOperandState(node_idx))?;
                if let Some(k) = arg_kinds.get_mut(i) {
                    *k = kind;
                }
                if let Some(dst) = arg_vals.get_mut(i) {
                    *dst = byte_len;
                }
                if let Some(p) = payloads.get_mut(i) {
                    *p = Some(raw_bytes);
                }
            }
        }
    }

    if ffi_conn.is_none() {
        let bridge = shared_runtime.get_or_spawn_ffi_bridge()?;
        *ffi_conn = Some(bridge.connect()?);
    }
    let conn = ffi_conn.as_mut().ok_or_else(|| {
        ExecError::FfiBridgeFailed("missing per-thread FFI connection".to_owned())
    })?;
    let (raw_ret, updated) = conn.invoke(ffi_id, &arg_kinds, &arg_vals, &payloads)?;

    for i in 0..arity {
        let (Some((slot, off, len)), Some(bytes)) = (
            mut_targets.get(i).copied().flatten(),
            updated.get(i).and_then(Option::as_ref),
        ) else {
            continue;
        };
        let reg = regions.get_mut(slot).and_then(Option::as_mut).ok_or(
            ExecError::RegionAllocationFailed {
                slot: u32::try_from(slot).unwrap_or(u32::MAX),
            },
        )?;
        let end = off
            .checked_add(len)
            .ok_or(ExecError::InvalidOperandState(node_idx))?;
        match &mut reg.storage {
            RegionStorage::U8(dst_bytes) => {
                let slice = dst_bytes
                    .get_mut(off..end)
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                if slice.len() != bytes.len() {
                    return Err(ExecError::FfiBridgeFailed(
                        "PtrMut U8 writeback length mismatch".to_owned(),
                    ));
                }
                slice.copy_from_slice(bytes);
            }
            RegionStorage::I64(dst_elems) => {
                let slice = dst_elems
                    .get_mut(off..end)
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                if slice.len().saturating_mul(8) != bytes.len() {
                    return Err(ExecError::FfiBridgeFailed(
                        "PtrMut I64 writeback length mismatch".to_owned(),
                    ));
                }
                for (dst, chunk) in slice.iter_mut().zip(bytes.as_chunks::<8>().0.iter()) {
                    *dst = i64::from_le_bytes(*chunk);
                }
            }
            RegionStorage::F64(_) | RegionStorage::BoolMask(_) => {
                return Err(ExecError::InvalidOperandState(node_idx));
            }
        }
    }

    match imp.ret {
        FfiRetKind::Void => Ok(EvalValue::ScalarI64(0)),
        FfiRetKind::I64 =>
        {
            #[expect(
                clippy::cast_possible_wrap,
                reason = "exact two's-complement 64-bit ABI return bit pattern"
            )]
            Ok(EvalValue::ScalarI64(raw_ret as i64))
        }
        FfiRetKind::F64 => Ok(EvalValue::Scalar(f64::from_bits(raw_ret))),
    }
}

/// Process-shared Tier 0 concurrency runtime backing bounded MPMC channels (`0..64`),
/// thread-per-core worker tasks (`1..=64`), shared Virtual FD table, out-of-process FFI bridge,
/// and cross-thread `SysExit`/trap termination without deadlocks.
pub(crate) struct Tier0SharedRuntime {
    channels: [Option<Tier0Chan>; MAX_CHAN_SLOTS],
    tasks: [Tier0TaskSlot; MAX_LIVE_TASKS],
    fd_table: Arc<Tier0FdTable>,
    ffi_meta: FfiMetadata,
    ffi_bridge: Mutex<Option<Arc<Tier0FfiBridge>>>,
    terminated: AtomicBool,
    termination: Mutex<Option<Tier0Termination>>,
}

impl Tier0SharedRuntime {
    pub(crate) fn from_program(program: &RulProgram, fd_table: Arc<Tier0FdTable>) -> Self {
        let mut channels: [Option<Tier0Chan>; MAX_CHAN_SLOTS] = std::array::from_fn(|_| None);
        for proof in &program.proofs {
            if let Some(info) = proof.decode_chan_decl() {
                if let Some(slot) = channels.get_mut(usize::from(info.slot)) {
                    let cap = info.capacity as usize;
                    *slot = Some(Tier0Chan {
                        inner: Mutex::new(Tier0ChanInner {
                            capacity: cap,
                            kind: info.kind,
                            elem: info.elem,
                            closed: false,
                            queue: VecDeque::with_capacity(cap.min(256)),
                            wakeup_eventfd: None,
                        }),
                        not_empty: Condvar::new(),
                        not_full: Condvar::new(),
                    });
                }
            }
        }
        let ffi_meta = program.decode_ffi_meta().unwrap_or_default();
        Self {
            channels,
            tasks: std::array::from_fn(|_| Tier0TaskSlot::new()),
            fd_table,
            ffi_meta,
            ffi_bridge: Mutex::new(None),
            terminated: AtomicBool::new(false),
            termination: Mutex::new(None),
        }
    }

    fn is_terminated(&self) -> bool {
        self.terminated.load(Ordering::Acquire)
    }

    fn wake_all_for_termination(&self) {
        self.terminated.store(true, Ordering::SeqCst);
        for ch in self.channels.iter().flatten() {
            let _g = ch
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            ch.not_empty.notify_all();
            ch.not_full.notify_all();
        }
        for ts in &self.tasks {
            let _g = ts
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            ts.cv.notify_all();
        }
        self.fd_table.notify_all_for_termination();
    }

    fn signal_termination(&self, term: Tier0Termination) {
        {
            let mut g = self
                .termination
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if g.is_none() {
                *g = Some(term);
            }
        }
        self.wake_all_for_termination();
    }

    fn get_or_spawn_ffi_bridge(&self) -> Result<Arc<Tier0FfiBridge>, ExecError> {
        let mut guard = self
            .ffi_bridge
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(ref existing) = *guard {
            return Ok(Arc::clone(existing));
        }
        let spawned = Tier0FfiBridge::spawn(&self.ffi_meta)?;
        *guard = Some(Arc::clone(&spawned));
        Ok(spawned)
    }

    fn join_all_workers(&self) {
        self.wake_all_for_termination();
        loop {
            let mut joined_any = false;
            for ts in &self.tasks {
                let handle_opt = {
                    let mut g = ts
                        .inner
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    g.join_handle.take()
                };
                if let Some(jh) = handle_opt {
                    let _ = jh.join();
                    joined_any = true;
                }
            }
            if !joined_any {
                break;
            }
            self.wake_all_for_termination();
        }
    }

    fn get_termination(&self) -> Option<Tier0Termination> {
        self.termination
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    fn spawn_task(
        self: &Arc<Self>,
        compiled: &Arc<Tier0CompiledFuncs>,
        target_func_id: usize,
        entry_args: [i64; 4],
        entry_arity: usize,
    ) -> i64 {
        for (slot_idx, ts) in self.tasks.iter().enumerate() {
            let mut g = ts
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if g.state != Tier0TaskState::Free {
                continue;
            }
            // Hold the per-slot mutex across `Builder::spawn` in `Spawning` so `join_task` can
            // never observe `Running` before the OS thread and `join_handle` are initialized.
            g.state = Tier0TaskState::Spawning;
            g.done = false;
            g.ret_val = 0;
            g.join_handle = None;
            let handle = (i64::from(g.gen) << 16) | i64::try_from(slot_idx + 1).unwrap_or(1);

            let compiled_bg = Arc::clone(compiled);
            let shared_bg = Arc::clone(self);
            let spawn_res = std::thread::Builder::new()
                .name(format!("rul-worker-{slot_idx}"))
                .spawn(move || {
                    let mut worker_regions = init_tier0_worker_regions(&compiled_bg.program);
                    let res = run_tier0_func_thread(
                        &compiled_bg,
                        &shared_bg,
                        target_func_id,
                        entry_args,
                        entry_arity,
                        &mut worker_regions,
                        handle,
                    );
                    // Explicitly drop worker-local Owned regions before signaling task completion.
                    drop(worker_regions);
                    let ret_val = match res {
                        Ok(Tier0ThreadOutcome::Returned(val, _)) => match val {
                            EvalValue::ScalarI64(n) => n,
                            _ => 0,
                        },
                        Ok(Tier0ThreadOutcome::EarlyExit(code)) => {
                            shared_bg.signal_termination(Tier0Termination::Exit(code));
                            0
                        }
                        Ok(Tier0ThreadOutcome::Terminated) => 0,
                        Err(e) => {
                            shared_bg.signal_termination(Tier0Termination::Trap(e));
                            0
                        }
                    };
                    if let Some(ts) = shared_bg.tasks.get(slot_idx) {
                        let mut g = ts
                            .inner
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        g.ret_val = ret_val;
                        g.done = true;
                        ts.cv.notify_all();
                    }
                });

            return match spawn_res {
                Ok(jh) => {
                    g.join_handle = Some(jh);
                    g.state = Tier0TaskState::Running;
                    handle
                }
                Err(_) => {
                    g.state = Tier0TaskState::Free;
                    g.done = false;
                    -11 // -EAGAIN
                }
            };
        }
        -11 // -EAGAIN (all 64 slots live)
    }

    fn join_task(&self, handle: i64, current_task_self: i64) -> ChanEvalOutcome {
        if handle <= 0 || (handle >> 48) != 0 {
            return ChanEvalOutcome::Value(-22); // -EINVAL
        }
        let slot_num = handle & 0xFFFF;
        #[expect(clippy::cast_sign_loss, reason = "handle > 0 checked above")]
        let expected_gen_u64 = (handle as u64) >> 16;
        if !(1..=64).contains(&slot_num)
            || expected_gen_u64 == 0
            || expected_gen_u64 > u64::from(u32::MAX)
        {
            return ChanEvalOutcome::Value(-22); // -EINVAL
        }
        if handle == current_task_self {
            return ChanEvalOutcome::Value(-35); // -EDEADLK
        }
        #[expect(clippy::cast_possible_truncation, reason = "checked <= u32::MAX")]
        let expected_gen = expected_gen_u64 as u32;
        let Ok(slot_idx) = usize::try_from(slot_num - 1) else {
            return ChanEvalOutcome::Value(-22);
        };
        let Some(ts) = self.tasks.get(slot_idx) else {
            return ChanEvalOutcome::Value(-22);
        };

        let (ret_val, join_handle) = {
            let mut g = ts
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if g.state != Tier0TaskState::Running || g.gen != expected_gen {
                return ChanEvalOutcome::Value(-3); // -ESRCH
            }
            g.state = Tier0TaskState::Joining;
            while !g.done && !self.is_terminated() {
                g = ts
                    .cv
                    .wait(g)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            if self.is_terminated() && !g.done {
                return ChanEvalOutcome::Terminated;
            }
            (g.ret_val, g.join_handle.take())
        };

        if let Some(jh) = join_handle {
            let _ = jh.join();
        }
        if self.is_terminated() {
            return ChanEvalOutcome::Terminated;
        }
        {
            let mut g = ts
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            g.gen = if g.gen == u32::MAX { 1 } else { g.gen + 1 };
            g.done = false;
            g.ret_val = 0;
            g.state = Tier0TaskState::Free;
        }
        ChanEvalOutcome::Value(ret_val)
    }
}

enum ChanEvalOutcome {
    Value(i64),
    Terminated,
}

fn eval_chan_op_tier0<'a>(
    frame: &NodeFrame,
    node_idx: u32,
    values: &[EvalValue<'a>],
    regions: &mut [Option<Tier0Region>; MAX_REGION_SLOTS],
    shared: &Tier0SharedRuntime,
    last_chan_val: &mut i64,
) -> Result<ChanEvalOutcome, ExecError> {
    match frame.opcode {
        Opcode::ChanRecvVal => Ok(ChanEvalOutcome::Value(*last_chan_val)),
        Opcode::ChanBindEventfd => {
            let chan = shared
                .channels
                .get(frame.in_a as usize)
                .and_then(Option::as_ref)
                .ok_or(ExecError::InvalidOperandState(node_idx))?;
            let evfd = match values.get(frame.in_b as usize) {
                Some(EvalValue::ScalarI64(v)) => *v,
                _ => return Err(ExecError::InvalidOperandState(node_idx)),
            };
            if evfd == -1 {
                let mut guard = chan
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                guard.wakeup_eventfd = None;
                return Ok(ChanEvalOutcome::Value(0));
            }
            let ev_arc = match shared.fd_table.resolve_eventfd(evfd) {
                Ok(ev) => ev,
                Err(errno) => return Ok(ChanEvalOutcome::Value(errno)),
            };
            let mut guard = chan
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.wakeup_eventfd = Some(ev_arc);
            Ok(ChanEvalOutcome::Value(0))
        }
        Opcode::ChanClose => {
            let chan = shared
                .channels
                .get(frame.in_a as usize)
                .and_then(Option::as_ref)
                .ok_or(ExecError::InvalidOperandState(node_idx))?;
            let wake_ev = {
                let mut guard = chan
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                guard.closed = true;
                chan.not_empty.notify_all();
                chan.not_full.notify_all();
                guard.wakeup_eventfd.clone()
            };
            if let Some(ev) = wake_ev {
                ev.signal_one();
            }
            Ok(ChanEvalOutcome::Value(0))
        }
        Opcode::ChanSend | Opcode::ChanTrySend => {
            let is_blocking = frame.opcode == Opcode::ChanSend;
            let chan = shared
                .channels
                .get(frame.in_a as usize)
                .and_then(Option::as_ref)
                .ok_or(ExecError::InvalidOperandState(node_idx))?;
            let mut guard = chan
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard.kind == ChanKind::Region {
                let src_reg = regions
                    .get(frame.in_b as usize)
                    .and_then(Option::as_ref)
                    .ok_or(ExecError::RegionAllocationFailed { slot: frame.in_b })?;
                if src_reg.pinned {
                    return Err(ExecError::RegionAllocationFailed { slot: frame.in_b });
                }
            }
            if is_blocking {
                while !guard.closed
                    && guard.queue.len() >= guard.capacity
                    && !shared.is_terminated()
                {
                    guard = chan
                        .not_full
                        .wait(guard)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                }
                if shared.is_terminated() {
                    return Ok(ChanEvalOutcome::Terminated);
                }
            }
            if guard.closed {
                let kind = guard.kind;
                drop(guard);
                if is_blocking && kind == ChanKind::Region {
                    let src_reg = regions
                        .get_mut(frame.in_b as usize)
                        .and_then(Option::as_mut)
                        .ok_or(ExecError::RegionAllocationFailed { slot: frame.in_b })?;
                    src_reg.storage.free_storage();
                }
                return Ok(ChanEvalOutcome::Value(-32));
            }
            if guard.queue.len() >= guard.capacity {
                return Ok(ChanEvalOutcome::Value(-11));
            }
            let msg = match guard.kind {
                ChanKind::Scalar => {
                    let val = match values.get(frame.in_b as usize) {
                        Some(EvalValue::ScalarI64(v)) => *v,
                        _ => return Err(ExecError::InvalidOperandState(node_idx)),
                    };
                    Tier0ChanMsg::Scalar(val)
                }
                ChanKind::Region => {
                    let elem = guard.elem;
                    let src_reg = regions
                        .get_mut(frame.in_b as usize)
                        .and_then(Option::as_mut)
                        .ok_or(ExecError::RegionAllocationFailed { slot: frame.in_b })?;
                    let moved = std::mem::replace(&mut src_reg.storage, RegionStorage::empty(elem));
                    Tier0ChanMsg::Region(moved)
                }
            };
            guard.queue.push_back(msg);
            let wake_ev = guard.wakeup_eventfd.clone();
            chan.not_empty.notify_one();
            drop(guard);
            if let Some(ev) = wake_ev {
                ev.signal_one();
            }
            Ok(ChanEvalOutcome::Value(0))
        }
        Opcode::ChanRecv | Opcode::ChanTryRecv => {
            let is_blocking = frame.opcode == Opcode::ChanRecv;
            let chan = shared
                .channels
                .get(frame.in_a as usize)
                .and_then(Option::as_ref)
                .ok_or(ExecError::InvalidOperandState(node_idx))?;
            let mut guard = chan
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard.kind == ChanKind::Region {
                let dst_reg = regions
                    .get(frame.in_b as usize)
                    .and_then(Option::as_ref)
                    .ok_or(ExecError::RegionAllocationFailed { slot: frame.in_b })?;
                if dst_reg.pinned {
                    return Err(ExecError::RegionAllocationFailed { slot: frame.in_b });
                }
            }
            if is_blocking {
                while guard.queue.is_empty() && !guard.closed && !shared.is_terminated() {
                    guard = chan
                        .not_empty
                        .wait(guard)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                }
                if shared.is_terminated() {
                    return Ok(ChanEvalOutcome::Terminated);
                }
            }
            if let Some(msg) = guard.queue.pop_front() {
                chan.not_full.notify_one();
                drop(guard);
                match msg {
                    Tier0ChanMsg::Scalar(v) => {
                        *last_chan_val = v;
                    }
                    Tier0ChanMsg::Region(storage) => {
                        let dst_reg = regions
                            .get_mut(frame.in_b as usize)
                            .and_then(Option::as_mut)
                            .ok_or(ExecError::RegionAllocationFailed { slot: frame.in_b })?;
                        dst_reg.storage = storage;
                    }
                }
                Ok(ChanEvalOutcome::Value(1))
            } else {
                let status = if guard.closed { 0 } else { -11 };
                let kind = guard.kind;
                let elem = guard.elem;
                drop(guard);
                match kind {
                    ChanKind::Scalar => {
                        *last_chan_val = 0;
                    }
                    ChanKind::Region => {
                        let dst_reg = regions
                            .get_mut(frame.in_b as usize)
                            .and_then(Option::as_mut)
                            .ok_or(ExecError::RegionAllocationFailed { slot: frame.in_b })?;
                        dst_reg.storage = RegionStorage::empty(elem);
                    }
                }
                Ok(ChanEvalOutcome::Value(status))
            }
        }
        _ => Err(ExecError::InvalidOperandState(node_idx)),
    }
}

fn init_tier0_worker_regions(program: &RulProgram) -> [Option<Tier0Region>; MAX_REGION_SLOTS] {
    let mut regions: [Option<Tier0Region>; MAX_REGION_SLOTS] = std::array::from_fn(|_i| None);
    for proof in &program.proofs {
        if proof.rule_kind != ProofRuleKind::RegionDecl {
            continue;
        }
        let slot = usize::from(proof.target_arena);
        let Some((elem, role)) = ProofEntry::decode_region_decl_witness(proof.witness_node) else {
            continue;
        };
        let min_len = proof.bound_lo as usize;
        let max_len = proof.bound_hi as usize;
        if role == RegionRole::Plain {
            if let Some(entry) = regions.get_mut(slot) {
                *entry = Some(Tier0Region {
                    min_len,
                    max_len,
                    storage: RegionStorage::empty(elem),
                    pinned: false,
                });
            }
        }
    }
    regions
}

fn move_tier0_region_storage(
    regions: &mut [Option<Tier0Region>; MAX_REGION_SLOTS],
    src_slot: u32,
    dst_slot: u32,
) -> Result<(), ExecError> {
    let src_idx = src_slot as usize;
    let dst_idx = dst_slot as usize;
    if src_idx == dst_idx {
        return Err(ExecError::RegionAllocationFailed { slot: src_slot });
    }
    if regions
        .get(src_idx)
        .and_then(Option::as_ref)
        .ok_or(ExecError::RegionAllocationFailed { slot: src_slot })?
        .pinned
    {
        return Err(ExecError::RegionAllocationFailed { slot: src_slot });
    }
    if regions
        .get(dst_idx)
        .and_then(Option::as_ref)
        .ok_or(ExecError::RegionAllocationFailed { slot: dst_slot })?
        .pinned
    {
        return Err(ExecError::RegionAllocationFailed { slot: dst_slot });
    }
    let moved_storage = {
        let src_reg = regions
            .get_mut(src_idx)
            .and_then(Option::as_mut)
            .ok_or(ExecError::RegionAllocationFailed { slot: src_slot })?;
        let empty = match &src_reg.storage {
            RegionStorage::U8(_) => RegionStorage::U8(Vec::new()),
            RegionStorage::I64(_) => RegionStorage::I64(Vec::new()),
            RegionStorage::F64(_) => RegionStorage::F64(Vec::new()),
            RegionStorage::BoolMask(_) => RegionStorage::BoolMask(Vec::new()),
        };
        std::mem::replace(&mut src_reg.storage, empty)
    };
    let dst_reg = regions
        .get_mut(dst_idx)
        .and_then(Option::as_mut)
        .ok_or(ExecError::RegionAllocationFailed { slot: dst_slot })?;
    dst_reg.storage = moved_storage;
    Ok(())
}

type StructuredTier0Output<'a> = (Vec<EvalValue<'a>>, usize, Option<Vec<u8>>);

fn init_tier0_regions(
    program: &RulProgram,
    input_bytes: &[u8],
) -> Result<([Option<Tier0Region>; MAX_REGION_SLOTS], Option<usize>), ExecError> {
    let mut regions: [Option<Tier0Region>; MAX_REGION_SLOTS] = std::array::from_fn(|_i| None);
    let mut output_region_slot: Option<usize> = None;
    for proof in &program.proofs {
        if proof.rule_kind != ProofRuleKind::RegionDecl {
            continue;
        }
        let slot = usize::from(proof.target_arena);
        let Some((elem, role)) = ProofEntry::decode_region_decl_witness(proof.witness_node) else {
            return Err(ExecError::RegionAllocationFailed {
                slot: u32::from(proof.target_arena),
            });
        };
        let min_len = proof.bound_lo as usize;
        let max_len = proof.bound_hi as usize;
        let slot_u32 = u32::from(proof.target_arena);
        let storage = if role == RegionRole::Input {
            if input_bytes.len() > max_len {
                return Err(ExecError::RegionAllocationFailed { slot: slot_u32 });
            }
            RegionStorage::alloc_u8_from_slice(input_bytes, slot_u32)?
        } else {
            if role == RegionRole::Output {
                output_region_slot = Some(slot);
            }
            RegionStorage::alloc_zeroed(elem, min_len, slot_u32)?
        };
        if let Some(entry) = regions.get_mut(slot) {
            *entry = Some(Tier0Region {
                min_len,
                max_len,
                storage,
                pinned: false,
            });
        }
    }
    Ok((regions, output_region_slot))
}

fn take_output_region_bytes(
    regions: &mut [Option<Tier0Region>; MAX_REGION_SLOTS],
    output_region_slot: Option<usize>,
) -> Option<Vec<u8>> {
    output_region_slot.and_then(|slot| {
        regions
            .get_mut(slot)
            .and_then(Option::as_mut)
            .and_then(|r| match &mut r.storage {
                RegionStorage::U8(v) => Some(std::mem::take(v)),
                RegionStorage::I64(_) | RegionStorage::F64(_) | RegionStorage::BoolMask(_) => None,
            })
    })
}

#[derive(Debug, Clone, Copy)]
struct Tier0ConstSeg {
    offset: usize,
    len: usize,
}

#[derive(Debug, Clone)]
struct Tier0BrTable {
    default_depth: usize,
    case_depths: Vec<usize>,
}

#[derive(Debug, Clone)]
struct Tier0CallTable {
    func_ids: Vec<usize>,
}

struct Tier0ConstTables {
    const_segs: Vec<Tier0ConstSeg>,
    br_tables: Vec<Tier0BrTable>,
    call_tables: Vec<Tier0CallTable>,
}

fn scan_tier0_const_tables(program: &RulProgram) -> Result<Tier0ConstTables, ExecError> {
    let mut raw_segs: Vec<(usize, Tier0ConstSeg)> = Vec::new();
    let mut raw_br: Vec<(usize, Tier0BrTable)> = Vec::new();
    let mut raw_call: Vec<(usize, Tier0CallTable)> = Vec::new();

    for proof in &program.proofs {
        match proof.rule_kind {
            ProofRuleKind::ConstDataSeg => {
                raw_segs.push((
                    usize::from(proof.target_arena),
                    Tier0ConstSeg {
                        offset: proof.bound_lo as usize,
                        len: proof.bound_hi as usize,
                    },
                ));
            }
            ProofRuleKind::BrTableSpec => {
                let lo = proof.bound_lo as usize;
                let count = proof.bound_hi as usize;
                let slice = program
                    .const_data
                    .get(lo..lo.saturating_add(count.saturating_mul(4)))
                    .ok_or(ExecError::InvalidOperandState(0))?;
                let mut case_depths = Vec::with_capacity(count);
                for chunk in slice.as_chunks::<4>().0 {
                    let d = u32::from_le_bytes(*chunk);
                    case_depths.push(d as usize);
                }
                raw_br.push((
                    proof.witness_node as usize,
                    Tier0BrTable {
                        default_depth: usize::from(proof.target_arena),
                        case_depths,
                    },
                ));
            }
            ProofRuleKind::CallTable => {
                let lo = proof.bound_lo as usize;
                let count = proof.bound_hi as usize;
                let slice = program
                    .const_data
                    .get(lo..lo.saturating_add(count.saturating_mul(4)))
                    .ok_or(ExecError::InvalidOperandState(0))?;
                let mut func_ids = Vec::with_capacity(count);
                for chunk in slice.as_chunks::<4>().0 {
                    let fid = u32::from_le_bytes(*chunk);
                    func_ids.push(fid as usize);
                }
                raw_call.push((usize::from(proof.target_arena), Tier0CallTable { func_ids }));
            }
            _ => {}
        }
    }

    let mut segs: Vec<Tier0ConstSeg> = vec![Tier0ConstSeg { offset: 0, len: 0 }; raw_segs.len()];
    for (id, seg) in raw_segs {
        if let Some(slot) = segs.get_mut(id) {
            *slot = seg;
        }
    }
    let mut br_tables: Vec<Tier0BrTable> = vec![
        Tier0BrTable {
            default_depth: 0,
            case_depths: Vec::new(),
        };
        raw_br.len()
    ];
    for (id, bt) in raw_br {
        if let Some(slot) = br_tables.get_mut(id) {
            *slot = bt;
        }
    }
    let mut call_tables: Vec<Tier0CallTable> = vec![
        Tier0CallTable {
            func_ids: Vec::new(),
        };
        raw_call.len()
    ];
    for (id, ct) in raw_call {
        if let Some(slot) = call_tables.get_mut(id) {
            *slot = ct;
        }
    }
    Ok(Tier0ConstTables {
        const_segs: segs,
        br_tables,
        call_tables,
    })
}

fn eval_const_data_load_tier0<'a>(
    program: &RulProgram,
    const_segs: &[Tier0ConstSeg],
    frame: &NodeFrame,
    node_idx: u32,
    idx_i64: i64,
) -> Result<EvalValue<'a>, ExecError> {
    let seg = const_segs
        .get(frame.in_a as usize)
        .copied()
        .ok_or(ExecError::InvalidOperandState(node_idx))?;
    let seg_len_u32 = u32::try_from(seg.len).unwrap_or(u32::MAX);
    let elem_bytes = if frame.type_lane.elem == ElemType::I64 {
        8usize
    } else {
        1usize
    };
    let Ok(idx_usize) = usize::try_from(idx_i64) else {
        return Err(ExecError::ConstDataOutOfBounds {
            node_idx,
            seg_id: frame.in_a,
            index: idx_i64,
            seg_len: seg_len_u32,
        });
    };
    let Some(end_rel) = idx_usize.checked_add(elem_bytes) else {
        return Err(ExecError::ConstDataOutOfBounds {
            node_idx,
            seg_id: frame.in_a,
            index: idx_i64,
            seg_len: seg_len_u32,
        });
    };
    if end_rel > seg.len {
        return Err(ExecError::ConstDataOutOfBounds {
            node_idx,
            seg_id: frame.in_a,
            index: idx_i64,
            seg_len: seg_len_u32,
        });
    }
    let abs_lo = seg.offset.saturating_add(idx_usize);
    let abs_hi = abs_lo.saturating_add(elem_bytes);
    let slice = program
        .const_data
        .get(abs_lo..abs_hi)
        .ok_or(ExecError::ConstDataOutOfBounds {
            node_idx,
            seg_id: frame.in_a,
            index: idx_i64,
            seg_len: seg_len_u32,
        })?;
    if frame.type_lane.elem == ElemType::I64 {
        let arr: [u8; 8] = slice
            .try_into()
            .map_err(|_e| ExecError::InvalidOperandState(node_idx))?;
        Ok(EvalValue::ScalarI64(i64::from_le_bytes(arr)))
    } else {
        let byte = slice
            .first()
            .copied()
            .ok_or(ExecError::InvalidOperandState(node_idx))?;
        Ok(EvalValue::ScalarU8(byte))
    }
}

fn select_br_table_header(
    sel_val: &EvalValue<'_>,
    default_hdr: usize,
    case_hdrs: &[usize],
    node_idx: u32,
) -> Result<usize, ExecError> {
    let idx_opt = match *sel_val {
        EvalValue::ScalarI64(v) => usize::try_from(v).ok(),
        EvalValue::ScalarU8(b) => Some(usize::from(b)),
        _ => return Err(ExecError::InvalidOperandState(node_idx)),
    };
    Ok(idx_opt
        .and_then(|i| case_hdrs.get(i).copied())
        .unwrap_or(default_hdr))
}

#[derive(Debug, Clone, Copy)]
struct Tier0FuncMeta {
    func_id: usize,
    start: usize,
    end: usize,
    node_count: usize,
    frame_units: u32,
    sig: FuncSigInfo,
    columnar_len_key: u16,
    proof_window: (u32, u32),
}

struct Tier0Activation<'a> {
    func_id: usize,
    func_start: usize,
    func_end: usize,
    frame_units: u32,
    proof_window: (u32, u32),
    pc: usize,
    return_dest_rel: Option<usize>,
    values: Vec<EvalValue<'a>>,
    locals: [EvalValue<'a>; 64],
    loop_fuel: Vec<u32>,
    pending_call_args: Option<(u32, u32)>,
    columnar_len: Option<usize>,
}

enum FuncStepAction<'a> {
    Continue,
    PushCall {
        target_func_id: usize,
        args: [EvalValue<'a>; 4],
        arity: usize,
        ret_dest_rel: Option<usize>,
    },
    ReturnVal(EvalValue<'a>),
    EarlyExit(i32),
    Terminated,
}

struct Tier0CompiledFuncs {
    program: RulProgram,
    inputs: Vec<Vec<f64>>,
    const_segs: Vec<Tier0ConstSeg>,
    call_tables: Vec<Tier0CallTable>,
    if_to_else: Vec<Option<usize>>,
    else_to_if: Vec<usize>,
    header_to_end: Vec<usize>,
    br_target_header: Vec<usize>,
    br_table_targets: Vec<Option<(usize, Vec<usize>)>>,
    funcs: Vec<Tier0FuncMeta>,
    func_columnar_slots: Vec<Vec<(u16, u32)>>,
}

enum Tier0ThreadOutcome {
    Returned(EvalValue<'static>, usize),
    EarlyExit(i32),
    Terminated,
}

type StructuredTier0WithIoOutput<'a> = (Vec<EvalValue<'a>>, usize, Option<Vec<u8>>, Option<i32>);

/// Result matching the C-ABI `rul_abi_result_t` 16-byte struct.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RulAbiResult {
    /// `0` = OK, `70..=76` = Rul ISA trap code, `< 0` = C-ABI argument validation error (`-1..=-4`).
    pub status: i32,
    /// Reserved padding; always `0`.
    pub reserved: u32,
    /// Return payload bits (`i64` two's-complement or IEEE-754 `f64::to_bits()`; `0` on `void` or `status != 0`).
    pub bits: u64,
}

/// Caller argument supplied to [`execute_tier0_export_call`].
#[derive(Debug)]
pub enum Tier0ExportArg<'a> {
    /// 64-bit signed integer scalar (`ExportParamKind::I64`).
    I64(i64),
    /// 64-bit IEEE-754 floating-point scalar (`ExportParamKind::F64`).
    F64(f64),
    /// Read-only caller byte buffer (`ExportParamKind::CallerBufRo`).
    BufRo(&'a [u8]),
    /// Mutable caller byte buffer (`ExportParamKind::CallerBufMut`).
    BufMut(&'a mut [u8]),
    /// Synthetic raw buffer descriptor for testing fail-closed negative ABI status codes (`-1..=-4`).
    RawBuf {
        /// Whether the outer `const rul_slice_t *` / `rul_slice_mut_t *` pointer is `NULL`.
        desc_is_null: bool,
        /// Raw `ptr` field inside the descriptor.
        ptr: u64,
        /// Raw `byte_len` field inside the descriptor.
        byte_len: u64,
    },
}

fn map_exec_error_to_trap_status(err: &ExecError) -> Option<i32> {
    match err {
        ExecError::ContractAssertionFailed { .. } | ExecError::LoopBoundExceeded { .. } => {
            Some(AOT_EXIT_CONTRACT_FAILED)
        }
        ExecError::GatherIndexOutOfBounds { .. }
        | ExecError::RegionBoundsOutOfRange { .. }
        | ExecError::ConstDataOutOfBounds { .. } => Some(AOT_EXIT_GATHER_OOB),
        ExecError::IntegerDivisionError { .. } => Some(AOT_EXIT_INT_DIV_ERR),
        ExecError::CastOutOfRange { .. } => Some(AOT_EXIT_CAST_ERR),
        ExecError::RegionAllocationFailed { .. } => Some(AOT_EXIT_REGION_OOM),
        ExecError::CallDepthExceeded { .. } => Some(AOT_EXIT_STACK_OVERFLOW),
        ExecError::IndirectCallOutOfBounds { .. } => Some(AOT_EXIT_INDIRECT_CALL_OOB),
        _ => None,
    }
}

fn install_caller_bytes_into_region(
    region: &mut Tier0Region,
    bytes: &[u8],
    slot: u32,
) -> Result<(), ExecError> {
    match &mut region.storage {
        RegionStorage::U8(v) => {
            v.clear();
            v.try_reserve_exact(bytes.len())
                .map_err(|_e| ExecError::RegionAllocationFailed { slot })?;
            v.extend_from_slice(bytes);
        }
        RegionStorage::I64(v) => {
            let count = bytes.len() / 8;
            v.clear();
            v.try_reserve_exact(count)
                .map_err(|_e| ExecError::RegionAllocationFailed { slot })?;
            for chunk in bytes.as_chunks::<8>().0 {
                v.push(i64::from_le_bytes(*chunk));
            }
        }
        RegionStorage::F64(v) => {
            let count = bytes.len() / 8;
            v.clear();
            v.try_reserve_exact(count)
                .map_err(|_e| ExecError::RegionAllocationFailed { slot })?;
            for chunk in bytes.as_chunks::<8>().0 {
                v.push(f64::from_le_bytes(*chunk));
            }
        }
        RegionStorage::BoolMask(_) => {
            return Err(ExecError::RegionAllocationFailed { slot });
        }
    }
    region.pinned = true;
    Ok(())
}

fn write_back_region_to_caller_bytes(region: &Tier0Region, dst: &mut [u8]) {
    match &region.storage {
        RegionStorage::U8(v) => {
            let n = v.len().min(dst.len());
            if let (Some(src_s), Some(dst_s)) = (v.get(..n), dst.get_mut(..n)) {
                dst_s.copy_from_slice(src_s);
            }
        }
        RegionStorage::I64(v) => {
            for (val, chunk) in v.iter().zip(dst.as_chunks_mut::<8>().0) {
                *chunk = val.to_le_bytes();
            }
        }
        RegionStorage::F64(v) => {
            for (val, chunk) in v.iter().zip(dst.as_chunks_mut::<8>().0) {
                *chunk = val.to_le_bytes();
            }
        }
        RegionStorage::BoolMask(_) => {}
    }
}

/// **Tier 0 — C-ABI Shared-Library Reference Oracle (`Section 5d RLFX` v1)**.
///
/// Verifies `program` via [`verify_shared_library`], resolves exported C symbol `sym`, validates
/// all caller buffer descriptors (`-1`..=`-4`) identically to native `ET_DYN` prologues, installs
/// caller buffers as pinned regions (trapping `74` on `RegionNew`/`RegionGrow`/`RegionFree`),
/// executes `exp.func_id`, catches Rul ISA traps `70..=76` into [`RulAbiResult`], and writes back
/// in-place mutations to [`Tier0ExportArg::BufMut`].
///
/// # Errors
/// Returns [`ExecError`] if static verification fails, `sym` is not exported, argument counts/kinds
/// do not match the C export signature, or the graph uses the unsupported shared-library opcode
/// (`SysExit`).
#[expect(
    clippy::too_many_lines,
    reason = "complete Tier 0 C-ABI shared-library validation, execution, writeback, and trap-mapping oracle"
)]
pub fn execute_tier0_export_call(
    program: &RulProgram,
    sym: &str,
    args: &mut [Tier0ExportArg<'_>],
) -> Result<RulAbiResult, ExecError> {
    verify_shared_library(program).map_err(ExecError::VerificationFailed)?;

    for (idx, frame) in program.nodes.iter().enumerate() {
        if frame.opcode == Opcode::SysExit {
            return Err(ExecError::InvalidOperandState(
                u32::try_from(idx).unwrap_or(u32::MAX),
            ));
        }
    }

    let export_meta = program
        .decode_export_meta()
        .map_err(|_e| ExecError::InvalidOperandState(0))?;
    let exp = export_meta
        .exports
        .iter()
        .find(|e| e.sym == sym)
        .ok_or(ExecError::InvalidOperandState(0))?;

    let c_arity = usize::from(exp.c_arity);
    if args.len() != c_arity {
        return Err(ExecError::InvalidOperandState(0));
    }

    let mut reg_decls: [Option<(u64, u64, ElemType)>; MAX_REGION_SLOTS] = [None; MAX_REGION_SLOTS];
    for proof in &program.proofs {
        if proof.rule_kind == ProofRuleKind::RegionDecl {
            if let Some((elem, _role)) = ProofEntry::decode_region_decl_witness(proof.witness_node)
            {
                if let Some(slot_entry) = reg_decls.get_mut(usize::from(proof.target_arena)) {
                    *slot_entry =
                        Some((u64::from(proof.bound_lo), u64::from(proof.bound_hi), elem));
                }
            }
        }
    }

    let mut scalar_args = [0i64; 4];
    let mut scalar_count: usize = 0;
    let mut slice_checks: Vec<CAbiSliceCheck> = Vec::with_capacity(MAX_C_EXPORT_ARITY);
    let mut bound_buf_args: Vec<(usize, usize, bool)> = Vec::with_capacity(MAX_C_EXPORT_ARITY);

    for (arg_idx, ((&p, &slot_u8), arg)) in exp
        .params
        .iter()
        .zip(exp.bound_slots.iter())
        .take(c_arity)
        .zip(args.iter())
        .enumerate()
    {
        match (p, arg) {
            (ExportParamKind::I64, Tier0ExportArg::I64(v)) => {
                if let Some(dst) = scalar_args.get_mut(scalar_count) {
                    *dst = *v;
                    scalar_count += 1;
                } else {
                    return Err(ExecError::InvalidOperandState(0));
                }
            }
            (ExportParamKind::F64, Tier0ExportArg::F64(v)) => {
                if let Some(dst) = scalar_args.get_mut(scalar_count) {
                    #[expect(
                        clippy::cast_possible_wrap,
                        reason = "exact bit-for-bit IEEE-754 f64 parameter reinterpretation"
                    )]
                    {
                        *dst = v.to_bits() as i64;
                    }
                    scalar_count += 1;
                } else {
                    return Err(ExecError::InvalidOperandState(0));
                }
            }
            (ExportParamKind::CallerBufRo, Tier0ExportArg::BufRo(slice)) => {
                let slot = usize::from(slot_u8);
                let (min_len, max_len, elem) = reg_decls
                    .get(slot)
                    .and_then(|d| *d)
                    .ok_or(ExecError::InvalidOperandState(0))?;
                let elem_bytes = elem.region_elem_bytes() as u64;
                slice_checks.push(CAbiSliceCheck {
                    desc_is_null: false,
                    ptr: slice.as_ptr() as usize as u64,
                    byte_len: slice.len() as u64,
                    elem_bytes,
                    min_len,
                    max_len,
                });
                bound_buf_args.push((arg_idx, slot, false));
            }
            (ExportParamKind::CallerBufMut, Tier0ExportArg::BufMut(slice)) => {
                let slot = usize::from(slot_u8);
                let (min_len, max_len, elem) = reg_decls
                    .get(slot)
                    .and_then(|d| *d)
                    .ok_or(ExecError::InvalidOperandState(0))?;
                let elem_bytes = elem.region_elem_bytes() as u64;
                slice_checks.push(CAbiSliceCheck {
                    desc_is_null: false,
                    ptr: slice.as_ptr() as usize as u64,
                    byte_len: slice.len() as u64,
                    elem_bytes,
                    min_len,
                    max_len,
                });
                bound_buf_args.push((arg_idx, slot, true));
            }
            (
                ExportParamKind::CallerBufRo | ExportParamKind::CallerBufMut,
                Tier0ExportArg::RawBuf {
                    desc_is_null,
                    ptr,
                    byte_len,
                },
            ) => {
                let slot = usize::from(slot_u8);
                let (min_len, max_len, elem) = reg_decls
                    .get(slot)
                    .and_then(|d| *d)
                    .ok_or(ExecError::InvalidOperandState(0))?;
                let elem_bytes = elem.region_elem_bytes() as u64;
                slice_checks.push(CAbiSliceCheck {
                    desc_is_null: *desc_is_null,
                    ptr: *ptr,
                    byte_len: *byte_len,
                    elem_bytes,
                    min_len,
                    max_len,
                });
            }
            _ => return Err(ExecError::InvalidOperandState(0)),
        }
    }

    let abi_status = validate_c_abi_slice_bounds_and_non_overlap(&slice_checks);
    if abi_status != RUL_ABI_OK {
        return Ok(RulAbiResult {
            status: abi_status,
            reserved: 0,
            bits: 0,
        });
    }

    if args
        .iter()
        .any(|a| matches!(a, Tier0ExportArg::RawBuf { .. }))
    {
        return Err(ExecError::InvalidOperandState(0));
    }

    let (mut regions, _out_slot) = init_tier0_regions(program, &[])?;
    for &(arg_idx, slot, _is_mut) in &bound_buf_args {
        let Some(region) = regions.get_mut(slot).and_then(Option::as_mut) else {
            return Err(ExecError::RegionAllocationFailed {
                slot: u32::try_from(slot).unwrap_or(0),
            });
        };
        let slot_u32 = u32::try_from(slot).unwrap_or(0);
        match args.get(arg_idx) {
            Some(Tier0ExportArg::BufRo(slice)) => {
                install_caller_bytes_into_region(region, slice, slot_u32)?;
            }
            Some(Tier0ExportArg::BufMut(slice)) => {
                install_caller_bytes_into_region(region, slice, slot_u32)?;
            }
            _ => return Err(ExecError::InvalidOperandState(0)),
        }
    }

    let io_env = Tier0IoEnv::default();
    let fd_table = Arc::new(Tier0FdTable::new(&io_env, false));
    let shared_runtime = Arc::new(Tier0SharedRuntime::from_program(
        program,
        Arc::clone(&fd_table),
    ));
    let compiled = compile_tier0_funcs(program, &[])?;

    let outcome = match run_tier0_func_thread(
        &compiled,
        &shared_runtime,
        usize::from(exp.func_id),
        scalar_args,
        scalar_count,
        &mut regions,
        0,
    ) {
        Ok(o) => {
            shared_runtime.join_all_workers();
            o
        }
        Err(e) => {
            shared_runtime.signal_termination(Tier0Termination::Trap(e.clone()));
            shared_runtime.join_all_workers();
            for &(arg_idx, slot, is_mut) in &bound_buf_args {
                if is_mut {
                    if let (Some(region), Some(Tier0ExportArg::BufMut(dst))) = (
                        regions.get(slot).and_then(Option::as_ref),
                        args.get_mut(arg_idx),
                    ) {
                        write_back_region_to_caller_bytes(region, dst);
                    }
                }
            }
            if let Some(trap_code) = map_exec_error_to_trap_status(&e) {
                return Ok(RulAbiResult {
                    status: trap_code,
                    reserved: 0,
                    bits: 0,
                });
            }
            return Err(e);
        }
    };

    for &(arg_idx, slot, is_mut) in &bound_buf_args {
        if is_mut {
            if let (Some(region), Some(Tier0ExportArg::BufMut(dst))) = (
                regions.get(slot).and_then(Option::as_ref),
                args.get_mut(arg_idx),
            ) {
                write_back_region_to_caller_bytes(region, dst);
            }
        }
    }

    if let Some(Tier0Termination::Trap(e)) = shared_runtime.get_termination() {
        if let Some(trap_code) = map_exec_error_to_trap_status(&e) {
            return Ok(RulAbiResult {
                status: trap_code,
                reserved: 0,
                bits: 0,
            });
        }
        return Err(e);
    }

    match outcome {
        Tier0ThreadOutcome::Returned(val, _inter) => {
            let bits = match (exp.ret, val) {
                (ExportRetKind::Void, _) => 0u64,
                (ExportRetKind::I64, EvalValue::ScalarI64(v)) => {
                    #[expect(
                        clippy::cast_sign_loss,
                        reason = "exact two's-complement 64-bit ABI return bit pattern"
                    )]
                    {
                        v as u64
                    }
                }
                (ExportRetKind::F64, EvalValue::Scalar(v)) => v.to_bits(),
                _ => return Err(ExecError::InvalidOperandState(0)),
            };
            Ok(RulAbiResult {
                status: RUL_ABI_OK,
                reserved: 0,
                bits,
            })
        }
        Tier0ThreadOutcome::EarlyExit(_) => Err(ExecError::InvalidOperandState(0)),
        Tier0ThreadOutcome::Terminated => match shared_runtime.get_termination() {
            Some(Tier0Termination::Trap(e)) => {
                if let Some(trap_code) = map_exec_error_to_trap_status(&e) {
                    Ok(RulAbiResult {
                        status: trap_code,
                        reserved: 0,
                        bits: 0,
                    })
                } else {
                    Err(e)
                }
            }
            _ => Err(ExecError::InvalidOperandState(0)),
        },
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "compiles function table metadata and structured jump targets in a single linear pass"
)]
fn compile_tier0_funcs(
    program: &RulProgram,
    inputs: &[&[f64]],
) -> Result<Arc<Tier0CompiledFuncs>, ExecError> {
    let Tier0ConstTables {
        const_segs,
        br_tables,
        call_tables,
    } = scan_tier0_const_tables(program)?;
    let n = program.nodes.len();

    let mut sigs_raw: Vec<FuncSigInfo> = Vec::new();
    let mut raw_proof_windows: Vec<(u16, (u32, u32))> = Vec::new();
    for proof in &program.proofs {
        match proof.rule_kind {
            ProofRuleKind::FuncSig => {
                let sig = proof
                    .decode_func_sig()
                    .ok_or(ExecError::InvalidOperandState(0))?;
                sigs_raw.push(sig);
            }
            ProofRuleKind::FuncProofBase => {
                raw_proof_windows.push((proof.target_arena, (proof.bound_lo, proof.bound_hi)));
            }
            _ => {}
        }
    }
    let func_count = sigs_raw.len();
    let mut sig_table: Vec<Option<FuncSigInfo>> = vec![None; func_count];
    for sig in sigs_raw {
        if let Some(slot) = sig_table.get_mut(usize::from(sig.func_id)) {
            *slot = Some(sig);
        }
    }
    let default_window = default_proof_window(program);
    let mut func_proof_windows: Vec<(u32, u32)> = vec![default_window; func_count];
    for (fid, window) in raw_proof_windows {
        if let Some(slot) = func_proof_windows.get_mut(usize::from(fid)) {
            *slot = window;
        }
    }

    let mut if_to_else: Vec<Option<usize>> = vec![None; n];
    let mut else_to_if: Vec<usize> = vec![0; n];
    let mut header_to_end: Vec<usize> = vec![0; n];
    let mut br_target_header: Vec<usize> = vec![0; n];
    let mut br_table_targets: Vec<Option<(usize, Vec<usize>)>> = vec![None; n];
    let mut stack: Vec<usize> = Vec::new();
    let mut func_starts: Vec<usize> = vec![0; func_count];
    let mut func_ends: Vec<usize> = vec![0; func_count];

    for (idx, frame) in program.nodes.iter().enumerate() {
        let node_idx = u32::try_from(idx).unwrap_or(u32::MAX);
        match frame.opcode {
            Opcode::Func => {
                let fid = frame.in_a as usize;
                if let Some(slot) = func_starts.get_mut(fid) {
                    *slot = idx;
                }
                stack.push(idx);
            }
            Opcode::Block | Opcode::Loop | Opcode::If => {
                stack.push(idx);
            }
            Opcode::Else => {
                let if_hdr = stack
                    .last()
                    .copied()
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                if let Some(slot) = if_to_else.get_mut(if_hdr) {
                    *slot = Some(idx);
                }
                if let Some(slot) = else_to_if.get_mut(idx) {
                    *slot = if_hdr;
                }
            }
            Opcode::End => {
                let hdr = stack
                    .pop()
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                if let Some(slot) = header_to_end.get_mut(hdr) {
                    *slot = idx;
                }
                if let Some(hdr_frame) = program.nodes.get(hdr) {
                    if hdr_frame.opcode == Opcode::Func {
                        let fid = hdr_frame.in_a as usize;
                        if let Some(slot) = func_ends.get_mut(fid) {
                            *slot = idx;
                        }
                    }
                }
            }
            Opcode::Br => {
                let depth = frame.in_a as usize;
                let target_pos = stack
                    .len()
                    .checked_sub(1 + depth)
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                let hdr = stack
                    .get(target_pos)
                    .copied()
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                if let Some(slot) = br_target_header.get_mut(idx) {
                    *slot = hdr;
                }
            }
            Opcode::BrIf => {
                let depth = frame.in_b as usize;
                let target_pos = stack
                    .len()
                    .checked_sub(1 + depth)
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                let hdr = stack
                    .get(target_pos)
                    .copied()
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                if let Some(slot) = br_target_header.get_mut(idx) {
                    *slot = hdr;
                }
            }
            Opcode::BrTable => {
                let spec = br_tables
                    .get(frame.in_b as usize)
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                let def_pos = stack
                    .len()
                    .checked_sub(1 + spec.default_depth)
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                let default_hdr = stack
                    .get(def_pos)
                    .copied()
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                let mut case_hdrs = Vec::with_capacity(spec.case_depths.len());
                for &d in &spec.case_depths {
                    let pos = stack
                        .len()
                        .checked_sub(1 + d)
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    let hdr = stack
                        .get(pos)
                        .copied()
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    case_hdrs.push(hdr);
                }
                if let Some(slot) = br_table_targets.get_mut(idx) {
                    *slot = Some((default_hdr, case_hdrs));
                }
            }
            _ => {}
        }
    }

    let mut funcs: Vec<Tier0FuncMeta> = Vec::with_capacity(func_count);
    let mut func_columnar_slots: Vec<Vec<(u16, u32)>> = Vec::with_capacity(func_count);
    for fid in 0..func_count {
        let start = func_starts
            .get(fid)
            .copied()
            .ok_or(ExecError::InvalidOperandState(0))?;
        let end = func_ends
            .get(fid)
            .copied()
            .ok_or(ExecError::InvalidOperandState(0))?;
        let sig = sig_table
            .get(fid)
            .copied()
            .flatten()
            .ok_or(ExecError::InvalidOperandState(0))?;
        let node_count = end.saturating_sub(start).saturating_add(1);
        let mut is_columnar = false;
        let mut columnar_len_key = CALL_ARG_SENTINEL;
        let mut seen_slots_mask = 0u64;
        let mut col_slots: Vec<(u16, u32)> = Vec::new();
        let mut red_count = 0usize;
        let mut has_vec_math = false;
        for (rel, nf) in program
            .nodes
            .get(start..=end)
            .unwrap_or(&[])
            .iter()
            .enumerate()
        {
            let abs_idx = u32::try_from(start.saturating_add(rel)).unwrap_or(u32::MAX);
            match nf.opcode {
                Opcode::RegionColumn => {
                    is_columnar = true;
                    columnar_len_key = u16::try_from(nf.in_b).unwrap_or(CALL_ARG_SENTINEL);
                    let slot = u16::try_from(nf.in_a).unwrap_or(0);
                    if usize::from(slot) < MAX_REGION_SLOTS
                        && (seen_slots_mask & (1u64 << slot)) == 0
                    {
                        seen_slots_mask |= 1u64 << slot;
                        col_slots.push((slot, abs_idx));
                    }
                }
                Opcode::RegionColumnStore => {
                    is_columnar = true;
                    let (slot_raw, len_raw) = nf.decode_in_a_u16_pair();
                    columnar_len_key = u16::try_from(len_raw).unwrap_or(CALL_ARG_SENTINEL);
                    let slot = u16::try_from(slot_raw).unwrap_or(0);
                    if usize::from(slot) < MAX_REGION_SLOTS
                        && (seen_slots_mask & (1u64 << slot)) == 0
                    {
                        seen_slots_mask |= 1u64 << slot;
                        col_slots.push((slot, abs_idx));
                    }
                }
                Opcode::ReduceSum | Opcode::ReduceMax | Opcode::ReduceMin => {
                    red_count = red_count.saturating_add(1);
                }
                Opcode::Ln | Opcode::Exp => {
                    has_vec_math = true;
                }
                _ => {}
            }
        }
        let frame_units = if is_columnar {
            columnar_func_frame_units(node_count, red_count, has_vec_math)
        } else {
            func_frame_units(node_count)
        };
        funcs.push(Tier0FuncMeta {
            func_id: fid,
            start,
            end,
            node_count,
            frame_units,
            sig,
            columnar_len_key,
            proof_window: func_proof_windows
                .get(fid)
                .copied()
                .unwrap_or(default_window),
        });
        func_columnar_slots.push(col_slots);
    }

    let owned_inputs: Vec<Vec<f64>> = inputs.iter().map(|s| s.to_vec()).collect();
    Ok(Arc::new(Tier0CompiledFuncs {
        program: program.clone(),
        inputs: owned_inputs,
        const_segs,
        call_tables,
        if_to_else,
        else_to_if,
        header_to_end,
        br_target_header,
        br_table_targets,
        funcs,
        func_columnar_slots,
    }))
}

fn eval_functions_tier0<'a>(
    program: &RulProgram,
    inputs: &[&'a [f64]],
    input_bytes: &[u8],
    fd_table: &Arc<Tier0FdTable>,
) -> Result<StructuredTier0WithIoOutput<'a>, ExecError> {
    let (mut regions, output_region_slot) = init_tier0_regions(program, input_bytes)?;
    let shared_runtime = Arc::new(Tier0SharedRuntime::from_program(
        program,
        Arc::clone(fd_table),
    ));
    let n = program.nodes.len();
    let compiled = compile_tier0_funcs(program, inputs)?;
    let entry_id = compiled
        .funcs
        .len()
        .checked_sub(1)
        .ok_or(ExecError::InvalidOperandState(0))?;

    let outcome = match run_tier0_func_thread(
        &compiled,
        &shared_runtime,
        entry_id,
        [0; 4],
        0,
        &mut regions,
        0,
    ) {
        Ok(o) => o,
        Err(e) => {
            shared_runtime.signal_termination(Tier0Termination::Trap(e.clone()));
            return Err(e);
        }
    };

    match outcome {
        Tier0ThreadOutcome::EarlyExit(code) => {
            shared_runtime.signal_termination(Tier0Termination::Exit(code));
            let out_values: Vec<EvalValue<'a>> = vec![EvalValue::Unused; n];
            Ok((out_values, 0, None, Some(code)))
        }
        Tier0ThreadOutcome::Terminated => match shared_runtime.get_termination() {
            Some(Tier0Termination::Exit(code)) => {
                let out_values: Vec<EvalValue<'a>> = vec![EvalValue::Unused; n];
                Ok((out_values, 0, None, Some(code)))
            }
            Some(Tier0Termination::Trap(e)) => Err(e),
            None => {
                let out_values: Vec<EvalValue<'a>> = vec![EvalValue::Unused; n];
                Ok((out_values, 0, None, Some(0)))
            }
        },
        Tier0ThreadOutcome::Returned(val, intermediate_bytes) => {
            if let Some(term) = shared_runtime.get_termination() {
                return match term {
                    Tier0Termination::Exit(code) => {
                        let out_values: Vec<EvalValue<'a>> = vec![EvalValue::Unused; n];
                        Ok((out_values, intermediate_bytes, None, Some(code)))
                    }
                    Tier0Termination::Trap(e) => Err(e),
                };
            }
            // Wake and join any unjoined background workers before returning.
            shared_runtime.join_all_workers();
            let mut out_values: Vec<EvalValue<'a>> = vec![EvalValue::Unused; n];
            if let Some(slot) = out_values.get_mut(program.output_node as usize) {
                *slot = val;
            }
            let output_bytes = take_output_region_bytes(&mut regions, output_region_slot);
            Ok((out_values, intermediate_bytes, output_bytes, None))
        }
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "shared thread execution loop for main and TaskSpawn worker OS threads"
)]
fn run_tier0_func_thread(
    compiled: &Arc<Tier0CompiledFuncs>,
    shared_runtime: &Arc<Tier0SharedRuntime>,
    entry_func_id: usize,
    entry_args: [i64; 4],
    entry_arity: usize,
    regions: &mut [Option<Tier0Region>; MAX_REGION_SLOTS],
    task_self: i64,
) -> Result<Tier0ThreadOutcome, ExecError> {
    let program = &compiled.program;
    let input_slices: Vec<&[f64]> = compiled.inputs.iter().map(Vec::as_slice).collect();
    let inputs = input_slices.as_slice();
    let const_segs = compiled.const_segs.as_slice();
    let call_tables = compiled.call_tables.as_slice();
    let if_to_else = compiled.if_to_else.as_slice();
    let else_to_if = compiled.else_to_if.as_slice();
    let header_to_end = compiled.header_to_end.as_slice();
    let br_target_header = compiled.br_target_header.as_slice();
    let br_table_targets = compiled.br_table_targets.as_slice();
    let funcs = compiled.funcs.as_slice();
    let func_columnar_slots = compiled.func_columnar_slots.as_slice();
    let mut last_chan_val: i64 = 0;
    let mut ffi_conn: Option<Tier0FfiConn> = None;

    let entry_meta = funcs
        .get(entry_func_id)
        .copied()
        .ok_or(ExecError::InvalidOperandState(0))?;

    let mut call_stack: Vec<Tier0Activation<'_>> = Vec::new();
    let mut live_call_depth: u32 = 0;
    let mut live_stack_units: u32 = 0;

    fn push_frame<'a>(
        meta: Tier0FuncMeta,
        args: [EvalValue<'a>; 4],
        arity: usize,
        ret_dest_rel: Option<usize>,
        call_stack: &mut Vec<Tier0Activation<'a>>,
        live_call_depth: &mut u32,
        live_stack_units: &mut u32,
    ) -> Result<(), ExecError> {
        let next_depth = live_call_depth.saturating_add(1);
        let next_units = live_stack_units.saturating_add(meta.frame_units);
        if next_depth > MAX_CALL_DEPTH || next_units > MAX_STACK_UNITS {
            return Err(ExecError::CallDepthExceeded {
                call_depth: next_depth,
                stack_units: next_units,
            });
        }
        let mut values: Vec<EvalValue<'a>> = Vec::new();
        values
            .try_reserve_exact(meta.node_count)
            .map_err(|_e| ExecError::CallDepthExceeded {
                call_depth: next_depth,
                stack_units: next_units,
            })?;
        values.resize(meta.node_count, EvalValue::Unused);

        let mut loop_fuel: Vec<u32> = Vec::new();
        loop_fuel.try_reserve_exact(meta.node_count).map_err(|_e| {
            ExecError::CallDepthExceeded {
                call_depth: next_depth,
                stack_units: next_units,
            }
        })?;
        loop_fuel.resize(meta.node_count, 0);

        *live_call_depth = next_depth;
        *live_stack_units = next_units;

        let mut locals: [EvalValue<'a>; 64] = std::array::from_fn(|_i| EvalValue::Unused);
        for (i, arg) in args.into_iter().take(arity).enumerate() {
            if let Some(slot) = locals.get_mut(i) {
                *slot = arg;
            }
        }
        call_stack.push(Tier0Activation {
            func_id: meta.func_id,
            func_start: meta.start,
            func_end: meta.end,
            frame_units: meta.frame_units,
            proof_window: meta.proof_window,
            pc: meta.start + 1,
            return_dest_rel: ret_dest_rel,
            values,
            locals,
            loop_fuel,
            pending_call_args: None,
            columnar_len: None,
        });
        Ok(())
    }

    let init_args = [
        if entry_arity > 0 && entry_meta.sig.params[0] == ElemType::F64 {
            #[expect(
                clippy::cast_sign_loss,
                reason = "exact bit-for-bit IEEE-754 f64 parameter reinterpretation"
            )]
            EvalValue::Scalar(f64::from_bits(entry_args[0] as u64))
        } else {
            EvalValue::ScalarI64(entry_args[0])
        },
        if entry_arity > 1 && entry_meta.sig.params[1] == ElemType::F64 {
            #[expect(
                clippy::cast_sign_loss,
                reason = "exact bit-for-bit IEEE-754 f64 parameter reinterpretation"
            )]
            EvalValue::Scalar(f64::from_bits(entry_args[1] as u64))
        } else {
            EvalValue::ScalarI64(entry_args[1])
        },
        if entry_arity > 2 && entry_meta.sig.params[2] == ElemType::F64 {
            #[expect(
                clippy::cast_sign_loss,
                reason = "exact bit-for-bit IEEE-754 f64 parameter reinterpretation"
            )]
            EvalValue::Scalar(f64::from_bits(entry_args[2] as u64))
        } else {
            EvalValue::ScalarI64(entry_args[2])
        },
        if entry_arity > 3 && entry_meta.sig.params[3] == ElemType::F64 {
            #[expect(
                clippy::cast_sign_loss,
                reason = "exact bit-for-bit IEEE-754 f64 parameter reinterpretation"
            )]
            EvalValue::Scalar(f64::from_bits(entry_args[3] as u64))
        } else {
            EvalValue::ScalarI64(entry_args[3])
        },
    ];
    push_frame(
        entry_meta,
        init_args,
        entry_arity,
        None,
        &mut call_stack,
        &mut live_call_depth,
        &mut live_stack_units,
    )?;

    let mut intermediate_bytes = 0usize;
    let mut entry_result: Option<EvalValue<'_>> = None;

    while !call_stack.is_empty() {
        if shared_runtime.is_terminated() {
            return Ok(Tier0ThreadOutcome::Terminated);
        }
        let action = {
            let act = call_stack
                .last_mut()
                .ok_or(ExecError::InvalidOperandState(0))?;
            let pc = act.pc;
            let node_idx = u32::try_from(pc).unwrap_or(u32::MAX);
            let rel_pc = pc
                .checked_sub(act.func_start)
                .ok_or(ExecError::InvalidOperandState(node_idx))?;
            let frame = program
                .nodes
                .get(pc)
                .ok_or(ExecError::InvalidOperandState(node_idx))?;

            match frame.opcode {
                Opcode::ConstI64 => {
                    let slot = act
                        .values
                        .get_mut(rel_pc)
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    *slot = EvalValue::ScalarI64(frame.decode_const_i64());
                    act.pc += 1;
                    FuncStepAction::Continue
                }
                Opcode::LocalGet => {
                    let val = act
                        .locals
                        .get(frame.in_a as usize)
                        .cloned()
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    if matches!(val, EvalValue::Unused) {
                        return Err(ExecError::InvalidOperandState(node_idx));
                    }
                    let slot = act
                        .values
                        .get_mut(rel_pc)
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    *slot = val;
                    act.pc += 1;
                    FuncStepAction::Continue
                }
                Opcode::LocalSet => {
                    let val = act
                        .values
                        .get(frame.in_b as usize)
                        .cloned()
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    let local_slot = act
                        .locals
                        .get_mut(frame.in_a as usize)
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    *local_slot = val.clone();
                    let node_slot = act
                        .values
                        .get_mut(rel_pc)
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    *node_slot = val;
                    act.pc += 1;
                    FuncStepAction::Continue
                }
                Opcode::Block => {
                    act.pc += 1;
                    FuncStepAction::Continue
                }
                Opcode::Loop => {
                    if frame.proof_idx > 0 {
                        let proof =
                            resolve_windowed_proof(program, act.proof_window, frame.proof_idx)
                                .ok_or(ExecError::InvalidOperandState(node_idx))?;
                        let fuel_slot = act
                            .loop_fuel
                            .get_mut(rel_pc)
                            .ok_or(ExecError::InvalidOperandState(node_idx))?;
                        *fuel_slot = proof.bound_hi;
                    }
                    act.pc += 1;
                    FuncStepAction::Continue
                }
                Opcode::If => {
                    let cond_val = act
                        .values
                        .get(frame.in_a as usize)
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    let EvalValue::ScalarMask(cond_bool) = *cond_val else {
                        return Err(ExecError::InvalidOperandState(node_idx));
                    };
                    if cond_bool {
                        act.pc += 1;
                    } else if let Some(else_pc) = if_to_else.get(pc).copied().flatten() {
                        act.pc = else_pc + 1;
                    } else {
                        let end_pc = header_to_end
                            .get(pc)
                            .copied()
                            .ok_or(ExecError::InvalidOperandState(node_idx))?;
                        act.pc = end_pc + 1;
                    }
                    FuncStepAction::Continue
                }
                Opcode::Else => {
                    let if_hdr = else_to_if
                        .get(pc)
                        .copied()
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    let end_pc = header_to_end
                        .get(if_hdr)
                        .copied()
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    if frame.in_b != 0 {
                        let then_val = act
                            .values
                            .get(frame.in_a as usize)
                            .cloned()
                            .ok_or(ExecError::InvalidOperandState(node_idx))?;
                        let end_rel = end_pc
                            .checked_sub(act.func_start)
                            .ok_or(ExecError::InvalidOperandState(node_idx))?;
                        let end_slot = act
                            .values
                            .get_mut(end_rel)
                            .ok_or(ExecError::InvalidOperandState(node_idx))?;
                        *end_slot = then_val;
                    }
                    act.pc = end_pc + 1;
                    FuncStepAction::Continue
                }
                Opcode::End => {
                    if pc == act.func_end {
                        let ret_val = if frame.in_b != 0 {
                            act.values
                                .get(frame.in_a as usize)
                                .cloned()
                                .ok_or(ExecError::InvalidOperandState(node_idx))?
                        } else {
                            EvalValue::Unused
                        };
                        FuncStepAction::ReturnVal(ret_val)
                    } else {
                        if frame.in_b != 0 {
                            let res_val = act
                                .values
                                .get(frame.in_a as usize)
                                .cloned()
                                .ok_or(ExecError::InvalidOperandState(node_idx))?;
                            let end_slot = act
                                .values
                                .get_mut(rel_pc)
                                .ok_or(ExecError::InvalidOperandState(node_idx))?;
                            *end_slot = res_val;
                        }
                        act.pc += 1;
                        FuncStepAction::Continue
                    }
                }
                Opcode::Br => {
                    let hdr = br_target_header
                        .get(pc)
                        .copied()
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    act.pc = step_func_branch_target(
                        program,
                        hdr,
                        act.func_start,
                        act.proof_window,
                        node_idx,
                        header_to_end,
                        &mut act.loop_fuel,
                    )?;
                    FuncStepAction::Continue
                }
                Opcode::BrIf => {
                    let cond_val = act
                        .values
                        .get(frame.in_a as usize)
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    let EvalValue::ScalarMask(cond_bool) = *cond_val else {
                        return Err(ExecError::InvalidOperandState(node_idx));
                    };
                    if cond_bool {
                        let hdr = br_target_header
                            .get(pc)
                            .copied()
                            .ok_or(ExecError::InvalidOperandState(node_idx))?;
                        act.pc = step_func_branch_target(
                            program,
                            hdr,
                            act.func_start,
                            act.proof_window,
                            node_idx,
                            header_to_end,
                            &mut act.loop_fuel,
                        )?;
                    } else {
                        act.pc += 1;
                    }
                    FuncStepAction::Continue
                }
                Opcode::BrTable => {
                    let sel_val = act
                        .values
                        .get(frame.in_a as usize)
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    let (default_hdr, case_hdrs) = br_table_targets
                        .get(pc)
                        .and_then(Option::as_ref)
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    let hdr = select_br_table_header(sel_val, *default_hdr, case_hdrs, node_idx)?;
                    act.pc = step_func_branch_target(
                        program,
                        hdr,
                        act.func_start,
                        act.proof_window,
                        node_idx,
                        header_to_end,
                        &mut act.loop_fuel,
                    )?;
                    FuncStepAction::Continue
                }
                Opcode::ConstDataLen => {
                    let seg = const_segs
                        .get(frame.in_a as usize)
                        .copied()
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    let seg_len = i64::try_from(seg.len)
                        .map_err(|_e| ExecError::InvalidOperandState(node_idx))?;
                    let slot = act
                        .values
                        .get_mut(rel_pc)
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    *slot = EvalValue::ScalarI64(seg_len);
                    act.pc += 1;
                    FuncStepAction::Continue
                }
                Opcode::ConstDataLoad => {
                    let idx_val = act
                        .values
                        .get(frame.in_b as usize)
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    let EvalValue::ScalarI64(idx_i64) = *idx_val else {
                        return Err(ExecError::InvalidOperandState(node_idx));
                    };
                    let loaded =
                        eval_const_data_load_tier0(program, const_segs, frame, node_idx, idx_i64)?;
                    let slot = act
                        .values
                        .get_mut(rel_pc)
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    *slot = loaded;
                    act.pc += 1;
                    FuncStepAction::Continue
                }
                Opcode::CallIndirect => {
                    let (table_id, index_node) = frame.decode_in_a_u16_pair();
                    let table = call_tables
                        .get(table_id as usize)
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    let idx_val = act
                        .values
                        .get(index_node as usize)
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    let EvalValue::ScalarI64(idx_i64) = *idx_val else {
                        return Err(ExecError::InvalidOperandState(node_idx));
                    };
                    let entry_count = u32::try_from(table.func_ids.len()).unwrap_or(u32::MAX);
                    let Ok(idx_usize) = usize::try_from(idx_i64) else {
                        return Err(ExecError::IndirectCallOutOfBounds {
                            node_idx,
                            table_id,
                            index: idx_i64,
                            entry_count,
                        });
                    };
                    let target_func_id = table.func_ids.get(idx_usize).copied().ok_or(
                        ExecError::IndirectCallOutOfBounds {
                            node_idx,
                            table_id,
                            index: idx_i64,
                            entry_count,
                        },
                    )?;
                    let callee = funcs
                        .get(target_func_id)
                        .copied()
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    let (arg0_raw, arg1_raw) = frame.decode_u16_pair();
                    let sentinel = u32::from(CALL_ARG_SENTINEL);
                    let mut args = [
                        EvalValue::Unused,
                        EvalValue::Unused,
                        EvalValue::Unused,
                        EvalValue::Unused,
                    ];
                    if arg0_raw != sentinel {
                        args[0] = act
                            .values
                            .get(arg0_raw as usize)
                            .cloned()
                            .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    }
                    if arg1_raw != sentinel {
                        args[1] = act
                            .values
                            .get(arg1_raw as usize)
                            .cloned()
                            .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    }
                    if let Some((raw_a, raw_b)) = act.pending_call_args.take() {
                        args[2] = act
                            .values
                            .get(raw_a as usize)
                            .cloned()
                            .ok_or(ExecError::InvalidOperandState(node_idx))?;
                        if raw_b != sentinel {
                            args[3] = act
                                .values
                                .get(raw_b as usize)
                                .cloned()
                                .ok_or(ExecError::InvalidOperandState(node_idx))?;
                        }
                    }
                    act.pc += 1;
                    let ret_dest_rel = callee.sig.ret_elem.map(|_| rel_pc);
                    FuncStepAction::PushCall {
                        target_func_id,
                        args,
                        arity: usize::from(callee.sig.arity),
                        ret_dest_rel,
                    }
                }
                Opcode::Return => {
                    let ret_val = if frame.in_a != 0 {
                        act.values
                            .get(frame.in_a as usize)
                            .cloned()
                            .ok_or(ExecError::InvalidOperandState(node_idx))?
                    } else {
                        EvalValue::Unused
                    };
                    FuncStepAction::ReturnVal(ret_val)
                }
                Opcode::CallArg => {
                    act.pending_call_args = Some((frame.in_a, frame.in_b));
                    act.pc += 1;
                    FuncStepAction::Continue
                }
                Opcode::Call => {
                    let target_func_id = frame.in_a as usize;
                    let callee = funcs
                        .get(target_func_id)
                        .copied()
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    let (arg0_raw, arg1_raw) = frame.decode_u16_pair();
                    let sentinel = u32::from(CALL_ARG_SENTINEL);
                    let mut args = [
                        EvalValue::Unused,
                        EvalValue::Unused,
                        EvalValue::Unused,
                        EvalValue::Unused,
                    ];
                    if arg0_raw != sentinel {
                        args[0] = act
                            .values
                            .get(arg0_raw as usize)
                            .cloned()
                            .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    }
                    if arg1_raw != sentinel {
                        args[1] = act
                            .values
                            .get(arg1_raw as usize)
                            .cloned()
                            .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    }
                    if let Some((raw_a, raw_b)) = act.pending_call_args.take() {
                        args[2] = act
                            .values
                            .get(raw_a as usize)
                            .cloned()
                            .ok_or(ExecError::InvalidOperandState(node_idx))?;
                        if raw_b != sentinel {
                            args[3] = act
                                .values
                                .get(raw_b as usize)
                                .cloned()
                                .ok_or(ExecError::InvalidOperandState(node_idx))?;
                        }
                    }
                    act.pc += 1;
                    let ret_dest_rel = callee.sig.ret_elem.map(|_| rel_pc);
                    FuncStepAction::PushCall {
                        target_func_id,
                        args,
                        arity: usize::from(callee.sig.arity),
                        ret_dest_rel,
                    }
                }
                Opcode::RegionNew => {
                    let slot_idx = frame.in_a as usize;
                    let len_val = act
                        .values
                        .get(frame.in_b as usize)
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    let EvalValue::ScalarI64(len_i64) = *len_val else {
                        return Err(ExecError::InvalidOperandState(node_idx));
                    };
                    let region = regions
                        .get_mut(slot_idx)
                        .and_then(Option::as_mut)
                        .ok_or(ExecError::RegionAllocationFailed { slot: frame.in_a })?;
                    if region.pinned {
                        return Err(ExecError::RegionAllocationFailed { slot: frame.in_a });
                    }
                    let Ok(new_len) = usize::try_from(len_i64) else {
                        return Err(ExecError::RegionAllocationFailed { slot: frame.in_a });
                    };
                    if new_len < region.min_len || new_len > region.max_len {
                        return Err(ExecError::RegionAllocationFailed { slot: frame.in_a });
                    }
                    region.storage.reset_zeroed(new_len, frame.in_a)?;
                    act.pc += 1;
                    FuncStepAction::Continue
                }
                Opcode::RegionGrow => {
                    let slot_idx = frame.in_a as usize;
                    let add_val = act
                        .values
                        .get(frame.in_b as usize)
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    let EvalValue::ScalarI64(add_i64) = *add_val else {
                        return Err(ExecError::InvalidOperandState(node_idx));
                    };
                    let region = regions
                        .get_mut(slot_idx)
                        .and_then(Option::as_mut)
                        .ok_or(ExecError::RegionAllocationFailed { slot: frame.in_a })?;
                    if region.pinned {
                        return Err(ExecError::RegionAllocationFailed { slot: frame.in_a });
                    }
                    let Ok(add_len) = usize::try_from(add_i64) else {
                        return Err(ExecError::RegionAllocationFailed { slot: frame.in_a });
                    };
                    let Some(new_len) = region.storage.len().checked_add(add_len) else {
                        return Err(ExecError::RegionAllocationFailed { slot: frame.in_a });
                    };
                    if new_len < region.min_len || new_len > region.max_len {
                        return Err(ExecError::RegionAllocationFailed { slot: frame.in_a });
                    }
                    region.storage.grow_zeroed(add_len, frame.in_a)?;
                    let new_len_i64 = i64::try_from(new_len)
                        .map_err(|_e| ExecError::RegionAllocationFailed { slot: frame.in_a })?;
                    let slot = act
                        .values
                        .get_mut(rel_pc)
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    *slot = EvalValue::ScalarI64(new_len_i64);
                    act.pc += 1;
                    FuncStepAction::Continue
                }
                Opcode::RegionLen => {
                    let slot_idx = frame.in_a as usize;
                    let region = regions
                        .get(slot_idx)
                        .and_then(Option::as_ref)
                        .ok_or(ExecError::RegionAllocationFailed { slot: frame.in_a })?;
                    let cur_len = i64::try_from(region.storage.len())
                        .map_err(|_e| ExecError::RegionAllocationFailed { slot: frame.in_a })?;
                    let slot = act
                        .values
                        .get_mut(rel_pc)
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    *slot = EvalValue::ScalarI64(cur_len);
                    act.pc += 1;
                    FuncStepAction::Continue
                }
                Opcode::RegionLoad => {
                    let slot_idx = frame.in_a as usize;
                    let idx_val = act
                        .values
                        .get(frame.in_b as usize)
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    let EvalValue::ScalarI64(idx_i64) = *idx_val else {
                        return Err(ExecError::InvalidOperandState(node_idx));
                    };
                    let region = regions
                        .get(slot_idx)
                        .and_then(Option::as_ref)
                        .ok_or(ExecError::RegionAllocationFailed { slot: frame.in_a })?;
                    let len = region.storage.len();
                    let Ok(idx_usize) = usize::try_from(idx_i64) else {
                        return Err(ExecError::RegionBoundsOutOfRange {
                            node_idx,
                            slot: frame.in_a,
                            index: idx_i64,
                            len,
                        });
                    };
                    let loaded = match &region.storage {
                        RegionStorage::U8(v) => v.get(idx_usize).copied().map(EvalValue::ScalarU8),
                        RegionStorage::I64(v) => {
                            v.get(idx_usize).copied().map(EvalValue::ScalarI64)
                        }
                        RegionStorage::F64(v) => v.get(idx_usize).copied().map(EvalValue::Scalar),
                        RegionStorage::BoolMask(v) => {
                            v.get(idx_usize).copied().map(EvalValue::ScalarMask)
                        }
                    }
                    .ok_or(ExecError::RegionBoundsOutOfRange {
                        node_idx,
                        slot: frame.in_a,
                        index: idx_i64,
                        len,
                    })?;
                    let slot = act
                        .values
                        .get_mut(rel_pc)
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    *slot = loaded;
                    act.pc += 1;
                    FuncStepAction::Continue
                }
                Opcode::RegionStore => {
                    let slot_idx = frame.in_a as usize;
                    let (idx_node, val_node) = frame.decode_u16_pair();
                    let idx_val = act
                        .values
                        .get(idx_node as usize)
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    let EvalValue::ScalarI64(idx_i64) = *idx_val else {
                        return Err(ExecError::InvalidOperandState(node_idx));
                    };
                    let val = act
                        .values
                        .get(val_node as usize)
                        .cloned()
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    let region = regions
                        .get_mut(slot_idx)
                        .and_then(Option::as_mut)
                        .ok_or(ExecError::RegionAllocationFailed { slot: frame.in_a })?;
                    let len = region.storage.len();
                    let Ok(idx_usize) = usize::try_from(idx_i64) else {
                        return Err(ExecError::RegionBoundsOutOfRange {
                            node_idx,
                            slot: frame.in_a,
                            index: idx_i64,
                            len,
                        });
                    };
                    match (&mut region.storage, val) {
                        (RegionStorage::U8(v), EvalValue::ScalarU8(b)) => {
                            let dst =
                                v.get_mut(idx_usize)
                                    .ok_or(ExecError::RegionBoundsOutOfRange {
                                        node_idx,
                                        slot: frame.in_a,
                                        index: idx_i64,
                                        len,
                                    })?;
                            *dst = b;
                        }
                        (RegionStorage::I64(v), EvalValue::ScalarI64(x)) => {
                            let dst =
                                v.get_mut(idx_usize)
                                    .ok_or(ExecError::RegionBoundsOutOfRange {
                                        node_idx,
                                        slot: frame.in_a,
                                        index: idx_i64,
                                        len,
                                    })?;
                            *dst = x;
                        }
                        (RegionStorage::F64(v), EvalValue::Scalar(x)) => {
                            let dst =
                                v.get_mut(idx_usize)
                                    .ok_or(ExecError::RegionBoundsOutOfRange {
                                        node_idx,
                                        slot: frame.in_a,
                                        index: idx_i64,
                                        len,
                                    })?;
                            *dst = x;
                        }
                        (RegionStorage::BoolMask(v), EvalValue::ScalarMask(b)) => {
                            let dst =
                                v.get_mut(idx_usize)
                                    .ok_or(ExecError::RegionBoundsOutOfRange {
                                        node_idx,
                                        slot: frame.in_a,
                                        index: idx_i64,
                                        len,
                                    })?;
                            *dst = b;
                        }
                        _ => return Err(ExecError::InvalidOperandState(node_idx)),
                    }
                    act.pc += 1;
                    FuncStepAction::Continue
                }
                Opcode::RegionFree | Opcode::RegionDrop => {
                    let slot_idx = frame.in_a as usize;
                    let region = regions
                        .get_mut(slot_idx)
                        .and_then(Option::as_mut)
                        .ok_or(ExecError::RegionAllocationFailed { slot: frame.in_a })?;
                    if region.pinned {
                        return Err(ExecError::RegionAllocationFailed { slot: frame.in_a });
                    }
                    region.storage.free_storage();
                    act.pc += 1;
                    FuncStepAction::Continue
                }
                Opcode::RegionLease | Opcode::RegionEndLease => {
                    act.pc += 1;
                    FuncStepAction::Continue
                }
                Opcode::RegionMove => {
                    move_tier0_region_storage(regions, frame.in_a, frame.in_b)?;
                    act.pc += 1;
                    FuncStepAction::Continue
                }
                Opcode::RegionColumn => {
                    let kernel_len = ensure_tier0_columnar_bounds(
                        act,
                        funcs,
                        func_columnar_slots,
                        regions,
                        node_idx,
                    )?;
                    let slot_idx = frame.in_a as usize;
                    let region = regions
                        .get(slot_idx)
                        .and_then(Option::as_ref)
                        .ok_or(ExecError::RegionAllocationFailed { slot: frame.in_a })?;
                    let loaded = match &region.storage {
                        RegionStorage::F64(v) => {
                            let sub =
                                v.get(..kernel_len)
                                    .ok_or(ExecError::RegionBoundsOutOfRange {
                                        node_idx,
                                        slot: frame.in_a,
                                        index: i64::try_from(kernel_len).unwrap_or(i64::MAX),
                                        len: v.len(),
                                    })?;
                            intermediate_bytes =
                                intermediate_bytes.saturating_add(kernel_len.saturating_mul(8));
                            EvalValue::ColumnF64(Cow::Owned(sub.to_vec()))
                        }
                        RegionStorage::BoolMask(v) => {
                            let sub =
                                v.get(..kernel_len)
                                    .ok_or(ExecError::RegionBoundsOutOfRange {
                                        node_idx,
                                        slot: frame.in_a,
                                        index: i64::try_from(kernel_len).unwrap_or(i64::MAX),
                                        len: v.len(),
                                    })?;
                            intermediate_bytes = intermediate_bytes.saturating_add(kernel_len);
                            EvalValue::ColumnMask(sub.to_vec())
                        }
                        _ => return Err(ExecError::InvalidOperandState(node_idx)),
                    };
                    let slot = act
                        .values
                        .get_mut(rel_pc)
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    *slot = loaded;
                    act.pc += 1;
                    FuncStepAction::Continue
                }
                Opcode::RegionColumnStore => {
                    let kernel_len = ensure_tier0_columnar_bounds(
                        act,
                        funcs,
                        func_columnar_slots,
                        regions,
                        node_idx,
                    )?;
                    let (slot_raw, _) = frame.decode_in_a_u16_pair();
                    let slot_idx = slot_raw as usize;
                    let val = act
                        .values
                        .get(frame.in_b as usize)
                        .cloned()
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    let region = regions
                        .get_mut(slot_idx)
                        .and_then(Option::as_mut)
                        .ok_or(ExecError::RegionAllocationFailed { slot: slot_raw })?;
                    match (&mut region.storage, val) {
                        (RegionStorage::F64(dst), EvalValue::ColumnF64(src)) => {
                            let len = dst.len();
                            if src.len() != kernel_len {
                                return Err(ExecError::RegionBoundsOutOfRange {
                                    node_idx,
                                    slot: slot_raw,
                                    index: i64::try_from(src.len()).unwrap_or(i64::MAX),
                                    len,
                                });
                            }
                            let dst_slice = dst.get_mut(..kernel_len).ok_or(
                                ExecError::RegionBoundsOutOfRange {
                                    node_idx,
                                    slot: slot_raw,
                                    index: i64::try_from(kernel_len).unwrap_or(i64::MAX),
                                    len,
                                },
                            )?;
                            dst_slice.copy_from_slice(&src);
                        }
                        (RegionStorage::BoolMask(dst), EvalValue::ColumnMask(src)) => {
                            let len = dst.len();
                            if src.len() != kernel_len {
                                return Err(ExecError::RegionBoundsOutOfRange {
                                    node_idx,
                                    slot: slot_raw,
                                    index: i64::try_from(src.len()).unwrap_or(i64::MAX),
                                    len,
                                });
                            }
                            let dst_slice = dst.get_mut(..kernel_len).ok_or(
                                ExecError::RegionBoundsOutOfRange {
                                    node_idx,
                                    slot: slot_raw,
                                    index: i64::try_from(kernel_len).unwrap_or(i64::MAX),
                                    len,
                                },
                            )?;
                            dst_slice.copy_from_slice(&src);
                        }
                        _ => return Err(ExecError::InvalidOperandState(node_idx)),
                    }
                    act.pc += 1;
                    FuncStepAction::Continue
                }
                Opcode::SysArgc
                | Opcode::SysArgv
                | Opcode::SysOpenAt
                | Opcode::SysRead
                | Opcode::SysWrite
                | Opcode::SysClose
                | Opcode::SysStat
                | Opcode::SysClockGettime
                | Opcode::SysExit
                | Opcode::SysSocket
                | Opcode::SysSetsockopt
                | Opcode::SysBind
                | Opcode::SysListen
                | Opcode::SysAccept
                | Opcode::SysConnect
                | Opcode::SysGetsockname
                | Opcode::SysSendTo
                | Opcode::SysRecvFrom
                | Opcode::SysEpollCreate
                | Opcode::SysEpollCtl
                | Opcode::SysEpollWait
                | Opcode::SysEventfd
                | Opcode::SysCpuCount => {
                    match eval_sys_op_tier0(
                        program,
                        frame,
                        node_idx,
                        &act.values,
                        regions,
                        &mut act.pending_call_args,
                        shared_runtime,
                    )? {
                        SysEvalOutcome::Value(v) => {
                            let slot = act
                                .values
                                .get_mut(rel_pc)
                                .ok_or(ExecError::InvalidOperandState(node_idx))?;
                            *slot = EvalValue::ScalarI64(v);
                            act.pc += 1;
                            FuncStepAction::Continue
                        }
                        SysEvalOutcome::Exit(code) => FuncStepAction::EarlyExit(code),
                        SysEvalOutcome::Terminated => FuncStepAction::Terminated,
                    }
                }
                Opcode::FfiBuf => {
                    let val = eval_ffi_buf_tier0(frame, node_idx, &act.values, regions)?;
                    let slot = act
                        .values
                        .get_mut(rel_pc)
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    *slot = val;
                    act.pc += 1;
                    FuncStepAction::Continue
                }
                Opcode::FfiCall => {
                    let val = eval_ffi_call_tier0(
                        frame,
                        node_idx,
                        &act.values,
                        regions,
                        &mut act.pending_call_args,
                        shared_runtime,
                        &mut ffi_conn,
                    )?;
                    let slot = act
                        .values
                        .get_mut(rel_pc)
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    *slot = val;
                    act.pc += 1;
                    FuncStepAction::Continue
                }
                Opcode::ChanSend
                | Opcode::ChanTrySend
                | Opcode::ChanRecv
                | Opcode::ChanTryRecv
                | Opcode::ChanRecvVal
                | Opcode::ChanClose
                | Opcode::ChanBindEventfd => {
                    match eval_chan_op_tier0(
                        frame,
                        node_idx,
                        &act.values,
                        regions,
                        shared_runtime,
                        &mut last_chan_val,
                    )? {
                        ChanEvalOutcome::Value(v) => {
                            let slot = act
                                .values
                                .get_mut(rel_pc)
                                .ok_or(ExecError::InvalidOperandState(node_idx))?;
                            *slot = EvalValue::ScalarI64(v);
                            act.pc += 1;
                            FuncStepAction::Continue
                        }
                        ChanEvalOutcome::Terminated => FuncStepAction::Terminated,
                    }
                }
                Opcode::TaskSpawn => {
                    let sentinel = u32::from(CALL_ARG_SENTINEL);
                    let target_id = frame.in_a as usize;
                    let (arg0_raw, arg1_raw) = frame.decode_u16_pair();
                    let pending = act.pending_call_args.take();
                    let mut raw_args = [sentinel; 4];
                    raw_args[0] = arg0_raw;
                    raw_args[1] = arg1_raw;
                    if let Some((a2, a3)) = pending {
                        raw_args[2] = a2;
                        raw_args[3] = a3;
                    }
                    let mut i64_args = [0i64; 4];
                    let mut arity = 0usize;
                    for (i, &r) in raw_args.iter().enumerate() {
                        if r == sentinel {
                            break;
                        }
                        let EvalValue::ScalarI64(v) = *act
                            .values
                            .get(r as usize)
                            .ok_or(ExecError::InvalidOperandState(node_idx))?
                        else {
                            return Err(ExecError::InvalidOperandState(node_idx));
                        };
                        if let Some(dst) = i64_args.get_mut(i) {
                            *dst = v;
                        }
                        arity += 1;
                    }
                    let handle = shared_runtime.spawn_task(compiled, target_id, i64_args, arity);
                    let slot = act
                        .values
                        .get_mut(rel_pc)
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    *slot = EvalValue::ScalarI64(handle);
                    act.pc += 1;
                    FuncStepAction::Continue
                }
                Opcode::TaskJoin => {
                    let EvalValue::ScalarI64(handle) = *act
                        .values
                        .get(frame.in_a as usize)
                        .ok_or(ExecError::InvalidOperandState(node_idx))?
                    else {
                        return Err(ExecError::InvalidOperandState(node_idx));
                    };
                    match shared_runtime.join_task(handle, task_self) {
                        ChanEvalOutcome::Value(v) => {
                            let slot = act
                                .values
                                .get_mut(rel_pc)
                                .ok_or(ExecError::InvalidOperandState(node_idx))?;
                            *slot = EvalValue::ScalarI64(v);
                            act.pc += 1;
                            FuncStepAction::Continue
                        }
                        ChanEvalOutcome::Terminated => FuncStepAction::Terminated,
                    }
                }
                Opcode::TaskSelf => {
                    let slot = act
                        .values
                        .get_mut(rel_pc)
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    *slot = EvalValue::ScalarI64(task_self);
                    act.pc += 1;
                    FuncStepAction::Continue
                }
                Opcode::Func => return Err(ExecError::InvalidOperandState(node_idx)),
                _ => {
                    let val = eval_node_tier0(
                        program,
                        frame,
                        node_idx,
                        inputs,
                        &act.values,
                        act.proof_window,
                        &mut intermediate_bytes,
                    )?;
                    let slot = act
                        .values
                        .get_mut(rel_pc)
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    *slot = val;
                    act.pc += 1;
                    FuncStepAction::Continue
                }
            }
        };

        match action {
            FuncStepAction::Continue => {}
            FuncStepAction::PushCall {
                target_func_id,
                args,
                arity,
                ret_dest_rel,
            } => {
                let callee = funcs
                    .get(target_func_id)
                    .copied()
                    .ok_or(ExecError::InvalidOperandState(0))?;
                push_frame(
                    callee,
                    args,
                    arity,
                    ret_dest_rel,
                    &mut call_stack,
                    &mut live_call_depth,
                    &mut live_stack_units,
                )?;
            }
            FuncStepAction::ReturnVal(ret_val) => {
                let popped = call_stack.pop().ok_or(ExecError::InvalidOperandState(0))?;
                live_call_depth = live_call_depth.saturating_sub(1);
                live_stack_units = live_stack_units.saturating_sub(popped.frame_units);
                if let Some(caller) = call_stack.last_mut() {
                    if let Some(dest_rel) = popped.return_dest_rel {
                        let slot = caller
                            .values
                            .get_mut(dest_rel)
                            .ok_or(ExecError::InvalidOperandState(0))?;
                        *slot = ret_val;
                    }
                } else {
                    entry_result = Some(ret_val);
                    break;
                }
            }
            FuncStepAction::EarlyExit(code) => {
                return Ok(Tier0ThreadOutcome::EarlyExit(code));
            }
            FuncStepAction::Terminated => {
                return Ok(Tier0ThreadOutcome::Terminated);
            }
        }
    }

    let final_val = entry_result
        .map(EvalValue::into_owned)
        .unwrap_or(EvalValue::Unused);
    Ok(Tier0ThreadOutcome::Returned(final_val, intermediate_bytes))
}

fn ensure_tier0_columnar_bounds(
    act: &mut Tier0Activation<'_>,
    funcs: &[Tier0FuncMeta],
    func_columnar_slots: &[Vec<(u16, u32)>],
    regions: &[Option<Tier0Region>; MAX_REGION_SLOTS],
    node_idx: u32,
) -> Result<usize, ExecError> {
    if let Some(len) = act.columnar_len {
        return Ok(len);
    }
    let meta = funcs
        .get(act.func_id)
        .copied()
        .ok_or(ExecError::InvalidOperandState(node_idx))?;
    let slots = func_columnar_slots
        .get(act.func_id)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let &(first_slot, first_node) = slots
        .first()
        .ok_or(ExecError::InvalidOperandState(node_idx))?;
    let first_region = regions
        .get(usize::from(first_slot))
        .and_then(Option::as_ref)
        .ok_or(ExecError::RegionAllocationFailed {
            slot: u32::from(first_slot),
        })?;
    let first_len = first_region.storage.len();

    let kernel_len = if meta.columnar_len_key == CALL_ARG_SENTINEL {
        for &(slot, err_node) in slots.get(1..).unwrap_or(&[]) {
            let reg = regions
                .get(usize::from(slot))
                .and_then(Option::as_ref)
                .ok_or(ExecError::RegionAllocationFailed {
                    slot: u32::from(slot),
                })?;
            let rlen = reg.storage.len();
            if rlen != first_len {
                return Err(ExecError::RegionBoundsOutOfRange {
                    node_idx: err_node,
                    slot: u32::from(slot),
                    index: i64::try_from(first_len).unwrap_or(i64::MAX),
                    len: rlen,
                });
            }
        }
        first_len
    } else {
        let len_val = act
            .values
            .get(usize::from(meta.columnar_len_key))
            .ok_or(ExecError::InvalidOperandState(node_idx))?;
        let EvalValue::ScalarI64(n_i64) = *len_val else {
            return Err(ExecError::InvalidOperandState(node_idx));
        };
        let Ok(n_usize) = usize::try_from(n_i64) else {
            return Err(ExecError::RegionBoundsOutOfRange {
                node_idx: first_node,
                slot: u32::from(first_slot),
                index: n_i64,
                len: first_len,
            });
        };
        for &(slot, err_node) in slots {
            let reg = regions
                .get(usize::from(slot))
                .and_then(Option::as_ref)
                .ok_or(ExecError::RegionAllocationFailed {
                    slot: u32::from(slot),
                })?;
            let rlen = reg.storage.len();
            if n_usize > rlen {
                return Err(ExecError::RegionBoundsOutOfRange {
                    node_idx: err_node,
                    slot: u32::from(slot),
                    index: n_i64,
                    len: rlen,
                });
            }
        }
        n_usize
    };

    act.columnar_len = Some(kernel_len);
    Ok(kernel_len)
}

fn step_func_branch_target(
    program: &RulProgram,
    hdr: usize,
    func_start: usize,
    proof_window: (u32, u32),
    branch_node: u32,
    header_to_end: &[usize],
    loop_fuel: &mut [u32],
) -> Result<usize, ExecError> {
    let hdr_frame = program
        .nodes
        .get(hdr)
        .ok_or(ExecError::InvalidOperandState(branch_node))?;
    if hdr_frame.opcode == Opcode::Loop {
        if hdr_frame.proof_idx > 0 {
            let proof = resolve_windowed_proof(program, proof_window, hdr_frame.proof_idx)
                .ok_or(ExecError::InvalidOperandState(branch_node))?;
            let rel_hdr = hdr
                .checked_sub(func_start)
                .ok_or(ExecError::InvalidOperandState(branch_node))?;
            let fuel_slot = loop_fuel
                .get_mut(rel_hdr)
                .ok_or(ExecError::InvalidOperandState(branch_node))?;
            if *fuel_slot == 0 {
                return Err(ExecError::LoopBoundExceeded {
                    loop_node: u32::try_from(hdr).unwrap_or(u32::MAX),
                    limit: proof.bound_hi,
                });
            }
            *fuel_slot -= 1;
        }
        Ok(hdr + 1)
    } else {
        let end_pc = header_to_end
            .get(hdr)
            .copied()
            .ok_or(ExecError::InvalidOperandState(branch_node))?;
        Ok(end_pc + 1)
    }
}

#[cfg(test)]
pub(crate) fn eval_structured_tier0_unverified_for_test(
    program: &RulProgram,
    inputs: &[&[f64]],
) -> Result<RuntimeValue, ExecError> {
    let (values, _intermediate_bytes, _output_bytes) = eval_structured_tier0(program, inputs, &[])?;
    let out_eval = values
        .get(program.output_node as usize)
        .cloned()
        .ok_or(ExecError::InvalidOperandState(program.output_node))?;
    out_eval.into_runtime_value(program.output_node)
}

fn eval_structured_tier0<'a>(
    program: &RulProgram,
    inputs: &[&'a [f64]],
    input_bytes: &[u8],
) -> Result<StructuredTier0Output<'a>, ExecError> {
    let io_env = Tier0IoEnv::default();
    let fd_table = Arc::new(Tier0FdTable::new(&io_env, false));
    let (vals, inter, out_bytes, _early_exit) =
        eval_structured_tier0_with_io(program, inputs, input_bytes, &fd_table)?;
    Ok((vals, inter, out_bytes))
}

#[expect(
    clippy::too_many_lines,
    reason = "single-function structured control-flow and declared-region reference interpreter"
)]
fn eval_structured_tier0_with_io<'a>(
    program: &RulProgram,
    inputs: &[&'a [f64]],
    input_bytes: &[u8],
    fd_table: &Arc<Tier0FdTable>,
) -> Result<StructuredTier0WithIoOutput<'a>, ExecError> {
    if program.has_functions() {
        return eval_functions_tier0(program, inputs, input_bytes, fd_table);
    }
    let (mut regions, output_region_slot) = init_tier0_regions(program, input_bytes)?;
    let shared_runtime = Arc::new(Tier0SharedRuntime::from_program(
        program,
        Arc::clone(fd_table),
    ));
    let mut last_chan_val: i64 = 0;
    let Tier0ConstTables {
        const_segs,
        br_tables,
        call_tables: _,
    } = scan_tier0_const_tables(program)?;

    let n = program.nodes.len();
    let mut if_to_else: Vec<Option<usize>> = vec![None; n];
    let mut else_to_if: Vec<usize> = vec![0; n];
    let mut header_to_end: Vec<usize> = vec![0; n];
    let mut br_target_header: Vec<usize> = vec![0; n];
    let mut br_table_targets: Vec<Option<(usize, Vec<usize>)>> = vec![None; n];
    let mut stack: Vec<usize> = Vec::new();

    for (idx, frame) in program.nodes.iter().enumerate() {
        let node_idx = u32::try_from(idx).unwrap_or(u32::MAX);
        match frame.opcode {
            Opcode::Block | Opcode::Loop | Opcode::If => {
                stack.push(idx);
            }
            Opcode::Else => {
                let if_hdr = stack
                    .last()
                    .copied()
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                if let Some(slot) = if_to_else.get_mut(if_hdr) {
                    *slot = Some(idx);
                }
                if let Some(slot) = else_to_if.get_mut(idx) {
                    *slot = if_hdr;
                }
            }
            Opcode::End => {
                let hdr = stack
                    .pop()
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                if let Some(slot) = header_to_end.get_mut(hdr) {
                    *slot = idx;
                }
            }
            Opcode::Br => {
                let depth = frame.in_a as usize;
                let target_pos = stack
                    .len()
                    .checked_sub(1 + depth)
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                let hdr = stack
                    .get(target_pos)
                    .copied()
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                if let Some(slot) = br_target_header.get_mut(idx) {
                    *slot = hdr;
                }
            }
            Opcode::BrIf => {
                let depth = frame.in_b as usize;
                let target_pos = stack
                    .len()
                    .checked_sub(1 + depth)
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                let hdr = stack
                    .get(target_pos)
                    .copied()
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                if let Some(slot) = br_target_header.get_mut(idx) {
                    *slot = hdr;
                }
            }
            Opcode::BrTable => {
                let spec = br_tables
                    .get(frame.in_b as usize)
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                let def_pos = stack
                    .len()
                    .checked_sub(1 + spec.default_depth)
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                let default_hdr = stack
                    .get(def_pos)
                    .copied()
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                let mut case_hdrs = Vec::with_capacity(spec.case_depths.len());
                for &d in &spec.case_depths {
                    let pos = stack
                        .len()
                        .checked_sub(1 + d)
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    let hdr = stack
                        .get(pos)
                        .copied()
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    case_hdrs.push(hdr);
                }
                if let Some(slot) = br_table_targets.get_mut(idx) {
                    *slot = Some((default_hdr, case_hdrs));
                }
            }
            _ => {}
        }
    }

    let mut values: Vec<EvalValue<'a>> = vec![EvalValue::Unused; n];
    let mut locals: [EvalValue<'a>; 64] = std::array::from_fn(|_i| EvalValue::Unused);
    let mut arena_state: Vec<Cow<'a, [f64]>> = inputs.iter().map(|&s| Cow::Borrowed(s)).collect();
    let mut loop_fuel: Vec<u32> = vec![0; n];
    let mut pending_call_args: Option<(u32, u32)> = None;
    let mut ffi_conn: Option<Tier0FfiConn> = None;
    let mut intermediate_bytes = 0usize;
    let mut pc = 0usize;

    while pc < n {
        let node_idx = u32::try_from(pc).unwrap_or(u32::MAX);
        let frame = program
            .nodes
            .get(pc)
            .ok_or(ExecError::InvalidOperandState(node_idx))?;

        match frame.opcode {
            Opcode::ArenaInput => {
                let col = arena_state
                    .get(frame.in_a as usize)
                    .cloned()
                    .ok_or(ExecError::MissingArenaInput(frame.in_a))?;
                let slot = values
                    .get_mut(pc)
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                *slot = EvalValue::ColumnF64(col);
                pc += 1;
            }
            Opcode::ArenaMutate => {
                let src = values
                    .get(frame.in_b as usize)
                    .cloned()
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                if let EvalValue::ColumnF64(ref col) = src {
                    let arena_slot = arena_state
                        .get_mut(frame.in_a as usize)
                        .ok_or(ExecError::MissingArenaInput(frame.in_a))?;
                    *arena_slot = col.clone();
                }
                let slot = values
                    .get_mut(pc)
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                *slot = src;
                pc += 1;
            }
            Opcode::ConstI64 => {
                let slot = values
                    .get_mut(pc)
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                *slot = EvalValue::ScalarI64(frame.decode_const_i64());
                pc += 1;
            }
            Opcode::LocalGet => {
                let val = locals
                    .get(frame.in_a as usize)
                    .cloned()
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                if matches!(val, EvalValue::Unused) {
                    return Err(ExecError::InvalidOperandState(node_idx));
                }
                let slot = values
                    .get_mut(pc)
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                *slot = val;
                pc += 1;
            }
            Opcode::LocalSet => {
                let val = values
                    .get(frame.in_b as usize)
                    .cloned()
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                let local_slot = locals
                    .get_mut(frame.in_a as usize)
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                *local_slot = val.clone();
                let node_slot = values
                    .get_mut(pc)
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                *node_slot = val;
                pc += 1;
            }
            Opcode::Block => {
                pc += 1;
            }
            Opcode::Loop => {
                if frame.proof_idx > 0 {
                    let proof = program
                        .proofs
                        .get(usize::from(frame.proof_idx - 1))
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    let fuel_slot = loop_fuel
                        .get_mut(pc)
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    *fuel_slot = proof.bound_hi;
                }
                pc += 1;
            }
            Opcode::If => {
                let cond_val = values
                    .get(frame.in_a as usize)
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                let EvalValue::ScalarMask(cond_bool) = *cond_val else {
                    return Err(ExecError::InvalidOperandState(node_idx));
                };
                if cond_bool {
                    pc += 1;
                } else if let Some(else_pc) = if_to_else.get(pc).copied().flatten() {
                    pc = else_pc + 1;
                } else {
                    let end_pc = header_to_end
                        .get(pc)
                        .copied()
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    pc = end_pc + 1;
                }
            }
            Opcode::Else => {
                let if_hdr = else_to_if
                    .get(pc)
                    .copied()
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                let end_pc = header_to_end
                    .get(if_hdr)
                    .copied()
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                if frame.in_b != 0 {
                    let then_val = values
                        .get(frame.in_a as usize)
                        .cloned()
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    let end_slot = values
                        .get_mut(end_pc)
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    *end_slot = then_val;
                }
                pc = end_pc + 1;
            }
            Opcode::End => {
                if frame.in_b != 0 {
                    let res_val = values
                        .get(frame.in_a as usize)
                        .cloned()
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    let end_slot = values
                        .get_mut(pc)
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    *end_slot = res_val;
                }
                pc += 1;
            }
            Opcode::Br => {
                let hdr = br_target_header
                    .get(pc)
                    .copied()
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                pc = step_branch_target(program, hdr, node_idx, &header_to_end, &mut loop_fuel)?;
            }
            Opcode::BrIf => {
                let cond_val = values
                    .get(frame.in_a as usize)
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                let EvalValue::ScalarMask(cond_bool) = *cond_val else {
                    return Err(ExecError::InvalidOperandState(node_idx));
                };
                if cond_bool {
                    let hdr = br_target_header
                        .get(pc)
                        .copied()
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    pc =
                        step_branch_target(program, hdr, node_idx, &header_to_end, &mut loop_fuel)?;
                } else {
                    pc += 1;
                }
            }
            Opcode::BrTable => {
                let sel_val = values
                    .get(frame.in_a as usize)
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                let (default_hdr, case_hdrs) = br_table_targets
                    .get(pc)
                    .and_then(Option::as_ref)
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                let hdr = select_br_table_header(sel_val, *default_hdr, case_hdrs, node_idx)?;
                pc = step_branch_target(program, hdr, node_idx, &header_to_end, &mut loop_fuel)?;
            }
            Opcode::ConstDataLen => {
                let seg = const_segs
                    .get(frame.in_a as usize)
                    .copied()
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                let seg_len = i64::try_from(seg.len)
                    .map_err(|_e| ExecError::InvalidOperandState(node_idx))?;
                let slot = values
                    .get_mut(pc)
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                *slot = EvalValue::ScalarI64(seg_len);
                pc += 1;
            }
            Opcode::ConstDataLoad => {
                let idx_val = values
                    .get(frame.in_b as usize)
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                let EvalValue::ScalarI64(idx_i64) = *idx_val else {
                    return Err(ExecError::InvalidOperandState(node_idx));
                };
                let loaded =
                    eval_const_data_load_tier0(program, &const_segs, frame, node_idx, idx_i64)?;
                let slot = values
                    .get_mut(pc)
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                *slot = loaded;
                pc += 1;
            }
            Opcode::RegionNew => {
                let slot_idx = frame.in_a as usize;
                let len_val = values
                    .get(frame.in_b as usize)
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                let EvalValue::ScalarI64(len_i64) = *len_val else {
                    return Err(ExecError::InvalidOperandState(node_idx));
                };
                let region = regions
                    .get_mut(slot_idx)
                    .and_then(Option::as_mut)
                    .ok_or(ExecError::RegionAllocationFailed { slot: frame.in_a })?;
                let Ok(new_len) = usize::try_from(len_i64) else {
                    return Err(ExecError::RegionAllocationFailed { slot: frame.in_a });
                };
                if new_len < region.min_len || new_len > region.max_len {
                    return Err(ExecError::RegionAllocationFailed { slot: frame.in_a });
                }
                region.storage.reset_zeroed(new_len, frame.in_a)?;
                pc += 1;
            }
            Opcode::RegionGrow => {
                let slot_idx = frame.in_a as usize;
                let add_val = values
                    .get(frame.in_b as usize)
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                let EvalValue::ScalarI64(add_i64) = *add_val else {
                    return Err(ExecError::InvalidOperandState(node_idx));
                };
                let region = regions
                    .get_mut(slot_idx)
                    .and_then(Option::as_mut)
                    .ok_or(ExecError::RegionAllocationFailed { slot: frame.in_a })?;
                let Ok(add_len) = usize::try_from(add_i64) else {
                    return Err(ExecError::RegionAllocationFailed { slot: frame.in_a });
                };
                let Some(new_len) = region.storage.len().checked_add(add_len) else {
                    return Err(ExecError::RegionAllocationFailed { slot: frame.in_a });
                };
                if new_len < region.min_len || new_len > region.max_len {
                    return Err(ExecError::RegionAllocationFailed { slot: frame.in_a });
                }
                region.storage.grow_zeroed(add_len, frame.in_a)?;
                let new_len_i64 = i64::try_from(new_len)
                    .map_err(|_e| ExecError::RegionAllocationFailed { slot: frame.in_a })?;
                let slot = values
                    .get_mut(pc)
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                *slot = EvalValue::ScalarI64(new_len_i64);
                pc += 1;
            }
            Opcode::RegionLen => {
                let slot_idx = frame.in_a as usize;
                let region = regions
                    .get(slot_idx)
                    .and_then(Option::as_ref)
                    .ok_or(ExecError::RegionAllocationFailed { slot: frame.in_a })?;
                let cur_len = i64::try_from(region.storage.len())
                    .map_err(|_e| ExecError::RegionAllocationFailed { slot: frame.in_a })?;
                let slot = values
                    .get_mut(pc)
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                *slot = EvalValue::ScalarI64(cur_len);
                pc += 1;
            }
            Opcode::RegionLoad => {
                let slot_idx = frame.in_a as usize;
                let idx_val = values
                    .get(frame.in_b as usize)
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                let EvalValue::ScalarI64(idx_i64) = *idx_val else {
                    return Err(ExecError::InvalidOperandState(node_idx));
                };
                let region = regions
                    .get(slot_idx)
                    .and_then(Option::as_ref)
                    .ok_or(ExecError::RegionAllocationFailed { slot: frame.in_a })?;
                let len = region.storage.len();
                let Ok(idx_usize) = usize::try_from(idx_i64) else {
                    return Err(ExecError::RegionBoundsOutOfRange {
                        node_idx,
                        slot: frame.in_a,
                        index: idx_i64,
                        len,
                    });
                };
                let loaded = match &region.storage {
                    RegionStorage::U8(v) => v.get(idx_usize).copied().map(EvalValue::ScalarU8),
                    RegionStorage::I64(v) => v.get(idx_usize).copied().map(EvalValue::ScalarI64),
                    RegionStorage::F64(v) => v.get(idx_usize).copied().map(EvalValue::Scalar),
                    RegionStorage::BoolMask(v) => {
                        v.get(idx_usize).copied().map(EvalValue::ScalarMask)
                    }
                }
                .ok_or(ExecError::RegionBoundsOutOfRange {
                    node_idx,
                    slot: frame.in_a,
                    index: idx_i64,
                    len,
                })?;
                let slot = values
                    .get_mut(pc)
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                *slot = loaded;
                pc += 1;
            }
            Opcode::RegionStore => {
                let slot_idx = frame.in_a as usize;
                let (idx_node, val_node) = frame.decode_u16_pair();
                let idx_val = values
                    .get(idx_node as usize)
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                let EvalValue::ScalarI64(idx_i64) = *idx_val else {
                    return Err(ExecError::InvalidOperandState(node_idx));
                };
                let store_val = values
                    .get(val_node as usize)
                    .cloned()
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                let region = regions
                    .get_mut(slot_idx)
                    .and_then(Option::as_mut)
                    .ok_or(ExecError::RegionAllocationFailed { slot: frame.in_a })?;
                let len = region.storage.len();
                let Ok(idx_usize) = usize::try_from(idx_i64) else {
                    return Err(ExecError::RegionBoundsOutOfRange {
                        node_idx,
                        slot: frame.in_a,
                        index: idx_i64,
                        len,
                    });
                };
                match (&mut region.storage, store_val) {
                    (RegionStorage::U8(v), EvalValue::ScalarU8(b)) => {
                        let dst =
                            v.get_mut(idx_usize)
                                .ok_or(ExecError::RegionBoundsOutOfRange {
                                    node_idx,
                                    slot: frame.in_a,
                                    index: idx_i64,
                                    len,
                                })?;
                        *dst = b;
                    }
                    (RegionStorage::I64(v), EvalValue::ScalarI64(x)) => {
                        let dst =
                            v.get_mut(idx_usize)
                                .ok_or(ExecError::RegionBoundsOutOfRange {
                                    node_idx,
                                    slot: frame.in_a,
                                    index: idx_i64,
                                    len,
                                })?;
                        *dst = x;
                    }
                    (RegionStorage::F64(v), EvalValue::Scalar(x)) => {
                        let dst =
                            v.get_mut(idx_usize)
                                .ok_or(ExecError::RegionBoundsOutOfRange {
                                    node_idx,
                                    slot: frame.in_a,
                                    index: idx_i64,
                                    len,
                                })?;
                        *dst = x;
                    }
                    (RegionStorage::BoolMask(v), EvalValue::ScalarMask(b)) => {
                        let dst =
                            v.get_mut(idx_usize)
                                .ok_or(ExecError::RegionBoundsOutOfRange {
                                    node_idx,
                                    slot: frame.in_a,
                                    index: idx_i64,
                                    len,
                                })?;
                        *dst = b;
                    }
                    _ => return Err(ExecError::InvalidOperandState(node_idx)),
                }
                pc += 1;
            }
            Opcode::RegionFree | Opcode::RegionDrop => {
                let slot_idx = frame.in_a as usize;
                let region = regions
                    .get_mut(slot_idx)
                    .and_then(Option::as_mut)
                    .ok_or(ExecError::RegionAllocationFailed { slot: frame.in_a })?;
                region.storage.free_storage();
                pc += 1;
            }
            Opcode::RegionLease | Opcode::RegionEndLease => {
                pc += 1;
            }
            Opcode::RegionMove => {
                move_tier0_region_storage(&mut regions, frame.in_a, frame.in_b)?;
                pc += 1;
            }
            Opcode::CallArg => {
                pending_call_args = Some((frame.in_a, frame.in_b));
                pc += 1;
            }
            Opcode::SysArgc
            | Opcode::SysArgv
            | Opcode::SysOpenAt
            | Opcode::SysRead
            | Opcode::SysWrite
            | Opcode::SysClose
            | Opcode::SysStat
            | Opcode::SysClockGettime
            | Opcode::SysExit
            | Opcode::SysSocket
            | Opcode::SysSetsockopt
            | Opcode::SysBind
            | Opcode::SysListen
            | Opcode::SysAccept
            | Opcode::SysConnect
            | Opcode::SysGetsockname
            | Opcode::SysSendTo
            | Opcode::SysRecvFrom
            | Opcode::SysEpollCreate
            | Opcode::SysEpollCtl
            | Opcode::SysEpollWait
            | Opcode::SysEventfd
            | Opcode::SysCpuCount => {
                match eval_sys_op_tier0(
                    program,
                    frame,
                    node_idx,
                    &values,
                    &mut regions,
                    &mut pending_call_args,
                    &shared_runtime,
                )? {
                    SysEvalOutcome::Value(v) => {
                        let slot = values
                            .get_mut(pc)
                            .ok_or(ExecError::InvalidOperandState(node_idx))?;
                        *slot = EvalValue::ScalarI64(v);
                        pc += 1;
                    }
                    SysEvalOutcome::Exit(code) => {
                        return Ok((values, intermediate_bytes, None, Some(code)));
                    }
                    SysEvalOutcome::Terminated => {
                        return Ok((values, intermediate_bytes, None, Some(0)));
                    }
                }
            }
            Opcode::FfiBuf => {
                let val = eval_ffi_buf_tier0(frame, node_idx, &values, &regions)?;
                let slot = values
                    .get_mut(pc)
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                *slot = val;
                pc += 1;
            }
            Opcode::FfiCall => {
                let val = eval_ffi_call_tier0(
                    frame,
                    node_idx,
                    &values,
                    &mut regions,
                    &mut pending_call_args,
                    &shared_runtime,
                    &mut ffi_conn,
                )?;
                let slot = values
                    .get_mut(pc)
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                *slot = val;
                pc += 1;
            }
            Opcode::ChanSend
            | Opcode::ChanTrySend
            | Opcode::ChanRecv
            | Opcode::ChanTryRecv
            | Opcode::ChanRecvVal
            | Opcode::ChanClose
            | Opcode::ChanBindEventfd => {
                match eval_chan_op_tier0(
                    frame,
                    node_idx,
                    &values,
                    &mut regions,
                    &shared_runtime,
                    &mut last_chan_val,
                )? {
                    ChanEvalOutcome::Value(v) => {
                        let slot = values
                            .get_mut(pc)
                            .ok_or(ExecError::InvalidOperandState(node_idx))?;
                        *slot = EvalValue::ScalarI64(v);
                        pc += 1;
                    }
                    ChanEvalOutcome::Terminated => {
                        return Ok((values, intermediate_bytes, None, Some(0)));
                    }
                }
            }
            Opcode::TaskJoin => {
                let EvalValue::ScalarI64(handle) = *values
                    .get(frame.in_a as usize)
                    .ok_or(ExecError::InvalidOperandState(node_idx))?
                else {
                    return Err(ExecError::InvalidOperandState(node_idx));
                };
                match shared_runtime.join_task(handle, 0) {
                    ChanEvalOutcome::Value(v) => {
                        let slot = values
                            .get_mut(pc)
                            .ok_or(ExecError::InvalidOperandState(node_idx))?;
                        *slot = EvalValue::ScalarI64(v);
                        pc += 1;
                    }
                    ChanEvalOutcome::Terminated => {
                        return Ok((values, intermediate_bytes, None, Some(0)));
                    }
                }
            }
            Opcode::TaskSelf => {
                let slot = values
                    .get_mut(pc)
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                *slot = EvalValue::ScalarI64(0);
                pc += 1;
            }
            _ => {
                let val = eval_node_tier0(
                    program,
                    frame,
                    node_idx,
                    inputs,
                    &values,
                    default_proof_window(program),
                    &mut intermediate_bytes,
                )?;
                let slot = values
                    .get_mut(pc)
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                *slot = val;
                pc += 1;
            }
        }
    }

    let output_bytes = take_output_region_bytes(&mut regions, output_region_slot);

    Ok((values, intermediate_bytes, output_bytes, None))
}

fn step_branch_target(
    program: &RulProgram,
    hdr: usize,
    branch_node: u32,
    header_to_end: &[usize],
    loop_fuel: &mut [u32],
) -> Result<usize, ExecError> {
    let hdr_frame = program
        .nodes
        .get(hdr)
        .ok_or(ExecError::InvalidOperandState(branch_node))?;
    if hdr_frame.opcode == Opcode::Loop {
        if hdr_frame.proof_idx > 0 {
            let proof = program
                .proofs
                .get(usize::from(hdr_frame.proof_idx - 1))
                .ok_or(ExecError::InvalidOperandState(branch_node))?;
            let fuel_slot = loop_fuel
                .get_mut(hdr)
                .ok_or(ExecError::InvalidOperandState(branch_node))?;
            if *fuel_slot == 0 {
                return Err(ExecError::LoopBoundExceeded {
                    loop_node: u32::try_from(hdr).unwrap_or(u32::MAX),
                    limit: proof.bound_hi,
                });
            }
            *fuel_slot -= 1;
        }
        Ok(hdr + 1)
    } else {
        let end_pc = header_to_end
            .get(hdr)
            .copied()
            .ok_or(ExecError::InvalidOperandState(branch_node))?;
        Ok(end_pc + 1)
    }
}

fn default_proof_window(program: &RulProgram) -> (u32, u32) {
    let proof_count = u32::try_from(program.proofs.len()).unwrap_or(u32::MAX);
    (0, proof_count.min(255))
}

fn resolve_windowed_proof(
    program: &RulProgram,
    proof_window: (u32, u32),
    proof_idx: u8,
) -> Option<&ProofEntry> {
    let proof_count = u32::try_from(program.proofs.len()).unwrap_or(u32::MAX);
    let abs_idx =
        resolve_func_proof_table_index(proof_window.0, proof_window.1, proof_count, proof_idx)?;
    program.proofs.get(abs_idx)
}

fn eval_node_tier0<'a>(
    program: &RulProgram,
    frame: &NodeFrame,
    node_idx: u32,
    inputs: &[&'a [f64]],
    values: &[EvalValue<'a>],
    proof_window: (u32, u32),
    intermediate_bytes: &mut usize,
) -> Result<EvalValue<'a>, ExecError> {
    match frame.opcode {
        Opcode::ArenaInput => {
            // Zero-copy borrow of the input arena slice!
            let slice = inputs
                .get(frame.in_a as usize)
                .copied()
                .ok_or(ExecError::MissingArenaInput(frame.in_a))?;
            Ok(EvalValue::ColumnF64(Cow::Borrowed(slice)))
        }
        Opcode::ConstF64 => Ok(EvalValue::Scalar(frame.decode_const_f64())),
        Opcode::ConstI64 => Ok(EvalValue::ScalarI64(frame.decode_const_i64())),
        Opcode::ArenaSlice => {
            let proof = resolve_windowed_proof(program, proof_window, frame.proof_idx)
                .ok_or(ExecError::InvalidOperandState(node_idx))?;
            let src = values
                .get(frame.in_a as usize)
                .ok_or(ExecError::InvalidOperandState(node_idx))?;
            match src {
                EvalValue::ColumnF64(Cow::Borrowed(col)) => {
                    let sub = col
                        .get(proof.bound_lo as usize..proof.bound_hi as usize)
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    Ok(EvalValue::ColumnF64(Cow::Borrowed(sub)))
                }
                EvalValue::ColumnF64(Cow::Owned(col)) => {
                    let sub = col
                        .get(proof.bound_lo as usize..proof.bound_hi as usize)
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    *intermediate_bytes = intermediate_bytes.saturating_add(sub.len() * 8);
                    Ok(EvalValue::ColumnF64(Cow::Owned(sub.to_vec())))
                }
                _ => Err(ExecError::InvalidOperandState(node_idx)),
            }
        }
        Opcode::ArenaMutate => {
            let src = values
                .get(frame.in_b as usize)
                .cloned()
                .ok_or(ExecError::InvalidOperandState(node_idx))?;
            Ok(src)
        }
        Opcode::Add
        | Opcode::Sub
        | Opcode::Mul
        | Opcode::Div
        | Opcode::Rem
        | Opcode::Min
        | Opcode::Max => {
            let left = values
                .get(frame.in_a as usize)
                .ok_or(ExecError::InvalidOperandState(node_idx))?;
            let right = values
                .get(frame.in_b as usize)
                .ok_or(ExecError::InvalidOperandState(node_idx))?;
            eval_arith_tier0(frame.opcode, left, right, node_idx, intermediate_bytes)
        }
        Opcode::BitAnd
        | Opcode::BitOr
        | Opcode::BitXor
        | Opcode::Shl
        | Opcode::ShrU
        | Opcode::ShrS => {
            let left = values
                .get(frame.in_a as usize)
                .ok_or(ExecError::InvalidOperandState(node_idx))?;
            let right = values
                .get(frame.in_b as usize)
                .ok_or(ExecError::InvalidOperandState(node_idx))?;
            eval_bitwise_tier0(frame.opcode, left, right, node_idx)
        }
        Opcode::MaskNot => {
            let src = values
                .get(frame.in_a as usize)
                .ok_or(ExecError::InvalidOperandState(node_idx))?;
            let EvalValue::ScalarMask(b) = *src else {
                return Err(ExecError::InvalidOperandState(node_idx));
            };
            Ok(EvalValue::ScalarMask(!b))
        }
        Opcode::Cast => {
            let src = values
                .get(frame.in_a as usize)
                .ok_or(ExecError::InvalidOperandState(node_idx))?;
            eval_cast_tier0(src, frame.type_lane.elem, node_idx)
        }
        Opcode::CmpLtU => {
            let left = values
                .get(frame.in_a as usize)
                .ok_or(ExecError::InvalidOperandState(node_idx))?;
            let right = values
                .get(frame.in_b as usize)
                .ok_or(ExecError::InvalidOperandState(node_idx))?;
            let (EvalValue::ScalarI64(a), EvalValue::ScalarI64(b)) = (left, right) else {
                return Err(ExecError::InvalidOperandState(node_idx));
            };
            #[expect(
                clippy::cast_sign_loss,
                reason = "CmpLtU compares 64-bit two's-complement bit patterns as unsigned u64"
            )]
            let res = (*a as u64) < (*b as u64);
            Ok(EvalValue::ScalarMask(res))
        }
        Opcode::Fma => {
            let (in_b, in_c) = frame.decode_fma_bc();
            let va = values
                .get(frame.in_a as usize)
                .ok_or(ExecError::InvalidOperandState(node_idx))?;
            let vb = values
                .get(in_b as usize)
                .ok_or(ExecError::InvalidOperandState(node_idx))?;
            let vc = values
                .get(in_c as usize)
                .ok_or(ExecError::InvalidOperandState(node_idx))?;
            eval_fma_tier0(va, vb, vc, node_idx, intermediate_bytes)
        }
        Opcode::Abs | Opcode::Sqrt | Opcode::Floor | Opcode::Ceil | Opcode::Ln | Opcode::Exp => {
            let src = values
                .get(frame.in_a as usize)
                .ok_or(ExecError::InvalidOperandState(node_idx))?;
            eval_unary_math_tier0(frame.opcode, src, node_idx, intermediate_bytes)
        }
        Opcode::CmpGt | Opcode::CmpLt | Opcode::CmpEq => {
            let left = values
                .get(frame.in_a as usize)
                .ok_or(ExecError::InvalidOperandState(node_idx))?;
            let right = values
                .get(frame.in_b as usize)
                .ok_or(ExecError::InvalidOperandState(node_idx))?;
            let cmp = |x: f64, y: f64| -> bool {
                match frame.opcode {
                    Opcode::CmpGt => x > y,
                    Opcode::CmpLt => x < y,
                    _ => x == y,
                }
            };
            match (left, right) {
                (EvalValue::Scalar(a), EvalValue::Scalar(b)) => {
                    Ok(EvalValue::ScalarMask(cmp(*a, *b)))
                }
                (EvalValue::ScalarI64(a), EvalValue::ScalarI64(b)) => {
                    let res = match frame.opcode {
                        Opcode::CmpGt => *a > *b,
                        Opcode::CmpLt => *a < *b,
                        _ => *a == *b,
                    };
                    Ok(EvalValue::ScalarMask(res))
                }
                (EvalValue::ScalarU8(a), EvalValue::ScalarU8(b)) => {
                    let res = match frame.opcode {
                        Opcode::CmpGt => *a > *b,
                        Opcode::CmpLt => *a < *b,
                        _ => *a == *b,
                    };
                    Ok(EvalValue::ScalarMask(res))
                }
                (EvalValue::ColumnF64(col), EvalValue::Scalar(thr)) => {
                    *intermediate_bytes = intermediate_bytes.saturating_add(col.len());
                    let mask: Vec<bool> = col.iter().map(|&x| cmp(x, *thr)).collect();
                    Ok(EvalValue::ColumnMask(mask))
                }
                (EvalValue::Scalar(thr), EvalValue::ColumnF64(col)) => {
                    *intermediate_bytes = intermediate_bytes.saturating_add(col.len());
                    let mask: Vec<bool> = col.iter().map(|&y| cmp(*thr, y)).collect();
                    Ok(EvalValue::ColumnMask(mask))
                }
                (EvalValue::ColumnF64(a), EvalValue::ColumnF64(b)) => {
                    *intermediate_bytes = intermediate_bytes.saturating_add(a.len());
                    let mask: Vec<bool> =
                        a.iter().zip(b.iter()).map(|(&x, &y)| cmp(x, y)).collect();
                    Ok(EvalValue::ColumnMask(mask))
                }
                _ => Err(ExecError::InvalidOperandState(node_idx)),
            }
        }
        Opcode::MaskAnd | Opcode::MaskOr => {
            let left = values
                .get(frame.in_a as usize)
                .ok_or(ExecError::InvalidOperandState(node_idx))?;
            let right = values
                .get(frame.in_b as usize)
                .ok_or(ExecError::InvalidOperandState(node_idx))?;
            match (left, right) {
                (EvalValue::ScalarMask(a), EvalValue::ScalarMask(b)) => {
                    let res = match frame.opcode {
                        Opcode::MaskAnd => *a && *b,
                        _ => *a || *b,
                    };
                    Ok(EvalValue::ScalarMask(res))
                }
                (EvalValue::ColumnMask(a), EvalValue::ColumnMask(b)) => {
                    *intermediate_bytes = intermediate_bytes.saturating_add(a.len());
                    let out: Vec<bool> = a
                        .iter()
                        .zip(b.iter())
                        .map(|(&x, &y)| match frame.opcode {
                            Opcode::MaskAnd => x && y,
                            _ => x || y,
                        })
                        .collect();
                    Ok(EvalValue::ColumnMask(out))
                }
                (EvalValue::ScalarMask(s), EvalValue::ColumnMask(col))
                | (EvalValue::ColumnMask(col), EvalValue::ScalarMask(s)) => {
                    *intermediate_bytes = intermediate_bytes.saturating_add(col.len());
                    let out: Vec<bool> = col
                        .iter()
                        .map(|&x| match frame.opcode {
                            Opcode::MaskAnd => *s && x,
                            _ => *s || x,
                        })
                        .collect();
                    Ok(EvalValue::ColumnMask(out))
                }
                _ => Err(ExecError::InvalidOperandState(node_idx)),
            }
        }
        Opcode::SelectZero => {
            let mask_val = values
                .get(frame.in_a as usize)
                .ok_or(ExecError::InvalidOperandState(node_idx))?;
            let col_val = values
                .get(frame.in_b as usize)
                .ok_or(ExecError::InvalidOperandState(node_idx))?;
            match (mask_val, col_val) {
                (EvalValue::ScalarMask(m), EvalValue::Scalar(s)) => {
                    Ok(EvalValue::Scalar(if *m { *s } else { 0.0 }))
                }
                (EvalValue::ScalarMask(m), EvalValue::ScalarI64(v)) => {
                    Ok(EvalValue::ScalarI64(if *m { *v } else { 0 }))
                }
                (EvalValue::ScalarMask(m), EvalValue::ScalarU8(v)) => {
                    Ok(EvalValue::ScalarU8(if *m { *v } else { 0 }))
                }
                (EvalValue::ScalarMask(m), EvalValue::ScalarMask(b)) => {
                    Ok(EvalValue::ScalarMask(*m && *b))
                }
                (EvalValue::ColumnMask(mask), EvalValue::ColumnF64(col)) => {
                    *intermediate_bytes = intermediate_bytes.saturating_add(col.len() * 8);
                    let out: Vec<f64> = mask
                        .iter()
                        .zip(col.iter())
                        .map(|(&m, &v)| if m { v } else { 0.0 })
                        .collect();
                    Ok(EvalValue::ColumnF64(Cow::Owned(out)))
                }
                (EvalValue::ColumnMask(mask), EvalValue::Scalar(s)) => {
                    *intermediate_bytes = intermediate_bytes.saturating_add(mask.len() * 8);
                    let out: Vec<f64> = mask.iter().map(|&m| if m { *s } else { 0.0 }).collect();
                    Ok(EvalValue::ColumnF64(Cow::Owned(out)))
                }
                (EvalValue::ScalarMask(m), EvalValue::ColumnF64(col)) => {
                    *intermediate_bytes = intermediate_bytes.saturating_add(col.len() * 8);
                    let out: Vec<f64> = if *m {
                        col.iter().copied().collect()
                    } else {
                        vec![0.0; col.len()]
                    };
                    Ok(EvalValue::ColumnF64(Cow::Owned(out)))
                }
                _ => Err(ExecError::InvalidOperandState(node_idx)),
            }
        }
        Opcode::FilterCompact => {
            let mask_val = values
                .get(frame.in_a as usize)
                .ok_or(ExecError::InvalidOperandState(node_idx))?;
            let col_val = values
                .get(frame.in_b as usize)
                .ok_or(ExecError::InvalidOperandState(node_idx))?;
            match (mask_val, col_val) {
                (EvalValue::ColumnMask(mask), EvalValue::ColumnF64(col)) => {
                    let out: Vec<f64> = mask
                        .iter()
                        .zip(col.iter())
                        .filter_map(|(&m, &v)| if m { Some(v) } else { None })
                        .collect();
                    *intermediate_bytes = intermediate_bytes.saturating_add(out.len() * 8);
                    Ok(EvalValue::ColumnF64(Cow::Owned(out)))
                }
                (EvalValue::ColumnMask(mask), EvalValue::Scalar(s)) => {
                    let count = mask.iter().filter(|&&m| m).count();
                    let out = vec![*s; count];
                    *intermediate_bytes = intermediate_bytes.saturating_add(out.len() * 8);
                    Ok(EvalValue::ColumnF64(Cow::Owned(out)))
                }
                (EvalValue::ScalarMask(m), EvalValue::ColumnF64(col)) => {
                    let out = if *m { col.to_vec() } else { Vec::new() };
                    *intermediate_bytes = intermediate_bytes.saturating_add(out.len() * 8);
                    Ok(EvalValue::ColumnF64(Cow::Owned(out)))
                }
                _ => Err(ExecError::InvalidOperandState(node_idx)),
            }
        }
        Opcode::ReduceSum => {
            let src = values
                .get(frame.in_a as usize)
                .ok_or(ExecError::InvalidOperandState(node_idx))?;
            if let EvalValue::ColumnF64(col) = src {
                let sum = stencil_reduce_sum_f64x8(col);
                Ok(EvalValue::Scalar(sum))
            } else {
                Err(ExecError::InvalidOperandState(node_idx))
            }
        }
        Opcode::ReduceMax => {
            let src = values
                .get(frame.in_a as usize)
                .ok_or(ExecError::InvalidOperandState(node_idx))?;
            if let EvalValue::ColumnF64(col) = src {
                let max = col.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                Ok(EvalValue::Scalar(max))
            } else {
                Err(ExecError::InvalidOperandState(node_idx))
            }
        }
        Opcode::ReduceMin => {
            let src = values
                .get(frame.in_a as usize)
                .ok_or(ExecError::InvalidOperandState(node_idx))?;
            if let EvalValue::ColumnF64(col) = src {
                let min = col.iter().copied().fold(f64::INFINITY, f64::min);
                Ok(EvalValue::Scalar(min))
            } else {
                Err(ExecError::InvalidOperandState(node_idx))
            }
        }
        Opcode::Gather => {
            let proof = resolve_windowed_proof(program, proof_window, frame.proof_idx)
                .ok_or(ExecError::InvalidOperandState(node_idx))?;
            let target_val = values
                .get(frame.in_a as usize)
                .ok_or(ExecError::InvalidOperandState(node_idx))?;
            let idx_val = values
                .get(frame.in_b as usize)
                .ok_or(ExecError::InvalidOperandState(node_idx))?;
            if let (EvalValue::ColumnF64(target), EvalValue::ColumnF64(indices)) =
                (target_val, idx_val)
            {
                let max_bound = proof.bound_hi as usize;
                let mut gathered = Vec::with_capacity(indices.len());
                for &raw_idx in indices.iter() {
                    if !raw_idx.is_finite()
                        || raw_idx < 0.0
                        || raw_idx >= (max_bound as f64)
                        || raw_idx.fract() != 0.0
                    {
                        return Err(ExecError::GatherIndexOutOfBounds {
                            node_idx,
                            index: raw_idx,
                            bound_hi: proof.bound_hi,
                        });
                    }
                    #[expect(
                        clippy::cast_possible_truncation,
                        clippy::cast_sign_loss,
                        reason = "checked finite, >= 0.0, and < max_bound above"
                    )]
                    let idx_usize = raw_idx as usize;
                    let elem = target.get(idx_usize).copied().ok_or(
                        ExecError::GatherIndexOutOfBounds {
                            node_idx,
                            index: raw_idx,
                            bound_hi: proof.bound_hi,
                        },
                    )?;
                    gathered.push(elem);
                }
                *intermediate_bytes = intermediate_bytes.saturating_add(gathered.len() * 8);
                Ok(EvalValue::ColumnF64(Cow::Owned(gathered)))
            } else {
                Err(ExecError::InvalidOperandState(node_idx))
            }
        }
        Opcode::RingEnqueue => {
            let src = values
                .get(frame.in_a as usize)
                .cloned()
                .ok_or(ExecError::InvalidOperandState(node_idx))?;
            Ok(src)
        }
        Opcode::AssertContract => {
            let src = values
                .get(frame.in_a as usize)
                .cloned()
                .ok_or(ExecError::InvalidOperandState(node_idx))?;
            if let EvalValue::Scalar(val) = src {
                if !val.is_finite() {
                    return Err(ExecError::ContractAssertionFailed {
                        node_idx,
                        observed: val,
                    });
                }
            }
            Ok(src)
        }
        Opcode::LocalGet
        | Opcode::LocalSet
        | Opcode::Block
        | Opcode::Loop
        | Opcode::If
        | Opcode::Else
        | Opcode::End
        | Opcode::Br
        | Opcode::BrIf
        | Opcode::RegionNew
        | Opcode::RegionGrow
        | Opcode::RegionLen
        | Opcode::RegionLoad
        | Opcode::RegionStore
        | Opcode::RegionFree
        | Opcode::RegionLease
        | Opcode::RegionEndLease
        | Opcode::RegionMove
        | Opcode::RegionDrop
        | Opcode::RegionColumn
        | Opcode::RegionColumnStore
        | Opcode::Func
        | Opcode::Return
        | Opcode::Call
        | Opcode::CallArg
        | Opcode::ConstDataLen
        | Opcode::ConstDataLoad
        | Opcode::BrTable
        | Opcode::CallIndirect
        | Opcode::SysArgc
        | Opcode::SysArgv
        | Opcode::SysOpenAt
        | Opcode::SysRead
        | Opcode::SysWrite
        | Opcode::SysClose
        | Opcode::SysStat
        | Opcode::SysClockGettime
        | Opcode::SysExit
        | Opcode::SysSocket
        | Opcode::SysSetsockopt
        | Opcode::SysBind
        | Opcode::SysListen
        | Opcode::SysAccept
        | Opcode::SysConnect
        | Opcode::SysGetsockname
        | Opcode::SysSendTo
        | Opcode::SysRecvFrom
        | Opcode::SysEpollCreate
        | Opcode::SysEpollCtl
        | Opcode::SysEpollWait
        | Opcode::ChanSend
        | Opcode::ChanTrySend
        | Opcode::ChanRecv
        | Opcode::ChanTryRecv
        | Opcode::ChanRecvVal
        | Opcode::ChanClose
        | Opcode::SysEventfd
        | Opcode::ChanBindEventfd
        | Opcode::TaskSpawn
        | Opcode::TaskJoin
        | Opcode::TaskSelf
        | Opcode::SysCpuCount
        | Opcode::FfiBuf
        | Opcode::FfiCall => Err(ExecError::UnsupportedInColumnarTier),
    }
}

fn eval_bitwise_tier0<'a>(
    opcode: Opcode,
    left: &EvalValue<'a>,
    right: &EvalValue<'a>,
    node_idx: u32,
) -> Result<EvalValue<'a>, ExecError> {
    match (left, right) {
        (EvalValue::ScalarI64(a), EvalValue::ScalarI64(b)) => {
            #[expect(
                clippy::cast_sign_loss,
                reason = "bitwise and logical shift operate on exact 64-bit two's-complement patterns"
            )]
            let (au, shift) = (*a as u64, ((*b as u64) & 63) as u32);
            let res = match opcode {
                Opcode::BitAnd => *a & *b,
                Opcode::BitOr => *a | *b,
                Opcode::BitXor => *a ^ *b,
                Opcode::Shl => a.wrapping_shl(shift),
                Opcode::ShrU => {
                    #[expect(
                        clippy::cast_possible_wrap,
                        reason = "reinterpreting logical right-shifted u64 pattern as i64"
                    )]
                    let signed = (au >> shift) as i64;
                    signed
                }
                Opcode::ShrS => a.wrapping_shr(shift),
                _ => return Err(ExecError::InvalidOperandState(node_idx)),
            };
            Ok(EvalValue::ScalarI64(res))
        }
        (EvalValue::ScalarU8(a), EvalValue::ScalarU8(b)) => {
            let shift = u32::from(*b & 7);
            let res = match opcode {
                Opcode::BitAnd => *a & *b,
                Opcode::BitOr => *a | *b,
                Opcode::BitXor => *a ^ *b,
                Opcode::Shl => a.wrapping_shl(shift),
                Opcode::ShrU => a.wrapping_shr(shift),
                _ => return Err(ExecError::InvalidOperandState(node_idx)),
            };
            Ok(EvalValue::ScalarU8(res))
        }
        _ => Err(ExecError::InvalidOperandState(node_idx)),
    }
}

fn eval_cast_tier0<'a>(
    src: &EvalValue<'a>,
    dst_elem: ElemType,
    node_idx: u32,
) -> Result<EvalValue<'a>, ExecError> {
    match (src, dst_elem) {
        (EvalValue::ScalarI64(v), ElemType::U8) => {
            #[expect(
                clippy::cast_sign_loss,
                reason = "I64 -> U8 cast truncates to exact low 8 bits"
            )]
            let byte = (*v as u64 & 0xFF) as u8;
            Ok(EvalValue::ScalarU8(byte))
        }
        (EvalValue::ScalarU8(v), ElemType::I64) => Ok(EvalValue::ScalarI64(i64::from(*v))),
        (EvalValue::Scalar(x), ElemType::I64) => {
            const MIN_F64: f64 = -9_223_372_036_854_775_808.0; // -2^63 (exact)
            const MAX_EXCL_F64: f64 = 9_223_372_036_854_775_808.0; // +2^63 (exact)
            if *x >= MIN_F64 && *x < MAX_EXCL_F64 {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "bounds-checked strictly within [-2^63, 2^63) before truncating toward zero"
                )]
                let val = x.trunc() as i64;
                Ok(EvalValue::ScalarI64(val))
            } else {
                Err(ExecError::CastOutOfRange { node_idx })
            }
        }
        (EvalValue::Scalar(x), ElemType::U8) => {
            let t = x.trunc();
            if t.is_finite() && (0.0..=255.0).contains(&t) {
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "bounds-checked strictly within [0.0, 255.0] after truncating toward zero"
                )]
                let val = t as u8;
                Ok(EvalValue::ScalarU8(val))
            } else {
                Err(ExecError::CastOutOfRange { node_idx })
            }
        }
        (EvalValue::ScalarI64(v), ElemType::F64) => {
            #[expect(
                clippy::cast_precision_loss,
                reason = "I64 -> F64 cast rounds to IEEE-754 nearest-even by specification"
            )]
            let f = *v as f64;
            Ok(EvalValue::Scalar(f))
        }
        (EvalValue::ScalarU8(v), ElemType::F64) => Ok(EvalValue::Scalar(f64::from(*v))),
        (EvalValue::ScalarMask(b), ElemType::I64) => Ok(EvalValue::ScalarI64(i64::from(*b))),
        _ => Err(ExecError::InvalidOperandState(node_idx)),
    }
}

fn eval_arith_tier0<'a>(
    opcode: Opcode,
    left: &EvalValue<'a>,
    right: &EvalValue<'a>,
    node_idx: u32,
    intermediate_bytes: &mut usize,
) -> Result<EvalValue<'a>, ExecError> {
    if let (EvalValue::ScalarI64(a), EvalValue::ScalarI64(b)) = (left, right) {
        return match opcode {
            Opcode::Add => Ok(EvalValue::ScalarI64(a.wrapping_add(*b))),
            Opcode::Sub => Ok(EvalValue::ScalarI64(a.wrapping_sub(*b))),
            Opcode::Mul => Ok(EvalValue::ScalarI64(a.wrapping_mul(*b))),
            Opcode::Div => a
                .checked_div(*b)
                .map(EvalValue::ScalarI64)
                .ok_or(ExecError::IntegerDivisionError { node_idx }),
            Opcode::Rem => a
                .checked_rem(*b)
                .map(EvalValue::ScalarI64)
                .ok_or(ExecError::IntegerDivisionError { node_idx }),
            _ => Err(ExecError::InvalidOperandState(node_idx)),
        };
    }
    if let (EvalValue::ScalarU8(a), EvalValue::ScalarU8(b)) = (left, right) {
        return match opcode {
            Opcode::Add => Ok(EvalValue::ScalarU8(a.wrapping_add(*b))),
            Opcode::Sub => Ok(EvalValue::ScalarU8(a.wrapping_sub(*b))),
            Opcode::Mul => Ok(EvalValue::ScalarU8(a.wrapping_mul(*b))),
            Opcode::Div => a
                .checked_div(*b)
                .map(EvalValue::ScalarU8)
                .ok_or(ExecError::IntegerDivisionError { node_idx }),
            Opcode::Rem => a
                .checked_rem(*b)
                .map(EvalValue::ScalarU8)
                .ok_or(ExecError::IntegerDivisionError { node_idx }),
            _ => Err(ExecError::InvalidOperandState(node_idx)),
        };
    }
    let apply = |a: f64, b: f64| -> f64 {
        match opcode {
            Opcode::Add => a + b,
            Opcode::Sub => a - b,
            Opcode::Mul => a * b,
            Opcode::Div => a / b,
            Opcode::Min => {
                if a < b {
                    a
                } else {
                    b
                }
            }
            _ => {
                if a > b {
                    a
                } else {
                    b
                }
            }
        }
    };
    match (left, right) {
        (EvalValue::ColumnF64(a), EvalValue::ColumnF64(b)) => {
            *intermediate_bytes = intermediate_bytes.saturating_add(a.len() * 8);
            let out: Vec<f64> = a.iter().zip(b.iter()).map(|(&x, &y)| apply(x, y)).collect();
            Ok(EvalValue::ColumnF64(Cow::Owned(out)))
        }
        (EvalValue::ColumnF64(a), EvalValue::Scalar(s)) => {
            *intermediate_bytes = intermediate_bytes.saturating_add(a.len() * 8);
            let out: Vec<f64> = a.iter().map(|&x| apply(x, *s)).collect();
            Ok(EvalValue::ColumnF64(Cow::Owned(out)))
        }
        (EvalValue::Scalar(s), EvalValue::ColumnF64(b)) => {
            *intermediate_bytes = intermediate_bytes.saturating_add(b.len() * 8);
            let out: Vec<f64> = b.iter().map(|&y| apply(*s, y)).collect();
            Ok(EvalValue::ColumnF64(Cow::Owned(out)))
        }
        (EvalValue::Scalar(a), EvalValue::Scalar(b)) => Ok(EvalValue::Scalar(apply(*a, *b))),
        _ => Err(ExecError::InvalidOperandState(node_idx)),
    }
}

fn eval_fma_tier0<'a>(
    va: &EvalValue<'a>,
    vb: &EvalValue<'a>,
    vc: &EvalValue<'a>,
    node_idx: u32,
    intermediate_bytes: &mut usize,
) -> Result<EvalValue<'a>, ExecError> {
    if let (EvalValue::Scalar(a), EvalValue::Scalar(b), EvalValue::Scalar(c)) = (va, vb, vc) {
        return Ok(EvalValue::Scalar(a.mul_add(*b, *c)));
    }
    let col_len = match (va, vb, vc) {
        (EvalValue::ColumnF64(col), _, _)
        | (_, EvalValue::ColumnF64(col), _)
        | (_, _, EvalValue::ColumnF64(col)) => col.len(),
        _ => return Err(ExecError::InvalidOperandState(node_idx)),
    };
    *intermediate_bytes = intermediate_bytes.saturating_add(col_len * 8);
    let mut out = Vec::with_capacity(col_len);
    for i in 0..col_len {
        let a = match va {
            EvalValue::ColumnF64(col) => {
                *col.get(i).ok_or(ExecError::InvalidOperandState(node_idx))?
            }
            EvalValue::Scalar(s) => *s,
            _ => return Err(ExecError::InvalidOperandState(node_idx)),
        };
        let b = match vb {
            EvalValue::ColumnF64(col) => {
                *col.get(i).ok_or(ExecError::InvalidOperandState(node_idx))?
            }
            EvalValue::Scalar(s) => *s,
            _ => return Err(ExecError::InvalidOperandState(node_idx)),
        };
        let c = match vc {
            EvalValue::ColumnF64(col) => {
                *col.get(i).ok_or(ExecError::InvalidOperandState(node_idx))?
            }
            EvalValue::Scalar(s) => *s,
            _ => return Err(ExecError::InvalidOperandState(node_idx)),
        };
        out.push(a.mul_add(b, c));
    }
    Ok(EvalValue::ColumnF64(Cow::Owned(out)))
}

fn eval_unary_math_tier0<'a>(
    opcode: Opcode,
    src: &EvalValue<'a>,
    node_idx: u32,
    intermediate_bytes: &mut usize,
) -> Result<EvalValue<'a>, ExecError> {
    let apply = |x: f64| -> f64 {
        match opcode {
            Opcode::Abs => x.abs(),
            Opcode::Sqrt => x.sqrt(),
            Opcode::Floor => x.floor(),
            Opcode::Ceil => x.ceil(),
            Opcode::Ln => x.ln(),
            _ => x.exp(),
        }
    };
    match src {
        EvalValue::ColumnF64(col) => {
            *intermediate_bytes = intermediate_bytes.saturating_add(col.len() * 8);
            let out: Vec<f64> = col.iter().map(|&x| apply(x)).collect();
            Ok(EvalValue::ColumnF64(Cow::Owned(out)))
        }
        EvalValue::Scalar(s) => Ok(EvalValue::Scalar(apply(*s))),
        _ => Err(ExecError::InvalidOperandState(node_idx)),
    }
}

/// Compares two `f64` scalars for equivalence with exact NaN/Inf handling and `1e-9` relative
/// tolerance (used for transcendental `Ln`/`Exp` minimax series differential comparisons).
#[must_use]
pub fn scalars_equivalent_f64(expected: f64, actual: f64) -> bool {
    if expected.is_nan() && actual.is_nan() {
        return true;
    }
    if expected.is_nan() || actual.is_nan() {
        return false;
    }
    if expected.is_infinite() || actual.is_infinite() {
        return expected.is_infinite()
            && actual.is_infinite()
            && expected.is_sign_positive() == actual.is_sign_positive();
    }
    let diff = (expected - actual).abs();
    let scale = expected.abs().max(actual.abs()).max(1.0);
    diff <= 1e-9 * scale
}

/// Pre-baked 8-lane SIMD reduction stencil (`f64x8` unrolled accumulator to break
/// floating-point latency chains on AVX2 / AVX-512 / NEON).
///
/// Accumulates every element `k` (`0..slice.len()`, including tail lanes `slice.len() % 8`)
/// into `acc[k & 7]` BEFORE horizontally folding
/// `(((acc[0] + acc[1]) + (acc[2] + acc[3])) + (acc[4] + acc[5])) + (acc[6] + acc[7])`,
/// matching `src/aot.rs`'s AVX2 `ymm14`/`ymm15` + tail reduction bit-for-bit.
#[must_use]
pub fn stencil_reduce_sum_f64x8(slice: &[f64]) -> f64 {
    let mut acc = [0.0f64; 8];
    let (chunks, remainder) = slice.as_chunks::<8>();
    for chunk in chunks {
        for (lane, &val) in acc.iter_mut().zip(chunk.iter()) {
            *lane += val;
        }
    }
    for (lane, &val) in acc.iter_mut().zip(remainder.iter()) {
        *lane += val;
    }
    (((acc[0] + acc[1]) + (acc[2] + acc[3])) + (acc[4] + acc[5])) + (acc[6] + acc[7])
}

/// **Tier 1 — Dead-Node-Eliminated Vector Stencil Engine**.
///
/// Computes exact backward reachability from `output_node` so dead nodes are never
/// executed, then evaluates live nodes using zero-copy borrows and 8-lane stencils.
///
/// # Errors
/// Returns [`ExecError`] if verification or execution fails.
pub fn execute_tier1_stencil(
    program: &RulProgram,
    inputs: &[&[f64]],
) -> Result<ExecutionReport, ExecError> {
    let t_verify = monotonic_now();
    verify_program(program).map_err(ExecError::VerificationFailed)?;
    let verify_ns = u64::try_from(t_verify.elapsed().as_nanos()).unwrap_or(u64::MAX);

    if program.uses_structured_control_or_locals() {
        return Err(ExecError::UnsupportedInColumnarTier);
    }

    let live = compute_live_nodes(program);
    execute_tier1_verified(program, inputs, &live, verify_ns)
}

fn execute_tier1_verified(
    program: &RulProgram,
    inputs: &[&[f64]],
    live: &[bool],
    verify_ns: u64,
) -> Result<ExecutionReport, ExecError> {
    let elements_processed = validate_inputs(program, inputs)?;

    let t_exec = monotonic_now();
    let mut values: Vec<EvalValue<'_>> = Vec::with_capacity(program.nodes.len());
    let mut intermediate_bytes = 0usize;
    let proof_window = default_proof_window(program);

    for (idx, frame) in program.nodes.iter().enumerate() {
        if !live.get(idx).copied().unwrap_or(false) {
            values.push(EvalValue::Unused);
            continue;
        }
        let node_idx = u32::try_from(idx).unwrap_or(u32::MAX);
        let val = eval_node_tier0(
            program,
            frame,
            node_idx,
            inputs,
            &values,
            proof_window,
            &mut intermediate_bytes,
        )?;
        values.push(val);
    }

    let exec_ns = u64::try_from(t_exec.elapsed().as_nanos()).unwrap_or(u64::MAX);
    let out_eval = values
        .get(program.output_node as usize)
        .cloned()
        .ok_or(ExecError::InvalidOperandState(program.output_node))?;
    let output = out_eval.into_runtime_value(program.output_node)?;

    Ok(ExecutionReport {
        output,
        output_bytes: None,
        telemetry: build_telemetry(verify_ns, exec_ns, elements_processed, intermediate_bytes),
    })
}

/// **Tier 2 — Exact-DAG L1-Cache Tile Engine + Auto-MultiCore**.
///
/// Evaluates arbitrary elementwise-to-reduction `.rl` DAGs by partitioning the iteration
/// space into `1,024`-element (`8 KB`) L1-cache tiles with **0 bytes of intermediate heap
/// allocation**, tracing exact `(in_a, in_b)` edges from `output_node` so constant order
/// and dead nodes never cause miscompilation. When `ScheduleHint.policy == ExecPolicy::MultiCore`,
/// tiles are evaluated in parallel across CPU cores via `std::thread::scope`.
///
/// # Errors
/// Returns [`ExecError`] if static verification or execution fails.
pub fn execute_tier2_fused(
    program: &RulProgram,
    inputs: &[&[f64]],
) -> Result<ExecutionReport, ExecError> {
    execute_tier2_with_zonemap(program, inputs, None)
}

/// Executes **Tier 2** with an optional precomputed [`ArenaZoneMap`] on `Arena(0)` for
/// sub-arena block skipping.
///
/// For multi-column pruning across arbitrary arenas, see [`execute_tier2_with_zonemaps`].
///
/// # Errors
/// Returns [`ExecError`] if static verification or execution fails.
pub fn execute_tier2_with_zonemap(
    program: &RulProgram,
    inputs: &[&[f64]],
    zonemap_a0: Option<&ArenaZoneMap>,
) -> Result<ExecutionReport, ExecError> {
    let zonemaps = [zonemap_a0];
    execute_tier2_with_zonemaps(program, inputs, &zonemaps)
}

/// Executes **Tier 2** with optional per-arena [`ArenaZoneMap`]s indexed by `arena_id`
/// (`zonemaps.get(arena_id)`), enabling $O(1)$ multi-column tile skipping across arbitrary
/// arenas, comparison opcodes (`CmpGt`, `CmpLt`, `CmpEq`), `MaskAnd`/`MaskOr` predicates,
/// and multi-reduction `SelectZero` DAGs.
///
/// Entries in `zonemaps` may be `None` (or `zonemaps` may be shorter than `inputs`) for
/// columns without precomputed zone maps; missing zone maps fail safe without skipping.
///
/// # Errors
/// Returns [`ExecError`] if static verification or execution fails.
pub fn execute_tier2_with_zonemaps(
    program: &RulProgram,
    inputs: &[&[f64]],
    zonemaps: &[Option<&ArenaZoneMap>],
) -> Result<ExecutionReport, ExecError> {
    let t_verify = monotonic_now();
    verify_program(program).map_err(ExecError::VerificationFailed)?;
    let verify_ns = u64::try_from(t_verify.elapsed().as_nanos()).unwrap_or(u64::MAX);

    if program.uses_structured_control_or_locals() {
        return Err(ExecError::UnsupportedInColumnarTier);
    }

    let live = compute_live_nodes(program);
    let plan = build_l1_tile_plan(program, &live);
    execute_tier2_verified_with_plan(
        program,
        inputs,
        zonemaps,
        &[],
        &live,
        plan.as_ref(),
        verify_ns,
    )
}

/// Executes **Tier 2** like [`execute_tier2_with_zonemaps`], additionally consulting
/// per-arena [`TileDecodeProvider`]s (indexed by `arena_id`, `providers.get(arena_id)`)
/// for compressed columns (Discussion #68, Gap E).
///
/// A provider is invoked only for tiles that survive zone-map / Bloom pruning, at most
/// once per `(arena, tile)`; for provider-backed arenas the matching `inputs` slice may
/// be empty (`&[]`) to avoid full-column placeholder allocations (length is derived from
/// `ArenaDescriptor.element_count`), while non-empty slices are still length-checked and
/// their values are never read. Providers apply to the Tier 2 L1 tile path only: if no
/// L1 tile plan exists and any `Some` provider is supplied, execution fails closed with
/// [`ExecError::TileDecodeRequiresL1Plan`] (Tier 1 fallback applies only when `providers`
/// is empty or all-`None`). Passing an empty `providers` slice (or all-`None` entries) is
/// bit-identical to [`execute_tier2_with_zonemaps`].
///
/// # Errors
/// Returns [`ExecError::TileDecodeRequiresL1Plan`] if any provider is supplied for a
/// program without a Tier 2 L1 tile plan, [`ExecError::TileDecodeFailed`] if a provider
/// rejects a surviving tile, or another [`ExecError`] if static verification or execution
/// fails.
pub fn execute_tier2_with_tile_providers(
    program: &RulProgram,
    inputs: &[&[f64]],
    zonemaps: &[Option<&ArenaZoneMap>],
    providers: &[Option<&dyn TileDecodeProvider>],
) -> Result<ExecutionReport, ExecError> {
    let t_verify = monotonic_now();
    verify_program(program).map_err(ExecError::VerificationFailed)?;
    let verify_ns = u64::try_from(t_verify.elapsed().as_nanos()).unwrap_or(u64::MAX);

    if program.uses_structured_control_or_locals() {
        return Err(ExecError::UnsupportedInColumnarTier);
    }

    let live = compute_live_nodes(program);
    let plan = build_l1_tile_plan(program, &live);
    execute_tier2_verified_with_plan(
        program,
        inputs,
        zonemaps,
        providers,
        &live,
        plan.as_ref(),
        verify_ns,
    )
}

fn execute_tier2_verified_with_plan(
    program: &RulProgram,
    inputs: &[&[f64]],
    zonemaps: &[Option<&ArenaZoneMap>],
    providers: &[Option<&dyn TileDecodeProvider>],
    live: &[bool],
    plan: Option<&L1TilePlan>,
    verify_ns: u64,
) -> Result<ExecutionReport, ExecError> {
    if let Some(plan) = plan {
        let elements_processed = validate_inputs_with_providers(program, inputs, providers)?;
        let t_exec = monotonic_now();
        let scalar_out = execute_l1_tile_plan(program, inputs, plan, zonemaps, providers)?;
        let exec_ns = u64::try_from(t_exec.elapsed().as_nanos()).unwrap_or(u64::MAX);

        return Ok(ExecutionReport {
            output: RuntimeValue::Scalar(scalar_out),
            output_bytes: None,
            telemetry: build_telemetry(verify_ns, exec_ns, elements_processed, 0),
        });
    }

    // Fail closed when any provider is supplied without a Tier 2 L1 tile plan so empty
    // or placeholder input slices can never silently fall through to Tier 1.
    if providers.iter().any(Option::is_some) {
        return Err(ExecError::TileDecodeRequiresL1Plan);
    }

    // Fallback to dead-node-eliminated Tier 1 for pipelines containing FilterCompact or Gather.
    execute_tier1_verified(program, inputs, live, verify_ns)
}

/// Immutable, unforgeable verify-once / execute-many handle for a statically verified [`RulProgram`].
///
/// Constructed exclusively via [`VerifiedProgram::verify`], which runs single-pass $O(N)$
/// [`verify_program`] once and (for columnar programs) precomputes backward liveness and the
/// Tier 2 L1-cache tile plan. All fields are private and the owned [`RulProgram`] is never
/// mutably exposed, so static verification cannot be invalidated after construction.
///
/// Repeated executions skip re-verification (`telemetry.verify_ns == 0`) while continuing to
/// enforce runtime input arena counts, slice lengths, and region bounds on every call.
#[derive(Debug, Clone)]
pub struct VerifiedProgram {
    program: RulProgram,
    summary: VerifiedSummary,
    verify_ns: u64,
    live_nodes: Option<Vec<bool>>,
    tile_plan: Option<L1TilePlan>,
}

impl VerifiedProgram {
    /// Verifies `program` once and precomputes columnar execution metadata when eligible.
    ///
    /// # Errors
    /// Returns [`VerifyDiagnostic`] if static verification fails.
    pub fn verify(program: RulProgram) -> Result<Self, VerifyDiagnostic> {
        let t_verify = monotonic_now();
        let summary = verify_program(&program)?;
        let verify_ns = u64::try_from(t_verify.elapsed().as_nanos()).unwrap_or(u64::MAX);

        let (live_nodes, tile_plan) = if program.uses_structured_control_or_locals() {
            (None, None)
        } else {
            let live = compute_live_nodes(&program);
            let plan = build_l1_tile_plan(&program, &live);
            (Some(live), plan)
        };

        Ok(Self {
            program,
            summary,
            verify_ns,
            live_nodes,
            tile_plan,
        })
    }

    /// Returns a read-only reference to the verified [`RulProgram`].
    #[must_use]
    pub const fn program(&self) -> &RulProgram {
        &self.program
    }

    /// Returns the [`VerifiedSummary`] produced during [`Self::verify`].
    #[must_use]
    pub const fn summary(&self) -> &VerifiedSummary {
        &self.summary
    }

    /// Returns the static verification time recorded once during [`Self::verify`], in nanoseconds.
    #[must_use]
    pub const fn verify_ns(&self) -> u64 {
        self.verify_ns
    }

    /// Returns `true` if the program is eligible for zero-allocation Tier 2 L1-cache tile fusion.
    #[must_use]
    pub const fn has_l1_tile_plan(&self) -> bool {
        self.tile_plan.is_some()
    }

    /// Consumes this handle and returns the underlying owned [`RulProgram`].
    ///
    /// Because ownership of the handle is surrendered, any subsequent mutation to the
    /// returned program cannot invalidate a live [`VerifiedProgram`].
    #[must_use]
    pub fn into_program(self) -> RulProgram {
        self.program
    }

    /// Executes the pre-verified program on **Tier 0** (reference interpreter) against `inputs`.
    ///
    /// Enforces runtime input arena count and slice bounds on every call.
    ///
    /// # Errors
    /// Returns [`ExecError`] if input validation or execution fails.
    pub fn execute_tier0(&self, inputs: &[&[f64]]) -> Result<ExecutionReport, ExecError> {
        self.execute_tier0_with_input(inputs, &[])
    }

    /// Executes the pre-verified program on **Tier 0** with raw `input_bytes` for `RegionRole::Input`.
    ///
    /// Enforces runtime input arena count, slice bounds, and input-region `max_len` on every call.
    ///
    /// # Errors
    /// Returns [`ExecError`] if input validation or execution fails.
    pub fn execute_tier0_with_input(
        &self,
        inputs: &[&[f64]],
        input_bytes: &[u8],
    ) -> Result<ExecutionReport, ExecError> {
        execute_tier0_verified_with_input(&self.program, inputs, input_bytes, 0)
    }

    /// Executes the pre-verified program on **Tier 0** with a host [`Tier0IoEnv`] (`args`,
    /// `stdin`, `cwd`), capturing `stdout`, `stderr`, and `SysExit` status.
    ///
    /// Enforces runtime input arena count, slice bounds, and region bounds on every call.
    ///
    /// # Errors
    /// Returns [`ExecError`] if input validation or execution fails.
    pub fn execute_tier0_with_io(
        &self,
        inputs: &[&[f64]],
        io_env: &Tier0IoEnv<'_>,
    ) -> Result<Tier0IoReport, ExecError> {
        execute_tier0_verified_with_io(&self.program, inputs, io_env, 0)
    }

    /// Executes the pre-verified program on **Tier 1** (dead-node-eliminated stencil engine).
    ///
    /// Enforces runtime input arena count and slice bounds on every call.
    ///
    /// # Errors
    /// Returns [`ExecError::UnsupportedInColumnarTier`] if the program uses structured control
    /// or locals, or another [`ExecError`] if input validation or execution fails.
    pub fn execute_tier1(&self, inputs: &[&[f64]]) -> Result<ExecutionReport, ExecError> {
        let Some(live) = self.live_nodes.as_deref() else {
            return Err(ExecError::UnsupportedInColumnarTier);
        };
        execute_tier1_verified(&self.program, inputs, live, 0)
    }

    /// Executes the pre-verified program on **Tier 2** (L1-cache tile engine, falling back to
    /// Tier 1 for `FilterCompact`/`Gather` pipelines).
    ///
    /// Enforces runtime input arena count and slice bounds on every call.
    ///
    /// # Errors
    /// Returns [`ExecError::UnsupportedInColumnarTier`] if the program uses structured control
    /// or locals, or another [`ExecError`] if input validation or execution fails.
    pub fn execute_tier2(&self, inputs: &[&[f64]]) -> Result<ExecutionReport, ExecError> {
        self.execute_tier2_with_zonemap(inputs, None)
    }

    /// Executes the pre-verified program on **Tier 2** with an optional [`ArenaZoneMap`] on `Arena(0)`.
    ///
    /// For multi-column pruning across arbitrary arenas, see [`Self::execute_tier2_with_zonemaps`].
    ///
    /// Enforces runtime input arena count and slice bounds on every call.
    ///
    /// # Errors
    /// Returns [`ExecError::UnsupportedInColumnarTier`] if the program uses structured control
    /// or locals, or another [`ExecError`] if input validation or execution fails.
    pub fn execute_tier2_with_zonemap(
        &self,
        inputs: &[&[f64]],
        zonemap_a0: Option<&ArenaZoneMap>,
    ) -> Result<ExecutionReport, ExecError> {
        let zonemaps = [zonemap_a0];
        self.execute_tier2_with_zonemaps(inputs, &zonemaps)
    }

    /// Executes the pre-verified program on **Tier 2** with optional per-arena [`ArenaZoneMap`]s
    /// indexed by `arena_id` (`zonemaps.get(arena_id)`).
    ///
    /// Combines verify-once execution (`telemetry.verify_ns == 0`) with $O(1)$ multi-column
    /// zone-map tile skipping across arbitrary arenas and multi-reduction `SelectZero` DAGs.
    /// Enforces runtime input arena count and slice bounds on every call.
    ///
    /// # Errors
    /// Returns [`ExecError::UnsupportedInColumnarTier`] if the program uses structured control
    /// or locals, or another [`ExecError`] if input validation or execution fails.
    pub fn execute_tier2_with_zonemaps(
        &self,
        inputs: &[&[f64]],
        zonemaps: &[Option<&ArenaZoneMap>],
    ) -> Result<ExecutionReport, ExecError> {
        let Some(live) = self.live_nodes.as_deref() else {
            return Err(ExecError::UnsupportedInColumnarTier);
        };
        execute_tier2_verified_with_plan(
            &self.program,
            inputs,
            zonemaps,
            &[],
            live,
            self.tile_plan.as_ref(),
            0,
        )
    }

    /// Executes the pre-verified program on **Tier 2** like
    /// [`Self::execute_tier2_with_zonemaps`], additionally consulting per-arena
    /// [`TileDecodeProvider`]s (indexed by `arena_id`) for compressed columns
    /// (Discussion #68, Gap E).
    ///
    /// A provider is invoked only for tiles that survive zone-map / Bloom pruning, at
    /// most once per `(arena, tile)`; for provider-backed arenas the matching `inputs`
    /// slice may be empty (`&[]`) to avoid full-column placeholder allocations (length is
    /// derived from `ArenaDescriptor.element_count`), while non-empty slices are still
    /// length-checked and their values are never read. Providers apply to the Tier 2 L1
    /// tile path only: if no L1 tile plan exists and any `Some` provider is supplied,
    /// execution fails closed with [`ExecError::TileDecodeRequiresL1Plan`] (Tier 1
    /// fallback applies only when `providers` is empty or all-`None`). Passing an empty
    /// `providers` slice (or all-`None` entries) is bit-identical to
    /// [`Self::execute_tier2_with_zonemaps`].
    ///
    /// Enforces runtime input arena count and slice bounds on every call.
    ///
    /// # Errors
    /// Returns [`ExecError::TileDecodeRequiresL1Plan`] if any provider is supplied for a
    /// program without a Tier 2 L1 tile plan, [`ExecError::TileDecodeFailed`] if a
    /// provider rejects a surviving tile, [`ExecError::UnsupportedInColumnarTier`] if the
    /// program uses structured control or locals, or another [`ExecError`] if input
    /// validation or execution fails.
    pub fn execute_tier2_with_tile_providers(
        &self,
        inputs: &[&[f64]],
        zonemaps: &[Option<&ArenaZoneMap>],
        providers: &[Option<&dyn TileDecodeProvider>],
    ) -> Result<ExecutionReport, ExecError> {
        let Some(live) = self.live_nodes.as_deref() else {
            return Err(ExecError::UnsupportedInColumnarTier);
        };
        execute_tier2_verified_with_plan(
            &self.program,
            inputs,
            zonemaps,
            providers,
            live,
            self.tile_plan.as_ref(),
            0,
        )
    }

    /// Counts how many [`L1_TILE_LEN`] execution tiles in this program's Tier 2 plan can be
    /// skipped entirely using `zonemaps` without touching column memory.
    ///
    /// Returns `0` for programs without an L1 tile plan or without prunable `SelectZero`
    /// predicates.
    #[must_use]
    pub fn count_prunable_tiles(&self, zonemaps: &[Option<&ArenaZoneMap>]) -> usize {
        let Some(plan) = self.tile_plan.as_ref() else {
            return 0;
        };
        plan.count_prunable_tiles(zonemaps)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReductionKind {
    Sum,
    Max,
    Min,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TileNodePhase {
    Dead,
    Const,
    Column,
    Reduce,
    PostReduceScalar,
}

#[derive(Debug, Clone, Copy)]
struct TileReductionSpec {
    reduce_node_idx: usize,
    reduce_input_idx: usize,
    kind: ReductionKind,
}

/// Exact-DAG verified plan for L1-Cache Tile Execution (supporting single or multiple reductions
/// plus post-reduction scalar DAG operations in a single zero-allocation pass).
#[derive(Debug, Clone)]
struct L1TilePlan {
    phases: Vec<TileNodePhase>,
    reductions: Vec<TileReductionSpec>,
    post_reduce_nodes: Vec<usize>,
    domain_start: usize,
    domain_len: usize,
    multicore: bool,
    /// Optional exact-edge fast path for a `ReduceSum` over a single-column
    /// `SelectZero(col <op> thr, expr)`, where `<op>` is `>`, `>=`, `<`, or `<=`.
    fast_predicated: Option<ExactPredicatedKernel>,
    /// Optional multi-column zone-map tile skip plan proving when every reduction's
    /// `SelectZero` input evaluates identically to `0.0` across an entire tile.
    prune_plan: Option<TilePrunePlan>,
}

#[derive(Debug, Clone, Copy)]
enum ZoneBoundOperand {
    Arena(usize),
    Const(f64),
}

#[derive(Debug, Clone, Copy)]
enum ZoneMaskExpr {
    CmpGt(ZoneBoundOperand, ZoneBoundOperand),
    CmpLt(ZoneBoundOperand, ZoneBoundOperand),
    CmpEq(ZoneBoundOperand, ZoneBoundOperand),
    EqPoint {
        arena_id: usize,
        key: f64,
        probe: BloomProbe,
    },
    And(usize, usize),
    Or(usize, usize),
}

/// Non-recursive, topologically ordered predicate DAG for sound $O(M)$ multi-column tile pruning.
#[derive(Debug, Clone)]
struct TilePrunePlan {
    /// Predicate expressions in topological SSA order (every `And`/`Or` child index `< own index`).
    exprs: Vec<ZoneMaskExpr>,
    /// Indices into `exprs` for each reduction's `SelectZero` guard mask. A tile is skippable iff
    /// EVERY root mask in `root_masks` is provably all-false on that tile.
    root_masks: Vec<usize>,
}

impl TilePrunePlan {
    fn resolve_bounds(
        op: ZoneBoundOperand,
        zonemaps: &[Option<&ArenaZoneMap>],
        tile_start: usize,
        tile_end: usize,
    ) -> Option<(f64, f64)> {
        match op {
            ZoneBoundOperand::Const(c) => Some((c, c)),
            ZoneBoundOperand::Arena(arena_id) => zonemaps
                .get(arena_id)
                .copied()
                .flatten()?
                .bounds_for_range(tile_start, tile_end),
        }
    }

    /// Evaluates in a single non-recursive forward pass whether every reduction's `SelectZero`
    /// mask is provably all-false across `[tile_start..tile_end)`, reusing caller-supplied
    /// `all_false` scratch memory (`0` per-tile heap allocations).
    ///
    /// IEEE-754 `NaN` soundness: `NaN > y`, `NaN < y`, and `NaN == y` are all `false`, so an
    /// all-false proof from non-`NaN` `(min, max)` bounds (or `(+inf, -inf)` for an all-`NaN`
    /// tile) remains unconditionally sound even when tiles contain `NaN`.
    fn is_tile_all_false(
        &self,
        zonemaps: &[Option<&ArenaZoneMap>],
        tile_start: usize,
        tile_end: usize,
        all_false: &mut [bool],
    ) -> bool {
        if zonemaps.is_empty()
            || tile_start >= tile_end
            || self.root_masks.is_empty()
            || all_false.len() < self.exprs.len()
        {
            return false;
        }
        for (idx, &expr) in self.exprs.iter().enumerate() {
            let proved_false = match expr {
                ZoneMaskExpr::CmpGt(lhs, rhs) => {
                    match (
                        Self::resolve_bounds(lhs, zonemaps, tile_start, tile_end),
                        Self::resolve_bounds(rhs, zonemaps, tile_start, tile_end),
                    ) {
                        (Some((l_min, l_max)), Some((r_min, r_max))) => {
                            l_min.is_nan()
                                || l_max.is_nan()
                                || r_min.is_nan()
                                || r_max.is_nan()
                                || l_max <= r_min
                        }
                        _ => false,
                    }
                }
                ZoneMaskExpr::CmpLt(lhs, rhs) => {
                    match (
                        Self::resolve_bounds(lhs, zonemaps, tile_start, tile_end),
                        Self::resolve_bounds(rhs, zonemaps, tile_start, tile_end),
                    ) {
                        (Some((l_min, l_max)), Some((r_min, r_max))) => {
                            l_min.is_nan()
                                || l_max.is_nan()
                                || r_min.is_nan()
                                || r_max.is_nan()
                                || l_min >= r_max
                        }
                        _ => false,
                    }
                }
                ZoneMaskExpr::EqPoint {
                    arena_id,
                    key,
                    probe,
                } => zonemaps
                    .get(arena_id)
                    .copied()
                    .flatten()
                    .is_some_and(|zm| zm.excludes_key(tile_start, tile_end, key, probe)),
                ZoneMaskExpr::CmpEq(lhs, rhs) => {
                    match (
                        Self::resolve_bounds(lhs, zonemaps, tile_start, tile_end),
                        Self::resolve_bounds(rhs, zonemaps, tile_start, tile_end),
                    ) {
                        (Some((l_min, l_max)), Some((r_min, r_max))) => {
                            l_min.is_nan()
                                || l_max.is_nan()
                                || r_min.is_nan()
                                || r_max.is_nan()
                                || l_max < r_min
                                || l_min > r_max
                        }
                        _ => false,
                    }
                }
                ZoneMaskExpr::And(a, b) => {
                    all_false.get(a).copied().unwrap_or(false)
                        || all_false.get(b).copied().unwrap_or(false)
                }
                ZoneMaskExpr::Or(a, b) => {
                    all_false.get(a).copied().unwrap_or(false)
                        && all_false.get(b).copied().unwrap_or(false)
                }
            };
            if let Some(slot) = all_false.get_mut(idx) {
                *slot = proved_false;
            }
        }
        self.root_masks
            .iter()
            .all(|&root_idx| all_false.get(root_idx).copied().unwrap_or(false))
    }
}

impl L1TilePlan {
    fn count_prunable_tiles(&self, zonemaps: &[Option<&ArenaZoneMap>]) -> usize {
        if zonemaps.is_empty() || self.domain_len == 0 {
            return 0;
        }
        if let Some(fast) = self.fast_predicated {
            let Some(zm) = zonemaps.get(fast.arena_id).copied().flatten() else {
                return 0;
            };
            let total_tiles = self.domain_len.div_ceil(L1_TILE_LEN);
            let mut skipped = 0usize;
            for tile_idx in 0..total_tiles {
                if let Some(&(min_v, max_v)) = zm.tile_bounds.get(tile_idx) {
                    if ArenaZoneMap::is_valid_tile_bounds(min_v, max_v)
                        && fast.cmp_op.skips_tile(min_v, max_v, fast.threshold)
                    {
                        skipped = skipped.saturating_add(1);
                    }
                }
            }
            return skipped;
        }
        let Some(prune) = self.prune_plan.as_ref() else {
            return 0;
        };
        let mut scratch = vec![false; prune.exprs.len()];
        let domain_end = self.domain_start.saturating_add(self.domain_len);
        let mut tile_start = self.domain_start;
        let mut skipped = 0usize;
        while tile_start < domain_end {
            let tile_end = tile_start.saturating_add(L1_TILE_LEN).min(domain_end);
            if prune.is_tile_all_false(zonemaps, tile_start, tile_end, &mut scratch) {
                skipped = skipped.saturating_add(1);
            }
            tile_start = tile_end;
        }
        skipped
    }
}

/// Extracts a single-pass $O(N)$ multi-column zone-map pruning plan when every reduction's
/// direct input is `SelectZero(mask, _)` and every `mask` resolves to a boolean DAG of
/// `CmpGt`/`CmpLt`/`CmpEq`/`MaskAnd`/`MaskOr` over `ArenaInput`/`ArenaSlice`/`ConstF64`.
fn build_tile_prune_plan(
    program: &RulProgram,
    phases: &[TileNodePhase],
    reductions: &[TileReductionSpec],
) -> Option<TilePrunePlan> {
    if reductions.is_empty() {
        return None;
    }

    // Track each node's direct immutable source operand (`ArenaInput` or `ArenaSlice` of it,
    // or `ConstF64`). `ArenaMutate` intentionally maps to `None` so stale input zone maps are
    // never applied to mutated columns.
    let mut node_operand: Vec<Option<ZoneBoundOperand>> = vec![None; program.nodes.len()];
    let mut node_mask_expr: Vec<Option<usize>> = vec![None; program.nodes.len()];
    let mut exprs: Vec<ZoneMaskExpr> = Vec::new();

    for (idx, frame) in program.nodes.iter().enumerate() {
        let phase = phases.get(idx).copied().unwrap_or(TileNodePhase::Dead);
        if phase == TileNodePhase::Dead {
            continue;
        }
        match frame.opcode {
            Opcode::ConstF64 => {
                if let Some(slot) = node_operand.get_mut(idx) {
                    *slot = Some(ZoneBoundOperand::Const(frame.decode_const_f64()));
                }
            }
            Opcode::ArenaInput => {
                if let Some(slot) = node_operand.get_mut(idx) {
                    *slot = Some(ZoneBoundOperand::Arena(frame.in_a as usize));
                }
            }
            Opcode::ArenaSlice => {
                let src = node_operand.get(frame.in_a as usize).copied().flatten();
                if let Some(slot) = node_operand.get_mut(idx) {
                    *slot = src;
                }
            }
            Opcode::CmpGt | Opcode::CmpLt | Opcode::CmpEq => {
                let lhs = node_operand.get(frame.in_a as usize).copied().flatten();
                let rhs = node_operand.get(frame.in_b as usize).copied().flatten();
                if let (Some(l), Some(r)) = (lhs, rhs) {
                    use ZoneBoundOperand::{Arena, Const};
                    let expr = match (frame.opcode, l, r) {
                        (Opcode::CmpGt, _, _) => ZoneMaskExpr::CmpGt(l, r),
                        (Opcode::CmpLt, _, _) => ZoneMaskExpr::CmpLt(l, r),
                        (Opcode::CmpEq, Arena(arena_id), Const(key))
                        | (Opcode::CmpEq, Const(key), Arena(arena_id)) => ZoneMaskExpr::EqPoint {
                            arena_id,
                            key,
                            probe: BloomProbe::new(key),
                        },
                        _ => ZoneMaskExpr::CmpEq(l, r),
                    };
                    let expr_idx = exprs.len();
                    exprs.push(expr);
                    if let Some(slot) = node_mask_expr.get_mut(idx) {
                        *slot = Some(expr_idx);
                    }
                }
            }
            Opcode::MaskAnd | Opcode::MaskOr => {
                let ma = node_mask_expr.get(frame.in_a as usize).copied().flatten();
                let mb = node_mask_expr.get(frame.in_b as usize).copied().flatten();
                let combined = match (frame.opcode, ma, mb) {
                    (Opcode::MaskAnd, Some(a), Some(b)) => Some(ZoneMaskExpr::And(a, b)),
                    // For MaskAnd(known, unknown): if the known branch is all-false, the AND is
                    // still guaranteed all-false regardless of the unknown branch.
                    (Opcode::MaskAnd, Some(a), None) => {
                        if let Some(slot) = node_mask_expr.get_mut(idx) {
                            *slot = Some(a);
                        }
                        None
                    }
                    (Opcode::MaskAnd, None, Some(b)) => {
                        if let Some(slot) = node_mask_expr.get_mut(idx) {
                            *slot = Some(b);
                        }
                        None
                    }
                    (Opcode::MaskOr, Some(a), Some(b)) => Some(ZoneMaskExpr::Or(a, b)),
                    _ => None,
                };
                if let Some(expr) = combined {
                    let expr_idx = exprs.len();
                    exprs.push(expr);
                    if let Some(slot) = node_mask_expr.get_mut(idx) {
                        *slot = Some(expr_idx);
                    }
                }
            }
            _ => {}
        }
    }

    let mut root_masks = Vec::with_capacity(reductions.len());
    for spec in reductions {
        let sel = program.nodes.get(spec.reduce_input_idx)?;
        if sel.opcode != Opcode::SelectZero {
            return None;
        }
        let mask_expr_idx = node_mask_expr.get(sel.in_a as usize).copied().flatten()?;
        root_masks.push(mask_expr_idx);
    }

    Some(TilePrunePlan { exprs, root_masks })
}

#[derive(Debug, Clone, Copy)]
enum ExactValueExpr {
    Identity,
    Square,
    MulConst(f64),
    DivConst(f64),
    AddConst(f64),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FastCmpOp {
    Gt,
    Ge,
    Lt,
    Le,
}

const FAST_CMP_GT: u8 = 0;
const FAST_CMP_GE: u8 = 1;
const FAST_CMP_LT: u8 = 2;
const FAST_CMP_LE: u8 = 3;

impl FastCmpOp {
    /// Returns `true` iff every element in a valid tile `[min_v, max_v]` evaluates to `false`
    /// under `x <op> threshold` (IEEE-754 safe when `has_nan` is `true`, including all-`NaN`
    /// tiles encoded as `(+inf, -inf)`).
    #[inline(always)]
    fn skips_tile(self, min_v: f64, max_v: f64, threshold: f64) -> bool {
        if threshold.is_nan() || min_v > max_v {
            return true;
        }
        match self {
            Self::Gt => max_v <= threshold,
            Self::Ge => max_v < threshold,
            Self::Lt => min_v >= threshold,
            Self::Le => min_v > threshold,
        }
    }

    /// Returns `true` iff every element in a `NaN`-free valid tile `[min_v, max_v]` evaluates
    /// to `true` under `x <op> threshold`.
    #[inline(always)]
    fn all_pass_tile(self, min_v: f64, max_v: f64, threshold: f64, has_nan: bool) -> bool {
        if has_nan || threshold.is_nan() || min_v > max_v {
            return false;
        }
        match self {
            Self::Gt => min_v > threshold,
            Self::Ge => min_v >= threshold,
            Self::Lt => max_v < threshold,
            Self::Le => max_v <= threshold,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct ExactPredicatedKernel {
    arena_id: usize,
    cmp_op: FastCmpOp,
    threshold: f64,
    expr: ExactValueExpr,
}

fn build_l1_tile_plan(program: &RulProgram, live: &[bool]) -> Option<L1TilePlan> {
    let out_idx = program.output_node as usize;
    if !live.get(out_idx).copied().unwrap_or(false) {
        return None;
    }
    let out_frame = program.nodes.get(out_idx)?;
    if out_frame.type_lane.elem != ElemType::F64 {
        return None;
    }

    let mut phases = vec![TileNodePhase::Dead; program.nodes.len()];
    let mut reductions = Vec::new();
    let mut post_reduce_nodes = Vec::new();
    let mut arena_len: Option<usize> = None;
    let mut slice_window: Option<(usize, usize)> = None;
    let mut multicore = false;

    for (idx, frame) in program.nodes.iter().enumerate() {
        if !live.get(idx).copied().unwrap_or(false) {
            continue;
        }
        if frame.schedule.policy == ExecPolicy::MultiCore {
            multicore = true;
        }
        let phase = match frame.opcode {
            Opcode::ConstF64 => TileNodePhase::Const,
            Opcode::ArenaInput => {
                let desc = program.arenas.get(frame.in_a as usize)?;
                let len = desc.element_count as usize;
                if let Some(prev_len) = arena_len {
                    if prev_len != len {
                        return None;
                    }
                } else {
                    arena_len = Some(len);
                }
                TileNodePhase::Column
            }
            Opcode::ArenaSlice => {
                if phases.get(frame.in_a as usize).copied()? != TileNodePhase::Column {
                    return None;
                }
                let proof = program
                    .proofs
                    .get(usize::from(frame.proof_idx.saturating_sub(1)))?;
                let start = proof.bound_lo as usize;
                let len = (proof.bound_hi - proof.bound_lo) as usize;
                if let Some((prev_start, prev_len)) = slice_window {
                    if prev_start != start || prev_len != len {
                        return None;
                    }
                } else {
                    slice_window = Some((start, len));
                }
                TileNodePhase::Column
            }
            Opcode::ArenaMutate => {
                let pb = phases.get(frame.in_b as usize).copied()?;
                if !matches!(pb, TileNodePhase::Const | TileNodePhase::Column) {
                    return None;
                }
                TileNodePhase::Column
            }
            Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::Div | Opcode::Min | Opcode::Max => {
                let pa = phases.get(frame.in_a as usize).copied()?;
                let pb = phases.get(frame.in_b as usize).copied()?;
                if pa == TileNodePhase::Column || pb == TileNodePhase::Column {
                    if !matches!(pa, TileNodePhase::Const | TileNodePhase::Column)
                        || !matches!(pb, TileNodePhase::Const | TileNodePhase::Column)
                    {
                        return None;
                    }
                    TileNodePhase::Column
                } else if matches!(
                    pa,
                    TileNodePhase::Const | TileNodePhase::Reduce | TileNodePhase::PostReduceScalar
                ) && matches!(
                    pb,
                    TileNodePhase::Const | TileNodePhase::Reduce | TileNodePhase::PostReduceScalar
                ) {
                    post_reduce_nodes.push(idx);
                    TileNodePhase::PostReduceScalar
                } else {
                    return None;
                }
            }
            Opcode::Fma => {
                let (in_b, in_c) = frame.decode_fma_bc();
                let pa = phases.get(frame.in_a as usize).copied()?;
                let pb = phases.get(in_b as usize).copied()?;
                let pc = phases.get(in_c as usize).copied()?;
                if pa == TileNodePhase::Column
                    || pb == TileNodePhase::Column
                    || pc == TileNodePhase::Column
                {
                    if !matches!(pa, TileNodePhase::Const | TileNodePhase::Column)
                        || !matches!(pb, TileNodePhase::Const | TileNodePhase::Column)
                        || !matches!(pc, TileNodePhase::Const | TileNodePhase::Column)
                    {
                        return None;
                    }
                    TileNodePhase::Column
                } else if matches!(
                    pa,
                    TileNodePhase::Const | TileNodePhase::Reduce | TileNodePhase::PostReduceScalar
                ) && matches!(
                    pb,
                    TileNodePhase::Const | TileNodePhase::Reduce | TileNodePhase::PostReduceScalar
                ) && matches!(
                    pc,
                    TileNodePhase::Const | TileNodePhase::Reduce | TileNodePhase::PostReduceScalar
                ) {
                    post_reduce_nodes.push(idx);
                    TileNodePhase::PostReduceScalar
                } else {
                    return None;
                }
            }
            Opcode::Abs
            | Opcode::Sqrt
            | Opcode::Floor
            | Opcode::Ceil
            | Opcode::Ln
            | Opcode::Exp => {
                let pa = phases.get(frame.in_a as usize).copied()?;
                match pa {
                    TileNodePhase::Column => TileNodePhase::Column,
                    TileNodePhase::Const
                    | TileNodePhase::Reduce
                    | TileNodePhase::PostReduceScalar => {
                        post_reduce_nodes.push(idx);
                        TileNodePhase::PostReduceScalar
                    }
                    TileNodePhase::Dead => return None,
                }
            }
            Opcode::CmpGt
            | Opcode::CmpLt
            | Opcode::CmpEq
            | Opcode::MaskAnd
            | Opcode::MaskOr
            | Opcode::SelectZero => {
                let pa = phases.get(frame.in_a as usize).copied()?;
                let pb = phases.get(frame.in_b as usize).copied()?;
                if (pa != TileNodePhase::Column && pb != TileNodePhase::Column)
                    || !matches!(pa, TileNodePhase::Const | TileNodePhase::Column)
                    || !matches!(pb, TileNodePhase::Const | TileNodePhase::Column)
                {
                    return None;
                }
                TileNodePhase::Column
            }
            Opcode::ReduceSum | Opcode::ReduceMax | Opcode::ReduceMin => {
                let pa = phases.get(frame.in_a as usize).copied()?;
                if pa != TileNodePhase::Column {
                    return None;
                }
                let kind = match frame.opcode {
                    Opcode::ReduceSum => ReductionKind::Sum,
                    Opcode::ReduceMax => ReductionKind::Max,
                    _ => ReductionKind::Min,
                };
                reductions.push(TileReductionSpec {
                    reduce_node_idx: idx,
                    reduce_input_idx: frame.in_a as usize,
                    kind,
                });
                TileNodePhase::Reduce
            }
            Opcode::AssertContract | Opcode::RingEnqueue => {
                let pa = phases.get(frame.in_a as usize).copied()?;
                if !matches!(
                    pa,
                    TileNodePhase::Const | TileNodePhase::Reduce | TileNodePhase::PostReduceScalar
                ) {
                    return None;
                }
                post_reduce_nodes.push(idx);
                TileNodePhase::PostReduceScalar
            }
            Opcode::FilterCompact
            | Opcode::Gather
            | Opcode::ConstI64
            | Opcode::LocalGet
            | Opcode::LocalSet
            | Opcode::MaskNot
            | Opcode::Cast
            | Opcode::BitAnd
            | Opcode::BitOr
            | Opcode::BitXor
            | Opcode::Shl
            | Opcode::ShrU
            | Opcode::Rem
            | Opcode::ShrS
            | Opcode::CmpLtU
            | Opcode::Block
            | Opcode::Loop
            | Opcode::If
            | Opcode::Else
            | Opcode::End
            | Opcode::Br
            | Opcode::BrIf
            | Opcode::RegionNew
            | Opcode::RegionGrow
            | Opcode::RegionLen
            | Opcode::RegionLoad
            | Opcode::RegionStore
            | Opcode::RegionFree
            | Opcode::RegionLease
            | Opcode::RegionEndLease
            | Opcode::RegionMove
            | Opcode::RegionDrop
            | Opcode::RegionColumn
            | Opcode::RegionColumnStore
            | Opcode::Func
            | Opcode::Return
            | Opcode::Call
            | Opcode::CallArg
            | Opcode::ConstDataLen
            | Opcode::ConstDataLoad
            | Opcode::BrTable
            | Opcode::CallIndirect
            | Opcode::SysArgc
            | Opcode::SysArgv
            | Opcode::SysOpenAt
            | Opcode::SysRead
            | Opcode::SysWrite
            | Opcode::SysClose
            | Opcode::SysStat
            | Opcode::SysClockGettime
            | Opcode::SysExit
            | Opcode::SysSocket
            | Opcode::SysSetsockopt
            | Opcode::SysBind
            | Opcode::SysListen
            | Opcode::SysAccept
            | Opcode::SysConnect
            | Opcode::SysGetsockname
            | Opcode::SysSendTo
            | Opcode::SysRecvFrom
            | Opcode::SysEpollCreate
            | Opcode::SysEpollCtl
            | Opcode::SysEpollWait
            | Opcode::ChanSend
            | Opcode::ChanTrySend
            | Opcode::ChanRecv
            | Opcode::ChanTryRecv
            | Opcode::ChanRecvVal
            | Opcode::ChanClose
            | Opcode::SysEventfd
            | Opcode::ChanBindEventfd
            | Opcode::TaskSpawn
            | Opcode::TaskJoin
            | Opcode::TaskSelf
            | Opcode::SysCpuCount
            | Opcode::FfiBuf
            | Opcode::FfiCall => return None,
        };
        if let Some(slot) = phases.get_mut(idx) {
            *slot = phase;
        }
    }

    if reductions.is_empty()
        || !matches!(
            phases.get(out_idx).copied()?,
            TileNodePhase::Reduce | TileNodePhase::PostReduceScalar
        )
    {
        return None;
    }

    let (domain_start, domain_len) = slice_window.unwrap_or((0, arena_len?));

    let only_wrapper_epilogue = post_reduce_nodes.iter().all(|&i| {
        matches!(
            program.nodes.get(i).map(|f| f.opcode),
            Some(Opcode::AssertContract | Opcode::RingEnqueue)
        )
    });
    let fast_predicated = if reductions.len() == 1 && domain_start == 0 && only_wrapper_epilogue {
        let first_red = reductions.first()?;
        if matches!(first_red.kind, ReductionKind::Sum) {
            trace_exact_predicated_dag(program, first_red.reduce_input_idx)
        } else {
            None
        }
    } else {
        None
    };

    let prune_plan = if fast_predicated.is_some() {
        None
    } else {
        build_tile_prune_plan(program, &phases, &reductions)
    };

    Some(L1TilePlan {
        phases,
        reductions,
        post_reduce_nodes,
        domain_start,
        domain_len,
        multicore,
        fast_predicated,
        prune_plan,
    })
}

fn match_single_fast_cmp(program: &RulProgram, node_idx: usize) -> Option<(usize, FastCmpOp, f64)> {
    let node = program.nodes.get(node_idx)?;
    let (op_ab, op_ba) = match node.opcode {
        Opcode::CmpGt => (FastCmpOp::Gt, FastCmpOp::Lt),
        Opcode::CmpLt => (FastCmpOp::Lt, FastCmpOp::Gt),
        _ => return None,
    };
    let lhs = program.nodes.get(node.in_a as usize)?;
    let rhs = program.nodes.get(node.in_b as usize)?;
    if lhs.opcode == Opcode::ArenaInput && rhs.opcode == Opcode::ConstF64 {
        Some((node.in_a as usize, op_ab, rhs.decode_const_f64()))
    } else if lhs.opcode == Opcode::ConstF64 && rhs.opcode == Opcode::ArenaInput {
        Some((node.in_b as usize, op_ba, lhs.decode_const_f64()))
    } else {
        None
    }
}

fn match_eq_fast_cmp(program: &RulProgram, node_idx: usize) -> Option<(usize, f64)> {
    let node = program.nodes.get(node_idx)?;
    if node.opcode != Opcode::CmpEq {
        return None;
    }
    let lhs = program.nodes.get(node.in_a as usize)?;
    let rhs = program.nodes.get(node.in_b as usize)?;
    if lhs.opcode == Opcode::ArenaInput && rhs.opcode == Opcode::ConstF64 {
        Some((node.in_a as usize, rhs.decode_const_f64()))
    } else if lhs.opcode == Opcode::ConstF64 && rhs.opcode == Opcode::ArenaInput {
        Some((node.in_b as usize, lhs.decode_const_f64()))
    } else {
        None
    }
}

fn match_fast_cmp_mask(program: &RulProgram, mask_idx: usize) -> Option<(usize, FastCmpOp, f64)> {
    if let Some(hit) = match_single_fast_cmp(program, mask_idx) {
        return Some(hit);
    }
    let mask_node = program.nodes.get(mask_idx)?;
    if mask_node.opcode != Opcode::MaskOr {
        return None;
    }
    let a = mask_node.in_a as usize;
    let b = mask_node.in_b as usize;
    let ((col_idx, op, cmp_thr), (eq_col_idx, eq_thr)) = match (
        match_single_fast_cmp(program, a),
        match_eq_fast_cmp(program, b),
    ) {
        (Some(c), Some(e)) => (c, e),
        _ => (
            match_single_fast_cmp(program, b)?,
            match_eq_fast_cmp(program, a)?,
        ),
    };
    let same_thr = cmp_thr == eq_thr || (cmp_thr.is_nan() && eq_thr.is_nan());
    if col_idx != eq_col_idx || !same_thr {
        return None;
    }
    let fused_op = match op {
        FastCmpOp::Gt => FastCmpOp::Ge,
        FastCmpOp::Lt => FastCmpOp::Le,
        FastCmpOp::Ge | FastCmpOp::Le => return None,
    };
    Some((col_idx, fused_op, cmp_thr))
}

/// Traces exact `(in_a, in_b)` edges from `reduce_input_idx` to check if the live sub-DAG
/// is `SelectZero(mask, expr(ArenaInput(a)))` where `mask` is `CmpGt`/`CmpLt` (either
/// operand order) or the canonical `>=`/`<=` fusion `MaskOr(CmpGt|CmpLt, CmpEq)` over the
/// same `ArenaInput(a)` and matching `ConstF64(thr)`.
///
/// Unlike a flat list scan, this follows exact SSA edges, so dead nodes or reordered
/// constants cannot affect the matched kernel.
fn trace_exact_predicated_dag(
    program: &RulProgram,
    reduce_input_idx: usize,
) -> Option<ExactPredicatedKernel> {
    let sel_node = program.nodes.get(reduce_input_idx)?;
    if sel_node.opcode != Opcode::SelectZero {
        return None;
    }

    let (col_idx, cmp_op, threshold) = match_fast_cmp_mask(program, sel_node.in_a as usize)?;
    let col_node = program.nodes.get(col_idx)?;
    if col_node.opcode != Opcode::ArenaInput {
        return None;
    }
    let arena_id = col_node.in_a as usize;

    let val_idx = sel_node.in_b as usize;
    let expr = if val_idx == col_idx {
        ExactValueExpr::Identity
    } else {
        let val_node = program.nodes.get(val_idx)?;
        match val_node.opcode {
            Opcode::Mul
                if val_node.in_a as usize == col_idx && val_node.in_b as usize == col_idx =>
            {
                ExactValueExpr::Square
            }
            Opcode::Mul if val_node.in_a as usize == col_idx => {
                let c = program.nodes.get(val_node.in_b as usize)?;
                if c.opcode != Opcode::ConstF64 {
                    return None;
                }
                ExactValueExpr::MulConst(c.decode_const_f64())
            }
            Opcode::Mul if val_node.in_b as usize == col_idx => {
                let c = program.nodes.get(val_node.in_a as usize)?;
                if c.opcode != Opcode::ConstF64 {
                    return None;
                }
                ExactValueExpr::MulConst(c.decode_const_f64())
            }
            Opcode::Div if val_node.in_a as usize == col_idx => {
                let c = program.nodes.get(val_node.in_b as usize)?;
                if c.opcode != Opcode::ConstF64 {
                    return None;
                }
                ExactValueExpr::DivConst(c.decode_const_f64())
            }
            Opcode::Add if val_node.in_a as usize == col_idx => {
                let c = program.nodes.get(val_node.in_b as usize)?;
                if c.opcode != Opcode::ConstF64 {
                    return None;
                }
                ExactValueExpr::AddConst(c.decode_const_f64())
            }
            _ => return None,
        }
    };

    Some(ExactPredicatedKernel {
        arena_id,
        cmp_op,
        threshold,
        expr,
    })
}

/// Shortest domain that the `MultiCore` policy actually splits across threads.
const MULTICORE_MIN_LEN: usize = L1_TILE_LEN * 16;

/// `(threads, tiles_per_thread)` used by every `MultiCore` split of `len` elements.
fn multicore_partition(len: usize) -> (usize, usize) {
    let threads = std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 8))
        .unwrap_or(4);
    (threads, len.div_ceil(L1_TILE_LEN).div_ceil(threads))
}

fn execute_l1_tile_plan(
    program: &RulProgram,
    inputs: &[&[f64]],
    plan: &L1TilePlan,
    zonemaps: &[Option<&ArenaZoneMap>],
    providers: &[Option<&dyn TileDecodeProvider>],
) -> Result<f64, ExecError> {
    // 1. If exact-edge predicated kernel matches, run the specialized 8-lane SIMD kernel
    //    (with optional Zone-Map skipping for any `fast.arena_id` and MultiCore parallel dispatch).
    let reduced_vals = if let Some(fast) = plan.fast_predicated {
        let slice = inputs
            .get(fast.arena_id)
            .copied()
            .ok_or(ExecError::MissingArenaInput(
                u32::try_from(fast.arena_id).unwrap_or(0),
            ))?;
        let zm = zonemaps.get(fast.arena_id).copied().flatten();
        let val = if let Some(provider) = providers.get(fast.arena_id).copied().flatten() {
            // Provider-backed fast-path arena: decode tile-by-tile on the calling
            // thread (deterministic invocation order), checking the zone-map bound
            // tier before every decode so pruned tiles cost zero decode work. An empty
            // input slice derives length from `ArenaDescriptor.element_count`; non-empty
            // slices are length-checked by `validate_inputs_with_providers`, and element
            // values are never read.
            let expected_len = program
                .arenas
                .iter()
                .find(|d| d.arena_id as usize == fast.arena_id)
                .map(|d| d.element_count as usize)
                .unwrap_or(slice.len());
            let effective_len = if slice.is_empty() {
                expected_len
            } else {
                slice.len()
            };
            run_fast_predicated_with_provider(effective_len, fast, zm, provider)?
        } else if plan.multicore && slice.len() >= MULTICORE_MIN_LEN {
            run_fast_predicated_multicore(slice, fast, zm)
        } else {
            run_fast_predicated_range(slice, 0, fast, zm)
        };
        vec![val]
    } else if plan.multicore && plan.domain_len >= MULTICORE_MIN_LEN {
        // 2. General L1-Cache Tile Evaluator (`[f64; 1024]` stack/L1 buffers, 0 intermediate column bytes)
        eval_general_tiles_multicore(program, inputs, plan, zonemaps, providers)?
    } else {
        eval_general_tiles_range(
            program,
            inputs,
            plan,
            zonemaps,
            providers,
            plan.domain_start,
            plan.domain_start + plan.domain_len,
        )?
    };

    eval_post_reduce_scalars(program, plan, &reduced_vals)
}

/// Fast-predicated kernel over a [`TileDecodeProvider`]-backed arena (Gap E).
///
/// Mirrors the zone-map branch of [`run_fast_predicated_range`] tile-for-tile: the
/// `(min, max)` bound check runs first and skipped tiles are never decoded; surviving
/// tiles are decoded once into an [`L1_TILE_LEN`] stack scratch buffer and reduced
/// with the same per-tile kernels, so results are bit-identical to the plain-slice
/// zone-map path over the same data.
fn run_fast_predicated_with_provider(
    len: usize,
    fast: ExactPredicatedKernel,
    zonemap: Option<&ArenaZoneMap>,
    provider: &dyn TileDecodeProvider,
) -> Result<f64, ExecError> {
    let arena_id = fast.arena_id;
    let mut total = 0.0f64;
    let mut scratch = [0.0f64; L1_TILE_LEN];
    let mut tile_start = 0usize;
    while tile_start < len {
        let tile_end = (tile_start + L1_TILE_LEN).min(len);
        let tile_len = tile_end - tile_start;
        let mut all_pass = false;
        if let Some(zm) = zonemap {
            if let Some(&(min_v, max_v)) = zm.tile_bounds.get(tile_start / L1_TILE_LEN) {
                if ArenaZoneMap::is_valid_tile_bounds(min_v, max_v) {
                    // Zone-Map Skip: entire block fails `x <op> threshold` (or threshold is NaN).
                    // The tile is pruned before any decode work happens.
                    if fast.cmp_op.skips_tile(min_v, max_v, fast.threshold) {
                        tile_start = tile_end;
                        continue;
                    }
                    // Zone-Map All-Pass: entire block satisfies `x <op> threshold` with no NaN.
                    all_pass = fast.cmp_op.all_pass_tile(
                        min_v,
                        max_v,
                        fast.threshold,
                        zm.tile_has_nan(tile_start / L1_TILE_LEN),
                    );
                }
            }
        }
        let tile = scratch
            .get_mut(0..tile_len)
            .ok_or(ExecError::InvalidOperandState(0))?;
        provider
            .decode_tile(arena_id, tile_start, tile)
            .map_err(|e| ExecError::TileDecodeFailed {
                arena_id: u32::try_from(arena_id).unwrap_or(0),
                tile_start,
                message: e.message,
            })?;
        let tile = scratch
            .get(0..tile_len)
            .ok_or(ExecError::InvalidOperandState(0))?;
        total += if all_pass {
            eval_unconditional_tile_f64x8(tile, fast.expr)
        } else {
            eval_predicated_slice_f64x8(tile, fast.cmp_op, fast.threshold, fast.expr)
        };
        tile_start = tile_end;
    }
    Ok(total)
}

fn eval_post_reduce_scalars(
    program: &RulProgram,
    plan: &L1TilePlan,
    reduced_vals: &[f64],
) -> Result<f64, ExecError> {
    let mut scalar_vals = vec![0.0f64; program.nodes.len()];
    for (idx, frame) in program.nodes.iter().enumerate() {
        if plan.phases.get(idx).copied() == Some(TileNodePhase::Const) {
            if let Some(slot) = scalar_vals.get_mut(idx) {
                *slot = frame.decode_const_f64();
            }
        }
    }
    for (spec, &val) in plan.reductions.iter().zip(reduced_vals.iter()) {
        if let Some(slot) = scalar_vals.get_mut(spec.reduce_node_idx) {
            *slot = val;
        }
    }

    for &idx in &plan.post_reduce_nodes {
        let node_idx = u32::try_from(idx).unwrap_or(0);
        let frame = program
            .nodes
            .get(idx)
            .ok_or(ExecError::InvalidOperandState(node_idx))?;
        let a = *scalar_vals
            .get(frame.in_a as usize)
            .ok_or(ExecError::InvalidOperandState(node_idx))?;
        let b = scalar_vals.get(frame.in_b as usize).copied().unwrap_or(0.0);
        let val = match frame.opcode {
            Opcode::Add => a + b,
            Opcode::Sub => a - b,
            Opcode::Mul => a * b,
            Opcode::Div => a / b,
            Opcode::Min => a.min(b),
            Opcode::Max => a.max(b),
            Opcode::Fma => {
                let (in_b, in_c) = frame.decode_fma_bc();
                let b_val = *scalar_vals
                    .get(in_b as usize)
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                let c_val = *scalar_vals
                    .get(in_c as usize)
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                a.mul_add(b_val, c_val)
            }
            Opcode::Abs => a.abs(),
            Opcode::Sqrt => a.sqrt(),
            Opcode::Floor => a.floor(),
            Opcode::Ceil => a.ceil(),
            Opcode::Ln => a.ln(),
            Opcode::Exp => a.exp(),
            Opcode::RingEnqueue => a,
            Opcode::AssertContract => {
                if !a.is_finite() {
                    return Err(ExecError::ContractAssertionFailed {
                        node_idx,
                        observed: a,
                    });
                }
                a
            }
            _ => return Err(ExecError::InvalidOperandState(node_idx)),
        };
        if let Some(slot) = scalar_vals.get_mut(idx) {
            *slot = val;
        }
    }

    scalar_vals
        .get(program.output_node as usize)
        .copied()
        .ok_or(ExecError::InvalidOperandState(program.output_node))
}

fn run_fast_predicated_multicore(
    slice: &[f64],
    fast: ExactPredicatedKernel,
    zonemap: Option<&ArenaZoneMap>,
) -> f64 {
    let (threads, tiles_per_thread) = multicore_partition(slice.len());
    let chunk_elems = tiles_per_thread * L1_TILE_LEN;

    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(threads);
        for (thread_idx, sub_slice) in slice.chunks(chunk_elems).enumerate() {
            let base_tile = thread_idx * tiles_per_thread;
            handles.push(
                s.spawn(move || run_fast_predicated_range(sub_slice, base_tile, fast, zonemap)),
            );
        }
        let mut total = 0.0f64;
        for h in handles {
            if let Ok(part) = h.join() {
                total += part;
            }
        }
        total
    })
}

/// Single-core fast-predicated reduction, folded once per [`L1_TILE_LEN`] tile with
/// or without a zone map, so attaching one never changes the `f64` result.
///
/// On heavy-cancellation inputs this tile-by-tile fold can still differ in the low
/// bits (by more when the true sum is near zero) from the Tier 0 / Tier 1
/// whole-column reduction or from another partitioning such as `MultiCore`.
#[inline(never)]
fn run_fast_predicated_range(
    slice: &[f64],
    base_tile_idx: usize,
    fast: ExactPredicatedKernel,
    zonemap: Option<&ArenaZoneMap>,
) -> f64 {
    if let Some(zm) = zonemap {
        let mut total = 0.0f64;
        for (local_tile_idx, tile) in slice.chunks(L1_TILE_LEN).enumerate() {
            let global_tile_idx = base_tile_idx + local_tile_idx;
            if let Some(&(min_v, max_v)) = zm.tile_bounds.get(global_tile_idx) {
                if ArenaZoneMap::is_valid_tile_bounds(min_v, max_v) {
                    // Zone-Map Skip: entire 1,024-element block fails `x <op> threshold`.
                    if fast.cmp_op.skips_tile(min_v, max_v, fast.threshold) {
                        continue;
                    }
                    // Zone-Map All-Pass: entire 1,024-element block passes with no NaN.
                    if fast.cmp_op.all_pass_tile(
                        min_v,
                        max_v,
                        fast.threshold,
                        zm.tile_has_nan(global_tile_idx),
                    ) {
                        total += eval_unconditional_tile_f64x8(tile, fast.expr);
                        continue;
                    }
                }
            }
            total += eval_predicated_slice_f64x8(tile, fast.cmp_op, fast.threshold, fast.expr);
        }
        return total;
    }

    eval_predicated_slice_f64x8(slice, fast.cmp_op, fast.threshold, fast.expr)
}

#[inline(always)]
fn eval_unconditional_tile_f64x8(tile: &[f64], expr: ExactValueExpr) -> f64 {
    let mut acc = [0.0f64; 8];
    let (chunks, remainder) = tile.as_chunks::<8>();
    match expr {
        ExactValueExpr::Square => {
            for chunk in chunks {
                for (lane, &x) in acc.iter_mut().zip(chunk.iter()) {
                    *lane += x * x;
                }
            }
            for (lane, &x) in acc.iter_mut().zip(remainder.iter()) {
                *lane += x * x;
            }
            (((acc[0] + acc[1]) + (acc[2] + acc[3])) + (acc[4] + acc[5])) + (acc[6] + acc[7])
        }
        ExactValueExpr::MulConst(k) => {
            for chunk in chunks {
                for (lane, &x) in acc.iter_mut().zip(chunk.iter()) {
                    *lane += x * k;
                }
            }
            for (lane, &x) in acc.iter_mut().zip(remainder.iter()) {
                *lane += x * k;
            }
            (((acc[0] + acc[1]) + (acc[2] + acc[3])) + (acc[4] + acc[5])) + (acc[6] + acc[7])
        }
        ExactValueExpr::DivConst(k) => {
            for chunk in chunks {
                for (lane, &x) in acc.iter_mut().zip(chunk.iter()) {
                    *lane += x / k;
                }
            }
            for (lane, &x) in acc.iter_mut().zip(remainder.iter()) {
                *lane += x / k;
            }
            (((acc[0] + acc[1]) + (acc[2] + acc[3])) + (acc[4] + acc[5])) + (acc[6] + acc[7])
        }
        ExactValueExpr::AddConst(k) => {
            for chunk in chunks {
                for (lane, &x) in acc.iter_mut().zip(chunk.iter()) {
                    *lane += x + k;
                }
            }
            for (lane, &x) in acc.iter_mut().zip(remainder.iter()) {
                *lane += x + k;
            }
            (((acc[0] + acc[1]) + (acc[2] + acc[3])) + (acc[4] + acc[5])) + (acc[6] + acc[7])
        }
        ExactValueExpr::Identity => stencil_reduce_sum_f64x8(tile),
    }
}

/// Evaluates a predicated `ReduceSum` over `slice`, folding the 8 SIMD lanes once
/// per [`L1_TILE_LEN`] tile into a `+0.0`-initialized accumulator.
///
/// Passing an entire unzoned slice matches passing each [`L1_TILE_LEN`] tile
/// individually (zone-map and [`TileDecodeProvider`] paths) bit for bit.
#[inline(always)]
fn eval_predicated_slice_f64x8(
    slice: &[f64],
    cmp_op: FastCmpOp,
    threshold: f64,
    expr: ExactValueExpr,
) -> f64 {
    match cmp_op {
        FastCmpOp::Gt => eval_predicated_slice_op::<FAST_CMP_GT>(slice, threshold, expr),
        FastCmpOp::Ge => eval_predicated_slice_op::<FAST_CMP_GE>(slice, threshold, expr),
        FastCmpOp::Lt => eval_predicated_slice_op::<FAST_CMP_LT>(slice, threshold, expr),
        FastCmpOp::Le => eval_predicated_slice_op::<FAST_CMP_LE>(slice, threshold, expr),
    }
}

#[inline(always)]
fn fast_cmp_holds<const OP: u8>(x: f64, threshold: f64) -> bool {
    match OP {
        FAST_CMP_GT => x > threshold,
        FAST_CMP_GE => x >= threshold,
        FAST_CMP_LT => x < threshold,
        _ => x <= threshold,
    }
}

#[inline(always)]
fn eval_exact_value_expr(x: f64, expr: ExactValueExpr) -> f64 {
    match expr {
        ExactValueExpr::Square => x * x,
        ExactValueExpr::MulConst(k) => x * k,
        ExactValueExpr::DivConst(k) => x / k,
        ExactValueExpr::AddConst(k) => x + k,
        ExactValueExpr::Identity => x,
    }
}

/// Folds an 8-lane accumulator in the fixed left-balanced binary-tree order used
/// across Tier 1 and Tier 2.
///
/// Kept out of line so LLVM's SLP vectorizer seeds from the contiguous `[f64; 8]`
/// accumulator lanes instead of transposing pairs inside the hot tile loop.
#[inline(never)]
fn fold_f64x8_tree(acc: &[f64; 8]) -> f64 {
    (((acc[0] + acc[1]) + (acc[2] + acc[3])) + (acc[4] + acc[5])) + (acc[6] + acc[7])
}

/// Evaluates the trailing partial tile (`tail.len() < L1_TILE_LEN`) with the exact
/// same 8-lane accumulation and fold order as a full [`L1_TILE_LEN`] tile.
#[inline(never)]
fn eval_predicated_tail_op<const OP: u8>(
    tail: &[f64],
    threshold: f64,
    expr: ExactValueExpr,
) -> f64 {
    let mut acc = [0.0f64; 8];
    for chunk in tail.chunks(8) {
        for (lane, &x) in acc.iter_mut().zip(chunk.iter()) {
            *lane += if fast_cmp_holds::<OP>(x, threshold) {
                eval_exact_value_expr(x, expr)
            } else {
                0.0
            };
        }
    }
    fold_f64x8_tree(&acc)
}

/// Tile-by-tile predicated `ReduceSum` kernel specialized by comparison operator.
///
/// Kept out of line so each call site in the tile loops does not duplicate the SIMD
/// loops, while the [`L1_TILE_LEN`] tile loop lives inside each `expr` arm so unzoned
/// slices pay `cmp_op`/call/`expr` dispatch only once. Full tiles use fixed-length
/// `as_chunks::<L1_TILE_LEN>()` with [`fold_f64x8_tree`] so LLVM vectorizes contiguous
/// lanes with no per-tile remainder check, and any trailing partial tile is folded once
/// via [`eval_predicated_tail_op`].
#[inline(never)]
fn eval_predicated_slice_op<const OP: u8>(
    slice: &[f64],
    threshold: f64,
    expr: ExactValueExpr,
) -> f64 {
    let (full_tiles, tail) = slice.as_chunks::<L1_TILE_LEN>();
    let mut total = 0.0f64;
    if !full_tiles.is_empty() {
        match expr {
            ExactValueExpr::Square => {
                for tile in full_tiles {
                    let mut acc = [0.0f64; 8];
                    let (chunks, _) = tile.as_chunks::<8>();
                    for chunk in chunks {
                        for (lane, &x) in acc.iter_mut().zip(chunk.iter()) {
                            *lane += if fast_cmp_holds::<OP>(x, threshold) {
                                x * x
                            } else {
                                0.0
                            };
                        }
                    }
                    total += fold_f64x8_tree(&acc);
                }
            }
            ExactValueExpr::MulConst(k) => {
                for tile in full_tiles {
                    let mut acc = [0.0f64; 8];
                    let (chunks, _) = tile.as_chunks::<8>();
                    for chunk in chunks {
                        for (lane, &x) in acc.iter_mut().zip(chunk.iter()) {
                            *lane += if fast_cmp_holds::<OP>(x, threshold) {
                                x * k
                            } else {
                                0.0
                            };
                        }
                    }
                    total += fold_f64x8_tree(&acc);
                }
            }
            ExactValueExpr::DivConst(k) => {
                for tile in full_tiles {
                    let mut acc = [0.0f64; 8];
                    let (chunks, _) = tile.as_chunks::<8>();
                    for chunk in chunks {
                        for (lane, &x) in acc.iter_mut().zip(chunk.iter()) {
                            *lane += if fast_cmp_holds::<OP>(x, threshold) {
                                x / k
                            } else {
                                0.0
                            };
                        }
                    }
                    total += fold_f64x8_tree(&acc);
                }
            }
            ExactValueExpr::AddConst(k) => {
                for tile in full_tiles {
                    let mut acc = [0.0f64; 8];
                    let (chunks, _) = tile.as_chunks::<8>();
                    for chunk in chunks {
                        for (lane, &x) in acc.iter_mut().zip(chunk.iter()) {
                            *lane += if fast_cmp_holds::<OP>(x, threshold) {
                                x + k
                            } else {
                                0.0
                            };
                        }
                    }
                    total += fold_f64x8_tree(&acc);
                }
            }
            ExactValueExpr::Identity => {
                for tile in full_tiles {
                    let mut acc = [0.0f64; 8];
                    let (chunks, _) = tile.as_chunks::<8>();
                    for chunk in chunks {
                        for (lane, &x) in acc.iter_mut().zip(chunk.iter()) {
                            *lane += if fast_cmp_holds::<OP>(x, threshold) {
                                x
                            } else {
                                0.0
                            };
                        }
                    }
                    total += fold_f64x8_tree(&acc);
                }
            }
        }
    }
    if !tail.is_empty() {
        total += eval_predicated_tail_op::<OP>(tail, threshold, expr);
    }
    total
}

fn eval_general_tiles_multicore(
    program: &RulProgram,
    inputs: &[&[f64]],
    plan: &L1TilePlan,
    zonemaps: &[Option<&ArenaZoneMap>],
    providers: &[Option<&dyn TileDecodeProvider>],
) -> Result<Vec<f64>, ExecError> {
    let (threads, tiles_per_thread) = multicore_partition(plan.domain_len);
    let chunk_elems = tiles_per_thread * L1_TILE_LEN;
    let domain_end = plan.domain_start + plan.domain_len;

    let cancel = AtomicBool::new(false);
    let cancel_ref = providers.iter().any(Option::is_some).then_some(&cancel);

    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(threads);
        let mut start = plan.domain_start;
        while start < domain_end {
            let end = (start + chunk_elems).min(domain_end);
            handles.push(s.spawn(move || {
                eval_general_tiles_range_inner(
                    program, inputs, plan, zonemaps, providers, start, end, cancel_ref,
                )
            }));
            start = end;
        }
        let mut accs: Vec<f64> = plan
            .reductions
            .iter()
            .map(|r| match r.kind {
                ReductionKind::Sum => 0.0f64,
                ReductionKind::Max => f64::NEG_INFINITY,
                ReductionKind::Min => f64::INFINITY,
            })
            .collect();
        let mut first_err: Option<ExecError> = None;
        let mut saw_cancel = false;
        for h in handles {
            match h.join() {
                Ok(Ok(Some(parts))) => {
                    if first_err.is_none() && !saw_cancel {
                        for ((acc, spec), &part) in accs
                            .iter_mut()
                            .zip(plan.reductions.iter())
                            .zip(parts.iter())
                        {
                            *acc = match spec.kind {
                                ReductionKind::Sum => *acc + part,
                                ReductionKind::Max => acc.max(part),
                                ReductionKind::Min => acc.min(part),
                            };
                        }
                    }
                }
                Ok(Ok(None)) => {
                    saw_cancel = true;
                }
                Ok(Err(e)) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
                Err(_panic) => {
                    if first_err.is_none() {
                        first_err = Some(ExecError::InvalidOperandState(program.output_node));
                    }
                }
            }
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        if saw_cancel {
            return Err(ExecError::InvalidOperandState(program.output_node));
        }
        Ok(accs)
    })
}

/// Evaluates an arbitrary elementwise DAG over `[range_start..range_end)` in `1,024`-element
/// L1-cache tiles using reusable tile registers (`0` per-tile heap allocations).
fn eval_general_tiles_range(
    program: &RulProgram,
    inputs: &[&[f64]],
    plan: &L1TilePlan,
    zonemaps: &[Option<&ArenaZoneMap>],
    providers: &[Option<&dyn TileDecodeProvider>],
    range_start: usize,
    range_end: usize,
) -> Result<Vec<f64>, ExecError> {
    eval_general_tiles_range_inner(
        program,
        inputs,
        plan,
        zonemaps,
        providers,
        range_start,
        range_end,
        None,
    )?
    .ok_or(ExecError::InvalidOperandState(program.output_node))
}

#[allow(clippy::too_many_arguments)]
fn eval_general_tiles_range_inner(
    program: &RulProgram,
    inputs: &[&[f64]],
    plan: &L1TilePlan,
    zonemaps: &[Option<&ArenaZoneMap>],
    providers: &[Option<&dyn TileDecodeProvider>],
    range_start: usize,
    range_end: usize,
    cancel: Option<&AtomicBool>,
) -> Result<Option<Vec<f64>>, ExecError> {
    let node_count = program.nodes.len();
    let mut f64_regs: Vec<[f64; L1_TILE_LEN]> = vec![[0.0; L1_TILE_LEN]; node_count];
    let mut mask_regs: Vec<[bool; L1_TILE_LEN]> = vec![[false; L1_TILE_LEN]; node_count];
    let mut scalars: Vec<f64> = vec![0.0; node_count];
    let mut is_scalar: Vec<bool> = vec![false; node_count];

    for (idx, frame) in program.nodes.iter().enumerate() {
        if plan.phases.get(idx).copied() == Some(TileNodePhase::Const) {
            if let Some(s) = scalars.get_mut(idx) {
                *s = frame.decode_const_f64();
            }
            if let Some(flag) = is_scalar.get_mut(idx) {
                *flag = true;
            }
        }
    }

    let mut global_accs: Vec<f64> = plan
        .reductions
        .iter()
        .map(|r| match r.kind {
            ReductionKind::Sum => 0.0f64,
            ReductionKind::Max => f64::NEG_INFINITY,
            ReductionKind::Min => f64::INFINITY,
        })
        .collect();

    let mut prune_scratch = plan
        .prune_plan
        .as_ref()
        .map(|p| vec![false; p.exprs.len()])
        .unwrap_or_default();

    // Gap E decode scratch: one `[f64; L1_TILE_LEN]` buffer per addressable arena slot
    // covered by `providers` (equals `program.arenas.len().min(providers.len())` for dense
    // arena IDs, while staying safe if IDs are sparse), allocated once per execution (never
    // per tile) and only when at least one decode provider is registered so provider-free
    // executions keep the exact pre-existing data path. `decoded_flags` / `decoded_list`
    // track which arenas were already decoded for the current tile, guaranteeing at most
    // one `decode_tile` call per `(arena, tile)`.
    let has_providers = providers.iter().any(Option::is_some);
    let scratch_len = if has_providers {
        program
            .arenas
            .iter()
            .map(|d| (d.arena_id as usize).saturating_add(1))
            .max()
            .unwrap_or(0)
            .min(providers.len())
    } else {
        0
    };
    let mut decoded_tiles: Vec<[f64; L1_TILE_LEN]> = vec![[0.0; L1_TILE_LEN]; scratch_len];
    let mut decoded_flags: Vec<bool> = vec![false; decoded_tiles.len()];
    let mut decoded_list: Vec<usize> = Vec::new();

    let mut tile_start = range_start;
    while tile_start < range_end {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Ok(None);
        }
        let tile_end = (tile_start + L1_TILE_LEN).min(range_end);
        let tile_len = tile_end - tile_start;

        // Multi-column zone-map tile skip: when every reduction's `SelectZero` guard mask is
        // provably all-false on `[tile_start..tile_end)`, every element reduces as `0.0` without
        // touching column memory (matching active-tile `>` / `<` signed-zero semantics exactly).
        if let Some(prune) = plan.prune_plan.as_ref() {
            if prune.is_tile_all_false(zonemaps, tile_start, tile_end, &mut prune_scratch) {
                for (acc, spec) in global_accs.iter_mut().zip(plan.reductions.iter()) {
                    *acc = match spec.kind {
                        ReductionKind::Sum => *acc + 0.0,
                        ReductionKind::Max => acc.max(0.0),
                        ReductionKind::Min => acc.min(0.0),
                    };
                }
                tile_start = tile_end;
                continue;
            }
        }

        // The tile survived every pruning tier: reset the per-tile decode markers so
        // each provider-backed arena is decoded exactly once for this tile, at the
        // first `ArenaInput` that reads it (Gap E post-pruning invocation invariant).
        for &arena_id in &decoded_list {
            if let Some(flag) = decoded_flags.get_mut(arena_id) {
                *flag = false;
            }
        }
        decoded_list.clear();

        for (idx, frame) in program.nodes.iter().enumerate() {
            if plan.phases.get(idx).copied() != Some(TileNodePhase::Column) {
                continue;
            }
            let node_idx = u32::try_from(idx).unwrap_or(0);
            match frame.opcode {
                Opcode::ConstF64 => {}
                Opcode::ArenaInput => {
                    let arena_id = frame.in_a as usize;
                    let dst = f64_regs
                        .get_mut(idx)
                        .and_then(|r| r.get_mut(0..tile_len))
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    if let Some(provider) = providers.get(arena_id).copied().flatten() {
                        // Provider-backed arena: decode this tile once into the
                        // scratch buffer (post-pruning), then copy from scratch. The
                        // `inputs` slice for this arena is never read.
                        if !decoded_flags.get(arena_id).copied().unwrap_or(false) {
                            let buf = decoded_tiles
                                .get_mut(arena_id)
                                .and_then(|r| r.get_mut(0..tile_len))
                                .ok_or(ExecError::MissingArenaInput(frame.in_a))?;
                            provider
                                .decode_tile(arena_id, tile_start, buf)
                                .map_err(|e| {
                                    if let Some(c) = cancel {
                                        c.store(true, Ordering::Relaxed);
                                    }
                                    ExecError::TileDecodeFailed {
                                        arena_id: frame.in_a,
                                        tile_start,
                                        message: e.message,
                                    }
                                })?;
                            if let Some(flag) = decoded_flags.get_mut(arena_id) {
                                *flag = true;
                            }
                            decoded_list.push(arena_id);
                        }
                        let src = decoded_tiles
                            .get(arena_id)
                            .and_then(|r| r.get(0..tile_len))
                            .ok_or(ExecError::MissingArenaInput(frame.in_a))?;
                        dst.copy_from_slice(src);
                    } else {
                        let col = inputs
                            .get(arena_id)
                            .copied()
                            .ok_or(ExecError::MissingArenaInput(frame.in_a))?;
                        let sub = col
                            .get(tile_start..tile_end)
                            .ok_or(ExecError::InvalidOperandState(node_idx))?;
                        dst.copy_from_slice(sub);
                    }
                }
                Opcode::ArenaSlice => {
                    let src_idx = frame.in_a as usize;
                    if src_idx >= idx {
                        return Err(ExecError::InvalidOperandState(node_idx));
                    }
                    let (left, right) = f64_regs.split_at_mut(idx);
                    let src = left
                        .get(src_idx)
                        .and_then(|r| r.get(0..tile_len))
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    let dst = right
                        .first_mut()
                        .and_then(|r| r.get_mut(0..tile_len))
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    dst.copy_from_slice(src);
                }
                Opcode::ArenaMutate => {
                    let src_idx = frame.in_b as usize;
                    if src_idx >= idx {
                        return Err(ExecError::InvalidOperandState(node_idx));
                    }
                    let (left, right) = f64_regs.split_at_mut(idx);
                    let src = left
                        .get(src_idx)
                        .and_then(|r| r.get(0..tile_len))
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    let dst = right
                        .first_mut()
                        .and_then(|r| r.get_mut(0..tile_len))
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    dst.copy_from_slice(src);
                }
                Opcode::Add
                | Opcode::Sub
                | Opcode::Mul
                | Opcode::Div
                | Opcode::Min
                | Opcode::Max => {
                    eval_tile_arith(
                        frame.opcode,
                        idx,
                        frame.in_a as usize,
                        frame.in_b as usize,
                        tile_len,
                        &mut f64_regs,
                        &scalars,
                        &is_scalar,
                    )
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                }
                Opcode::Fma => {
                    let (in_b, in_c) = frame.decode_fma_bc();
                    eval_tile_fma(
                        idx,
                        frame.in_a as usize,
                        in_b as usize,
                        in_c as usize,
                        tile_len,
                        &mut f64_regs,
                        &scalars,
                        &is_scalar,
                    )
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                }
                Opcode::Abs
                | Opcode::Sqrt
                | Opcode::Floor
                | Opcode::Ceil
                | Opcode::Ln
                | Opcode::Exp => {
                    eval_tile_unary_math(
                        frame.opcode,
                        idx,
                        frame.in_a as usize,
                        tile_len,
                        &mut f64_regs,
                        &scalars,
                        &is_scalar,
                    )
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                }
                Opcode::CmpGt | Opcode::CmpLt | Opcode::CmpEq => {
                    eval_tile_cmp(
                        frame.opcode,
                        idx,
                        frame.in_a as usize,
                        frame.in_b as usize,
                        tile_len,
                        &f64_regs,
                        &mut mask_regs,
                        &scalars,
                        &is_scalar,
                    )
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                }
                Opcode::MaskAnd | Opcode::MaskOr => {
                    eval_tile_mask_logic(
                        frame.opcode,
                        idx,
                        frame.in_a as usize,
                        frame.in_b as usize,
                        tile_len,
                        &mut mask_regs,
                    )
                    .ok_or(ExecError::InvalidOperandState(node_idx))?;
                }
                Opcode::SelectZero => {
                    let m_idx = frame.in_a as usize;
                    let v_idx = frame.in_b as usize;
                    if v_idx >= idx {
                        return Err(ExecError::InvalidOperandState(node_idx));
                    }
                    let mask = mask_regs
                        .get(m_idx)
                        .and_then(|r| r.get(0..tile_len))
                        .ok_or(ExecError::InvalidOperandState(node_idx))?;
                    let v_is_scalar = is_scalar.get(v_idx).copied().unwrap_or(false);
                    if v_is_scalar {
                        let s = scalars
                            .get(v_idx)
                            .copied()
                            .ok_or(ExecError::InvalidOperandState(node_idx))?;
                        let dst = f64_regs
                            .get_mut(idx)
                            .and_then(|r| r.get_mut(0..tile_len))
                            .ok_or(ExecError::InvalidOperandState(node_idx))?;
                        for (d, &m) in dst.iter_mut().zip(mask.iter()) {
                            *d = if m { s } else { 0.0 };
                        }
                    } else {
                        let (left, right) = f64_regs.split_at_mut(idx);
                        let val = left
                            .get(v_idx)
                            .and_then(|r| r.get(0..tile_len))
                            .ok_or(ExecError::InvalidOperandState(node_idx))?;
                        let dst = right
                            .first_mut()
                            .and_then(|r| r.get_mut(0..tile_len))
                            .ok_or(ExecError::InvalidOperandState(node_idx))?;
                        for ((d, &m), &v) in dst.iter_mut().zip(mask.iter()).zip(val.iter()) {
                            *d = if m { v } else { 0.0 };
                        }
                    }
                }
                _ => return Err(ExecError::InvalidOperandState(node_idx)),
            }
        }

        for (acc, spec) in global_accs.iter_mut().zip(plan.reductions.iter()) {
            let final_tile = f64_regs
                .get(spec.reduce_input_idx)
                .and_then(|r| r.get(0..tile_len))
                .ok_or(ExecError::InvalidOperandState(program.output_node))?;
            match spec.kind {
                ReductionKind::Sum => {
                    *acc += stencil_reduce_sum_f64x8(final_tile);
                }
                ReductionKind::Max => {
                    for &x in final_tile {
                        *acc = acc.max(x);
                    }
                }
                ReductionKind::Min => {
                    for &x in final_tile {
                        *acc = acc.min(x);
                    }
                }
            }
        }

        tile_start = tile_end;
    }

    Ok(Some(global_accs))
}

fn eval_tile_unary_math(
    opcode: Opcode,
    dst_idx: usize,
    a_idx: usize,
    tile_len: usize,
    f64_regs: &mut [[f64; L1_TILE_LEN]],
    scalars: &[f64],
    is_scalar: &[bool],
) -> Option<()> {
    if a_idx >= dst_idx {
        return None;
    }
    let a_is_scalar = *is_scalar.get(a_idx)?;
    let (left, right) = f64_regs.split_at_mut(dst_idx);
    let dst = right.first_mut()?.get_mut(0..tile_len)?;
    let apply = |x: f64| -> f64 {
        match opcode {
            Opcode::Abs => x.abs(),
            Opcode::Sqrt => x.sqrt(),
            Opcode::Floor => x.floor(),
            Opcode::Ceil => x.ceil(),
            Opcode::Ln => x.ln(),
            _ => x.exp(),
        }
    };
    if a_is_scalar {
        let val = apply(*scalars.get(a_idx)?);
        dst.fill(val);
    } else {
        let a = left.get(a_idx)?.get(0..tile_len)?;
        for (d, &x) in dst.iter_mut().zip(a.iter()) {
            *d = apply(x);
        }
    }
    Some(())
}

fn eval_tile_mask_logic(
    opcode: Opcode,
    dst_idx: usize,
    a_idx: usize,
    b_idx: usize,
    tile_len: usize,
    mask_regs: &mut [[bool; L1_TILE_LEN]],
) -> Option<()> {
    if a_idx >= dst_idx || b_idx >= dst_idx {
        return None;
    }
    let (left, right) = mask_regs.split_at_mut(dst_idx);
    let a = left.get(a_idx)?.get(0..tile_len)?;
    let b = left.get(b_idx)?.get(0..tile_len)?;
    let dst = right.first_mut()?.get_mut(0..tile_len)?;
    for ((d, &x), &y) in dst.iter_mut().zip(a.iter()).zip(b.iter()) {
        *d = match opcode {
            Opcode::MaskAnd => x && y,
            _ => x || y,
        };
    }
    Some(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal L1-tile register file evaluator"
)]
fn eval_tile_arith(
    opcode: Opcode,
    dst_idx: usize,
    a_idx: usize,
    b_idx: usize,
    tile_len: usize,
    f64_regs: &mut [[f64; L1_TILE_LEN]],
    scalars: &[f64],
    is_scalar: &[bool],
) -> Option<()> {
    if a_idx >= dst_idx || b_idx >= dst_idx {
        return None;
    }
    let a_is_scalar = *is_scalar.get(a_idx)?;
    let b_is_scalar = *is_scalar.get(b_idx)?;
    let (left, right) = f64_regs.split_at_mut(dst_idx);
    let dst = right.first_mut()?.get_mut(0..tile_len)?;

    let apply = |x: f64, y: f64| -> f64 {
        match opcode {
            Opcode::Add => x + y,
            Opcode::Sub => x - y,
            Opcode::Mul => x * y,
            Opcode::Div => x / y,
            Opcode::Min => {
                if x < y {
                    x
                } else {
                    y
                }
            }
            _ => {
                if x > y {
                    x
                } else {
                    y
                }
            }
        }
    };

    match (a_is_scalar, b_is_scalar) {
        (false, false) => {
            let a = left.get(a_idx)?.get(0..tile_len)?;
            let b = left.get(b_idx)?.get(0..tile_len)?;
            for ((d, &x), &y) in dst.iter_mut().zip(a.iter()).zip(b.iter()) {
                *d = apply(x, y);
            }
        }
        (false, true) => {
            let a = left.get(a_idx)?.get(0..tile_len)?;
            let s = *scalars.get(b_idx)?;
            for (d, &x) in dst.iter_mut().zip(a.iter()) {
                *d = apply(x, s);
            }
        }
        (true, false) => {
            let s = *scalars.get(a_idx)?;
            let b = left.get(b_idx)?.get(0..tile_len)?;
            for (d, &y) in dst.iter_mut().zip(b.iter()) {
                *d = apply(s, y);
            }
        }
        (true, true) => {
            let val = apply(*scalars.get(a_idx)?, *scalars.get(b_idx)?);
            dst.fill(val);
        }
    }
    Some(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal L1-tile ternary FMA evaluator"
)]
fn eval_tile_fma(
    dst_idx: usize,
    a_idx: usize,
    b_idx: usize,
    c_idx: usize,
    tile_len: usize,
    f64_regs: &mut [[f64; L1_TILE_LEN]],
    scalars: &[f64],
    is_scalar: &[bool],
) -> Option<()> {
    if a_idx >= dst_idx || b_idx >= dst_idx || c_idx >= dst_idx {
        return None;
    }
    let a_sc = *is_scalar.get(a_idx)?;
    let b_sc = *is_scalar.get(b_idx)?;
    let c_sc = *is_scalar.get(c_idx)?;
    let sa = *scalars.get(a_idx)?;
    let sb = *scalars.get(b_idx)?;
    let sc = *scalars.get(c_idx)?;
    let (left, right) = f64_regs.split_at_mut(dst_idx);
    let dst = right.first_mut()?.get_mut(0..tile_len)?;

    for (i, d) in dst.iter_mut().enumerate() {
        let va = if a_sc { sa } else { *left.get(a_idx)?.get(i)? };
        let vb = if b_sc { sb } else { *left.get(b_idx)?.get(i)? };
        let vc = if c_sc { sc } else { *left.get(c_idx)?.get(i)? };
        *d = va.mul_add(vb, vc);
    }
    Some(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal L1-tile predicate evaluator"
)]
fn eval_tile_cmp(
    opcode: Opcode,
    dst_idx: usize,
    a_idx: usize,
    b_idx: usize,
    tile_len: usize,
    f64_regs: &[[f64; L1_TILE_LEN]],
    mask_regs: &mut [[bool; L1_TILE_LEN]],
    scalars: &[f64],
    is_scalar: &[bool],
) -> Option<()> {
    let dst = mask_regs.get_mut(dst_idx)?.get_mut(0..tile_len)?;
    let cmp = |x: f64, y: f64| -> bool {
        match opcode {
            Opcode::CmpGt => x > y,
            Opcode::CmpLt => x < y,
            _ => x == y,
        }
    };
    let a_is_scalar = *is_scalar.get(a_idx)?;
    let b_is_scalar = *is_scalar.get(b_idx)?;
    match (a_is_scalar, b_is_scalar) {
        (false, true) => {
            let a = f64_regs.get(a_idx)?.get(0..tile_len)?;
            let thr = *scalars.get(b_idx)?;
            for (m, &x) in dst.iter_mut().zip(a.iter()) {
                *m = cmp(x, thr);
            }
        }
        (true, false) => {
            let thr = *scalars.get(a_idx)?;
            let b = f64_regs.get(b_idx)?.get(0..tile_len)?;
            for (m, &y) in dst.iter_mut().zip(b.iter()) {
                *m = cmp(thr, y);
            }
        }
        _ => {
            let a = f64_regs.get(a_idx)?.get(0..tile_len)?;
            let b = f64_regs.get(b_idx)?.get(0..tile_len)?;
            for ((m, &x), &y) in dst.iter_mut().zip(a.iter()).zip(b.iter()) {
                *m = cmp(x, y);
            }
        }
    }
    Some(())
}

/// Telemetry and schedule configuration for a single evaluated schedule candidate.
#[derive(Debug, Clone, PartialEq)]
pub struct AutotuneCandidate {
    /// Execution policy tested (`AutoL1Tile`, `SimdStream`, `MultiCore`).
    pub policy: ExecPolicy,
    /// Fusion group ID applied (`0` for unfused, `1` for fused).
    pub fusion_group: u8,
    /// Measured hardware telemetry for this candidate.
    pub telemetry: HardwareTelemetry,
}

/// `ReduceSum` in the order of the Tier 2 tile plan: one stencil sum per tile, folded from
/// `+0.0`, and per thread chunk first when the plan splits the column across threads.
fn sum_in_tile_order(col: &[f64], multicore: bool) -> f64 {
    let fold = |part: &[f64]| {
        part.chunks(L1_TILE_LEN)
            .fold(0.0f64, |total, tile| total + stencil_reduce_sum_f64x8(tile))
    };
    if multicore && col.len() >= MULTICORE_MIN_LEN {
        let (_, tiles_per_thread) = multicore_partition(col.len());
        col.chunks(tiles_per_thread * L1_TILE_LEN)
            .fold(0.0f64, |total, part| total + fold(part))
    } else {
        fold(col)
    }
}

/// Re-runs the whole program as Tier 0 does, except that every `ReduceSum` adds in Tier 2's
/// order. Returns `None` when Tier 2 has no tile plan (it then adds whole columns, like
/// Tier 0) or when the evaluation itself fails.
pub(crate) fn tier0_in_tier2_order(
    program: &RulProgram,
    inputs: &[&[f64]],
) -> Option<RuntimeValue> {
    verify_program(program).ok()?;
    if program.uses_structured_control_or_locals() {
        return None;
    }
    let live = compute_live_nodes(program);
    let plan = build_l1_tile_plan(program, &live)?;
    validate_inputs(program, inputs).ok()?;

    let mut values: Vec<EvalValue<'_>> = Vec::with_capacity(program.nodes.len());
    let mut intermediate_bytes = 0usize;
    let proof_window = default_proof_window(program);
    for (idx, frame) in program.nodes.iter().enumerate() {
        if !live.get(idx).copied().unwrap_or(false) {
            values.push(EvalValue::Unused);
            continue;
        }
        let val = match frame.opcode {
            Opcode::ReduceSum => match values.get(frame.in_a as usize)? {
                EvalValue::ColumnF64(col) => {
                    EvalValue::Scalar(sum_in_tile_order(col, plan.multicore))
                }
                _ => return None,
            },
            _ => eval_node_tier0(
                program,
                frame,
                u32::try_from(idx).ok()?,
                inputs,
                &values,
                proof_window,
                &mut intermediate_bytes,
            )
            .ok()?,
        };
        values.push(val);
    }
    values
        .get(program.output_node as usize)
        .cloned()?
        .into_runtime_value(program.output_node)
        .ok()
}

/// Differential check of a Tier 2 scalar against Tier 0, shared by `rul run` and
/// [`autotune_schedule`].
///
/// `f64` addition depends on its order, so when the Tier 0 whole-column result disagrees,
/// Tier 0 is evaluated again in Tier 2's order and compared with the same tolerance.
#[doc(hidden)]
#[must_use]
pub fn tier2_scalar_matches_tier0(
    program: &RulProgram,
    inputs: &[&[f64]],
    tier0: f64,
    tier2: f64,
) -> bool {
    scalars_equivalent_f64(tier0, tier2)
        || matches!(
            tier0_in_tier2_order(program, inputs),
            Some(RuntimeValue::Scalar(reordered)) if scalars_equivalent_f64(reordered, tier2)
        )
}

/// Result of running the automatic hardware schedule explorer (`autotune_schedule`).
#[derive(Debug, Clone, PartialEq)]
pub struct AutotuneReport {
    /// Winning `ScheduleHint` that achieved the highest `reward_score`.
    pub best_schedule: ScheduleHint,
    /// Hardware telemetry of the winning schedule.
    pub best_telemetry: HardwareTelemetry,
    /// Verified output value (guaranteed equivalent to Tier 0 Interpreter).
    pub output: RuntimeValue,
    /// All evaluated schedule candidates in exploration order.
    pub candidates: Vec<AutotuneCandidate>,
}

fn values_approx_equal(a: &RuntimeValue, b: &RuntimeValue) -> bool {
    match (a, b) {
        (RuntimeValue::Scalar(x), RuntimeValue::Scalar(y)) => scalars_equivalent_f64(*x, *y),
        (RuntimeValue::TypedScalar(x), RuntimeValue::TypedScalar(y)) => x == y,
        (RuntimeValue::ColumnF64(xs), RuntimeValue::ColumnF64(ys)) => {
            if xs.len() != ys.len() {
                return false;
            }
            xs.iter().zip(ys.iter()).all(|(&x, &y)| {
                let diff = (x - y).abs();
                let scale = x.abs().max(y.abs()).max(1.0);
                diff / scale <= 1e-9
            })
        }
        (RuntimeValue::ColumnMask(xs), RuntimeValue::ColumnMask(ys)) => xs == ys,
        _ => false,
    }
}

/// Automatically sweeps `ScheduleHint` policies (`AutoL1Tile`, `SimdStream`, `MultiCore`)
/// against `execute_tier2_with_zonemap`, verifies differential equivalence against
/// `execute_tier0_interpreter`, mutates `program` in-place with the winning schedule,
/// and returns the [`AutotuneReport`].
pub fn autotune_schedule(
    program: &mut RulProgram,
    inputs: &[&[f64]],
    zonemap_a0: Option<&ArenaZoneMap>,
) -> Result<AutotuneReport, ExecError> {
    let baseline = execute_tier0_interpreter(program, inputs)?;

    let schedule_space = [
        ScheduleHint {
            fusion_group: 0,
            policy: ExecPolicy::AutoL1Tile,
        },
        ScheduleHint {
            fusion_group: 1,
            policy: ExecPolicy::AutoL1Tile,
        },
        ScheduleHint {
            fusion_group: 1,
            policy: ExecPolicy::SimdStream,
        },
        ScheduleHint {
            fusion_group: 1,
            policy: ExecPolicy::MultiCore,
        },
    ];

    let mut candidates = Vec::with_capacity(schedule_space.len());
    let mut best_schedule = ScheduleHint::fused_simd(1);
    let mut best_telemetry: Option<HardwareTelemetry> = None;

    for sched in schedule_space {
        for node in &mut program.nodes {
            node.schedule = sched;
        }
        let rep = execute_tier2_with_zonemap(program, inputs, zonemap_a0)?;
        let equivalent = match (&baseline.output, &rep.output) {
            (RuntimeValue::Scalar(tier0), RuntimeValue::Scalar(tier2)) => {
                tier2_scalar_matches_tier0(program, inputs, *tier0, *tier2)
            }
            (tier0, tier2) => values_approx_equal(tier0, tier2),
        };
        if !equivalent {
            return Err(ExecError::ContractAssertionFailed {
                node_idx: program.output_node,
                observed: f64::NAN,
            });
        }

        let is_better = match &best_telemetry {
            None => true,
            Some(prev) => {
                rep.telemetry.reward_score > prev.reward_score
                    || ((rep.telemetry.reward_score - prev.reward_score).abs() <= f64::EPSILON
                        && rep.telemetry.exec_ns < prev.exec_ns)
            }
        };

        if is_better {
            best_schedule = sched;
            best_telemetry = Some(rep.telemetry);
        }

        candidates.push(AutotuneCandidate {
            policy: sched.policy,
            fusion_group: sched.fusion_group,
            telemetry: rep.telemetry,
        });
    }

    for node in &mut program.nodes {
        node.schedule = best_schedule;
    }

    Ok(AutotuneReport {
        best_schedule,
        best_telemetry: best_telemetry.unwrap_or(baseline.telemetry),
        output: baseline.output,
        candidates,
    })
}

/// Deterministic white-box execution trace entry for a single 128-bit [`NodeFrame`].
#[derive(Debug, Clone, PartialEq)]
pub struct NodeTraceEntry {
    /// 0-based index of the SSA node.
    pub node_idx: u32,
    /// Executed opcode.
    pub opcode: Opcode,
    /// True if this node is backward-reachable from `output_node`.
    pub is_live: bool,
    /// Runtime value category (`Scalar`, `ColumnF64`, `ColumnMask`).
    pub value_kind: &'static str,
    /// Number of elements produced (`1` for scalars).
    pub element_count: usize,
    /// Minimum finite value (or `0.0`/`1.0` for boolean masks).
    pub min_val: f64,
    /// Maximum finite value (or `0.0`/`1.0` for boolean masks).
    pub max_val: f64,
    /// Sum of values (or `true` count for boolean masks).
    pub sum_or_true_count: f64,
    /// Count of `NaN` or `±Infinity` values observed in this node's output.
    pub nan_or_inf_count: usize,
    /// Up to 4 sample values from the head of the node's output for human/agent inspection.
    pub sample_head: Vec<f64>,
}

/// Complete white-box execution trace report for a `.rl` program.
#[derive(Debug, Clone, PartialEq)]
pub struct ProgramTraceReport {
    /// Per-node execution trace entries in topological order `#0..#N-1`.
    pub entries: Vec<NodeTraceEntry>,
    /// Final verified output of the program.
    pub output: RuntimeValue,
    /// Execution telemetry from the trace run.
    pub telemetry: HardwareTelemetry,
}

/// Executes a `.rl` program in **White-Box Trace Mode**, recording deterministic per-node
/// statistics (`min`, `max`, `sum`, `nan_or_inf_count`, and sample head values) at every
/// SSA instruction `#0..#N-1`.
///
/// This eliminates any "black-box" opacity when auditing AI-generated `.rl` modules:
/// engineers and agents can pinpoint the exact node where a predicate, scaling factor,
/// or IEEE-754 `NaN`/`Inf` anomaly originates.
///
/// # Errors
/// Returns [`ExecError`] if static verification or node evaluation fails.
pub fn trace_program(
    program: &RulProgram,
    inputs: &[&[f64]],
) -> Result<ProgramTraceReport, ExecError> {
    let t_verify = monotonic_now();
    verify_program(program).map_err(ExecError::VerificationFailed)?;
    let verify_ns = u64::try_from(t_verify.elapsed().as_nanos()).unwrap_or(u64::MAX);

    let elements_processed = validate_inputs(program, inputs)?;
    let live = compute_live_nodes(program);

    let t_exec = monotonic_now();
    let mut entries: Vec<NodeTraceEntry> = Vec::with_capacity(program.nodes.len());
    let (values, intermediate_bytes) = if program.uses_structured_control_or_locals() {
        let (vals, inter_bytes, _out_bytes) = eval_structured_tier0(program, inputs, &[])?;
        for (idx, frame) in program.nodes.iter().enumerate() {
            let node_idx = u32::try_from(idx).unwrap_or(u32::MAX);
            let is_live = live.get(idx).copied().unwrap_or(false);
            let val = vals.get(idx).unwrap_or(&EvalValue::Unused);
            entries.push(summarize_eval_value(node_idx, frame.opcode, is_live, val));
        }
        (vals, inter_bytes)
    } else {
        let mut vals: Vec<EvalValue<'_>> = Vec::with_capacity(program.nodes.len());
        let mut inter_bytes = 0usize;
        let proof_window = default_proof_window(program);
        for (idx, frame) in program.nodes.iter().enumerate() {
            let node_idx = u32::try_from(idx).unwrap_or(u32::MAX);
            let is_live = live.get(idx).copied().unwrap_or(false);
            let val = eval_node_tier0(
                program,
                frame,
                node_idx,
                inputs,
                &vals,
                proof_window,
                &mut inter_bytes,
            )?;
            let entry = summarize_eval_value(node_idx, frame.opcode, is_live, &val);
            entries.push(entry);
            vals.push(val);
        }
        (vals, inter_bytes)
    };

    let exec_ns = u64::try_from(t_exec.elapsed().as_nanos()).unwrap_or(u64::MAX);
    let out_eval = values
        .get(program.output_node as usize)
        .cloned()
        .ok_or(ExecError::InvalidOperandState(program.output_node))?;
    let output = out_eval.into_runtime_value(program.output_node)?;

    Ok(ProgramTraceReport {
        entries,
        output,
        telemetry: build_telemetry(verify_ns, exec_ns, elements_processed, intermediate_bytes),
    })
}

fn summarize_eval_value(
    node_idx: u32,
    opcode: Opcode,
    is_live: bool,
    val: &EvalValue<'_>,
) -> NodeTraceEntry {
    match val {
        EvalValue::Scalar(x) => NodeTraceEntry {
            node_idx,
            opcode,
            is_live,
            value_kind: "Scalar",
            element_count: 1,
            min_val: *x,
            max_val: *x,
            sum_or_true_count: *x,
            nan_or_inf_count: usize::from(!x.is_finite()),
            sample_head: vec![*x],
        },
        EvalValue::ScalarI64(v) => {
            #[expect(
                clippy::cast_precision_loss,
                reason = "human-readable trace summary converts i64 scalar to approximate f64 display metric"
            )]
            let approx = *v as f64;
            NodeTraceEntry {
                node_idx,
                opcode,
                is_live,
                value_kind: "ScalarI64",
                element_count: 1,
                min_val: approx,
                max_val: approx,
                sum_or_true_count: approx,
                nan_or_inf_count: 0,
                sample_head: vec![approx],
            }
        }
        EvalValue::ScalarU8(v) => {
            let approx = f64::from(*v);
            NodeTraceEntry {
                node_idx,
                opcode,
                is_live,
                value_kind: "ScalarU8",
                element_count: 1,
                min_val: approx,
                max_val: approx,
                sum_or_true_count: approx,
                nan_or_inf_count: 0,
                sample_head: vec![approx],
            }
        }
        EvalValue::ScalarMask(b) => {
            let bit = if *b { 1.0 } else { 0.0 };
            NodeTraceEntry {
                node_idx,
                opcode,
                is_live,
                value_kind: "ScalarMask",
                element_count: 1,
                min_val: bit,
                max_val: bit,
                sum_or_true_count: bit,
                nan_or_inf_count: 0,
                sample_head: vec![bit],
            }
        }
        EvalValue::ColumnF64(col) => {
            let mut min_v = f64::INFINITY;
            let mut max_v = f64::NEG_INFINITY;
            let mut sum_v = 0.0f64;
            let mut non_finite = 0usize;
            for &x in col.iter() {
                if !x.is_finite() {
                    non_finite = non_finite.saturating_add(1);
                } else {
                    if x < min_v {
                        min_v = x;
                    }
                    if x > max_v {
                        max_v = x;
                    }
                }
                sum_v += x;
            }
            if min_v == f64::INFINITY {
                min_v = f64::NAN;
                max_v = f64::NAN;
            }
            let sample_head: Vec<f64> = col.iter().take(4).copied().collect();
            NodeTraceEntry {
                node_idx,
                opcode,
                is_live,
                value_kind: "ColumnF64",
                element_count: col.len(),
                min_val: min_v,
                max_val: max_v,
                sum_or_true_count: sum_v,
                nan_or_inf_count: non_finite,
                sample_head,
            }
        }
        EvalValue::ColumnMask(mask) => {
            let trues = mask.iter().filter(|&&b| b).count();
            let min_v = if trues == mask.len() && !mask.is_empty() {
                1.0
            } else {
                0.0
            };
            let max_v = if trues > 0 { 1.0 } else { 0.0 };
            let sample_head: Vec<f64> = mask
                .iter()
                .take(4)
                .map(|&b| if b { 1.0 } else { 0.0 })
                .collect();
            NodeTraceEntry {
                node_idx,
                opcode,
                is_live,
                value_kind: "ColumnMask",
                element_count: mask.len(),
                min_val: min_v,
                max_val: max_v,
                sum_or_true_count: trues as f64,
                nan_or_inf_count: 0,
                sample_head,
            }
        }
        EvalValue::FfiBuf(buf) => {
            let elem_count = buf.slice.map_or(0, |(_off, len)| len);
            NodeTraceEntry {
                node_idx,
                opcode,
                is_live,
                value_kind: "FfiBuf",
                element_count: elem_count,
                min_val: 0.0,
                max_val: 0.0,
                sum_or_true_count: 0.0,
                nan_or_inf_count: 0,
                sample_head: Vec::new(),
            }
        }
        EvalValue::Unused => NodeTraceEntry {
            node_idx,
            opcode,
            is_live,
            value_kind: "Unused",
            element_count: 0,
            min_val: 0.0,
            max_val: 0.0,
            sum_or_true_count: 0.0,
            nan_or_inf_count: 0,
            sample_head: Vec::new(),
        },
    }
}

/// Formats a [`ProgramTraceReport`] as a deterministic human- and agent-readable
/// white-box inspection table.
#[must_use]
pub fn format_trace_table(report: &ProgramTraceReport) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(512 + report.entries.len() * 128);
    let _ = writeln!(
        out,
        "=== RUL (.rl) WHITE-BOX EXECUTION TRACE ({} SSA Nodes) ===",
        report.entries.len()
    );
    let _ = writeln!(
        out,
        "{:<6} {:<15} {:<5} {:<11} {:>8} {:>12} {:>12} {:>14} {:>7}  SAMPLE[0..4]",
        "NODE", "OPCODE", "LIVE", "KIND", "LEN", "MIN", "MAX", "SUM/TRUES", "NAN/INF"
    );
    for e in &report.entries {
        let preview: Vec<String> = e.sample_head.iter().map(|v| format!("{v:.3}")).collect();
        let _ = writeln!(
            out,
            "#{:<5} {:<15} {:<5} {:<11} {:>8} {:>12.4} {:>12.4} {:>14.4} {:>7}  [{}]",
            e.node_idx,
            format!("{:?}", e.opcode),
            if e.is_live { "yes" } else { "dead" },
            e.value_kind,
            e.element_count,
            e.min_val,
            e.max_val,
            e.sum_or_true_count,
            e.nan_or_inf_count,
            preview.join(", ")
        );
    }
    out
}

#[cfg(test)]
mod tier0_ffi_bridge_tests {
    use super::*;
    use crate::bytecode::{FfiImport, FFI_IMPORT_WORKER_SAFE};

    #[test]
    fn test_tier0_ffi_bridge_single_conn_drop_does_not_block_on_stderr() -> Result<(), String> {
        let ffi_meta = FfiMetadata {
            libs: vec!["libc.so.6".to_owned()],
            imports: vec![FfiImport {
                lib_idx: 0,
                arity: 1,
                ret: FfiRetKind::I64,
                params: [
                    FfiParamKind::PtrRo,
                    FfiParamKind::I64,
                    FfiParamKind::I64,
                    FfiParamKind::I64,
                    FfiParamKind::I64,
                    FfiParamKind::I64,
                ],
                import_flags: FFI_IMPORT_WORKER_SAFE,
                sym: "strlen".to_owned(),
            }],
        };

        let bridge =
            Tier0FfiBridge::spawn(&ffi_meta).map_err(|e| format!("spawn bridge failed: {e}"))?;

        // Verify socket directory has strict 0700 permissions on Unix.
        #[cfg(unix)]
        {
            let dir_mode = fs::metadata(&bridge.sock_dir)
                .map_err(|e| format!("stat sock_dir failed: {e}"))?
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(dir_mode, 0o700, "AF_UNIX socket dir must be 0700");
        }

        let mut conn1 = bridge
            .connect()
            .map_err(|e| format!("connect conn1 failed: {e}"))?;
        let mut conn2 = bridge
            .connect()
            .map_err(|e| format!("connect conn2 failed: {e}"))?;

        // Warm up conn1 with a normal buffer call so buf_slots[0] is allocated.
        let hello = b"hello\0".to_vec();
        let (len1, _) = conn1
            .invoke(
                0,
                &[2, 0, 0, 0, 0, 0],
                &[u64::try_from(hello.len()).unwrap_or(0), 0, 0, 0, 0, 0],
                &[Some(hello), None, None, None, None, None],
            )
            .map_err(|e| format!("conn1 warm call failed: {e}"))?;
        assert_eq!(len1, 5);

        // Trigger per-connection `conn_cleanup` via an overflowing buffer length (`u64::MAX`) while
        // the bridge process remains alive. `invoke` must return `Err(FfiBridgeFailed)` without
        // blocking indefinitely on `stderr.read_to_string()`.
        let err = conn1.invoke(
            0,
            &[2, 0, 0, 0, 0, 0],
            &[u64::MAX, 0, 0, 0, 0, 0],
            &[None, None, None, None, None, None],
        );
        assert!(
            matches!(err, Err(ExecError::FfiBridgeFailed(_))),
            "expected FfiBridgeFailed when single conn drops, got {err:?}"
        );

        // A second live connection on the same bridge must still succeed cleanly.
        let world = b"world!\0".to_vec();
        let (len2, _) = conn2
            .invoke(
                0,
                &[2, 0, 0, 0, 0, 0],
                &[u64::try_from(world.len()).unwrap_or(0), 0, 0, 0, 0, 0],
                &[Some(world), None, None, None, None, None],
            )
            .map_err(|e| format!("conn2 call after conn1 drop failed: {e}"))?;
        assert_eq!(len2, 6);
        Ok(())
    }

    #[test]
    fn test_tcp_stream_peek_epoll_events_connection_aborted_matches_reset() {
        let reset: std::io::Result<usize> = Err(std::io::Error::new(
            std::io::ErrorKind::ConnectionReset,
            "WSAECONNRESET",
        ));
        let aborted: std::io::Result<usize> = Err(std::io::Error::new(
            std::io::ErrorKind::ConnectionAborted,
            "WSAECONNABORTED",
        ));
        let would_block: std::io::Result<usize> = Err(std::io::Error::new(
            std::io::ErrorKind::WouldBlock,
            "EAGAIN",
        ));
        let other: std::io::Result<usize> = Err(std::io::Error::other("other"));

        for (want_in, want_out) in [(true, true), (true, false), (false, true), (false, false)] {
            let expected_hup =
                (if want_out { 4 } else { 0 }) | (if want_in { 1 } else { 0 }) | 8 | 16;
            assert_eq!(
                tcp_stream_peek_epoll_events(&reset, want_in, want_out),
                expected_hup
            );
            assert_eq!(
                tcp_stream_peek_epoll_events(&aborted, want_in, want_out),
                expected_hup
            );
            assert_eq!(
                tcp_stream_peek_epoll_events(&would_block, want_in, want_out),
                if want_out { 4 } else { 0 }
            );
            assert_eq!(
                tcp_stream_peek_epoll_events(&other, want_in, want_out),
                (if want_out { 4 } else { 0 }) | 8
            );
            assert_eq!(
                tcp_stream_peek_epoll_events(&Ok(0), want_in, want_out),
                (if want_out { 4 } else { 0 }) | (if want_in { 1 } else { 0 })
            );
        }
    }
}
