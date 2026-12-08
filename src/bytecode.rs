//! Binary format definitions for Rul (`.rl`) programs.
//!
//! Every Rul instruction is a fixed-size 128-bit (16-byte) [`NodeFrame`] carrying:
//! `Algorithm (Opcode + TypeLane) + Schedule (ScheduleHint) + Proof (ProofIdx + TokenOp)`.

use std::fmt;

/// Magic header bytes identifying a Rul v0.1–v1.0 `.rl` binary image (`minor = 0`).
pub const RL_MAGIC: [u8; 8] = *b"RUL\x00\x01\x00\x00\x00";

/// Magic header bytes identifying a Rul v1.1 `.rl` binary image (`minor = 1`).
pub const RL_MAGIC_V1_1: [u8; 8] = *b"RUL\x00\x01\x01\x00\x00";

/// Size in bytes of the fixed `RulHeader`.
pub const RL_HEADER_SIZE: usize = 64;

/// Size in bytes of each [`ArenaDescriptor`], [`ProofEntry`], and [`NodeFrame`].
pub const RL_FRAME_SIZE: usize = 16;

/// Maximum number of descriptors or nodes permitted in a bounded `.rl` load.
pub const MAX_SECTION_ITEMS: u32 = 1_000_000;

/// Maximum number of statically declared growable region slots (`0..64`).
pub const MAX_REGION_SLOTS: usize = 64;

/// Maximum permitted byte capacity of a single declared region (`256 MiB`).
pub const MAX_REGION_BYTES: usize = 256 * 1024 * 1024;

/// Maximum number of statically declared bounded MPMC channel slots (`0..64`).
pub const MAX_CHAN_SLOTS: usize = 64;

/// Maximum permitted ring capacity of a single statically declared channel (`1..=65_536`).
pub const MAX_CHAN_CAPACITY: u32 = 65_536;

/// Size in bytes of each 64-byte cache-line-aligned shared channel header in AOT runtime memory.
pub const CHAN_HEADER_BYTES: u64 = 64;

/// Size in bytes of each ring entry (`ptr_or_val`, `len`, `cap_bytes`, `reserved`) in AOT runtime memory.
pub const CHAN_RING_ENTRY_BYTES: u64 = 32;

/// Computes the 64-byte cache-line-aligned byte size of a single shared channel header + ring buffer.
#[must_use]
pub const fn chan_block_bytes(capacity: u32) -> u64 {
    let raw =
        CHAN_HEADER_BYTES.saturating_add((capacity as u64).saturating_mul(CHAN_RING_ENTRY_BYTES));
    raw.div_ceil(64).saturating_mul(64)
}

/// Computes the exact 4096-byte page-aligned byte size of the shared channel arena mapped by AOT
/// for the given declared channels (`0` when no channels are declared).
#[must_use]
pub fn shared_chan_arena_bytes(chans: &[Option<ChanDeclInfo>; MAX_CHAN_SLOTS]) -> u64 {
    let mut total: u64 = 0;
    for decl in chans.iter().flatten() {
        total = total.saturating_add(chan_block_bytes(decl.capacity));
    }
    if total == 0 {
        0
    } else {
        total.div_ceil(4096).saturating_mul(4096)
    }
}

/// Maximum number of live function activations (entry function included) permitted by the ISA.
pub const MAX_CALL_DEPTH: u32 = 4096;

/// Maximum sum of ISA frame units across live function activations (`1 << 20` units = `8 MiB`).
pub const MAX_STACK_UNITS: u32 = 1 << 20;

/// Maximum number of nodes permitted in a single `Func`..`End` scope (`< 0xFFFF` sentinel).
pub const MAX_FUNC_NODES: usize = 65_535;

/// Sentinel packed 16-bit operand value indicating an unused argument slot in `Call` / `CallArg`.
pub const CALL_ARG_SENTINEL: u16 = 0xFFFF;

/// Sentinel `bound_lo` value in [`ProofRuleKind::FuncRegionEffect`] declaring an empty function region footprint (`dom(f) = 0`).
pub const REGION_FOOTPRINT_NONE: u32 = 0xFFFF;

/// Maximum permitted byte length of Section 5a (`const_data`: `8 MiB`).
pub const MAX_CONST_DATA_BYTES: u32 = 8 * 1024 * 1024;

/// Maximum permitted byte length of Section 5b (`link_meta`: `2 MiB`).
pub const MAX_LINK_META_BYTES: u32 = 2 * 1024 * 1024;

/// Magic header bytes identifying canonical Section 5b (`link_meta`) module symbol metadata.
pub const LINK_META_MAGIC: [u8; 4] = *b"RLMK";

/// Binary schema version of Section 5b (`link_meta`).
pub const LINK_META_VERSION: u16 = 1;

/// Maximum permitted number of export/import declarations in Section 5b (`link_meta`).
pub const MAX_LINK_ENTRIES: usize = 4096;

/// Maximum permitted ASCII byte length of a single exported or imported symbol name.
pub const MAX_LINK_NAME_LEN: usize = 128;

/// Maximum permitted byte length of Section 5c (`ffi_meta`: `2 MiB`).
pub const MAX_FFI_META_BYTES: u32 = 2 * 1024 * 1024;

/// Magic header bytes identifying canonical Section 5c (`ffi_meta`) foreign-function import table.
pub const FFI_META_MAGIC: [u8; 4] = *b"RLFF";

/// Binary schema version of Section 5c (`ffi_meta`, `RLFF` v1 — main-thread only imports).
pub const FFI_META_VERSION: u8 = 1;

/// Binary schema version of Section 5c (`ffi_meta`, `RLFF` v2 — adds per-import `import_flags: u16`).
pub const FFI_META_VERSION_V2: u8 = 2;

/// Section 5c (`RLFF` v2) `import_flags` bit permitting `TaskSpawn` worker threads to invoke this import.
pub const FFI_IMPORT_WORKER_SAFE: u16 = 0x0001;

/// Maximum permitted number of deduplicated SONAME library entries in Section 5c (`ffi_meta`).
pub const MAX_FFI_LIBS: usize = 4096;

/// Maximum permitted number of foreign-function imports in Section 5c (`ffi_meta`).
pub const MAX_FFI_IMPORTS: usize = 4096;

/// Maximum permitted ASCII byte length of a single SONAME library name in Section 5c (`ffi_meta`).
pub const MAX_FFI_LIB_NAME_LEN: usize = 128;

/// Maximum permitted ASCII byte length of a single C symbol identifier in Section 5c (`ffi_meta`).
pub const MAX_FFI_SYM_NAME_LEN: usize = 128;

/// Maximum permitted parameter count (`0..=6`) for a System V AMD64 C ABI foreign function.
pub const MAX_FFI_ARITY: usize = 6;

/// Maximum permitted byte length of Section 5d (`export_meta`: `2 MiB`).
pub const MAX_EXPORT_META_BYTES: u32 = 2 * 1024 * 1024;

/// Magic header bytes identifying canonical Section 5d (`export_meta`) C-ABI export table.
pub const EXPORT_META_MAGIC: [u8; 4] = *b"RLFX";

/// Binary schema version of Section 5d (`export_meta`).
pub const EXPORT_META_VERSION: u8 = 1;

/// Maximum permitted number of C-ABI exported symbols in Section 5d (`export_meta`).
pub const MAX_C_EXPORTS: usize = 4096;

/// Maximum permitted ASCII byte length of a single C-ABI exported symbol identifier in Section 5d.
pub const MAX_C_EXPORT_SYM_LEN: usize = 128;

/// Maximum permitted C-ABI parameter count (`0..=6`) for an exported shared-library function.
pub const MAX_C_EXPORT_ARITY: usize = 6;

/// C-ABI status code: exported function completed normally.
pub const RUL_ABI_OK: i32 = 0;

/// C-ABI status code: `const rul_slice_t *` or `rul_slice_mut_t *` descriptor pointer was `NULL`.
pub const RUL_ABI_ERR_NULL_DESC: i32 = -1;

/// C-ABI status code: `byte_len > 0` with `ptr == NULL`, misaligned `ptr`, or `ptr + byte_len` overflow.
pub const RUL_ABI_ERR_BAD_PTR: i32 = -2;

/// C-ABI status code: `byte_len` not a multiple of element width or element length outside `[min_len, max_len]`.
pub const RUL_ABI_ERR_BOUNDS: i32 = -3;

/// C-ABI status code: two active caller buffers with `byte_len > 0` have overlapping byte ranges.
pub const RUL_ABI_ERR_OVERLAP: i32 = -4;

/// Pure descriptor of a caller buffer argument checked at the C-ABI shared-library boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CAbiSliceCheck {
    /// Whether the outer `rul_slice_t *` / `rul_slice_mut_t *` pointer is `NULL`.
    pub desc_is_null: bool,
    /// Raw byte address `desc->ptr`.
    pub ptr: u64,
    /// Raw byte length `desc->byte_len`.
    pub byte_len: u64,
    /// Element width in bytes (`1` for `U8`, `8` for `I64`/`F64`).
    pub elem_bytes: u64,
    /// Declared minimum element length (`RegionDecl.min_len`).
    pub min_len: u64,
    /// Declared maximum element length (`RegionDecl.max_len`).
    pub max_len: u64,
}

/// Validates C-ABI caller buffer descriptors before entering a Rul exported function.
///
/// Enforces deterministic fail-closed status codes matching the native `x86_64` and `AArch64`
/// `ET_DYN` export prologues:
/// - `0` ([`RUL_ABI_OK`]): all descriptors are valid and pairwise non-overlapping.
/// - `-1` ([`RUL_ABI_ERR_NULL_DESC`]): descriptor pointer is `NULL`.
/// - `-2` ([`RUL_ABI_ERR_BAD_PTR`]): `byte_len > 0` with `ptr == 0`, misaligned `ptr`, or `ptr + byte_len` overflow.
/// - `-3` ([`RUL_ABI_ERR_BOUNDS`]): `byte_len % elem_bytes != 0` or `elem_len` outside `[min_len, max_len]`.
/// - `-4` ([`RUL_ABI_ERR_OVERLAP`]): two active slices with `byte_len > 0` overlap in address space.
#[must_use]
pub fn validate_c_abi_slice_bounds_and_non_overlap(slices: &[CAbiSliceCheck]) -> i32 {
    for s in slices {
        if s.desc_is_null {
            return RUL_ABI_ERR_NULL_DESC;
        }
        if s.elem_bytes != 1 && s.elem_bytes != 8 {
            return RUL_ABI_ERR_BAD_PTR;
        }
        if s.byte_len > 0 {
            if s.ptr == 0 {
                return RUL_ABI_ERR_BAD_PTR;
            }
            if (s.ptr & (s.elem_bytes - 1)) != 0 {
                return RUL_ABI_ERR_BAD_PTR;
            }
            if s.ptr.checked_add(s.byte_len).is_none() {
                return RUL_ABI_ERR_BAD_PTR;
            }
        }
        if (s.byte_len & (s.elem_bytes - 1)) != 0 {
            return RUL_ABI_ERR_BOUNDS;
        }
        let elem_len = if s.elem_bytes == 8 {
            s.byte_len >> 3
        } else {
            s.byte_len
        };
        if elem_len < s.min_len || elem_len > s.max_len {
            return RUL_ABI_ERR_BOUNDS;
        }
    }
    for (i, a) in slices.iter().enumerate() {
        if a.byte_len == 0 {
            continue;
        }
        let a_end = a.ptr.saturating_add(a.byte_len);
        for b in slices.iter().skip(i + 1) {
            if b.byte_len == 0 {
                continue;
            }
            let b_end = b.ptr.saturating_add(b.byte_len);
            if a.ptr < b_end && b.ptr < a_end {
                return RUL_ABI_ERR_OVERLAP;
            }
        }
    }
    RUL_ABI_OK
}

/// Maximum permitted number of table entries in a [`ProofRuleKind::BrTableSpec`] or [`ProofRuleKind::CallTable`].
pub const MAX_TABLE_ENTRIES: u32 = 4096;

/// Number of 32-byte AVX2 transcendental math constant & scratch slots (`Ln`/`Exp`) in a columnar stack frame.
pub const COLUMNAR_MATH_TOTAL_SLOTS: usize = 38;

/// Computes the ISA-defined stack budget in 8-byte frame units for a function spanning `node_count` nodes.
#[must_use]
pub const fn func_frame_units(node_count: usize) -> u32 {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "verified function scopes contain at most MAX_FUNC_NODES (65_535) nodes"
    )]
    let count_u32 = node_count as u32;
    72_u32.saturating_add(count_u32)
}

/// Computes the exact worst-case stack budget in 8-byte frame units for a Columnar Kernel `Func`
/// (which aligns `rsp` to 32 bytes and allocates 32-byte AVX2 `YMM` node slots, 64-byte 8-lane
/// reduction accumulators, and optional `COLUMNAR_MATH_TOTAL_SLOTS * 32` math slots).
#[must_use]
pub const fn columnar_func_frame_units(
    node_count: usize,
    reduction_count: usize,
    has_vec_math: bool,
) -> u32 {
    let math_bytes = if has_vec_math {
        COLUMNAR_MATH_TOTAL_SLOTS.saturating_mul(32)
    } else {
        0
    };
    let raw_frame = 128usize
        .saturating_add(node_count.saturating_mul(32))
        .saturating_add(reduction_count.saturating_mul(64))
        .saturating_add(math_bytes);
    let aligned_frame = raw_frame.div_ceil(32).saturating_mul(32);
    // 8B return address + 7 * 8B saved GPRs + up to 24B 32-byte alignment padding = 88B.
    let total_bytes = aligned_frame.saturating_add(88);
    let units = total_bytes.div_ceil(8);
    let base = func_frame_units(node_count) as usize;
    let final_units = if units > base { units } else { base };
    #[expect(
        clippy::cast_possible_truncation,
        reason = "verified columnar kernel frames fit well within u32 stack units"
    )]
    {
        final_units as u32
    }
}

/// Capability bit: Pure compute only (no external I/O allowed).
pub const CAP_NONE: u64 = 0x00;
/// Capability bit: Lock-free network ring enqueue/dequeue allowed.
pub const CAP_NET_RING: u64 = 0x01;
/// Capability bit: Direct NVMe/storage DMA allowed.
pub const CAP_STORAGE_DMA: u64 = 0x02;
/// Capability bit: Heterogeneous GPU/NPU queue dispatch allowed.
pub const CAP_GPU_DISPATCH: u64 = 0x04;
/// Capability bit: Unrestricted unbounded loops allowed without a static `LoopBound` proof.
pub const CAP_DIVERGE: u64 = 0x08;
/// Capability bit: Read-only filesystem access (`SysOpenAt` read modes, `SysRead` on file FDs, `SysStat`, `SysClose`).
pub const CAP_FS_READ: u64 = 0x10;
/// Capability bit: Mutating filesystem access (`SysOpenAt` write/create/trunc/append modes, `SysWrite` on file FDs, `SysClose`).
pub const CAP_FS_WRITE: u64 = 0x20;
/// Capability bit: OS POSIX/BSD network sockets and `epoll` (distinct from hardware `CAP_NET_RING = 0x01`).
pub const CAP_NET: u64 = 0x40;
/// Capability bit: OS clock access (`SysClockGettime`).
pub const CAP_CLOCK: u64 = 0x80;
/// Capability bit: Standard streams (`fd 0` read, `fd 1/2` write), process arguments (`SysArgc`/`SysArgv`), and clean exit (`SysExit`).
pub const CAP_STDIO: u64 = 0x100;
/// Capability bit: Concurrency primitives (bounded MPMC channels and structured task ops).
pub const CAP_TASK: u64 = 0x200;
/// Capability bit: Foreign Function Interface (`FfiBuf`, `FfiCall`, and Section 5c `ffi_meta`).
pub const CAP_FFI: u64 = 0x400;
/// Combined bitmask of all OS I/O & host-environment capability bits (`CAP_FS_READ | CAP_FS_WRITE | CAP_NET | CAP_CLOCK | CAP_STDIO | CAP_FFI`).
pub const CAP_OS_IO_MASK: u64 =
    CAP_FS_READ | CAP_FS_WRITE | CAP_NET | CAP_CLOCK | CAP_STDIO | CAP_FFI;

/// Linux `AT_FDCWD` sentinel (`-100`) for `SysOpenAt` and `SysStat`.
pub const SYS_AT_FDCWD: i64 = -100;
/// Linux `O_RDONLY` (`0`) access mode for `SysOpenAt`.
pub const SYS_O_RDONLY: i64 = 0;
/// Linux `O_WRONLY` (`1`) access mode for `SysOpenAt`.
pub const SYS_O_WRONLY: i64 = 1;
/// Linux `O_RDWR` (`2`) access mode for `SysOpenAt`.
pub const SYS_O_RDWR: i64 = 2;
/// Linux `O_CREAT` (`64`) flag for `SysOpenAt`.
pub const SYS_O_CREAT: i64 = 64;
/// Linux `O_EXCL` (`128`) flag for `SysOpenAt`.
pub const SYS_O_EXCL: i64 = 128;
/// Linux `O_TRUNC` (`512`) flag for `SysOpenAt`.
pub const SYS_O_TRUNC: i64 = 512;
/// Linux `O_APPEND` (`1024`) flag for `SysOpenAt`.
pub const SYS_O_APPEND: i64 = 1024;
/// Linux `O_NONBLOCK` (`2048`) flag for `SysOpenAt`.
pub const SYS_O_NONBLOCK: i64 = 2048;
/// Linux `O_DIRECTORY` (`65536`) flag for `SysOpenAt`.
pub const SYS_O_DIRECTORY: i64 = 65536;
/// Linux `O_CLOEXEC` (`524288`) flag for `SysOpenAt` (always OR-ed automatically).
pub const SYS_O_CLOEXEC: i64 = 524_288;
/// Bitmask of all Linux `openat` flags permitted by `SysOpenAt`.
pub const ALLOWED_OPEN_FLAGS: i64 = SYS_O_RDONLY
    | SYS_O_WRONLY
    | SYS_O_RDWR
    | SYS_O_CREAT
    | SYS_O_EXCL
    | SYS_O_TRUNC
    | SYS_O_APPEND
    | SYS_O_NONBLOCK
    | SYS_O_DIRECTORY
    | SYS_O_CLOEXEC;
/// Linux `AT_SYMLINK_NOFOLLOW` (`0x100`) flag for path-mode `SysStat`.
pub const SYS_AT_SYMLINK_NOFOLLOW: i64 = 0x100;
/// Bitmask of all `newfstatat` flags permitted by `SysStat`.
pub const ALLOWED_STAT_FLAGS: i64 = SYS_AT_SYMLINK_NOFOLLOW;
/// Linux `CLOCK_REALTIME` (`0`) clock ID for `SysClockGettime`.
pub const SYS_CLOCK_REALTIME: i64 = 0;
/// Linux `CLOCK_MONOTONIC` (`1`) clock ID for `SysClockGettime`.
pub const SYS_CLOCK_MONOTONIC: i64 = 1;
/// Maximum byte buffer size (including NUL terminator) for OS paths in `SysOpenAt` and `SysStat`.
pub const SYS_MAX_PATH_BYTES: usize = 4096;

/// Linux `AF_INET` (`2`) IPv4 address family for `SysSocket` and `sockaddr_in`.
pub const SYS_AF_INET: i64 = 2;
/// Linux `AF_INET6` (`10`) IPv6 address family for `SysSocket` and `sockaddr_in6`.
pub const SYS_AF_INET6: i64 = 10;
/// Linux `SOCK_STREAM` (`1`) TCP socket type for `SysSocket`.
pub const SYS_SOCK_STREAM: i64 = 1;
/// Linux `SOCK_DGRAM` (`2`) UDP socket type for `SysSocket`.
pub const SYS_SOCK_DGRAM: i64 = 2;
/// Linux `SOCK_NONBLOCK` (`0x800`) flag for `SysSocket` and `SysAccept`.
pub const SYS_SOCK_NONBLOCK: i64 = 0x800;
/// Linux `SOCK_CLOEXEC` (`0x80000`) flag for `SysSocket` and `SysAccept` (always OR-ed automatically).
pub const SYS_SOCK_CLOEXEC: i64 = 0x80000;
/// Bitmask of all socket creation/accept flags permitted by `SysSocket` and `SysAccept`.
pub const ALLOWED_SOCK_FLAGS: i64 = SYS_SOCK_NONBLOCK | SYS_SOCK_CLOEXEC;
/// Portable `SysSetsockopt` option kind: `SO_REUSEADDR` (`1`).
pub const SYS_SOCKOPT_REUSEADDR: i64 = 1;
/// Portable `SysSetsockopt` option kind: `TCP_NODELAY` (`2`).
pub const SYS_SOCKOPT_TCP_NODELAY: i64 = 2;
/// Portable `SysSetsockopt` option kind: `SO_REUSEPORT` (`3`).
pub const SYS_SOCKOPT_REUSEPORT: i64 = 3;
/// Canonical byte length of Linux `struct sockaddr_in` (`AF_INET`).
pub const SYS_SOCKADDR_IN_LEN: usize = 16;
/// Canonical byte length of Linux `struct sockaddr_in6` (`AF_INET6`).
pub const SYS_SOCKADDR_IN6_LEN: usize = 28;
/// Linux `EPOLL_CLOEXEC` (`0x80000`) flag for `SysEpollCreate` (always OR-ed automatically).
pub const SYS_EPOLL_CLOEXEC: i64 = 0x80000;
/// Bitmask of all flags permitted by `SysEpollCreate`.
pub const ALLOWED_EPOLL_CREATE_FLAGS: i64 = SYS_EPOLL_CLOEXEC;
/// Linux `EPOLL_CTL_ADD` (`1`) operation for `SysEpollCtl`.
pub const SYS_EPOLL_CTL_ADD: i64 = 1;
/// Linux `EPOLL_CTL_DEL` (`2`) operation for `SysEpollCtl`.
pub const SYS_EPOLL_CTL_DEL: i64 = 2;
/// Linux `EPOLL_CTL_MOD` (`3`) operation for `SysEpollCtl`.
pub const SYS_EPOLL_CTL_MOD: i64 = 3;
/// Linux `EPOLLIN` (`1`) readiness bit for `SysEpollCtl` / `SysEpollWait`.
pub const SYS_EPOLLIN: i64 = 1;
/// Linux `EPOLLOUT` (`4`) readiness bit for `SysEpollCtl` / `SysEpollWait`.
pub const SYS_EPOLLOUT: i64 = 4;
/// Linux `EPOLLERR` (`8`) readiness bit for `SysEpollCtl` / `SysEpollWait`.
pub const SYS_EPOLLERR: i64 = 8;
/// Linux `EPOLLHUP` (`16`) readiness bit for `SysEpollCtl` / `SysEpollWait`.
pub const SYS_EPOLLHUP: i64 = 16;
/// Bitmask of all readiness event bits permitted by `SysEpollCtl` (`0x1D`).
pub const ALLOWED_EPOLL_EVENTS: i64 = SYS_EPOLLIN | SYS_EPOLLOUT | SYS_EPOLLERR | SYS_EPOLLHUP;
/// Maximum `max_events` permitted in a single `SysEpollWait` call (`1..=1024`).
pub const SYS_EPOLL_MAX_EVENTS: i64 = 1024;
/// Linux `EFD_NONBLOCK` (`0x800`) flag for `SysEventfd`.
pub const SYS_EFD_NONBLOCK: i64 = 0x800;
/// Linux `EFD_CLOEXEC` (`0x80000`) flag for `SysEventfd` (always OR-ed automatically).
pub const SYS_EFD_CLOEXEC: i64 = 0x80000;
/// Bitmask of all flags permitted by `SysEventfd`.
pub const ALLOWED_EVENTFD_FLAGS: i64 = SYS_EFD_NONBLOCK | SYS_EFD_CLOEXEC;
/// Maximum concurrent live worker tasks (`1..=64`) supported by `TaskSpawn` / `TaskJoin`.
pub const MAX_LIVE_TASKS: usize = 64;

/// Core opcodes of the Rul binary instruction set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Opcode {
    /// Load a columnar input arena (`in_a = arena_id`).
    ArenaInput = 0x01,
    /// Load a 64-bit IEEE-754 floating-point scalar constant (`in_a = low32`, `in_b = high32`).
    ConstF64 = 0x02,
    /// Zero-copy sub-slice of an arena (`in_a = source_node`, verified by `proof_idx`).
    ArenaSlice = 0x03,
    /// In-place linear mutation of a mutable arena (`in_a = target_arena`, `in_b = value_node`).
    ArenaMutate = 0x04,
    /// Load a 64-bit two's-complement signed integer scalar constant (`in_a = low32`, `in_b = high32`).
    ConstI64 = 0x05,
    /// Read a definitely-initialized typed scalar local slot (`in_a = slot` in `0..64`, `in_b = 0`).
    LocalGet = 0x06,
    /// Write a scalar value into a typed local slot (`in_a = slot` in `0..64`, `in_b = value_node`).
    LocalSet = 0x07,
    /// Query byte length of a declared constant-data segment (`in_a = seg_id`, `in_b = 0`; yields `I64`).
    ConstDataLen = 0x08,
    /// Load a scalar `u8` or little-endian `i64` from a declared constant-data segment (`in_a = seg_id`, `in_b = idx_node`, optional `proof_idx -> ConstDataInBounds`).
    ConstDataLoad = 0x09,
    /// Branchless elementwise addition (`out[i] = a[i] + b[i]`).
    Add = 0x10,
    /// Branchless elementwise subtraction (`out[i] = a[i] - b[i]`).
    Sub = 0x11,
    /// Branchless elementwise multiplication (`out[i] = a[i] * b[i]`).
    Mul = 0x12,
    /// Branchless elementwise IEEE-754 division (`out[i] = a[i] / b[i]`).
    Div = 0x13,
    /// Branchless elementwise greater-than comparison (`mask[i] = a[i] > b[i]`).
    CmpGt = 0x14,
    /// Branchless predicated selection (`out[i] = mask[i] ? val[i] : 0.0`).
    SelectZero = 0x15,
    /// Branchless elementwise minimum (`out[i] = min(a[i], b[i])`).
    Min = 0x16,
    /// Branchless elementwise maximum (`out[i] = max(a[i], b[i])`).
    Max = 0x17,
    /// Branchless elementwise less-than comparison (`mask[i] = a[i] < b[i]`).
    CmpLt = 0x18,
    /// Branchless elementwise equality comparison (`mask[i] = a[i] == b[i]`).
    CmpEq = 0x19,
    /// Branchless elementwise IEEE-754 absolute value (`out[i] = |a[i]|`).
    Abs = 0x1A,
    /// Branchless elementwise IEEE-754 square root (`out[i] = sqrt(a[i])`).
    Sqrt = 0x1B,
    /// Branchless elementwise floor rounding toward $-\infty$ (`out[i] = floor(a[i])`).
    Floor = 0x1C,
    /// Branchless elementwise ceiling rounding toward $+\infty$ (`out[i] = ceil(a[i])`).
    Ceil = 0x1D,
    /// Elementwise natural logarithm (`out[i] = ln(a[i])`).
    Ln = 0x1E,
    /// Elementwise natural exponential (`out[i] = exp(a[i])`).
    Exp = 0x1F,
    /// Stream compaction filtering elements of `in_b` where mask `in_a` is true.
    FilterCompact = 0x20,
    /// Horizontal sum reduction of column `in_a` to a scalar `f64`.
    ReduceSum = 0x21,
    /// Horizontal maximum reduction of column `in_a` to a scalar `f64`.
    ReduceMax = 0x22,
    /// Indirect indexed gather (`out[i] = arena_node[index_node[i]]`, requires `proof_idx > 0`).
    Gather = 0x23,
    /// Horizontal minimum reduction of column `in_a` to a scalar `f64`.
    ReduceMin = 0x24,
    /// Branchless elementwise boolean mask conjunction (`mask[i] = a[i] && b[i]`).
    MaskAnd = 0x25,
    /// Branchless elementwise boolean mask disjunction (`mask[i] = a[i] || b[i]`).
    MaskOr = 0x26,
    /// Branchless elementwise IEEE-754 fused multiply-add (`out[i] = a[i] * b[i] + c[i]` with single rounding; `in_a = a`, `in_b = (b & 0xFFFF) | (c << 16)`).
    Fma = 0x27,
    /// Scalar boolean mask negation (`out = !a`, `in_a = mask_node`, `in_b = 0`).
    MaskNot = 0x28,
    /// Explicit scalar primitive cast (`in_a = src_node`, `in_b = 0`, target type from `type_lane.elem`).
    Cast = 0x29,
    /// Scalar integer bitwise AND (`I64` or `U8`).
    BitAnd = 0x2A,
    /// Scalar integer bitwise OR (`I64` or `U8`).
    BitOr = 0x2B,
    /// Scalar integer bitwise XOR (`I64` or `U8`).
    BitXor = 0x2C,
    /// Scalar integer shift left (`I64` masks count `& 63`; `U8` masks count `& 7`).
    Shl = 0x2D,
    /// Scalar integer logical (unsigned) shift right (`I64` masks count `& 63`; `U8` masks count `& 7`).
    ShrU = 0x2E,
    /// Scalar integer checked remainder (`I64` signed, `U8` unsigned; traps on div-by-zero or `i64::MIN % -1`).
    Rem = 0x2F,
    /// Enqueue scalar/column output to a hardware NIC ring (requires [`CAP_NET_RING`]).
    RingEnqueue = 0x30,
    /// Scalar `I64` arithmetic (signed) shift right (count masked `& 63`).
    ShrS = 0x38,
    /// Scalar `I64` unsigned less-than comparison (`(a as u64) < (b as u64)` yielding `BoolMask`).
    CmpLtU = 0x39,
    /// Output contract assertion checking non-NaN and finite bounds on `in_a`.
    AssertContract = 0x40,
    /// Structured forward-exit block header (`optional proof_idx -> BlockSig`).
    Block = 0x50,
    /// Structured backward-branch loop header (`proof_idx -> LoopBound`, or `0` with [`CAP_DIVERGE`]).
    Loop = 0x51,
    /// Structured conditional block header (`in_a = cond_node`, `optional proof_idx -> BlockSig`).
    If = 0x52,
    /// Alternate branch delimiter for an enclosing [`Opcode::If`] (`in_a = optional_then_result`, `in_b = has_result`).
    Else = 0x53,
    /// Structured block/loop/conditional terminator (`in_a = optional_result`, `in_b = has_result`).
    End = 0x54,
    /// Unconditional relative structured branch (`in_a = relative_depth`).
    Br = 0x55,
    /// Conditional relative structured branch (`in_a = cond_node`, `in_b = relative_depth`).
    BrIf = 0x56,
    /// Function scope header (`proof_idx == 0`, `in_a = func_id`, `in_b = 0`).
    Func = 0x57,
    /// Return from enclosing function (`in_a = rel_val_node` or `0` for `void`, `in_b = 0`).
    Return = 0x58,
    /// Direct function call (`in_a = target_func_id`, `in_b = (arg0: u16) | ((arg1: u16) << 16)` with `0xFFFF` sentinel).
    Call = 0x59,
    /// Additional call arguments immediately preceding `Call`, `CallIndirect`, `TaskSpawn`, or multi-arg `Sys*` ops.
    CallArg = 0x5A,
    /// Dense multi-way structured switch branch (`in_a = selector_node` of `I64` or `U8`, `in_b = br_table_id` dense `0..N`, `proof_idx = 0`).
    BrTable = 0x5B,
    /// Typed indirect function call (`in_a = (table_id: u16) | ((index_node: u16) << 16)`, `in_b = (arg0: u16) | ((arg1: u16) << 16)`, optional preceding `CallArg`, `proof_idx = 0`).
    CallIndirect = 0x5C,
    /// Reset a declared region to `len` zeroed elements (`in_a = slot`, `in_b = len_node`; void).
    RegionNew = 0x60,
    /// Append `add_len` zeroed elements to a declared region (`in_a = slot`, `in_b = add_len_node`; yields new length as `I64`).
    RegionGrow = 0x61,
    /// Query current element length of a declared region (`in_a = slot`, `in_b = 0`; yields `I64`).
    RegionLen = 0x62,
    /// Load one element from a declared region (`in_a = slot`, `in_b = idx_node`; bounds-checked unless `proof_idx > 0`).
    RegionLoad = 0x63,
    /// Store one element into a declared region (`in_a = slot`, `in_b = (idx: u16) | ((val: u16) << 16)`; void).
    RegionStore = 0x64,
    /// Release a declared region's mapping and set length to `0` (`in_a = slot`, `in_b = 0`; requires `min_len == 0`; void).
    RegionFree = 0x65,
    /// Begin a compile-time read lease on a declared region (`in_a = slot`, `in_b = 0`; `Owned -> Leased`; void, zero runtime cost).
    RegionLease = 0x66,
    /// End a compile-time read lease on a declared region (`in_a = slot`, `in_b = 0`; `Leased -> Owned`; void, zero runtime cost).
    RegionEndLease = 0x67,
    /// Move ownership of a declared region descriptor (`in_a = src_slot`, `in_b = dst_slot`; `src: Owned -> Moved`, `dst: Moved -> Owned`; void).
    RegionMove = 0x68,
    /// Unmap and drop a declared region (`in_a = slot`, `in_b = 0`; `Owned -> Moved`; requires `Plain` role and `min_len == 0`; void).
    RegionDrop = 0x69,
    /// Zero-copy columnar view of a declared `F64`/`BoolMask` region inside a Columnar Kernel `Func` (`in_a = slot`, `in_b = len_node_or_0xFFFF`).
    RegionColumn = 0x6A,
    /// In-place columnar write to an `Owned` `F64`/`BoolMask` region inside a Columnar Kernel `Func` (`in_a = (slot, len_node_or_0xFFFF)`, `in_b = col_val_node`; void).
    RegionColumnStore = 0x6B,
    /// Query user argument count (`argc - 1 >= 0`, excluding `argv[0]`; `in_a = 0`, `in_b = 0`; yields `I64`; requires [`CAP_STDIO`]).
    SysArgc = 0x70,
    /// Copy user argument `idx` into a `U8` region slice (`in_a = (arg_idx_node, dst_slot)`, `in_b = (dst_off_node, max_len_node)`; yields `I64`; requires [`CAP_STDIO`]).
    SysArgv = 0x71,
    /// Open a file/directory relative to `dirfd` (`in_a = dirfd_node`, `in_b = path_slot`; preceded by `CallArg(in_a = (path_off_node, path_len_node), in_b = (flags_node, mode_node))`; yields `I64`).
    SysOpenAt = 0x72,
    /// Read bytes from an FD into a `U8` region slice (`in_a = (fd_node, dst_slot)`, `in_b = (dst_off_node, len_node)`; yields `I64`).
    SysRead = 0x73,
    /// Write bytes from a `U8` region slice to an FD (`in_a = (fd_node, src_slot)`, `in_b = (src_off_node, len_node)`; yields `I64`).
    SysWrite = 0x74,
    /// Close an open file descriptor `>= 3` (`in_a = fd_node`, `in_b = 0`; yields `I64`).
    SysClose = 0x75,
    /// Stat a file by FD (`path_slot == 0xFFFF`) or path (`dirfd`, `path_slot`) writing 8 canonical `I64` fields into `out_slot[out_off..out_off+8]` (`in_a = (fd_or_dirfd_node, path_slot_or_0xFFFF)`, `in_b = (out_slot, out_off_node)`; preceded by `CallArg(in_a = (path_off_node, path_len_node), in_b = flags_node)`; yields `I64`).
    SysStat = 0x76,
    /// Query OS clock in nanoseconds (`in_a = clock_id_node`, `in_b = 0`; `0 = CLOCK_REALTIME`, `1 = CLOCK_MONOTONIC`; yields `I64`; requires [`CAP_CLOCK`]).
    SysClockGettime = 0x77,
    /// Terminate the process immediately with exit code clamped to `0..=63` (`in_a = code_node`, `in_b = 0`; void terminator; requires [`CAP_STDIO`]).
    SysExit = 0x78,
    /// Create a TCP (`SOCK_STREAM`) or UDP (`SOCK_DGRAM`) IPv4/IPv6 socket (`in_a = (domain_node, type_node)`, `in_b = flags_node`; yields `I64`; requires [`CAP_NET`]).
    SysSocket = 0x79,
    /// Configure a portable socket option (`1 = SO_REUSEADDR`, `2 = TCP_NODELAY`, `3 = SO_REUSEPORT`) (`in_a = (fd_node, opt_kind_node)`, `in_b = val_node`; yields `I64`; requires [`CAP_NET`]).
    SysSetsockopt = 0x7A,
    /// Bind a socket to a POSIX `sockaddr_in` (16B) or `sockaddr_in6` (28B) in a `U8` region (`in_a = (fd_node, addr_slot)`, `in_b = (addr_off_node, addr_len_node)`; yields `I64`; requires [`CAP_NET`]).
    SysBind = 0x7B,
    /// Mark a bound TCP socket as passive listening (`in_a = fd_node`, `in_b = backlog_node`; yields `I64`; requires [`CAP_NET`]).
    SysListen = 0x7C,
    /// Accept a pending TCP connection (`in_a = (fd_node, addr_slot_or_0xFFFF)`, `in_b = (addr_off_node_or_0xFFFF, flags_node)`; yields `I64`; requires [`CAP_NET`]).
    SysAccept = 0x7D,
    /// Connect a socket to a remote `sockaddr_in` (16B) or `sockaddr_in6` (28B) (`in_a = (fd_node, addr_slot)`, `in_b = (addr_off_node, addr_len_node)`; yields `I64`; requires [`CAP_NET`]).
    SysConnect = 0x7E,
    /// Query a socket's local address into an `Owned` `U8` region (`in_a = (fd_node, addr_slot)`, `in_b = (addr_off_node, max_len_node)`; yields address length `16`/`28` or `-errno`; requires [`CAP_NET`]).
    SysGetsockname = 0x7F,
    /// Send bytes on a socket with optional destination `sockaddr` (`in_a = (fd_node, buf_slot)`, `in_b = (buf_off_node, buf_len_node)`; preceded by `CallArg(in_a = (addr_slot_or_0xFFFF, addr_off_node), in_b = addr_len_node)`; yields `I64`; requires [`CAP_NET`]).
    SysSendTo = 0x80,
    /// Receive bytes from a socket with optional peer `sockaddr` (`in_a = (fd_node, buf_slot)`, `in_b = (buf_off_node, buf_len_node)`; preceded by `CallArg(in_a = (addr_slot_or_0xFFFF, addr_off_node), in_b = addr_max_len_node)`; yields `I64`; requires [`CAP_NET`]).
    SysRecvFrom = 0x81,
    /// Create an `epoll` readiness-multiplexing instance (`in_a = flags_node`, `in_b = 0`; yields `I64`; requires [`CAP_NET`]).
    SysEpollCreate = 0x82,
    /// Add, modify, or delete a socket FD watch on an `epoll` instance (`in_a = (epfd_node, op_node)`, `in_b = fd_node`; preceded by `CallArg(in_a = events_node, in_b = token_node)`; yields `I64`; requires [`CAP_NET`]).
    SysEpollCtl = 0x83,
    /// Wait for ready socket events and unpack canonical `[events_mask, user_token]` `I64` pairs into an `Owned` `I64` region (`in_a = (epfd_node, out_slot)`, `in_b = out_off_node`; preceded by `CallArg(in_a = max_events_node, in_b = timeout_ms_node)`; yields `I64`; requires [`CAP_NET`]).
    SysEpollWait = 0x84,
    /// Blocking send on a statically declared bounded MPMC channel (`in_a = chan_slot`, `in_b = val_node` or `src_region_slot`; yields `0` or `-32` `-EPIPE`; requires `CAP_TASK | CAP_DIVERGE`).
    ChanSend = 0x85,
    /// Non-blocking try-send on a statically declared bounded MPMC channel (`in_a = chan_slot`, `in_b = val_node` or `src_region_slot`; yields `0`, `-11` `-EAGAIN`, or `-32` `-EPIPE`; requires [`CAP_TASK`]).
    ChanTrySend = 0x86,
    /// Blocking receive on a statically declared bounded MPMC channel (`in_a = chan_slot`, `in_b = 0` or `dst_region_slot`; yields `1` or `0`; requires `CAP_TASK | CAP_DIVERGE`).
    ChanRecv = 0x87,
    /// Non-blocking try-receive on a statically declared bounded MPMC channel (`in_a = chan_slot`, `in_b = 0` or `dst_region_slot`; yields `1`, `0`, or `-11` `-EAGAIN`; requires [`CAP_TASK`]).
    ChanTryRecv = 0x88,
    /// Read the thread-private last dequeued scalar `I64` channel payload (`in_a = 0`, `in_b = 0`; yields `I64`; requires [`CAP_TASK`]).
    ChanRecvVal = 0x89,
    /// Close a statically declared bounded MPMC channel idempotently (`in_a = chan_slot`, `in_b = 0`; yields `0`; requires [`CAP_TASK`]).
    ChanClose = 0x8A,
    /// Create a Linux `eventfd2` notification descriptor (`in_a = initval_node`, `in_b = flags_node`; yields VFD or `-errno`; requires [`CAP_NET`]).
    SysEventfd = 0x8B,
    /// Bind or unbind an `eventfd` VFD (`-1` unbinds) to a declared channel so `ChanSend`/`ChanTrySend`/`ChanClose` wakes `SysEpollWait` (`in_a = chan_slot`, `in_b = evfd_node`; yields `0` or `-errno`; requires `CAP_TASK | CAP_NET`).
    ChanBindEventfd = 0x8C,
    /// Spawn a share-nothing 1:1 OS worker thread executing `target_func_id` with `0..=4` `I64` arguments (`in_a = target_func_id`, `in_b = (arg0, arg1)`, optional preceding `CallArg`; yields generation-tagged handle or `-11`; requires `CAP_TASK | CAP_DIVERGE`).
    TaskSpawn = 0x8D,
    /// Wait for a spawned worker task handle to exit, reclaim its stack and `r15`, and return its `I64` result (`0` for `void`) (`in_a = handle_node`, `in_b = 0`; requires `CAP_TASK | CAP_DIVERGE`).
    TaskJoin = 0x8E,
    /// Return the current thread's task handle (`0` on `main`, `handle > 0` on a worker) (`in_a = 0`, `in_b = 0`; requires [`CAP_TASK`]).
    TaskSelf = 0x8F,
    /// Query available hardware CPU threads (`>= 1`) (`in_a = 0`, `in_b = 0`; requires [`CAP_TASK`]).
    SysCpuCount = 0x90,
    /// Construct a non-escaping, bounds- and typestate-checked region slice descriptor for an [`Opcode::FfiCall`] argument (`in_a = (slot: u16, mode: u16)`, `in_b = (off_node: u16, len_node: u16)`; requires [`CAP_FFI`]).
    FfiBuf = 0x91,
    /// Invoke a statically declared Section 5c foreign C ABI function (`in_a = (ffi_id: u16, arg0: u16)`, `in_b = (arg1: u16, arg2: u16)`, optional preceding `CallArg(proof=1)` for `arg3..=arg5`; requires [`CAP_FFI`]).
    FfiCall = 0x92,
}

impl Opcode {
    /// Decodes a raw byte into an [`Opcode`].
    ///
    /// # Errors
    /// Returns [`RulFormatError::UnknownOpcode`] if the byte is not a valid opcode.
    pub const fn from_u8(byte: u8) -> Result<Self, RulFormatError> {
        match byte {
            0x01 => Ok(Self::ArenaInput),
            0x02 => Ok(Self::ConstF64),
            0x03 => Ok(Self::ArenaSlice),
            0x04 => Ok(Self::ArenaMutate),
            0x05 => Ok(Self::ConstI64),
            0x06 => Ok(Self::LocalGet),
            0x07 => Ok(Self::LocalSet),
            0x08 => Ok(Self::ConstDataLen),
            0x09 => Ok(Self::ConstDataLoad),
            0x10 => Ok(Self::Add),
            0x11 => Ok(Self::Sub),
            0x12 => Ok(Self::Mul),
            0x13 => Ok(Self::Div),
            0x14 => Ok(Self::CmpGt),
            0x15 => Ok(Self::SelectZero),
            0x16 => Ok(Self::Min),
            0x17 => Ok(Self::Max),
            0x18 => Ok(Self::CmpLt),
            0x19 => Ok(Self::CmpEq),
            0x1A => Ok(Self::Abs),
            0x1B => Ok(Self::Sqrt),
            0x1C => Ok(Self::Floor),
            0x1D => Ok(Self::Ceil),
            0x1E => Ok(Self::Ln),
            0x1F => Ok(Self::Exp),
            0x20 => Ok(Self::FilterCompact),
            0x21 => Ok(Self::ReduceSum),
            0x22 => Ok(Self::ReduceMax),
            0x23 => Ok(Self::Gather),
            0x24 => Ok(Self::ReduceMin),
            0x25 => Ok(Self::MaskAnd),
            0x26 => Ok(Self::MaskOr),
            0x27 => Ok(Self::Fma),
            0x28 => Ok(Self::MaskNot),
            0x29 => Ok(Self::Cast),
            0x2A => Ok(Self::BitAnd),
            0x2B => Ok(Self::BitOr),
            0x2C => Ok(Self::BitXor),
            0x2D => Ok(Self::Shl),
            0x2E => Ok(Self::ShrU),
            0x2F => Ok(Self::Rem),
            0x30 => Ok(Self::RingEnqueue),
            0x38 => Ok(Self::ShrS),
            0x39 => Ok(Self::CmpLtU),
            0x40 => Ok(Self::AssertContract),
            0x50 => Ok(Self::Block),
            0x51 => Ok(Self::Loop),
            0x52 => Ok(Self::If),
            0x53 => Ok(Self::Else),
            0x54 => Ok(Self::End),
            0x55 => Ok(Self::Br),
            0x56 => Ok(Self::BrIf),
            0x57 => Ok(Self::Func),
            0x58 => Ok(Self::Return),
            0x59 => Ok(Self::Call),
            0x5A => Ok(Self::CallArg),
            0x5B => Ok(Self::BrTable),
            0x5C => Ok(Self::CallIndirect),
            0x60 => Ok(Self::RegionNew),
            0x61 => Ok(Self::RegionGrow),
            0x62 => Ok(Self::RegionLen),
            0x63 => Ok(Self::RegionLoad),
            0x64 => Ok(Self::RegionStore),
            0x65 => Ok(Self::RegionFree),
            0x66 => Ok(Self::RegionLease),
            0x67 => Ok(Self::RegionEndLease),
            0x68 => Ok(Self::RegionMove),
            0x69 => Ok(Self::RegionDrop),
            0x6A => Ok(Self::RegionColumn),
            0x6B => Ok(Self::RegionColumnStore),
            0x70 => Ok(Self::SysArgc),
            0x71 => Ok(Self::SysArgv),
            0x72 => Ok(Self::SysOpenAt),
            0x73 => Ok(Self::SysRead),
            0x74 => Ok(Self::SysWrite),
            0x75 => Ok(Self::SysClose),
            0x76 => Ok(Self::SysStat),
            0x77 => Ok(Self::SysClockGettime),
            0x78 => Ok(Self::SysExit),
            0x79 => Ok(Self::SysSocket),
            0x7A => Ok(Self::SysSetsockopt),
            0x7B => Ok(Self::SysBind),
            0x7C => Ok(Self::SysListen),
            0x7D => Ok(Self::SysAccept),
            0x7E => Ok(Self::SysConnect),
            0x7F => Ok(Self::SysGetsockname),
            0x80 => Ok(Self::SysSendTo),
            0x81 => Ok(Self::SysRecvFrom),
            0x82 => Ok(Self::SysEpollCreate),
            0x83 => Ok(Self::SysEpollCtl),
            0x84 => Ok(Self::SysEpollWait),
            0x85 => Ok(Self::ChanSend),
            0x86 => Ok(Self::ChanTrySend),
            0x87 => Ok(Self::ChanRecv),
            0x88 => Ok(Self::ChanTryRecv),
            0x89 => Ok(Self::ChanRecvVal),
            0x8A => Ok(Self::ChanClose),
            0x8B => Ok(Self::SysEventfd),
            0x8C => Ok(Self::ChanBindEventfd),
            0x8D => Ok(Self::TaskSpawn),
            0x8E => Ok(Self::TaskJoin),
            0x8F => Ok(Self::TaskSelf),
            0x90 => Ok(Self::SysCpuCount),
            0x91 => Ok(Self::FfiBuf),
            0x92 => Ok(Self::FfiCall),
            other => Err(RulFormatError::UnknownOpcode(other)),
        }
    }

    /// Returns `true` if this opcode belongs to the v0.5 structured control-flow, typed scalar, or declared region ISA.
    #[must_use]
    pub const fn is_structured_or_local(self) -> bool {
        matches!(
            self,
            Self::ConstI64
                | Self::LocalGet
                | Self::LocalSet
                | Self::ConstDataLen
                | Self::ConstDataLoad
                | Self::MaskNot
                | Self::Cast
                | Self::BitAnd
                | Self::BitOr
                | Self::BitXor
                | Self::Shl
                | Self::ShrU
                | Self::Rem
                | Self::ShrS
                | Self::CmpLtU
                | Self::Block
                | Self::Loop
                | Self::If
                | Self::Else
                | Self::End
                | Self::Br
                | Self::BrIf
                | Self::Func
                | Self::Return
                | Self::Call
                | Self::CallArg
                | Self::BrTable
                | Self::CallIndirect
                | Self::RegionNew
                | Self::RegionGrow
                | Self::RegionLen
                | Self::RegionLoad
                | Self::RegionStore
                | Self::RegionFree
                | Self::RegionLease
                | Self::RegionEndLease
                | Self::RegionMove
                | Self::RegionDrop
                | Self::RegionColumn
                | Self::RegionColumnStore
                | Self::SysArgc
                | Self::SysArgv
                | Self::SysOpenAt
                | Self::SysRead
                | Self::SysWrite
                | Self::SysClose
                | Self::SysStat
                | Self::SysClockGettime
                | Self::SysExit
                | Self::SysSocket
                | Self::SysSetsockopt
                | Self::SysBind
                | Self::SysListen
                | Self::SysAccept
                | Self::SysConnect
                | Self::SysGetsockname
                | Self::SysSendTo
                | Self::SysRecvFrom
                | Self::SysEpollCreate
                | Self::SysEpollCtl
                | Self::SysEpollWait
                | Self::ChanSend
                | Self::ChanTrySend
                | Self::ChanRecv
                | Self::ChanTryRecv
                | Self::ChanRecvVal
                | Self::ChanClose
                | Self::SysEventfd
                | Self::ChanBindEventfd
                | Self::TaskSpawn
                | Self::TaskJoin
                | Self::TaskSelf
                | Self::SysCpuCount
                | Self::FfiBuf
                | Self::FfiCall
        )
    }

    /// Returns `true` if this opcode belongs to the v0.9 Foreign Function Interface ISA (`0x91..=0x92`).
    #[must_use]
    pub const fn is_ffi_op(self) -> bool {
        matches!(self, Self::FfiBuf | Self::FfiCall)
    }

    /// Returns `true` if this opcode belongs to the v0.8 bounded channel ISA (`0x85..=0x8A`, `0x8C`).
    #[must_use]
    pub const fn is_chan_op(self) -> bool {
        matches!(
            self,
            Self::ChanSend
                | Self::ChanTrySend
                | Self::ChanRecv
                | Self::ChanTryRecv
                | Self::ChanRecvVal
                | Self::ChanClose
                | Self::ChanBindEventfd
        )
    }

    /// Returns `true` if this opcode belongs to the v0.8 share-nothing worker task ISA (`0x8D..=0x90`).
    #[must_use]
    pub const fn is_task_op(self) -> bool {
        matches!(
            self,
            Self::TaskSpawn | Self::TaskJoin | Self::TaskSelf | Self::SysCpuCount
        )
    }

    /// Returns `true` if this opcode belongs to the v0.7/v0.8 OS syscall / process / network interface.
    #[must_use]
    pub const fn is_sys_op(self) -> bool {
        matches!(
            self,
            Self::SysArgc
                | Self::SysArgv
                | Self::SysOpenAt
                | Self::SysRead
                | Self::SysWrite
                | Self::SysClose
                | Self::SysStat
                | Self::SysClockGettime
                | Self::SysExit
                | Self::SysSocket
                | Self::SysSetsockopt
                | Self::SysBind
                | Self::SysListen
                | Self::SysAccept
                | Self::SysConnect
                | Self::SysGetsockname
                | Self::SysSendTo
                | Self::SysRecvFrom
                | Self::SysEpollCreate
                | Self::SysEpollCtl
                | Self::SysEpollWait
                | Self::SysEventfd
                | Self::SysCpuCount
        )
    }

    /// Returns `true` if this opcode requires the second 4096-byte NUL-terminated path scratch page (`[r15 + 4096..8192)`).
    #[must_use]
    pub const fn needs_path_scratch(self) -> bool {
        matches!(self, Self::SysOpenAt | Self::SysStat)
    }

    /// Returns `true` if this opcode can allocate a virtual file descriptor (`vfd >= 3`),
    /// requiring the 1024-entry Virtual FD Table (`[r15 + 8192..16384)`).
    #[must_use]
    pub const fn allocates_vfd(self) -> bool {
        matches!(
            self,
            Self::SysOpenAt
                | Self::SysSocket
                | Self::SysAccept
                | Self::SysEpollCreate
                | Self::SysEventfd
        )
    }

    /// Returns `true` if this opcode operates on a statically declared growable region.
    #[must_use]
    pub const fn is_region_op(self) -> bool {
        matches!(
            self,
            Self::RegionNew
                | Self::RegionGrow
                | Self::RegionLen
                | Self::RegionLoad
                | Self::RegionStore
                | Self::RegionFree
                | Self::RegionLease
                | Self::RegionEndLease
                | Self::RegionMove
                | Self::RegionDrop
                | Self::RegionColumn
                | Self::RegionColumnStore
        )
    }
}

/// Primitive element type encoded in the high nibble of [`TypeLane`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ElemType {
    /// 64-bit IEEE-754 float (`f64`).
    F64 = 0x1,
    /// 64-bit signed integer (`i64` / index).
    I64 = 0x2,
    /// Predication boolean mask (`bool` / lane mask).
    BoolMask = 0x3,
    /// 8-bit unsigned wrapping byte (`u8`).
    U8 = 0x5,
}

impl ElemType {
    /// Decodes a raw `u8` tag into an [`ElemType`].
    ///
    /// # Errors
    /// Returns [`RulFormatError::InvalidTypeLane`] if the tag is unrecognized.
    pub const fn from_u8(raw: u8) -> Result<Self, RulFormatError> {
        match raw {
            0x1 => Ok(Self::F64),
            0x2 => Ok(Self::I64),
            0x3 => Ok(Self::BoolMask),
            0x5 => Ok(Self::U8),
            other => Err(RulFormatError::InvalidTypeLane(other)),
        }
    }

    /// Returns the element byte width inside a declared region (`8` for `F64`/`I64`, `1` for `U8`/`BoolMask`).
    #[must_use]
    pub const fn region_elem_bytes(self) -> usize {
        match self {
            Self::F64 | Self::I64 => 8,
            Self::U8 | Self::BoolMask => 1,
        }
    }
}

/// SIMD vector lane width encoded in the low nibble of [`TypeLane`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum SimdWidth {
    /// Scalar (1 lane).
    Scalar = 0x1,
    /// 4 lanes (256-bit AVX2 for `f64`).
    Lane4 = 0x4,
    /// 8 lanes (512-bit AVX-512 for `f64`).
    Lane8 = 0x8,
}

/// Packed 8-bit type and SIMD lane descriptor (`[ElemType: 4b | SimdWidth: 4b]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TypeLane {
    /// Element primitive type.
    pub elem: ElemType,
    /// Vector lane width.
    pub width: SimdWidth,
}

impl TypeLane {
    /// Standard 8-lane `f64` columnar vector type (`f64x8`).
    pub const F64X8: Self = Self {
        elem: ElemType::F64,
        width: SimdWidth::Lane8,
    };

    /// Standard scalar `f64` type (`f64x1`).
    pub const F64_SCALAR: Self = Self {
        elem: ElemType::F64,
        width: SimdWidth::Scalar,
    };

    /// Standard scalar `i64` type (`i64x1`).
    pub const I64_SCALAR: Self = Self {
        elem: ElemType::I64,
        width: SimdWidth::Scalar,
    };

    /// Alias for [`Self::I64_SCALAR`] (`i64x1`).
    pub const I64X1: Self = Self::I64_SCALAR;

    /// Standard scalar `u8` type (`u8x1`).
    pub const U8_SCALAR: Self = Self {
        elem: ElemType::U8,
        width: SimdWidth::Scalar,
    };

    /// Alias for [`Self::U8_SCALAR`] (`u8x1`).
    pub const U8X1: Self = Self::U8_SCALAR;

    /// Standard scalar boolean mask type (`maskx1`).
    pub const MASK_SCALAR: Self = Self {
        elem: ElemType::BoolMask,
        width: SimdWidth::Scalar,
    };

    /// Alias for [`Self::MASK_SCALAR`] (`maskx1`).
    pub const MASKX1: Self = Self::MASK_SCALAR;

    /// Standard 8-lane boolean mask type (`maskx8`).
    pub const MASKX8: Self = Self {
        elem: ElemType::BoolMask,
        width: SimdWidth::Lane8,
    };

    /// Standard 8-lane `i64` index column type (`i64x8`).
    pub const I64X8: Self = Self {
        elem: ElemType::I64,
        width: SimdWidth::Lane8,
    };

    /// Packs the [`TypeLane`] into a single byte.
    #[must_use]
    pub const fn to_u8(self) -> u8 {
        ((self.elem as u8) << 4) | (self.width as u8)
    }

    /// Unpacks a [`TypeLane`] from a single byte.
    ///
    /// # Errors
    /// Returns [`RulFormatError::InvalidTypeLane`] if either nibble is unknown.
    pub const fn from_u8(byte: u8) -> Result<Self, RulFormatError> {
        let elem = match byte >> 4 {
            0x1 => ElemType::F64,
            0x2 => ElemType::I64,
            0x3 => ElemType::BoolMask,
            0x5 => ElemType::U8,
            _ => return Err(RulFormatError::InvalidTypeLane(byte)),
        };
        let width = match byte & 0x0F {
            0x1 => SimdWidth::Scalar,
            0x4 => SimdWidth::Lane4,
            0x8 => SimdWidth::Lane8,
            _ => return Err(RulFormatError::InvalidTypeLane(byte)),
        };
        Ok(Self { elem, width })
    }
}

/// Hardware execution policy carried inside [`ScheduleHint`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ExecPolicy {
    /// Automatic L1 cache-tiled execution.
    AutoL1Tile = 0x0,
    /// Streaming SIMD execution (`AVX-512` / `NEON` vector lanes).
    SimdStream = 0x1,
    /// Multi-core parallel data partition.
    MultiCore = 0x2,
    /// Heterogeneous GPU DMA offload.
    GpuDma = 0x3,
}

/// Schedule-carrying byte (`[fusion_group: 4b | exec_policy: 4b]`).
///
/// The AI Agent specifies which nodes belong to the same kernel fusion group (`1..=15`)
/// so the compiler never has to run an expensive autoscheduler search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScheduleHint {
    /// Kernel fusion group identifier (`0` = unfused, `1..=15` = fused loop group).
    pub fusion_group: u8,
    /// Target hardware execution policy.
    pub policy: ExecPolicy,
}

impl ScheduleHint {
    /// Default unfused schedule.
    pub const UNFUSED: Self = Self {
        fusion_group: 0,
        policy: ExecPolicy::AutoL1Tile,
    };

    /// Creates a fused SIMD streaming schedule for the given group (`1..=15`).
    #[must_use]
    pub const fn fused_simd(group: u8) -> Self {
        Self {
            fusion_group: group & 0x0F,
            policy: ExecPolicy::SimdStream,
        }
    }

    /// Packs the schedule hint into 8 bits.
    #[must_use]
    pub const fn to_u8(self) -> u8 {
        ((self.fusion_group & 0x0F) << 4) | (self.policy as u8)
    }

    /// Unpacks an 8-bit schedule hint.
    ///
    /// # Errors
    /// Returns [`RulFormatError::InvalidScheduleHint`] if the policy nibble is invalid.
    pub const fn from_u8(byte: u8) -> Result<Self, RulFormatError> {
        let fusion_group = byte >> 4;
        let policy = match byte & 0x0F {
            0x0 => ExecPolicy::AutoL1Tile,
            0x1 => ExecPolicy::SimdStream,
            0x2 => ExecPolicy::MultiCore,
            0x3 => ExecPolicy::GpuDma,
            _ => return Err(RulFormatError::InvalidScheduleHint(byte)),
        };
        Ok(Self {
            fusion_group,
            policy,
        })
    }
}

/// Ownership mode encoded in the top 2 bits of [`TokenOp`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum TokenMode {
    /// Pure value computation; does not touch arena ownership state.
    PureValue = 0b00,
    /// Shared read-only lease (`&Arena`) at a specific token version.
    ReadLease = 0b01,
    /// Linear write/consume (`&mut Arena`), invalidating the old version and advancing to `ver + 1`.
    AffineConsume = 0b10,
}

/// 32-bit explicit ownership & borrow certificate (`[mode: 2b | arena_id: 14b | version: 16b]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenOp {
    /// Ownership transition mode.
    pub mode: TokenMode,
    /// Target arena identifier (`0..16383`).
    pub arena_id: u16,
    /// Expected token version (`0..65535`).
    pub version: u16,
}

impl TokenOp {
    /// Pure value operation with no arena ownership side effects.
    pub const PURE: Self = Self {
        mode: TokenMode::PureValue,
        arena_id: 0,
        version: 0,
    };

    /// Creates a shared read lease (`&Arena`) for `arena_id` at `version`.
    #[must_use]
    pub const fn read_lease(arena_id: u16, version: u16) -> Self {
        Self {
            mode: TokenMode::ReadLease,
            arena_id: arena_id & 0x3FFF,
            version,
        }
    }

    /// Creates an affine write/consume token operation (`&mut Arena`) for `arena_id` at `version`.
    #[must_use]
    pub const fn affine_consume(arena_id: u16, version: u16) -> Self {
        Self {
            mode: TokenMode::AffineConsume,
            arena_id: arena_id & 0x3FFF,
            version,
        }
    }

    /// Packs the token operation into a 32-bit integer.
    #[must_use]
    pub const fn to_u32(self) -> u32 {
        ((self.mode as u32) << 30)
            | (((self.arena_id & 0x3FFF) as u32) << 16)
            | (self.version as u32)
    }

    /// Unpacks a 32-bit token operation.
    ///
    /// # Errors
    /// Returns [`RulFormatError::InvalidTokenMode`] if the top 2 bits are `0b11`.
    pub const fn from_u32(raw: u32) -> Result<Self, RulFormatError> {
        let mode = match raw >> 30 {
            0b00 => TokenMode::PureValue,
            0b01 => TokenMode::ReadLease,
            0b10 => TokenMode::AffineConsume,
            _ => return Err(RulFormatError::InvalidTokenMode(raw)),
        };
        let arena_id = ((raw >> 16) & 0x3FFF) as u16;
        let version = (raw & 0xFFFF) as u16;
        Ok(Self {
            mode,
            arena_id,
            version,
        })
    }
}

/// 16-byte columnar [`ArenaDescriptor`] in the `.rl` header section.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArenaDescriptor {
    /// Arena index (`0..arena_count`).
    pub arena_id: u32,
    /// Number of elements in this SoA column.
    pub element_count: u32,
    /// Element type and vector width.
    pub type_lane: TypeLane,
    /// Whether this arena permits in-place affine mutation.
    pub mutable: bool,
    /// Byte alignment requirement (typically `64` for cache line / AVX-512).
    pub alignment: u16,
    /// Initial [`TokenOp`] version assigned when the program starts.
    pub initial_version: u16,
}

impl ArenaDescriptor {
    /// Encodes the descriptor into 16 bytes (little-endian).
    #[must_use]
    pub fn to_bytes(self) -> [u8; RL_FRAME_SIZE] {
        let mut out = [0u8; RL_FRAME_SIZE];
        out[0..4].copy_from_slice(&self.arena_id.to_le_bytes());
        out[4..8].copy_from_slice(&self.element_count.to_le_bytes());
        out[8] = self.type_lane.to_u8();
        out[9] = u8::from(self.mutable);
        out[10..12].copy_from_slice(&self.alignment.to_le_bytes());
        out[12..16].copy_from_slice(&u32::from(self.initial_version).to_le_bytes());
        out
    }

    /// Decodes an [`ArenaDescriptor`] from a 16-byte slice.
    ///
    /// # Errors
    /// Returns [`RulFormatError`] if the slice length or encoded fields are invalid.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, RulFormatError> {
        let chunk: &[u8; RL_FRAME_SIZE] = bytes
            .try_into()
            .map_err(|_err| RulFormatError::TruncatedSection("ArenaDescriptor"))?;
        let arena_id = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let element_count = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        let type_lane = TypeLane::from_u8(chunk[8])?;
        let mutable = chunk[9] != 0;
        let alignment = u16::from_le_bytes([chunk[10], chunk[11]]);
        let initial_version_u32 = u32::from_le_bytes([chunk[12], chunk[13], chunk[14], chunk[15]]);
        let initial_version = u16::try_from(initial_version_u32)
            .map_err(|_err| RulFormatError::InvalidTokenMode(initial_version_u32))?;
        Ok(Self {
            arena_id,
            element_count,
            type_lane,
            mutable,
            alignment,
            initial_version,
        })
    }
}

/// Role of a statically declared region encoded in `ProofEntry.witness_node >> 8`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum RegionRole {
    /// Ordinary program-global growable region (`0`).
    Plain = 0,
    /// Declarative byte input region pre-filled from stdin / caller buffer (`1`; must be `U8` with `min_len == 0`).
    Input = 1,
    /// Declarative byte output region flushed to stdout / returned bytes on success (`2`; must be `U8`).
    Output = 2,
}

impl RegionRole {
    /// Decodes a raw `u8` role tag into a [`RegionRole`].
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Plain),
            1 => Some(Self::Input),
            2 => Some(Self::Output),
            _ => None,
        }
    }
}

/// Kind of refinement proof stored in the [`ProofEntry`] sidecar table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum ProofRuleKind {
    /// Proves that a slice `[bound_lo..bound_hi]` lies within `target_arena.element_count`.
    SliceBounds = 1,
    /// Proves that all indices in an index arena are `< target_arena.element_count`.
    GatherIndexInBounds = 2,
    /// Declares structured block signature (`target_arena` version transition `bound_lo -> bound_hi` and optional scalar result `TypeLane` in `witness_node`).
    BlockSig = 3,
    /// Declares a static upper bound (`1 <= bound_hi <= 1_000_000`) on back-edge iterations of a [`Opcode::Loop`] without [`CAP_DIVERGE`].
    LoopBound = 4,
    /// Declares a function signature (`target_arena = func_id`, `bound_lo = arity (0..=4)`, `bound_hi = packed 4-bit param ElemTypes`, `witness_node = ret ElemType or 0 for void`).
    FuncSig = 5,
    /// Declares a statically typed, bounded growable region (`target_arena = slot`, `bound_lo = min_len`, `bound_hi = max_len`, `witness_node = elem | (role << 8)`).
    RegionDecl = 6,
    /// Certifies that a `RegionLoad` or `RegionStore` index is `< bound_hi <= min_len` for `target_arena = slot`.
    RegionIndexInBounds = 7,
    /// Declares a function's region footprint and typestate transition (`target_arena = func_id`, `bound_lo = slot or 0xFFFF`, `bound_hi = pre`, `witness_node = post`).
    FuncRegionEffect = 8,
    /// Declares a segment-addressed read-only constant data slice (`target_arena = seg_id`, `bound_lo = byte_offset`, `bound_hi = byte_len`, `witness_node = 0`).
    ConstDataSeg = 9,
    /// Certifies that a `ConstDataLoad` byte index satisfies `idx + elem_bytes <= bound_hi <= seg_len` (`target_arena = seg_id`, `bound_lo = 0`, `bound_hi <= seg_len`, `witness_node = 0`).
    ConstDataInBounds = 10,
    /// Declares a dense `BrTable` target-depth table stored in `const_data` (`target_arena = default_depth`, `bound_lo = const_data_offset`, `bound_hi = case_count`, `witness_node = br_table_id`).
    BrTableSpec = 11,
    /// Declares a typed `CallIndirect` function table stored in `const_data` (`target_arena = table_id`, `bound_lo = const_data_offset`, `bound_hi = entry_count`, `witness_node = 0`).
    CallTable = 12,
    /// Declares a statically typed bounded MPMC channel (`target_arena = slot`, `bound_lo = capacity`, `bound_hi = region_max_len`, `witness_node = kind | (elem << 8)`).
    ChanDecl = 13,
    /// Declares a per-function proof window (`target_arena = func_id`, `bound_lo = proof_base`, `bound_hi = window_len` in `1..=255`, `witness_node = 0`), requiring `.rl` `v1.1` (`minor = 1`).
    FuncProofBase = 14,
}

impl ProofRuleKind {
    const fn from_u16(raw: u16) -> Result<Self, RulFormatError> {
        match raw {
            1 => Ok(Self::SliceBounds),
            2 => Ok(Self::GatherIndexInBounds),
            3 => Ok(Self::BlockSig),
            4 => Ok(Self::LoopBound),
            5 => Ok(Self::FuncSig),
            6 => Ok(Self::RegionDecl),
            7 => Ok(Self::RegionIndexInBounds),
            8 => Ok(Self::FuncRegionEffect),
            9 => Ok(Self::ConstDataSeg),
            10 => Ok(Self::ConstDataInBounds),
            11 => Ok(Self::BrTableSpec),
            12 => Ok(Self::CallTable),
            13 => Ok(Self::ChanDecl),
            14 => Ok(Self::FuncProofBase),
            other => Err(RulFormatError::InvalidProofRule(other)),
        }
    }
}

/// Message payload kind carried by a statically declared bounded MPMC channel (`ProofRuleKind::ChanDecl`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ChanKind {
    /// Full-range 64-bit signed integer (`I64`) message (`0`).
    Scalar = 0,
    /// Zero-copy linear `Region` ownership transfer (`1`).
    Region = 1,
}

impl ChanKind {
    /// Decodes a raw `u8` tag into a [`ChanKind`].
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Scalar),
            1 => Some(Self::Region),
            _ => None,
        }
    }
}

/// Decoded channel declaration metadata from a [`ProofRuleKind::ChanDecl`] sidecar entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChanDeclInfo {
    /// Channel slot identifier (`0..64`).
    pub slot: u16,
    /// Bounded ring buffer capacity (`1..=65_536`).
    pub capacity: u32,
    /// Message kind (`Scalar` or `Region`).
    pub kind: ChanKind,
    /// Element type (`I64` for `Scalar`; `F64`/`I64`/`BoolMask`/`U8` for `Region`).
    pub elem: ElemType,
    /// Maximum region element length (`0` for `Scalar`, `>= 1` for `Region`).
    pub region_max_len: u32,
}

/// Compile-time ownership typestate of a statically declared region slot (`0..64`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum RegionState {
    /// Exclusive ownership: reads, mutations, leases, moves, and drops are permitted (`0`).
    Owned = 0,
    /// Active compile-time read lease: reads permitted, mutations and nested leases rejected (`1`).
    Leased = 1,
    /// Moved or dropped: all accesses rejected except restoring `Owned` via `RegionNew` or `RegionMove` destination (`2`).
    Moved = 2,
}

impl RegionState {
    /// Decodes a raw `u32` tag into a [`RegionState`].
    #[must_use]
    pub const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::Owned),
            1 => Some(Self::Leased),
            2 => Some(Self::Moved),
            _ => None,
        }
    }
}

/// Decoded per-slot function region effect from a [`ProofRuleKind::FuncRegionEffect`] entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FuncRegionEffectInfo {
    /// Function identifier (`target_arena`).
    pub func_id: u16,
    /// Region slot in `0..64`, or `None` for the empty-footprint sentinel (`0xFFFF`).
    pub slot: Option<u16>,
    /// Required region typestate on function entry (always `Owned` when `slot` is `None`).
    pub pre: RegionState,
    /// Guaranteed region typestate on function exit (always `Owned` when `slot` is `None`).
    pub post: RegionState,
}

/// Decoded function signature from a [`ProofRuleKind::FuncSig`] proof entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FuncSigInfo {
    /// Function identifier (`0..func_count`).
    pub func_id: u16,
    /// Parameter count (`0..=4`).
    pub arity: u8,
    /// Parameter element types in slots `0..arity` (unused slots are `ElemType::I64`).
    pub params: [ElemType; 4],
    /// Return element type (`None` for `void`).
    pub ret_elem: Option<ElemType>,
}

/// 16-byte sidecar refinement proof certificate used for `ArenaSlice` and `Gather`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProofEntry {
    /// Proof rule kind.
    pub rule_kind: ProofRuleKind,
    /// Target arena whose bounds are being proven.
    pub target_arena: u16,
    /// Lower bound (`lo`).
    pub bound_lo: u32,
    /// Upper bound (`hi`, must be `<= target_arena.element_count`).
    pub bound_hi: u32,
    /// Optional witness node index.
    pub witness_node: u32,
}

impl ProofEntry {
    /// Constructs a [`ProofRuleKind::FuncSig`] entry for `func_id`, `params` (`0..=4`), and optional return type.
    #[must_use]
    pub fn func_sig(func_id: u16, params: &[ElemType], ret_elem: Option<ElemType>) -> Self {
        let mut packed: u32 = 0;
        for (i, &el) in params.iter().take(4).enumerate() {
            packed |= (el as u32) << (i * 4);
        }
        Self {
            rule_kind: ProofRuleKind::FuncSig,
            target_arena: func_id,
            bound_lo: u32::try_from(params.len()).unwrap_or(4),
            bound_hi: packed,
            witness_node: ret_elem.map_or(0, |el| el as u32),
        }
    }

    /// Decodes a [`FuncSigInfo`] from a [`ProofRuleKind::FuncSig`] proof entry.
    ///
    /// Returns `None` if `rule_kind != FuncSig`, `arity > 4`, any param nibble or return tag is invalid,
    /// or unused high bits in `bound_hi` are non-zero.
    #[must_use]
    pub const fn decode_func_sig(self) -> Option<FuncSigInfo> {
        if !matches!(self.rule_kind, ProofRuleKind::FuncSig) || self.bound_lo > 4 {
            return None;
        }
        let arity = self.bound_lo as u8;
        if (self.bound_hi >> (arity * 4)) != 0 {
            return None;
        }
        let mut params = [ElemType::I64; 4];
        let mut i = 0u8;
        while i < arity {
            let nibble = ((self.bound_hi >> (i * 4)) & 0x0F) as u8;
            let elem = match ElemType::from_u8(nibble) {
                Ok(e) => e,
                Err(_) => return None,
            };
            match i {
                0 => params[0] = elem,
                1 => params[1] = elem,
                2 => params[2] = elem,
                3 => params[3] = elem,
                _ => return None,
            }
            i += 1;
        }
        let ret_elem = if self.witness_node == 0 {
            None
        } else if self.witness_node > 0xFF {
            return None;
        } else {
            match ElemType::from_u8(self.witness_node as u8) {
                Ok(e) => Some(e),
                Err(_) => return None,
            }
        };
        Some(FuncSigInfo {
            func_id: self.target_arena,
            arity,
            params,
            ret_elem,
        })
    }

    /// Constructs a [`ProofRuleKind::RegionDecl`] entry encoding `(elem, role)` in `witness_node`.
    #[must_use]
    pub const fn region_decl(
        slot: u16,
        min_len: u32,
        max_len: u32,
        elem: ElemType,
        role: RegionRole,
    ) -> Self {
        Self {
            rule_kind: ProofRuleKind::RegionDecl,
            target_arena: slot,
            bound_lo: min_len,
            bound_hi: max_len,
            witness_node: (elem as u32) | ((role as u32) << 8),
        }
    }

    /// Decodes `(ElemType, RegionRole)` from a [`ProofRuleKind::RegionDecl`] `witness_node` field.
    ///
    /// Returns `None` if upper bits are non-zero, the element type is not in `{F64, I64, BoolMask, U8}`, or the role is unknown.
    #[must_use]
    pub const fn decode_region_decl_witness(witness_node: u32) -> Option<(ElemType, RegionRole)> {
        if (witness_node >> 16) != 0 {
            return None;
        }
        let elem = match (witness_node & 0xFF) as u8 {
            0x1 => ElemType::F64,
            0x2 => ElemType::I64,
            0x3 => ElemType::BoolMask,
            0x5 => ElemType::U8,
            _ => return None,
        };
        let Some(role) = RegionRole::from_u8(((witness_node >> 8) & 0xFF) as u8) else {
            return None;
        };
        Some((elem, role))
    }

    /// Constructs a [`ProofRuleKind::FuncRegionEffect`] entry for `func_id`.
    ///
    /// Pass `slot = None` to encode the empty-footprint sentinel (`bound_lo = 0xFFFF`, `bound_hi = 0`, `witness_node = 0`).
    #[must_use]
    pub const fn func_region_effect(
        func_id: u16,
        slot: Option<u16>,
        pre: RegionState,
        post: RegionState,
    ) -> Self {
        match slot {
            Some(s) => Self {
                rule_kind: ProofRuleKind::FuncRegionEffect,
                target_arena: func_id,
                bound_lo: s as u32,
                bound_hi: pre as u32,
                witness_node: post as u32,
            },
            None => Self {
                rule_kind: ProofRuleKind::FuncRegionEffect,
                target_arena: func_id,
                bound_lo: REGION_FOOTPRINT_NONE,
                bound_hi: 0,
                witness_node: 0,
            },
        }
    }

    /// Decodes a [`FuncRegionEffectInfo`] from a [`ProofRuleKind::FuncRegionEffect`] proof entry.
    ///
    /// Returns `None` if `rule_kind != FuncRegionEffect`, if the empty-footprint sentinel (`0xFFFF`)
    /// has non-zero `bound_hi` or `witness_node`, if `slot >= MAX_REGION_SLOTS`, or if `pre`/`post` is invalid.
    #[must_use]
    pub const fn decode_func_region_effect(self) -> Option<FuncRegionEffectInfo> {
        if !matches!(self.rule_kind, ProofRuleKind::FuncRegionEffect) {
            return None;
        }
        if self.bound_lo == REGION_FOOTPRINT_NONE {
            if self.bound_hi != 0 || self.witness_node != 0 {
                return None;
            }
            return Some(FuncRegionEffectInfo {
                func_id: self.target_arena,
                slot: None,
                pre: RegionState::Owned,
                post: RegionState::Owned,
            });
        }
        if self.bound_lo >= MAX_REGION_SLOTS as u32 {
            return None;
        }
        let Some(pre) = RegionState::from_u32(self.bound_hi) else {
            return None;
        };
        let Some(post) = RegionState::from_u32(self.witness_node) else {
            return None;
        };
        Some(FuncRegionEffectInfo {
            func_id: self.target_arena,
            slot: Some(self.bound_lo as u16),
            pre,
            post,
        })
    }

    /// Constructs a [`ProofRuleKind::ConstDataSeg`] entry declaring segment `seg_id` at `[offset..offset+len)`.
    #[must_use]
    pub const fn const_data_seg(seg_id: u16, offset: u32, len: u32) -> Self {
        Self {
            rule_kind: ProofRuleKind::ConstDataSeg,
            target_arena: seg_id,
            bound_lo: offset,
            bound_hi: len,
            witness_node: 0,
        }
    }

    /// Constructs a [`ProofRuleKind::ConstDataInBounds`] proof entry for segment `seg_id` with upper bound `bound_hi`.
    #[must_use]
    pub const fn const_data_in_bounds(seg_id: u16, bound_hi: u32) -> Self {
        Self {
            rule_kind: ProofRuleKind::ConstDataInBounds,
            target_arena: seg_id,
            bound_lo: 0,
            bound_hi,
            witness_node: 0,
        }
    }

    /// Constructs a [`ProofRuleKind::BrTableSpec`] entry for `br_table_id` with `default_depth` and `case_count` `u32` depths at `offset` in `const_data`.
    #[must_use]
    pub const fn br_table_spec(
        br_table_id: u32,
        default_depth: u16,
        offset: u32,
        case_count: u32,
    ) -> Self {
        Self {
            rule_kind: ProofRuleKind::BrTableSpec,
            target_arena: default_depth,
            bound_lo: offset,
            bound_hi: case_count,
            witness_node: br_table_id,
        }
    }

    /// Constructs a [`ProofRuleKind::CallTable`] entry for `table_id` with `entry_count` `u32` function IDs at `offset` in `const_data`.
    #[must_use]
    pub const fn call_table(table_id: u16, offset: u32, entry_count: u32) -> Self {
        Self {
            rule_kind: ProofRuleKind::CallTable,
            target_arena: table_id,
            bound_lo: offset,
            bound_hi: entry_count,
            witness_node: 0,
        }
    }

    /// Constructs a [`ProofRuleKind::ChanDecl`] entry encoding `(kind, elem)` in `witness_node`.
    #[must_use]
    pub const fn chan_decl(
        slot: u16,
        capacity: u32,
        kind: ChanKind,
        elem: ElemType,
        region_max_len: u32,
    ) -> Self {
        Self {
            rule_kind: ProofRuleKind::ChanDecl,
            target_arena: slot,
            bound_lo: capacity,
            bound_hi: region_max_len,
            witness_node: (kind as u32) | ((elem as u32) << 8),
        }
    }

    /// Decodes a [`ChanDeclInfo`] from a [`ProofRuleKind::ChanDecl`] proof entry.
    ///
    /// Returns `None` if `rule_kind != ChanDecl`, upper witness bits are non-zero,
    /// `kind` is invalid, or `elem` is not in `{F64, I64, BoolMask, U8}`.
    #[must_use]
    pub const fn decode_chan_decl(self) -> Option<ChanDeclInfo> {
        if !matches!(self.rule_kind, ProofRuleKind::ChanDecl) || (self.witness_node >> 16) != 0 {
            return None;
        }
        let Some(kind) = ChanKind::from_u8((self.witness_node & 0xFF) as u8) else {
            return None;
        };
        let elem = match ((self.witness_node >> 8) & 0xFF) as u8 {
            0x1 => ElemType::F64,
            0x2 => ElemType::I64,
            0x3 => ElemType::BoolMask,
            0x5 => ElemType::U8,
            _ => return None,
        };
        Some(ChanDeclInfo {
            slot: self.target_arena,
            capacity: self.bound_lo,
            kind,
            elem,
            region_max_len: self.bound_hi,
        })
    }

    /// Constructs a [`ProofRuleKind::FuncProofBase`] entry binding `func_id` to the proof window
    /// `[proof_base..proof_base + window_len)` (`1 <= window_len <= 255`, `witness_node = 0`).
    #[must_use]
    pub const fn func_proof_base(func_id: u16, proof_base: u32, window_len: u32) -> Self {
        Self {
            rule_kind: ProofRuleKind::FuncProofBase,
            target_arena: func_id,
            bound_lo: proof_base,
            bound_hi: window_len,
            witness_node: 0,
        }
    }

    /// Encodes the proof entry into 16 bytes.
    #[must_use]
    pub fn to_bytes(self) -> [u8; RL_FRAME_SIZE] {
        let mut out = [0u8; RL_FRAME_SIZE];
        out[0..2].copy_from_slice(&(self.rule_kind as u16).to_le_bytes());
        out[2..4].copy_from_slice(&self.target_arena.to_le_bytes());
        out[4..8].copy_from_slice(&self.bound_lo.to_le_bytes());
        out[8..12].copy_from_slice(&self.bound_hi.to_le_bytes());
        out[12..16].copy_from_slice(&self.witness_node.to_le_bytes());
        out
    }

    /// Decodes a [`ProofEntry`] from a 16-byte slice.
    ///
    /// # Errors
    /// Returns [`RulFormatError`] if the rule kind or slice size is invalid.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, RulFormatError> {
        let chunk: &[u8; RL_FRAME_SIZE] = bytes
            .try_into()
            .map_err(|_err| RulFormatError::TruncatedSection("ProofEntry"))?;
        let rule_raw = u16::from_le_bytes([chunk[0], chunk[1]]);
        let rule_kind = ProofRuleKind::from_u16(rule_raw)?;
        let target_arena = u16::from_le_bytes([chunk[2], chunk[3]]);
        let bound_lo = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        let bound_hi = u32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
        let witness_node = u32::from_le_bytes([chunk[12], chunk[13], chunk[14], chunk[15]]);
        Ok(Self {
            rule_kind,
            target_arena,
            bound_lo,
            bound_hi,
            witness_node,
        })
    }
}

/// Pure stack-only validation kernel for a [`ProofRuleKind::FuncProofBase`] sidecar entry.
///
/// Enforces:
/// - `func_count > 0` (`FuncSig` mode active),
/// - `func_id < func_count` and `!is_imported_func`,
/// - at most one `FuncProofBase` per `func_id` (`!already_seen`),
/// - `witness_node == 0`,
/// - `1 <= window_len <= 255`,
/// - `proof_base.checked_add(window_len) <= Some(proof_count)`.
#[expect(
    clippy::too_many_arguments,
    reason = "pure stack-only const validation kernel shared by verifier and Kani formal proof"
)]
pub(crate) const fn validate_func_proof_base_fields(
    func_id: u16,
    func_count: u16,
    is_imported_func: bool,
    already_seen: bool,
    proof_base: u32,
    window_len: u32,
    witness_node: u32,
    proof_count: u32,
) -> Result<(u32, u32), &'static str> {
    if func_count == 0 {
        return Err("FuncProofBase requires a function program with FuncSig entries");
    }
    if func_id >= func_count {
        return Err("FuncProofBase targets unknown func_id");
    }
    if is_imported_func {
        return Err("FuncProofBase cannot target an imported function");
    }
    if already_seen {
        return Err("duplicate FuncProofBase entry for func_id");
    }
    if witness_node != 0 {
        return Err("FuncProofBase witness_node must be 0");
    }
    if window_len == 0 || window_len > 255 {
        return Err("FuncProofBase window_len must be in 1..=255");
    }
    let Some(window_end) = proof_base.checked_add(window_len) else {
        return Err("FuncProofBase proof_base + window_len overflows u32");
    };
    if window_end > proof_count {
        return Err("FuncProofBase window exceeds proof table length");
    }
    Ok((proof_base, window_len))
}

/// Pure stack-only $O(1)$ per-function proof-window index resolver.
///
/// Maps 1-based `proof_idx` (`1 <= proof_idx <= window_len`) to 0-based table index
/// `(proof_base + proof_idx - 1) as usize`, failing closed with `None` on `proof_idx == 0`,
/// `proof_idx > window_len`, `u32` overflow, or index `>= proof_count`.
#[must_use]
pub(crate) const fn resolve_func_proof_table_index(
    proof_base: u32,
    window_len: u32,
    proof_count: u32,
    proof_idx: u8,
) -> Option<usize> {
    let k = proof_idx as u32;
    if k == 0 || k > window_len {
        return None;
    }
    let Some(idx_u32) = proof_base.checked_add(k - 1) else {
        return None;
    };
    if idx_u32 >= proof_count {
        return None;
    }
    if (idx_u32 as u64) > (usize::MAX as u64) {
        return None;
    }
    Some(idx_u32 as usize)
}

/// Fixed-size 128-bit (16-byte) Rul instruction frame: `Algorithm + Schedule + Proof`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C, align(16))]
pub struct NodeFrame {
    /// Operation code (`Algorithm`).
    pub opcode: Opcode,
    /// Element type and SIMD lane width (`Algorithm`).
    pub type_lane: TypeLane,
    /// Kernel fusion group and hardware policy (`Schedule`).
    pub schedule: ScheduleHint,
    /// Proof certificate index (`0 = TRIVIAL_BY_SHAPE`, `>0 = Sidecar ProofEntry`).
    pub proof_idx: u8,
    /// Explicit ownership/lease certificate (`Proof`).
    pub token_op: TokenOp,
    /// First input operand (node index, arena ID, or low 32 bits of constant).
    pub in_a: u32,
    /// Second input operand (node index or high 32 bits of constant).
    pub in_b: u32,
}

impl NodeFrame {
    /// Encodes a [`Opcode::ConstF64`] frame from a 64-bit float value.
    #[must_use]
    pub fn const_f64(value: f64, schedule: ScheduleHint) -> Self {
        let bits = value.to_bits();
        let low = (bits & 0xFFFF_FFFF) as u32;
        let high = (bits >> 32) as u32;
        Self {
            opcode: Opcode::ConstF64,
            type_lane: TypeLane::F64_SCALAR,
            schedule,
            proof_idx: 0,
            token_op: TokenOp::PURE,
            in_a: low,
            in_b: high,
        }
    }

    /// Extracts the `f64` constant stored in `in_a` and `in_b`.
    #[must_use]
    pub const fn decode_const_f64(self) -> f64 {
        let bits = (self.in_a as u64) | ((self.in_b as u64) << 32);
        f64::from_bits(bits)
    }

    /// Encodes a [`Opcode::ConstI64`] frame from a 64-bit signed integer value.
    #[must_use]
    pub const fn const_i64(value: i64, schedule: ScheduleHint) -> Self {
        #[expect(
            clippy::cast_sign_loss,
            reason = "splitting 64-bit two's-complement integer into exact low/high u32 halves"
        )]
        let (low, high) = {
            let bits = value as u64;
            ((bits & 0xFFFF_FFFF) as u32, (bits >> 32) as u32)
        };
        Self {
            opcode: Opcode::ConstI64,
            type_lane: TypeLane::I64_SCALAR,
            schedule,
            proof_idx: 0,
            token_op: TokenOp::PURE,
            in_a: low,
            in_b: high,
        }
    }

    /// Extracts the `i64` constant stored in `in_a` and `in_b`.
    #[must_use]
    pub const fn decode_const_i64(self) -> i64 {
        #[expect(
            clippy::cast_possible_wrap,
            reason = "reconstructing 64-bit two's-complement integer from low/high u32 halves"
        )]
        {
            let bits = (self.in_a as u64) | ((self.in_b as u64) << 32);
            bits as i64
        }
    }

    /// Packs two 16-bit node indices `(lo, hi)` into a 32-bit operand field (`Fma` `(b, c)` or `RegionStore` `(idx, val)`).
    #[must_use]
    pub const fn encode_u16_pair(lo: u16, hi: u16) -> u32 {
        (lo as u32) | ((hi as u32) << 16)
    }

    /// Unpacks two 16-bit node indices `(lo, hi)` from `self.in_b`.
    #[must_use]
    pub const fn decode_u16_pair(self) -> (u32, u32) {
        (self.in_b & 0xFFFF, self.in_b >> 16)
    }

    /// Unpacks two 16-bit fields `(lo, hi)` from `self.in_a` (used by `CallIndirect` `(table_id, index_node)`).
    #[must_use]
    pub const fn decode_in_a_u16_pair(self) -> (u32, u32) {
        (self.in_a & 0xFFFF, self.in_a >> 16)
    }

    /// Packs the second (`in_b`) and third (`in_c`) 16-bit node indices into the `in_b` field of an [`Opcode::Fma`] frame.
    #[must_use]
    pub const fn encode_fma_bc(in_b: u16, in_c: u16) -> u32 {
        Self::encode_u16_pair(in_b, in_c)
    }

    /// Unpacks the `(in_b, in_c)` node indices from the `in_b` field of an [`Opcode::Fma`] frame.
    #[must_use]
    pub const fn decode_fma_bc(self) -> (u32, u32) {
        self.decode_u16_pair()
    }

    /// Encodes a ternary [`Opcode::Fma`] frame (`a * b + c` with single IEEE-754 rounding).
    #[must_use]
    pub const fn fma(
        type_lane: TypeLane,
        in_a: u32,
        in_b: u16,
        in_c: u16,
        schedule: ScheduleHint,
    ) -> Self {
        Self {
            opcode: Opcode::Fma,
            type_lane,
            schedule,
            proof_idx: 0,
            token_op: TokenOp::PURE,
            in_a,
            in_b: Self::encode_fma_bc(in_b, in_c),
        }
    }

    /// Serializes the 128-bit frame into 16 little-endian bytes.
    #[must_use]
    pub fn to_bytes(self) -> [u8; RL_FRAME_SIZE] {
        let mut out = [0u8; RL_FRAME_SIZE];
        out[0] = self.opcode as u8;
        out[1] = self.type_lane.to_u8();
        out[2] = self.schedule.to_u8();
        out[3] = self.proof_idx;
        out[4..8].copy_from_slice(&self.token_op.to_u32().to_le_bytes());
        out[8..12].copy_from_slice(&self.in_a.to_le_bytes());
        out[12..16].copy_from_slice(&self.in_b.to_le_bytes());
        out
    }

    /// Deserializes a 128-bit frame from a 16-byte slice.
    ///
    /// # Errors
    /// Returns [`RulFormatError`] if any byte field is invalid.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, RulFormatError> {
        let chunk: &[u8; RL_FRAME_SIZE] = bytes
            .try_into()
            .map_err(|_err| RulFormatError::TruncatedSection("NodeFrame"))?;
        let opcode = Opcode::from_u8(chunk[0])?;
        let type_lane = TypeLane::from_u8(chunk[1])?;
        let schedule = ScheduleHint::from_u8(chunk[2])?;
        let proof_idx = chunk[3];
        let token_raw = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        let token_op = TokenOp::from_u32(token_raw)?;
        let in_a = u32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
        let in_b = u32::from_le_bytes([chunk[12], chunk[13], chunk[14], chunk[15]]);
        Ok(Self {
            opcode,
            type_lane,
            schedule,
            proof_idx,
            token_op,
            in_a,
            in_b,
        })
    }
}

/// Direction of a module symbol declaration in Section 5b (`link_meta`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum LinkDirection {
    /// Symbol exported by this module (`0`).
    Export = 0,
    /// Symbol imported by this module from another module (`1`).
    Import = 1,
}

impl LinkDirection {
    const fn from_u8(raw: u8) -> Result<Self, RulFormatError> {
        match raw {
            0 => Ok(Self::Export),
            1 => Ok(Self::Import),
            _ => Err(RulFormatError::InvalidLinkMetadata(
                "invalid link symbol direction byte",
            )),
        }
    }
}

/// Entity kind referenced by a module symbol declaration in Section 5b (`link_meta`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum LinkSymbolKind {
    /// Function identifier (`0`).
    Func = 0,
    /// Region slot (`1`).
    Region = 1,
    /// Bounded MPMC channel slot (`2`).
    Chan = 2,
}

impl LinkSymbolKind {
    const fn from_u8(raw: u8) -> Result<Self, RulFormatError> {
        match raw {
            0 => Ok(Self::Func),
            1 => Ok(Self::Region),
            2 => Ok(Self::Chan),
            _ => Err(RulFormatError::InvalidLinkMetadata(
                "invalid link symbol kind byte",
            )),
        }
    }
}

/// Validates a canonical module export/import symbol name (`1..=128` ASCII bytes in `[A-Za-z0-9_.:/-]+`).
#[must_use]
pub fn is_valid_link_symbol_name(name: &str) -> bool {
    let bytes = name.as_bytes();
    !bytes.is_empty()
        && bytes.len() <= MAX_LINK_NAME_LEN
        && bytes
            .iter()
            .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b':' | b'/' | b'-'))
}

/// Single canonical export or import declaration stored in Section 5b (`link_meta`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinkSymbol {
    /// Export (`0`) or Import (`1`).
    pub direction: LinkDirection,
    /// Function (`0`) or Region (`1`).
    pub kind: LinkSymbolKind,
    /// Module-local `func_id` or region `slot`.
    pub local_id: u16,
    /// Canonical ASCII symbol name (`1..=128` bytes, `[A-Za-z0-9_.:/-]+`).
    pub name: String,
}

/// Decoded Section 5b (`link_meta`) module interface table (`RLMK` v1).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LinkMetadata {
    /// Ordered module export and import declarations.
    pub entries: Vec<LinkSymbol>,
}

impl LinkMetadata {
    /// Encodes the module link metadata into canonical Section 5b bytes (`RLMK` v1).
    ///
    /// An empty entry list encodes to an empty byte vector (`Vec::new()`) to preserve
    /// `v0.5.0` binary and hash compatibility for self-contained executables.
    ///
    /// # Errors
    /// Returns [`RulFormatError::InvalidLinkMetadata`] if entry count, symbol names, or total byte size exceed bounds.
    pub fn to_bytes(&self) -> Result<Vec<u8>, RulFormatError> {
        if self.entries.is_empty() {
            return Ok(Vec::new());
        }
        if self.entries.len() > MAX_LINK_ENTRIES {
            return Err(RulFormatError::InvalidLinkMetadata(
                "link_meta entry count exceeds 4096",
            ));
        }
        let mut total_bytes: usize = 8;
        for entry in &self.entries {
            if !is_valid_link_symbol_name(&entry.name) {
                return Err(RulFormatError::InvalidLinkMetadata(
                    "invalid link symbol name (must be 1..=128 ASCII chars in [A-Za-z0-9_.:/-])",
                ));
            }
            total_bytes = total_bytes
                .checked_add(6)
                .and_then(|v| v.checked_add(entry.name.len()))
                .ok_or(RulFormatError::InvalidLinkMetadata(
                    "link_meta byte length overflow",
                ))?;
        }
        if total_bytes > (MAX_LINK_META_BYTES as usize) {
            return Err(RulFormatError::InvalidLinkMetadata(
                "link_meta exceeds MAX_LINK_META_BYTES (2 MiB)",
            ));
        }
        let entry_count = u16::try_from(self.entries.len()).map_err(|_e| {
            RulFormatError::InvalidLinkMetadata("link_meta entry count exceeds u16::MAX")
        })?;

        let mut out = Vec::with_capacity(total_bytes);
        out.extend_from_slice(&LINK_META_MAGIC);
        out.extend_from_slice(&LINK_META_VERSION.to_le_bytes());
        out.extend_from_slice(&entry_count.to_le_bytes());
        for entry in &self.entries {
            let name_len = u16::try_from(entry.name.len()).map_err(|_e| {
                RulFormatError::InvalidLinkMetadata("link symbol name exceeds 128 bytes")
            })?;
            out.push(entry.direction as u8);
            out.push(entry.kind as u8);
            out.extend_from_slice(&entry.local_id.to_le_bytes());
            out.extend_from_slice(&name_len.to_le_bytes());
            out.extend_from_slice(entry.name.as_bytes());
        }
        Ok(out)
    }

    /// Decodes and validates canonical Section 5b (`link_meta`) bytes (`RLMK` v1).
    ///
    /// An empty byte slice decodes to an empty [`LinkMetadata`].
    ///
    /// # Errors
    /// Returns [`RulFormatError::InvalidLinkMetadata`] if magic, version, entry count, bounds,
    /// symbol names, or trailing bytes are invalid.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, RulFormatError> {
        if bytes.is_empty() {
            return Ok(Self::default());
        }
        if bytes.len() > (MAX_LINK_META_BYTES as usize) {
            return Err(RulFormatError::InvalidLinkMetadata(
                "link_meta exceeds MAX_LINK_META_BYTES (2 MiB)",
            ));
        }
        let header: &[u8; 8] = bytes.get(0..8).and_then(|s| s.try_into().ok()).ok_or(
            RulFormatError::InvalidLinkMetadata("truncated link_meta header"),
        )?;
        if header[0..4] != LINK_META_MAGIC {
            return Err(RulFormatError::InvalidLinkMetadata(
                "invalid link_meta magic (expected RLMK)",
            ));
        }
        let version = u16::from_le_bytes([header[4], header[5]]);
        if version != LINK_META_VERSION {
            return Err(RulFormatError::InvalidLinkMetadata(
                "unsupported link_meta version (expected 1)",
            ));
        }
        let entry_count = usize::from(u16::from_le_bytes([header[6], header[7]]));
        if entry_count > MAX_LINK_ENTRIES {
            return Err(RulFormatError::InvalidLinkMetadata(
                "link_meta entry count exceeds 4096",
            ));
        }

        let mut entries = Vec::with_capacity(entry_count);
        let mut offset: usize = 8;
        for _ in 0..entry_count {
            let fixed_end = offset
                .checked_add(6)
                .ok_or(RulFormatError::InvalidLinkMetadata(
                    "link_meta offset overflow",
                ))?;
            let fixed: &[u8; 6] = bytes
                .get(offset..fixed_end)
                .and_then(|s| s.try_into().ok())
                .ok_or(RulFormatError::InvalidLinkMetadata(
                    "truncated link_meta entry header",
                ))?;
            offset = fixed_end;

            let direction = LinkDirection::from_u8(fixed[0])?;
            let kind = LinkSymbolKind::from_u8(fixed[1])?;
            let local_id = u16::from_le_bytes([fixed[2], fixed[3]]);
            let name_len = usize::from(u16::from_le_bytes([fixed[4], fixed[5]]));
            if name_len == 0 || name_len > MAX_LINK_NAME_LEN {
                return Err(RulFormatError::InvalidLinkMetadata(
                    "link_meta symbol name length must be in 1..=128",
                ));
            }
            let name_end =
                offset
                    .checked_add(name_len)
                    .ok_or(RulFormatError::InvalidLinkMetadata(
                        "link_meta name offset overflow",
                    ))?;
            let name_bytes =
                bytes
                    .get(offset..name_end)
                    .ok_or(RulFormatError::InvalidLinkMetadata(
                        "truncated link_meta symbol name",
                    ))?;
            offset = name_end;

            let name_str = std::str::from_utf8(name_bytes).map_err(|_e| {
                RulFormatError::InvalidLinkMetadata("non-UTF8 link_meta symbol name")
            })?;
            if !is_valid_link_symbol_name(name_str) {
                return Err(RulFormatError::InvalidLinkMetadata(
                    "invalid link_meta symbol name characters",
                ));
            }
            entries.push(LinkSymbol {
                direction,
                kind,
                local_id,
                name: name_str.to_owned(),
            });
        }
        if offset != bytes.len() {
            return Err(RulFormatError::InvalidLinkMetadata(
                "trailing bytes after link_meta entries",
            ));
        }
        Ok(Self { entries })
    }
}

/// Validates a canonical Section 5c (`ffi_meta`) shared-library SONAME directly on raw bytes
/// without invoking UTF-8 validation.
///
/// Permits `1..=128` ASCII bytes in `[A-Za-z0-9._+-]`, forbidding leading `.`,
/// path traversal (`..`), path separators (`/` / `\`), NUL, and whitespace.
#[must_use]
pub fn is_valid_ffi_lib_bytes(bytes: &[u8]) -> bool {
    if bytes.is_empty() || bytes.len() > MAX_FFI_LIB_NAME_LEN {
        return false;
    }
    if bytes.first() == Some(&b'.') {
        return false;
    }
    let mut prev_dot = false;
    for &b in bytes {
        if !(b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b'+')) {
            return false;
        }
        if b == b'.' {
            if prev_dot {
                return false;
            }
            prev_dot = true;
        } else {
            prev_dot = false;
        }
    }
    true
}

/// Validates a canonical Section 5c (`ffi_meta`) shared-library SONAME.
///
/// Permits `1..=128` ASCII characters in `[A-Za-z0-9._+-]`, forbidding leading `.`,
/// path traversal (`..`), path separators (`/` / `\`), NUL, and whitespace.
#[must_use]
pub fn is_valid_ffi_lib_name(name: &str) -> bool {
    is_valid_ffi_lib_bytes(name.as_bytes())
}

/// Validates a canonical Section 5c (`ffi_meta`) C ABI symbol identifier
/// (`[A-Za-z_][A-Za-z0-9_]*`, `1..=128` ASCII bytes) directly on raw bytes without
/// invoking UTF-8 validation.
#[must_use]
pub fn is_valid_ffi_sym_bytes(bytes: &[u8]) -> bool {
    if bytes.is_empty() || bytes.len() > MAX_FFI_SYM_NAME_LEN {
        return false;
    }
    let Some(&first) = bytes.first() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return false;
    }
    bytes
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || b == b'_')
}

/// Validates a canonical Section 5c (`ffi_meta`) C ABI symbol identifier (`[A-Za-z_][A-Za-z0-9_]*`, `1..=128` bytes).
#[must_use]
pub fn is_valid_ffi_sym_name(name: &str) -> bool {
    is_valid_ffi_sym_bytes(name.as_bytes())
}

/// Foreign-function parameter kind declared in Section 5c (`RLFF` v1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FfiParamKind {
    /// 64-bit signed integer or opaque handle (`int64_t` / `void*` handle).
    I64 = 0,
    /// 64-bit IEEE-754 floating-point value (`double`).
    F64 = 1,
    /// Read-only pointer into a `Leased` `U8` region slice (`const uint8_t*`).
    PtrRo = 2,
    /// Read-only NUL-terminated pointer copied/verified from a `Leased` `U8` region slice (`const char*`).
    PtrNul = 3,
    /// Mutable pointer into an `Owned`, unleased `Plain`/`Output` `U8` or `I64` region slice (`uint8_t*` / `int64_t*`).
    PtrMut = 4,
}

impl FfiParamKind {
    /// Decodes a raw byte into an [`FfiParamKind`].
    ///
    /// # Errors
    /// Returns [`RulFormatError::InvalidFfiMetadata`] if the discriminant is invalid.
    pub const fn from_u8(raw: u8) -> Result<Self, RulFormatError> {
        match raw {
            0 => Ok(Self::I64),
            1 => Ok(Self::F64),
            2 => Ok(Self::PtrRo),
            3 => Ok(Self::PtrNul),
            4 => Ok(Self::PtrMut),
            _ => Err(RulFormatError::InvalidFfiMetadata(
                "invalid FFI parameter kind discriminant",
            )),
        }
    }
}

/// Foreign-function return kind declared in Section 5c (`RLFF` v1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FfiRetKind {
    /// No C return value; [`Opcode::FfiCall`] produces `I64` scalar `0`.
    Void = 0,
    /// 64-bit integer or opaque handle return (`rax` -> `I64` scalar).
    I64 = 1,
    /// 64-bit IEEE-754 float return (`xmm0` -> `F64` scalar).
    F64 = 2,
}

impl FfiRetKind {
    /// Decodes a raw byte into an [`FfiRetKind`].
    ///
    /// # Errors
    /// Returns [`RulFormatError::InvalidFfiMetadata`] if the discriminant is invalid.
    pub const fn from_u8(raw: u8) -> Result<Self, RulFormatError> {
        match raw {
            0 => Ok(Self::Void),
            1 => Ok(Self::I64),
            2 => Ok(Self::F64),
            _ => Err(RulFormatError::InvalidFfiMetadata(
                "invalid FFI return kind discriminant",
            )),
        }
    }
}

/// Pointer slice access mode encoded in the high 16 bits of [`Opcode::FfiBuf`]'s `in_a` operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum FfiBufMode {
    /// Read-only slice of a `Leased` `U8` region (`0`).
    PtrRo = 0,
    /// NUL-terminated read-only slice of a `Leased` `U8` region (`1`).
    PtrNul = 1,
    /// Mutable slice of an `Owned`, unleased `Plain`/`Output` `U8` or `I64` region (`2`).
    PtrMut = 2,
}

impl FfiBufMode {
    /// Decodes a raw `u16` mode discriminant into an [`FfiBufMode`].
    #[must_use]
    pub const fn from_u16(raw: u16) -> Option<Self> {
        match raw {
            0 => Some(Self::PtrRo),
            1 => Some(Self::PtrNul),
            2 => Some(Self::PtrMut),
            _ => None,
        }
    }

    /// Maps this [`FfiBufMode`] to the matching [`FfiParamKind`].
    #[must_use]
    pub const fn to_param_kind(self) -> FfiParamKind {
        match self {
            Self::PtrRo => FfiParamKind::PtrRo,
            Self::PtrNul => FfiParamKind::PtrNul,
            Self::PtrMut => FfiParamKind::PtrMut,
        }
    }
}

/// Decoded Section 5c (`RLFF` v1 / v2) 12-byte header fields (zero heap allocations).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RlffHeaderInfo {
    /// Wire version (`1` = `RLFF` v1, `2` = `RLFF` v2).
    pub(crate) version: u8,
    /// Number of SONAME entries (`1..=4096`).
    pub(crate) lib_count: usize,
    /// Number of foreign-function import entries (`1..=4096`).
    pub(crate) import_count: usize,
}

/// Zero-allocation decoded view of a single Section 5c (`RLFF` v1 / v2) import record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RlffRecordView<'a> {
    pub(crate) lib_idx: u16,
    pub(crate) arity: u8,
    pub(crate) ret: FfiRetKind,
    pub(crate) params: [FfiParamKind; MAX_FFI_ARITY],
    pub(crate) import_flags: u16,
    pub(crate) sym_bytes: &'a [u8],
    pub(crate) next_offset: usize,
}

/// Validates and decodes the 12-byte Section 5c (`RLFF` v1 / v2) header without heap allocation.
///
/// Returns `Ok(None)` for an empty slice, or `Ok(Some(info))` for a valid non-empty header.
pub(crate) fn decode_rlff_header(bytes: &[u8]) -> Result<Option<RlffHeaderInfo>, RulFormatError> {
    if bytes.is_empty() {
        return Ok(None);
    }
    if bytes.len() > (MAX_FFI_META_BYTES as usize) {
        return Err(RulFormatError::InvalidFfiMetadata(
            "ffi_meta exceeds MAX_FFI_META_BYTES (2 MiB)",
        ));
    }
    let header: &[u8; 12] = bytes.get(0..12).and_then(|s| s.try_into().ok()).ok_or(
        RulFormatError::InvalidFfiMetadata("truncated ffi_meta header"),
    )?;
    if header[0..4] != FFI_META_MAGIC {
        return Err(RulFormatError::InvalidFfiMetadata(
            "invalid ffi_meta magic (expected RLFF)",
        ));
    }
    let version = header[4];
    if version != FFI_META_VERSION && version != FFI_META_VERSION_V2 {
        return Err(RulFormatError::InvalidFfiMetadata(
            "unsupported ffi_meta version (expected 1 or 2)",
        ));
    }
    if header[5] != 0 || header[10] != 0 || header[11] != 0 {
        return Err(RulFormatError::InvalidFfiMetadata(
            "non-zero reserved bytes in ffi_meta header",
        ));
    }
    let lib_count = usize::from(u16::from_le_bytes([header[6], header[7]]));
    let import_count = usize::from(u16::from_le_bytes([header[8], header[9]]));
    if lib_count == 0 || import_count == 0 {
        return Err(RulFormatError::InvalidFfiMetadata(
            "non-empty ffi_meta must declare at least one library and one import",
        ));
    }
    if lib_count > MAX_FFI_LIBS {
        return Err(RulFormatError::InvalidFfiMetadata(
            "ffi_meta library count exceeds 4096",
        ));
    }
    if import_count > MAX_FFI_IMPORTS {
        return Err(RulFormatError::InvalidFfiMetadata(
            "ffi_meta import count exceeds 4096",
        ));
    }
    Ok(Some(RlffHeaderInfo {
        version,
        lib_count,
        import_count,
    }))
}

/// Decodes and validates one SONAME library entry in Section 5c (`RLFF` v1 / v2) without heap allocation.
pub(crate) fn decode_rlff_lib_entry(
    bytes: &[u8],
    offset: usize,
) -> Result<(&[u8], usize), RulFormatError> {
    let len_end = offset
        .checked_add(2)
        .ok_or(RulFormatError::InvalidFfiMetadata(
            "ffi_meta offset overflow",
        ))?;
    let len_bytes: &[u8; 2] = bytes
        .get(offset..len_end)
        .and_then(|s| s.try_into().ok())
        .ok_or(RulFormatError::InvalidFfiMetadata(
            "truncated ffi_meta library length",
        ))?;
    let name_len = usize::from(u16::from_le_bytes(*len_bytes));
    if name_len == 0 || name_len > MAX_FFI_LIB_NAME_LEN {
        return Err(RulFormatError::InvalidFfiMetadata(
            "ffi_meta library name length must be in 1..=128",
        ));
    }
    let name_end = len_end
        .checked_add(name_len)
        .ok_or(RulFormatError::InvalidFfiMetadata(
            "ffi_meta library name offset overflow",
        ))?;
    let name_bytes = bytes
        .get(len_end..name_end)
        .ok_or(RulFormatError::InvalidFfiMetadata(
            "truncated ffi_meta library name",
        ))?;
    if !is_valid_ffi_lib_bytes(name_bytes) {
        return Err(RulFormatError::InvalidFfiMetadata(
            "invalid FFI library SONAME",
        ));
    }
    Ok((name_bytes, name_end))
}

/// Decodes and validates a single Section 5c (`RLFF` v1 / v2) import record without heap allocation.
pub(crate) fn decode_rlff_import_record(
    bytes: &[u8],
    offset: usize,
    version: u8,
    lib_count: usize,
) -> Result<RlffRecordView<'_>, RulFormatError> {
    let (lib_idx, arity, ret_raw, raw_params, import_flags, sym_len, sym_start) =
        if version == FFI_META_VERSION {
            let fixed_end = offset
                .checked_add(12)
                .ok_or(RulFormatError::InvalidFfiMetadata(
                    "ffi_meta import offset overflow",
                ))?;
            let fixed: &[u8; 12] = bytes
                .get(offset..fixed_end)
                .and_then(|s| s.try_into().ok())
                .ok_or(RulFormatError::InvalidFfiMetadata(
                    "truncated ffi_meta import entry header",
                ))?;
            (
                u16::from_le_bytes([fixed[0], fixed[1]]),
                fixed[2],
                fixed[3],
                [fixed[4], fixed[5], fixed[6], fixed[7], fixed[8], fixed[9]],
                0u16,
                usize::from(u16::from_le_bytes([fixed[10], fixed[11]])),
                fixed_end,
            )
        } else if version == FFI_META_VERSION_V2 {
            let fixed_end = offset
                .checked_add(14)
                .ok_or(RulFormatError::InvalidFfiMetadata(
                    "ffi_meta import offset overflow",
                ))?;
            let fixed: &[u8; 14] = bytes
                .get(offset..fixed_end)
                .and_then(|s| s.try_into().ok())
                .ok_or(RulFormatError::InvalidFfiMetadata(
                    "truncated ffi_meta v2 import entry header",
                ))?;
            let flags = u16::from_le_bytes([fixed[10], fixed[11]]);
            if (flags & !FFI_IMPORT_WORKER_SAFE) != 0 {
                return Err(RulFormatError::InvalidFfiMetadata(
                    "unknown reserved import_flags bits in RLFF v2 import",
                ));
            }
            (
                u16::from_le_bytes([fixed[0], fixed[1]]),
                fixed[2],
                fixed[3],
                [fixed[4], fixed[5], fixed[6], fixed[7], fixed[8], fixed[9]],
                flags,
                usize::from(u16::from_le_bytes([fixed[12], fixed[13]])),
                fixed_end,
            )
        } else {
            return Err(RulFormatError::InvalidFfiMetadata(
                "unsupported ffi_meta version (expected 1 or 2)",
            ));
        };

    if usize::from(lib_idx) >= lib_count {
        return Err(RulFormatError::InvalidFfiMetadata(
            "ffi_meta import lib_idx out of bounds",
        ));
    }
    if usize::from(arity) > MAX_FFI_ARITY {
        return Err(RulFormatError::InvalidFfiMetadata(
            "ffi_meta import arity exceeds 6",
        ));
    }
    let ret = FfiRetKind::from_u8(ret_raw)?;
    let mut params = [FfiParamKind::I64; MAX_FFI_ARITY];
    for (idx, (&raw_p, dst)) in raw_params.iter().zip(params.iter_mut()).enumerate() {
        if idx < usize::from(arity) {
            *dst = FfiParamKind::from_u8(raw_p)?;
        } else if raw_p != 0 {
            return Err(RulFormatError::InvalidFfiMetadata(
                "non-zero unused parameter slot in ffi_meta import",
            ));
        }
    }
    if sym_len == 0 || sym_len > MAX_FFI_SYM_NAME_LEN {
        return Err(RulFormatError::InvalidFfiMetadata(
            "ffi_meta symbol name length must be in 1..=128",
        ));
    }
    let sym_end = sym_start
        .checked_add(sym_len)
        .ok_or(RulFormatError::InvalidFfiMetadata(
            "ffi_meta symbol name offset overflow",
        ))?;
    let sym_bytes = bytes
        .get(sym_start..sym_end)
        .ok_or(RulFormatError::InvalidFfiMetadata(
            "truncated ffi_meta symbol name",
        ))?;
    if !is_valid_ffi_sym_bytes(sym_bytes) {
        return Err(RulFormatError::InvalidFfiMetadata(
            "invalid FFI C symbol identifier",
        ));
    }

    Ok(RlffRecordView {
        lib_idx,
        arity,
        ret,
        params,
        import_flags,
        sym_bytes,
        next_offset: sym_end,
    })
}

/// Encodes a canonical 1-library, 1-import `RLFF` payload into a caller-provided stack buffer
/// without heap allocation, selecting minimal version `RLFF` v1 (`import_flags == 0`) or
/// `RLFF` v2 (`import_flags != 0`).
#[cfg(any(test, kani))]
pub(crate) fn encode_rlff_single_record_stack(
    lib_bytes: &[u8],
    rec: &RlffRecordView<'_>,
    out: &mut [u8],
) -> Option<usize> {
    if !is_valid_ffi_lib_bytes(lib_bytes)
        || !is_valid_ffi_sym_bytes(rec.sym_bytes)
        || rec.lib_idx != 0
        || usize::from(rec.arity) > MAX_FFI_ARITY
        || (rec.import_flags & !FFI_IMPORT_WORKER_SAFE) != 0
    {
        return None;
    }
    let use_v2 = rec.import_flags != 0;
    let fixed_rec_bytes: usize = if use_v2 { 14 } else { 12 };
    let lib_len_u16 = u16::try_from(lib_bytes.len()).ok()?;
    let sym_len_u16 = u16::try_from(rec.sym_bytes.len()).ok()?;
    let lib_start: usize = 14;
    let rec_start = lib_start.checked_add(lib_bytes.len())?;
    let sym_start = rec_start.checked_add(fixed_rec_bytes)?;
    let total = sym_start.checked_add(rec.sym_bytes.len())?;
    if out.len() < total {
        return None;
    }

    let hdr = out.get_mut(0..14)?;
    hdr.copy_from_slice(&[
        b'R',
        b'L',
        b'F',
        b'F',
        if use_v2 {
            FFI_META_VERSION_V2
        } else {
            FFI_META_VERSION
        },
        0,
        1,
        0,
        1,
        0,
        0,
        0,
        lib_len_u16.to_le_bytes()[0],
        lib_len_u16.to_le_bytes()[1],
    ]);
    out.get_mut(lib_start..rec_start)?
        .copy_from_slice(lib_bytes);

    let li = rec.lib_idx.to_le_bytes();
    let sl = sym_len_u16.to_le_bytes();
    let rec_hdr = out.get_mut(rec_start..sym_start)?;
    if use_v2 {
        let fl = rec.import_flags.to_le_bytes();
        rec_hdr.copy_from_slice(&[
            li[0],
            li[1],
            rec.arity,
            rec.ret as u8,
            rec.params[0] as u8,
            rec.params[1] as u8,
            rec.params[2] as u8,
            rec.params[3] as u8,
            rec.params[4] as u8,
            rec.params[5] as u8,
            fl[0],
            fl[1],
            sl[0],
            sl[1],
        ]);
    } else {
        rec_hdr.copy_from_slice(&[
            li[0],
            li[1],
            rec.arity,
            rec.ret as u8,
            rec.params[0] as u8,
            rec.params[1] as u8,
            rec.params[2] as u8,
            rec.params[3] as u8,
            rec.params[4] as u8,
            rec.params[5] as u8,
            sl[0],
            sl[1],
        ]);
    }
    out.get_mut(sym_start..total)?
        .copy_from_slice(rec.sym_bytes);
    Some(total)
}

/// Single foreign-function import entry in Section 5c (`RLFF` v1 / v2).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FfiImport {
    /// Index into [`FfiMetadata::libs`].
    pub lib_idx: u16,
    /// Foreign C ABI symbol identifier.
    pub sym: String,
    /// Number of parameters (`0..=6`).
    pub arity: u8,
    /// Parameter kinds (`0..arity` active; trailing `arity..6` canonically [`FfiParamKind::I64`]).
    pub params: [FfiParamKind; MAX_FFI_ARITY],
    /// Return kind (`Void`, `I64`, or `F64`).
    pub ret: FfiRetKind,
    /// Import flags (`0` = main-thread only; [`FFI_IMPORT_WORKER_SAFE`] = `0x0001`; bits `1..16` reserved `0`).
    pub import_flags: u16,
}

impl FfiImport {
    /// Returns `true` iff this foreign function is audited as safe to invoke from `TaskSpawn` worker threads.
    #[must_use]
    pub const fn is_worker_safe(&self) -> bool {
        (self.import_flags & FFI_IMPORT_WORKER_SAFE) != 0
    }
}

/// Decoded Section 5c (`ffi_meta`, `RLFF` v1 / v2) foreign-function import table.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FfiMetadata {
    /// Deduplicated table of shared-library SONAMEs.
    pub libs: Vec<String>,
    /// Dense `0..N` table of foreign-function import signatures.
    pub imports: Vec<FfiImport>,
}

impl FfiMetadata {
    /// Encodes the foreign-function import table into canonical minimal-version Section 5c bytes
    /// (`RLFF` v1 when all `import_flags == 0`, `RLFF` v2 when any `import_flags != 0`).
    ///
    /// An empty table (`libs.is_empty() && imports.is_empty()`) encodes to `Vec::new()` to preserve
    /// byte-for-byte `v0.8.0` `.rl` image and `graph_hash` compatibility.
    ///
    /// # Errors
    /// Returns [`RulFormatError::InvalidFfiMetadata`] if counts, SONAMEs, C symbol identifiers,
    /// arities, trailing parameter slots, unknown `import_flags` bits, duplicate `(lib, sym)` pairs,
    /// or total byte size are invalid.
    pub fn to_bytes(&self) -> Result<Vec<u8>, RulFormatError> {
        if self.libs.is_empty() && self.imports.is_empty() {
            return Ok(Vec::new());
        }
        if self.libs.is_empty() || self.imports.is_empty() {
            return Err(RulFormatError::InvalidFfiMetadata(
                "non-empty ffi_meta must declare at least one library and one import",
            ));
        }
        if self.libs.len() > MAX_FFI_LIBS {
            return Err(RulFormatError::InvalidFfiMetadata(
                "ffi_meta library count exceeds 4096",
            ));
        }
        if self.imports.len() > MAX_FFI_IMPORTS {
            return Err(RulFormatError::InvalidFfiMetadata(
                "ffi_meta import count exceeds 4096",
            ));
        }

        let mut use_v2 = false;
        for imp in &self.imports {
            if (imp.import_flags & !FFI_IMPORT_WORKER_SAFE) != 0 {
                return Err(RulFormatError::InvalidFfiMetadata(
                    "unknown reserved import_flags bits in ffi_meta import",
                ));
            }
            if imp.import_flags != 0 {
                use_v2 = true;
            }
        }
        let fixed_rec_bytes: usize = if use_v2 { 14 } else { 12 };

        let mut total_bytes: usize = 12;
        let mut seen_libs = std::collections::BTreeSet::new();
        for lib in &self.libs {
            if !is_valid_ffi_lib_name(lib) {
                return Err(RulFormatError::InvalidFfiMetadata(
                    "invalid FFI library SONAME",
                ));
            }
            if !seen_libs.insert(lib.as_str()) {
                return Err(RulFormatError::InvalidFfiMetadata(
                    "duplicate library SONAME in ffi_meta",
                ));
            }
            total_bytes = total_bytes
                .checked_add(2)
                .and_then(|v| v.checked_add(lib.len()))
                .ok_or(RulFormatError::InvalidFfiMetadata(
                    "ffi_meta byte length overflow",
                ))?;
        }

        let mut seen_imports = std::collections::BTreeSet::new();
        for imp in &self.imports {
            if usize::from(imp.lib_idx) >= self.libs.len() {
                return Err(RulFormatError::InvalidFfiMetadata(
                    "ffi_meta import lib_idx out of bounds",
                ));
            }
            if usize::from(imp.arity) > MAX_FFI_ARITY {
                return Err(RulFormatError::InvalidFfiMetadata(
                    "ffi_meta import arity exceeds 6",
                ));
            }
            for &unused in imp.params.get(usize::from(imp.arity)..).unwrap_or(&[]) {
                if unused != FfiParamKind::I64 {
                    return Err(RulFormatError::InvalidFfiMetadata(
                        "non-zero unused parameter slot in ffi_meta import",
                    ));
                }
            }
            if !is_valid_ffi_sym_name(&imp.sym) {
                return Err(RulFormatError::InvalidFfiMetadata(
                    "invalid FFI C symbol identifier",
                ));
            }
            if !seen_imports.insert((imp.lib_idx, imp.sym.as_str())) {
                return Err(RulFormatError::InvalidFfiMetadata(
                    "duplicate (lib, sym) entry in ffi_meta",
                ));
            }
            total_bytes = total_bytes
                .checked_add(fixed_rec_bytes)
                .and_then(|v| v.checked_add(imp.sym.len()))
                .ok_or(RulFormatError::InvalidFfiMetadata(
                    "ffi_meta byte length overflow",
                ))?;
        }

        if total_bytes > (MAX_FFI_META_BYTES as usize) {
            return Err(RulFormatError::InvalidFfiMetadata(
                "ffi_meta exceeds MAX_FFI_META_BYTES (2 MiB)",
            ));
        }

        let lib_count = u16::try_from(self.libs.len()).map_err(|_e| {
            RulFormatError::InvalidFfiMetadata("ffi_meta library count exceeds u16::MAX")
        })?;
        let import_count = u16::try_from(self.imports.len()).map_err(|_e| {
            RulFormatError::InvalidFfiMetadata("ffi_meta import count exceeds u16::MAX")
        })?;

        let mut out = Vec::with_capacity(total_bytes);
        out.extend_from_slice(&FFI_META_MAGIC);
        out.push(if use_v2 {
            FFI_META_VERSION_V2
        } else {
            FFI_META_VERSION
        });
        out.push(0);
        out.extend_from_slice(&lib_count.to_le_bytes());
        out.extend_from_slice(&import_count.to_le_bytes());
        out.extend_from_slice(&[0u8; 2]);

        for lib in &self.libs {
            let len_u16 = u16::try_from(lib.len()).map_err(|_e| {
                RulFormatError::InvalidFfiMetadata("ffi_meta library name exceeds 128 bytes")
            })?;
            out.extend_from_slice(&len_u16.to_le_bytes());
            out.extend_from_slice(lib.as_bytes());
        }

        for imp in &self.imports {
            let sym_len = u16::try_from(imp.sym.len()).map_err(|_e| {
                RulFormatError::InvalidFfiMetadata("ffi_meta symbol name exceeds 128 bytes")
            })?;
            out.extend_from_slice(&imp.lib_idx.to_le_bytes());
            out.push(imp.arity);
            out.push(imp.ret as u8);
            for p in imp.params {
                out.push(p as u8);
            }
            if use_v2 {
                out.extend_from_slice(&imp.import_flags.to_le_bytes());
            }
            out.extend_from_slice(&sym_len.to_le_bytes());
            out.extend_from_slice(imp.sym.as_bytes());
        }

        Ok(out)
    }

    /// Decodes and validates canonical Section 5c (`ffi_meta`) bytes (`RLFF` v1 or v2).
    ///
    /// An empty byte slice decodes to an empty [`FfiMetadata`]. Enforces canonical minimal-version
    /// encoding: `RLFF` v2 payloads whose imports all have `import_flags == 0` are rejected.
    ///
    /// # Errors
    /// Returns [`RulFormatError::InvalidFfiMetadata`] if header fields, reserved bytes, bounds,
    /// SONAMEs, C symbol identifiers, parameter kinds, return kind, `import_flags`, duplicates,
    /// non-minimal `RLFF` v2 encoding, or trailing bytes are invalid.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, RulFormatError> {
        let Some(hdr) = decode_rlff_header(bytes)? else {
            return Ok(Self::default());
        };

        let mut offset: usize = 12;
        let mut libs = Vec::with_capacity(hdr.lib_count);
        let mut seen_libs = std::collections::BTreeSet::new();
        for _ in 0..hdr.lib_count {
            let (name_bytes, next_off) = decode_rlff_lib_entry(bytes, offset)?;
            offset = next_off;
            if !seen_libs.insert(name_bytes) {
                return Err(RulFormatError::InvalidFfiMetadata(
                    "duplicate library SONAME in ffi_meta",
                ));
            }
            let mut lib_str = String::with_capacity(name_bytes.len());
            for &b in name_bytes {
                lib_str.push(char::from(b));
            }
            libs.push(lib_str);
        }

        let mut imports = Vec::with_capacity(hdr.import_count);
        let mut seen_imports = std::collections::BTreeSet::new();
        let mut any_non_zero_flags = false;
        for _ in 0..hdr.import_count {
            let rec = decode_rlff_import_record(bytes, offset, hdr.version, hdr.lib_count)?;
            offset = rec.next_offset;
            if !seen_imports.insert((rec.lib_idx, rec.sym_bytes)) {
                return Err(RulFormatError::InvalidFfiMetadata(
                    "duplicate (lib, sym) entry in ffi_meta",
                ));
            }
            if rec.import_flags != 0 {
                any_non_zero_flags = true;
            }
            let mut sym_str = String::with_capacity(rec.sym_bytes.len());
            for &b in rec.sym_bytes {
                sym_str.push(char::from(b));
            }
            imports.push(FfiImport {
                lib_idx: rec.lib_idx,
                sym: sym_str,
                arity: rec.arity,
                params: rec.params,
                ret: rec.ret,
                import_flags: rec.import_flags,
            });
        }

        if offset != bytes.len() {
            return Err(RulFormatError::InvalidFfiMetadata(
                "trailing bytes after ffi_meta entries",
            ));
        }

        if hdr.version == FFI_META_VERSION_V2 && !any_non_zero_flags {
            return Err(RulFormatError::InvalidFfiMetadata(
                "non-canonical RLFF v2 payload with all-zero import_flags (must use RLFF v1)",
            ));
        }

        Ok(Self { libs, imports })
    }
}

/// Validates a canonical Section 5d (`export_meta`) C-ABI exported symbol identifier
/// (`[A-Za-z_][A-Za-z0-9_]*`, `1..=128` ASCII bytes) directly on raw bytes without
/// invoking UTF-8 validation.
#[must_use]
pub fn is_valid_c_export_sym_bytes(bytes: &[u8]) -> bool {
    if bytes.is_empty() || bytes.len() > MAX_C_EXPORT_SYM_LEN {
        return false;
    }
    let Some(&first) = bytes.first() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return false;
    }
    bytes
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || b == b'_')
}

/// Validates a canonical Section 5d (`export_meta`) C-ABI exported symbol identifier
/// (`[A-Za-z_][A-Za-z0-9_]*`, `1..=128` bytes).
#[must_use]
pub fn is_valid_c_export_sym_name(name: &str) -> bool {
    is_valid_c_export_sym_bytes(name.as_bytes())
}

/// C-ABI parameter kind declared in Section 5d (`RLFX` v1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ExportParamKind {
    /// 64-bit signed integer (`int64_t`).
    I64 = 0,
    /// 64-bit IEEE-754 floating-point value (`double`).
    F64 = 1,
    /// Read-only caller buffer (`const rul_slice_t *`) bound as `Leased` to `bound_slots[i]`.
    CallerBufRo = 2,
    /// Mutable caller buffer (`rul_slice_mut_t *`) bound as pinned-capacity `Owned` to `bound_slots[i]`.
    CallerBufMut = 3,
}

impl ExportParamKind {
    /// Decodes a raw byte into an [`ExportParamKind`].
    ///
    /// # Errors
    /// Returns [`RulFormatError::InvalidExportMetadata`] if the discriminant is invalid.
    pub const fn from_u8(raw: u8) -> Result<Self, RulFormatError> {
        match raw {
            0 => Ok(Self::I64),
            1 => Ok(Self::F64),
            2 => Ok(Self::CallerBufRo),
            3 => Ok(Self::CallerBufMut),
            _ => Err(RulFormatError::InvalidExportMetadata(
                "invalid C export parameter kind discriminant",
            )),
        }
    }

    /// Returns `true` if this parameter binds a caller-provided memory buffer (`CallerBufRo` or `CallerBufMut`).
    #[must_use]
    pub const fn is_buffer(self) -> bool {
        matches!(self, Self::CallerBufRo | Self::CallerBufMut)
    }
}

/// C-ABI return kind declared in Section 5d (`RLFX` v1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ExportRetKind {
    /// Void return (`rul_abi_result_t.bits == 0`).
    Void = 0,
    /// 64-bit signed integer return (`rul_abi_result_t.bits` holds `i64` bit pattern).
    I64 = 1,
    /// 64-bit IEEE-754 floating-point return (`rul_abi_result_t.bits` holds `f64::to_bits()`).
    F64 = 2,
}

impl ExportRetKind {
    /// Decodes a raw byte into an [`ExportRetKind`].
    ///
    /// # Errors
    /// Returns [`RulFormatError::InvalidExportMetadata`] if the discriminant is invalid.
    pub const fn from_u8(raw: u8) -> Result<Self, RulFormatError> {
        match raw {
            0 => Ok(Self::Void),
            1 => Ok(Self::I64),
            2 => Ok(Self::F64),
            _ => Err(RulFormatError::InvalidExportMetadata(
                "invalid C export return kind discriminant",
            )),
        }
    }
}

/// Zero-allocation view of a validated Section 5d (`RLFX` v1) wire export record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DecodedRlfxRecord<'a> {
    pub(crate) func_id: u16,
    pub(crate) c_arity: u8,
    pub(crate) ret: ExportRetKind,
    pub(crate) params: [ExportParamKind; MAX_C_EXPORT_ARITY],
    pub(crate) bound_slots: [u8; MAX_C_EXPORT_ARITY],
    pub(crate) sym_bytes: &'a [u8],
    pub(crate) next_offset: usize,
}

/// Decodes and validates the 12-byte Section 5d (`RLFX` v1) wire header with zero heap
/// allocations.
///
/// Returns `Ok(0)` for an empty byte slice and `Ok(export_count)` (`1..=4096`) when header
/// magic, version, reserved bytes, and minimum record byte budget (`12 + export_count * 19`)
/// are valid.
///
/// # Errors
/// Returns [`RulFormatError::InvalidExportMetadata`] if the buffer exceeds
/// [`MAX_EXPORT_META_BYTES`], is truncated, has bad magic/version/reserved bytes, declares
/// zero exports in a non-empty buffer, or declares more exports than fit in `bytes`.
pub(crate) fn decode_rlfx_header(bytes: &[u8]) -> Result<usize, RulFormatError> {
    if bytes.is_empty() {
        return Ok(0);
    }
    if bytes.len() > (MAX_EXPORT_META_BYTES as usize) {
        return Err(RulFormatError::InvalidExportMetadata(
            "export_meta exceeds MAX_EXPORT_META_BYTES (2 MiB)",
        ));
    }
    let header: &[u8; 12] = bytes.get(0..12).and_then(|s| s.try_into().ok()).ok_or(
        RulFormatError::InvalidExportMetadata("truncated export_meta header"),
    )?;
    if [header[0], header[1], header[2], header[3]] != EXPORT_META_MAGIC {
        return Err(RulFormatError::InvalidExportMetadata(
            "invalid export_meta magic (expected RLFX)",
        ));
    }
    if header[4] != EXPORT_META_VERSION {
        return Err(RulFormatError::InvalidExportMetadata(
            "unsupported export_meta version (expected 1)",
        ));
    }
    if header[5] != 0 || [header[8], header[9], header[10], header[11]] != [0u8; 4] {
        return Err(RulFormatError::InvalidExportMetadata(
            "non-zero reserved bytes in export_meta header",
        ));
    }
    let export_count = usize::from(u16::from_le_bytes([header[6], header[7]]));
    if export_count == 0 {
        return Err(RulFormatError::InvalidExportMetadata(
            "non-empty export_meta must declare at least one export",
        ));
    }
    if export_count > MAX_C_EXPORTS {
        return Err(RulFormatError::InvalidExportMetadata(
            "export_meta export count exceeds 4096",
        ));
    }
    // Each export record occupies at least 19 bytes (`18` fixed header + `>= 1` sym byte).
    // Reject impossible counts up front before any caller allocates.
    let min_required_bytes = 12usize.saturating_add(export_count.saturating_mul(19));
    if bytes.len() < min_required_bytes {
        return Err(RulFormatError::InvalidExportMetadata(
            "truncated export_meta record header",
        ));
    }
    Ok(export_count)
}

/// Decodes and validates a single Section 5d (`RLFX` v1) wire export record at `offset` with
/// zero heap allocations.
///
/// Validates the 18-byte fixed record, `c_arity <= 6`, [`ExportRetKind`], all 6 `params` and
/// `bound_slots` with a 64-bit `used_slots` bitmask, `1 <= sym_len <= 128`, and raw ASCII
/// symbol identifier syntax via [`is_valid_c_export_sym_bytes`].
///
/// # Errors
/// Returns [`RulFormatError::InvalidExportMetadata`] if any field, bound, or identifier is
/// malformed.
pub(crate) fn decode_rlfx_record(
    bytes: &[u8],
    offset: usize,
) -> Result<DecodedRlfxRecord<'_>, RulFormatError> {
    let fixed_end = offset
        .checked_add(18)
        .ok_or(RulFormatError::InvalidExportMetadata(
            "export_meta record offset overflow",
        ))?;
    let fixed: &[u8; 18] = bytes
        .get(offset..fixed_end)
        .and_then(|s| s.try_into().ok())
        .ok_or(RulFormatError::InvalidExportMetadata(
            "truncated export_meta record header",
        ))?;

    let func_id = u16::from_le_bytes([fixed[0], fixed[1]]);
    let c_arity = fixed[2];
    if usize::from(c_arity) > MAX_C_EXPORT_ARITY {
        return Err(RulFormatError::InvalidExportMetadata(
            "export_meta c_arity exceeds 6",
        ));
    }
    let ret = ExportRetKind::from_u8(fixed[3])?;

    let mut params = [ExportParamKind::I64; MAX_C_EXPORT_ARITY];
    let mut bound_slots = [0u8; MAX_C_EXPORT_ARITY];
    let mut used_slots: u64 = 0;
    for (idx, (dst_p, dst_slot)) in params.iter_mut().zip(bound_slots.iter_mut()).enumerate() {
        let raw_p = fixed.get(4 + idx).copied().unwrap_or(0);
        let raw_slot = fixed.get(10 + idx).copied().unwrap_or(0);
        if idx < usize::from(c_arity) {
            let kind = ExportParamKind::from_u8(raw_p)?;
            if kind.is_buffer() {
                if usize::from(raw_slot) >= MAX_REGION_SLOTS {
                    return Err(RulFormatError::InvalidExportMetadata(
                        "export_meta buffer slot out of bounds (must be < 64)",
                    ));
                }
                let bit = 1u64 << raw_slot;
                if (used_slots & bit) != 0 {
                    return Err(RulFormatError::InvalidExportMetadata(
                        "duplicate buffer region slot in export_meta entry",
                    ));
                }
                used_slots |= bit;
            } else if raw_slot != 0 {
                return Err(RulFormatError::InvalidExportMetadata(
                    "non-zero bound_slot for scalar parameter in export_meta",
                ));
            }
            *dst_p = kind;
            *dst_slot = raw_slot;
        } else if raw_p != 0 || raw_slot != 0 {
            return Err(RulFormatError::InvalidExportMetadata(
                "non-zero unused parameter or bound_slot in export_meta entry",
            ));
        }
    }

    let sym_len = usize::from(u16::from_le_bytes([fixed[16], fixed[17]]));
    if sym_len == 0 || sym_len > MAX_C_EXPORT_SYM_LEN {
        return Err(RulFormatError::InvalidExportMetadata(
            "export_meta symbol name length must be in 1..=128",
        ));
    }
    let sym_end = fixed_end
        .checked_add(sym_len)
        .ok_or(RulFormatError::InvalidExportMetadata(
            "export_meta symbol name offset overflow",
        ))?;
    let sym_bytes = bytes
        .get(fixed_end..sym_end)
        .ok_or(RulFormatError::InvalidExportMetadata(
            "truncated export_meta symbol name",
        ))?;
    if !is_valid_c_export_sym_bytes(sym_bytes) {
        return Err(RulFormatError::InvalidExportMetadata(
            "invalid C export symbol identifier",
        ));
    }

    Ok(DecodedRlfxRecord {
        func_id,
        c_arity,
        ret,
        params,
        bound_slots,
        sym_bytes,
        next_offset: sym_end,
    })
}

/// Encodes a canonical 1-export Section 5d (`RLFX` v1) payload onto a stack buffer
/// (`12 + 18 + 128 = 158` bytes) with zero heap allocations.
#[cfg(any(test, kani))]
#[must_use]
pub(crate) fn encode_rlfx_single_record_stack(
    rec: &DecodedRlfxRecord<'_>,
    out: &mut [u8; 158],
) -> Option<usize> {
    let sym_len = rec.sym_bytes.len();
    if sym_len == 0
        || sym_len > MAX_C_EXPORT_SYM_LEN
        || usize::from(rec.c_arity) > MAX_C_EXPORT_ARITY
    {
        return None;
    }
    let sym_len_u16 = u16::try_from(sym_len).ok()?;
    let total = 30usize.checked_add(sym_len)?;
    if total > out.len() {
        return None;
    }

    out[0] = EXPORT_META_MAGIC[0];
    out[1] = EXPORT_META_MAGIC[1];
    out[2] = EXPORT_META_MAGIC[2];
    out[3] = EXPORT_META_MAGIC[3];
    out[4] = EXPORT_META_VERSION;
    out[5] = 0; // flags = 0
    out[6] = 1; // export_count = 1 (LE low byte)
    out[7] = 0; // export_count = 1 (LE high byte)
    out[8] = 0;
    out[9] = 0;
    out[10] = 0;
    out[11] = 0;

    let fid = rec.func_id.to_le_bytes();
    out[12] = fid[0];
    out[13] = fid[1];
    out[14] = rec.c_arity;
    out[15] = rec.ret as u8;
    out[16] = rec.params[0] as u8;
    out[17] = rec.params[1] as u8;
    out[18] = rec.params[2] as u8;
    out[19] = rec.params[3] as u8;
    out[20] = rec.params[4] as u8;
    out[21] = rec.params[5] as u8;
    out[22] = rec.bound_slots[0];
    out[23] = rec.bound_slots[1];
    out[24] = rec.bound_slots[2];
    out[25] = rec.bound_slots[3];
    out[26] = rec.bound_slots[4];
    out[27] = rec.bound_slots[5];
    let sl = sym_len_u16.to_le_bytes();
    out[28] = sl[0];
    out[29] = sl[1];

    let dst = out.get_mut(30..total)?;
    dst.copy_from_slice(rec.sym_bytes);
    Some(total)
}

/// Single C-ABI exported function descriptor in Section 5d (`RLFX` v1).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ExportSymbol {
    /// Locally defined target Rul function identifier (`0..func_count`).
    pub func_id: u16,
    /// Exported C symbol name (`[A-Za-z_][A-Za-z0-9_]*`, `1..=128` bytes).
    pub sym: String,
    /// Number of C-ABI parameters (`0..=6`).
    pub c_arity: u8,
    /// C-ABI return kind (`Void`, `I64`, or `F64`).
    pub ret: ExportRetKind,
    /// Parameter kinds (`0..c_arity` active; trailing `c_arity..6` canonically [`ExportParamKind::I64`]).
    pub params: [ExportParamKind; MAX_C_EXPORT_ARITY],
    /// Target region slot (`0..64`) for `CallerBufRo`/`CallerBufMut` parameters; `0` for scalars and unused slots.
    pub bound_slots: [u8; MAX_C_EXPORT_ARITY],
}

/// Decoded Section 5d (`export_meta`, `RLFX` v1) C-ABI shared-library export table.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExportMetadata {
    /// Dense `0..N` table of C-ABI exported symbols.
    pub exports: Vec<ExportSymbol>,
}

impl ExportMetadata {
    /// Encodes the C-ABI export table into canonical Section 5d bytes (`RLFX` v1).
    ///
    /// An empty table (`exports.is_empty()`) encodes to `Vec::new()` to preserve
    /// 100% byte-for-byte `.rl` `v1.0` (`minor = 0`) compatibility.
    ///
    /// # Errors
    /// Returns [`RulFormatError::InvalidExportMetadata`] if counts, C identifiers, arities,
    /// unused slots, duplicate buffer slots, duplicate symbol names, or total byte size are invalid.
    pub fn to_bytes(&self) -> Result<Vec<u8>, RulFormatError> {
        if self.exports.is_empty() {
            return Ok(Vec::new());
        }
        if self.exports.len() > MAX_C_EXPORTS {
            return Err(RulFormatError::InvalidExportMetadata(
                "export_meta export count exceeds 4096",
            ));
        }

        let mut total_bytes: usize = 12;
        let mut seen_syms = if self.exports.len() > 8 {
            Some(std::collections::BTreeSet::new())
        } else {
            None
        };
        for (exp_idx, exp) in self.exports.iter().enumerate() {
            let arity = usize::from(exp.c_arity);
            if arity > MAX_C_EXPORT_ARITY {
                return Err(RulFormatError::InvalidExportMetadata(
                    "export_meta c_arity exceeds 6",
                ));
            }
            let mut used_slots: u64 = 0;
            for (idx, (&p, &slot)) in exp.params.iter().zip(exp.bound_slots.iter()).enumerate() {
                if idx < arity {
                    if p.is_buffer() {
                        if usize::from(slot) >= MAX_REGION_SLOTS {
                            return Err(RulFormatError::InvalidExportMetadata(
                                "export_meta buffer slot out of bounds (must be < 64)",
                            ));
                        }
                        let bit = 1u64 << slot;
                        if (used_slots & bit) != 0 {
                            return Err(RulFormatError::InvalidExportMetadata(
                                "duplicate buffer region slot in export_meta entry",
                            ));
                        }
                        used_slots |= bit;
                    } else if slot != 0 {
                        return Err(RulFormatError::InvalidExportMetadata(
                            "non-zero bound_slot for scalar parameter in export_meta",
                        ));
                    }
                } else if p != ExportParamKind::I64 || slot != 0 {
                    return Err(RulFormatError::InvalidExportMetadata(
                        "non-zero unused parameter or bound_slot in export_meta entry",
                    ));
                }
            }
            if !is_valid_c_export_sym_name(&exp.sym) {
                return Err(RulFormatError::InvalidExportMetadata(
                    "invalid C export symbol identifier",
                ));
            }
            if let Some(ref mut set) = seen_syms {
                if !set.insert(exp.sym.as_str()) {
                    return Err(RulFormatError::InvalidExportMetadata(
                        "duplicate C export symbol name in export_meta",
                    ));
                }
            } else if self
                .exports
                .get(0..exp_idx)
                .is_some_and(|prev| prev.iter().any(|p| p.sym == exp.sym))
            {
                return Err(RulFormatError::InvalidExportMetadata(
                    "duplicate C export symbol name in export_meta",
                ));
            }
            total_bytes = total_bytes
                .checked_add(18)
                .and_then(|v| v.checked_add(exp.sym.len()))
                .ok_or(RulFormatError::InvalidExportMetadata(
                    "export_meta byte length overflow",
                ))?;
        }

        if total_bytes > (MAX_EXPORT_META_BYTES as usize) {
            return Err(RulFormatError::InvalidExportMetadata(
                "export_meta exceeds MAX_EXPORT_META_BYTES (2 MiB)",
            ));
        }

        let export_count = u16::try_from(self.exports.len()).map_err(|_e| {
            RulFormatError::InvalidExportMetadata("export_meta export count exceeds u16::MAX")
        })?;

        let mut out = Vec::with_capacity(total_bytes);
        out.extend_from_slice(&EXPORT_META_MAGIC);
        out.push(EXPORT_META_VERSION);
        out.push(0); // flags = 0
        out.extend_from_slice(&export_count.to_le_bytes());
        out.extend_from_slice(&[0u8; 4]); // reserved = [0; 4]

        for exp in &self.exports {
            let sym_len = u16::try_from(exp.sym.len()).map_err(|_e| {
                RulFormatError::InvalidExportMetadata("export_meta symbol name exceeds 128 bytes")
            })?;
            out.extend_from_slice(&exp.func_id.to_le_bytes());
            out.push(exp.c_arity);
            out.push(exp.ret as u8);
            for p in exp.params {
                out.push(p as u8);
            }
            out.extend_from_slice(&exp.bound_slots);
            out.extend_from_slice(&sym_len.to_le_bytes());
            out.extend_from_slice(exp.sym.as_bytes());
        }

        Ok(out)
    }

    /// Decodes and validates canonical Section 5d (`export_meta`) bytes (`RLFX` v1).
    ///
    /// An empty byte slice decodes to an empty [`ExportMetadata`].
    ///
    /// # Errors
    /// Returns [`RulFormatError::InvalidExportMetadata`] if header fields, reserved bytes, bounds,
    /// parameter/return kinds, bound slots, C symbol identifiers, duplicates, or trailing bytes are invalid.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, RulFormatError> {
        let export_count = decode_rlfx_header(bytes)?;
        if export_count == 0 {
            return Ok(Self::default());
        }

        let mut offset: usize = 12;
        let mut exports: Vec<ExportSymbol> = Vec::with_capacity(export_count);
        let mut seen_syms: Option<std::collections::BTreeSet<&[u8]>> = if export_count > 8 {
            Some(std::collections::BTreeSet::new())
        } else {
            None
        };
        for _ in 0..export_count {
            let rec = decode_rlfx_record(bytes, offset)?;
            offset = rec.next_offset;

            if let Some(ref mut set) = seen_syms {
                if !set.insert(rec.sym_bytes) {
                    return Err(RulFormatError::InvalidExportMetadata(
                        "duplicate C export symbol name in export_meta",
                    ));
                }
            } else if exports
                .iter()
                .any(|prev| prev.sym.as_bytes() == rec.sym_bytes)
            {
                return Err(RulFormatError::InvalidExportMetadata(
                    "duplicate C export symbol name in export_meta",
                ));
            }

            let mut sym = String::with_capacity(rec.sym_bytes.len());
            for &b in rec.sym_bytes {
                sym.push(char::from(b));
            }

            exports.push(ExportSymbol {
                func_id: rec.func_id,
                sym,
                c_arity: rec.c_arity,
                ret: rec.ret,
                params: rec.params,
                bound_slots: rec.bound_slots,
            });
        }

        if offset != bytes.len() {
            return Err(RulFormatError::InvalidExportMetadata(
                "trailing bytes after export_meta entries",
            ));
        }

        Ok(Self { exports })
    }
}

/// Complete in-memory representation of a `.rl` binary program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RulProgram {
    /// Hardware capability bitmask declared in the `.rl` header.
    pub capability_mask: u64,
    /// Columnar memory arena descriptors.
    pub arenas: Vec<ArenaDescriptor>,
    /// Sidecar refinement proofs (`1-based` indexing via `proof_idx`).
    pub proofs: Vec<ProofEntry>,
    /// Topological array of 128-bit instruction frames.
    pub nodes: Vec<NodeFrame>,
    /// Primary output node index.
    pub output_node: u32,
    /// Section 5a: segment-addressed read-only constant data pool (`<= MAX_CONST_DATA_BYTES`).
    pub const_data: Vec<u8>,
    /// Section 5b: reserved linker metadata section (`<= MAX_LINK_META_BYTES`).
    pub link_meta: Vec<u8>,
    /// Section 5c: foreign-function import table (`RLFF` v1, `<= MAX_FFI_META_BYTES`).
    pub ffi_meta: Vec<u8>,
    /// Section 5d: C-ABI shared-library export table (`RLFX` v1, `<= MAX_EXPORT_META_BYTES`).
    pub export_meta: Vec<u8>,
}

impl RulProgram {
    /// Returns `true` if Section 5c (`ffi_meta`) begins with the `RLFF` v2 magic+version prefix.
    #[must_use]
    pub fn uses_rlff_v2(&self) -> bool {
        self.ffi_meta.get(0..5) == Some(b"RLFF\x02")
    }

    /// Returns `true` if any proof entry uses `ProofRuleKind::FuncProofBase` (`14`).
    #[must_use]
    pub fn uses_func_proof_base(&self) -> bool {
        self.proofs
            .iter()
            .any(|proof| proof.rule_kind == ProofRuleKind::FuncProofBase)
    }

    /// Returns `true` if this program requires the `.rl` `v1.1` container (`minor = 1`).
    #[must_use]
    pub fn requires_v1_1_container(&self) -> bool {
        !self.export_meta.is_empty() || self.uses_rlff_v2() || self.uses_func_proof_base()
    }

    /// Returns `true` if any node, proof, or constant-data/FFI/export section uses structured control flow, functions, typed scalar ops, locals, declared regions, constant data, FFI, or C-ABI exports.
    #[must_use]
    pub fn uses_structured_control_or_locals(&self) -> bool {
        !self.const_data.is_empty()
            || !self.ffi_meta.is_empty()
            || !self.export_meta.is_empty()
            || self.nodes.iter().any(|node| {
                node.opcode.is_structured_or_local() || node.type_lane.elem == ElemType::U8
            })
            || self.proofs.iter().any(|proof| {
                matches!(
                    proof.rule_kind,
                    ProofRuleKind::FuncSig
                        | ProofRuleKind::RegionDecl
                        | ProofRuleKind::RegionIndexInBounds
                        | ProofRuleKind::FuncRegionEffect
                        | ProofRuleKind::ConstDataSeg
                        | ProofRuleKind::ConstDataInBounds
                        | ProofRuleKind::BrTableSpec
                        | ProofRuleKind::CallTable
                        | ProofRuleKind::ChanDecl
                        | ProofRuleKind::FuncProofBase
                )
            })
    }

    /// Decodes and validates Section 5b (`link_meta`) module export/import declarations.
    ///
    /// # Errors
    /// Returns [`RulFormatError::InvalidLinkMetadata`] if `link_meta` is non-empty and does not match the `RLMK` v1 schema.
    pub fn decode_link_meta(&self) -> Result<LinkMetadata, RulFormatError> {
        LinkMetadata::from_bytes(&self.link_meta)
    }

    /// Decodes and validates Section 5c (`ffi_meta`) foreign-function import table declarations.
    ///
    /// # Errors
    /// Returns [`RulFormatError::InvalidFfiMetadata`] if `ffi_meta` is non-empty and does not match the `RLFF` v1 schema.
    pub fn decode_ffi_meta(&self) -> Result<FfiMetadata, RulFormatError> {
        FfiMetadata::from_bytes(&self.ffi_meta)
    }

    /// Decodes and validates Section 5d (`export_meta`) C-ABI shared-library export table declarations.
    ///
    /// # Errors
    /// Returns [`RulFormatError::InvalidExportMetadata`] if `export_meta` is non-empty and does not match the `RLFX` v1 schema.
    pub fn decode_export_meta(&self) -> Result<ExportMetadata, RulFormatError> {
        ExportMetadata::from_bytes(&self.export_meta)
    }

    /// Returns `true` if the program contains any v0.9 FFI opcode (`FfiBuf` or `FfiCall`).
    #[must_use]
    pub fn has_any_ffi_op(&self) -> bool {
        self.nodes.iter().any(|node| node.opcode.is_ffi_op())
    }

    /// Returns `true` if Section 5b (`link_meta`) declares at least one unresolved `import`.
    ///
    /// # Errors
    /// Returns [`RulFormatError::InvalidLinkMetadata`] if `link_meta` is malformed.
    pub fn has_unresolved_imports(&self) -> Result<bool, RulFormatError> {
        let meta = self.decode_link_meta()?;
        Ok(meta
            .entries
            .iter()
            .any(|e| e.direction == LinkDirection::Import))
    }

    /// Returns `true` if the program contains any `Func` node or `FuncSig` proof entry.
    #[must_use]
    pub fn has_functions(&self) -> bool {
        self.nodes.iter().any(|node| node.opcode == Opcode::Func)
            || self
                .proofs
                .iter()
                .any(|proof| proof.rule_kind == ProofRuleKind::FuncSig)
    }

    /// Returns `true` if the program contains any v0.7 OS syscall opcode (`SysArgc..=SysExit`).
    #[must_use]
    pub fn has_any_sys_op(&self) -> bool {
        self.nodes.iter().any(|node| node.opcode.is_sys_op())
    }

    /// Returns `true` if the program contains any v0.8 channel opcode (`ChanSend..=ChanClose`, `ChanBindEventfd`).
    #[must_use]
    pub fn has_any_chan_op(&self) -> bool {
        self.nodes.iter().any(|node| node.opcode.is_chan_op())
    }

    /// Returns `true` if the program contains any v0.8 worker task opcode (`TaskSpawn..=SysCpuCount`).
    #[must_use]
    pub fn has_any_task_op(&self) -> bool {
        self.nodes.iter().any(|node| node.opcode.is_task_op())
    }

    /// Returns `true` if the program declares any `ProofRuleKind::ChanDecl` channel slot.
    #[must_use]
    pub fn has_any_chan_decl(&self) -> bool {
        self.proofs
            .iter()
            .any(|proof| proof.rule_kind == ProofRuleKind::ChanDecl)
    }

    /// Returns `true` if the program contains any opcode requiring the 4096-byte path scratch page (`[r15 + 4096..8192)`).
    #[must_use]
    pub fn needs_path_scratch(&self) -> bool {
        self.nodes
            .iter()
            .any(|node| node.opcode.needs_path_scratch())
    }

    /// Returns `true` if the program contains any opcode that can allocate a virtual file
    /// descriptor (`vfd >= 3`), requiring the 8192-byte Virtual FD Table (`[r15 + 8192..16384)`,
    /// total `r15` mapping `16384` bytes).
    #[must_use]
    pub fn needs_vfd_table(&self) -> bool {
        self.nodes.iter().any(|node| node.opcode.allocates_vfd())
    }

    /// Returns `true` if any proof entry declares an input or output byte region.
    #[must_use]
    pub fn has_io_regions(&self) -> bool {
        self.input_region_max_len().is_some() || self.has_output_region()
    }

    /// Returns the declared `max_len` of the program's `RegionRole::Input` region, if any.
    #[must_use]
    pub fn input_region_max_len(&self) -> Option<u32> {
        self.proofs.iter().find_map(|proof| {
            if proof.rule_kind == ProofRuleKind::RegionDecl
                && matches!(
                    ProofEntry::decode_region_decl_witness(proof.witness_node),
                    Some((_, RegionRole::Input))
                )
            {
                Some(proof.bound_hi)
            } else {
                None
            }
        })
    }

    /// Returns `true` if any proof entry declares an output byte region.
    #[must_use]
    pub fn has_output_region(&self) -> bool {
        self.proofs.iter().any(|proof| {
            proof.rule_kind == ProofRuleKind::RegionDecl
                && matches!(
                    ProofEntry::decode_region_decl_witness(proof.witness_node),
                    Some((_, RegionRole::Output))
                )
        })
    }

    /// Computes the deterministic 64-bit FNV-1a content hash of the program body.
    ///
    /// Byte-identical to `v0.5.0` when `const_data`, `link_meta`, and `ffi_meta` are empty;
    /// otherwise domain-separates Section 5a (`0xD5 || len_u64_le || bytes`),
    /// Section 5b (`0xD6 || len_u64_le || bytes`), and Section 5c (`0xD7 || len_u64_le || bytes`).
    #[must_use]
    pub fn compute_graph_hash(&self) -> u64 {
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        let prime: u64 = 0x0100_0000_01b3;
        let mut mix = |bytes: &[u8]| {
            for &b in bytes {
                hash ^= u64::from(b);
                hash = hash.wrapping_mul(prime);
            }
        };
        for arena in &self.arenas {
            mix(&arena.to_bytes());
        }
        for proof in &self.proofs {
            mix(&proof.to_bytes());
        }
        for node in &self.nodes {
            mix(&node.to_bytes());
        }
        if !self.const_data.is_empty() {
            mix(&[0xD5]);
            let len = u64::try_from(self.const_data.len()).unwrap_or(u64::MAX);
            mix(&len.to_le_bytes());
            mix(&self.const_data);
        }
        if !self.link_meta.is_empty() {
            mix(&[0xD6]);
            let len = u64::try_from(self.link_meta.len()).unwrap_or(u64::MAX);
            mix(&len.to_le_bytes());
            mix(&self.link_meta);
        }
        if !self.ffi_meta.is_empty() {
            mix(&[0xD7]);
            let len = u64::try_from(self.ffi_meta.len()).unwrap_or(u64::MAX);
            mix(&len.to_le_bytes());
            mix(&self.ffi_meta);
        }
        if !self.export_meta.is_empty() {
            mix(&[0xD8]);
            let len = u64::try_from(self.export_meta.len()).unwrap_or(u64::MAX);
            mix(&len.to_le_bytes());
            mix(&self.export_meta);
        }
        hash
    }

    /// Encodes the entire program into the canonical `.rl` flat binary image.
    #[must_use]
    pub fn to_rl_bytes(&self) -> Vec<u8> {
        let total_bytes = RL_HEADER_SIZE
            + (self.arenas.len() + self.proofs.len() + self.nodes.len()) * RL_FRAME_SIZE
            + self.const_data.len()
            + self.link_meta.len()
            + self.ffi_meta.len()
            + self.export_meta.len();
        let mut buf = Vec::with_capacity(total_bytes);

        let graph_hash = self.compute_graph_hash();
        let arena_count = u32::try_from(self.arenas.len()).unwrap_or(u32::MAX);
        let proof_count = u32::try_from(self.proofs.len()).unwrap_or(u32::MAX);
        let node_count = u32::try_from(self.nodes.len()).unwrap_or(u32::MAX);
        let const_data_bytes = u32::try_from(self.const_data.len()).unwrap_or(u32::MAX);
        let link_meta_bytes = u32::try_from(self.link_meta.len()).unwrap_or(u32::MAX);
        let ffi_meta_bytes = u32::try_from(self.ffi_meta.len()).unwrap_or(u32::MAX);
        let export_meta_bytes = u32::try_from(self.export_meta.len()).unwrap_or(u32::MAX);
        let is_v1_1 = self.requires_v1_1_container();

        if is_v1_1 {
            buf.extend_from_slice(&RL_MAGIC_V1_1);
        } else {
            buf.extend_from_slice(&RL_MAGIC);
        }
        buf.extend_from_slice(&graph_hash.to_le_bytes());
        buf.extend_from_slice(&self.capability_mask.to_le_bytes());
        buf.extend_from_slice(&arena_count.to_le_bytes());
        buf.extend_from_slice(&proof_count.to_le_bytes());
        buf.extend_from_slice(&node_count.to_le_bytes());
        buf.extend_from_slice(&self.output_node.to_le_bytes());
        buf.extend_from_slice(&const_data_bytes.to_le_bytes());
        buf.extend_from_slice(&link_meta_bytes.to_le_bytes());
        buf.extend_from_slice(&ffi_meta_bytes.to_le_bytes());
        if is_v1_1 {
            buf.extend_from_slice(&export_meta_bytes.to_le_bytes());
            buf.extend_from_slice(&[0u8; 8]);
        } else {
            buf.extend_from_slice(&[0u8; 12]);
        }

        for arena in &self.arenas {
            buf.extend_from_slice(&arena.to_bytes());
        }
        for proof in &self.proofs {
            buf.extend_from_slice(&proof.to_bytes());
        }
        for node in &self.nodes {
            buf.extend_from_slice(&node.to_bytes());
        }
        buf.extend_from_slice(&self.const_data);
        buf.extend_from_slice(&self.link_meta);
        buf.extend_from_slice(&self.ffi_meta);
        buf.extend_from_slice(&self.export_meta);
        buf
    }

    /// Decodes a `.rl` binary image from a byte slice with zero text parsing.
    ///
    /// # Errors
    /// Returns [`RulFormatError`] if magic bytes, reserved header bytes, hash integrity, or section sizes are invalid.
    pub fn from_rl_bytes(bytes: &[u8]) -> Result<Self, RulFormatError> {
        let header: &[u8; RL_HEADER_SIZE] = bytes
            .get(0..RL_HEADER_SIZE)
            .and_then(|s| s.try_into().ok())
            .ok_or(RulFormatError::TruncatedSection("RulHeader"))?;

        if header[0..4] != *b"RUL\0"
            || header[4] != 1
            || header[5] > 1
            || header[6] != 0
            || header[7] != 0
        {
            return Err(RulFormatError::BadMagic);
        }
        let minor = header[5];

        let expected_hash = u64::from_le_bytes([
            header[8], header[9], header[10], header[11], header[12], header[13], header[14],
            header[15],
        ]);
        let capability_mask = u64::from_le_bytes([
            header[16], header[17], header[18], header[19], header[20], header[21], header[22],
            header[23],
        ]);
        let arena_count = u32::from_le_bytes([header[24], header[25], header[26], header[27]]);
        let proof_count = u32::from_le_bytes([header[28], header[29], header[30], header[31]]);
        let node_count = u32::from_le_bytes([header[32], header[33], header[34], header[35]]);
        let output_node = u32::from_le_bytes([header[36], header[37], header[38], header[39]]);
        let const_data_bytes = u32::from_le_bytes([header[40], header[41], header[42], header[43]]);
        let link_meta_bytes = u32::from_le_bytes([header[44], header[45], header[46], header[47]]);
        let ffi_meta_bytes = u32::from_le_bytes([header[48], header[49], header[50], header[51]]);

        let export_meta_bytes = if minor == 0 {
            if header[52..64].iter().any(|&b| b != 0) {
                return Err(RulFormatError::InvalidReservedHeader);
            }
            0u32
        } else {
            if header[56..64].iter().any(|&b| b != 0) {
                return Err(RulFormatError::InvalidReservedHeader);
            }
            u32::from_le_bytes([header[52], header[53], header[54], header[55]])
        };

        if arena_count > MAX_SECTION_ITEMS
            || proof_count > MAX_SECTION_ITEMS
            || node_count > MAX_SECTION_ITEMS
            || const_data_bytes > MAX_CONST_DATA_BYTES
            || link_meta_bytes > MAX_LINK_META_BYTES
            || ffi_meta_bytes > MAX_FFI_META_BYTES
            || export_meta_bytes > MAX_EXPORT_META_BYTES
        {
            return Err(RulFormatError::SectionTooLarge);
        }

        let total_frames = (arena_count as usize)
            .checked_add(proof_count as usize)
            .and_then(|v| v.checked_add(node_count as usize))
            .ok_or(RulFormatError::SectionTooLarge)?;
        let frames_bytes = total_frames
            .checked_mul(RL_FRAME_SIZE)
            .ok_or(RulFormatError::SectionTooLarge)?;
        let expected_len = RL_HEADER_SIZE
            .checked_add(frames_bytes)
            .and_then(|v| v.checked_add(const_data_bytes as usize))
            .and_then(|v| v.checked_add(link_meta_bytes as usize))
            .and_then(|v| v.checked_add(ffi_meta_bytes as usize))
            .and_then(|v| v.checked_add(export_meta_bytes as usize))
            .ok_or(RulFormatError::SectionTooLarge)?;
        if bytes.len() != expected_len {
            return Err(RulFormatError::LengthMismatch {
                expected: expected_len,
                actual: bytes.len(),
            });
        }

        if bytes.len() <= RL_HEADER_SIZE {
            // A header-only (64-byte) image has zero proofs, zero `ffi_meta`, and zero
            // `export_meta`, so `requires_v1_1_container()` is unconditionally `false` and the
            // FNV-1a content hash is the deterministic empty-program offset basis. Validate both
            // before constructing `Self` to avoid `Vec` drops on rejected 64-byte headers.
            const EMPTY_PROGRAM_GRAPH_HASH: u64 = 0xcbf2_9ce4_8422_2325;
            if minor != 0 {
                return Err(RulFormatError::BadMagic);
            }
            if expected_hash != EMPTY_PROGRAM_GRAPH_HASH {
                return Err(RulFormatError::HashMismatch {
                    expected: expected_hash,
                    actual: EMPTY_PROGRAM_GRAPH_HASH,
                });
            }
            return Ok(Self {
                capability_mask,
                arenas: Vec::new(),
                proofs: Vec::new(),
                nodes: Vec::new(),
                output_node,
                const_data: Vec::new(),
                link_meta: Vec::new(),
                ffi_meta: Vec::new(),
                export_meta: Vec::new(),
            });
        }

        let mut offset = RL_HEADER_SIZE;
        let mut arenas = Vec::with_capacity(arena_count as usize);
        for _ in 0..arena_count {
            let slice = bytes
                .get(offset..offset + RL_FRAME_SIZE)
                .ok_or(RulFormatError::TruncatedSection("ArenaTable"))?;
            arenas.push(ArenaDescriptor::from_bytes(slice)?);
            offset += RL_FRAME_SIZE;
        }

        let mut proofs = Vec::with_capacity(proof_count as usize);
        for _ in 0..proof_count {
            let slice = bytes
                .get(offset..offset + RL_FRAME_SIZE)
                .ok_or(RulFormatError::TruncatedSection("ProofTable"))?;
            proofs.push(ProofEntry::from_bytes(slice)?);
            offset += RL_FRAME_SIZE;
        }

        let mut nodes = Vec::with_capacity(node_count as usize);
        for _ in 0..node_count {
            let slice = bytes
                .get(offset..offset + RL_FRAME_SIZE)
                .ok_or(RulFormatError::TruncatedSection("NodeTable"))?;
            nodes.push(NodeFrame::from_bytes(slice)?);
            offset += RL_FRAME_SIZE;
        }

        let const_len = const_data_bytes as usize;
        let const_data = bytes
            .get(offset..offset + const_len)
            .ok_or(RulFormatError::TruncatedSection("ConstData"))?
            .to_vec();
        offset += const_len;

        let link_len = link_meta_bytes as usize;
        let link_meta = bytes
            .get(offset..offset + link_len)
            .ok_or(RulFormatError::TruncatedSection("LinkMeta"))?
            .to_vec();
        offset += link_len;

        let ffi_len = ffi_meta_bytes as usize;
        let ffi_meta = bytes
            .get(offset..offset + ffi_len)
            .ok_or(RulFormatError::TruncatedSection("FfiMeta"))?
            .to_vec();
        offset += ffi_len;

        let export_len = export_meta_bytes as usize;
        let export_meta = bytes
            .get(offset..offset + export_len)
            .ok_or(RulFormatError::TruncatedSection("ExportMeta"))?
            .to_vec();

        let program = Self {
            capability_mask,
            arenas,
            proofs,
            nodes,
            output_node,
            const_data,
            link_meta,
            ffi_meta,
            export_meta,
        };
        if (minor == 1) != program.requires_v1_1_container() {
            return Err(RulFormatError::BadMagic);
        }
        let actual_hash = program.compute_graph_hash();
        if actual_hash != expected_hash {
            return Err(RulFormatError::HashMismatch {
                expected: expected_hash,
                actual: actual_hash,
            });
        }

        Ok(program)
    }
}

/// Errors that can occur when decoding a binary `.rl` image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RulFormatError {
    /// Header magic bytes do not match `RUL\x00\x01\x00\x00\x00`.
    BadMagic,
    /// Binary slice ended prematurely.
    TruncatedSection(&'static str),
    /// Declared section counts exceed bounded safety limits.
    SectionTooLarge,
    /// Total byte length does not match header section counts.
    LengthMismatch {
        /// Expected byte count.
        expected: usize,
        /// Actual byte count.
        actual: usize,
    },
    /// Content-addressed 64-bit graph hash mismatch.
    HashMismatch {
        /// Hash recorded in header.
        expected: u64,
        /// Hash computed from frames.
        actual: u64,
    },
    /// Unrecognized opcode byte.
    UnknownOpcode(u8),
    /// Unrecognized `TypeLane` encoding.
    InvalidTypeLane(u8),
    /// Unrecognized `ScheduleHint` encoding.
    InvalidScheduleHint(u8),
    /// Unrecognized `TokenMode` encoding.
    InvalidTokenMode(u32),
    /// Unrecognized `ProofRuleKind` encoding.
    InvalidProofRule(u16),
    /// Non-zero trailing reserved bytes in `RulHeader[52..64]`.
    InvalidReservedHeader,
    /// Malformed or out-of-bounds Section 5b (`link_meta`) module metadata.
    InvalidLinkMetadata(&'static str),
    /// Malformed or out-of-bounds Section 5c (`ffi_meta`) foreign-function import table.
    InvalidFfiMetadata(&'static str),
    /// Malformed or out-of-bounds Section 5d (`export_meta`) C-ABI shared-library export table.
    InvalidExportMetadata(&'static str),
}

impl fmt::Display for RulFormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadMagic => write!(f, "invalid .rl magic bytes"),
            Self::TruncatedSection(sec) => write!(f, "truncated .rl section: {sec}"),
            Self::SectionTooLarge => write!(f, ".rl section count exceeds bounded limit"),
            Self::LengthMismatch { expected, actual } => {
                write!(
                    f,
                    ".rl byte length mismatch: expected {expected}, got {actual}"
                )
            }
            Self::HashMismatch { expected, actual } => {
                write!(
                    f,
                    ".rl content hash mismatch: expected {expected:#018x}, got {actual:#018x}"
                )
            }
            Self::UnknownOpcode(op) => write!(f, "unknown .rl opcode: {op:#04x}"),
            Self::InvalidTypeLane(tl) => write!(f, "invalid TypeLane byte: {tl:#04x}"),
            Self::InvalidScheduleHint(sh) => write!(f, "invalid ScheduleHint byte: {sh:#04x}"),
            Self::InvalidTokenMode(raw) => write!(f, "invalid TokenOp encoding: {raw:#010x}"),
            Self::InvalidProofRule(rule) => write!(f, "invalid ProofRuleKind: {rule}"),
            Self::InvalidReservedHeader => {
                write!(f, "non-zero reserved bytes in .rl header[52..64]")
            }
            Self::InvalidLinkMetadata(reason) => {
                write!(f, "invalid Section 5b link_meta: {reason}")
            }
            Self::InvalidFfiMetadata(reason) => {
                write!(f, "invalid Section 5c ffi_meta: {reason}")
            }
            Self::InvalidExportMetadata(reason) => {
                write!(f, "invalid Section 5d export_meta: {reason}")
            }
        }
    }
}

impl std::error::Error for RulFormatError {}
