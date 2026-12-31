//! Zero-LLVM Standalone Native Linux `AArch64` (`EM_AARCH64 = 183`) `ELF64` AOT Backend.
//!
//! Compiles verified `.rl` binary instruction graphs directly into standalone Linux `AArch64`
//! `ELF64` executables in a single linear pass — requiring **zero LLVM** and **zero Rul runtime**
//! at execution time (static `ET_EXEC` with zero `libc` when `ffi_meta` is empty; dynamic `ELF64`
//! with `PT_INTERP = "/lib/ld-linux-aarch64.so.1"` and `R_AARCH64_GLOB_DAT` when `CAP_FFI` is used).
//!
//! Full 105-opcode ISA parity (`v0.4`..`v0.9`):
//! - `v0.4` Columnar Dataflow (30 opcodes): 128-bit `NEON` `v*.2d` SIMD + `fmla` + vectorized `Ln`/`Exp`
//!   + canonical 8-lane `acc[k & 7]` `ReduceSum`.
//! - `v0.5` Turing-Complete Core (30 opcodes): single-pass linear-scan GPR + `NEON` scalar `d`
//!   register allocation, 16-byte stack alignment, private guarded `mmap` stack, packed `x27`
//!   call-depth/stack-unit guard, and exact trap exit codes `70..=76`.
//! - `v0.6` Ownership, W^X `PF_R` `const_data`, `BrTable`, and `CallIndirect` (8 opcodes).
//! - `v0.7` `RegionColumn`/`RegionColumnStore` bridged `NEON` SIMD kernels (2 opcodes) +
//!   capability-gated OS syscalls, sockets, and `epoll` over the 1,024-entry Virtual FD Table (21 opcodes).
//! - `v0.8` Weak-memory-safe ARM64 MPMC bounded channels, `eventfd`, `SYS_clone` 1:1 worker tasks,
//!   and `SysCpuCount` (12 opcodes).
//! - `v0.9` Dynamic `ELF64` `CAP_FFI` (`FfiBuf`, `FfiCall`, AAPCS64 `x0..x5`/`d0..d5`) and
//!   out-of-process `Tier 0` `AArch64` FFI bridge worker emission (2 opcodes).

use std::time::Instant;

use crate::aot::{
    align_up_4096, analyze_columnar_program, append_shared_lib_section_headers,
    build_pthread_augmented_ffi_meta, build_sysv_dt_hash, detect_bulk_u8_loop,
    detect_sha256_compress_func, sc_analyze_unit, sc_region_off, test_force_sha256_scalar_fallback,
    AotBrTable, AotCallTable, AotChanDecl, AotColMeta, AotCompileReport, AotConstSeg,
    AotCpuFeatures, AotDispatchTables, AotError, AotNodePhase, AotReduction, AotRegionDecl,
    AotTarget, BulkByteSrc, BulkLoopVal, BulkScanTest, BulkU8LoopInfo, BulkU8LoopKind,
    ColumnarAnalysis, LoopCacheSet, LoopCachedLocal, ScHome, ScLocalHome, ScProgramFlags,
    ScUnitMeta, ScUnitScratch, Sha256CompressPlan, TargetCpu, AOT_EXIT_CAST_ERR,
    AOT_EXIT_CONTRACT_FAILED, AOT_EXIT_GATHER_OOB, AOT_EXIT_INDIRECT_CALL_OOB,
    AOT_EXIT_INT_DIV_ERR, AOT_EXIT_REGION_OOM, AOT_EXIT_STACK_OVERFLOW, BULK_SCAN_MIN_TRIPS,
    ELF_BASE_VADDR, ELF_CODE_OFFSET, ELF_EHDR_SIZE, ELF_PHDR_SIZE, FLAG_SCOPE_HAS_RESULT,
    MATH_CONST_TABLE, MATH_DBL_MIN, MATH_EXP_C10, MATH_EXP_C11, MATH_EXP_C12, MATH_EXP_C3,
    MATH_EXP_C4, MATH_EXP_C5, MATH_EXP_C6, MATH_EXP_C7, MATH_EXP_C8, MATH_EXP_C9,
    MATH_EXP_CLAMP_HI, MATH_EXP_CLAMP_LO, MATH_EXP_MASK, MATH_FIFTY_FOUR, MATH_HALF_EXP, MATH_LG1,
    MATH_LG2, MATH_LG3, MATH_LG4, MATH_LG5, MATH_LG6, MATH_LG7, MATH_LN2_HI, MATH_LN2_LO,
    MATH_LOG2_E, MATH_MANT_MASK, MATH_NEG_INF, MATH_ONE, MATH_QNAN, MATH_SQRT_HALF,
    MATH_TWO52_BITS, MATH_TWO52_PLUS_1022, MATH_TWO52_PLUS_1023, MATH_TWO54, MATH_ZERO,
    MAX_LOOP_CACHE_REGS, SC_CALLER_PINNED_MASK_OFF, SC_CPU_FEATURES_OFF, SC_CPU_FEAT_PROBED,
    SC_CPU_FEAT_SHA256, SC_INIT_RSP_OFF, SC_LANDING_IP_OFF, SC_LANDING_SP_OFF, SC_META_BYTES_OFF,
    SC_R15_SAVE_OFF, SC_ROT_DEAD, SC_ROT_JOIN, SC_SCRATCH_IO_OFF, SC_SHARED_ZERO_ARGC_OFF,
    SC_STACK_BASE_OFF, SC_VDSO_CLOCK_GETTIME_OFF, SC_WORKER_SLOT_PTR_OFF, SHA256_K,
};
use crate::aot_macos::{
    align_up_16384, build_macho64_image, DarwinSym, Macho64BuildInput, DARWIN_AF_INET6,
    DARWIN_AT_FDCWD_U64, DARWIN_AT_SYMLINK_NOFOLLOW, DARWIN_CLOCK_MONOTONIC, DARWIN_ERRNO_TABLE,
    DARWIN_EVFILT_READ_U16, DARWIN_EVFILT_WRITE_U16, DARWIN_EV_ADD_ENABLE, DARWIN_EV_DELETE,
    DARWIN_FD_CLOEXEC, DARWIN_F_DUPFD_CLOEXEC, DARWIN_F_SETFD, DARWIN_F_SETFL, DARWIN_IPPROTO_TCP,
    DARWIN_KEVENT64_SIZE, DARWIN_MAP_PRIVATE_ANON, DARWIN_O_APPEND, DARWIN_O_CLOEXEC,
    DARWIN_O_CREAT, DARWIN_O_DIRECTORY, DARWIN_O_EXCL, DARWIN_O_NONBLOCK, DARWIN_O_TRUNC,
    DARWIN_SC_NPROCESSORS_ONLN, DARWIN_SOL_SOCKET, DARWIN_SO_NOSIGPIPE, DARWIN_SO_REUSEADDR,
    DARWIN_SO_REUSEPORT, DARWIN_STAT_ST_DEV_OFF, DARWIN_STAT_ST_GID_OFF, DARWIN_STAT_ST_INO_OFF,
    DARWIN_STAT_ST_MODE_OFF, DARWIN_STAT_ST_MTIME_NSEC_OFF, DARWIN_STAT_ST_MTIME_SEC_OFF,
    DARWIN_STAT_ST_NLINK_OFF, DARWIN_STAT_ST_SIZE_OFF, DARWIN_STAT_ST_UID_OFF, DARWIN_TCP_NODELAY,
    MACOS_VM_PAGE_SIZE,
};
use crate::bytecode::{
    chan_block_bytes, columnar_func_frame_units, func_frame_units, resolve_func_proof_table_index,
    ChanDeclInfo, ChanKind, ElemType, ExportMetadata, ExportParamKind, ExportRetKind, ExportSymbol,
    FfiBufMode, FfiImport, FfiMetadata, FfiParamKind, FfiRetKind, FuncSigInfo, NodeFrame, Opcode,
    ProofEntry, ProofRuleKind, RegionRole, RulProgram, ALLOWED_EPOLL_CREATE_FLAGS,
    ALLOWED_EPOLL_EVENTS, ALLOWED_EVENTFD_FLAGS, ALLOWED_OPEN_FLAGS, ALLOWED_SOCK_FLAGS,
    ALLOWED_STAT_FLAGS, CALL_ARG_SENTINEL, CAP_FS_READ, CAP_FS_WRITE, CAP_NET, CAP_STDIO,
    MAX_CALL_DEPTH, MAX_CHAN_SLOTS, MAX_C_EXPORT_ARITY, MAX_LIVE_TASKS, MAX_REGION_SLOTS,
    MAX_STACK_UNITS, RUL_ABI_ERR_BAD_PTR, RUL_ABI_ERR_BOUNDS, RUL_ABI_ERR_NULL_DESC,
    RUL_ABI_ERR_OVERLAP, SYS_EFD_CLOEXEC, SYS_EPOLL_CLOEXEC, SYS_EPOLL_MAX_EVENTS, SYS_O_APPEND,
    SYS_O_CLOEXEC, SYS_O_CREAT, SYS_O_DIRECTORY, SYS_O_TRUNC, SYS_SOCK_CLOEXEC,
};
use crate::verifier::{ValueShape, VerifiedSummary};

// =========================================================================
// Linux AArch64 Syscall Numbers (`asm-generic/unistd.h`) & ABI Constants
// =========================================================================
const SYS_EVENTFD2: u64 = 19;
const SYS_EPOLL_CREATE1: u64 = 20;
const SYS_EPOLL_CTL: u64 = 21;
const SYS_EPOLL_PWAIT: u64 = 22;
const SYS_FCNTL: u64 = 25;
const SYS_OPENAT: u64 = 56;
const SYS_CLOSE: u64 = 57;
const SYS_READ: u64 = 63;
const SYS_WRITE: u64 = 64;
const SYS_NEWFSTATAT: u64 = 79;
const SYS_FSTAT: u64 = 80;
const SYS_EXIT: u64 = 93;
const SYS_EXIT_GROUP: u64 = 94;
const SYS_FUTEX: u64 = 98;
const SYS_CLOCK_GETTIME: u64 = 113;
const SYS_SCHED_GETAFFINITY: u64 = 123;
const SYS_SOCKET: u64 = 198;
const SYS_BIND: u64 = 200;
const SYS_LISTEN: u64 = 201;
const SYS_CONNECT: u64 = 203;
const SYS_GETSOCKNAME: u64 = 204;
const SYS_SENDTO: u64 = 206;
const SYS_RECVFROM: u64 = 207;
const SYS_SETSOCKOPT: u64 = 208;
const SYS_MUNMAP: u64 = 215;
const SYS_MREMAP: u64 = 216;
const SYS_CLONE: u64 = 220;
const SYS_MMAP: u64 = 222;
const SYS_MPROTECT: u64 = 226;
const SYS_MADVISE: u64 = 233;
const SYS_ACCEPT4: u64 = 242;
/// Linux `MADV_NOHUGEPAGE` advice constant (`<asm-generic/mman-common.h>`).
const LINUX_MADV_NOHUGEPAGE: u16 = 15;

const AT_FDCWD_U64: u64 = (-100_i64).cast_unsigned();
const AT_EMPTY_PATH: u64 = 0x1000;
const AARCH64_STAT_SIZE: u32 = 128;
const AARCH64_STAT_ST_SIZE_OFF: u32 = 48;
/// Linux `AArch64` `O_DIRECTORY` bit (`040000` octal = `0x4000`), translated from Rul's canonical `0x10000`.
const AARCH64_O_DIRECTORY: u64 = 0x4000;
/// `AArch64` SysV ABI `ELF_MAXPAGESIZE` (64 KiB) for 4K/16K/64K ARM64 kernel + `ld-linux-aarch64.so.1` compatibility.
const A64_ELF_PAGE_ALIGN: u64 = 0x1_0000;
/// Linux `AArch64` dynamic linker interpreter path.
const A64_ELF_INTERP_PATH: &[u8] = b"/lib/ld-linux-aarch64.so.1\0";
/// `R_AARCH64_GLOB_DAT` dynamic relocation type (`1025`).
const R_AARCH64_GLOB_DAT: u64 = 1025;

// =========================================================================
// AArch64 `[x28 + ...]` Metadata / VFD / Concurrency Scratch Layout
// (Note: `SC_R15_SAVE_OFF = 2080` saves `x19..=x26` + `x30` = 72 bytes `2080..2152`.)
// =========================================================================
const A64_SHARED_CONC_OFF: u32 = 2048;
const A64_VFD_BASE_OFF: u32 = 2056;
const A64_SYS_ARG0_OFF: u32 = 2160;
const A64_SYS_ARG1_OFF: u32 = 2168;
const A64_SYS_ARG2_OFF: u32 = 2176;
const A64_SYS_ARG3_OFF: u32 = 2184;
const A64_SYS_ARG4_OFF: u32 = 2192;
pub(crate) const A64_SYS_ARG5_OFF: u32 = 2200; // 6th FFI argument scratch slot (`0x898`)
const A64_LAST_CHAN_VAL_OFF: u32 = 2208;
const A64_TASK_SELF_OFF: u32 = 2216;
const A64_SYS_STRUCT_OFF: u32 = 2224; // 144B (`struct stat` [128B Linux / 144B Darwin] / `cpu_set_t` / `timespec`) -> 2224..2368
const A64_NET_SCRATCH_OFF: u32 = 2368; // 64B (`setsockopt` / `pollfd` / `epoll_event` / `socklen_t` / `sockaddr`) -> 2368..2432
const A64_EPOLL_EVENTS_OFF: u32 = 2432; // Linux: 64*16B=1024B; macOS: 16*48B=768B -> 2432..3456
const A64_EPOLL_BATCH_MAX: u64 = 64;
const A64_MACOS_KEVENT_BATCH_MAX: u64 = 16;
const A64_MACOS_EPOLL_PAIR_BATCH_MAX: u64 = 8;
const A64_MACOS_OUT_VFDS_OFF: u32 = 3456; // 16 * u16 = 32B -> 3456..3488
pub(crate) const A64_MACOS_CHAN_SYNC_OFF: u32 = 3488; // 8B (`0xDA0`) macOS shared `(pthread_mutex_t, pthread_cond_t)` ptr -> 3488..3496
const A64_PATH_SCRATCH_OFF: u32 = 4096;
const A64_VFD_TABLE_OFF: u32 = 8192;
const A64_MACOS_VFD_AUX_REL: u32 = 8192; // Relative to VFD_BASE: 1024 * 16B = 16384B (`16384..32768`)
const A64_VFD_MAX_FDS: u64 = 1024;

/// 6-slot scratch table in `X28_META` used by `emit_a64_ffi_call` (`[2160..2208)`).
const A64_FFI_ARG_SLOTS: [u32; 6] = [
    A64_SYS_ARG0_OFF,
    A64_SYS_ARG1_OFF,
    A64_SYS_ARG2_OFF,
    A64_SYS_ARG3_OFF,
    A64_SYS_ARG4_OFF,
    A64_SYS_ARG5_OFF,
];

// Compile-time non-overlap & alignment proof across the entire `[X28_META + 0..4096)` page.
const _A64_X28_META_LAYOUT_NON_OVERLAPPING: [(); 1] = [(); (A64_SHARED_CONC_OFF == 2048
    && A64_SHARED_CONC_OFF + 8 <= A64_VFD_BASE_OFF
    && A64_VFD_BASE_OFF + 8 <= SC_SCRATCH_IO_OFF as u32
    && (SC_SCRATCH_IO_OFF as u32) + 8 <= SC_INIT_RSP_OFF as u32
    && (SC_INIT_RSP_OFF as u32) + 8 <= SC_R15_SAVE_OFF as u32
    && (SC_R15_SAVE_OFF as u32) + 72 <= A64_SYS_ARG0_OFF
    && A64_SYS_ARG0_OFF + 8 == A64_SYS_ARG1_OFF
    && A64_SYS_ARG1_OFF + 8 == A64_SYS_ARG2_OFF
    && A64_SYS_ARG2_OFF + 8 == A64_SYS_ARG3_OFF
    && A64_SYS_ARG3_OFF + 8 == A64_SYS_ARG4_OFF
    && A64_SYS_ARG4_OFF + 8 == A64_SYS_ARG5_OFF
    && A64_SYS_ARG5_OFF + 8 <= A64_LAST_CHAN_VAL_OFF
    && A64_LAST_CHAN_VAL_OFF + 8 <= A64_TASK_SELF_OFF
    && A64_TASK_SELF_OFF + 8 <= A64_SYS_STRUCT_OFF
    && A64_SYS_STRUCT_OFF + 144 <= A64_NET_SCRATCH_OFF
    && A64_NET_SCRATCH_OFF + 64 <= A64_EPOLL_EVENTS_OFF
    && A64_EPOLL_EVENTS_OFF + 1024 <= A64_MACOS_OUT_VFDS_OFF
    && A64_MACOS_OUT_VFDS_OFF + 32 <= A64_MACOS_CHAN_SYNC_OFF
    && (A64_MACOS_CHAN_SYNC_OFF & 7) == 0
    && A64_MACOS_CHAN_SYNC_OFF + 8 <= SC_LANDING_IP_OFF as u32
    && (SC_LANDING_IP_OFF as u32) + 8 <= SC_LANDING_SP_OFF as u32
    && (SC_LANDING_SP_OFF as u32) + 8 <= SC_STACK_BASE_OFF as u32
    && (SC_STACK_BASE_OFF as u32) + 8 <= SC_META_BYTES_OFF as u32
    && (SC_META_BYTES_OFF as u32) + 8 <= SC_CALLER_PINNED_MASK_OFF as u32
    && (SC_CALLER_PINNED_MASK_OFF as u32) + 8 <= SC_SHARED_ZERO_ARGC_OFF as u32
    && (SC_SHARED_ZERO_ARGC_OFF as u32) + 8 <= SC_WORKER_SLOT_PTR_OFF as u32
    && (SC_WORKER_SLOT_PTR_OFF as u32) + 8 <= SC_VDSO_CLOCK_GETTIME_OFF as u32
    && (SC_VDSO_CLOCK_GETTIME_OFF as u32) + 8 <= SC_CPU_FEATURES_OFF as u32
    && (SC_CPU_FEATURES_OFF as u32) + 8 <= A64_PATH_SCRATCH_OFF)
    as usize];

const A64_VFD_KIND_FILE: u32 = 1;
const A64_VFD_KIND_SOCKET: u32 = 2;
const A64_VFD_KIND_EPOLL: u32 = 3;
const A64_VFD_KIND_EVENTFD: u32 = 4;
const A64_VFD_CAN_READ: u32 = 0x10;
const A64_VFD_CAN_WRITE: u32 = 0x20;
const A64_VFD_SOCK_IPV6: u32 = 0x40;
const A64_VFD_SOCK_TCP_ACTIVE_BIT: u8 = 8; // 0x100: TCP socket has listened/connected/accepted
const A64_VFD_EVENTFD_NONBLOCK_BIT: u8 = 9; // 0x200: macOS eventfd created with SYS_EFD_NONBLOCK
const A64_VFD_SOCK_LISTENING_BIT: u8 = 10; // 0x400: TCP socket has called SysListen
const A64_VFD_TAG_CLAIMING: u32 = 0x8000_0000;

#[inline]
const fn page_align_u64(is_macos: bool, n: u64) -> u64 {
    if is_macos {
        align_up_16384(n)
    } else {
        align_up_4096(n)
    }
}

#[inline]
const fn a64_macos_chan_sync_offset(tables: &AotDispatchTables) -> u64 {
    let base = if tables.has_task_table {
        if tables.shared_lib {
            tables.shared_trap_code_offset.saturating_add(8)
        } else {
            tables.shared_trap_code_offset
        }
    } else {
        tables.task_table_offset
    };
    (base.saturating_add(15)) & !15
}

const A64_CHAN_OFF_CLOSED: u32 = 4;
const A64_CHAN_OFF_HEAD: u32 = 8;
const A64_CHAN_OFF_TAIL: u32 = 12;
const A64_CHAN_OFF_COUNT: u32 = 16;
const A64_CHAN_OFF_CAP: u32 = 20;
const A64_CHAN_OFF_NOT_EMPTY_SEQ: u32 = 24;
const A64_CHAN_OFF_NOT_FULL_SEQ: u32 = 28;
const A64_CHAN_OFF_WAKEUP_FD: u32 = 32;
const A64_CHAN_OFF_ELEM_BYTES: u32 = 36;

const A64_TASK_SLOT_BYTES: u64 = 64;
const A64_TASK_STATE_FREE: u64 = 0;
const A64_TASK_STATE_RUNNING: u64 = 1;
const A64_TASK_STATE_SPAWNING: u64 = 3;
const A64_TASK_OFF_GEN: u32 = 4;
const A64_TASK_OFF_KERNEL_TID: u32 = 8;
const A64_TASK_OFF_PTHREAD_ID: u32 = 8;
const A64_TASK_OFF_RET_VAL: u32 = 16;
const A64_TASK_OFF_STACK_BASE: u32 = 24;
const A64_TASK_OFF_STACK_LEN: u32 = 32;
const A64_TASK_OFF_X28_BASE: u32 = 40;
const A64_TASK_OFF_X28_LEN: u32 = 48;
const A64_TASK_OFF_TRAP_CODE: u32 = 56;

/// `AArch64` AAPCS64 C ABI integer argument registers (`x0..=x5`).
const A64_FFI_INT_ARG_GPRS: [u8; 6] = [X0, X1, X2, X3, X4, X5];

// =========================================================================
// AArch64 Register Constants & Structured ABI Contract
// =========================================================================
const X0: u8 = 0;
const X1: u8 = 1;
const X2: u8 = 2;
const X3: u8 = 3;
const X4: u8 = 4;
const X5: u8 = 5;
const X6: u8 = 6;
const X8: u8 = 8;
const X9: u8 = 9;
const X10: u8 = 10;
const X11: u8 = 11;
const X12: u8 = 12;
const X13: u8 = 13;
const X14: u8 = 14;
const X15: u8 = 15;
const X16: u8 = 16;
const X17: u8 = 17;
const X19: u8 = 19;
const X20: u8 = 20;
const X21: u8 = 21;
const X22: u8 = 22;
const X23: u8 = 23;
const X24: u8 = 24;
const X25: u8 = 25;
const X26: u8 = 26;
/// Packed remaining call-depth (`bits 22..63`) and stack-unit (`bits 0..20`) budget in `func_mode`.
const X27_BUDGET: u8 = 27;
/// Per-program global metadata / 64-slot region descriptor table base (`4096` bytes).
const X28_META: u8 = 28;
const X29_FP: u8 = 29;
const X30_LR: u8 = 30;
const XZR: u8 = 31;
const SP: u8 = 31;

/// Function argument GPRs (`arg0..arg3`), matching AAPCS64.
const A64_ARG_GPRS: [u8; 4] = [X0, X1, X2, X3];
/// Callee-saved allocatable GPR pool (8 registers: `x19..=x26`).
const A64_CALLEE_SAVED_GPRS: [u8; 8] = [X19, X20, X21, X22, X23, X24, X25, X26];
/// All allocatable GPRs in preference order (caller-saved first for leaf functions, then callee-saved).
const A64_ALL_GPRS_ORDER: [u8; 16] = [
    X0, X1, X2, X3, X9, X10, X11, X12, X19, X20, X21, X22, X23, X24, X25, X26,
];
const A64_CALLER_SAVED_MASK: u32 =
    (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 9) | (1 << 10) | (1 << 11) | (1 << 12);
const A64_CALLEE_SAVED_MASK: u32 =
    (1 << 19) | (1 << 20) | (1 << 21) | (1 << 22) | (1 << 23) | (1 << 24) | (1 << 25) | (1 << 26);
const A64_ALLOC_GPR_MASK: u32 = A64_CALLER_SAVED_MASK | A64_CALLEE_SAVED_MASK;
/// Allocatable scalar `d` / vector `v` register pool (`d4..=d27`, 24 registers; `d0..=d3` scratch).
const A64_ALLOC_FP_MASK: u32 = 0x0FFF_FFF0;

/// Condition codes for AArch64 `B.cond`, `CSEL`, `CSET`, `CSETM`, `FCSEL`.
const CC_EQ: u8 = 0x0;
const CC_NE: u8 = 0x1;
const CC_HS: u8 = 0x2; // unsigned >= (CS)
const CC_LO: u8 = 0x3; // unsigned <  (CC)
const CC_MI: u8 = 0x4; // N == 1 (negative / FP ordered <)
const CC_VS: u8 = 0x6; // V == 1 (signed overflow)
const CC_HI: u8 = 0x8; // unsigned >
const CC_LS: u8 = 0x9; // unsigned <=
const CC_GE: u8 = 0xA; // signed >= (or FP ordered >=)
const CC_LT: u8 = 0xB; // signed <  (or FP < or NaN)
const CC_GT: u8 = 0xC; // signed >  (or FP ordered >)
const CC_LE: u8 = 0xD; // signed <=

// =========================================================================
// Compact AArch64 Machine Code Emitter (`Arm64Asm`)
// =========================================================================

struct Arm64Asm {
    code: Vec<u8>,
    shared_lib_trap: bool,
    is_macos: bool,
    darwin_got_patches: Vec<(usize, DarwinSym)>,
    darwin_exit_calls: Vec<usize>,
    /// `(bl_pos, fetch_from_error_fn)`: `true` calls `darwin_neg_errno` (`*___error()`),
    /// `false` calls `darwin_translate_neg_errno_w0` (translates positive Darwin errno in `W0`).
    darwin_errno_calls: Vec<(usize, bool)>,
}

impl Arm64Asm {
    fn with_capacity(cap: usize) -> Self {
        Self {
            code: Vec::with_capacity(cap),
            shared_lib_trap: false,
            is_macos: false,
            darwin_got_patches: Vec::new(),
            darwin_exit_calls: Vec::new(),
            darwin_errno_calls: Vec::new(),
        }
    }

    #[inline]
    fn pos(&self) -> usize {
        self.code.len()
    }

    #[inline]
    fn emit(&mut self, word: u32) {
        self.code.extend_from_slice(&word.to_le_bytes());
    }

    #[inline]
    fn nop(&mut self) {
        self.emit(0xD503_201F);
    }

    #[inline]
    fn ret(&mut self) {
        self.emit(0xD65F_03C0);
    }

    #[inline]
    fn svc0(&mut self) {
        self.emit(0xD400_0001);
    }

    #[inline]
    fn br(&mut self, rn: u8) {
        self.emit(0xD61F_0000 | (u32::from(rn & 31) << 5));
    }

    #[inline]
    fn blr(&mut self, rn: u8) {
        self.emit(0xD63F_0000 | (u32::from(rn & 31) << 5));
    }

    /// Emits `B #0` placeholder and returns its byte offset for [`patch_b`].
    #[inline]
    fn b_placeholder(&mut self) -> usize {
        let p = self.pos();
        self.emit(0x1400_0000);
        p
    }

    /// Emits `BL #0` placeholder and returns its byte offset for [`patch_bl`].
    #[inline]
    fn bl_placeholder(&mut self) -> usize {
        let p = self.pos();
        self.emit(0x9400_0000);
        p
    }

    /// Emits `B.cond #0` placeholder and returns its byte offset for [`patch_b_cond`].
    #[inline]
    fn b_cond_placeholder(&mut self, cond: u8) -> usize {
        let p = self.pos();
        self.emit(0x5400_0000 | u32::from(cond & 15));
        p
    }

    /// Emits `CBZ Xt, #0` placeholder and returns its byte offset for [`patch_cbz`].
    #[inline]
    fn cbz_placeholder(&mut self, rt: u8) -> usize {
        let p = self.pos();
        self.emit(0xB400_0000 | u32::from(rt & 31));
        p
    }

    /// Emits `CBNZ Xt, #0` placeholder and returns its byte offset for [`patch_cbz`].
    #[inline]
    fn cbnz_placeholder(&mut self, rt: u8) -> usize {
        let p = self.pos();
        self.emit(0xB500_0000 | u32::from(rt & 31));
        p
    }

    /// Emits `B #imm26` directly to a known target byte offset.
    fn b_to(&mut self, target: usize) -> Result<(), AotError> {
        let p = self.b_placeholder();
        self.patch_b(p, target)
    }

    /// Emits `B.cond #imm19` directly to a known target byte offset.
    fn b_cond_to(&mut self, cond: u8, target: usize) -> Result<(), AotError> {
        let p = self.b_cond_placeholder(cond);
        self.patch_b_cond(p, target)
    }

    /// Emits `B.cond` with a small forward instruction offset (`insns` in `1..=65535`).
    #[inline]
    fn b_cond_insns(&mut self, cond: u8, insns: i32) {
        let imm19 = (insns as u32) & 0x7_FFFF;
        self.emit(0x5400_0000 | (imm19 << 5) | u32::from(cond & 15));
    }

    #[inline]
    fn cbz_insns(&mut self, rt: u8, insns: i32) {
        let imm19 = (insns as u32) & 0x7_FFFF;
        self.emit(0xB400_0000 | (imm19 << 5) | u32::from(rt & 31));
    }

    #[inline]
    fn cbnz_insns(&mut self, rt: u8, insns: i32) {
        let imm19 = (insns as u32) & 0x7_FFFF;
        self.emit(0xB500_0000 | (imm19 << 5) | u32::from(rt & 31));
    }

    #[inline]
    fn cbz_w_placeholder(&mut self, rt: u8) -> usize {
        let p = self.pos();
        self.emit(0x3400_0000 | u32::from(rt & 31));
        p
    }

    #[inline]
    fn cbnz_w_placeholder(&mut self, rt: u8) -> usize {
        let p = self.pos();
        self.emit(0x3500_0000 | u32::from(rt & 31));
        p
    }

    fn patch_b(&mut self, patch_pos: usize, target_pos: usize) -> Result<(), AotError> {
        patch_b_in_buf(&mut self.code, patch_pos, target_pos)
    }

    fn patch_b_cond(&mut self, patch_pos: usize, target_pos: usize) -> Result<(), AotError> {
        patch_b_cond_in_buf(&mut self.code, patch_pos, target_pos)
    }

    /// Emits `ADRP Xd, #0; ADD Xd, Xd, #0` placeholder pair and returns byte offset of `ADRP`.
    #[inline]
    fn adrp_add_placeholder(&mut self, rd: u8) -> usize {
        let p = self.pos();
        self.emit(0x9000_0000 | u32::from(rd & 31));
        self.emit(0x9100_0000 | (u32::from(rd & 31) << 5) | u32::from(rd & 31));
        p
    }

    // ---- Move / Immediate ----

    #[inline]
    fn movz(&mut self, rd: u8, imm16: u16, hw: u8) {
        self.emit(
            0xD280_0000 | (u32::from(hw & 3) << 21) | (u32::from(imm16) << 5) | u32::from(rd & 31),
        );
    }

    #[inline]
    fn movn(&mut self, rd: u8, imm16: u16, hw: u8) {
        self.emit(
            0x9280_0000 | (u32::from(hw & 3) << 21) | (u32::from(imm16) << 5) | u32::from(rd & 31),
        );
    }

    #[inline]
    fn movk(&mut self, rd: u8, imm16: u16, hw: u8) {
        self.emit(
            0xF280_0000 | (u32::from(hw & 3) << 21) | (u32::from(imm16) << 5) | u32::from(rd & 31),
        );
    }

    /// Materializes an arbitrary 64-bit constant into `rd` in 1..=4 instructions.
    fn mov_imm64(&mut self, rd: u8, val: u64) {
        if val == 0 {
            self.movz(rd, 0, 0);
            return;
        }
        let inv = !val;
        for hw in 0..4u8 {
            let shift = u32::from(hw) * 16;
            if (inv & !(0xFFFF_u64 << shift)) == 0 {
                let chunk = ((inv >> shift) & 0xFFFF) as u16;
                self.movn(rd, chunk, hw);
                return;
            }
        }
        let mut first = true;
        for hw in 0..4u8 {
            let chunk = ((val >> (u32::from(hw) * 16)) & 0xFFFF) as u16;
            if chunk != 0 {
                if first {
                    self.movz(rd, chunk, hw);
                    first = false;
                } else {
                    self.movk(rd, chunk, hw);
                }
            }
        }
    }

    /// `MOV Xd, Xm` (`ORR Xd, XZR, Xm`) — must NOT be used with `SP`.
    #[inline]
    fn mov_x(&mut self, rd: u8, rm: u8) {
        if rd != rm {
            self.emit(0xAA00_03E0 | (u32::from(rm & 31) << 16) | u32::from(rd & 31));
        }
    }

    /// `MOV Wd, Wm` (zero-extends 32-bit to 64-bit).
    #[inline]
    fn mov_w(&mut self, rd: u8, rm: u8) {
        self.emit(0x2A00_03E0 | (u32::from(rm & 31) << 16) | u32::from(rd & 31));
    }

    /// `MOV Xd, SP` (`ADD Xd, SP, #0`).
    #[inline]
    fn mov_from_sp(&mut self, rd: u8) {
        self.emit(0x9100_03E0 | u32::from(rd & 31));
    }

    /// `MOV SP, Xn` (`ADD SP, Xn, #0`).
    #[inline]
    fn mov_to_sp(&mut self, rn: u8) {
        self.emit(0x9100_001F | (u32::from(rn & 31) << 5));
    }

    // ---- Integer Arithmetic & Bitwise ----

    /// `ADD Xd, Xn, #imm12` (valid with `SP`).
    #[inline]
    fn add_imm(&mut self, rd: u8, rn: u8, imm12: u16) {
        self.emit(
            0x9100_0000
                | (u32::from(imm12 & 0xFFF) << 10)
                | (u32::from(rn & 31) << 5)
                | u32::from(rd & 31),
        );
    }

    /// `ADD Xd, Xn, #imm12, LSL #12` (valid with `SP`).
    #[inline]
    fn add_imm_lsl12(&mut self, rd: u8, rn: u8, imm12: u16) {
        self.emit(
            0x9140_0000
                | (u32::from(imm12 & 0xFFF) << 10)
                | (u32::from(rn & 31) << 5)
                | u32::from(rd & 31),
        );
    }

    /// `SUB Xd, Xn, #imm12` (valid with `SP`).
    #[inline]
    fn sub_imm(&mut self, rd: u8, rn: u8, imm12: u16) {
        self.emit(
            0xD100_0000
                | (u32::from(imm12 & 0xFFF) << 10)
                | (u32::from(rn & 31) << 5)
                | u32::from(rd & 31),
        );
    }

    /// `SUB Xd, Xn, #imm12, LSL #12` (valid with `SP`).
    #[inline]
    fn sub_imm_lsl12(&mut self, rd: u8, rn: u8, imm12: u16) {
        self.emit(
            0xD140_0000
                | (u32::from(imm12 & 0xFFF) << 10)
                | (u32::from(rn & 31) << 5)
                | u32::from(rd & 31),
        );
    }

    /// Adjusts `SP` downward by `bytes` (must be a multiple of 16).
    fn sub_sp(&mut self, bytes: u32) {
        if bytes == 0 {
            return;
        }
        let lo = (bytes & 0xFFF) as u16;
        let hi = bytes >> 12;
        if hi == 0 {
            self.sub_imm(SP, SP, lo);
        } else if hi <= 0xFFF {
            self.sub_imm_lsl12(SP, SP, hi as u16);
            if lo != 0 {
                self.sub_imm(SP, SP, lo);
            }
        } else {
            self.mov_imm64(X16, u64::from(bytes));
            // SUB SP, SP, X16 (extended register: UXTX = 011)
            self.emit(0xCB20_63FF | (u32::from(X16) << 16));
        }
    }

    /// Adjusts `SP` upward by `bytes` (must be a multiple of 16).
    fn add_sp(&mut self, bytes: u32) {
        if bytes == 0 {
            return;
        }
        let lo = (bytes & 0xFFF) as u16;
        let hi = bytes >> 12;
        if hi == 0 {
            self.add_imm(SP, SP, lo);
        } else if hi <= 0xFFF {
            self.add_imm_lsl12(SP, SP, hi as u16);
            if lo != 0 {
                self.add_imm(SP, SP, lo);
            }
        } else {
            self.mov_imm64(X16, u64::from(bytes));
            // ADD SP, SP, X16 (extended register: UXTX = 011)
            self.emit(0x8B20_63FF | (u32::from(X16) << 16));
        }
    }

    /// `CMN Xn, #imm12` (`ADDS XZR, Xn, #imm12`).
    #[inline]
    fn cmn_imm(&mut self, rn: u8, imm12: u16) {
        self.emit(0xB100_001F | (u32::from(imm12 & 0xFFF) << 10) | (u32::from(rn & 31) << 5));
    }

    /// `CMP Xn, #imm12` (`SUBS XZR, Xn, #imm12`).
    #[inline]
    fn cmp_imm(&mut self, rn: u8, imm12: u16) {
        self.emit(0xF100_001F | (u32::from(imm12 & 0xFFF) << 10) | (u32::from(rn & 31) << 5));
    }

    #[inline]
    fn add_x(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(
            0x8B00_0000
                | (u32::from(rm & 31) << 16)
                | (u32::from(rn & 31) << 5)
                | u32::from(rd & 31),
        );
    }

    /// `ADD Xd, Xn, Xm, LSL #sh` (`0..=63`).
    #[inline]
    fn add_x_lsl(&mut self, rd: u8, rn: u8, rm: u8, sh: u8) {
        self.emit(
            0x8B00_0000
                | (u32::from(rm & 31) << 16)
                | (u32::from(sh & 63) << 10)
                | (u32::from(rn & 31) << 5)
                | u32::from(rd & 31),
        );
    }

    #[inline]
    fn sub_x(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(
            0xCB00_0000
                | (u32::from(rm & 31) << 16)
                | (u32::from(rn & 31) << 5)
                | u32::from(rd & 31),
        );
    }

    #[inline]
    fn subs_x(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(
            0xEB00_0000
                | (u32::from(rm & 31) << 16)
                | (u32::from(rn & 31) << 5)
                | u32::from(rd & 31),
        );
    }

    #[inline]
    fn cmp_x(&mut self, rn: u8, rm: u8) {
        self.subs_x(XZR, rn, rm);
    }

    #[inline]
    fn adds_x(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(
            0xAB00_0000
                | (u32::from(rm & 31) << 16)
                | (u32::from(rn & 31) << 5)
                | u32::from(rd & 31),
        );
    }

    #[inline]
    fn tst_x(&mut self, rn: u8, rm: u8) {
        self.emit(0xEA00_001F | (u32::from(rm & 31) << 16) | (u32::from(rn & 31) << 5));
    }

    #[inline]
    fn bic_x(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(
            0x8A20_0000
                | (u32::from(rm & 31) << 16)
                | (u32::from(rn & 31) << 5)
                | u32::from(rd & 31),
        );
    }

    /// `ORR Xd, Xn, #(1 << bit)` (`0..=63`).
    #[inline]
    fn orr_x_imm_bit(&mut self, rd: u8, rn: u8, bit: u8) {
        let immr = u32::from(64u8.wrapping_sub(bit) & 63);
        self.emit(0xB240_0000 | (immr << 16) | (u32::from(rn & 31) << 5) | u32::from(rd & 31));
    }

    /// `SXTW Xd, Wn` (`SBFM Xd, Xn, #0, #31`).
    #[inline]
    fn sxtw(&mut self, rd: u8, rn: u8) {
        self.emit(0x9340_7C00 | (u32::from(rn & 31) << 5) | u32::from(rd & 31));
    }

    /// 32-bit `ADD Wd, Wn, #imm12`.
    #[inline]
    fn add_w_imm(&mut self, rd: u8, rn: u8, imm12: u16) {
        self.emit(
            0x1100_0000
                | (u32::from(imm12 & 0xFFF) << 10)
                | (u32::from(rn & 31) << 5)
                | u32::from(rd & 31),
        );
    }

    /// 32-bit `SUB Wd, Wn, #imm12`.
    #[inline]
    fn sub_w_imm(&mut self, rd: u8, rn: u8, imm12: u16) {
        self.emit(
            0x5100_0000
                | (u32::from(imm12 & 0xFFF) << 10)
                | (u32::from(rn & 31) << 5)
                | u32::from(rd & 31),
        );
    }

    /// 32-bit `CMP Wn, #imm12`.
    #[inline]
    fn cmp_w_imm(&mut self, rn: u8, imm12: u16) {
        self.emit(0x7100_001F | (u32::from(imm12 & 0xFFF) << 10) | (u32::from(rn & 31) << 5));
    }

    /// 32-bit `CMP Wn, Wm`.
    #[inline]
    fn cmp_w(&mut self, rn: u8, rm: u8) {
        self.emit(0x6B00_001F | (u32::from(rm & 31) << 16) | (u32::from(rn & 31) << 5));
    }

    /// 32-bit `AND Wd, Wn, #((1 << bits) - 1)` for `bits` in `1..=31`.
    #[inline]
    fn and_w_low_bits(&mut self, rd: u8, rn: u8, bits: u8) {
        let imms = u32::from(bits.saturating_sub(1) & 31);
        self.emit(0x1200_0000 | (imms << 10) | (u32::from(rn & 31) << 5) | u32::from(rd & 31));
    }

    /// 32-bit `CSEL Wd, Wn, Wm, cond`.
    #[inline]
    fn csel_w(&mut self, rd: u8, rn: u8, rm: u8, cond: u8) {
        self.emit(
            0x1A80_0000
                | (u32::from(rm & 31) << 16)
                | (u32::from(cond & 15) << 12)
                | (u32::from(rn & 31) << 5)
                | u32::from(rd & 31),
        );
    }

    #[inline]
    fn neg_x(&mut self, rd: u8, rm: u8) {
        self.sub_x(rd, XZR, rm);
    }

    #[inline]
    fn mul_x(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(
            0x9B00_7C00
                | (u32::from(rm & 31) << 16)
                | (u32::from(rn & 31) << 5)
                | u32::from(rd & 31),
        );
    }

    /// `MSUB Xd, Xn, Xm, Xa` (`Xd = Xa - Xn * Xm`).
    #[inline]
    fn msub_x(&mut self, rd: u8, rn: u8, rm: u8, ra: u8) {
        self.emit(
            0x9B00_8000
                | (u32::from(rm & 31) << 16)
                | (u32::from(ra & 31) << 10)
                | (u32::from(rn & 31) << 5)
                | u32::from(rd & 31),
        );
    }

    #[inline]
    fn sdiv_x(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(
            0x9AC0_0C00
                | (u32::from(rm & 31) << 16)
                | (u32::from(rn & 31) << 5)
                | u32::from(rd & 31),
        );
    }

    #[inline]
    fn udiv_x(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(
            0x9AC0_0800
                | (u32::from(rm & 31) << 16)
                | (u32::from(rn & 31) << 5)
                | u32::from(rd & 31),
        );
    }

    #[inline]
    fn and_x(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(
            0x8A00_0000
                | (u32::from(rm & 31) << 16)
                | (u32::from(rn & 31) << 5)
                | u32::from(rd & 31),
        );
    }

    #[inline]
    fn orr_x(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(
            0xAA00_0000
                | (u32::from(rm & 31) << 16)
                | (u32::from(rn & 31) << 5)
                | u32::from(rd & 31),
        );
    }

    #[inline]
    fn orr_x_lsl(&mut self, rd: u8, rn: u8, rm: u8, sh: u8) {
        self.emit(
            0xAA00_0000
                | (u32::from(rm & 31) << 16)
                | (u32::from(sh & 63) << 10)
                | (u32::from(rn & 31) << 5)
                | u32::from(rd & 31),
        );
    }

    #[inline]
    fn eor_x(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(
            0xCA00_0000
                | (u32::from(rm & 31) << 16)
                | (u32::from(rn & 31) << 5)
                | u32::from(rd & 31),
        );
    }

    /// `AND Xd, Xn, #((1 << bits) - 1)` for `bits` in `1..=63` (e.g. `1 -> #1`, `8 -> #0xFF`, `32 -> #0xFFFF_FFFF`).
    #[inline]
    fn and_low_bits(&mut self, rd: u8, rn: u8, bits: u8) {
        let imms = u32::from(bits.saturating_sub(1) & 63);
        self.emit(0x9240_0000 | (imms << 10) | (u32::from(rn & 31) << 5) | u32::from(rd & 31));
    }

    /// `ROR Wd, Wn, #shift` (`EXTR Wd, Wn, Wn, #shift`); clears bits `32..64` of `Xd`.
    #[inline]
    fn ror_w_imm(&mut self, rd: u8, rn: u8, shift: u8) {
        let rn_bits = u32::from(rn & 31);
        self.emit(
            0x1380_0000
                | (rn_bits << 16)
                | (u32::from(shift & 31) << 10)
                | (rn_bits << 5)
                | u32::from(rd & 31),
        );
    }

    /// `LSR Wd, Wn, #shift` (`UBFM Wd, Wn, #shift, #31`); clears bits `32..64` of `Xd`.
    #[inline]
    fn lsr_w_imm(&mut self, rd: u8, rn: u8, shift: u8) {
        self.emit(
            0x5300_7C00
                | (u32::from(shift & 31) << 16)
                | (u32::from(rn & 31) << 5)
                | u32::from(rd & 31),
        );
    }

    /// `ADD Wd, Wn, Wm` (32-bit add; clears bits `32..64` of `Xd`).
    #[inline]
    fn add_w(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(
            0x0B00_0000
                | (u32::from(rm & 31) << 16)
                | (u32::from(rn & 31) << 5)
                | u32::from(rd & 31),
        );
    }

    /// `AND Wd, Wn, Wm` (32-bit bitwise AND; clears bits `32..64` of `Xd`).
    #[inline]
    fn and_w(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(
            0x0A00_0000
                | (u32::from(rm & 31) << 16)
                | (u32::from(rn & 31) << 5)
                | u32::from(rd & 31),
        );
    }

    /// `EOR Wd, Wn, Wm` (32-bit bitwise XOR; clears bits `32..64` of `Xd`).
    #[inline]
    fn eor_w(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(
            0x4A00_0000
                | (u32::from(rm & 31) << 16)
                | (u32::from(rn & 31) << 5)
                | u32::from(rd & 31),
        );
    }

    /// `LDR Wt, [Xn], #8` (post-index 32-bit zero-extending load, advancing `Xn` by 8).
    #[inline]
    fn ldr_w_post8(&mut self, wt: u8, rn: u8) {
        self.emit(0xB840_8400 | (u32::from(rn & 31) << 5) | u32::from(wt & 31));
    }

    /// `LDR Wt, [Xn, Xm, LSL #2]` (32-bit zero-extending indexed load; `Xn = SP` supported).
    #[inline]
    fn ldr_w_reg_lsl2(&mut self, wt: u8, rn: u8, rm: u8) {
        self.emit(
            0xB860_7800
                | (u32::from(rm & 31) << 16)
                | (u32::from(rn & 31) << 5)
                | u32::from(wt & 31),
        );
    }

    /// `STR Wt, [Xn, Xm, LSL #2]` (32-bit indexed store; `Xn = SP` supported).
    #[inline]
    fn str_w_reg_lsl2(&mut self, wt: u8, rn: u8, rm: u8) {
        self.emit(
            0xB820_7800
                | (u32::from(rm & 31) << 16)
                | (u32::from(rn & 31) << 5)
                | u32::from(wt & 31),
        );
    }

    /// `ADD Vd.4S, Vn.4S, Vm.4S` (4x32-bit lane wrapping vector add).
    #[inline]
    fn add_v4s(&mut self, vd: u8, vn: u8, vm: u8) {
        self.emit(
            0x4EA0_8400
                | (u32::from(vm & 31) << 16)
                | (u32::from(vn & 31) << 5)
                | u32::from(vd & 31),
        );
    }

    /// `INS Vd.S[lane], Wn` (insert 32-bit GPR into vector lane `0..4`).
    #[inline]
    fn ins_vs_w(&mut self, vd: u8, lane: u8, wn: u8) {
        let imm5 = u32::from(((lane & 3) << 3) | 4);
        self.emit(0x4E00_1C00 | (imm5 << 16) | (u32::from(wn & 31) << 5) | u32::from(vd & 31));
    }

    /// `UMOV Wd, Vn.S[lane]` (extract 32-bit vector lane `0..4` zero-extended into `Xd`).
    #[inline]
    fn umov_w_vs(&mut self, wd: u8, vn: u8, lane: u8) {
        let imm5 = u32::from(((lane & 3) << 3) | 4);
        self.emit(0x0E00_3C00 | (imm5 << 16) | (u32::from(vn & 31) << 5) | u32::from(wd & 31));
    }

    /// `SHA256H Qd, Qn, Vm.4S` (ARMv8 Crypto SHA-256 hash update part 1).
    #[inline]
    fn sha256h(&mut self, qd: u8, qn: u8, vm: u8) {
        self.emit(
            0x5E00_4000
                | (u32::from(vm & 31) << 16)
                | (u32::from(qn & 31) << 5)
                | u32::from(qd & 31),
        );
    }

    /// `SHA256H2 Qd, Qn, Vm.4S` (ARMv8 Crypto SHA-256 hash update part 2).
    #[inline]
    fn sha256h2(&mut self, qd: u8, qn: u8, vm: u8) {
        self.emit(
            0x5E00_5000
                | (u32::from(vm & 31) << 16)
                | (u32::from(qn & 31) << 5)
                | u32::from(qd & 31),
        );
    }

    /// `SHA256SU0 Vd.4S, Vn.4S` (ARMv8 Crypto SHA-256 schedule update 0).
    #[inline]
    fn sha256su0(&mut self, vd: u8, vn: u8) {
        self.emit(0x5E28_2800 | (u32::from(vn & 31) << 5) | u32::from(vd & 31));
    }

    /// `SHA256SU1 Vd.4S, Vn.4S, Vm.4S` (ARMv8 Crypto SHA-256 schedule update 1).
    #[inline]
    fn sha256su1(&mut self, vd: u8, vn: u8, vm: u8) {
        self.emit(
            0x5E00_6000
                | (u32::from(vm & 31) << 16)
                | (u32::from(vn & 31) << 5)
                | u32::from(vd & 31),
        );
    }

    /// `AND Xd, Xn, #-4096` (`~0xFFF`).
    #[inline]
    fn and_neg4096(&mut self, rd: u8, rn: u8) {
        self.emit(0x9274_CC00 | (u32::from(rn & 31) << 5) | u32::from(rd & 31));
    }

    /// `AND Xd, Xn, #-16384` (`~0x3FFF`, 16 KiB Apple Silicon VM page mask).
    #[inline]
    fn and_neg16384(&mut self, rd: u8, rn: u8) {
        self.emit(0x9272_C400 | (u32::from(rn & 31) << 5) | u32::from(rd & 31));
    }

    /// Aligns `reg` up to VM page size (`16384` on macOS, `4096` on Linux), clobbering `tmp`.
    fn align_up_vm_page(&mut self, reg: u8, tmp: u8) {
        if self.is_macos {
            self.movz(tmp, (MACOS_VM_PAGE_SIZE - 1) as u16, 0);
            self.add_x(reg, reg, tmp);
            self.and_neg16384(reg, reg);
        } else {
            self.add_imm(reg, reg, 4095);
            self.and_neg4096(reg, reg);
        }
    }

    /// `AND Xd, Xn, #-16` (`~0xF`).
    #[inline]
    fn and_neg16(&mut self, rd: u8, rn: u8) {
        self.emit(0x927C_EC00 | (u32::from(rn & 31) << 5) | u32::from(rd & 31));
    }

    /// `EOR Xd, Xn, #1`.
    #[inline]
    fn eor_imm1(&mut self, rd: u8, rn: u8) {
        self.emit(0xD240_0000 | (u32::from(rn & 31) << 5) | u32::from(rd & 31));
    }

    /// `TST Xn, #(1 << bit)` (`0..=63`).
    #[inline]
    fn tst_bit(&mut self, rn: u8, bit: u8) {
        let immr = u32::from(64u8.wrapping_sub(bit) & 63);
        self.emit(0xF240_001F | (immr << 16) | (u32::from(rn & 31) << 5));
    }

    #[inline]
    fn lsl_imm(&mut self, rd: u8, rn: u8, shift: u8) {
        let s = shift & 63;
        if s == 0 {
            self.mov_x(rd, rn);
            return;
        }
        let immr = u32::from((64 - s) & 63);
        let imms = u32::from((63 - s) & 63);
        self.emit(
            0xD340_0000
                | (immr << 16)
                | (imms << 10)
                | (u32::from(rn & 31) << 5)
                | u32::from(rd & 31),
        );
    }

    #[inline]
    fn lsr_imm(&mut self, rd: u8, rn: u8, shift: u8) {
        let s = shift & 63;
        if s == 0 {
            self.mov_x(rd, rn);
            return;
        }
        self.emit(
            0xD340_FC00 | (u32::from(s) << 16) | (u32::from(rn & 31) << 5) | u32::from(rd & 31),
        );
    }

    #[inline]
    fn asr_imm(&mut self, rd: u8, rn: u8, shift: u8) {
        let s = shift & 63;
        if s == 0 {
            self.mov_x(rd, rn);
            return;
        }
        self.emit(
            0x9340_FC00 | (u32::from(s) << 16) | (u32::from(rn & 31) << 5) | u32::from(rd & 31),
        );
    }

    #[inline]
    fn lslv_x(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(
            0x9AC0_2000
                | (u32::from(rm & 31) << 16)
                | (u32::from(rn & 31) << 5)
                | u32::from(rd & 31),
        );
    }

    #[inline]
    fn lsrv_x(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(
            0x9AC0_2400
                | (u32::from(rm & 31) << 16)
                | (u32::from(rn & 31) << 5)
                | u32::from(rd & 31),
        );
    }

    #[inline]
    fn asrv_x(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit(
            0x9AC0_2800
                | (u32::from(rm & 31) << 16)
                | (u32::from(rn & 31) << 5)
                | u32::from(rd & 31),
        );
    }

    /// `RBIT Xd, Xn` (reverse bit order across all 64 bits).
    #[inline]
    fn rbit_x(&mut self, rd: u8, rn: u8) {
        self.emit(0xDAC0_0000 | (u32::from(rn & 31) << 5) | u32::from(rd & 31));
    }

    /// `CLZ Xd, Xn` (count leading zero bits in 64-bit register).
    #[inline]
    fn clz_x(&mut self, rd: u8, rn: u8) {
        self.emit(0xDAC0_1000 | (u32::from(rn & 31) << 5) | u32::from(rd & 31));
    }

    #[inline]
    fn csel_x(&mut self, rd: u8, rn: u8, rm: u8, cond: u8) {
        self.emit(
            0x9A80_0000
                | (u32::from(rm & 31) << 16)
                | (u32::from(cond & 15) << 12)
                | (u32::from(rn & 31) << 5)
                | u32::from(rd & 31),
        );
    }

    /// `CSET Xd, cond` (sets `1` if `cond`, else `0`).
    #[inline]
    fn cset_x(&mut self, rd: u8, cond: u8) {
        self.emit(0x9A9F_07E0 | (u32::from((cond ^ 1) & 15) << 12) | u32::from(rd & 31));
    }

    /// `CSETM Xd, cond` (sets `0xFFFF_FFFF_FFFF_FFFF` if `cond`, else `0`).
    #[inline]
    fn csetm_x(&mut self, rd: u8, cond: u8) {
        self.emit(0xDA9F_03E0 | (u32::from((cond ^ 1) & 15) << 12) | u32::from(rd & 31));
    }

    // ---- Loads / Stores (GPR & FP/NEON) ----

    /// `STP Xt1, Xt2, [SP, #imm7*8]!` (pre-index; `imm_bytes` must be multiple of 8 in `-512..=504`).
    #[inline]
    fn stp_pre(&mut self, rt1: u8, rt2: u8, rn: u8, imm_bytes: i32) {
        let imm7 = ((imm_bytes / 8) as u32) & 0x7F;
        self.emit(
            0xA980_0000
                | (imm7 << 15)
                | (u32::from(rt2 & 31) << 10)
                | (u32::from(rn & 31) << 5)
                | u32::from(rt1 & 31),
        );
    }

    /// `STP Xt1, Xt2, [Xn], #imm7*8` (post-index; `imm_bytes` must be multiple of 8 in `-512..=504`).
    #[inline]
    fn stp_post(&mut self, rt1: u8, rt2: u8, rn: u8, imm_bytes: i32) {
        let imm7 = ((imm_bytes / 8) as u32) & 0x7F;
        self.emit(
            0xA880_0000
                | (imm7 << 15)
                | (u32::from(rt2 & 31) << 10)
                | (u32::from(rn & 31) << 5)
                | u32::from(rt1 & 31),
        );
    }

    /// `LDP Xt1, Xt2, [SP], #imm7*8` (post-index).
    #[inline]
    fn ldp_post(&mut self, rt1: u8, rt2: u8, rn: u8, imm_bytes: i32) {
        let imm7 = ((imm_bytes / 8) as u32) & 0x7F;
        self.emit(
            0xA8C0_0000
                | (imm7 << 15)
                | (u32::from(rt2 & 31) << 10)
                | (u32::from(rn & 31) << 5)
                | u32::from(rt1 & 31),
        );
    }

    /// `STP Qt1, Qt2, [SP, #imm7*16]!` (pre-index for 128-bit NEON regs).
    #[inline]
    fn stp_q_pre(&mut self, qt1: u8, qt2: u8, rn: u8, imm_bytes: i32) {
        let imm7 = ((imm_bytes / 16) as u32) & 0x7F;
        self.emit(
            0xAD80_0000
                | (imm7 << 15)
                | (u32::from(qt2 & 31) << 10)
                | (u32::from(rn & 31) << 5)
                | u32::from(qt1 & 31),
        );
    }

    /// `LDP Qt1, Qt2, [SP], #imm7*16` (post-index for 128-bit NEON regs).
    #[inline]
    fn ldp_q_post(&mut self, qt1: u8, qt2: u8, rn: u8, imm_bytes: i32) {
        let imm7 = ((imm_bytes / 16) as u32) & 0x7F;
        self.emit(
            0xACC0_0000
                | (imm7 << 15)
                | (u32::from(qt2 & 31) << 10)
                | (u32::from(rn & 31) << 5)
                | u32::from(qt1 & 31),
        );
    }

    /// `LDR Xt, [Xn, #off]` where `off` is any non-negative multiple of 8 (uses `x14` if > 32760).
    fn ldr_x_uoff(&mut self, rt: u8, rn: u8, off: u32) {
        if off.is_multiple_of(8) && (off / 8) <= 0xFFF {
            let imm12 = off / 8;
            self.emit(0xF940_0000 | (imm12 << 10) | (u32::from(rn & 31) << 5) | u32::from(rt & 31));
        } else {
            self.addr_uoff(X14, rn, off);
            self.emit(0xF940_0000 | (u32::from(X14) << 5) | u32::from(rt & 31));
        }
    }

    /// `STR Xt, [Xn, #off]` where `off` is any non-negative multiple of 8 (uses `x14` if > 32760).
    fn str_x_uoff(&mut self, rt: u8, rn: u8, off: u32) {
        if off.is_multiple_of(8) && (off / 8) <= 0xFFF {
            let imm12 = off / 8;
            self.emit(0xF900_0000 | (imm12 << 10) | (u32::from(rn & 31) << 5) | u32::from(rt & 31));
        } else {
            self.addr_uoff(X14, rn, off);
            self.emit(0xF900_0000 | (u32::from(X14) << 5) | u32::from(rt & 31));
        }
    }

    /// `LDR Dt, [Xn, #off]` where `off` is any non-negative multiple of 8.
    fn ldr_d_uoff(&mut self, dt: u8, rn: u8, off: u32) {
        if off.is_multiple_of(8) && (off / 8) <= 0xFFF {
            let imm12 = off / 8;
            self.emit(0xFD40_0000 | (imm12 << 10) | (u32::from(rn & 31) << 5) | u32::from(dt & 31));
        } else {
            self.addr_uoff(X14, rn, off);
            self.emit(0xFD40_0000 | (u32::from(X14) << 5) | u32::from(dt & 31));
        }
    }

    /// `STR Dt, [Xn, #off]` where `off` is any non-negative multiple of 8.
    fn str_d_uoff(&mut self, dt: u8, rn: u8, off: u32) {
        if off.is_multiple_of(8) && (off / 8) <= 0xFFF {
            let imm12 = off / 8;
            self.emit(0xFD00_0000 | (imm12 << 10) | (u32::from(rn & 31) << 5) | u32::from(dt & 31));
        } else {
            self.addr_uoff(X14, rn, off);
            self.emit(0xFD00_0000 | (u32::from(X14) << 5) | u32::from(dt & 31));
        }
    }

    /// `LDR Qt, [Xn, #off]` where `off` is any non-negative multiple of 16.
    fn ldr_q_uoff(&mut self, qt: u8, rn: u8, off: u32) {
        if off.is_multiple_of(16) && (off / 16) <= 0xFFF {
            let imm12 = off / 16;
            self.emit(0x3DC0_0000 | (imm12 << 10) | (u32::from(rn & 31) << 5) | u32::from(qt & 31));
        } else {
            self.addr_uoff(X14, rn, off);
            self.emit(0x3DC0_0000 | (u32::from(X14) << 5) | u32::from(qt & 31));
        }
    }

    /// `STR Qt, [Xn, #off]` where `off` is any non-negative multiple of 16.
    fn str_q_uoff(&mut self, qt: u8, rn: u8, off: u32) {
        if off.is_multiple_of(16) && (off / 16) <= 0xFFF {
            let imm12 = off / 16;
            self.emit(0x3D80_0000 | (imm12 << 10) | (u32::from(rn & 31) << 5) | u32::from(qt & 31));
        } else {
            self.addr_uoff(X14, rn, off);
            self.emit(0x3D80_0000 | (u32::from(X14) << 5) | u32::from(qt & 31));
        }
    }

    /// Computes `dst = rn + off` (valid when `rn == SP`, never clobbers `dst` unless `dst == rn`).
    fn addr_uoff(&mut self, dst: u8, rn: u8, off: u32) {
        if off == 0 {
            if rn == SP {
                self.mov_from_sp(dst);
            } else {
                self.mov_x(dst, rn);
            }
            return;
        }
        let lo = (off & 0xFFF) as u16;
        let hi = off >> 12;
        if hi == 0 {
            self.add_imm(dst, rn, lo);
        } else if hi <= 0xFFF {
            self.add_imm_lsl12(dst, rn, hi as u16);
            if lo != 0 {
                self.add_imm(dst, dst, lo);
            }
        } else {
            let tmp = if dst == rn { X17 } else { dst };
            self.mov_imm64(tmp, u64::from(off));
            if rn == SP {
                // ADD Xd, SP, Xm (UXTX)
                self.emit(0x8B20_63E0 | (u32::from(tmp) << 16) | u32::from(dst & 31));
            } else {
                self.add_x(dst, rn, tmp);
            }
        }
    }

    #[inline]
    fn ldr_x_reg_lsl3(&mut self, rt: u8, rn: u8, rm: u8) {
        self.emit(
            0xF860_7800
                | (u32::from(rm & 31) << 16)
                | (u32::from(rn & 31) << 5)
                | u32::from(rt & 31),
        );
    }

    #[inline]
    fn str_x_reg_lsl3(&mut self, rt: u8, rn: u8, rm: u8) {
        self.emit(
            0xF820_7800
                | (u32::from(rm & 31) << 16)
                | (u32::from(rn & 31) << 5)
                | u32::from(rt & 31),
        );
    }

    /// `LDR Xt, [Xn, Xm]` (unscaled byte offset).
    #[inline]
    fn ldr_x_reg(&mut self, rt: u8, rn: u8, rm: u8) {
        self.emit(
            0xF860_6800
                | (u32::from(rm & 31) << 16)
                | (u32::from(rn & 31) << 5)
                | u32::from(rt & 31),
        );
    }

    /// `LDRSW Xt, [Xn, Xm, LSL #2]` (sign-extending 32-bit table entry load).
    #[inline]
    fn ldrsw_reg_lsl2(&mut self, rt: u8, rn: u8, rm: u8) {
        self.emit(
            0xB8A0_7800
                | (u32::from(rm & 31) << 16)
                | (u32::from(rn & 31) << 5)
                | u32::from(rt & 31),
        );
    }

    #[inline]
    fn ldrb_reg(&mut self, rt: u8, rn: u8, rm: u8) {
        self.emit(
            0x3860_6800
                | (u32::from(rm & 31) << 16)
                | (u32::from(rn & 31) << 5)
                | u32::from(rt & 31),
        );
    }

    #[inline]
    fn strb_reg(&mut self, rt: u8, rn: u8, rm: u8) {
        self.emit(
            0x3820_6800
                | (u32::from(rm & 31) << 16)
                | (u32::from(rn & 31) << 5)
                | u32::from(rt & 31),
        );
    }

    #[inline]
    fn ldrh_reg(&mut self, rt: u8, rn: u8, rm: u8) {
        self.emit(
            0x7860_6800
                | (u32::from(rm & 31) << 16)
                | (u32::from(rn & 31) << 5)
                | u32::from(rt & 31),
        );
    }

    #[inline]
    fn strh_reg(&mut self, rt: u8, rn: u8, rm: u8) {
        self.emit(
            0x7820_6800
                | (u32::from(rm & 31) << 16)
                | (u32::from(rn & 31) << 5)
                | u32::from(rt & 31),
        );
    }

    #[inline]
    fn ldr_d_reg_lsl3(&mut self, dt: u8, rn: u8, rm: u8) {
        self.emit(
            0xFC60_7800
                | (u32::from(rm & 31) << 16)
                | (u32::from(rn & 31) << 5)
                | u32::from(dt & 31),
        );
    }

    #[inline]
    fn str_d_reg_lsl3(&mut self, dt: u8, rn: u8, rm: u8) {
        self.emit(
            0xFC20_7800
                | (u32::from(rm & 31) << 16)
                | (u32::from(rn & 31) << 5)
                | u32::from(dt & 31),
        );
    }

    /// `STR XZR, [Xn], #8` (post-index zero store).
    #[inline]
    fn str_xzr_post8(&mut self, rn: u8) {
        self.emit(0xF800_841F | (u32::from(rn & 31) << 5));
    }

    /// `STRB WZR, [Xn], #1` (post-index zero byte store).
    #[inline]
    fn strb_wzr_post1(&mut self, rn: u8) {
        self.emit(0x3800_141F | (u32::from(rn & 31) << 5));
    }

    /// `LDR Wt, [Xn, #off]` (32-bit zero-extending load, `off` multiple of 4).
    fn ldr_w_uoff(&mut self, wt: u8, rn: u8, off: u32) {
        if off.is_multiple_of(4) && (off / 4) <= 0xFFF {
            let imm12 = off / 4;
            self.emit(0xB940_0000 | (imm12 << 10) | (u32::from(rn & 31) << 5) | u32::from(wt & 31));
        } else {
            self.addr_uoff(X14, rn, off);
            self.emit(0xB940_0000 | (u32::from(X14) << 5) | u32::from(wt & 31));
        }
    }

    /// `STR Wt, [Xn, #off]` (32-bit store, `off` multiple of 4).
    fn str_w_uoff(&mut self, wt: u8, rn: u8, off: u32) {
        if off.is_multiple_of(4) && (off / 4) <= 0xFFF {
            let imm12 = off / 4;
            self.emit(0xB900_0000 | (imm12 << 10) | (u32::from(rn & 31) << 5) | u32::from(wt & 31));
        } else {
            self.addr_uoff(X14, rn, off);
            self.emit(0xB900_0000 | (u32::from(X14) << 5) | u32::from(wt & 31));
        }
    }

    /// `LDRSW Xt, [Xn, #off]` (sign-extending 32-bit load, `off` multiple of 4).
    fn ldrsw_uoff(&mut self, xt: u8, rn: u8, off: u32) {
        if off.is_multiple_of(4) && (off / 4) <= 0xFFF {
            let imm12 = off / 4;
            self.emit(0xB980_0000 | (imm12 << 10) | (u32::from(rn & 31) << 5) | u32::from(xt & 31));
        } else {
            self.addr_uoff(X14, rn, off);
            self.emit(0xB980_0000 | (u32::from(X14) << 5) | u32::from(xt & 31));
        }
    }

    /// `LDRH Wt, [Xn, #off]` (`off` multiple of 2).
    fn ldrh_uoff(&mut self, wt: u8, rn: u8, off: u32) {
        if off.is_multiple_of(2) && (off / 2) <= 0xFFF {
            let imm12 = off / 2;
            self.emit(0x7940_0000 | (imm12 << 10) | (u32::from(rn & 31) << 5) | u32::from(wt & 31));
        } else {
            self.addr_uoff(X14, rn, off);
            self.emit(0x7940_0000 | (u32::from(X14) << 5) | u32::from(wt & 31));
        }
    }

    /// `LDRB Wt, [Xn, #off]`.
    fn ldrb_uoff(&mut self, wt: u8, rn: u8, off: u32) {
        if off <= 0xFFF {
            self.emit(0x3940_0000 | (off << 10) | (u32::from(rn & 31) << 5) | u32::from(wt & 31));
        } else {
            self.addr_uoff(X14, rn, off);
            self.emit(0x3940_0000 | (u32::from(X14) << 5) | u32::from(wt & 31));
        }
    }

    /// `STRB Wt, [Xn, #off]`.
    fn strb_uoff(&mut self, wt: u8, rn: u8, off: u32) {
        if off <= 0xFFF {
            self.emit(0x3900_0000 | (off << 10) | (u32::from(rn & 31) << 5) | u32::from(wt & 31));
        } else {
            self.addr_uoff(X14, rn, off);
            self.emit(0x3900_0000 | (u32::from(X14) << 5) | u32::from(wt & 31));
        }
    }

    /// `STRH Wt, [Xn, #off]` (`off` must be 2-byte aligned).
    fn strh_uoff(&mut self, wt: u8, rn: u8, off: u32) {
        let imm12 = off >> 1;
        if imm12 <= 0xFFF {
            self.emit(0x7900_0000 | (imm12 << 10) | (u32::from(rn & 31) << 5) | u32::from(wt & 31));
        } else {
            self.addr_uoff(X14, rn, off);
            self.emit(0x7900_0000 | (u32::from(X14) << 5) | u32::from(wt & 31));
        }
    }

    // ---- ARMv8-A Weak-Memory Atomics & Barriers ----

    /// `LDAR Wt, [Xn]` (32-bit load-acquire).
    #[inline]
    fn ldar_w(&mut self, wt: u8, rn: u8) {
        self.emit(0x88DF_FC00 | (u32::from(rn & 31) << 5) | u32::from(wt & 31));
    }

    /// `LDAR Xt, [Xn]` (64-bit load-acquire).
    #[inline]
    fn ldar_x(&mut self, xt: u8, rn: u8) {
        self.emit(0xC8DF_FC00 | (u32::from(rn & 31) << 5) | u32::from(xt & 31));
    }

    /// `STLR Wt, [Xn]` (32-bit store-release).
    #[inline]
    fn stlr_w(&mut self, wt: u8, rn: u8) {
        self.emit(0x889F_FC00 | (u32::from(rn & 31) << 5) | u32::from(wt & 31));
    }

    /// `STLR Xt, [Xn]` (64-bit store-release).
    #[inline]
    fn stlr_x(&mut self, xt: u8, rn: u8) {
        self.emit(0xC89F_FC00 | (u32::from(rn & 31) << 5) | u32::from(xt & 31));
    }

    /// `LDAXR Wt, [Xn]` (32-bit load-acquire exclusive).
    #[inline]
    fn ldaxr_w(&mut self, wt: u8, rn: u8) {
        self.emit(0x885F_FC00 | (u32::from(rn & 31) << 5) | u32::from(wt & 31));
    }

    /// `LDAXR Xt, [Xn]` (64-bit load-acquire exclusive).
    #[inline]
    fn ldaxr_x(&mut self, xt: u8, rn: u8) {
        self.emit(0xC85F_FC00 | (u32::from(rn & 31) << 5) | u32::from(xt & 31));
    }

    /// `STLXR Ws, Wt, [Xn]` (32-bit store-release exclusive; `ws != wt && ws != rn`).
    #[inline]
    fn stlxr_w(&mut self, ws: u8, wt: u8, rn: u8) {
        self.emit(
            0x8800_FC00
                | (u32::from(ws & 31) << 16)
                | (u32::from(rn & 31) << 5)
                | u32::from(wt & 31),
        );
    }

    /// `STLXR Ws, Xt, [Xn]` (64-bit store-release exclusive; `ws != xt && ws != rn`).
    #[inline]
    fn stlxr_x(&mut self, ws: u8, xt: u8, rn: u8) {
        self.emit(
            0xC800_FC00
                | (u32::from(ws & 31) << 16)
                | (u32::from(rn & 31) << 5)
                | u32::from(xt & 31),
        );
    }

    /// `DMB ISH` (inner-shareable full data memory barrier).
    #[inline]
    fn dmb_ish(&mut self) {
        self.emit(0xD503_3BBF);
    }

    /// `YIELD` (spin-wait hint).
    #[inline]
    fn yield_insn(&mut self) {
        self.emit(0xD503_203F);
    }

    /// `CLREX` (clear local exclusive monitor).
    #[inline]
    fn clrex(&mut self) {
        self.emit(0xD503_3F5F);
    }

    // ---- Scalar Floating-Point (`f64` / `D`) ----

    #[inline]
    fn fmov_d(&mut self, dd: u8, dn: u8) {
        if dd != dn {
            self.emit(0x1E60_4000 | (u32::from(dn & 31) << 5) | u32::from(dd & 31));
        }
    }

    #[inline]
    fn fmov_d_x(&mut self, dd: u8, xn: u8) {
        self.emit(0x9E67_0000 | (u32::from(xn & 31) << 5) | u32::from(dd & 31));
    }

    #[inline]
    fn fmov_x_d(&mut self, xd: u8, dn: u8) {
        self.emit(0x9E66_0000 | (u32::from(dn & 31) << 5) | u32::from(xd & 31));
    }

    #[inline]
    fn fadd_d(&mut self, dd: u8, dn: u8, dm: u8) {
        self.emit(
            0x1E60_2800
                | (u32::from(dm & 31) << 16)
                | (u32::from(dn & 31) << 5)
                | u32::from(dd & 31),
        );
    }

    #[inline]
    fn fsub_d(&mut self, dd: u8, dn: u8, dm: u8) {
        self.emit(
            0x1E60_3800
                | (u32::from(dm & 31) << 16)
                | (u32::from(dn & 31) << 5)
                | u32::from(dd & 31),
        );
    }

    #[inline]
    fn fmul_d(&mut self, dd: u8, dn: u8, dm: u8) {
        self.emit(
            0x1E60_0800
                | (u32::from(dm & 31) << 16)
                | (u32::from(dn & 31) << 5)
                | u32::from(dd & 31),
        );
    }

    #[inline]
    fn fdiv_d(&mut self, dd: u8, dn: u8, dm: u8) {
        self.emit(
            0x1E60_1800
                | (u32::from(dm & 31) << 16)
                | (u32::from(dn & 31) << 5)
                | u32::from(dd & 31),
        );
    }

    /// `FMADD Dd, Dn, Dm, Da` (`Dn * Dm + Da`, single rounding).
    #[inline]
    fn fmadd_d(&mut self, dd: u8, dn: u8, dm: u8, da: u8) {
        self.emit(
            0x1F40_0000
                | (u32::from(dm & 31) << 16)
                | (u32::from(da & 31) << 10)
                | (u32::from(dn & 31) << 5)
                | u32::from(dd & 31),
        );
    }

    #[inline]
    fn fabs_d(&mut self, dd: u8, dn: u8) {
        self.emit(0x1E60_C000 | (u32::from(dn & 31) << 5) | u32::from(dd & 31));
    }

    #[inline]
    fn fsqrt_d(&mut self, dd: u8, dn: u8) {
        self.emit(0x1E61_C000 | (u32::from(dn & 31) << 5) | u32::from(dd & 31));
    }

    #[inline]
    fn frintm_d(&mut self, dd: u8, dn: u8) {
        self.emit(0x1E65_4000 | (u32::from(dn & 31) << 5) | u32::from(dd & 31));
    }

    #[inline]
    fn frintp_d(&mut self, dd: u8, dn: u8) {
        self.emit(0x1E64_C000 | (u32::from(dn & 31) << 5) | u32::from(dd & 31));
    }

    #[inline]
    fn frintz_d(&mut self, dd: u8, dn: u8) {
        self.emit(0x1E65_C000 | (u32::from(dn & 31) << 5) | u32::from(dd & 31));
    }

    #[inline]
    fn fmaxnm_d(&mut self, dd: u8, dn: u8, dm: u8) {
        self.emit(
            0x1E60_6800
                | (u32::from(dm & 31) << 16)
                | (u32::from(dn & 31) << 5)
                | u32::from(dd & 31),
        );
    }

    #[inline]
    fn fminnm_d(&mut self, dd: u8, dn: u8, dm: u8) {
        self.emit(
            0x1E60_7800
                | (u32::from(dm & 31) << 16)
                | (u32::from(dn & 31) << 5)
                | u32::from(dd & 31),
        );
    }

    #[inline]
    fn fcmp_d(&mut self, dn: u8, dm: u8) {
        self.emit(0x1E60_2000 | (u32::from(dm & 31) << 16) | (u32::from(dn & 31) << 5));
    }

    #[inline]
    fn fcmp_d_zero(&mut self, dn: u8) {
        self.emit(0x1E60_2008 | (u32::from(dn & 31) << 5));
    }

    #[inline]
    fn fcsel_d(&mut self, dd: u8, dn: u8, dm: u8, cond: u8) {
        self.emit(
            0x1E60_0C00
                | (u32::from(dm & 31) << 16)
                | (u32::from(cond & 15) << 12)
                | (u32::from(dn & 31) << 5)
                | u32::from(dd & 31),
        );
    }

    #[inline]
    fn scvtf_d_x(&mut self, dd: u8, xn: u8) {
        self.emit(0x9E62_0000 | (u32::from(xn & 31) << 5) | u32::from(dd & 31));
    }

    #[inline]
    fn ucvtf_d_x(&mut self, dd: u8, xn: u8) {
        self.emit(0x9E63_0000 | (u32::from(xn & 31) << 5) | u32::from(dd & 31));
    }

    #[inline]
    fn fcvtzs_x_d(&mut self, xd: u8, dn: u8) {
        self.emit(0x9E78_0000 | (u32::from(dn & 31) << 5) | u32::from(xd & 31));
    }

    #[inline]
    fn fcvtzs_w_d(&mut self, wd: u8, dn: u8) {
        self.emit(0x1E78_0000 | (u32::from(dn & 31) << 5) | u32::from(wd & 31));
    }

    /// Scalar IEEE-754 `Min(a, b)` matching `Tier 0` (`if a < b { a } else { b }`).
    #[inline]
    fn fmin_tier0_d(&mut self, dd: u8, da: u8, db: u8) {
        self.fcmp_d(da, db);
        self.fcsel_d(dd, da, db, CC_MI);
    }

    /// Scalar IEEE-754 `Max(a, b)` matching `Tier 0` (`if a > b { a } else { b }`).
    #[inline]
    fn fmax_tier0_d(&mut self, dd: u8, da: u8, db: u8) {
        self.fcmp_d(da, db);
        self.fcsel_d(dd, da, db, CC_GT);
    }

    // ---- 128-Bit `NEON` Advanced SIMD (`V*.2D` / `V*.16B`) ----

    #[inline]
    fn mov_v16b(&mut self, vd: u8, vn: u8) {
        if vd != vn {
            self.orr_v16b(vd, vn, vn);
        }
    }

    #[inline]
    fn dup_v2d_x(&mut self, vd: u8, xn: u8) {
        self.emit(0x4E08_0C00 | (u32::from(xn & 31) << 5) | u32::from(vd & 31));
    }

    /// `DUP Vd.16B, Wn` (broadcast low 8 bits of `Wn` into all 16 byte lanes).
    #[inline]
    fn dup_v16b_w(&mut self, vd: u8, wn: u8) {
        self.emit(0x4E01_0C00 | (u32::from(wn & 31) << 5) | u32::from(vd & 31));
    }

    #[inline]
    fn dup_v2d_lane0(&mut self, vd: u8, vn: u8) {
        self.emit(0x4E08_0400 | (u32::from(vn & 31) << 5) | u32::from(vd & 31));
    }

    #[inline]
    fn ins_vd_x(&mut self, vd: u8, lane: u8, xn: u8) {
        let base = if lane == 0 { 0x4E08_1C00 } else { 0x4E18_1C00 };
        self.emit(base | (u32::from(xn & 31) << 5) | u32::from(vd & 31));
    }

    #[inline]
    fn umov_x_vd(&mut self, xd: u8, vn: u8, lane: u8) {
        let base = if lane == 0 { 0x4E08_3C00 } else { 0x4E18_3C00 };
        self.emit(base | (u32::from(vn & 31) << 5) | u32::from(xd & 31));
    }

    #[inline]
    fn fadd_v2d(&mut self, vd: u8, vn: u8, vm: u8) {
        self.emit(
            0x4E60_D400
                | (u32::from(vm & 31) << 16)
                | (u32::from(vn & 31) << 5)
                | u32::from(vd & 31),
        );
    }

    #[inline]
    fn fsub_v2d(&mut self, vd: u8, vn: u8, vm: u8) {
        self.emit(
            0x4EE0_D400
                | (u32::from(vm & 31) << 16)
                | (u32::from(vn & 31) << 5)
                | u32::from(vd & 31),
        );
    }

    #[inline]
    fn fmul_v2d(&mut self, vd: u8, vn: u8, vm: u8) {
        self.emit(
            0x6E60_DC00
                | (u32::from(vm & 31) << 16)
                | (u32::from(vn & 31) << 5)
                | u32::from(vd & 31),
        );
    }

    #[inline]
    fn fdiv_v2d(&mut self, vd: u8, vn: u8, vm: u8) {
        self.emit(
            0x6E60_FC00
                | (u32::from(vm & 31) << 16)
                | (u32::from(vn & 31) << 5)
                | u32::from(vd & 31),
        );
    }

    /// `FMLA Vd.2D, Vn.2D, Vm.2D` (`Vd += Vn * Vm`, fused single rounding).
    #[inline]
    fn fmla_v2d(&mut self, vd: u8, vn: u8, vm: u8) {
        self.emit(
            0x4E60_CC00
                | (u32::from(vm & 31) << 16)
                | (u32::from(vn & 31) << 5)
                | u32::from(vd & 31),
        );
    }

    #[inline]
    fn fabs_v2d(&mut self, vd: u8, vn: u8) {
        self.emit(0x4EE0_F800 | (u32::from(vn & 31) << 5) | u32::from(vd & 31));
    }

    #[inline]
    fn fsqrt_v2d(&mut self, vd: u8, vn: u8) {
        self.emit(0x6EE1_F800 | (u32::from(vn & 31) << 5) | u32::from(vd & 31));
    }

    #[inline]
    fn frintm_v2d(&mut self, vd: u8, vn: u8) {
        self.emit(0x4E61_9800 | (u32::from(vn & 31) << 5) | u32::from(vd & 31));
    }

    #[inline]
    fn frintp_v2d(&mut self, vd: u8, vn: u8) {
        self.emit(0x4EE1_8800 | (u32::from(vn & 31) << 5) | u32::from(vd & 31));
    }

    #[inline]
    fn frintn_v2d(&mut self, vd: u8, vn: u8) {
        self.emit(0x4E61_8800 | (u32::from(vn & 31) << 5) | u32::from(vd & 31));
    }

    #[inline]
    fn fmaxnm_v2d(&mut self, vd: u8, vn: u8, vm: u8) {
        self.emit(
            0x4E60_C400
                | (u32::from(vm & 31) << 16)
                | (u32::from(vn & 31) << 5)
                | u32::from(vd & 31),
        );
    }

    #[inline]
    fn fminnm_v2d(&mut self, vd: u8, vn: u8, vm: u8) {
        self.emit(
            0x4EE0_C400
                | (u32::from(vm & 31) << 16)
                | (u32::from(vn & 31) << 5)
                | u32::from(vd & 31),
        );
    }

    #[inline]
    fn faddp_d_v2d(&mut self, dd: u8, vn: u8) {
        self.emit(0x7E70_D800 | (u32::from(vn & 31) << 5) | u32::from(dd & 31));
    }

    #[inline]
    fn fmaxnmp_d_v2d(&mut self, dd: u8, vn: u8) {
        self.emit(0x7E70_C800 | (u32::from(vn & 31) << 5) | u32::from(dd & 31));
    }

    #[inline]
    fn fminnmp_d_v2d(&mut self, dd: u8, vn: u8) {
        self.emit(0x7EF0_C800 | (u32::from(vn & 31) << 5) | u32::from(dd & 31));
    }

    #[inline]
    fn fcmgt_v2d(&mut self, vd: u8, vn: u8, vm: u8) {
        self.emit(
            0x6EE0_E400
                | (u32::from(vm & 31) << 16)
                | (u32::from(vn & 31) << 5)
                | u32::from(vd & 31),
        );
    }

    #[inline]
    fn fcmeq_v2d(&mut self, vd: u8, vn: u8, vm: u8) {
        self.emit(
            0x4E60_E400
                | (u32::from(vm & 31) << 16)
                | (u32::from(vn & 31) << 5)
                | u32::from(vd & 31),
        );
    }

    #[inline]
    fn fcmge_v2d(&mut self, vd: u8, vn: u8, vm: u8) {
        self.emit(
            0x6E60_E400
                | (u32::from(vm & 31) << 16)
                | (u32::from(vn & 31) << 5)
                | u32::from(vd & 31),
        );
    }

    #[inline]
    fn and_v16b(&mut self, vd: u8, vn: u8, vm: u8) {
        self.emit(
            0x4E20_1C00
                | (u32::from(vm & 31) << 16)
                | (u32::from(vn & 31) << 5)
                | u32::from(vd & 31),
        );
    }

    #[inline]
    fn bic_v16b(&mut self, vd: u8, vn: u8, vm: u8) {
        self.emit(
            0x4E60_1C00
                | (u32::from(vm & 31) << 16)
                | (u32::from(vn & 31) << 5)
                | u32::from(vd & 31),
        );
    }

    #[inline]
    fn orr_v16b(&mut self, vd: u8, vn: u8, vm: u8) {
        self.emit(
            0x4EA0_1C00
                | (u32::from(vm & 31) << 16)
                | (u32::from(vn & 31) << 5)
                | u32::from(vd & 31),
        );
    }

    /// `SUB Vd.16B, Vn.16B, Vm.16B` (16-lane wrapping byte subtraction).
    #[inline]
    fn sub_v16b(&mut self, vd: u8, vn: u8, vm: u8) {
        self.emit(
            0x6E20_8400
                | (u32::from(vm & 31) << 16)
                | (u32::from(vn & 31) << 5)
                | u32::from(vd & 31),
        );
    }

    /// `CMHS Vd.16B, Vn.16B, Vm.16B` (16-lane unsigned `>=`, lane = `0xFF` or `0x00`).
    #[inline]
    fn cmhs_v16b(&mut self, vd: u8, vn: u8, vm: u8) {
        self.emit(
            0x6E20_3C00
                | (u32::from(vm & 31) << 16)
                | (u32::from(vn & 31) << 5)
                | u32::from(vd & 31),
        );
    }

    /// `SHRN Vd.8B, Vn.8H, #shift` (`shift` in `1..=8`, e.g. `4` packs 16 byte masks into 16 nibbles).
    #[inline]
    fn shrn_v8b_v8h(&mut self, vd: u8, vn: u8, shift: u8) {
        let imm = u32::from(16u8.saturating_sub(shift.clamp(1, 8)));
        self.emit(0x0F00_8400 | (imm << 16) | (u32::from(vn & 31) << 5) | u32::from(vd & 31));
    }

    #[inline]
    fn bsl_v16b(&mut self, vd: u8, vn: u8, vm: u8) {
        self.emit(
            0x6E60_1C00
                | (u32::from(vm & 31) << 16)
                | (u32::from(vn & 31) << 5)
                | u32::from(vd & 31),
        );
    }

    #[inline]
    fn bit_v16b(&mut self, vd: u8, vn: u8, vm: u8) {
        self.emit(
            0x6EA0_1C00
                | (u32::from(vm & 31) << 16)
                | (u32::from(vn & 31) << 5)
                | u32::from(vd & 31),
        );
    }

    #[inline]
    fn bif_v16b(&mut self, vd: u8, vn: u8, vm: u8) {
        self.emit(
            0x6EE0_1C00
                | (u32::from(vm & 31) << 16)
                | (u32::from(vn & 31) << 5)
                | u32::from(vd & 31),
        );
    }

    #[inline]
    fn ushr_v2d(&mut self, vd: u8, vn: u8, shift: u8) {
        let immhb = u32::from(128u8.saturating_sub(shift) & 0x7F);
        self.emit(0x6F00_0400 | (immhb << 16) | (u32::from(vn & 31) << 5) | u32::from(vd & 31));
    }

    #[inline]
    fn shl_v2d(&mut self, vd: u8, vn: u8, shift: u8) {
        let immhb = u32::from(64u8.saturating_add(shift) & 0x7F);
        self.emit(0x4F00_5400 | (immhb << 16) | (u32::from(vn & 31) << 5) | u32::from(vd & 31));
    }

    // ---- Darwin `libSystem.B.dylib` & Linux AArch64 Syscall Snippets ----

    /// Emits an indirect call to `/usr/lib/libSystem.B.dylib` symbol `sym` via `(__got, __DATA)`.
    #[inline]
    fn darwin_call(&mut self, sym: DarwinSym) {
        let adrp_pos = self.adrp_add_placeholder(X16);
        self.darwin_got_patches.push((adrp_pos, sym));
        self.ldr_x_uoff(X16, X16, 0);
        self.blr(X16);
    }

    /// Calls shared `darwin_neg_errno` stub: reads `*___error()`, maps Darwin errno -> portable Rul
    /// negative errno in `X0`, preserving `X19..=X28`.
    #[inline]
    fn darwin_call_errno_neg(&mut self) {
        let bl_pos = self.bl_placeholder();
        self.darwin_errno_calls.push((bl_pos, true));
    }

    /// Invokes Darwin variadic `_fcntl(fd, cmd, arg)` passing `arg` on the 16-byte-aligned stack
    /// per Apple Silicon ARM64 variadic ABI (and also in `X2`), returning sign-extended `X0`.
    fn darwin_fcntl_variadic(&mut self, fd_reg: u8, cmd: u16, arg_reg: u8) {
        self.sub_sp(16);
        self.str_x_uoff(arg_reg, SP, 0);
        if fd_reg != X0 {
            self.mov_x(X0, fd_reg);
        }
        self.movz(X1, cmd, 0);
        if arg_reg != X2 {
            self.mov_x(X2, arg_reg);
        }
        self.darwin_call(DarwinSym::Fcntl);
        self.add_sp(16);
        self.sxtw(X0, X0);
    }

    /// Invokes Darwin variadic `_openat(dirfd, path, oflag, mode)` passing `mode` on the
    /// 16-byte-aligned stack per Apple Silicon ARM64 variadic ABI, returning sign-extended `X0`.
    fn darwin_openat_variadic(&mut self, dirfd_reg: u8, path_reg: u8, flags_reg: u8, mode_reg: u8) {
        self.sub_sp(16);
        self.str_x_uoff(mode_reg, SP, 0);
        if dirfd_reg != X0 {
            self.mov_x(X0, dirfd_reg);
        }
        if path_reg != X1 {
            self.mov_x(X1, path_reg);
        }
        if flags_reg != X2 {
            self.mov_x(X2, flags_reg);
        }
        if mode_reg != X3 {
            self.mov_x(X3, mode_reg);
        }
        self.darwin_call(DarwinSym::Openat);
        self.add_sp(16);
        self.sxtw(X0, X0);
    }

    /// Materializes a Linux-compatible `[argc, argv[0], ..., argv[argc - 1]]` array on the initial
    /// stack from macOS `LC_MAIN`'s `(X0 = argc, X1 = argv)` arguments and stores its base in `dst_reg`.
    fn emit_darwin_lc_main_init_sp(&mut self, dst_reg: u8) -> Result<(), AotError> {
        self.sxtw(X9, X0); // argc
        self.cmp_imm(X9, 0);
        self.csel_x(X9, XZR, X9, CC_LT);
        self.add_imm(X10, X9, 2);
        self.lsl_imm(X10, X10, 3);
        self.add_imm(X10, X10, 15);
        self.and_neg16(X10, X10);
        self.mov_from_sp(X16);
        self.sub_x(X16, X16, X10);
        self.and_neg16(X16, X16);
        self.mov_to_sp(X16);
        self.mov_x(dst_reg, X16);
        self.str_x_uoff(X9, dst_reg, 0);
        self.movz(X11, 0, 0);
        let loop_pos = self.pos();
        self.cmp_x(X11, X9);
        let done_p = self.b_cond_placeholder(CC_HS);
        self.ldr_x_reg_lsl3(X12, X1, X11);
        self.add_imm(X13, X11, 1);
        self.str_x_reg_lsl3(X12, dst_reg, X13);
        self.add_imm(X11, X11, 1);
        self.b_to(loop_pos)?;
        let done_pos = self.pos();
        self.patch_b_cond(done_p, done_pos)
    }

    /// Emits shared Darwin `__exit` and `errno` translation stubs at the end of `__text` and
    /// patches all `darwin_exit_calls` and `darwin_errno_calls`.
    /// Returns `Ok(Some(adrp_pos))` when `DARWIN_ERRNO_TABLE` must be appended to `(__const, __TEXT)`.
    fn emit_darwin_runtime_stubs(&mut self) -> Result<Option<usize>, AotError> {
        if !self.darwin_exit_calls.is_empty() {
            while (self.pos() & 15) != 0 {
                self.nop();
            }
            let exit_stub = self.pos();
            let adrp_pos = self.adrp_add_placeholder(X16);
            self.darwin_got_patches.push((adrp_pos, DarwinSym::Exit));
            self.ldr_x_uoff(X16, X16, 0);
            self.br(X16);
            let calls = std::mem::take(&mut self.darwin_exit_calls);
            for p in calls {
                self.patch_b(p, exit_stub)?;
            }
        }

        if !self.darwin_errno_calls.is_empty() {
            while (self.pos() & 15) != 0 {
                self.nop();
            }
            let fetch_stub = self.pos();
            self.stp_pre(X29_FP, X30_LR, SP, -16);
            self.darwin_call(DarwinSym::Error);
            self.ldr_w_uoff(X0, X0, 0);
            let call_translate = self.bl_placeholder();
            self.ldp_post(X29_FP, X30_LR, SP, 16);
            self.ret();

            while (self.pos() & 15) != 0 {
                self.nop();
            }
            let translate_stub = self.pos();
            self.patch_b(call_translate, translate_stub)?;
            // Input: W0 = positive Darwin errno (or 0). Output: X0 = -portable_errno (or 0).
            self.mov_w(X0, X0);
            let zero_p = self.cbz_w_placeholder(X0);
            self.cmp_w_imm(X0, 128);
            let oob_p = self.b_cond_placeholder(CC_HS);
            let table_adrp = self.adrp_add_placeholder(X16);
            self.ldrb_reg(X0, X16, X0);
            let neg_pos = self.pos();
            self.patch_b_cond(oob_p, neg_pos)?;
            self.neg_x(X0, X0);
            let ret_pos = self.pos();
            self.patch_b_cond(zero_p, ret_pos)?;
            self.ret();

            let calls = std::mem::take(&mut self.darwin_errno_calls);
            for (p, fetch) in calls {
                self.patch_b(p, if fetch { fetch_stub } else { translate_stub })?;
            }
            return Ok(Some(table_adrp));
        }

        Ok(None)
    }

    /// Emits `SYS_exit_group(status)` in standalone mode (or `bl darwin_exit_stub; nop` on macOS)
    /// or a 12-byte indirect jump to `[x28 + SC_LANDING_IP_OFF]` in shared-library mode
    /// (ALWAYS exact 3 instructions = 12 bytes so `b_cond_insns(..., 4)` stays invariant).
    #[inline]
    fn sys_exit_group(&mut self, status: u32) {
        self.movz(X0, status as u16, 0);
        if self.shared_lib_trap {
            self.ldr_x_uoff(X16, X28_META, SC_LANDING_IP_OFF as u32);
            self.br(X16);
        } else if self.is_macos {
            let bl = self.bl_placeholder();
            self.darwin_exit_calls.push(bl);
            self.nop();
        } else {
            self.movz(X8, SYS_EXIT_GROUP as u16, 0);
            self.svc0();
        }
    }

    /// Emits single-thread `SYS_exit(status)` (`93`, triggers `CLONE_CHILD_CLEARTID` + `FUTEX_WAKE`).
    #[inline]
    fn sys_exit_thread(&mut self, status: u32) {
        self.movz(X0, status as u16, 0);
        self.movz(X8, SYS_EXIT as u16, 0);
        self.svc0();
    }

    /// Best-effort Linux `madvise(x0=addr, x1=len, MADV_NOHUGEPAGE)` when `x1 >= 2 MiB`.
    /// Preserves `x0` (mapped base) and `x1` (length) unconditionally, ignoring kernel errors.
    fn sys_madvise_nohugepage_if_large_x0_x1(&mut self) {
        self.movz(X3, 0x20, 1); // x3 = 0x20_0000 (2 MiB)
        self.cmp_x(X1, X3);
        self.b_cond_insns(CC_LO, 6); // skip 5 insns if len < 2 MiB
        self.mov_x(X3, X0); // save mapped base across SYS_madvise
        self.movz(X2, LINUX_MADV_NOHUGEPAGE, 0);
        self.movz(X8, SYS_MADVISE as u16, 0);
        self.svc0();
        self.mov_x(X0, X3); // restore mapped base unconditionally
    }

    /// Emits `mmap(NULL, x1=len, PROT_READ|PROT_WRITE=3, MAP_PRIVATE|MAP_ANON, -1, 0)`
    /// and traps with exit `74` (`AOT_EXIT_REGION_OOM`) on error.
    /// On Linux, advises `MADV_NOHUGEPAGE` (best-effort) whenever `x1 >= 2 MiB`.
    fn sys_mmap_anon_x1(&mut self) {
        self.movz(X0, 0, 0);
        self.movz(X2, 3, 0);
        if self.is_macos {
            self.movz(X3, DARWIN_MAP_PRIVATE_ANON, 0);
            self.movn(X4, 0, 0); // -1
            self.movz(X5, 0, 0);
            self.darwin_call(DarwinSym::Mmap);
            self.cmn_imm(X0, 1); // MAP_FAILED == -1
            self.b_cond_insns(CC_NE, 4); // skip 3-insn exit(74)
            self.sys_exit_group(AOT_EXIT_REGION_OOM as u32);
        } else {
            self.movz(X3, 0x22, 0);
            self.movn(X4, 0, 0); // -1
            self.movz(X5, 0, 0);
            self.movz(X8, SYS_MMAP as u16, 0);
            self.svc0();
            self.cmn_imm(X0, 4095);
            self.b_cond_insns(CC_LO, 4); // skip 3-insn exit(74)
            self.sys_exit_group(AOT_EXIT_REGION_OOM as u32);
            self.sys_madvise_nohugepage_if_large_x0_x1();
        }
    }

    /// Emits anonymous RW `mmap`, appending a conditional branch placeholder to `fail_patches` on error.
    fn sys_mmap_anon_x1_or_branch(&mut self, fail_patches: &mut Vec<(usize, bool)>) {
        self.movz(X0, 0, 0);
        self.movz(X2, 3, 0);
        if self.is_macos {
            self.movz(X3, DARWIN_MAP_PRIVATE_ANON, 0);
            self.movn(X4, 0, 0); // -1
            self.movz(X5, 0, 0);
            self.darwin_call(DarwinSym::Mmap);
            self.cmn_imm(X0, 1); // MAP_FAILED == -1
            fail_patches.push((self.b_cond_placeholder(CC_EQ), true));
        } else {
            self.movz(X3, 0x22, 0);
            self.movn(X4, 0, 0); // -1
            self.movz(X5, 0, 0);
            self.movz(X8, SYS_MMAP as u16, 0);
            self.svc0();
            self.cmn_imm(X0, 4095);
            fail_patches.push((self.b_cond_placeholder(CC_HS), true));
            self.sys_madvise_nohugepage_if_large_x0_x1();
        }
    }

    /// Emits `mremap(x0=old_addr, x1=old_size, x2=new_size, MREMAP_MAYMOVE=1, 0)` on Linux,
    /// or `_mmap` + `_memcpy` + `_munmap` on macOS, trapping with exit `74` on error.
    fn sys_mremap_x0_x1_x2(&mut self) {
        if self.is_macos {
            self.stp_pre(X19, X20, SP, -16);
            self.stp_pre(X21, X22, SP, -16);
            self.stp_pre(X29_FP, X30_LR, SP, -16);
            self.mov_x(X19, X0); // old_addr
            self.mov_x(X20, X1); // old_size
            self.mov_x(X21, X2); // new_size
            self.mov_x(X1, X21);
            self.sys_mmap_anon_x1();
            self.mov_x(X22, X0); // new_addr
            self.mov_x(X1, X19);
            self.cmp_x(X20, X21);
            self.csel_x(X2, X20, X21, CC_LO); // copy_len = min(old_size, new_size)
            self.darwin_call(DarwinSym::Memcpy);
            self.mov_x(X0, X19);
            self.mov_x(X1, X20);
            self.sys_munmap_x0_x1();
            self.mov_x(X0, X22);
            self.ldp_post(X29_FP, X30_LR, SP, 16);
            self.ldp_post(X21, X22, SP, 16);
            self.ldp_post(X19, X20, SP, 16);
        } else {
            self.movz(X3, 1, 0);
            self.movz(X4, 0, 0);
            self.movz(X8, SYS_MREMAP as u16, 0);
            self.svc0();
            self.cmn_imm(X0, 4095);
            self.b_cond_insns(CC_LO, 4);
            self.sys_exit_group(AOT_EXIT_REGION_OOM as u32);
            self.mov_x(X1, X2); // x1 = new_size
            self.sys_madvise_nohugepage_if_large_x0_x1();
        }
    }

    /// Emits `munmap(x0=addr, x1=len)`.
    fn sys_munmap_x0_x1(&mut self) {
        if self.is_macos {
            self.darwin_call(DarwinSym::Munmap);
        } else {
            self.movz(X8, SYS_MUNMAP as u16, 0);
            self.svc0();
        }
    }

    /// Emits a zero-fill loop for `[ptr .. ptr + len)` clobbering `ptr` and `len`.
    fn emit_zero_mem(&mut self, ptr_reg: u8, len_reg: u8) -> Result<(), AotError> {
        let qloop = self.pos();
        self.cmp_imm(len_reg, 8);
        let bloop_patch = self.b_cond_placeholder(CC_LO);
        self.str_xzr_post8(ptr_reg);
        self.sub_imm(len_reg, len_reg, 8);
        self.b_to(qloop)?;

        let bloop = self.pos();
        self.patch_b_cond(bloop_patch, bloop)?;
        let done_patch = self.cbz_placeholder(len_reg);
        self.strb_wzr_post1(ptr_reg);
        self.sub_imm(len_reg, len_reg, 1);
        self.b_to(bloop)?;

        let done = self.pos();
        self.patch_b_cond(done_patch, done)
    }

    /// Emits a full `write(1, buf_reg, len_reg)` retry loop handling short writes and `EINTR`.
    fn emit_write_all_stdout(&mut self, buf_reg: u8, len_reg: u8) -> Result<(), AotError> {
        // Use x19=buf, x20=len, x21=written (only called in `_start` epilogue).
        self.mov_x(X19, buf_reg);
        self.mov_x(X20, len_reg);
        self.movz(X21, 0, 0);

        let wloop = self.pos();
        self.cmp_x(X21, X20);
        let done_patch = self.b_cond_placeholder(CC_HS);
        self.movz(X0, 1, 0);
        self.add_x(X1, X19, X21);
        self.sub_x(X2, X20, X21);
        if self.is_macos {
            self.darwin_call(DarwinSym::Write);
            self.cmp_imm(X0, 0);
            let ok_p = self.b_cond_placeholder(CC_GT);
            let zero_err_p = self.b_cond_placeholder(CC_EQ);
            self.darwin_call_errno_neg();
            self.cmn_imm(X0, 4); // -EINTR
            self.b_cond_to(CC_EQ, wloop)?;
            let err_pos = self.pos();
            self.patch_b_cond(zero_err_p, err_pos)?;
            self.sys_exit_group(AOT_EXIT_REGION_OOM as u32);
            let ok_pos = self.pos();
            self.patch_b_cond(ok_p, ok_pos)?;
        } else {
            self.movz(X8, SYS_WRITE as u16, 0);
            self.svc0();
            // Check EINTR (-4)
            self.cmn_imm(X0, 4);
            self.b_cond_to(CC_EQ, wloop)?;
            // Check x0 > 0, else exit(74)
            self.cmp_imm(X0, 0);
            self.b_cond_insns(CC_GT, 4);
            self.sys_exit_group(AOT_EXIT_REGION_OOM as u32);
        }
        self.add_x(X21, X21, X0);
        self.b_to(wloop)?;

        let done = self.pos();
        self.patch_b_cond(done_patch, done)
    }
}

fn patch_b_in_buf(buf: &mut [u8], patch_pos: usize, target_pos: usize) -> Result<(), AotError> {
    let delta_bytes = i64::try_from(target_pos)
        .unwrap_or(0)
        .checked_sub(i64::try_from(patch_pos).unwrap_or(0))
        .ok_or(AotError::UnsupportedGraph("AArch64 branch offset overflow"))?;
    if (delta_bytes & 3) != 0 {
        return Err(AotError::UnsupportedGraph(
            "unaligned AArch64 branch target",
        ));
    }
    let imm26 = delta_bytes >> 2;
    if !(-(1_i64 << 25)..(1_i64 << 25)).contains(&imm26) {
        return Err(AotError::UnsupportedGraph(
            "AArch64 B/BL displacement exceeds ±128 MiB",
        ));
    }
    let slice = buf
        .get_mut(patch_pos..patch_pos + 4)
        .ok_or(AotError::UnsupportedGraph("invalid AArch64 B patch offset"))?;
    let word_bytes: [u8; 4] = slice
        .as_ref()
        .try_into()
        .map_err(|_e| AotError::UnsupportedGraph("invalid AArch64 B patch slice"))?;
    let mut word = u32::from_le_bytes(word_bytes);
    word = (word & 0xFC00_0000) | ((imm26 as u32) & 0x03FF_FFFF);
    slice.copy_from_slice(&word.to_le_bytes());
    Ok(())
}

fn patch_b_cond_in_buf(
    buf: &mut [u8],
    patch_pos: usize,
    target_pos: usize,
) -> Result<(), AotError> {
    let delta_bytes = i64::try_from(target_pos)
        .unwrap_or(0)
        .checked_sub(i64::try_from(patch_pos).unwrap_or(0))
        .ok_or(AotError::UnsupportedGraph(
            "AArch64 conditional branch offset overflow",
        ))?;
    if (delta_bytes & 3) != 0 {
        return Err(AotError::UnsupportedGraph(
            "unaligned AArch64 conditional branch target",
        ));
    }
    let imm19 = delta_bytes >> 2;
    if !(-(1_i64 << 18)..(1_i64 << 18)).contains(&imm19) {
        return Err(AotError::UnsupportedGraph(
            "AArch64 B.cond/CBZ displacement exceeds ±1 MiB",
        ));
    }
    let slice = buf
        .get_mut(patch_pos..patch_pos + 4)
        .ok_or(AotError::UnsupportedGraph(
            "invalid AArch64 B.cond patch offset",
        ))?;
    let word_bytes: [u8; 4] = slice
        .as_ref()
        .try_into()
        .map_err(|_e| AotError::UnsupportedGraph("invalid AArch64 B.cond patch slice"))?;
    let mut word = u32::from_le_bytes(word_bytes);
    word = (word & 0xFF00_001F) | (((imm19 as u32) & 0x7_FFFF) << 5);
    slice.copy_from_slice(&word.to_le_bytes());
    Ok(())
}

#[inline]
const fn align_up_64k(v: u64) -> u64 {
    (v.saturating_add(A64_ELF_PAGE_ALIGN - 1)) & !(A64_ELF_PAGE_ALIGN - 1)
}

/// Computes the next 64 KiB-congruent virtual address (`p_vaddr % 64K == p_offset % 64K`)
/// placed strictly after `prev_vaddr_end` with zero extra file padding.
#[inline]
const fn a64_next_seg_vaddr(prev_vaddr_end: u64, file_off: u64) -> u64 {
    align_up_64k(prev_vaddr_end).saturating_add(file_off & (A64_ELF_PAGE_ALIGN - 1))
}

pub(crate) fn patch_adrp_add_vaddr(
    buf: &mut [u8],
    adrp_file_pos: usize,
    pc_vaddr: u64,
    tgt_vaddr: u64,
) -> Result<(), AotError> {
    let pc_page = pc_vaddr & !0xFFF;
    let tgt_page = tgt_vaddr & !0xFFF;
    let page_delta = (tgt_page as i64 - pc_page as i64) >> 12;
    if !(-(1_i64 << 20)..(1_i64 << 20)).contains(&page_delta) {
        return Err(AotError::UnsupportedGraph(
            "AArch64 ADRP displacement exceeds ±4 GiB",
        ));
    }
    let imm21 = page_delta as u32;
    let immlo = imm21 & 0x3;
    let immhi = (imm21 >> 2) & 0x7_FFFF;
    let lo12 = (tgt_vaddr & 0xFFF) as u32;

    let adrp_slice = buf
        .get_mut(adrp_file_pos..adrp_file_pos + 4)
        .ok_or(AotError::UnsupportedGraph("invalid ADRP patch offset"))?;
    let adrp_bytes: [u8; 4] = adrp_slice
        .as_ref()
        .try_into()
        .map_err(|_e| AotError::UnsupportedGraph("invalid ADRP patch slice"))?;
    let mut adrp_w = u32::from_le_bytes(adrp_bytes);
    adrp_w = (adrp_w & 0x9F00_001F) | (immlo << 29) | (immhi << 5);
    adrp_slice.copy_from_slice(&adrp_w.to_le_bytes());

    let add_slice = buf
        .get_mut(adrp_file_pos + 4..adrp_file_pos + 8)
        .ok_or(AotError::UnsupportedGraph("invalid ADRP+ADD patch offset"))?;
    let add_bytes: [u8; 4] = add_slice
        .as_ref()
        .try_into()
        .map_err(|_e| AotError::UnsupportedGraph("invalid ADRP+ADD patch slice"))?;
    let mut add_w = u32::from_le_bytes(add_bytes);
    add_w = (add_w & 0xFFC0_03FF) | (lo12 << 10);
    add_slice.copy_from_slice(&add_w.to_le_bytes());
    Ok(())
}

// =========================================================================
// Static Linux AArch64 ELF64 Header Writer (PT_LOAD#0 Code + Optional PF_R Rodata)
// =========================================================================

fn write_aarch64_elf64_headers(
    buf: &mut Vec<u8>,
    code_offset: usize,
    machine_code_bytes: usize,
    rodata_segment: Option<(u64, u64, u64)>,
) {
    let entry_vaddr = ELF_BASE_VADDR + (code_offset as u64);
    let phnum: u16 = if rodata_segment.is_some() { 2 } else { 1 };

    // 1. Elf64_Ehdr (64 bytes)
    buf.extend_from_slice(&[
        0x7F, b'E', b'L', b'F', // Magic
        2,    // EI_CLASS = ELFCLASS64
        1,    // EI_DATA = ELFDATA2LSB
        1,    // EI_VERSION = EV_CURRENT
        0,    // EI_OSABI = ELFOSABI_NONE
        0, 0, 0, 0, 0, 0, 0, 0, // EI_PAD
    ]);
    buf.extend_from_slice(&2u16.to_le_bytes()); // e_type = ET_EXEC (2)
    buf.extend_from_slice(&183u16.to_le_bytes()); // e_machine = EM_AARCH64 (183)
    buf.extend_from_slice(&1u32.to_le_bytes()); // e_version = EV_CURRENT (1)
    buf.extend_from_slice(&entry_vaddr.to_le_bytes()); // e_entry
    buf.extend_from_slice(&(ELF_EHDR_SIZE as u64).to_le_bytes()); // e_phoff = 64
    buf.extend_from_slice(&0u64.to_le_bytes()); // e_shoff = 0
    buf.extend_from_slice(&0u32.to_le_bytes()); // e_flags = 0
    buf.extend_from_slice(&(ELF_EHDR_SIZE as u16).to_le_bytes()); // e_ehsize = 64
    buf.extend_from_slice(&(ELF_PHDR_SIZE as u16).to_le_bytes()); // e_phentsize = 56
    buf.extend_from_slice(&phnum.to_le_bytes()); // e_phnum = 1 or 2
    buf.extend_from_slice(&0u16.to_le_bytes()); // e_shentsize = 0
    buf.extend_from_slice(&0u16.to_le_bytes()); // e_shnum = 0
    buf.extend_from_slice(&0u16.to_le_bytes()); // e_shstrndx = 0

    // 2. Elf64_Phdr #0 (56 bytes) — Pure executable ARM64 `.text` (PF_R | PF_X = 5)
    //    Starts at `p_offset = code_offset, p_vaddr = entry_vaddr` so `llvm-objdump -d`
    //    disassembles strictly valid 4-byte AArch64 instructions with zero header/data bytes.
    buf.extend_from_slice(&1u32.to_le_bytes()); // p_type = PT_LOAD (1)
    buf.extend_from_slice(&5u32.to_le_bytes()); // p_flags = PF_R | PF_X (5)
    buf.extend_from_slice(&(code_offset as u64).to_le_bytes()); // p_offset
    buf.extend_from_slice(&entry_vaddr.to_le_bytes()); // p_vaddr
    buf.extend_from_slice(&entry_vaddr.to_le_bytes()); // p_paddr
    buf.extend_from_slice(&(machine_code_bytes as u64).to_le_bytes()); // p_filesz
    buf.extend_from_slice(&(machine_code_bytes as u64).to_le_bytes()); // p_memsz
    buf.extend_from_slice(&A64_ELF_PAGE_ALIGN.to_le_bytes()); // p_align = 64 KiB

    // 3. Optional Elf64_Phdr #1 (56 bytes) — Non-executable `PF_R` read-only data (W^X):
    //    holds `const_data`, `BrTable`/`CallTable` displacement tables, and `Ln`/`Exp` constants.
    if let Some((rodata_offset, rodata_vaddr, rodata_len)) = rodata_segment {
        buf.extend_from_slice(&1u32.to_le_bytes()); // p_type = PT_LOAD (1)
        buf.extend_from_slice(&4u32.to_le_bytes()); // p_flags = PF_R (4, non-executable)
        buf.extend_from_slice(&rodata_offset.to_le_bytes());
        buf.extend_from_slice(&rodata_vaddr.to_le_bytes());
        buf.extend_from_slice(&rodata_vaddr.to_le_bytes());
        buf.extend_from_slice(&rodata_len.to_le_bytes());
        buf.extend_from_slice(&rodata_len.to_le_bytes());
        buf.extend_from_slice(&A64_ELF_PAGE_ALIGN.to_le_bytes()); // p_align = 64 KiB
    }
}

// =========================================================================
// Shared NEON Vectorized `Ln` & `Exp` Subroutines (`v0.2d -> v0.2d`)
// =========================================================================

/// Returns the byte offset inside the `PF_R` math constant table for `slot_idx` (`2..=37`).
#[inline]
const fn neon_math_const_off(slot_idx: usize) -> u32 {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "math constant table has 36 entries * 16 bytes = 576 bytes"
    )]
    {
        (slot_idx.saturating_sub(2) * 16) as u32
    }
}

/// Appends the 36 x 16-byte (`2 x f64` duplicated) math constant table to `rodata`
/// and returns its starting byte offset within `rodata`.
fn append_math_const_table(rodata: &mut Vec<u8>) -> usize {
    while (rodata.len() & 15) != 0 {
        rodata.push(0);
    }
    let base = rodata.len();
    rodata.resize(base + 36 * 16, 0);
    for &(slot_idx, bits) in MATH_CONST_TABLE {
        let off = base + (neon_math_const_off(slot_idx) as usize);
        let b = bits.to_le_bytes();
        if let Some(dst) = rodata.get_mut(off..off + 16) {
            if let Some(lo) = dst.get_mut(0..8) {
                lo.copy_from_slice(&b);
            }
            if let Some(hi) = dst.get_mut(8..16) {
                hi.copy_from_slice(&b);
            }
        }
    }
    base
}

/// Emits a 2-way `NEON` `v0.2d -> v0.2d` natural logarithm subroutine (`ln(x)`)
/// using fdlibm's rational transformation `s = (m - 1) / (m + 1)` and degree-7 minimax series
/// `Lg1..Lg7` with hardware `fmla` and full IEEE-754 special cases.
///
/// Preserves all GPRs except `x16` and all FP/SIMD regs except `v0..v3` (`q4` saved/restored on stack).
/// Returns the `ADRP+ADD` patch position targeting `math_const_table` in `PF_R` rodata.
fn emit_neon_ln_subroutine(asm: &mut Arm64Asm) -> usize {
    // Save original input `x` (`q0`) at `[sp, #0]` and callee's `q4` at `[sp, #16]`.
    asm.stp_q_pre(0, 4, SP, -32);
    let adrp_pos = asm.adrp_add_placeholder(X16);

    // 0. Normalize subnormals (`0 < x < DBL_MIN`): scale `x *= 2^54` and remember mask in `v3`.
    asm.ldr_q_uoff(4, X16, neon_math_const_off(MATH_DBL_MIN));
    asm.fcmgt_v2d(3, 4, 0); // v3 = (DBL_MIN > x)
    asm.ldr_q_uoff(4, X16, neon_math_const_off(MATH_TWO54));
    asm.fmul_v2d(2, 0, 4);
    asm.bit_v16b(0, 2, 3); // if subnormal: v0 = x * 2^54

    // 1. Extract unbiased exponent `e0 = ((bits >> 52) & 0x7FF) - 1022` as f64 in `v1`.
    asm.ldr_q_uoff(4, X16, neon_math_const_off(MATH_EXP_MASK));
    asm.and_v16b(1, 0, 4);
    asm.ushr_v2d(1, 1, 52);
    asm.ldr_q_uoff(4, X16, neon_math_const_off(MATH_TWO52_BITS));
    asm.orr_v16b(1, 1, 4);
    asm.ldr_q_uoff(4, X16, neon_math_const_off(MATH_TWO52_PLUS_1022));
    asm.fsub_v2d(1, 1, 4);
    asm.ldr_q_uoff(4, X16, neon_math_const_off(MATH_FIFTY_FOUR));
    asm.and_v16b(3, 3, 4);
    asm.fsub_v2d(1, 1, 3);

    // 2. Extract mantissa `m in [0.5, 1.0)` in `v2`.
    asm.ldr_q_uoff(4, X16, neon_math_const_off(MATH_MANT_MASK));
    asm.and_v16b(2, 0, 4);
    asm.ldr_q_uoff(4, X16, neon_math_const_off(MATH_HALF_EXP));
    asm.orr_v16b(2, 2, 4);

    // 3. Center `m` into `[sqrt(0.5), sqrt(2))`: if `m < sqrt(0.5)`, `m *= 2` and `e -= 1.0`.
    asm.ldr_q_uoff(4, X16, neon_math_const_off(MATH_SQRT_HALF));
    asm.fcmgt_v2d(3, 4, 2); // v3 = (sqrt(0.5) > m)
    asm.and_v16b(0, 2, 3);
    asm.fadd_v2d(2, 2, 0);
    asm.ldr_q_uoff(4, X16, neon_math_const_off(MATH_ONE));
    asm.and_v16b(3, 3, 4);
    asm.fsub_v2d(1, 1, 3); // v1 = e

    // 4. `s = (m - 1) / (m + 1)` in `v2` and `z = s * s` in `v3`.
    asm.fsub_v2d(0, 2, 4); // m - 1 (v4 still holds 1.0)
    asm.fadd_v2d(2, 2, 4); // m + 1
    asm.fdiv_v2d(2, 0, 2); // v2 = s
    asm.fmul_v2d(3, 2, 2); // v3 = z = s * s

    // 5. Horner `R(z) = z * (Lg1 + z * (Lg2 + ... + z * Lg7))` alternating `v0` & `v4`.
    asm.ldr_q_uoff(0, X16, neon_math_const_off(MATH_LG7));
    asm.ldr_q_uoff(4, X16, neon_math_const_off(MATH_LG6));
    asm.fmla_v2d(4, 0, 3);
    asm.ldr_q_uoff(0, X16, neon_math_const_off(MATH_LG5));
    asm.fmla_v2d(0, 4, 3);
    asm.ldr_q_uoff(4, X16, neon_math_const_off(MATH_LG4));
    asm.fmla_v2d(4, 0, 3);
    asm.ldr_q_uoff(0, X16, neon_math_const_off(MATH_LG3));
    asm.fmla_v2d(0, 4, 3);
    asm.ldr_q_uoff(4, X16, neon_math_const_off(MATH_LG2));
    asm.fmla_v2d(4, 0, 3);
    asm.ldr_q_uoff(0, X16, neon_math_const_off(MATH_LG1));
    asm.fmla_v2d(0, 4, 3);
    asm.fmul_v2d(0, 0, 3); // v0 = R(z)
    asm.fadd_v2d(3, 2, 2); // v3 = 2.0 * s
    asm.fmla_v2d(3, 0, 2); // v3 = 2.0 * s + R(z) * s = ln(m)

    // 6. Combine with `e * ln(2)` using Cody-Waite `LN2_LO` + `LN2_HI`:
    //    v3 = e * LN2_LO + ln(m); v3 = e * LN2_HI + v3 -> v0.
    asm.ldr_q_uoff(4, X16, neon_math_const_off(MATH_LN2_LO));
    asm.fmla_v2d(3, 1, 4);
    asm.ldr_q_uoff(4, X16, neon_math_const_off(MATH_LN2_HI));
    asm.fmla_v2d(3, 1, 4);
    asm.mov_v16b(0, 3);

    // 7. IEEE-754 special cases using saved original `x` from `[sp, #0]`.
    asm.ldr_q_uoff(1, SP, 0);
    // 7a. `x == 0.0` (including `-0.0`) -> `-Inf`
    asm.ldr_q_uoff(4, X16, neon_math_const_off(MATH_ZERO));
    asm.fcmeq_v2d(2, 1, 4);
    asm.ldr_q_uoff(3, X16, neon_math_const_off(MATH_NEG_INF));
    asm.bit_v16b(0, 3, 2);
    // 7b. `x == +Inf` -> `+Inf`
    asm.ldr_q_uoff(3, X16, neon_math_const_off(MATH_EXP_MASK));
    asm.fcmeq_v2d(2, 1, 3);
    asm.bit_v16b(0, 3, 2);
    // 7c. `!(x >= 0.0)` (i.e. `x < 0.0 || x.is_nan()`) -> `QNaN`
    asm.fcmge_v2d(2, 1, 4); // v4 still holds 0.0
    asm.ldr_q_uoff(3, X16, neon_math_const_off(MATH_QNAN));
    asm.bif_v16b(0, 3, 2);

    // Restore `q4` (discarding saved `q0` into `q3` scratch) and return.
    asm.ldp_q_post(3, 4, SP, 32);
    asm.ret();
    adrp_pos
}

/// Emits a 2-way `NEON` `v0.2d -> v0.2d` exponential subroutine (`exp(x)`)
/// using Cody-Waite range reduction `x = k * ln(2) + r` (`|r| <= ln(2)/2`) and degree-12
/// Horner polynomial with hardware `fmla` and full IEEE-754 overflow/underflow/NaN handling.
fn emit_neon_exp_subroutine(asm: &mut Arm64Asm) -> usize {
    asm.stp_q_pre(0, 4, SP, -32);
    let adrp_pos = asm.adrp_add_placeholder(X16);

    // 1. Clamp `x` into `[-745.1332191019412, 709.78271289338397]`.
    asm.ldr_q_uoff(4, X16, neon_math_const_off(MATH_EXP_CLAMP_LO));
    asm.fmaxnm_v2d(0, 0, 4);
    asm.ldr_q_uoff(4, X16, neon_math_const_off(MATH_EXP_CLAMP_HI));
    asm.fminnm_v2d(0, 0, 4);

    // 2. Range reduction `k = round_nearest_even(x * LOG2_E)` in `v1` and `r = (x - k*LN2_HI) - k*LN2_LO` in `v0`.
    asm.ldr_q_uoff(4, X16, neon_math_const_off(MATH_LOG2_E));
    asm.fmul_v2d(1, 0, 4);
    asm.frintn_v2d(1, 1);
    asm.ldr_q_uoff(4, X16, neon_math_const_off(MATH_LN2_HI));
    asm.fmul_v2d(2, 1, 4);
    asm.fsub_v2d(0, 0, 2);
    asm.ldr_q_uoff(4, X16, neon_math_const_off(MATH_LN2_LO));
    asm.fmul_v2d(2, 1, 4);
    asm.fsub_v2d(0, 0, 2);

    // 3. Split `k = k1 + k2` (`k1 = floor(k * 0.5)` in `v3`, `k2 = k - k1` in `v1`) -> `2^k1`, `2^k2`.
    asm.ldr_q_uoff(4, X16, neon_math_const_off(MATH_HALF_EXP));
    asm.fmul_v2d(3, 1, 4);
    asm.frintm_v2d(3, 3);
    asm.fsub_v2d(1, 1, 3);
    asm.ldr_q_uoff(4, X16, neon_math_const_off(MATH_TWO52_PLUS_1023));
    asm.fadd_v2d(3, 3, 4);
    asm.shl_v2d(3, 3, 52); // v3 = 2^k1
    asm.fadd_v2d(1, 1, 4);
    asm.shl_v2d(1, 1, 52); // v1 = 2^k2

    // 4. Horner evaluation of `exp(r)` in `v2` (alternating `v2` & `v4`, 12 steps -> ends in `v2`).
    asm.ldr_q_uoff(2, X16, neon_math_const_off(MATH_EXP_C12));
    let coeffs: [usize; 12] = [
        MATH_EXP_C11,
        MATH_EXP_C10,
        MATH_EXP_C9,
        MATH_EXP_C8,
        MATH_EXP_C7,
        MATH_EXP_C6,
        MATH_EXP_C5,
        MATH_EXP_C4,
        MATH_EXP_C3,
        MATH_HALF_EXP,
        MATH_ONE,
        MATH_ONE,
    ];
    let mut cur = 2u8;
    let mut alt = 4u8;
    for &c_slot in &coeffs {
        asm.ldr_q_uoff(alt, X16, neon_math_const_off(c_slot));
        asm.fmla_v2d(alt, cur, 0);
        std::mem::swap(&mut cur, &mut alt);
    }
    // 12 swaps -> `cur` is back at `2`!
    asm.fmul_v2d(0, cur, 3); // exp(r) * 2^k1
    asm.fmul_v2d(0, 0, 1); // (exp(r) * 2^k1) * 2^k2

    // 5. IEEE-754 special cases using saved original `x` from `[sp, #0]`.
    asm.ldr_q_uoff(1, SP, 0);
    // 5a. `x < -745.1332191019412` (including `-Inf`) -> `+0.0`
    asm.ldr_q_uoff(4, X16, neon_math_const_off(MATH_EXP_CLAMP_LO));
    asm.fcmgt_v2d(2, 4, 1); // CLAMP_LO > x
    asm.bic_v16b(0, 0, 2);
    // 5b. `x > 709.782712893384` (including `+Inf`) -> `+Inf`
    asm.ldr_q_uoff(4, X16, neon_math_const_off(MATH_EXP_CLAMP_HI));
    asm.fcmgt_v2d(2, 1, 4); // x > CLAMP_HI
    asm.ldr_q_uoff(3, X16, neon_math_const_off(MATH_EXP_MASK));
    asm.bit_v16b(0, 3, 2);
    // 5c. `x.is_nan()` -> `QNaN`
    asm.fcmeq_v2d(2, 1, 1); // true iff not NaN
    asm.ldr_q_uoff(3, X16, neon_math_const_off(MATH_QNAN));
    asm.bif_v16b(0, 3, 2);

    asm.ldp_q_post(3, 4, SP, 32);
    asm.ret();
    adrp_pos
}

// =========================================================================
// Top-Level AArch64 Entry Point
// =========================================================================

#[expect(
    clippy::too_many_arguments,
    reason = "internal AArch64 entrypoint threads target, CPU features, and rl_sha256 metadata"
)]
pub(crate) fn compile_aarch64_to_elf64_bytes(
    program: &RulProgram,
    summary: &VerifiedSummary,
    verify_ns: u64,
    t_cg: Instant,
    target: AotTarget,
    target_cpu: TargetCpu,
    cpu_features: AotCpuFeatures,
    rl_sha256: [u8; 32],
) -> Result<(Vec<u8>, AotCompileReport), AotError> {
    if program.uses_structured_control_or_locals() {
        return compile_aarch64_structured(
            program,
            summary,
            verify_ns,
            t_cg,
            None,
            target,
            None,
            target_cpu,
            cpu_features,
            rl_sha256,
        );
    }
    compile_aarch64_columnar(
        program,
        verify_ns,
        t_cg,
        target,
        target_cpu,
        cpu_features,
        rl_sha256,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal AArch64 shared-library entrypoint threads target, CPU features, and rl_sha256"
)]
pub(crate) fn compile_shared_lib_aarch64_elf64_bytes(
    program: &RulProgram,
    summary: &VerifiedSummary,
    verify_ns: u64,
    t_cg: Instant,
    target: AotTarget,
    dylib_id: Option<&str>,
    target_cpu: TargetCpu,
    cpu_features: AotCpuFeatures,
    rl_sha256: [u8; 32],
) -> Result<(Vec<u8>, AotCompileReport), AotError> {
    let export_meta = program
        .decode_export_meta()
        .map_err(|_e| AotError::UnsupportedGraph("invalid Section 5d export_meta"))?;
    compile_aarch64_structured(
        program,
        summary,
        verify_ns,
        t_cg,
        Some(&export_meta),
        target,
        dylib_id,
        target_cpu,
        cpu_features,
        rl_sha256,
    )
}

// =========================================================================
// v0.4 Columnar `NEON` `ELF64` Backend (30 Opcodes)
// =========================================================================

#[inline]
fn col_node_off(node_idx: usize) -> u32 {
    // Frame layout above `sp` (all 16-byte aligned):
    // [sp + 0 .. sp + 128)  : `struct stat` buffer for `SYS_newfstatat` + stdout 8B slot at `[sp + 0]`
    // [sp + 128]            : NUL byte for `AT_EMPTY_PATH`
    // [sp + 144 + idx * 16] : 16-byte (`2 x f64` NEON `q` / scalar `d`) SSA slot for node `idx`
    // [sp + 144 + node_count * 16 + red_k * 64 + lane * 8] : 64-byte (`8 x f64`) accumulator per reduction
    #[expect(
        clippy::cast_possible_truncation,
        reason = "verified columnar programs fit well within 32-bit stack frame offsets"
    )]
    {
        144u32.saturating_add((node_idx as u32).saturating_mul(16))
    }
}

#[inline]
fn col_red_acc_off(node_count: usize, red_k: usize, lane: u32) -> u32 {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "verified columnar programs fit well within 32-bit stack frame offsets"
    )]
    {
        144u32
            .saturating_add((node_count as u32).saturating_mul(16))
            .saturating_add((red_k as u32).saturating_mul(64))
            .saturating_add(lane.saturating_mul(8))
    }
}

fn neon_free_if_dying(
    node_idx: usize,
    cur_idx: usize,
    last_use: &[usize],
    free_v_mask: &mut u32,
    node_v: &mut [Option<u8>],
) {
    if last_use.get(node_idx).copied().unwrap_or(usize::MAX) <= cur_idx {
        if let Some(slot) = node_v.get_mut(node_idx) {
            if let Some(reg) = slot.take() {
                if (4..=27).contains(&reg) {
                    *free_v_mask |= 1u32 << reg;
                }
            }
        }
    }
}

fn neon_alloc_v_slot(node_idx: usize, free_v_mask: &mut u32, node_v: &mut [Option<u8>]) -> u8 {
    if *free_v_mask != 0 {
        let reg = (*free_v_mask).trailing_zeros() as u8;
        *free_v_mask &= !(1u32 << reg);
        if let Some(slot) = node_v.get_mut(node_idx) {
            *slot = Some(reg);
        }
        reg
    } else {
        0 // Spill fallback via scratch `v0`
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "single-pass linear AArch64 NEON + scalar columnar ELF64 emitter"
)]
fn compile_aarch64_columnar(
    program: &RulProgram,
    verify_ns: u64,
    t_cg: Instant,
    target: AotTarget,
    target_cpu: TargetCpu,
    cpu_features: AotCpuFeatures,
    rl_sha256: [u8; 32],
) -> Result<(Vec<u8>, AotCompileReport), AotError> {
    let is_macos = target.is_macho();
    let ColumnarAnalysis {
        live,
        phases,
        col_metas,
        eval_in_loop,
        reductions,
        post_reduce_nodes,
        filter_mask_node,
        has_gather,
        arena_byte_offsets,
        total_arena_bytes,
        domain_start,
        final_domain_end,
    } = analyze_columnar_program(program)?;

    let node_count = program.nodes.len();
    let simd_vectorized = !has_gather
        && filter_mask_node.is_none()
        && final_domain_end.saturating_sub(domain_start) >= 2;

    let has_live_ln = program
        .nodes
        .iter()
        .enumerate()
        .any(|(idx, f)| live.get(idx).copied().unwrap_or(false) && f.opcode == Opcode::Ln);
    let has_live_exp = program
        .nodes
        .iter()
        .enumerate()
        .any(|(idx, f)| live.get(idx).copied().unwrap_or(false) && f.opcode == Opcode::Exp);
    let has_rodata = has_live_ln || has_live_exp;
    let code_offset = if has_rodata {
        ELF_EHDR_SIZE + 2 * ELF_PHDR_SIZE
    } else {
        ELF_CODE_OFFSET
    };

    let mut asm = Arm64Asm::with_capacity(1024 + node_count.saturating_mul(24));
    asm.is_macos = is_macos;
    let mut ln_call_patches: Vec<usize> = Vec::new();
    let mut exp_call_patches: Vec<usize> = Vec::new();

    // 1. Entry prologue: capture `argc` (`x23`) and `argv[1]` (`x24`), ensure 16-byte `sp`, allocate frame.
    if is_macos {
        // macOS `LC_MAIN`: `X0 = argc`, `X1 = argv`.
        asm.sxtw(X23, X0);
        asm.movz(X24, 0, 0);
        asm.cmp_imm(X23, 2);
        asm.b_cond_insns(CC_LT, 2);
        asm.ldr_x_uoff(X24, X1, 8);
    } else {
        // Linux AArch64 `_start` stack: `[sp] = argc`, `[sp + 8] = argv[0]`, `[sp + 16] = argv[1]`.
        asm.ldr_x_uoff(X23, SP, 0);
        asm.ldr_x_uoff(X24, SP, 16);
    }
    asm.mov_from_sp(X16);
    asm.and_neg16(X16, X16);
    asm.mov_to_sp(X16);

    let raw_frame = 144usize
        .saturating_add(node_count.saturating_mul(16))
        .saturating_add(reductions.len().saturating_mul(64));
    let frame_bytes = u32::try_from(raw_frame.div_ceil(16).saturating_mul(16))
        .map_err(|_e| AotError::UnsupportedGraph("AArch64 columnar stack frame overflow"))?;
    asm.sub_sp(frame_bytes);

    // 2. Zero-copy `mmap` of arena data file (`argv[1]`) if `total_arena_bytes > 0`.
    if total_arena_bytes > 0 {
        // Require `argc >= 2`, else exit(64).
        asm.cmp_imm(X23, 2);
        asm.b_cond_insns(CC_HS, 4);
        asm.sys_exit_group(64);

        if is_macos {
            asm.mov_imm64(X0, DARWIN_AT_FDCWD_U64);
            asm.movz(X2, 0, 0); // O_RDONLY
            asm.movz(X3, 0, 0); // mode
            asm.darwin_openat_variadic(X0, X24, X2, X3);
            asm.cmp_imm(X0, 0);
            asm.b_cond_insns(CC_GE, 4);
            asm.sys_exit_group(66);
            asm.mov_x(X25, X0); // x25 = fd

            // Verify file size >= `total_arena_bytes` via `_fstat(fd, sp)` (Darwin 144B `struct stat`).
            asm.mov_x(X0, X25);
            asm.mov_from_sp(X1);
            asm.darwin_call(DarwinSym::Fstat);
            asm.sxtw(X0, X0);
            asm.cmp_imm(X0, 0);
            asm.b_cond_insns(CC_EQ, 4);
            asm.sys_exit_group(66);

            asm.ldr_x_uoff(X9, SP, DARWIN_STAT_ST_SIZE_OFF);
            asm.cmp_imm(X9, 0);
            asm.b_cond_insns(CC_GE, 4);
            asm.sys_exit_group(66);
            asm.mov_imm64(X10, total_arena_bytes);
            asm.cmp_x(X9, X10);
            asm.b_cond_insns(CC_HS, 4);
            asm.sys_exit_group(66);

            // `_mmap(NULL, total_arena_bytes, PROT_READ=1, MAP_PRIVATE=2, fd=x25, offset=0)`
            asm.movz(X0, 0, 0);
            asm.mov_imm64(X1, total_arena_bytes);
            asm.movz(X2, 1, 0);
            asm.movz(X3, 2, 0);
            asm.mov_x(X4, X25);
            asm.movz(X5, 0, 0);
            asm.darwin_call(DarwinSym::Mmap);
            asm.cmn_imm(X0, 1); // MAP_FAILED == -1
            asm.b_cond_insns(CC_NE, 4);
            asm.sys_exit_group(66);
            asm.mov_x(X19, X0);

            asm.mov_x(X0, X25);
            asm.darwin_call(DarwinSym::Close);
        } else {
            // SYS_openat(AT_FDCWD=-100, argv[1]=x24, O_RDONLY=0, mode=0) -> x0=fd
            asm.mov_imm64(X0, AT_FDCWD_U64);
            asm.mov_x(X1, X24);
            asm.movz(X2, 0, 0);
            asm.movz(X3, 0, 0);
            asm.movz(X8, SYS_OPENAT as u16, 0);
            asm.svc0();
            asm.cmp_imm(X0, 0);
            asm.b_cond_insns(CC_GE, 4);
            asm.sys_exit_group(66);
            asm.mov_x(X25, X0); // x25 = fd

            // Verify file size >= `total_arena_bytes` via `SYS_newfstatat(fd, "", statbuf=sp, AT_EMPTY_PATH=0x1000)`
            // before `SYS_mmap` so a short/truncated arena file exits cleanly with code 66 (matching x86_64).
            asm.str_x_uoff(XZR, SP, AARCH64_STAT_SIZE); // NUL-terminated "" at [sp + 128]
            asm.mov_x(X0, X25);
            asm.add_imm(X1, SP, AARCH64_STAT_SIZE as u16);
            asm.mov_from_sp(X2);
            asm.movz(X3, AT_EMPTY_PATH as u16, 0);
            asm.movz(X8, SYS_NEWFSTATAT as u16, 0);
            asm.svc0();
            asm.cmp_imm(X0, 0);
            asm.b_cond_insns(CC_EQ, 4);
            asm.sys_exit_group(66);

            // Load `st_size` from `[sp + 48]` and compare against `total_arena_bytes`.
            asm.ldr_x_uoff(X9, SP, AARCH64_STAT_ST_SIZE_OFF);
            asm.cmp_imm(X9, 0);
            asm.b_cond_insns(CC_GE, 4);
            asm.sys_exit_group(66);
            asm.mov_imm64(X10, total_arena_bytes);
            asm.cmp_x(X9, X10);
            asm.b_cond_insns(CC_HS, 4);
            asm.sys_exit_group(66);

            // SYS_mmap(NULL, total_arena_bytes, PROT_READ=1, MAP_PRIVATE=2, fd=x25, offset=0)
            asm.movz(X0, 0, 0);
            asm.mov_imm64(X1, total_arena_bytes);
            asm.movz(X2, 1, 0);
            asm.movz(X3, 2, 0);
            asm.mov_x(X4, X25);
            asm.movz(X5, 0, 0);
            asm.movz(X8, SYS_MMAP as u16, 0);
            asm.svc0();
            asm.cmn_imm(X0, 4095);
            asm.b_cond_insns(CC_LO, 4);
            asm.sys_exit_group(66);
            asm.mov_x(X19, X0); // x19 = mmap arena base pointer

            // SYS_close(fd=x25)
            asm.mov_x(X0, X25);
            asm.movz(X8, SYS_CLOSE as u16, 0);
            asm.svc0();
        }
    }

    // 3. LICM: pre-broadcast all live `ConstF64` nodes into both 64-bit lanes of their 16B stack slot.
    for (idx, frame) in program.nodes.iter().enumerate() {
        if !live.get(idx).copied().unwrap_or(false) {
            continue;
        }
        if frame.opcode == Opcode::ConstF64 {
            let bits = frame.decode_const_f64().to_bits();
            let off = col_node_off(idx);
            asm.mov_imm64(X9, bits);
            asm.dup_v2d_x(0, X9);
            asm.str_q_uoff(0, SP, off);
        }
    }

    // 4. Initialize 8-lane reduction accumulators and active step counter `x22 = 0`.
    asm.movz(X22, 0, 0);
    for (red_k, spec) in reductions.iter().enumerate() {
        let init_bits = match spec.reduction {
            AotReduction::Sum => 0.0_f64.to_bits(),
            AotReduction::Max => f64::NEG_INFINITY.to_bits(),
            AotReduction::Min => f64::INFINITY.to_bits(),
        };
        asm.mov_imm64(X9, init_bits);
        asm.dup_v2d_x(0, X9);
        for pair in 0..4u32 {
            asm.str_q_uoff(0, SP, col_red_acc_off(node_count, red_k, pair * 2));
        }
    }

    // 5. Initialize domain bounds: `x20 = domain_start`, `x21 = final_domain_end`.
    asm.mov_imm64(X20, domain_start);
    asm.mov_imm64(X21, final_domain_end);

    // 5a. Primary 128-Bit `NEON` `v*.2d` Vector Loop (`2 x f64` per step, linear-scan `v4..v27`,
    //     4 x `v*.2d` pinned 8-lane accumulators `v28..v31` when `reductions.len() == 1`).
    if simd_vectorized {
        let mut last_use = vec![0usize; node_count];
        for (idx, frame) in program.nodes.iter().enumerate() {
            if !eval_in_loop.get(idx).copied().unwrap_or(false)
                || phases.get(idx).copied() != Some(AotNodePhase::Column)
            {
                continue;
            }
            match frame.opcode {
                Opcode::ArenaInput | Opcode::ConstF64 | Opcode::ArenaSlice => {}
                Opcode::ArenaMutate => {
                    if let Some(lu) = last_use.get_mut(frame.in_b as usize) {
                        *lu = idx;
                    }
                }
                Opcode::Abs
                | Opcode::Sqrt
                | Opcode::Floor
                | Opcode::Ceil
                | Opcode::Ln
                | Opcode::Exp => {
                    if let Some(lu) = last_use.get_mut(frame.in_a as usize) {
                        *lu = idx;
                    }
                }
                Opcode::Add
                | Opcode::Sub
                | Opcode::Mul
                | Opcode::Div
                | Opcode::Min
                | Opcode::Max
                | Opcode::CmpGt
                | Opcode::CmpLt
                | Opcode::CmpEq
                | Opcode::MaskAnd
                | Opcode::MaskOr
                | Opcode::SelectZero
                | Opcode::FilterCompact => {
                    if let Some(lu) = last_use.get_mut(frame.in_a as usize) {
                        *lu = idx;
                    }
                    if let Some(lu) = last_use.get_mut(frame.in_b as usize) {
                        *lu = idx;
                    }
                }
                Opcode::Fma => {
                    let (in_b, in_c) = frame.decode_fma_bc();
                    if let Some(lu) = last_use.get_mut(frame.in_a as usize) {
                        *lu = idx;
                    }
                    if let Some(lu) = last_use.get_mut(in_b as usize) {
                        *lu = idx;
                    }
                    if let Some(lu) = last_use.get_mut(in_c as usize) {
                        *lu = idx;
                    }
                }
                _ => {}
            }
        }
        for spec in &reductions {
            if let Some(lu) = last_use.get_mut(spec.reduce_input_idx) {
                *lu = node_count;
            }
        }

        if reductions.len() == 1 {
            asm.ldr_q_uoff(28, SP, col_red_acc_off(node_count, 0, 0));
            asm.ldr_q_uoff(29, SP, col_red_acc_off(node_count, 0, 2));
            asm.ldr_q_uoff(30, SP, col_red_acc_off(node_count, 0, 4));
            asm.ldr_q_uoff(31, SP, col_red_acc_off(node_count, 0, 6));
        }

        let mut free_v_mask: u32 = A64_ALLOC_FP_MASK;
        let mut node_v: Vec<Option<u8>> = vec![None; node_count];

        let vec_loop_top = asm.pos();
        // if x20 + 2 > x21 -> exit vector loop
        asm.add_imm(X9, X20, 2);
        asm.cmp_x(X9, X21);
        let vec_exit_patch = asm.b_cond_placeholder(CC_HI);

        for (idx, frame) in program.nodes.iter().enumerate() {
            if !eval_in_loop.get(idx).copied().unwrap_or(false)
                || phases.get(idx).copied() != Some(AotNodePhase::Column)
            {
                continue;
            }
            let a = frame.in_a as usize;
            let b = frame.in_b as usize;
            let off = col_node_off(idx);
            let off_a = col_node_off(a);
            let off_b = col_node_off(b);

            match frame.opcode {
                Opcode::ConstF64 => {}
                Opcode::ArenaInput | Opcode::ArenaSlice => {
                    let meta = col_metas.get(idx).copied().unwrap_or(AotColMeta {
                        origin_arena: None,
                        slice_offset: 0,
                        col_len: 0,
                    });
                    let orig_arena = meta.origin_arena.unwrap_or(a);
                    let arena_off = arena_byte_offsets
                        .get(orig_arena)
                        .copied()
                        .unwrap_or(0)
                        .saturating_add(meta.slice_offset.saturating_mul(8));

                    let dst = neon_alloc_v_slot(idx, &mut free_v_mask, &mut node_v);
                    if arena_off == 0 {
                        asm.add_x_lsl(X9, X19, X20, 3);
                    } else {
                        asm.mov_imm64(X10, arena_off);
                        asm.add_x(X9, X19, X10);
                        asm.add_x_lsl(X9, X9, X20, 3);
                    }
                    asm.ldr_q_uoff(dst, X9, 0);
                    if dst == 0 {
                        asm.str_q_uoff(0, SP, off);
                    }
                }
                Opcode::ArenaMutate | Opcode::FilterCompact => {
                    let rb = if let Some(r) = node_v.get(b).copied().flatten() {
                        r
                    } else {
                        asm.ldr_q_uoff(0, SP, off_b);
                        0
                    };
                    neon_free_if_dying(b, idx, &last_use, &mut free_v_mask, &mut node_v);
                    let dst = neon_alloc_v_slot(idx, &mut free_v_mask, &mut node_v);
                    if dst == 0 {
                        asm.str_q_uoff(rb, SP, off);
                    } else {
                        asm.mov_v16b(dst, rb);
                    }
                }
                Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::Div => {
                    let ra = if let Some(r) = node_v.get(a).copied().flatten() {
                        r
                    } else {
                        asm.ldr_q_uoff(0, SP, off_a);
                        0
                    };
                    let rb = if let Some(r) = node_v.get(b).copied().flatten() {
                        r
                    } else if b == a {
                        ra
                    } else {
                        asm.ldr_q_uoff(1, SP, off_b);
                        1
                    };
                    neon_free_if_dying(a, idx, &last_use, &mut free_v_mask, &mut node_v);
                    if b != a {
                        neon_free_if_dying(b, idx, &last_use, &mut free_v_mask, &mut node_v);
                    }
                    let dst = neon_alloc_v_slot(idx, &mut free_v_mask, &mut node_v);
                    match frame.opcode {
                        Opcode::Add => asm.fadd_v2d(dst, ra, rb),
                        Opcode::Sub => asm.fsub_v2d(dst, ra, rb),
                        Opcode::Mul => asm.fmul_v2d(dst, ra, rb),
                        _ => asm.fdiv_v2d(dst, ra, rb),
                    }
                    if dst == 0 {
                        asm.str_q_uoff(0, SP, off);
                    }
                }
                Opcode::Min | Opcode::Max => {
                    // Exact Tier 0 / x86_64 semantics: Min = (a < b ? a : b), Max = (a > b ? a : b).
                    let ra = if let Some(r) = node_v.get(a).copied().flatten() {
                        r
                    } else {
                        asm.ldr_q_uoff(0, SP, off_a);
                        0
                    };
                    let rb = if let Some(r) = node_v.get(b).copied().flatten() {
                        r
                    } else if b == a {
                        ra
                    } else {
                        asm.ldr_q_uoff(1, SP, off_b);
                        1
                    };
                    neon_free_if_dying(a, idx, &last_use, &mut free_v_mask, &mut node_v);
                    if b != a {
                        neon_free_if_dying(b, idx, &last_use, &mut free_v_mask, &mut node_v);
                    }
                    let dst = neon_alloc_v_slot(idx, &mut free_v_mask, &mut node_v);
                    // Compute comparison mask into scratch `v2` (never aliases ra/rb), then BSL.
                    if frame.opcode == Opcode::Min {
                        asm.fcmgt_v2d(2, rb, ra); // b > a  <=>  a < b
                    } else {
                        asm.fcmgt_v2d(2, ra, rb); // a > b
                    }
                    asm.bsl_v16b(2, ra, rb);
                    if dst == 0 {
                        asm.str_q_uoff(2, SP, off);
                    } else {
                        asm.mov_v16b(dst, 2);
                    }
                }
                Opcode::Fma => {
                    let (in_b, in_c) = frame.decode_fma_bc();
                    let b_idx = in_b as usize;
                    let c_idx = in_c as usize;
                    let off_b_fma = col_node_off(b_idx);
                    let off_c_fma = col_node_off(c_idx);

                    let ra = if let Some(r) = node_v.get(a).copied().flatten() {
                        r
                    } else {
                        asm.ldr_q_uoff(0, SP, off_a);
                        0
                    };
                    let rb = if let Some(r) = node_v.get(b_idx).copied().flatten() {
                        r
                    } else if b_idx == a {
                        ra
                    } else {
                        asm.ldr_q_uoff(1, SP, off_b_fma);
                        1
                    };
                    let rc = if let Some(r) = node_v.get(c_idx).copied().flatten() {
                        r
                    } else if c_idx == a {
                        ra
                    } else if c_idx == b_idx {
                        rb
                    } else {
                        asm.ldr_q_uoff(2, SP, off_c_fma);
                        2
                    };
                    neon_free_if_dying(a, idx, &last_use, &mut free_v_mask, &mut node_v);
                    if b_idx != a {
                        neon_free_if_dying(b_idx, idx, &last_use, &mut free_v_mask, &mut node_v);
                    }
                    if c_idx != a && c_idx != b_idx {
                        neon_free_if_dying(c_idx, idx, &last_use, &mut free_v_mask, &mut node_v);
                    }
                    let dst = neon_alloc_v_slot(idx, &mut free_v_mask, &mut node_v);
                    if dst == rc && dst != 0 {
                        asm.fmla_v2d(dst, ra, rb);
                    } else if dst != 0 && dst != ra && dst != rb {
                        asm.mov_v16b(dst, rc);
                        asm.fmla_v2d(dst, ra, rb);
                    } else {
                        asm.mov_v16b(3, rc);
                        asm.fmla_v2d(3, ra, rb);
                        if dst == 0 {
                            asm.str_q_uoff(3, SP, off);
                        } else {
                            asm.mov_v16b(dst, 3);
                        }
                    }
                }
                Opcode::CmpGt | Opcode::CmpLt | Opcode::CmpEq => {
                    let ra = if let Some(r) = node_v.get(a).copied().flatten() {
                        r
                    } else {
                        asm.ldr_q_uoff(0, SP, off_a);
                        0
                    };
                    let rb = if let Some(r) = node_v.get(b).copied().flatten() {
                        r
                    } else if b == a {
                        ra
                    } else {
                        asm.ldr_q_uoff(1, SP, off_b);
                        1
                    };
                    neon_free_if_dying(a, idx, &last_use, &mut free_v_mask, &mut node_v);
                    if b != a {
                        neon_free_if_dying(b, idx, &last_use, &mut free_v_mask, &mut node_v);
                    }
                    let dst = neon_alloc_v_slot(idx, &mut free_v_mask, &mut node_v);
                    match frame.opcode {
                        Opcode::CmpGt => asm.fcmgt_v2d(dst, ra, rb),
                        Opcode::CmpLt => asm.fcmgt_v2d(dst, rb, ra),
                        _ => asm.fcmeq_v2d(dst, ra, rb),
                    }
                    if dst == 0 {
                        asm.str_q_uoff(0, SP, off);
                    }
                }
                Opcode::SelectZero | Opcode::MaskAnd | Opcode::MaskOr => {
                    let ra = if let Some(r) = node_v.get(a).copied().flatten() {
                        r
                    } else {
                        asm.ldr_q_uoff(0, SP, off_a);
                        0
                    };
                    let rb = if let Some(r) = node_v.get(b).copied().flatten() {
                        r
                    } else if b == a {
                        ra
                    } else {
                        asm.ldr_q_uoff(1, SP, off_b);
                        1
                    };
                    neon_free_if_dying(a, idx, &last_use, &mut free_v_mask, &mut node_v);
                    if b != a {
                        neon_free_if_dying(b, idx, &last_use, &mut free_v_mask, &mut node_v);
                    }
                    let dst = neon_alloc_v_slot(idx, &mut free_v_mask, &mut node_v);
                    if frame.opcode == Opcode::MaskOr {
                        asm.orr_v16b(dst, ra, rb);
                    } else {
                        asm.and_v16b(dst, ra, rb);
                    }
                    if dst == 0 {
                        asm.str_q_uoff(0, SP, off);
                    }
                }
                Opcode::Abs | Opcode::Sqrt | Opcode::Floor | Opcode::Ceil => {
                    let ra = if let Some(r) = node_v.get(a).copied().flatten() {
                        r
                    } else {
                        asm.ldr_q_uoff(0, SP, off_a);
                        0
                    };
                    neon_free_if_dying(a, idx, &last_use, &mut free_v_mask, &mut node_v);
                    let dst = neon_alloc_v_slot(idx, &mut free_v_mask, &mut node_v);
                    match frame.opcode {
                        Opcode::Abs => asm.fabs_v2d(dst, ra),
                        Opcode::Sqrt => asm.fsqrt_v2d(dst, ra),
                        Opcode::Floor => asm.frintm_v2d(dst, ra),
                        _ => asm.frintp_v2d(dst, ra),
                    }
                    if dst == 0 {
                        asm.str_q_uoff(0, SP, off);
                    }
                }
                Opcode::Ln | Opcode::Exp => {
                    if let Some(ra) = node_v.get(a).copied().flatten() {
                        asm.mov_v16b(0, ra);
                    } else {
                        asm.ldr_q_uoff(0, SP, off_a);
                    }
                    neon_free_if_dying(a, idx, &last_use, &mut free_v_mask, &mut node_v);
                    let bl_pos = asm.bl_placeholder();
                    if frame.opcode == Opcode::Ln {
                        ln_call_patches.push(bl_pos);
                    } else {
                        exp_call_patches.push(bl_pos);
                    }
                    let dst = neon_alloc_v_slot(idx, &mut free_v_mask, &mut node_v);
                    if dst == 0 {
                        asm.str_q_uoff(0, SP, off);
                    } else {
                        asm.mov_v16b(dst, 0);
                    }
                }
                _ => {}
            }
        }

        // Accumulate into canonical 8-lane accumulators (`v28..v31` or stack slots).
        if let [spec] = reductions.as_slice() {
            let r_in = if let Some(r) = node_v.get(spec.reduce_input_idx).copied().flatten() {
                r
            } else {
                asm.ldr_q_uoff(0, SP, col_node_off(spec.reduce_input_idx));
                0
            };
            match spec.reduction {
                AotReduction::Sum => {
                    // Cycle `x22 & 3` across `v28` (0..2), `v29` (2..4), `v30` (4..6), `v31` (6..8).
                    asm.and_low_bits(X9, X22, 2); // x9 = x22 & 3
                    asm.cmp_imm(X9, 1);
                    let p_eq1 = asm.b_cond_placeholder(CC_EQ);
                    let p_hi1 = asm.b_cond_placeholder(CC_HI);
                    // lane 0..2 -> v28
                    asm.fadd_v2d(28, 28, r_in);
                    let p_done0 = asm.b_placeholder();
                    // lane 2..4 -> v29
                    let pos1 = asm.pos();
                    asm.patch_b_cond(p_eq1, pos1)?;
                    asm.fadd_v2d(29, 29, r_in);
                    let p_done1 = asm.b_placeholder();
                    // x9 == 2 or 3
                    let pos_hi = asm.pos();
                    asm.patch_b_cond(p_hi1, pos_hi)?;
                    asm.cmp_imm(X9, 2);
                    let p_eq3 = asm.b_cond_placeholder(CC_NE);
                    asm.fadd_v2d(30, 30, r_in);
                    let p_done2 = asm.b_placeholder();
                    let pos3 = asm.pos();
                    asm.patch_b_cond(p_eq3, pos3)?;
                    asm.fadd_v2d(31, 31, r_in);
                    let pos_done = asm.pos();
                    asm.patch_b(p_done0, pos_done)?;
                    asm.patch_b(p_done1, pos_done)?;
                    asm.patch_b(p_done2, pos_done)?;
                    asm.add_imm(X22, X22, 1);
                }
                AotReduction::Max => {
                    asm.fmaxnm_v2d(28, 28, r_in);
                    asm.add_imm(X22, X22, 1);
                }
                AotReduction::Min => {
                    asm.fminnm_v2d(28, 28, r_in);
                    asm.add_imm(X22, X22, 1);
                }
            }
        } else {
            for spec in &reductions {
                if let Some(r) = node_v.get(spec.reduce_input_idx).copied().flatten() {
                    asm.str_q_uoff(r, SP, col_node_off(spec.reduce_input_idx));
                }
            }
            asm.and_low_bits(X9, X22, 2);
            asm.lsl_imm(X9, X9, 4); // (x22 & 3) * 16 bytes
            asm.add_imm(X22, X22, 1);
            for (red_k, spec) in reductions.iter().enumerate() {
                let off_in = col_node_off(spec.reduce_input_idx);
                let acc0 = col_red_acc_off(node_count, red_k, 0);
                asm.ldr_q_uoff(0, SP, off_in);
                match spec.reduction {
                    AotReduction::Sum => {
                        asm.addr_uoff(X10, SP, acc0);
                        asm.add_x(X10, X10, X9);
                        asm.ldr_q_uoff(1, X10, 0);
                        asm.fadd_v2d(1, 1, 0);
                        asm.str_q_uoff(1, X10, 0);
                    }
                    AotReduction::Max => {
                        asm.ldr_q_uoff(1, SP, acc0);
                        asm.fmaxnm_v2d(1, 1, 0);
                        asm.str_q_uoff(1, SP, acc0);
                    }
                    AotReduction::Min => {
                        asm.ldr_q_uoff(1, SP, acc0);
                        asm.fminnm_v2d(1, 1, 0);
                        asm.str_q_uoff(1, SP, acc0);
                    }
                }
            }
        }

        // Advance `x20 += 2` and loop back.
        asm.add_imm(X20, X20, 2);
        asm.b_to(vec_loop_top)?;

        let vec_exit_pos = asm.pos();
        asm.patch_b_cond(vec_exit_patch, vec_exit_pos)?;

        // Flush pinned accumulators back to stack slots.
        if reductions.len() == 1 {
            asm.str_q_uoff(28, SP, col_red_acc_off(node_count, 0, 0));
            if reductions.first().map(|s| s.reduction) == Some(AotReduction::Sum) {
                asm.str_q_uoff(29, SP, col_red_acc_off(node_count, 0, 2));
                asm.str_q_uoff(30, SP, col_red_acc_off(node_count, 0, 4));
                asm.str_q_uoff(31, SP, col_red_acc_off(node_count, 0, 6));
            }
        }
        // Convert `x22` from 2-element NEON step count to scalar element index (`x22 <<= 1`).
        asm.lsl_imm(X22, X22, 1);
    }

    // 5b. Scalar Cleanup / Indirect-Gather / FilterCompact Loop (`x20 .. x21`).
    let scalar_loop_top = asm.pos();
    asm.cmp_x(X20, X21);
    let scalar_exit_patch = asm.b_cond_placeholder(CC_HS);

    for (idx, frame) in program.nodes.iter().enumerate() {
        if !eval_in_loop.get(idx).copied().unwrap_or(false)
            || phases.get(idx).copied() != Some(AotNodePhase::Column)
        {
            continue;
        }
        let off = col_node_off(idx);
        let off_a = col_node_off(frame.in_a as usize);
        let off_b = col_node_off(frame.in_b as usize);

        match frame.opcode {
            Opcode::ConstF64 => {}
            Opcode::ArenaInput | Opcode::ArenaSlice => {
                let meta = col_metas.get(idx).copied().unwrap_or(AotColMeta {
                    origin_arena: None,
                    slice_offset: 0,
                    col_len: 0,
                });
                let orig_arena = meta.origin_arena.unwrap_or(frame.in_a as usize);
                let arena_off = arena_byte_offsets
                    .get(orig_arena)
                    .copied()
                    .unwrap_or(0)
                    .saturating_add(meta.slice_offset.saturating_mul(8));
                if arena_off == 0 {
                    asm.ldr_d_reg_lsl3(0, X19, X20);
                } else {
                    asm.mov_imm64(X10, arena_off);
                    asm.add_x(X9, X19, X10);
                    asm.ldr_d_reg_lsl3(0, X9, X20);
                }
                asm.str_d_uoff(0, SP, off);
            }
            Opcode::ArenaMutate | Opcode::FilterCompact => {
                asm.ldr_d_uoff(0, SP, off_b);
                asm.str_d_uoff(0, SP, off);
            }
            Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::Div | Opcode::Min | Opcode::Max => {
                asm.ldr_d_uoff(0, SP, off_a);
                asm.ldr_d_uoff(1, SP, off_b);
                match frame.opcode {
                    Opcode::Add => asm.fadd_d(0, 0, 1),
                    Opcode::Sub => asm.fsub_d(0, 0, 1),
                    Opcode::Mul => asm.fmul_d(0, 0, 1),
                    Opcode::Div => asm.fdiv_d(0, 0, 1),
                    Opcode::Min => asm.fmin_tier0_d(0, 0, 1),
                    _ => asm.fmax_tier0_d(0, 0, 1),
                }
                asm.str_d_uoff(0, SP, off);
            }
            Opcode::Fma => {
                let (in_b, in_c) = frame.decode_fma_bc();
                asm.ldr_d_uoff(0, SP, off_a);
                asm.ldr_d_uoff(1, SP, col_node_off(in_b as usize));
                asm.ldr_d_uoff(2, SP, col_node_off(in_c as usize));
                asm.fmadd_d(0, 0, 1, 2);
                asm.str_d_uoff(0, SP, off);
            }
            Opcode::CmpGt | Opcode::CmpLt | Opcode::CmpEq => {
                asm.ldr_d_uoff(0, SP, off_a);
                asm.ldr_d_uoff(1, SP, off_b);
                asm.fcmp_d(0, 1);
                let cc = match frame.opcode {
                    Opcode::CmpGt => CC_GT,
                    Opcode::CmpLt => CC_MI,
                    _ => CC_EQ,
                };
                asm.csetm_x(X9, cc);
                asm.str_x_uoff(X9, SP, off);
            }
            Opcode::SelectZero | Opcode::MaskAnd => {
                asm.ldr_x_uoff(X9, SP, off_a);
                asm.ldr_x_uoff(X10, SP, off_b);
                asm.and_x(X9, X9, X10);
                asm.str_x_uoff(X9, SP, off);
            }
            Opcode::MaskOr => {
                asm.ldr_x_uoff(X9, SP, off_a);
                asm.ldr_x_uoff(X10, SP, off_b);
                asm.orr_x(X9, X9, X10);
                asm.str_x_uoff(X9, SP, off);
            }
            Opcode::Abs => {
                asm.ldr_d_uoff(0, SP, off_a);
                asm.fabs_d(0, 0);
                asm.str_d_uoff(0, SP, off);
            }
            Opcode::Sqrt => {
                asm.ldr_d_uoff(0, SP, off_a);
                asm.fsqrt_d(0, 0);
                asm.str_d_uoff(0, SP, off);
            }
            Opcode::Floor => {
                asm.ldr_d_uoff(0, SP, off_a);
                asm.frintm_d(0, 0);
                asm.str_d_uoff(0, SP, off);
            }
            Opcode::Ceil => {
                asm.ldr_d_uoff(0, SP, off_a);
                asm.frintp_d(0, 0);
                asm.str_d_uoff(0, SP, off);
            }
            Opcode::Ln | Opcode::Exp => {
                asm.ldr_d_uoff(0, SP, off_a);
                asm.dup_v2d_lane0(0, 0);
                let bl_pos = asm.bl_placeholder();
                if frame.opcode == Opcode::Ln {
                    ln_call_patches.push(bl_pos);
                } else {
                    exp_call_patches.push(bl_pos);
                }
                asm.str_d_uoff(0, SP, off);
            }
            Opcode::Gather => {
                let proof = program
                    .proofs
                    .get(usize::from(frame.proof_idx.saturating_sub(1)))
                    .ok_or(AotError::UnsupportedGraph("missing gather ProofEntry"))?;
                let target_meta =
                    col_metas
                        .get(frame.in_a as usize)
                        .copied()
                        .unwrap_or(AotColMeta {
                            origin_arena: None,
                            slice_offset: 0,
                            col_len: 0,
                        });
                let target_arena_idx = target_meta
                    .origin_arena
                    .unwrap_or(usize::from(proof.target_arena));
                let target_off = arena_byte_offsets
                    .get(target_arena_idx)
                    .copied()
                    .unwrap_or(0)
                    .saturating_add(target_meta.slice_offset.saturating_mul(8));
                let bound_hi = u64::from(proof.bound_hi).min(target_meta.col_len);

                // Load index `f64`, check exact integer round-trip (rejects NaN, Inf, fractional),
                // and check unsigned `< bound_hi` -> else exit(71).
                asm.ldr_d_uoff(0, SP, off_b);
                asm.fcvtzs_x_d(X9, 0);
                asm.scvtf_d_x(1, X9);
                asm.fcmp_d(0, 1);
                asm.b_cond_insns(CC_EQ, 4);
                asm.sys_exit_group(AOT_EXIT_GATHER_OOB as u32);

                asm.mov_imm64(X10, bound_hi);
                asm.cmp_x(X9, X10);
                asm.b_cond_insns(CC_LO, 4);
                asm.sys_exit_group(AOT_EXIT_GATHER_OOB as u32);

                if target_off == 0 {
                    asm.ldr_d_reg_lsl3(0, X19, X9);
                } else {
                    asm.mov_imm64(X10, target_off);
                    asm.add_x(X10, X19, X10);
                    asm.ldr_d_reg_lsl3(0, X10, X9);
                }
                asm.str_d_uoff(0, SP, off);
            }
            _ => {}
        }
    }

    // 6. Accumulate scalar loop values into canonical `acc[x22 & 7]`.
    let mut skip_accum_patch: Option<usize> = None;
    if let Some(mask_idx) = filter_mask_node {
        asm.ldr_x_uoff(X9, SP, col_node_off(mask_idx));
        skip_accum_patch = Some(asm.cbz_placeholder(X9));
    }

    asm.and_low_bits(X9, X22, 3); // x9 = x22 & 7
    asm.add_imm(X22, X22, 1);
    for (red_k, spec) in reductions.iter().enumerate() {
        let off_in = col_node_off(spec.reduce_input_idx);
        let acc0 = col_red_acc_off(node_count, red_k, 0);
        let acc4 = col_red_acc_off(node_count, red_k, 4);
        asm.ldr_d_uoff(1, SP, off_in);
        match spec.reduction {
            AotReduction::Sum => {
                asm.addr_uoff(X10, SP, acc0);
                asm.ldr_d_reg_lsl3(0, X10, X9);
                asm.fadd_d(0, 0, 1);
                asm.str_d_reg_lsl3(0, X10, X9);
            }
            AotReduction::Max => {
                asm.ldr_d_uoff(0, SP, acc4);
                asm.fmaxnm_d(0, 0, 1);
                asm.str_d_uoff(0, SP, acc4);
            }
            AotReduction::Min => {
                asm.ldr_d_uoff(0, SP, acc4);
                asm.fminnm_d(0, 0, 1);
                asm.str_d_uoff(0, SP, acc4);
            }
        }
    }

    if let Some(p) = skip_accum_patch {
        let target = asm.pos();
        asm.patch_b_cond(p, target)?;
    }

    asm.add_imm(X20, X20, 1);
    asm.b_to(scalar_loop_top)?;

    let scalar_exit_pos = asm.pos();
    asm.patch_b_cond(scalar_exit_patch, scalar_exit_pos)?;

    // 7. Post-loop horizontal reduction fold matching `stencil_reduce_sum_f64x8` BIT-FOR-BIT:
    //    `(((acc[0] + acc[1]) + (acc[2] + acc[3])) + (acc[4] + acc[5])) + (acc[6] + acc[7])`.
    for (red_k, spec) in reductions.iter().enumerate() {
        match spec.reduction {
            AotReduction::Sum => {
                asm.ldr_q_uoff(0, SP, col_red_acc_off(node_count, red_k, 0));
                asm.ldr_q_uoff(1, SP, col_red_acc_off(node_count, red_k, 2));
                asm.ldr_q_uoff(2, SP, col_red_acc_off(node_count, red_k, 4));
                asm.ldr_q_uoff(3, SP, col_red_acc_off(node_count, red_k, 6));
                asm.faddp_d_v2d(0, 0); // acc[0] + acc[1]
                asm.faddp_d_v2d(1, 1); // acc[2] + acc[3]
                asm.fadd_d(0, 0, 1);
                asm.faddp_d_v2d(1, 2); // acc[4] + acc[5]
                asm.fadd_d(0, 0, 1);
                asm.faddp_d_v2d(1, 3); // acc[6] + acc[7]
                asm.fadd_d(0, 0, 1);
            }
            AotReduction::Max => {
                asm.ldr_q_uoff(1, SP, col_red_acc_off(node_count, red_k, 0));
                asm.fmaxnmp_d_v2d(1, 1);
                asm.ldr_d_uoff(0, SP, col_red_acc_off(node_count, red_k, 4));
                asm.fmaxnm_d(0, 0, 1);
            }
            AotReduction::Min => {
                asm.ldr_q_uoff(1, SP, col_red_acc_off(node_count, red_k, 0));
                asm.fminnmp_d_v2d(1, 1);
                asm.ldr_d_uoff(0, SP, col_red_acc_off(node_count, red_k, 4));
                asm.fminnm_d(0, 0, 1);
            }
        }
        asm.str_d_uoff(0, SP, col_node_off(spec.reduce_idx));
    }

    // 8. Post-reduction scalar epilogue nodes.
    for &idx in &post_reduce_nodes {
        let Some(frame) = program.nodes.get(idx) else {
            continue;
        };
        let off = col_node_off(idx);
        let off_a = col_node_off(frame.in_a as usize);
        let off_b = col_node_off(frame.in_b as usize);
        match frame.opcode {
            Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::Div | Opcode::Min | Opcode::Max => {
                asm.ldr_d_uoff(0, SP, off_a);
                asm.ldr_d_uoff(1, SP, off_b);
                match frame.opcode {
                    Opcode::Add => asm.fadd_d(0, 0, 1),
                    Opcode::Sub => asm.fsub_d(0, 0, 1),
                    Opcode::Mul => asm.fmul_d(0, 0, 1),
                    Opcode::Div => asm.fdiv_d(0, 0, 1),
                    Opcode::Min => asm.fmin_tier0_d(0, 0, 1),
                    _ => asm.fmax_tier0_d(0, 0, 1),
                }
                asm.str_d_uoff(0, SP, off);
            }
            Opcode::Fma => {
                let (in_b, in_c) = frame.decode_fma_bc();
                asm.ldr_d_uoff(0, SP, off_a);
                asm.ldr_d_uoff(1, SP, col_node_off(in_b as usize));
                asm.ldr_d_uoff(2, SP, col_node_off(in_c as usize));
                asm.fmadd_d(0, 0, 1, 2);
                asm.str_d_uoff(0, SP, off);
            }
            Opcode::Abs => {
                asm.ldr_d_uoff(0, SP, off_a);
                asm.fabs_d(0, 0);
                asm.str_d_uoff(0, SP, off);
            }
            Opcode::Sqrt => {
                asm.ldr_d_uoff(0, SP, off_a);
                asm.fsqrt_d(0, 0);
                asm.str_d_uoff(0, SP, off);
            }
            Opcode::Floor => {
                asm.ldr_d_uoff(0, SP, off_a);
                asm.frintm_d(0, 0);
                asm.str_d_uoff(0, SP, off);
            }
            Opcode::Ceil => {
                asm.ldr_d_uoff(0, SP, off_a);
                asm.frintp_d(0, 0);
                asm.str_d_uoff(0, SP, off);
            }
            Opcode::Ln | Opcode::Exp => {
                asm.ldr_d_uoff(0, SP, off_a);
                asm.dup_v2d_lane0(0, 0);
                let bl_pos = asm.bl_placeholder();
                if frame.opcode == Opcode::Ln {
                    ln_call_patches.push(bl_pos);
                } else {
                    exp_call_patches.push(bl_pos);
                }
                asm.str_d_uoff(0, SP, off);
            }
            Opcode::RingEnqueue => {
                asm.ldr_d_uoff(0, SP, off_a);
                asm.str_d_uoff(0, SP, off);
            }
            Opcode::AssertContract => {
                asm.ldr_x_uoff(X9, SP, off_a);
                asm.str_x_uoff(X9, SP, off);
                asm.movz(X10, 0x7FF0, 3);
                asm.and_x(X9, X9, X10);
                asm.cmp_x(X9, X10);
                asm.b_cond_insns(CC_NE, 4);
                asm.sys_exit_group(AOT_EXIT_CONTRACT_FAILED as u32);
            }
            _ => {
                return Err(AotError::UnsupportedGraph(
                    "unsupported opcode in AArch64 post-reduction scalar phase",
                ));
            }
        }
    }

    // 9. Write final 8-byte little-endian `f64` scalar output from `[sp + 0]` to `stdout` and `exit(0)`.
    asm.ldr_x_uoff(X9, SP, col_node_off(program.output_node as usize));
    asm.str_x_uoff(X9, SP, 0);
    asm.mov_from_sp(X9);
    asm.movz(X10, 8, 0);
    asm.emit_write_all_stdout(X9, X10)?;
    asm.sys_exit_group(0);

    // 10. Optional out-of-line NEON `Ln` / `Exp` subroutines.
    let mut math_adrp_patches: Vec<usize> = Vec::new();
    if !ln_call_patches.is_empty() {
        let ln_off = asm.pos();
        math_adrp_patches.push(emit_neon_ln_subroutine(&mut asm));
        for p in ln_call_patches {
            asm.patch_b(p, ln_off)?;
        }
    }
    if !exp_call_patches.is_empty() {
        let exp_off = asm.pos();
        math_adrp_patches.push(emit_neon_exp_subroutine(&mut asm));
        for p in exp_call_patches {
            asm.patch_b(p, exp_off)?;
        }
    }

    if is_macos {
        let errno_adrp = asm.emit_darwin_runtime_stubs()?;
        let machine_code_bytes = asm.code.len();
        let mut rodata: Vec<u8> = Vec::new();
        let mut const_relocs: Vec<(usize, u64)> = Vec::new();
        if has_rodata {
            let math_rel = append_math_const_table(&mut rodata);
            for p in math_adrp_patches {
                const_relocs.push((p, math_rel as u64));
            }
        }
        if let Some(adrp_pos) = errno_adrp {
            let err_off = rodata.len() as u64;
            rodata.extend_from_slice(&DARWIN_ERRNO_TABLE);
            const_relocs.push((adrp_pos, err_off));
        }
        let empty_ffi = FfiMetadata {
            libs: Vec::new(),
            imports: Vec::new(),
        };
        let exports = [("_main".to_owned(), 0usize)];
        let macho = build_macho64_image(&Macho64BuildInput {
            is_dylib: false,
            dylib_id: None,
            uuid_seed: program.compute_graph_hash(),
            text_code: &asm.code,
            rodata: &rodata,
            const_relocs: &const_relocs,
            text_self_relocs: &[],
            rodata_rel_patches: &[],
            user_ffi_meta: &empty_ffi,
            user_got_patches: &[],
            darwin_got_patches: &asm.darwin_got_patches,
            shared_pool_relocs: &[],
            dso_header_relocs: &[],
            exports: &exports,
        })?;
        let codegen_ns = u64::try_from(t_cg.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let report = AotCompileReport {
            target: AotTarget::AArch64Macos,
            elf_bytes: macho.len(),
            machine_code_bytes,
            simd_vectorized,
            avx2_vectorized: false,
            verify_ns,
            codegen_ns,
            total_compile_ns: verify_ns.saturating_add(codegen_ns),
            rl_sha256,
            target_cpu,
            cpu_features,
        };
        return Ok((macho, report));
    }

    let machine_code_bytes = asm.code.len();
    let mut elf =
        Vec::with_capacity(code_offset + machine_code_bytes + if has_rodata { 4672 } else { 0 });
    elf.resize(code_offset, 0);
    elf.extend_from_slice(&asm.code);

    let rodata_segment = if has_rodata {
        let text_vaddr_end = ELF_BASE_VADDR.saturating_add(elf.len() as u64);
        let rodata_file_offset =
            usize::try_from(align_up_4096(elf.len() as u64)).map_err(|_e| {
                AotError::UnsupportedGraph("AArch64 rodata offset exceeds address space")
            })?;
        let rodata_vaddr = a64_next_seg_vaddr(text_vaddr_end, rodata_file_offset as u64);
        elf.resize(rodata_file_offset, 0);
        let mut rodata = Vec::with_capacity(600);
        let math_rel = append_math_const_table(&mut rodata);
        let math_vaddr = rodata_vaddr.saturating_add(math_rel as u64);
        for p in math_adrp_patches {
            let adrp_file_pos = code_offset.saturating_add(p);
            let pc_vaddr = ELF_BASE_VADDR.saturating_add(adrp_file_pos as u64);
            patch_adrp_add_vaddr(&mut elf, adrp_file_pos, pc_vaddr, math_vaddr)?;
        }
        elf.extend_from_slice(&rodata);
        Some((rodata_file_offset as u64, rodata_vaddr, rodata.len() as u64))
    } else {
        None
    };

    let mut hdr = Vec::with_capacity(code_offset);
    write_aarch64_elf64_headers(&mut hdr, code_offset, machine_code_bytes, rodata_segment);
    if let Some(dst) = elf.get_mut(..code_offset) {
        dst.copy_from_slice(&hdr);
    }

    let codegen_ns = u64::try_from(t_cg.elapsed().as_nanos()).unwrap_or(u64::MAX);
    let report = AotCompileReport {
        target: AotTarget::AArch64Linux,
        elf_bytes: elf.len(),
        machine_code_bytes,
        simd_vectorized,
        avx2_vectorized: false,
        verify_ns,
        codegen_ns,
        total_compile_ns: verify_ns.saturating_add(codegen_ns),
        rl_sha256,
        target_cpu,
        cpu_features,
    };
    Ok((elf, report))
}

// =========================================================================
// v0.5–v0.7 Structured Core, Ownership, ConstData, BrTable, CallIndirect
// & Bridged `RegionColumn`/`RegionColumnStore` NEON Kernels
// =========================================================================

#[derive(Clone, Copy, PartialEq, Eq)]
enum A64StubKind {
    RegionNew = 0,
    RegionGrow = 1,
    RegionFree = 2,
    ExitOob71 = 3,
    NeonLn = 4,
    NeonExp = 5,
    StackOverflow75 = 6,
    SysRead = 7,
    SysWrite = 8,
    SysClose = 9,
    SysSetsockopt = 10,
    SysEpollCtl = 11,
    ChanSendRegion = 12,
    ChanTrySendRegion = 13,
    ChanRecvRegion = 14,
    ChanTryRecvRegion = 15,
    ChanBindEventfd = 16,
    ChanClose = 17,
    BulkCopyU8 = 18,
    BulkEqU8 = 19,
    BulkScanU8x1 = 20,
    BulkScanU8x2 = 21,
    BulkScanU8x3 = 22,
    BulkScanU8x4 = 23,
    IoUringCreate = 24,
    IoUringCtl = 25,
    IoUringWait = 26,
    IoUringRead = 27,
    IoUringWrite = 28,
    IoUringClose = 29,
    IoUringFlushAll = 30,
}

const A64_STUB_COUNT: usize = 31;

enum A64BrTableEntry {
    /// Already-resolved target byte offset inside `asm.code` (e.g. `Loop` header).
    Resolved(usize),
    /// Unresolved forward target; will be filled when the enclosing `Block`/`If` emits `End`.
    Pending,
}

struct A64PendingBrTable {
    adrp_pos: usize,
    entries: Vec<A64BrTableEntry>,
}

struct A64PatchLists {
    /// `(bl_pos, target_func_id)`
    call_patches: Vec<(usize, usize)>,
    /// `(adrp_pos, target_func_id)` for `TaskSpawn` worker function address materialization.
    func_addr_patches: Vec<(usize, usize)>,
    /// `(adrp_pos, call_table_id)`
    call_table_patches: Vec<(usize, usize)>,
    /// `(adrp_pos, byte_offset_inside_const_data)`
    const_data_patches: Vec<(usize, u32)>,
    /// `(branch_pos, stub_kind, is_cond_branch)`
    stub_patches: Vec<(usize, A64StubKind, bool)>,
    /// `cbz_pos` sites jumping to the shared `TaskSpawn` child-thread worker trampoline (`SYS_clone`).
    worker_trampoline_patches: Vec<usize>,
    /// `adrp_pos` sites materializing the `pthread_worker_trampoline` address for `pthread_create`.
    pthread_trampoline_adrp_patches: Vec<usize>,
    /// `(adrp_pos, ffi_id)` sites loading `.got[ffi_id]` for `FfiCall` / `pthread_*`.
    got_patches: Vec<(usize, u16)>,
    /// `adrp_pos` sites loading the shared `(meta, guarded_stack)` context pool base address.
    shared_pool_adrp_patches: Vec<usize>,
    /// `adrp_pos` sites loading the shared context pool unload destructor address (macOS `___cxa_atexit`).
    shared_fini_adrp_patches: Vec<usize>,
    /// `adrp_pos` sites loading `&__mh_dylib_header` (`base_vmaddr` in `__TEXT`) as `___dso_handle` for `___cxa_atexit`.
    shared_dso_hdr_adrp_patches: Vec<usize>,
    /// Collected `BrTable`s to serialize into `PF_R` rodata.
    br_tables: Vec<A64PendingBrTable>,
    /// `adrp_pos` sites loading the shared 256-byte `SHA256_K` constant table in `PF_R` rodata.
    sha256_k_adrp_patches: Vec<usize>,
}

const MIN_LOOP_SCRATCH_GPRS_A64: u32 = 3;

enum A64CtrlKind {
    Block {
        end_node_idx: usize,
    },
    Loop {
        body_start_offset: usize,
        loop_node_idx: usize,
        bounded: bool,
        cache: LoopCacheSet,
        exit_wb_patches: Vec<(usize, bool)>,
    },
    If {
        end_node_idx: usize,
        false_jump_patch: usize,
        else_end_patch: Option<usize>,
    },
}

struct A64CtrlFrame {
    kind: A64CtrlKind,
    /// `(patch_pos, is_cond_branch)`
    end_patches: Vec<(usize, bool)>,
    /// `(br_table_idx, entry_idx)` pointing into `A64PatchLists::br_tables`
    table_patches: Vec<(usize, usize)>,
}

#[inline]
fn a64_has_dirty_cache(dirty_loop_indices: &[usize], from_pos: usize) -> bool {
    dirty_loop_indices
        .last()
        .is_some_and(|&idx| idx >= from_pos)
}

fn emit_a64_loop_cache_writebacks(
    asm: &mut Arm64Asm,
    ctrl_stack: &[A64CtrlFrame],
    dirty_loop_indices: &[usize],
    from_pos: usize,
) {
    for &idx in dirty_loop_indices.iter().rev() {
        if idx < from_pos {
            break;
        }
        if let Some(A64CtrlFrame {
            kind: A64CtrlKind::Loop { cache, .. },
            ..
        }) = ctrl_stack.get(idx)
        {
            for e in cache.as_slice() {
                if e.dirty {
                    asm.str_x_uoff(e.reg, SP, e.slot_disp.cast_unsigned());
                }
            }
        }
    }
}

struct A64RegAllocState {
    free_gpr_mask: u32,
    live_gpr_mask: u32,
    free_fp_mask: u32,
    live_fp_mask: u32,
    used_callee_saved_mask: u32,
    min_gpr_expire: u32,
    min_fp_expire: u32,
    min_spill_expire: u32,
    gpr_end: [u32; 32],
    fp_end: [u32; 32],
    next_spill_slot: u32,
}

impl A64RegAllocState {
    fn new(free_gpr_mask: u32, free_fp_mask: u32, used_callee_saved_mask: u32) -> Self {
        Self {
            free_gpr_mask,
            live_gpr_mask: 0,
            free_fp_mask,
            live_fp_mask: 0,
            used_callee_saved_mask,
            min_gpr_expire: u32::MAX,
            min_fp_expire: u32::MAX,
            min_spill_expire: u32::MAX,
            gpr_end: [u32::MAX; 32],
            fp_end: [u32::MAX; 32],
            next_spill_slot: 0,
        }
    }

    #[inline]
    fn expire_at(&mut self, idx: usize, scratch: &mut ScUnitScratch) {
        let idx_u32 = u32::try_from(idx).unwrap_or(u32::MAX);
        if idx_u32 >= self.min_gpr_expire {
            let mut next_min = u32::MAX;
            let mut mask = self.live_gpr_mask;
            while mask != 0 {
                let r = u8::try_from(mask.trailing_zeros()).unwrap_or(0);
                mask &= mask - 1;
                if let Some(end) = self.gpr_end.get_mut(usize::from(r)) {
                    let v = *end;
                    if v <= idx_u32 {
                        *end = u32::MAX;
                        self.free_gpr_mask |= 1u32 << r;
                        self.live_gpr_mask &= !(1u32 << r);
                    } else if v < next_min {
                        next_min = v;
                    }
                }
            }
            self.min_gpr_expire = next_min;
        }
        if idx_u32 >= self.min_fp_expire {
            let mut next_min = u32::MAX;
            let mut mask = self.live_fp_mask;
            while mask != 0 {
                let d = u8::try_from(mask.trailing_zeros()).unwrap_or(0);
                mask &= mask - 1;
                if let Some(end) = self.fp_end.get_mut(usize::from(d)) {
                    let v = *end;
                    if v <= idx_u32 {
                        *end = u32::MAX;
                        self.free_fp_mask |= 1u32 << d;
                        self.live_fp_mask &= !(1u32 << d);
                    } else if v < next_min {
                        next_min = v;
                    }
                }
            }
            self.min_fp_expire = next_min;
        }
        if idx_u32 >= self.min_spill_expire {
            if let Some(head) = scratch.spill_expire_head.get_mut(idx) {
                let mut cur = std::mem::replace(head, u32::MAX);
                while cur != u32::MAX {
                    if let Some(&(slot, next)) = scratch.spill_entries.get(cur as usize) {
                        scratch.free_spill_slots.push(slot);
                        cur = next;
                    } else {
                        break;
                    }
                }
            }
        }
    }

    fn alloc_spill(&mut self, eff_lu: usize, scratch: &mut ScUnitScratch) -> ScHome {
        let slot = if let Some(reused) = scratch.free_spill_slots.pop() {
            reused
        } else {
            let s = self.next_spill_slot;
            self.next_spill_slot = self.next_spill_slot.saturating_add(1);
            s
        };
        if eff_lu < scratch.spill_expire_head.len() {
            let entry_idx = u32::try_from(scratch.spill_entries.len()).unwrap_or(u32::MAX);
            if let Some(head) = scratch.spill_expire_head.get_mut(eff_lu) {
                let prev = *head;
                *head = entry_idx;
                scratch.spill_entries.push((slot, prev));
                let lu_u32 = u32::try_from(eff_lu).unwrap_or(u32::MAX);
                if lu_u32 < self.min_spill_expire {
                    self.min_spill_expire = lu_u32;
                }
            }
        }
        ScHome::Spill(slot)
    }

    #[inline]
    fn alloc_home(
        &mut self,
        elem: ElemType,
        eff_lu: usize,
        spans_bar: bool,
        scratch: &mut ScUnitScratch,
    ) -> ScHome {
        let end_u32 = u32::try_from(eff_lu).unwrap_or(u32::MAX);
        if elem == ElemType::F64 {
            if !spans_bar && self.free_fp_mask != 0 {
                let d = self.free_fp_mask.trailing_zeros() as u8;
                self.free_fp_mask &= !(1u32 << d);
                self.live_fp_mask |= 1u32 << d;
                if let Some(e) = self.fp_end.get_mut(usize::from(d)) {
                    *e = end_u32;
                }
                if end_u32 < self.min_fp_expire {
                    self.min_fp_expire = end_u32;
                }
                return ScHome::Xmm(d);
            }
            return self.alloc_spill(eff_lu, scratch);
        }
        let cand = if spans_bar {
            self.free_gpr_mask & A64_CALLEE_SAVED_MASK
        } else {
            self.free_gpr_mask
        };
        if cand != 0 {
            let reg = cand.trailing_zeros() as u8;
            self.free_gpr_mask &= !(1u32 << reg);
            self.live_gpr_mask |= 1u32 << reg;
            if (A64_CALLEE_SAVED_MASK & (1u32 << reg)) != 0 {
                self.used_callee_saved_mask |= 1u32 << reg;
            }
            if let Some(e) = self.gpr_end.get_mut(usize::from(reg)) {
                *e = end_u32;
            }
            if end_u32 < self.min_gpr_expire {
                self.min_gpr_expire = end_u32;
            }
            return ScHome::Gpr(reg);
        }
        self.alloc_spill(eff_lu, scratch)
    }

    #[inline]
    fn try_reuse_gpr(
        &mut self,
        op_idx: usize,
        cur_idx: usize,
        eff_lu: usize,
        spans_bar: bool,
        scratch: &ScUnitScratch,
        unit_nodes: &[NodeFrame],
    ) -> Option<ScHome> {
        let ScHome::Gpr(r) = scratch.get_home(op_idx, unit_nodes) else {
            return None;
        };
        if scratch.eff_last_use(op_idx) > cur_idx {
            return None;
        }
        if spans_bar && (A64_CALLEE_SAVED_MASK & (1u32 << r)) == 0 {
            return None;
        }
        let end_u32 = u32::try_from(eff_lu).unwrap_or(u32::MAX);
        self.live_gpr_mask |= 1u32 << r;
        if let Some(e) = self.gpr_end.get_mut(usize::from(r)) {
            *e = end_u32;
        }
        if end_u32 < self.min_gpr_expire {
            self.min_gpr_expire = end_u32;
        }
        Some(ScHome::Gpr(r))
    }

    #[inline]
    fn try_reuse_fp(
        &mut self,
        op_idx: usize,
        cur_idx: usize,
        eff_lu: usize,
        spans_bar: bool,
        scratch: &ScUnitScratch,
        unit_nodes: &[NodeFrame],
    ) -> Option<ScHome> {
        if spans_bar {
            return None;
        }
        let ScHome::Xmm(d) = scratch.get_home(op_idx, unit_nodes) else {
            return None;
        };
        if scratch.eff_last_use(op_idx) > cur_idx {
            return None;
        }
        let end_u32 = u32::try_from(eff_lu).unwrap_or(u32::MAX);
        self.live_fp_mask |= 1u32 << d;
        if let Some(e) = self.fp_end.get_mut(usize::from(d)) {
            *e = end_u32;
        }
        if end_u32 < self.min_fp_expire {
            self.min_fp_expire = end_u32;
        }
        Some(ScHome::Xmm(d))
    }
}

#[inline]
fn a64_spill_off(spill_base_slot: u32, spill_idx: u32) -> u32 {
    spill_base_slot.saturating_add(spill_idx).saturating_mul(8)
}

fn a64_load_home_gpr(asm: &mut Arm64Asm, dst: u8, home: ScHome, spill_base: u32) {
    match home {
        ScHome::Gpr(r) | ScHome::AliasGpr(r) => asm.mov_x(dst, r),
        ScHome::Xmm(d) | ScHome::AliasXmm(d) => asm.fmov_x_d(dst, d),
        ScHome::Spill(s) => asm.ldr_x_uoff(dst, SP, a64_spill_off(spill_base, s)),
        ScHome::ConstI64(v) => asm.mov_imm64(dst, v.cast_unsigned()),
        ScHome::ConstU8(b) => asm.movz(dst, u16::from(b), 0),
        ScHome::ConstF64(bits) => asm.mov_imm64(dst, bits),
        ScHome::None => asm.movz(dst, 0, 0),
    }
}

fn a64_store_gpr_home(asm: &mut Arm64Asm, home: ScHome, src: u8, spill_base: u32) {
    match home {
        ScHome::Gpr(r) | ScHome::AliasGpr(r) => asm.mov_x(r, src),
        ScHome::Xmm(d) | ScHome::AliasXmm(d) => asm.fmov_d_x(d, src),
        ScHome::Spill(s) => asm.str_x_uoff(src, SP, a64_spill_off(spill_base, s)),
        _ => {}
    }
}

fn a64_load_home_fp(asm: &mut Arm64Asm, dst_d: u8, home: ScHome, spill_base: u32) {
    match home {
        ScHome::Xmm(d) | ScHome::AliasXmm(d) => asm.fmov_d(dst_d, d),
        ScHome::Gpr(r) | ScHome::AliasGpr(r) => asm.fmov_d_x(dst_d, r),
        ScHome::Spill(s) => asm.ldr_d_uoff(dst_d, SP, a64_spill_off(spill_base, s)),
        ScHome::ConstF64(bits) => {
            asm.mov_imm64(X16, bits);
            asm.fmov_d_x(dst_d, X16);
        }
        ScHome::ConstI64(v) => {
            asm.mov_imm64(X16, v.cast_unsigned());
            asm.fmov_d_x(dst_d, X16);
        }
        ScHome::ConstU8(b) => {
            asm.movz(X16, u16::from(b), 0);
            asm.fmov_d_x(dst_d, X16);
        }
        ScHome::None => {
            asm.movz(X16, 0, 0);
            asm.fmov_d_x(dst_d, X16);
        }
    }
}

fn a64_store_fp_home(asm: &mut Arm64Asm, home: ScHome, src_d: u8, spill_base: u32) {
    match home {
        ScHome::Xmm(d) | ScHome::AliasXmm(d) => asm.fmov_d(d, src_d),
        ScHome::Gpr(r) | ScHome::AliasGpr(r) => asm.fmov_x_d(r, src_d),
        ScHome::Spill(s) => asm.str_d_uoff(src_d, SP, a64_spill_off(spill_base, s)),
        _ => {}
    }
}

fn a64_move_home_to_home(asm: &mut Arm64Asm, dst: ScHome, src: ScHome, spill_base: u32) {
    if dst == ScHome::None || dst == src {
        return;
    }
    match (dst, src) {
        (ScHome::Xmm(dx) | ScHome::AliasXmm(dx), _) => {
            a64_load_home_fp(asm, dx, src, spill_base);
        }
        (ScHome::Gpr(dr) | ScHome::AliasGpr(dr), _) => {
            a64_load_home_gpr(asm, dr, src, spill_base);
        }
        (ScHome::Spill(ds), ScHome::Xmm(sx) | ScHome::AliasXmm(sx)) => {
            asm.str_d_uoff(sx, SP, a64_spill_off(spill_base, ds));
        }
        (ScHome::Spill(ds), ScHome::Gpr(sr) | ScHome::AliasGpr(sr)) => {
            asm.str_x_uoff(sr, SP, a64_spill_off(spill_base, ds));
        }
        (ScHome::Spill(ds), _) => {
            a64_load_home_gpr(asm, X16, src, spill_base);
            asm.str_x_uoff(X16, SP, a64_spill_off(spill_base, ds));
        }
        _ => {}
    }
}

/// Emits parallel GPR moves `(dst, src)` using `X16` as cycle breaker.
fn emit_parallel_gpr_moves_a64(asm: &mut Arm64Asm, pairs: &[(u8, u8)]) {
    let mut pending = [(0u8, 0u8); 4];
    let mut count = 0usize;
    for &(d, s) in pairs {
        if d != s {
            if let Some(slot) = pending.get_mut(count) {
                *slot = (d, s);
                count += 1;
            }
        }
    }
    while count > 0 {
        let mut ready_idx: Option<usize> = None;
        let active = pending.get(..count).unwrap_or(&[]);
        for (i, &(dst, _src)) in active.iter().enumerate() {
            if !active.iter().any(|&(_, s)| s == dst) {
                ready_idx = Some(i);
                break;
            }
        }
        if let Some(i) = ready_idx {
            if let Some(&(dst, src)) = pending.get(i) {
                asm.mov_x(dst, src);
            }
            let last = pending.get(count - 1).copied().unwrap_or((0, 0));
            if let Some(slot) = pending.get_mut(i) {
                *slot = last;
            }
            count -= 1;
        } else {
            // Break cycle via scratch `X16`.
            if let Some(&(dst, src)) = pending.first() {
                asm.mov_x(X16, src);
                if let Some(first) = pending.first_mut() {
                    *first = (dst, X16);
                }
            }
        }
    }
}

/// Emits checked integer `Div`/`Rem` (`I64` signed or `U8` unsigned) with exact exit `72` on
/// divide-by-zero or `i64::MIN / -1` (`i64::MIN % -1`).
fn emit_a64_int_div_rem(
    asm: &mut Arm64Asm,
    is_u8: bool,
    is_rem: bool,
    home_a: ScHome,
    home_b: ScHome,
    dst_home: ScHome,
    spill_base: u32,
) -> Result<(), AotError> {
    a64_load_home_gpr(asm, X17, home_b, spill_base);
    if is_u8 {
        asm.and_low_bits(X17, X17, 8);
    }
    asm.cbnz_insns(X17, 4);
    asm.sys_exit_group(AOT_EXIT_INT_DIV_ERR as u32);

    a64_load_home_gpr(asm, X16, home_a, spill_base);
    if is_u8 {
        asm.and_low_bits(X16, X16, 8);
        asm.udiv_x(X15, X16, X17);
    } else {
        // Guard `i64::MIN / -1` and `i64::MIN % -1` -> exit(72).
        asm.cmn_imm(X17, 1); // X17 + 1 == 0 iff X17 == -1
        let ok1 = asm.b_cond_placeholder(CC_NE);
        asm.movz(X15, 0x8000, 3); // 0x8000_0000_0000_0000 (i64::MIN)
        asm.cmp_x(X16, X15);
        let ok2 = asm.b_cond_placeholder(CC_NE);
        asm.sys_exit_group(AOT_EXIT_INT_DIV_ERR as u32);
        let ok_pos = asm.pos();
        asm.patch_b_cond(ok1, ok_pos)?;
        asm.patch_b_cond(ok2, ok_pos)?;

        asm.sdiv_x(X15, X16, X17);
    }
    if is_rem {
        // rem = a - q * b
        asm.msub_x(X15, X15, X17, X16);
    }
    a64_store_gpr_home(asm, dst_home, X15, spill_base);
    Ok(())
}

/// Emits checked scalar primitive `Cast` matching `Tier 0` (`eval_cast_tier0`) bit-for-bit,
/// trapping with `exit(73)` on `NaN`, `Inf`, or out-of-range float-to-integer conversions.
fn emit_a64_cast(
    asm: &mut Arm64Asm,
    src_elem: ElemType,
    dst_elem: ElemType,
    home_a: ScHome,
    dst_home: ScHome,
    spill_base: u32,
) -> Result<(), AotError> {
    match (src_elem, dst_elem) {
        (ElemType::I64, ElemType::U8) | (ElemType::U8, ElemType::I64) => {
            let dr = dst_home.gpr_reg().unwrap_or(X16);
            a64_load_home_gpr(asm, dr, home_a, spill_base);
            asm.and_low_bits(dr, dr, 8);
            a64_store_gpr_home(asm, dst_home, dr, spill_base);
        }
        (ElemType::BoolMask, ElemType::I64) => {
            let dr = dst_home.gpr_reg().unwrap_or(X16);
            a64_load_home_gpr(asm, dr, home_a, spill_base);
            asm.and_low_bits(dr, dr, 1);
            a64_store_gpr_home(asm, dst_home, dr, spill_base);
        }
        (ElemType::I64, ElemType::F64) => {
            let sr = if let Some(r) = home_a.gpr_reg() {
                r
            } else {
                a64_load_home_gpr(asm, X16, home_a, spill_base);
                X16
            };
            let dd = dst_home.xmm_reg().unwrap_or(0);
            asm.scvtf_d_x(dd, sr);
            a64_store_fp_home(asm, dst_home, dd, spill_base);
        }
        (ElemType::U8, ElemType::F64) => {
            a64_load_home_gpr(asm, X16, home_a, spill_base);
            asm.and_low_bits(X16, X16, 8);
            let dd = dst_home.xmm_reg().unwrap_or(0);
            asm.ucvtf_d_x(dd, X16);
            a64_store_fp_home(asm, dst_home, dd, spill_base);
        }
        (ElemType::F64, ElemType::I64) => {
            a64_load_home_fp(asm, 0, home_a, spill_base);
            // Require `-2^63 <= x < 2^63` (rejects NaN, Inf, out-of-range).
            // `fcmp d0, d1; b.ge skip` is true ONLY when ordered AND d0 >= d1 (false on NaN!).
            asm.mov_imm64(X16, (-9_223_372_036_854_775_808.0_f64).to_bits());
            asm.fmov_d_x(1, X16);
            asm.fcmp_d(0, 1);
            asm.b_cond_insns(CC_GE, 4);
            asm.sys_exit_group(AOT_EXIT_CAST_ERR as u32);
            // `fcmp d0, d1; b.mi skip` is true ONLY when ordered AND d0 < d1 (false on >= 2^63 or NaN!).
            asm.mov_imm64(X16, (9_223_372_036_854_775_808.0_f64).to_bits());
            asm.fmov_d_x(1, X16);
            asm.fcmp_d(0, 1);
            asm.b_cond_insns(CC_MI, 4);
            asm.sys_exit_group(AOT_EXIT_CAST_ERR as u32);

            let dr = dst_home.gpr_reg().unwrap_or(X16);
            asm.fcvtzs_x_d(dr, 0);
            a64_store_gpr_home(asm, dst_home, dr, spill_base);
        }
        (ElemType::F64, ElemType::U8) => {
            a64_load_home_fp(asm, 0, home_a, spill_base);
            asm.frintz_d(0, 0); // trunc toward zero (`-0.5 -> -0.0`, `255.9 -> 255.0`)
            asm.fcmp_d_zero(0);
            asm.b_cond_insns(CC_GE, 4); // rejects `< 0.0` and `NaN`
            asm.sys_exit_group(AOT_EXIT_CAST_ERR as u32);
            asm.mov_imm64(X16, 255.0_f64.to_bits());
            asm.fmov_d_x(1, X16);
            asm.fcmp_d(0, 1);
            asm.b_cond_insns(CC_LS, 4); // `LS` (C==0 || Z==1): true iff ordered `<= 255.0`, false on `> 255.0` or `+Inf`!
            asm.sys_exit_group(AOT_EXIT_CAST_ERR as u32);

            let dr = dst_home.gpr_reg().unwrap_or(X16);
            asm.fcvtzs_w_d(dr, 0);
            a64_store_gpr_home(asm, dst_home, dr, spill_base);
        }
        _ => {
            return Err(AotError::UnsupportedGraph(
                "unsupported Cast element-type pair in AArch64 structured AOT",
            ));
        }
    }
    Ok(())
}

/// Emits integer comparison (`I64` signed, `U8` unsigned, `CmpLtU` unsigned) and returns
/// the AArch64 condition code (`CC_*`) for the TRUE result.
fn emit_a64_int_cmp(
    asm: &mut Arm64Asm,
    opcode: Opcode,
    elem: ElemType,
    home_a: ScHome,
    home_b: ScHome,
    spill_base: u32,
) -> u8 {
    let ra = if let Some(r) = home_a.gpr_reg() {
        r
    } else {
        a64_load_home_gpr(asm, X16, home_a, spill_base);
        X16
    };
    match home_b {
        ScHome::Gpr(rb) | ScHome::AliasGpr(rb) => asm.cmp_x(ra, rb),
        ScHome::ConstI64(v) if (0..=4095).contains(&v) => {
            asm.cmp_imm(ra, v as u16);
        }
        ScHome::ConstU8(b) => asm.cmp_imm(ra, u16::from(b)),
        _ => {
            a64_load_home_gpr(asm, X17, home_b, spill_base);
            asm.cmp_x(ra, X17);
        }
    }
    if opcode == Opcode::CmpLtU {
        CC_LO
    } else if elem == ElemType::U8 {
        match opcode {
            Opcode::CmpGt => CC_HI,
            Opcode::CmpLt => CC_LO,
            _ => CC_EQ,
        }
    } else {
        match opcode {
            Opcode::CmpGt => CC_GT,
            Opcode::CmpLt => CC_LT,
            _ => CC_EQ,
        }
    }
}

fn emit_a64_int_binary(
    asm: &mut Arm64Asm,
    opcode: Opcode,
    elem: ElemType,
    home_a: ScHome,
    home_b: ScHome,
    dst_home: ScHome,
    spill_base: u32,
) {
    let is_u8 = elem == ElemType::U8;
    let dr = dst_home.gpr_reg().unwrap_or(X16);
    let ra = if let Some(r) = home_a.gpr_reg() {
        r
    } else {
        a64_load_home_gpr(asm, X16, home_a, spill_base);
        X16
    };

    // Fast path: `BitAnd` with `0xFFFF_FFFF` -> 32-bit zero-extending `MOV Wd, Wn`.
    if opcode == Opcode::BitAnd && elem == ElemType::I64 {
        if let ScHome::ConstI64(0xFFFF_FFFF) = home_b {
            asm.mov_w(dr, ra);
            a64_store_gpr_home(asm, dst_home, dr, spill_base);
            return;
        }
    }

    // Immediate fast paths for `Add`/`Sub` in `0..=4095`.
    if matches!(opcode, Opcode::Add | Opcode::Sub) {
        let imm_opt = match home_b {
            ScHome::ConstI64(v) if (0..=4095).contains(&v) => Some(v as u16),
            ScHome::ConstU8(b) => Some(u16::from(b)),
            _ => None,
        };
        if let Some(imm) = imm_opt {
            if opcode == Opcode::Add {
                asm.add_imm(dr, ra, imm);
            } else {
                asm.sub_imm(dr, ra, imm);
            }
            if is_u8 {
                asm.and_low_bits(dr, dr, 8);
            }
            a64_store_gpr_home(asm, dst_home, dr, spill_base);
            return;
        }
    }

    let rb = if let Some(r) = home_b.gpr_reg() {
        r
    } else {
        a64_load_home_gpr(asm, X17, home_b, spill_base);
        X17
    };
    match opcode {
        Opcode::Add => asm.add_x(dr, ra, rb),
        Opcode::Sub => asm.sub_x(dr, ra, rb),
        Opcode::Mul => asm.mul_x(dr, ra, rb),
        Opcode::BitAnd | Opcode::MaskAnd => asm.and_x(dr, ra, rb),
        Opcode::BitOr | Opcode::MaskOr => asm.orr_x(dr, ra, rb),
        _ => asm.eor_x(dr, ra, rb), // BitXor
    }
    if is_u8 && matches!(opcode, Opcode::Add | Opcode::Sub | Opcode::Mul) {
        asm.and_low_bits(dr, dr, 8);
    }
    a64_store_gpr_home(asm, dst_home, dr, spill_base);
}

fn emit_a64_shift(
    asm: &mut Arm64Asm,
    opcode: Opcode,
    elem: ElemType,
    home_a: ScHome,
    home_b: ScHome,
    dst_home: ScHome,
    spill_base: u32,
) {
    let is_u8 = elem == ElemType::U8;
    let dr = dst_home.gpr_reg().unwrap_or(X16);
    let ra = if let Some(r) = home_a.gpr_reg() {
        r
    } else {
        a64_load_home_gpr(asm, X16, home_a, spill_base);
        X16
    };

    let const_cnt = match home_b {
        ScHome::ConstI64(v) => Some((v & 63) as u8),
        ScHome::ConstU8(b) => Some(b),
        _ => None,
    };
    if let Some(cnt) = const_cnt {
        if is_u8 {
            let c = cnt & 7;
            if opcode == Opcode::Shl {
                asm.lsl_imm(dr, ra, c);
                asm.and_low_bits(dr, dr, 8);
            } else {
                asm.and_low_bits(X16, ra, 8);
                asm.lsr_imm(dr, X16, c);
            }
        } else {
            match opcode {
                Opcode::Shl => asm.lsl_imm(dr, ra, cnt),
                Opcode::ShrU => asm.lsr_imm(dr, ra, cnt),
                _ => asm.asr_imm(dr, ra, cnt),
            }
        }
        a64_store_gpr_home(asm, dst_home, dr, spill_base);
        return;
    }

    // Dynamic shift count: ARM64 `LSLV`/`LSRV`/`ASRV` automatically mask count `& 63` for 64-bit!
    // For `U8`, explicitly mask count `& 7` and mask result `& 0xFF` for `Shl`.
    a64_load_home_gpr(asm, X17, home_b, spill_base);
    if is_u8 {
        asm.and_low_bits(X17, X17, 3); // & 7
        if opcode == Opcode::Shl {
            asm.lslv_x(dr, ra, X17);
            asm.and_low_bits(dr, dr, 8);
        } else {
            asm.and_low_bits(X16, ra, 8);
            asm.lsrv_x(dr, X16, X17);
        }
    } else {
        match opcode {
            Opcode::Shl => asm.lslv_x(dr, ra, X17),
            Opcode::ShrU => asm.lsrv_x(dr, ra, X17),
            _ => asm.asrv_x(dr, ra, X17),
        }
    }
    a64_store_gpr_home(asm, dst_home, dr, spill_base);
}

fn a64_load_bulk_val(
    asm: &mut Arm64Asm,
    dst: u8,
    val: BulkLoopVal,
    unit_nodes: &[crate::bytecode::NodeFrame],
    scratch: &ScUnitScratch,
    local_home: &[ScLocalHome; 64],
    spill_base_slot: u32,
) {
    match val {
        BulkLoopVal::Zero => asm.movz(dst, 0, 0),
        BulkLoopVal::ConstI64(c) => asm.mov_imm64(dst, c.cast_unsigned()),
        BulkLoopVal::Local(slot) => {
            match local_home.get(slot).copied().unwrap_or(ScLocalHome::Unused) {
                ScLocalHome::Gpr(r) => asm.mov_x(dst, r),
                ScLocalHome::Slot(off) => asm.ldr_x_uoff(dst, SP, off.cast_unsigned()),
                ScLocalHome::Xmm(d) => asm.fmov_x_d(dst, d),
                ScLocalHome::Unused => asm.movz(dst, 0, 0),
            }
        }
        BulkLoopVal::PreNode(v) => {
            let home = scratch.get_home(v, unit_nodes);
            a64_load_home_gpr(asm, dst, home, spill_base_slot);
        }
    }
}

fn a64_store_gpr_into_local(asm: &mut Arm64Asm, lh: ScLocalHome, src: u8) {
    match lh {
        ScLocalHome::Gpr(r) => asm.mov_x(r, src),
        ScLocalHome::Slot(off) => asm.str_x_uoff(src, SP, off.cast_unsigned()),
        ScLocalHome::Xmm(d) => asm.fmov_d_x(d, src),
        ScLocalHome::Unused => {}
    }
}

/// Emits the `AArch64` NEON 32B/8B/1B bulk copy or 8B/1B bulk equality fast path right before the
/// original scalar `Loop` using exclusively unallocated scratch registers (`x4, x5, x6, x8, x13,
/// x15, x16, x17, q0, q1`), touching zero live GPRs and zero stack pointer slots.
///
/// Shared out-of-line AArch64 NEON 32B/8B/1B bulk `u8x1` copy loop (`A64StubKind::BulkCopyU8`).
///
/// Inputs: `X6 = src_ptr`, `X8 = dst_ptr`, `X13 = trips`.
/// Preserves `X5` (`limit`), `X15` (caller's saved `LR`), and `SP`.
fn emit_a64_bulk_copy_u8_stub(asm: &mut Arm64Asm) -> Result<(), AotError> {
    // 32-byte unrolled NEON copy loop (`q0`/`q1` are reserved scratch registers).
    asm.cmp_imm(X13, 32);
    let skip32_patch = asm.b_cond_placeholder(CC_LO);
    let loop32_pos = asm.pos();
    asm.ldr_q_uoff(0, X6, 0);
    asm.ldr_q_uoff(1, X6, 16);
    asm.str_q_uoff(0, X8, 0);
    asm.str_q_uoff(1, X8, 16);
    asm.add_imm(X6, X6, 32);
    asm.add_imm(X8, X8, 32);
    asm.sub_imm(X13, X13, 32);
    asm.cmp_imm(X13, 32);
    asm.b_cond_to(CC_HS, loop32_pos)?;
    let skip32_pos = asm.pos();
    asm.patch_b_cond(skip32_patch, skip32_pos)?;

    // 8-byte word copy loop.
    asm.cmp_imm(X13, 8);
    let skip8_patch = asm.b_cond_placeholder(CC_LO);
    let loop8_pos = asm.pos();
    asm.ldr_x_uoff(X16, X6, 0);
    asm.str_x_uoff(X16, X8, 0);
    asm.add_imm(X6, X6, 8);
    asm.add_imm(X8, X8, 8);
    asm.sub_imm(X13, X13, 8);
    asm.cmp_imm(X13, 8);
    asm.b_cond_to(CC_HS, loop8_pos)?;
    let skip8_pos = asm.pos();
    asm.patch_b_cond(skip8_patch, skip8_pos)?;

    // 1-byte tail copy loop.
    let skip1_patch = asm.cbz_placeholder(X13);
    let loop1_pos = asm.pos();
    asm.ldrb_uoff(X16, X6, 0);
    asm.strb_uoff(X16, X8, 0);
    asm.add_imm(X6, X6, 1);
    asm.add_imm(X8, X8, 1);
    asm.sub_imm(X13, X13, 1);
    asm.cmp_imm(X13, 0);
    asm.b_cond_to(CC_NE, loop1_pos)?;
    let done_pos = asm.pos();
    asm.patch_b_cond(skip1_patch, done_pos)?;

    asm.ret();
    Ok(())
}

/// Shared out-of-line AArch64 8B/1B bulk `u8x1` equality loop (`A64StubKind::BulkEqU8`).
///
/// Inputs: `X6 = ptr_a`, `X8 = ptr_b`, `X13 = trips`, `X4 = i_cur` (`i_init`).
/// Returns: `X13 == 0` if all bytes matched; `X13 != 0` with `X4 = chunk_start` on mismatch.
/// Preserves `X5` (`limit`), `X15` (caller's saved `LR`), and `SP`.
fn emit_a64_bulk_eq_u8_stub(asm: &mut Arm64Asm) -> Result<(), AotError> {
    let mut mismatch_patches: Vec<usize> = Vec::new();

    // 8-byte word compare loop.
    asm.cmp_imm(X13, 8);
    let skip8_patch = asm.b_cond_placeholder(CC_LO);
    let loop8_pos = asm.pos();
    asm.ldr_x_uoff(X16, X6, 0);
    asm.ldr_x_uoff(X17, X8, 0);
    asm.cmp_x(X16, X17);
    mismatch_patches.push(asm.b_cond_placeholder(CC_NE));
    asm.add_imm(X6, X6, 8);
    asm.add_imm(X8, X8, 8);
    asm.add_imm(X4, X4, 8);
    asm.sub_imm(X13, X13, 8);
    asm.cmp_imm(X13, 8);
    asm.b_cond_to(CC_HS, loop8_pos)?;
    let skip8_pos = asm.pos();
    asm.patch_b_cond(skip8_patch, skip8_pos)?;

    // 1-byte tail compare loop.
    let skip1_patch = asm.cbz_placeholder(X13);
    let loop1_pos = asm.pos();
    asm.ldrb_uoff(X16, X6, 0);
    asm.ldrb_uoff(X17, X8, 0);
    asm.cmp_x(X16, X17);
    mismatch_patches.push(asm.b_cond_placeholder(CC_NE));
    asm.add_imm(X6, X6, 1);
    asm.add_imm(X8, X8, 1);
    asm.add_imm(X4, X4, 1);
    asm.sub_imm(X13, X13, 1);
    asm.cmp_imm(X13, 0);
    asm.b_cond_to(CC_NE, loop1_pos)?;
    let eq_done_pos = asm.pos();
    asm.patch_b_cond(skip1_patch, eq_done_pos)?;
    for p in mismatch_patches {
        asm.patch_b_cond(p, eq_done_pos)?;
    }

    asm.ret();
    Ok(())
}

/// Shared out-of-line `AArch64` `NEON` 16-byte scan stub, specialised by test count (`1..=4`).
///
/// Advances only the induction variable (`X4`); the original scalar loop then runs the matching
/// (or exiting) iteration itself so every trap (`70`/`71`) and side effect matches `Tier 0`.
/// Never reads outside `[src_ptr, src_ptr + src_len)`: the trailing partial chunk is loaded from
/// `src_ptr + src_len - 16`.
///
/// - Inputs: `X4 = i_init`, `X5 = limit`, `X6 = base`, `X8` = `lo` bytes (bits `8*t`) and `span`
///   bytes (bits `32 + 8*t`), `X13 = src_ptr`, `X14 = src_len`, `X16 = bound_hi` (`u64::MAX` when
///   unbounded).
/// - Returns `X4` = new `i`. Preserves `X15` (caller's saved `LR`), `SP`, all allocatable GPRs,
///   and all allocatable `v4..=v27` registers.
#[expect(
    clippy::too_many_lines,
    reason = "linear AArch64 NEON 16-byte bulk scan stub with tail and trap-preserving guards"
)]
fn emit_a64_bulk_scan_u8_stub(asm: &mut Arm64Asm, tests: u8) -> Result<(), AotError> {
    const DATA: u8 = 0;
    const TMP: u8 = 1;
    const ACC: u8 = 2;
    const LO_REGS: [u8; 4] = [3, 28, 29, 30];
    const SPAN_REGS: [u8; 4] = [31, 4, 5, 6];
    let n_tests = usize::from(tests);
    let mut keep_patches: Vec<usize> = Vec::new();

    // Guards: any 0-trip, signed overflow, negative/OOB start, or `src_len < 16` returns `i_init`.
    asm.cmp_x(X4, X5);
    keep_patches.push(asm.b_cond_placeholder(CC_GE));
    asm.subs_x(X5, X5, X4); // X5 = trips
    keep_patches.push(asm.b_cond_placeholder(CC_VS));
    asm.adds_x(X6, X6, X4); // X6 = start = base + i_init
    keep_patches.push(asm.b_cond_placeholder(CC_VS));
    keep_patches.push(asm.b_cond_placeholder(CC_MI));
    asm.cmp_imm(X14, 16);
    keep_patches.push(asm.b_cond_placeholder(CC_LO));
    asm.cmp_x(X6, X14);
    keep_patches.push(asm.b_cond_placeholder(CC_HS));

    // Pointers and `n_cap = min(bytes_left, bound_hi, trips)`.
    asm.add_x(X6, X6, X13); // X6 = cursor = src_ptr + start
    asm.add_x(X13, X13, X14); // X13 = src_end
    asm.sub_x(X14, X13, X6); // X14 = bytes_left
    asm.sub_imm(X13, X13, 16); // X13 = last_chunk = src_end - 16
    asm.cmp_x(X14, X16);
    asm.csel_x(X14, X16, X14, CC_HI); // min(bytes_left, bound_hi)
    asm.cmp_x(X14, X5);
    asm.csel_x(X14, X5, X14, CC_HI); // X14 = n_cap
                                     // Result when nothing matches: `limit` if every iteration is in range, else `i_init`.
    asm.add_x(X16, X4, X5); // X16 = limit
    asm.cmp_x(X14, X5);
    asm.csel_x(X5, X16, X4, CC_EQ); // X5 = nomatch_result

    // Save any allocatable NEON registers touched (`v4..=v6` when `tests >= 2`).
    if tests >= 2 {
        asm.stp_q_pre(4, 5, SP, -32);
    }
    if tests >= 4 {
        asm.stp_q_pre(6, 7, SP, -32);
    }

    // Broadcast each `(lo_t, span_t)` byte into its 16-lane vector register.
    for (idx, (&lo_reg, &span_reg)) in LO_REGS
        .iter()
        .zip(SPAN_REGS.iter())
        .take(n_tests)
        .enumerate()
    {
        asm.dup_v16b_w(lo_reg, X8);
        asm.lsr_imm(X16, X8, 32);
        asm.dup_v16b_w(span_reg, X16);
        if idx + 1 < n_tests {
            asm.lsr_imm(X8, X8, 8);
        }
    }
    asm.movz(X8, 0, 0); // X8 = k (offset from i_init)

    // Produces a 64-bit nibble mask in `X16`: nibble `j` (bits `4j..4j+3`) is `0xF` iff lane `j` matched.
    let emit_match_mask = |buf: &mut Arm64Asm| {
        for (idx, (&lo_reg, &span_reg)) in LO_REGS
            .iter()
            .zip(SPAN_REGS.iter())
            .take(n_tests)
            .enumerate()
        {
            buf.sub_v16b(TMP, DATA, lo_reg);
            if idx == 0 {
                buf.cmhs_v16b(ACC, span_reg, TMP);
            } else {
                buf.cmhs_v16b(TMP, span_reg, TMP);
                buf.orr_v16b(ACC, ACC, TMP);
            }
        }
        buf.shrn_v8b_v8h(ACC, ACC, 4);
        buf.fmov_x_d(X16, ACC);
    };

    let loop_pos = asm.pos();
    asm.cmp_x(X6, X13);
    let tail_patch = asm.b_cond_placeholder(CC_HI);
    asm.ldr_q_uoff(DATA, X6, 0);
    emit_match_mask(asm);
    let found_patch = asm.cbnz_placeholder(X16);
    asm.add_imm(X6, X6, 16);
    asm.add_imm(X8, X8, 16);
    asm.cmp_x(X8, X14);
    asm.b_cond_to(CC_LO, loop_pos)?;
    let nomatch_uncond_patch = asm.b_placeholder();

    let tail_pos = asm.pos();
    asm.patch_b_cond(tail_patch, tail_pos)?;
    asm.ldr_q_uoff(DATA, X13, 0);
    emit_match_mask(asm);
    asm.sub_x(X17, X6, X13); // 1..=15 bytes before cursor
    asm.lsl_imm(X17, X17, 2); // 4..=60 bits
    asm.lsrv_x(X16, X16, X17);
    let mut nomatch_cond_patches = vec![asm.cbz_placeholder(X16)];

    let found_pos = asm.pos();
    asm.patch_b_cond(found_patch, found_pos)?;
    asm.rbit_x(X16, X16);
    asm.clz_x(X16, X16);
    asm.lsr_imm(X16, X16, 2); // lane index 0..=15
    asm.add_x(X8, X8, X16);
    asm.cmp_x(X8, X14);
    nomatch_cond_patches.push(asm.b_cond_placeholder(CC_HS));
    asm.add_x(X4, X4, X8);
    let done_patch = asm.b_placeholder();

    let nomatch_pos = asm.pos();
    asm.patch_b(nomatch_uncond_patch, nomatch_pos)?;
    for p in nomatch_cond_patches {
        asm.patch_b_cond(p, nomatch_pos)?;
    }
    asm.mov_x(X4, X5);

    let done_pos = asm.pos();
    asm.patch_b(done_patch, done_pos)?;
    if tests >= 4 {
        asm.ldp_q_post(6, 7, SP, 32);
    }
    if tests >= 2 {
        asm.ldp_q_post(4, 5, SP, 32);
    }
    asm.ret();

    let keep_pos = asm.pos();
    for p in keep_patches {
        asm.patch_b_cond(p, keep_pos)?;
    }
    asm.ret();
    Ok(())
}

/// Emits the call to the shared `AArch64` `NEON` byte scan stub in front of a scalar scan `Loop`.
/// Uses exclusively unallocated scratch GPRs (`X4, X5, X6, X8, X13, X14, X15, X16, X17`).
#[expect(
    clippy::too_many_arguments,
    reason = "AArch64 bulk scan emitter needs asm buffer, tables, homes, patches and the kernel"
)]
#[expect(
    clippy::too_many_lines,
    reason = "linear AArch64 bulk scan call-site sequence with short-trip and needle guards"
)]
fn emit_a64_bulk_scan_u8(
    asm: &mut Arm64Asm,
    unit_nodes: &[crate::bytecode::NodeFrame],
    scratch: &ScUnitScratch,
    local_home: &[ScLocalHome; 64],
    tables: &AotDispatchTables,
    spill_base_slot: u32,
    patches: &mut A64PatchLists,
    info: BulkU8LoopInfo,
    src: BulkByteSrc,
    base: BulkLoopVal,
    tests: &[BulkScanTest],
) -> Result<(), AotError> {
    let count = u8::try_from(tests.len()).unwrap_or(u8::MAX);
    let kind = match count {
        1 => A64StubKind::BulkScanU8x1,
        2 => A64StubKind::BulkScanU8x2,
        3 => A64StubKind::BulkScanU8x3,
        4 => A64StubKind::BulkScanU8x4,
        _ => return Ok(()),
    };
    let const_seg = match src {
        BulkByteSrc::ConstData(seg_id) => {
            let seg = tables
                .const_segs
                .get(seg_id)
                .copied()
                .ok_or(AotError::UnsupportedGraph("unknown bulk ConstData segment"))?;
            if seg.len < u32::from(BULK_SCAN_MIN_TRIPS) {
                return Ok(());
            }
            Some(seg)
        }
        BulkByteSrc::Region(_) => None,
    };

    let mut skip_patches: Vec<usize> = Vec::new();
    a64_load_bulk_val(
        asm,
        X4,
        BulkLoopVal::Local(info.i_slot),
        unit_nodes,
        scratch,
        local_home,
        spill_base_slot,
    );
    a64_load_bulk_val(
        asm,
        X5,
        info.limit,
        unit_nodes,
        scratch,
        local_home,
        spill_base_slot,
    );
    asm.cmp_x(X4, X5);
    skip_patches.push(asm.b_cond_placeholder(CC_GE));
    asm.subs_x(X16, X5, X4);
    skip_patches.push(asm.b_cond_placeholder(CC_VS));
    asm.cmp_imm(X16, u16::from(BULK_SCAN_MIN_TRIPS));
    skip_patches.push(asm.b_cond_placeholder(CC_LO));

    // A needle outside `0..=255` never matches: stay in the scalar loop.
    for test in tests {
        if let BulkScanTest::Needle(val) = *test {
            a64_load_bulk_val(
                asm,
                X16,
                val,
                unit_nodes,
                scratch,
                local_home,
                spill_base_slot,
            );
            asm.cmp_imm(X16, 255);
            skip_patches.push(asm.b_cond_placeholder(CC_HI));
        }
    }

    a64_load_bulk_val(
        asm,
        X6,
        base,
        unit_nodes,
        scratch,
        local_home,
        spill_base_slot,
    );
    let mut pack = 0u64;
    for (shift, test) in (0u8..).step_by(8).zip(tests) {
        if let BulkScanTest::Range { lo, span } = *test {
            pack |= (u64::from(lo) << shift) | (u64::from(span) << (32 + shift));
        }
    }
    asm.mov_imm64(X8, pack);
    for (shift, test) in (0u8..).step_by(8).zip(tests) {
        if let BulkScanTest::Needle(val) = *test {
            a64_load_bulk_val(
                asm,
                X16,
                val,
                unit_nodes,
                scratch,
                local_home,
                spill_base_slot,
            );
            asm.orr_x_lsl(X8, X8, X16, shift);
        }
    }

    if let (Some(seg), BulkByteSrc::ConstData(_)) = (const_seg, src) {
        let adrp_pos = asm.adrp_add_placeholder(X13);
        patches.const_data_patches.push((adrp_pos, seg.offset));
        asm.mov_imm64(X14, u64::from(seg.len));
    } else if let BulkByteSrc::Region(slot) = src {
        asm.ldr_x_uoff(X13, X28_META, sc_region_off(slot, 0).cast_unsigned());
        asm.ldr_x_uoff(X14, X28_META, sc_region_off(slot, 8).cast_unsigned());
    }
    if let Some(bound) = info.loop_bound {
        asm.mov_imm64(X16, u64::from(bound));
    } else {
        asm.movn(X16, 0, 0); // u64::MAX
    }

    asm.mov_x(X15, X30_LR);
    let bl_pos = asm.bl_placeholder();
    patches.stub_patches.push((bl_pos, kind, false));
    asm.mov_x(X30_LR, X15);

    let i_lh = local_home
        .get(info.i_slot)
        .copied()
        .unwrap_or(ScLocalHome::Unused);
    a64_store_gpr_into_local(asm, i_lh, X4);

    let skip_pos = asm.pos();
    for p in skip_patches {
        asm.patch_b_cond(p, skip_pos)?;
    }
    Ok(())
}

/// Returns `(patch_pos, is_cond)` jump patches targeting the enclosing `Block`'s `End`.
#[expect(
    clippy::too_many_arguments,
    reason = "AArch64 bulk u8x1 fast-path emitter needs asm buffer, tables, homes, and patch list"
)]
#[expect(
    clippy::too_many_lines,
    reason = "linear AArch64 machine-code sequence for bulk u8x1 copy and equality fast paths"
)]
fn emit_a64_bulk_u8_loop(
    asm: &mut Arm64Asm,
    unit_nodes: &[crate::bytecode::NodeFrame],
    scratch: &ScUnitScratch,
    local_home: &[ScLocalHome; 64],
    tables: &AotDispatchTables,
    spill_base_slot: u32,
    patches: &mut A64PatchLists,
    info: BulkU8LoopInfo,
) -> Result<Vec<(usize, bool)>, AotError> {
    let i_lh = local_home
        .get(info.i_slot)
        .copied()
        .unwrap_or(ScLocalHome::Unused);
    if !matches!(i_lh, ScLocalHome::Gpr(_) | ScLocalHome::Slot(_)) {
        return Ok(Vec::new());
    }
    if let BulkU8LoopKind::Scan {
        src,
        base,
        tests,
        count,
    } = info.kind
    {
        let tests = tests.get(..usize::from(count)).unwrap_or_default();
        emit_a64_bulk_scan_u8(
            asm,
            unit_nodes,
            scratch,
            local_home,
            tables,
            spill_base_slot,
            patches,
            info,
            src,
            base,
            tests,
        )?;
        return Ok(Vec::new());
    }

    let (base_a, base_b, src_a_kind, src_b_kind) = match info.kind {
        BulkU8LoopKind::Copy {
            src,
            src_base,
            dst_slot,
            dst_base,
        } => (src_base, dst_base, src, BulkByteSrc::Region(dst_slot)),
        BulkU8LoopKind::Eq {
            src_a,
            a_base,
            src_b,
            b_base,
        } => (a_base, b_base, src_a, src_b),
        BulkU8LoopKind::Scan { .. } => return Ok(Vec::new()),
    };

    // Load operands into unallocated scratch registers:
    // X4 = i_init, X5 = limit, X6 = base_a, X8 = base_b.
    a64_load_bulk_val(
        asm,
        X4,
        BulkLoopVal::Local(info.i_slot),
        unit_nodes,
        scratch,
        local_home,
        spill_base_slot,
    );
    a64_load_bulk_val(
        asm,
        X5,
        info.limit,
        unit_nodes,
        scratch,
        local_home,
        spill_base_slot,
    );
    a64_load_bulk_val(
        asm,
        X6,
        base_a,
        unit_nodes,
        scratch,
        local_home,
        spill_base_slot,
    );
    a64_load_bulk_val(
        asm,
        X8,
        base_b,
        unit_nodes,
        scratch,
        local_home,
        spill_base_slot,
    );

    let mut fallback_patches: Vec<usize> = Vec::new();
    let mut block_exit_patches: Vec<(usize, bool)> = Vec::new();

    // If i_init >= limit -> 0 trips, exit enclosing Block immediately without modifying local[i].
    asm.cmp_x(X4, X5);
    block_exit_patches.push((asm.b_cond_placeholder(CC_GE), true));

    // X13 = trips = limit - i_init (fallback on signed overflow).
    asm.subs_x(X13, X5, X4);
    fallback_patches.push(asm.b_cond_placeholder(CC_VS));

    // LoopBound guard: if trips > bound_hi -> fallback so scalar loop hits exact first trap.
    if let Some(bound_hi) = info.loop_bound {
        asm.mov_imm64(X16, u64::from(bound_hi));
        asm.cmp_x(X13, X16);
        fallback_patches.push(asm.b_cond_placeholder(CC_HI));
    }

    // Validate [a_start .. a_start + trips) <= src_a_len.
    asm.adds_x(X6, X6, X4);
    fallback_patches.push(asm.b_cond_placeholder(CC_VS));
    fallback_patches.push(asm.b_cond_placeholder(CC_MI));
    asm.adds_x(X16, X6, X13);
    fallback_patches.push(asm.b_cond_placeholder(CC_HS)); // unsigned carry = overflow
    match src_a_kind {
        BulkByteSrc::ConstData(seg_id) => {
            let seg = tables
                .const_segs
                .get(seg_id)
                .copied()
                .ok_or(AotError::UnsupportedGraph("unknown bulk ConstData segment"))?;
            asm.mov_imm64(X17, u64::from(seg.len));
        }
        BulkByteSrc::Region(slot) => {
            asm.ldr_x_uoff(X17, X28_META, sc_region_off(slot, 8).cast_unsigned());
        }
    }
    asm.cmp_x(X16, X17);
    fallback_patches.push(asm.b_cond_placeholder(CC_HI));

    // Validate [b_start .. b_start + trips) <= src_b_len.
    asm.adds_x(X8, X8, X4);
    fallback_patches.push(asm.b_cond_placeholder(CC_VS));
    fallback_patches.push(asm.b_cond_placeholder(CC_MI));
    asm.adds_x(X16, X8, X13);
    fallback_patches.push(asm.b_cond_placeholder(CC_HS));
    match src_b_kind {
        BulkByteSrc::ConstData(seg_id) => {
            let seg = tables
                .const_segs
                .get(seg_id)
                .copied()
                .ok_or(AotError::UnsupportedGraph("unknown bulk ConstData segment"))?;
            asm.mov_imm64(X17, u64::from(seg.len));
        }
        BulkByteSrc::Region(slot) => {
            asm.ldr_x_uoff(X17, X28_META, sc_region_off(slot, 8).cast_unsigned());
        }
    }
    asm.cmp_x(X16, X17);
    fallback_patches.push(asm.b_cond_placeholder(CC_HI));

    match info.kind {
        BulkU8LoopKind::Copy { src, dst_slot, .. } => {
            // Same-slot aliasing guard: fall back to scalar byte loop on overlapping forward shifts.
            if src == BulkByteSrc::Region(dst_slot) {
                asm.cmp_x(X8, X6);
                let no_overlap_patch = asm.b_cond_placeholder(CC_LS);
                asm.add_x(X16, X6, X13);
                asm.cmp_x(X16, X8);
                fallback_patches.push(asm.b_cond_placeholder(CC_HI));
                let no_overlap_pos = asm.pos();
                asm.patch_b_cond(no_overlap_patch, no_overlap_pos)?;
            }

            // Compute raw pointers: X6 = src_ptr, X8 = dst_ptr.
            match src {
                BulkByteSrc::ConstData(seg_id) => {
                    let seg = tables
                        .const_segs
                        .get(seg_id)
                        .copied()
                        .ok_or(AotError::UnsupportedGraph("unknown bulk ConstData segment"))?;
                    let adrp_pos = asm.adrp_add_placeholder(X17);
                    patches.const_data_patches.push((adrp_pos, seg.offset));
                    asm.add_x(X6, X6, X17);
                }
                BulkByteSrc::Region(src_slot) => {
                    asm.ldr_x_uoff(X17, X28_META, sc_region_off(src_slot, 0).cast_unsigned());
                    asm.add_x(X6, X6, X17);
                }
            }
            asm.ldr_x_uoff(X17, X28_META, sc_region_off(dst_slot, 0).cast_unsigned());
            asm.add_x(X8, X8, X17);

            // Delegate 32B NEON + 8B + 1B copy to shared out-of-line stub (saving LR in scratch X15).
            asm.mov_x(X15, X30_LR);
            let bl_pos = asm.bl_placeholder();
            patches
                .stub_patches
                .push((bl_pos, A64StubKind::BulkCopyU8, false));
            asm.mov_x(X30_LR, X15);

            // Update local[i] = limit (X5) and jump to enclosing Block End.
            a64_store_gpr_into_local(asm, i_lh, X5);
            block_exit_patches.push((asm.b_placeholder(), false));

            // Fallback path lands right here and falls through into scalar loop.
            let fallback_pos = asm.pos();
            for p in fallback_patches {
                asm.patch_b_cond(p, fallback_pos)?;
            }
        }
        BulkU8LoopKind::Eq { src_a, src_b, .. } => {
            // Compute raw pointers: X6 = ptr_a, X8 = ptr_b, X4 = i_cur (starts at i_init).
            match src_a {
                BulkByteSrc::ConstData(seg_id) => {
                    let seg = tables
                        .const_segs
                        .get(seg_id)
                        .copied()
                        .ok_or(AotError::UnsupportedGraph("unknown bulk ConstData segment"))?;
                    let adrp_pos = asm.adrp_add_placeholder(X17);
                    patches.const_data_patches.push((adrp_pos, seg.offset));
                    asm.add_x(X6, X6, X17);
                }
                BulkByteSrc::Region(slot) => {
                    asm.ldr_x_uoff(X17, X28_META, sc_region_off(slot, 0).cast_unsigned());
                    asm.add_x(X6, X6, X17);
                }
            }
            match src_b {
                BulkByteSrc::ConstData(seg_id) => {
                    let seg = tables
                        .const_segs
                        .get(seg_id)
                        .copied()
                        .ok_or(AotError::UnsupportedGraph("unknown bulk ConstData segment"))?;
                    let adrp_pos = asm.adrp_add_placeholder(X17);
                    patches.const_data_patches.push((adrp_pos, seg.offset));
                    asm.add_x(X8, X8, X17);
                }
                BulkByteSrc::Region(slot) => {
                    asm.ldr_x_uoff(X17, X28_META, sc_region_off(slot, 0).cast_unsigned());
                    asm.add_x(X8, X8, X17);
                }
            }

            // Delegate 8B + 1B compare to shared out-of-line stub (saving LR in scratch X15).
            asm.mov_x(X15, X30_LR);
            let bl_pos = asm.bl_placeholder();
            patches
                .stub_patches
                .push((bl_pos, A64StubKind::BulkEqU8, false));
            asm.mov_x(X30_LR, X15);

            // X13 != 0 -> mismatch found at chunk/byte start X4.
            let mismatch_patch = asm.cbnz_placeholder(X13);

            // All bytes equal: update local[i] = limit (X5) and jump to enclosing Block End.
            a64_store_gpr_into_local(asm, i_lh, X5);
            block_exit_patches.push((asm.b_placeholder(), false));

            // Mismatch path: set local[i] = X4 (chunk start) and fall into scalar loop.
            let mismatch_pos = asm.pos();
            asm.patch_b_cond(mismatch_patch, mismatch_pos)?;
            a64_store_gpr_into_local(asm, i_lh, X4);

            // Guard fallback path lands right here and falls through into scalar loop.
            let fallback_pos = asm.pos();
            for p in fallback_patches {
                asm.patch_b_cond(p, fallback_pos)?;
            }
        }
        BulkU8LoopKind::Scan { .. } => {}
    }

    Ok(block_exit_patches)
}

fn emit_a64_loop_backedge_jump(
    asm: &mut Arm64Asm,
    body_start_offset: usize,
    fuel_home: ScHome,
    spill_base: u32,
    bounded: bool,
) -> Result<(), AotError> {
    if bounded {
        match fuel_home {
            ScHome::Gpr(r) | ScHome::AliasGpr(r) => {
                asm.cbnz_insns(r, 4);
                asm.sys_exit_group(AOT_EXIT_CONTRACT_FAILED as u32);
                asm.sub_imm(r, r, 1);
            }
            ScHome::Spill(s) => {
                let off = a64_spill_off(spill_base, s);
                asm.ldr_x_uoff(X16, SP, off);
                asm.cbnz_insns(X16, 4);
                asm.sys_exit_group(AOT_EXIT_CONTRACT_FAILED as u32);
                asm.sub_imm(X16, X16, 1);
                asm.str_x_uoff(X16, SP, off);
            }
            _ => {}
        }
    }
    asm.b_to(body_start_offset)
}

/// Emits packed `x27` budget subtraction and overflow check (`exit(75)` via `StackOverflow75` stub).
fn emit_a64_budget_sub_check(asm: &mut Arm64Asm, delta_u32: u32, patches: &mut A64PatchLists) {
    asm.mov_imm64(X16, u64::from(delta_u32));
    asm.subs_x(X27_BUDGET, X27_BUDGET, X16);
    let p_depth = asm.b_cond_placeholder(CC_MI);
    patches
        .stub_patches
        .push((p_depth, A64StubKind::StackOverflow75, true));
    asm.tst_bit(X27_BUDGET, 21);
    let p_units = asm.b_cond_placeholder(CC_NE);
    patches
        .stub_patches
        .push((p_units, A64StubKind::StackOverflow75, true));
}

// ---- Region Startup & Out-of-Line Runtime Stubs (AArch64) ----

fn emit_a64_save_callee_to_x28(asm: &mut Arm64Asm) {
    let base = SC_R15_SAVE_OFF as u32;
    for (i, &r) in A64_CALLEE_SAVED_GPRS.iter().enumerate() {
        asm.str_x_uoff(r, X28_META, base + (i as u32) * 8);
    }
    asm.str_x_uoff(X30_LR, X28_META, base + 64);
}

fn emit_a64_restore_callee_from_x28(asm: &mut Arm64Asm) {
    let base = SC_R15_SAVE_OFF as u32;
    for (i, &r) in A64_CALLEE_SAVED_GPRS.iter().enumerate() {
        asm.ldr_x_uoff(r, X28_META, base + (i as u32) * 8);
    }
    asm.ldr_x_uoff(X30_LR, X28_META, base + 64);
}

fn emit_a64_region_startup(
    asm: &mut Arm64Asm,
    regions: &[Option<AotRegionDecl>; MAX_REGION_SLOTS],
) -> Result<(), AotError> {
    for (slot, opt_decl) in regions.iter().enumerate() {
        let Some(decl) = *opt_decl else {
            continue;
        };
        let off_base = sc_region_off(slot, 0) as u32;
        let off_len = sc_region_off(slot, 8) as u32;
        let off_cap = sc_region_off(slot, 16) as u32;

        if decl.role == RegionRole::Input {
            if decl.max_len == 0 {
                // Probe 1 byte from stdin: must see EOF (0), else exit(74).
                let probe_pos = asm.pos();
                asm.movz(X0, 0, 0);
                asm.addr_uoff(X1, X28_META, SC_SCRATCH_IO_OFF as u32);
                asm.movz(X2, 1, 0);
                if asm.is_macos {
                    asm.darwin_call(DarwinSym::Read);
                    asm.cmp_imm(X0, 0);
                    let ok_p = asm.b_cond_placeholder(CC_GE);
                    asm.darwin_call_errno_neg();
                    asm.cmn_imm(X0, 4); // -EINTR
                    asm.b_cond_to(CC_EQ, probe_pos)?;
                    let ok_pos = asm.pos();
                    asm.patch_b_cond(ok_p, ok_pos)?;
                } else {
                    asm.movz(X8, SYS_READ as u16, 0);
                    asm.svc0();
                    asm.cmn_imm(X0, 4); // EINTR
                    asm.b_cond_to(CC_EQ, probe_pos)?;
                }
                asm.cbz_insns(X0, 4);
                asm.sys_exit_group(AOT_EXIT_REGION_OOM as u32);
            } else {
                let max_cap = page_align_u64(asm.is_macos, decl.max_len);
                let first_page: u16 = if asm.is_macos {
                    MACOS_VM_PAGE_SIZE as u16
                } else {
                    4096
                };
                // x19 = len, x20 = cap, x21 = base
                asm.movz(X19, 0, 0);
                asm.movz(X20, 0, 0);
                asm.movz(X21, 0, 0);

                let read_loop = asm.pos();
                asm.mov_imm64(X9, decl.max_len);
                asm.cmp_x(X19, X9);
                let not_full_patch = asm.b_cond_placeholder(CC_LO);

                // Already read max_len bytes: probe 1 extra byte to verify EOF (else oversized -> exit(74)).
                let probe_eof = asm.pos();
                asm.movz(X0, 0, 0);
                asm.addr_uoff(X1, X28_META, SC_SCRATCH_IO_OFF as u32);
                asm.movz(X2, 1, 0);
                if asm.is_macos {
                    asm.darwin_call(DarwinSym::Read);
                    asm.cmp_imm(X0, 0);
                    let ok_p = asm.b_cond_placeholder(CC_GE);
                    asm.darwin_call_errno_neg();
                    asm.cmn_imm(X0, 4);
                    asm.b_cond_to(CC_EQ, probe_eof)?;
                    let ok_pos = asm.pos();
                    asm.patch_b_cond(ok_p, ok_pos)?;
                } else {
                    asm.movz(X8, SYS_READ as u16, 0);
                    asm.svc0();
                    asm.cmn_imm(X0, 4);
                    asm.b_cond_to(CC_EQ, probe_eof)?;
                }
                let probe_done_patch = asm.cbz_placeholder(X0);
                asm.sys_exit_group(AOT_EXIT_REGION_OOM as u32);

                let not_full_pos = asm.pos();
                asm.patch_b_cond(not_full_patch, not_full_pos)?;

                asm.cmp_x(X19, X20);
                let have_cap_1 = asm.b_cond_placeholder(CC_LO);

                let grow_mremap = asm.cbnz_placeholder(X20);
                // First allocation: 1 VM page (4 KiB Linux / 16 KiB macOS)
                asm.movz(X1, first_page, 0);
                asm.sys_mmap_anon_x1();
                asm.mov_x(X21, X0);
                asm.movz(X20, first_page, 0);
                let have_cap_2 = asm.b_placeholder();

                let mremap_pos = asm.pos();
                asm.patch_b_cond(grow_mremap, mremap_pos)?;
                asm.lsl_imm(X22, X20, 1); // new_cap = cap * 2
                asm.mov_imm64(X9, max_cap);
                asm.cmp_x(X22, X9);
                asm.csel_x(X22, X9, X22, CC_HI); // clamp to max_cap
                asm.mov_x(X0, X21);
                asm.mov_x(X1, X20);
                asm.mov_x(X2, X22);
                asm.sys_mremap_x0_x1_x2();
                asm.mov_x(X21, X0);
                asm.mov_x(X20, X22);

                let have_cap_pos = asm.pos();
                asm.patch_b_cond(have_cap_1, have_cap_pos)?;
                asm.patch_b(have_cap_2, have_cap_pos)?;

                // count = min(cap, max_len) - len
                asm.mov_imm64(X2, decl.max_len);
                asm.cmp_x(X20, X2);
                asm.csel_x(X2, X20, X2, CC_LO);
                asm.sub_x(X2, X2, X19);
                asm.movz(X0, 0, 0);
                asm.add_x(X1, X21, X19);
                if asm.is_macos {
                    asm.darwin_call(DarwinSym::Read);
                    asm.cmp_imm(X0, 0);
                    let ok_p = asm.b_cond_placeholder(CC_GE);
                    asm.darwin_call_errno_neg();
                    asm.cmn_imm(X0, 4); // -EINTR
                    asm.b_cond_to(CC_EQ, read_loop)?;
                    let ok_pos = asm.pos();
                    asm.patch_b_cond(ok_p, ok_pos)?;
                } else {
                    asm.movz(X8, SYS_READ as u16, 0);
                    asm.svc0();
                    asm.cmn_imm(X0, 4); // EINTR
                    asm.b_cond_to(CC_EQ, read_loop)?;
                }
                asm.cmp_imm(X0, 0);
                asm.b_cond_insns(CC_GE, 4);
                asm.sys_exit_group(AOT_EXIT_REGION_OOM as u32);
                let read_done_patch = asm.cbz_placeholder(X0);
                asm.add_x(X19, X19, X0);
                asm.b_to(read_loop)?;

                let input_done = asm.pos();
                asm.patch_b_cond(probe_done_patch, input_done)?;
                asm.patch_b_cond(read_done_patch, input_done)?;
                asm.str_x_uoff(X21, X28_META, off_base);
                asm.str_x_uoff(X19, X28_META, off_len);
                asm.str_x_uoff(X20, X28_META, off_cap);
            }
        } else if decl.min_len > 0 {
            let elem_bytes = decl.elem.region_elem_bytes() as u64;
            let init_cap = page_align_u64(asm.is_macos, decl.min_len.saturating_mul(elem_bytes));
            asm.mov_imm64(X1, init_cap);
            asm.sys_mmap_anon_x1();
            asm.str_x_uoff(X0, X28_META, off_base);
            asm.mov_imm64(X9, decl.min_len);
            asm.str_x_uoff(X9, X28_META, off_len);
            asm.mov_imm64(X9, init_cap);
            asm.str_x_uoff(X9, X28_META, off_cap);
        }
    }
    Ok(())
}

/// Emits a fail-closed pinned-buffer check on `slot_off_reg` (`slot * 32`): if
/// `((pinned_mask >> (slot_off >> 5)) & 1) != 0`, traps with `74` without clobbering `x0..x4`.
fn emit_a64_check_not_pinned(asm: &mut Arm64Asm, slot_off_reg: u8) {
    asm.lsr_imm(X9, slot_off_reg, 5);
    asm.ldr_x_uoff(X10, X28_META, SC_CALLER_PINNED_MASK_OFF as u32);
    asm.lsrv_x(X10, X10, X9);
    asm.tst_bit(X10, 0);
    asm.b_cond_insns(CC_EQ, 4);
    asm.sys_exit_group(AOT_EXIT_REGION_OOM as u32);
}

/// Shared out-of-line stub for `RegionNew`.
/// Calling convention: `x0 = len`, `x1 = slot_off`, `x2 = elem_shift (0|3)`, `x3 = min_len`, `x4 = max_len`.
fn emit_a64_region_new_stub(asm: &mut Arm64Asm, shared_lib: bool) -> Result<(), AotError> {
    emit_a64_save_callee_to_x28(asm);
    if shared_lib {
        emit_a64_check_not_pinned(asm, X1);
    }
    asm.mov_x(X19, X0); // x19 = len
    asm.add_x(X20, X28_META, X1); // x20 = &desc

    // Require min_len <= len <= max_len (unsigned covers negative len), else exit(74).
    asm.cmp_x(X19, X3);
    asm.b_cond_insns(CC_HS, 4);
    asm.sys_exit_group(AOT_EXIT_REGION_OOM as u32);
    asm.cmp_x(X19, X4);
    asm.b_cond_insns(CC_LS, 4);
    asm.sys_exit_group(AOT_EXIT_REGION_OOM as u32);

    // x21 = len << elem_shift (needed bytes)
    asm.lslv_x(X21, X19, X2);
    // x22 = desc.cap; if needed <= cap -> reuse
    asm.ldr_x_uoff(X22, X20, 16);
    asm.cmp_x(X21, X22);
    let reuse_patch = asm.b_cond_placeholder(CC_LS);

    // if cap != 0 -> munmap(desc.base, cap)
    let skip_unmap_patch = asm.cbz_placeholder(X22);
    asm.ldr_x_uoff(X0, X20, 0);
    asm.mov_x(X1, X22);
    asm.sys_munmap_x0_x1();
    asm.str_x_uoff(XZR, X20, 0);
    asm.str_x_uoff(XZR, X20, 8);
    asm.str_x_uoff(XZR, X20, 16);

    let skip_unmap_pos = asm.pos();
    asm.patch_b_cond(skip_unmap_patch, skip_unmap_pos)?;

    // x21 = align_up_vm_page(needed)
    asm.align_up_vm_page(X21, X10);
    asm.mov_x(X1, X21);
    asm.sys_mmap_anon_x1();
    asm.str_x_uoff(X0, X20, 0);
    asm.str_x_uoff(X19, X20, 8);
    asm.str_x_uoff(X21, X20, 16);
    let done_patch = asm.b_placeholder();

    let reuse_pos = asm.pos();
    asm.patch_b_cond(reuse_patch, reuse_pos)?;
    asm.ldr_x_uoff(X9, X20, 0);
    asm.mov_x(X10, X21);
    asm.emit_zero_mem(X9, X10)?;
    asm.str_x_uoff(X19, X20, 8);

    let done_pos = asm.pos();
    asm.patch_b(done_patch, done_pos)?;
    emit_a64_restore_callee_from_x28(asm);
    asm.ret();
    Ok(())
}

/// Shared out-of-line stub for `RegionGrow`.
/// Calling convention: `x0 = add_len`, `x1 = slot_off`, `x2 = elem_shift (0|3)`, `x3 = max_len`;
/// returns `x0 = new_len`.
fn emit_a64_region_grow_stub(asm: &mut Arm64Asm, shared_lib: bool) -> Result<(), AotError> {
    emit_a64_save_callee_to_x28(asm);
    if shared_lib {
        emit_a64_check_not_pinned(asm, X1);
    }
    asm.mov_x(X19, X0); // x19 = add_len
    asm.add_x(X20, X28_META, X1); // x20 = &desc
    asm.mov_x(X21, X2); // x21 = elem_shift
    asm.mov_x(X22, X3); // x22 = max_len

    // Check add_len <= max_len (unsigned covers negative add_len)
    asm.cmp_x(X19, X22);
    asm.b_cond_insns(CC_LS, 4);
    asm.sys_exit_group(AOT_EXIT_REGION_OOM as u32);

    // x23 = old_len; x24 = old_len + add_len; check new_len <= max_len
    asm.ldr_x_uoff(X23, X20, 8);
    asm.add_x(X24, X23, X19);
    asm.cmp_x(X24, X22);
    asm.b_cond_insns(CC_LS, 4);
    asm.sys_exit_group(AOT_EXIT_REGION_OOM as u32);

    // if add_len == 0 -> done
    let done_patch = asm.cbz_placeholder(X19);

    // x25 = new_len << elem_shift (needed bytes)
    asm.lslv_x(X25, X24, X21);
    // x26 = desc.cap; if needed <= cap -> zero_tail
    asm.ldr_x_uoff(X26, X20, 16);
    asm.cmp_x(X25, X26);
    let zero_tail_1 = asm.b_cond_placeholder(CC_LS);

    // x25 = align_up_vm_page(needed)
    asm.align_up_vm_page(X25, X10);

    let mremap_patch = asm.cbnz_placeholder(X26);
    // Initial mmap
    asm.mov_x(X1, X25);
    asm.sys_mmap_anon_x1();
    asm.str_x_uoff(X0, X20, 0);
    asm.str_x_uoff(X25, X20, 16);
    let zero_tail_2 = asm.b_placeholder();

    let mremap_pos = asm.pos();
    asm.patch_b_cond(mremap_patch, mremap_pos)?;
    // x25 = min(max(x25, cap * 2), align_up_vm_page(max_len << elem_shift))
    asm.lsl_imm(X9, X26, 1);
    asm.cmp_x(X9, X25);
    asm.csel_x(X25, X9, X25, CC_HI);
    asm.lslv_x(X9, X22, X21);
    asm.align_up_vm_page(X9, X10);
    asm.cmp_x(X25, X9);
    asm.csel_x(X25, X9, X25, CC_HI);

    asm.ldr_x_uoff(X0, X20, 0);
    asm.mov_x(X1, X26);
    asm.mov_x(X2, X25);
    asm.sys_mremap_x0_x1_x2();
    asm.str_x_uoff(X0, X20, 0);
    asm.str_x_uoff(X25, X20, 16);

    let zero_tail_pos = asm.pos();
    asm.patch_b_cond(zero_tail_1, zero_tail_pos)?;
    asm.patch_b(zero_tail_2, zero_tail_pos)?;

    // Zero [base + (old_len << shift) .. +(add_len << shift)) and update desc.len = new_len.
    asm.ldr_x_uoff(X9, X20, 0);
    asm.lslv_x(X10, X23, X21);
    asm.add_x(X9, X9, X10);
    asm.lslv_x(X10, X19, X21);
    asm.emit_zero_mem(X9, X10)?;
    asm.str_x_uoff(X24, X20, 8);

    let done_pos = asm.pos();
    asm.patch_b_cond(done_patch, done_pos)?;
    asm.mov_x(X0, X24);
    emit_a64_restore_callee_from_x28(asm);
    asm.ret();
    Ok(())
}

/// Shared out-of-line stub for `RegionFree` and `RegionDrop`.
/// Calling convention: `x0 = slot_off`.
fn emit_a64_region_free_stub(asm: &mut Arm64Asm, shared_lib: bool) -> Result<(), AotError> {
    emit_a64_save_callee_to_x28(asm);
    if shared_lib {
        emit_a64_check_not_pinned(asm, X0);
    }
    asm.add_x(X19, X28_META, X0);
    asm.ldr_x_uoff(X1, X19, 16);
    let skip_patch = asm.cbz_placeholder(X1);
    asm.ldr_x_uoff(X0, X19, 0);
    asm.sys_munmap_x0_x1();
    let skip_pos = asm.pos();
    asm.patch_b_cond(skip_patch, skip_pos)?;
    asm.str_x_uoff(XZR, X19, 0);
    asm.str_x_uoff(XZR, X19, 8);
    asm.str_x_uoff(XZR, X19, 16);
    emit_a64_restore_callee_from_x28(asm);
    asm.ret();
    Ok(())
}

fn emit_a64_region_move(asm: &mut Arm64Asm, src_slot: usize, dst_slot: usize) {
    if asm.shared_lib_trap {
        let check_mask = (1u64 << src_slot) | (1u64 << dst_slot);
        asm.mov_imm64(X16, check_mask);
        asm.ldr_x_uoff(X17, X28_META, SC_CALLER_PINNED_MASK_OFF as u32);
        asm.tst_x(X17, X16);
        asm.b_cond_insns(CC_EQ, 4);
        asm.sys_exit_group(AOT_EXIT_REGION_OOM as u32);
    }
    let s0 = sc_region_off(src_slot, 0) as u32;
    let s8 = sc_region_off(src_slot, 8) as u32;
    let s16 = sc_region_off(src_slot, 16) as u32;
    let d0 = sc_region_off(dst_slot, 0) as u32;
    let d8 = sc_region_off(dst_slot, 8) as u32;
    let d16 = sc_region_off(dst_slot, 16) as u32;
    asm.ldr_x_uoff(X16, X28_META, s0);
    asm.ldr_x_uoff(X17, X28_META, s8);
    asm.str_x_uoff(X16, X28_META, d0);
    asm.str_x_uoff(X17, X28_META, d8);
    asm.ldr_x_uoff(X16, X28_META, s16);
    asm.str_x_uoff(X16, X28_META, d16);
    asm.str_x_uoff(XZR, X28_META, s0);
    asm.str_x_uoff(XZR, X28_META, s8);
    asm.str_x_uoff(XZR, X28_META, s16);
}

// =========================================================================
// v0.7 OS Syscall, Socket, Virtual FD Table & Epoll Emitters (AArch64)
// =========================================================================

fn a64_patch_branch_list(
    asm: &mut Arm64Asm,
    patches: &[(usize, bool)],
    target: usize,
) -> Result<(), AotError> {
    for &(pos, is_cond) in patches {
        if is_cond {
            asm.patch_b_cond(pos, target)?;
        } else {
            asm.patch_b(pos, target)?;
        }
    }
    Ok(())
}

fn emit_a64_error_stubs(
    asm: &mut Arm64Asm,
    blocks: &[(&[(usize, bool)], i64)],
    done_patches: &mut Vec<(usize, bool)>,
) -> Result<(), AotError> {
    for &(plist, errno) in blocks {
        if !plist.is_empty() {
            let pos = asm.pos();
            a64_patch_branch_list(asm, plist, pos)?;
            asm.mov_imm64(X0, errno.cast_unsigned());
            let p = asm.b_placeholder();
            done_patches.push((p, false));
        }
    }
    Ok(())
}

/// Maps the program-global `x28` metadata/scratch buffer (`4096`/`8192`/`16384` bytes on Linux,
/// `16384`/`32768` bytes on macOS where `VFD_AUX` sits at `+16384..+32768`) and initializes
/// `[x28 + A64_VFD_BASE_OFF]` when `needs_vfd_table` is `true`.
fn emit_a64_map_x28(asm: &mut Arm64Asm, needs_path_scratch: bool, needs_vfd_table: bool) {
    let x28_len: u64 = if asm.is_macos {
        if needs_vfd_table {
            32768
        } else {
            16384
        }
    } else if needs_vfd_table {
        16384
    } else if needs_path_scratch {
        8192
    } else {
        4096
    };
    asm.mov_imm64(X1, x28_len);
    asm.sys_mmap_anon_x1();
    asm.mov_x(X28_META, X0);
    if needs_vfd_table {
        asm.addr_uoff(X9, X28_META, A64_VFD_TABLE_OFF);
        asm.str_x_uoff(X9, X28_META, A64_VFD_BASE_OFF);
    }
}

/// Fail-closed region slice validation (`off >= 0 && len >= 0 && off + len <= region.len`),
/// trapping with `exit(71)` on any violation.
/// Expects `off` in `X20`, `len` in `X21`; loads `region.base` into `X19`.
fn emit_a64_check_region_slice_x20_x21(asm: &mut Arm64Asm, slot_opt: Option<usize>) {
    if let Some(slot) = slot_opt {
        asm.ldr_x_uoff(X19, X28_META, sc_region_off(slot, 0) as u32);
        asm.ldr_x_uoff(X9, X28_META, sc_region_off(slot, 8) as u32);
    } else {
        asm.ldr_x_uoff(X10, X28_META, A64_SYS_ARG3_OFF);
        asm.add_x(X10, X28_META, X10);
        asm.ldr_x_uoff(X19, X10, 0);
        asm.ldr_x_uoff(X9, X10, 8);
    }
    // off >= 0
    asm.cmp_imm(X20, 0);
    asm.b_cond_insns(CC_GE, 4);
    asm.sys_exit_group(AOT_EXIT_GATHER_OOB as u32);
    // len >= 0
    asm.cmp_imm(X21, 0);
    asm.b_cond_insns(CC_GE, 4);
    asm.sys_exit_group(AOT_EXIT_GATHER_OOB as u32);
    // off + len (check unsigned overflow via carry clear `CC_LO`)
    asm.adds_x(X10, X20, X21);
    asm.b_cond_insns(CC_LO, 4);
    asm.sys_exit_group(AOT_EXIT_GATHER_OOB as u32);
    // off + len <= region.len
    asm.cmp_x(X10, X9);
    asm.b_cond_insns(CC_LS, 4);
    asm.sys_exit_group(AOT_EXIT_GATHER_OOB as u32);
}

/// Copies and validates a Rul `U8` path slice (`base = X19`, `off = X20`, `len = X21`)
/// into `[X28_META + A64_PATH_SCRATCH_OFF..]` with trailing NUL byte.
fn emit_a64_copy_validate_path(
    asm: &mut Arm64Asm,
    enoent_patches: &mut Vec<(usize, bool)>,
    enametoolong_patches: &mut Vec<(usize, bool)>,
    einval_patches: &mut Vec<(usize, bool)>,
) -> Result<(), AotError> {
    let p_empty = asm.cbz_placeholder(X21);
    enoent_patches.push((p_empty, true));
    asm.movz(X9, 4096, 0);
    asm.cmp_x(X21, X9);
    let p_long = asm.b_cond_placeholder(CC_HS);
    enametoolong_patches.push((p_long, true));

    asm.add_x(X10, X19, X20); // src = base + off
    asm.addr_uoff(X11, X28_META, A64_PATH_SCRATCH_OFF); // dst
    asm.movz(X12, 0, 0); // idx = 0

    let loop_pos = asm.pos();
    asm.cmp_x(X12, X21);
    let done_p = asm.b_cond_placeholder(CC_HS);
    asm.ldrb_reg(X9, X10, X12);
    let nul_p = asm.cbz_w_placeholder(X9);
    einval_patches.push((nul_p, true));
    asm.strb_reg(X9, X11, X12);
    asm.add_imm(X12, X12, 1);
    asm.b_to(loop_pos)?;

    let done_pos = asm.pos();
    asm.patch_b_cond(done_p, done_pos)?;
    asm.strb_reg(XZR, X11, X12);
    Ok(())
}

/// Atomically scans `[X28_META + A64_VFD_BASE_OFF]` (`vfd = 3..1024`) for the lowest free slot
/// (`tag_flags == 0`), claims it with `A64_VFD_TAG_CLAIMING` via `ldar` + `ldaxr`/`stlxr`, and
/// leaves `vfd` in `X24` (callee-saved across syscalls).
fn emit_a64_vfd_alloc_slot_x24(
    asm: &mut Arm64Asm,
    emfile_patches: &mut Vec<(usize, bool)>,
) -> Result<(), AotError> {
    asm.movz(X24, 3, 0);
    asm.ldr_x_uoff(X10, X28_META, A64_VFD_BASE_OFF);
    asm.add_imm(X10, X10, 24); // &vfd_table[3]
    asm.mov_imm64(X11, u64::from(A64_VFD_TAG_CLAIMING));

    let scan_loop = asm.pos();
    asm.add_imm(X12, X10, 4); // &entry.tag_flags
    asm.ldar_w(X9, X12);
    let next_p1 = asm.cbnz_w_placeholder(X9);
    asm.ldaxr_w(X9, X12);
    let next_clrex_p = asm.cbnz_w_placeholder(X9);
    asm.stlxr_w(X13, X11, X12);
    let retry_p = asm.cbnz_w_placeholder(X13);
    asm.patch_b_cond(retry_p, scan_loop)?;
    let found_p = asm.b_placeholder();

    let next_clrex_pos = asm.pos();
    asm.patch_b_cond(next_clrex_p, next_clrex_pos)?;
    asm.clrex();

    let next_pos = asm.pos();
    asm.patch_b_cond(next_p1, next_pos)?;
    asm.add_imm(X10, X10, 8);
    asm.add_imm(X24, X24, 1);
    asm.cmp_imm(X24, A64_VFD_MAX_FDS as u16);
    asm.b_cond_to(CC_LO, scan_loop)?;

    let emfile_p = asm.b_placeholder();
    emfile_patches.push((emfile_p, false));

    let found_pos = asm.pos();
    asm.patch_b(found_p, found_pos)
}

/// Releases a previously claimed VFD slot in `X24` (`tag_flags = 0`) with release semantics,
/// preserving `X0` (negative `-errno`).
fn emit_a64_vfd_release_x24(asm: &mut Arm64Asm) {
    asm.ldr_x_uoff(X10, X28_META, A64_VFD_BASE_OFF);
    asm.add_x_lsl(X10, X10, X24, 3);
    asm.add_imm(X10, X10, 4);
    asm.stlr_w(XZR, X10);
}

/// Publishes `(os_fd_reg, tag_reg)` into VFD slot `X24` with release semantics (`stlr w`),
/// ensuring any concurrent reader observing `tag_flags` via `ldar` sees `os_fd`.
fn emit_a64_vfd_publish_x24(asm: &mut Arm64Asm, os_fd_reg: u8, tag_reg: u8) {
    asm.ldr_x_uoff(X10, X28_META, A64_VFD_BASE_OFF);
    asm.add_x_lsl(X10, X10, X24, 3);
    asm.str_w_uoff(os_fd_reg, X10, 0);
    asm.add_imm(X11, X10, 4);
    asm.stlr_w(tag_reg, X11);
}

/// Relocates kernel `os_fd` in `X0` to `>= 3` via `fcntl(F_DUPFD_CLOEXEC, 3)` + `close(old)`
/// when parent closed stdio, preserving `X19..=X26` and `X28`.
fn emit_a64_relocate_os_fd_ge3(
    asm: &mut Arm64Asm,
    fail_patches: &mut Vec<(usize, bool)>,
) -> Result<(), AotError> {
    asm.cmp_imm(X0, 3);
    let ok_p = asm.b_cond_placeholder(CC_HS);
    if asm.is_macos {
        asm.stp_pre(X19, X20, SP, -16);
        asm.mov_x(X19, X0); // save old_fd
        asm.movz(X9, 3, 0);
        asm.darwin_fcntl_variadic(X19, DARWIN_F_DUPFD_CLOEXEC, X9);
        asm.mov_x(X20, X0);
        asm.cmp_imm(X20, 0);
        let dup_ok = asm.b_cond_placeholder(CC_GE);
        asm.darwin_call_errno_neg();
        asm.mov_x(X20, X0);
        let dup_done = asm.pos();
        asm.patch_b_cond(dup_ok, dup_done)?;
        asm.mov_x(X0, X19);
        asm.darwin_call(DarwinSym::Close);
        asm.mov_x(X0, X20);
        asm.ldp_post(X19, X20, SP, 16);
    } else {
        asm.mov_x(X10, X0); // save old_fd
        asm.movz(X1, 1030, 0); // F_DUPFD_CLOEXEC
        asm.movz(X2, 3, 0);
        asm.movz(X8, SYS_FCNTL as u16, 0);
        asm.svc0();
        asm.mov_x(X11, X0); // save new_fd
        asm.mov_x(X0, X10);
        asm.movz(X8, SYS_CLOSE as u16, 0);
        asm.svc0();
        asm.mov_x(X0, X11);
    }
    asm.cmp_imm(X0, 0);
    let fail_p = asm.b_cond_placeholder(CC_LT);
    fail_patches.push((fail_p, true));

    let ok_pos = asm.pos();
    asm.patch_b_cond(ok_p, ok_pos)
}

/// Resolves guest `dirfd` in `X0` against the VFD table for relative paths (`byte [X1] != '/'`),
/// leaving host `os_dirfd` in `X0` and preserving `X1`, `X19..=X26`, `X28`.
fn emit_a64_resolve_relative_dirfd(
    asm: &mut Arm64Asm,
    has_vfd_table: bool,
    ebadf_patches: &mut Vec<(usize, bool)>,
    enotdir_patches: &mut Vec<(usize, bool)>,
) -> Result<(), AotError> {
    asm.ldrb_uoff(X9, X1, 0);
    asm.cmp_w_imm(X9, u16::from(b'/'));
    let abs_p = asm.b_cond_placeholder(CC_EQ);
    asm.cmn_imm(X0, 100); // AT_FDCWD (-100)
    let fdcwd_p = asm.b_cond_placeholder(CC_EQ);
    asm.cmp_imm(X0, 0);
    let neg_p = asm.b_cond_placeholder(CC_LT);
    ebadf_patches.push((neg_p, true));
    asm.cmp_imm(X0, 2);
    let std_p = asm.b_cond_placeholder(CC_LS);
    enotdir_patches.push((std_p, true));

    if !has_vfd_table {
        let p = asm.b_placeholder();
        ebadf_patches.push((p, false));
    } else {
        asm.cmp_imm(X0, A64_VFD_MAX_FDS as u16);
        let hi_p = asm.b_cond_placeholder(CC_HS);
        ebadf_patches.push((hi_p, true));

        asm.ldr_x_uoff(X10, X28_META, A64_VFD_BASE_OFF);
        asm.add_x_lsl(X10, X10, X0, 3);
        asm.add_imm(X11, X10, 4);
        asm.ldar_w(X9, X11);
        asm.cmp_w_imm(X9, 0);
        let closed_p = asm.b_cond_placeholder(CC_LE);
        ebadf_patches.push((closed_p, true));
        asm.and_w_low_bits(X11, X9, 4);
        asm.cmp_w_imm(X11, A64_VFD_KIND_FILE as u16);
        let kind_p = asm.b_cond_placeholder(CC_NE);
        enotdir_patches.push((kind_p, true));
        asm.ldrsw_uoff(X0, X10, 0);
    }

    if asm.is_macos {
        let ok_skip_p = asm.b_placeholder();
        let fdcwd_pos = asm.pos();
        asm.patch_b_cond(abs_p, fdcwd_pos)?;
        asm.patch_b_cond(fdcwd_p, fdcwd_pos)?;
        asm.mov_imm64(X0, DARWIN_AT_FDCWD_U64);
        let ok_pos = asm.pos();
        asm.patch_b(ok_skip_p, ok_pos)
    } else {
        let ok_pos = asm.pos();
        asm.patch_b_cond(abs_p, ok_pos)?;
        asm.patch_b_cond(fdcwd_p, ok_pos)
    }
}

/// Resolves guest socket `vfd` in `X22` through the VFD table.
/// Leaves `os_fd` in `X0`, `tag_flags` in `X9` (`w9`), and entry pointer in `X10`.
fn emit_a64_resolve_socket_vfd(
    asm: &mut Arm64Asm,
    has_vfd_table: bool,
    ebadf_patches: &mut Vec<(usize, bool)>,
    enotsock_patches: &mut Vec<(usize, bool)>,
) {
    asm.cmp_imm(X22, 0);
    let p1 = asm.b_cond_placeholder(CC_LT);
    ebadf_patches.push((p1, true));
    asm.cmp_imm(X22, 2);
    let p2 = asm.b_cond_placeholder(CC_LS);
    enotsock_patches.push((p2, true));

    if !has_vfd_table {
        let p3 = asm.b_placeholder();
        ebadf_patches.push((p3, false));
    } else {
        asm.cmp_imm(X22, A64_VFD_MAX_FDS as u16);
        let p4 = asm.b_cond_placeholder(CC_HS);
        ebadf_patches.push((p4, true));
        asm.ldr_x_uoff(X10, X28_META, A64_VFD_BASE_OFF);
        asm.add_x_lsl(X10, X10, X22, 3);
        asm.add_imm(X11, X10, 4);
        asm.ldar_w(X9, X11);
        asm.cmp_w_imm(X9, 0);
        let p5 = asm.b_cond_placeholder(CC_LE);
        ebadf_patches.push((p5, true));
        asm.and_w_low_bits(X11, X9, 4);
        asm.cmp_w_imm(X11, A64_VFD_KIND_SOCKET as u16);
        let p6 = asm.b_cond_placeholder(CC_NE);
        enotsock_patches.push((p6, true));
        asm.ldrsw_uoff(X0, X10, 0);
    }
}

/// Resolves guest epoll `epfd` in `X22` through the VFD table. Leaves `os_epfd` in `X0`.
fn emit_a64_resolve_epoll_vfd(
    asm: &mut Arm64Asm,
    has_vfd_table: bool,
    ebadf_patches: &mut Vec<(usize, bool)>,
    einval_patches: &mut Vec<(usize, bool)>,
) {
    asm.cmp_imm(X22, 0);
    let p1 = asm.b_cond_placeholder(CC_LT);
    ebadf_patches.push((p1, true));
    asm.cmp_imm(X22, 2);
    let p2 = asm.b_cond_placeholder(CC_LS);
    einval_patches.push((p2, true));

    if !has_vfd_table {
        let p3 = asm.b_placeholder();
        ebadf_patches.push((p3, false));
    } else {
        asm.cmp_imm(X22, A64_VFD_MAX_FDS as u16);
        let p4 = asm.b_cond_placeholder(CC_HS);
        ebadf_patches.push((p4, true));
        asm.ldr_x_uoff(X10, X28_META, A64_VFD_BASE_OFF);
        asm.add_x_lsl(X10, X10, X22, 3);
        asm.add_imm(X11, X10, 4);
        asm.ldar_w(X9, X11);
        asm.cmp_w_imm(X9, 0);
        let p5 = asm.b_cond_placeholder(CC_LE);
        ebadf_patches.push((p5, true));
        asm.and_w_low_bits(X11, X9, 4);
        asm.cmp_w_imm(X11, A64_VFD_KIND_EPOLL as u16);
        let p6 = asm.b_cond_placeholder(CC_NE);
        einval_patches.push((p6, true));
        asm.ldrsw_uoff(X0, X10, 0);
    }
}

/// Validates `sockaddr` byte length (`X2`) and `sa_family` (`u16 [X1]`) against socket `tag_reg`
/// (`A64_VFD_SOCK_IPV6` = bit 6). Clobbers `X11`.
fn emit_a64_validate_sockaddr_x1_x2(
    asm: &mut Arm64Asm,
    tag_reg: u8,
    einval_patches: &mut Vec<(usize, bool)>,
) -> Result<(), AotError> {
    asm.tst_bit(tag_reg, 6); // A64_VFD_SOCK_IPV6 = 0x40
    let v6_p = asm.b_cond_placeholder(CC_NE);
    // IPv4: len == 16 && sa_family == 2 (AF_INET)
    asm.cmp_imm(X2, 16);
    einval_patches.push((asm.b_cond_placeholder(CC_NE), true));
    asm.ldrh_uoff(X11, X1, 0);
    asm.cmp_w_imm(X11, 2);
    einval_patches.push((asm.b_cond_placeholder(CC_NE), true));
    let ok_p = asm.b_placeholder();

    let v6_pos = asm.pos();
    asm.patch_b_cond(v6_p, v6_pos)?;
    // IPv6: len == 28 && sa_family == 10 (AF_INET6)
    asm.cmp_imm(X2, 28);
    einval_patches.push((asm.b_cond_placeholder(CC_NE), true));
    asm.ldrh_uoff(X11, X1, 0);
    asm.cmp_w_imm(X11, 10);
    einval_patches.push((asm.b_cond_placeholder(CC_NE), true));

    let ok_pos = asm.pos();
    asm.patch_b(ok_p, ok_pos)
}

/// Copies a validated 16-byte (IPv4) or 28-byte (IPv6) Rul `sockaddr` from `src_reg` (`len_reg`)
/// into `[X28_META + scratch_off..]` and rewrites bytes `[0..2]` to Darwin `(u8 sa_len, u8 sa_family)`.
/// Clobbers `X9, X10, X11, X12`.
fn emit_a64_darwin_copy_sockaddr_to_scratch(
    asm: &mut Arm64Asm,
    src_reg: u8,
    len_reg: u8,
    scratch_off: u32,
) -> Result<(), AotError> {
    asm.addr_uoff(X10, X28_META, scratch_off);
    asm.movz(X11, 0, 0);
    let cp_loop = asm.pos();
    asm.cmp_x(X11, len_reg);
    let cp_done = asm.b_cond_placeholder(CC_HS);
    asm.ldrb_reg(X9, src_reg, X11);
    asm.strb_reg(X9, X10, X11);
    asm.add_imm(X11, X11, 1);
    asm.b_to(cp_loop)?;
    let cp_done_pos = asm.pos();
    asm.patch_b_cond(cp_done, cp_done_pos)?;
    // Rewrite [0] = sa_len (16 or 28), [1] = sa_family (2 or 30).
    asm.ldrh_uoff(X9, src_reg, 0);
    asm.movz(X12, DARWIN_AF_INET6, 0);
    asm.cmp_w_imm(X9, 10);
    asm.csel_w(X9, X12, X9, CC_EQ);
    asm.strb_uoff(len_reg, X10, 0);
    asm.strb_uoff(X9, X10, 1);
    Ok(())
}

/// Rewrites bytes `[0..2]` of a Darwin `sockaddr` at `[addr_reg]` from `(u8 sa_len, u8 sa_family)`
/// into Rul's portable `u16le sa_family` (`30 -> 10`, else keep `sa_family`). Clobbers `X9, X10`.
fn emit_a64_darwin_sockaddr_to_portable(asm: &mut Arm64Asm, addr_reg: u8) {
    asm.ldrb_uoff(X9, addr_reg, 1); // sa_family
    asm.movz(X10, 10, 0); // SYS_AF_INET6
    asm.cmp_w_imm(X9, DARWIN_AF_INET6);
    asm.csel_w(X9, X10, X9, CC_EQ);
    asm.strh_uoff(X9, addr_reg, 0);
}

/// Atomically sets `A64_VFD_SOCK_TCP_ACTIVE_BIT` (bit 8) — and, when `mark_listening` is true,
/// also `A64_VFD_SOCK_LISTENING_BIT` (bit 10) — in `vfd_table[vfd_reg].tag_flags` when
/// `tag_flags > 0`, marking a TCP socket as no longer in `TCP_CLOSE`. Clobbers `X9, X10, X11`.
fn emit_a64_darwin_mark_tcp_active(
    asm: &mut Arm64Asm,
    vfd_reg: u8,
    mark_listening: bool,
) -> Result<(), AotError> {
    asm.ldr_x_uoff(X10, X28_META, A64_VFD_BASE_OFF);
    asm.add_x_lsl(X10, X10, vfd_reg, 3);
    asm.add_imm(X10, X10, 4); // &tag_flags
    let retry = asm.pos();
    asm.ldaxr_w(X9, X10);
    asm.cmp_w_imm(X9, 0);
    let skip_p = asm.b_cond_placeholder(CC_LE);
    asm.orr_x_imm_bit(X9, X9, A64_VFD_SOCK_TCP_ACTIVE_BIT);
    if mark_listening {
        asm.orr_x_imm_bit(X9, X9, A64_VFD_SOCK_LISTENING_BIT);
    }
    asm.stlxr_w(X11, X9, X10);
    let retry_p = asm.cbnz_w_placeholder(X11);
    asm.patch_b_cond(retry_p, retry)?;
    let done_p = asm.b_placeholder();
    let skip_pos = asm.pos();
    asm.patch_b_cond(skip_p, skip_pos)?;
    asm.clrex();
    let done_pos = asm.pos();
    asm.patch_b(done_p, done_pos)
}

/// Darwin/XNU parity guard for `SysConnect` on TCP sockets: matches `Tier 0`'s
/// `has_non_listening_tcp_bound_at` by returning `-111` (`-ECONNREFUSED`) immediately when an
/// in-process non-listening bound TCP socket holds the target IP+port (and no sibling
/// `SO_REUSEPORT` listener is listening at that address), avoiding XNU's 75s SYN `ETIMEDOUT`.
///
/// Preconditions:
/// - `X21` = `addr_len`, `X22` = `self_vfd`, `X23` = `self_os_fd`, `X24` = `self_tag_flags`.
/// - Target Darwin `sockaddr` is staged at `[X28_META + A64_NET_SCRATCH_OFF + 16 .. + 44]`.
/// - `X19`, `X20`, `X25`, `X26` are callee-saved and free to clobber (already saved in `X28_META`).
#[expect(
    clippy::too_many_lines,
    reason = "two-pass AArch64 Darwin VFD pre-scan + _getsockname IPv4/IPv6 bound-socket check"
)]
fn emit_a64_darwin_check_non_listening_tcp_bound(
    asm: &mut Arm64Asm,
    done_patches: &mut Vec<(usize, bool)>,
) -> Result<(), AotError> {
    let mut skip_to_connect: Vec<usize> = Vec::new();

    // Only applies to TCP sockets (`(self_tag_flags & 0x80) == 0`, i.e., !DGRAM).
    asm.tst_bit(X24, 7);
    skip_to_connect.push(asm.b_cond_placeholder(CC_NE));

    // Only applies when target port (`sin_port` / `sin6_port` at `+16 + 2`) is non-zero.
    asm.ldrh_uoff(X9, X28_META, A64_NET_SCRATCH_OFF + 18);
    skip_to_connect.push(asm.cbz_placeholder(X9));

    asm.ldr_x_uoff(X19, X28_META, A64_VFD_BASE_OFF);

    // ---- Pass 1: Zero-syscall L1 pre-scan over vfd = 3..1024 (vfd != self_vfd) ----
    // Check if any live same-family sibling TCP socket has `TCP_ACTIVE == 0`.
    // If none exist, skip directly to `DarwinSym::Connect` with zero extra syscalls.
    asm.movz(X20, 3, 0);
    let mut pass1_found_patches: Vec<usize> = Vec::new();
    let pass1_loop = asm.pos();
    asm.cmp_imm(X20, A64_VFD_MAX_FDS as u16);
    skip_to_connect.push(asm.b_cond_placeholder(CC_HS));

    asm.cmp_x(X20, X22);
    let p1_next_self = asm.b_cond_placeholder(CC_EQ);

    asm.add_x_lsl(X10, X19, X20, 3);
    asm.add_imm(X11, X10, 4);
    asm.ldar_w(X9, X11);
    asm.cmp_w_imm(X9, 0);
    let p1_next_dead = asm.b_cond_placeholder(CC_LE);

    asm.and_w_low_bits(X11, X9, 4);
    asm.cmp_w_imm(X11, A64_VFD_KIND_SOCKET as u16);
    let p1_next_kind = asm.b_cond_placeholder(CC_NE);

    asm.tst_bit(X9, 7); // !DGRAM
    let p1_next_dgram = asm.b_cond_placeholder(CC_NE);

    asm.eor_x(X11, X9, X24);
    asm.tst_bit(X11, 6); // same IPv6 bit
    let p1_next_fam = asm.b_cond_placeholder(CC_NE);

    asm.tst_bit(X9, A64_VFD_SOCK_TCP_ACTIVE_BIT);
    pass1_found_patches.push(asm.b_cond_placeholder(CC_EQ));

    let p1_next_pos = asm.pos();
    for p in [
        p1_next_self,
        p1_next_dead,
        p1_next_kind,
        p1_next_dgram,
        p1_next_fam,
    ] {
        asm.patch_b_cond(p, p1_next_pos)?;
    }
    asm.add_imm(X20, X20, 1);
    asm.b_to(pass1_loop)?;

    // ---- Pass 2: Full scan over vfd = 3..1024 with `_getsockname` ----
    let pass2_start = asm.pos();
    for p in pass1_found_patches {
        asm.patch_b_cond(p, pass2_start)?;
    }

    asm.movz(X25, 0, 0); // saw_non_listening = 0
    asm.movz(X20, 3, 0); // vfd = 3
    let mut pass2_done_patches: Vec<(usize, bool)> = Vec::new();

    let pass2_loop = asm.pos();
    asm.cmp_imm(X20, A64_VFD_MAX_FDS as u16);
    pass2_done_patches.push((asm.b_cond_placeholder(CC_HS), true));

    asm.cmp_x(X20, X22);
    let p2_next_self = asm.b_cond_placeholder(CC_EQ);

    // Load `other_tag` into callee-saved `X26` so it survives `DarwinSym::Getsockname`.
    asm.add_x_lsl(X10, X19, X20, 3);
    asm.add_imm(X11, X10, 4);
    asm.ldar_w(X26, X11);
    asm.cmp_w_imm(X26, 0);
    let p2_next_dead = asm.b_cond_placeholder(CC_LE);

    asm.and_w_low_bits(X11, X26, 4);
    asm.cmp_w_imm(X11, A64_VFD_KIND_SOCKET as u16);
    let p2_next_kind = asm.b_cond_placeholder(CC_NE);

    asm.tst_bit(X26, 7); // !DGRAM
    let p2_next_dgram = asm.b_cond_placeholder(CC_NE);

    asm.eor_x(X11, X26, X24);
    asm.tst_bit(X11, 6); // same IPv6 bit
    let p2_next_fam = asm.b_cond_placeholder(CC_NE);

    // Skip connected/accepted sockets (`TCP_ACTIVE == 1 && LISTENING == 0`) since they can
    // neither mark `saw_non_listening = 1` nor override it as an active sibling listener.
    asm.tst_bit(X26, A64_VFD_SOCK_LISTENING_BIT);
    let p2_check_gsn = asm.b_cond_placeholder(CC_NE);
    asm.tst_bit(X26, A64_VFD_SOCK_TCP_ACTIVE_BIT);
    let p2_next_active = asm.b_cond_placeholder(CC_NE);
    let p2_check_gsn_pos = asm.pos();
    asm.patch_b_cond(p2_check_gsn, p2_check_gsn_pos)?;

    // Load `other_os_fd` into `X0`.
    asm.ldrsw_uoff(X0, X10, 0);

    // Zero `[X28_META + A64_SYS_STRUCT_OFF + 16 .. + 48)` (covers 28-byte Darwin `sockaddr_in6`)
    // and store `socklen_t = 28` at `[X28_META + A64_SYS_STRUCT_OFF + 0]`.
    asm.str_x_uoff(XZR, X28_META, A64_SYS_STRUCT_OFF + 16);
    asm.str_x_uoff(XZR, X28_META, A64_SYS_STRUCT_OFF + 24);
    asm.str_x_uoff(XZR, X28_META, A64_SYS_STRUCT_OFF + 32);
    asm.str_x_uoff(XZR, X28_META, A64_SYS_STRUCT_OFF + 40);
    asm.movz(X9, 28, 0);
    asm.str_w_uoff(X9, X28_META, A64_SYS_STRUCT_OFF);

    asm.addr_uoff(X1, X28_META, A64_SYS_STRUCT_OFF + 16);
    asm.addr_uoff(X2, X28_META, A64_SYS_STRUCT_OFF);
    asm.darwin_call(DarwinSym::Getsockname);
    asm.sxtw(X0, X0);
    asm.cmp_imm(X0, 0);
    let p2_next_gsn_err = asm.b_cond_placeholder(CC_NE);

    // Verify `sa_family` and port match target sockaddr in `A64_NET_SCRATCH_OFF + 16`.
    asm.ldrb_uoff(X9, X28_META, A64_SYS_STRUCT_OFF + 17);
    asm.ldrb_uoff(X10, X28_META, A64_NET_SCRATCH_OFF + 17);
    asm.cmp_w(X9, X10);
    let p2_next_sa_fam = asm.b_cond_placeholder(CC_NE);

    asm.ldrh_uoff(X9, X28_META, A64_SYS_STRUCT_OFF + 18);
    asm.ldrh_uoff(X10, X28_META, A64_NET_SCRATCH_OFF + 18);
    asm.cmp_w(X9, X10);
    let p2_next_port = asm.b_cond_placeholder(CC_NE);

    // Check IP match (`local.ip == 0/::` OR `local.ip == target.ip`).
    let mut ip_matched_patches: Vec<(usize, bool)> = Vec::new();
    let mut ip_mismatch_patches: Vec<usize> = Vec::new();
    asm.tst_bit(X24, 6); // IPv6?
    let v6_branch = asm.b_cond_placeholder(CC_NE);

    // IPv4: `u32` at `+16 + 4` (`+20`).
    asm.ldr_w_uoff(X9, X28_META, A64_SYS_STRUCT_OFF + 20);
    ip_matched_patches.push((asm.cbz_w_placeholder(X9), true));
    asm.ldr_w_uoff(X10, X28_META, A64_NET_SCRATCH_OFF + 20);
    asm.cmp_w(X9, X10);
    ip_mismatch_patches.push(asm.b_cond_placeholder(CC_NE));
    ip_matched_patches.push((asm.b_placeholder(), false));

    // IPv6: `u64` lo/hi at `+16 + 8` (`+24`) and `+16 + 16` (`+32`).
    let v6_pos = asm.pos();
    asm.patch_b_cond(v6_branch, v6_pos)?;
    asm.ldr_x_uoff(X9, X28_META, A64_SYS_STRUCT_OFF + 24);
    asm.ldr_x_uoff(X10, X28_META, A64_SYS_STRUCT_OFF + 32);
    asm.orr_x(X11, X9, X10);
    ip_matched_patches.push((asm.cbz_placeholder(X11), true));
    asm.ldr_x_uoff(X11, X28_META, A64_NET_SCRATCH_OFF + 24);
    asm.cmp_x(X9, X11);
    ip_mismatch_patches.push(asm.b_cond_placeholder(CC_NE));
    asm.ldr_x_uoff(X12, X28_META, A64_NET_SCRATCH_OFF + 32);
    asm.cmp_x(X10, X12);
    ip_mismatch_patches.push(asm.b_cond_placeholder(CC_NE));

    let matched_pos = asm.pos();
    a64_patch_branch_list(asm, &ip_matched_patches, matched_pos)?;

    // If a sibling `SO_REUSEPORT` socket IS listening on this address, clear and proceed to connect.
    asm.tst_bit(X26, A64_VFD_SOCK_LISTENING_BIT);
    let not_listening = asm.b_cond_placeholder(CC_EQ);
    asm.movz(X25, 0, 0);
    pass2_done_patches.push((asm.b_placeholder(), false));

    let not_listening_pos = asm.pos();
    asm.patch_b_cond(not_listening, not_listening_pos)?;
    asm.tst_bit(X26, A64_VFD_SOCK_TCP_ACTIVE_BIT);
    let already_active = asm.b_cond_placeholder(CC_NE);
    asm.movz(X25, 1, 0);

    let p2_next_pos = asm.pos();
    for p in [
        p2_next_self,
        p2_next_dead,
        p2_next_kind,
        p2_next_dgram,
        p2_next_fam,
        p2_next_active,
        p2_next_gsn_err,
        p2_next_sa_fam,
        p2_next_port,
        already_active,
    ] {
        asm.patch_b_cond(p, p2_next_pos)?;
    }
    for p in ip_mismatch_patches {
        asm.patch_b_cond(p, p2_next_pos)?;
    }
    asm.add_imm(X20, X20, 1);
    asm.b_to(pass2_loop)?;

    let pass2_done_pos = asm.pos();
    a64_patch_branch_list(asm, &pass2_done_patches, pass2_done_pos)?;
    skip_to_connect.push(asm.cbz_placeholder(X25));
    asm.mov_imm64(X0, (-111_i64).cast_unsigned()); // -ECONNREFUSED
    done_patches.push((asm.b_placeholder(), false));

    let connect_pos = asm.pos();
    for p in skip_to_connect {
        asm.patch_b_cond(p, connect_pos)?;
    }
    Ok(())
}

/// Emits `SysArgc` into `X0`: returns `max(0, argc - 1)` from saved initial `_start` `sp`.
fn emit_a64_sys_argc(asm: &mut Arm64Asm) {
    asm.ldr_x_uoff(X9, X28_META, SC_INIT_RSP_OFF as u32);
    asm.ldr_x_uoff(X0, X9, 0);
    asm.sub_imm(X0, X0, 1);
    asm.cmp_imm(X0, 0);
    asm.csel_x(X0, XZR, X0, CC_LT);
}

/// Emits `SysArgv(arg_idx, dst_slot, dst_off, max_len)` leaving result in `X0`.
fn emit_a64_sys_argv(
    asm: &mut Arm64Asm,
    dst_slot: usize,
    arg_idx_home: ScHome,
    dst_off_home: ScHome,
    max_len_home: ScHome,
    spill_base: u32,
) -> Result<(), AotError> {
    a64_load_home_gpr(asm, X16, arg_idx_home, spill_base);
    asm.str_x_uoff(X16, X28_META, A64_SYS_ARG0_OFF);
    a64_load_home_gpr(asm, X16, dst_off_home, spill_base);
    asm.str_x_uoff(X16, X28_META, A64_SYS_ARG1_OFF);
    a64_load_home_gpr(asm, X16, max_len_home, spill_base);
    asm.str_x_uoff(X16, X28_META, A64_SYS_ARG2_OFF);

    emit_a64_save_callee_to_x28(asm);

    asm.ldr_x_uoff(X20, X28_META, A64_SYS_ARG1_OFF); // dst_off
    asm.ldr_x_uoff(X21, X28_META, A64_SYS_ARG2_OFF); // max_len
    emit_a64_check_region_slice_x20_x21(asm, Some(dst_slot)); // X19 = base

    let mut einval_patches: Vec<(usize, bool)> = Vec::new();
    let mut erange_patches: Vec<(usize, bool)> = Vec::new();
    let mut done_patches: Vec<(usize, bool)> = Vec::new();

    // X22 = init_sp; X9 = user_argc = max(0, argc - 1)
    asm.ldr_x_uoff(X22, X28_META, SC_INIT_RSP_OFF as u32);
    asm.ldr_x_uoff(X9, X22, 0);
    asm.sub_imm(X9, X9, 1);
    asm.cmp_imm(X9, 0);
    asm.csel_x(X9, XZR, X9, CC_LT);

    // Validate 0 <= arg_idx < user_argc
    asm.ldr_x_uoff(X10, X28_META, A64_SYS_ARG0_OFF);
    asm.cmp_imm(X10, 0);
    einval_patches.push((asm.b_cond_placeholder(CC_LT), true));
    asm.cmp_x(X10, X9);
    einval_patches.push((asm.b_cond_placeholder(CC_HS), true));

    // X11 = argv[arg_idx + 1] = [init_sp + (arg_idx + 2) * 8]
    asm.add_imm(X10, X10, 2);
    asm.ldr_x_reg_lsl3(X11, X22, X10);

    // X12 = strlen(X11)
    asm.movz(X12, 0, 0);
    let sloop = asm.pos();
    asm.ldrb_reg(X9, X11, X12);
    let sdone_p = asm.cbz_w_placeholder(X9);
    asm.add_imm(X12, X12, 1);
    asm.b_to(sloop)?;

    let sdone_pos = asm.pos();
    asm.patch_b_cond(sdone_p, sdone_pos)?;

    // if arg_len > max_len -> -ERANGE (-34)
    asm.cmp_x(X12, X21);
    erange_patches.push((asm.b_cond_placeholder(CC_HI), true));

    // Copy X12 bytes from X11 to X19 + X20
    asm.add_x(X13, X19, X20);
    asm.movz(X14, 0, 0);
    let cloop = asm.pos();
    asm.cmp_x(X14, X12);
    let cdone_p = asm.b_cond_placeholder(CC_HS);
    asm.ldrb_reg(X9, X11, X14);
    asm.strb_reg(X9, X13, X14);
    asm.add_imm(X14, X14, 1);
    asm.b_to(cloop)?;

    let cdone_pos = asm.pos();
    asm.patch_b_cond(cdone_p, cdone_pos)?;
    asm.mov_x(X0, X12);
    done_patches.push((asm.b_placeholder(), false));

    emit_a64_error_stubs(
        asm,
        &[(&einval_patches, -22), (&erange_patches, -34)],
        &mut done_patches,
    )?;

    let done_pos = asm.pos();
    a64_patch_branch_list(asm, &done_patches, done_pos)?;
    emit_a64_restore_callee_from_x28(asm);
    Ok(())
}

/// Emits `SysOpenAt(dirfd, path_slot, path_off, path_len, flags, mode)` with `AArch64`
/// `O_DIRECTORY` (`0x10000 -> 0x4000`) flag translation and VFD table allocation.
#[expect(
    clippy::too_many_arguments,
    reason = "complete self-contained AArch64 SysOpenAt emitter"
)]
fn emit_a64_sys_openat(
    asm: &mut Arm64Asm,
    cap: u64,
    path_slot: usize,
    dirfd_home: ScHome,
    path_off_home: ScHome,
    path_len_home: ScHome,
    flags_home: ScHome,
    mode_home: ScHome,
    spill_base: u32,
) -> Result<(), AotError> {
    a64_load_home_gpr(asm, X16, dirfd_home, spill_base);
    asm.str_x_uoff(X16, X28_META, A64_SYS_ARG0_OFF);
    a64_load_home_gpr(asm, X16, path_off_home, spill_base);
    asm.str_x_uoff(X16, X28_META, A64_SYS_ARG1_OFF);
    a64_load_home_gpr(asm, X16, path_len_home, spill_base);
    asm.str_x_uoff(X16, X28_META, A64_SYS_ARG2_OFF);
    a64_load_home_gpr(asm, X16, flags_home, spill_base);
    asm.str_x_uoff(X16, X28_META, A64_SYS_ARG3_OFF);
    a64_load_home_gpr(asm, X16, mode_home, spill_base);
    asm.str_x_uoff(X16, X28_META, A64_SYS_ARG4_OFF);

    emit_a64_save_callee_to_x28(asm);

    asm.ldr_x_uoff(X20, X28_META, A64_SYS_ARG1_OFF);
    asm.ldr_x_uoff(X21, X28_META, A64_SYS_ARG2_OFF);
    emit_a64_check_region_slice_x20_x21(asm, Some(path_slot)); // X19 = base

    let mut einval_patches: Vec<(usize, bool)> = Vec::new();
    let mut eperm_patches: Vec<(usize, bool)> = Vec::new();
    let mut enoent_patches: Vec<(usize, bool)> = Vec::new();
    let mut enametoolong_patches: Vec<(usize, bool)> = Vec::new();
    let mut enotdir_patches: Vec<(usize, bool)> = Vec::new();
    let mut ebadf_patches: Vec<(usize, bool)> = Vec::new();
    let mut emfile_patches: Vec<(usize, bool)> = Vec::new();

    // Load canonical flags -> X22; check disallowed bits and (flags & 3) != 3.
    asm.ldr_x_uoff(X22, X28_META, A64_SYS_ARG3_OFF);
    asm.mov_imm64(X9, (!ALLOWED_OPEN_FLAGS).cast_unsigned());
    asm.tst_x(X22, X9);
    einval_patches.push((asm.b_cond_placeholder(CC_NE), true));

    asm.and_low_bits(X9, X22, 2); // acc = flags & 3
    asm.cmp_imm(X9, 3);
    einval_patches.push((asm.b_cond_placeholder(CC_EQ), true));

    if (cap & CAP_FS_READ) == 0 {
        // Reject O_RDONLY (0) and O_RDWR (2): (acc & 1) == 0 -> -EPERM.
        asm.tst_bit(X9, 0);
        eperm_patches.push((asm.b_cond_placeholder(CC_EQ), true));
    }
    if (cap & CAP_FS_WRITE) == 0 {
        // Reject O_WRONLY (1), O_RDWR (2), O_CREAT, O_TRUNC, O_APPEND -> -EPERM.
        eperm_patches.push((asm.cbnz_placeholder(X9), true));
        let write_bits = (SYS_O_CREAT | SYS_O_TRUNC | SYS_O_APPEND).cast_unsigned();
        asm.mov_imm64(X10, write_bits);
        asm.tst_x(X22, X10);
        eperm_patches.push((asm.b_cond_placeholder(CC_NE), true));
    }

    emit_a64_copy_validate_path(
        asm,
        &mut enoent_patches,
        &mut enametoolong_patches,
        &mut einval_patches,
    )?;

    // Resolve guest dirfd BEFORE claiming a VFD slot. Save resolved os_dirfd in X23.
    asm.ldr_x_uoff(X0, X28_META, A64_SYS_ARG0_OFF);
    asm.addr_uoff(X1, X28_META, A64_PATH_SCRATCH_OFF);
    emit_a64_resolve_relative_dirfd(asm, true, &mut ebadf_patches, &mut enotdir_patches)?;
    asm.mov_x(X23, X0); // os_dirfd

    // Claim lowest free VFD slot in X24.
    emit_a64_vfd_alloc_slot_x24(asm, &mut emfile_patches)?;

    // Translate canonical Rul open flags -> target OS open flags in X25.
    if asm.is_macos {
        // Darwin O_RDONLY(0)/O_WRONLY(1)/O_RDWR(2) match Rul; translate flag bits + always OR O_CLOEXEC.
        asm.and_low_bits(X25, X22, 2);
        asm.mov_imm64(X9, DARWIN_O_CLOEXEC);
        asm.orr_x(X25, X25, X9);
        for (rul_bit, darwin_val) in [
            (6u8, DARWIN_O_CREAT),
            (7u8, DARWIN_O_EXCL),
            (9u8, DARWIN_O_TRUNC),
            (10u8, DARWIN_O_APPEND),
            (11u8, DARWIN_O_NONBLOCK),
            (16u8, DARWIN_O_DIRECTORY),
        ] {
            asm.tst_bit(X22, rul_bit);
            let skip = asm.b_cond_placeholder(CC_EQ);
            asm.mov_imm64(X9, darwin_val);
            asm.orr_x(X25, X25, X9);
            let after = asm.pos();
            asm.patch_b_cond(skip, after)?;
        }
    } else {
        // Linux AArch64: `SYS_O_DIRECTORY (0x10000)` -> `AARCH64_O_DIRECTORY (0x4000)` + always OR `SYS_O_CLOEXEC`.
        asm.mov_x(X25, X22);
        asm.tst_bit(X22, 16); // SYS_O_DIRECTORY = 1 << 16
        let no_dir_p = asm.b_cond_placeholder(CC_EQ);
        asm.mov_imm64(X9, SYS_O_DIRECTORY.cast_unsigned());
        asm.bic_x(X25, X25, X9);
        asm.mov_imm64(X9, AARCH64_O_DIRECTORY);
        asm.orr_x(X25, X25, X9);
        let no_dir_pos = asm.pos();
        asm.patch_b_cond(no_dir_p, no_dir_pos)?;
        asm.mov_imm64(X9, SYS_O_CLOEXEC.cast_unsigned());
        asm.orr_x(X25, X25, X9);
    }

    // mode & 0o7777 in X26
    asm.ldr_x_uoff(X26, X28_META, A64_SYS_ARG4_OFF);
    asm.and_low_bits(X26, X26, 12);

    let retry_pos = asm.pos();
    if asm.is_macos {
        asm.addr_uoff(X1, X28_META, A64_PATH_SCRATCH_OFF);
        asm.darwin_openat_variadic(X23, X1, X25, X26);
        asm.cmp_imm(X0, 0);
        let ok_p = asm.b_cond_placeholder(CC_GE);
        asm.darwin_call_errno_neg();
        asm.cmn_imm(X0, 4); // -EINTR
        asm.b_cond_to(CC_EQ, retry_pos)?;
        let ok_pos = asm.pos();
        asm.patch_b_cond(ok_p, ok_pos)?;
    } else {
        asm.mov_x(X0, X23);
        asm.addr_uoff(X1, X28_META, A64_PATH_SCRATCH_OFF);
        asm.mov_x(X2, X25);
        asm.mov_x(X3, X26);
        asm.movz(X8, SYS_OPENAT as u16, 0);
        asm.svc0();
        asm.cmn_imm(X0, 4); // -EINTR
        asm.b_cond_to(CC_EQ, retry_pos)?;
    }

    let mut release_fail_patches: Vec<(usize, bool)> = Vec::new();
    asm.cmp_imm(X0, 0);
    release_fail_patches.push((asm.b_cond_placeholder(CC_LT), true));

    emit_a64_relocate_os_fd_ge3(asm, &mut release_fail_patches)?;

    // Build tag_flags in X9: FILE | (CAN_READ if (acc & 1) == 0) | (CAN_WRITE if acc != 0).
    asm.movz(X9, A64_VFD_KIND_FILE as u16, 0);
    asm.and_low_bits(X10, X22, 2);
    asm.tst_bit(X10, 0);
    asm.b_cond_insns(CC_NE, 2);
    asm.orr_x_imm_bit(X9, X9, 4); // A64_VFD_CAN_READ = 0x10 = 1 << 4
    asm.cbz_insns(X10, 2);
    asm.orr_x_imm_bit(X9, X9, 5); // A64_VFD_CAN_WRITE = 0x20 = 1 << 5

    emit_a64_vfd_publish_x24(asm, X0, X9);
    asm.mov_x(X0, X24);
    let mut done_patches = vec![(asm.b_placeholder(), false)];

    let release_fail_pos = asm.pos();
    a64_patch_branch_list(asm, &release_fail_patches, release_fail_pos)?;
    emit_a64_vfd_release_x24(asm);
    done_patches.push((asm.b_placeholder(), false));

    emit_a64_error_stubs(
        asm,
        &[
            (&einval_patches, -22),
            (&eperm_patches, -1),
            (&enoent_patches, -2),
            (&enametoolong_patches, -36),
            (&enotdir_patches, -20),
            (&ebadf_patches, -9),
            (&emfile_patches, -24),
        ],
        &mut done_patches,
    )?;

    let done_pos = asm.pos();
    a64_patch_branch_list(asm, &done_patches, done_pos)?;
    emit_a64_restore_callee_from_x28(asm);
    Ok(())
}

/// Shared body for `SysRead(fd, dst_slot, dst_off, len)`.
/// Expects `SC_SYS_ARG0=fd`, `ARG1=dst_off`, `ARG2=len`, and (when `dst_slot_opt` is `None`) `ARG3=slot_off`.
fn emit_a64_sys_read_body(
    asm: &mut Arm64Asm,
    cap: u64,
    has_vfd_table: bool,
    has_epoll_create: bool,
    dst_slot_opt: Option<usize>,
    patches: &mut A64PatchLists,
) -> Result<(), AotError> {
    emit_a64_save_callee_to_x28(asm);

    asm.ldr_x_uoff(X20, X28_META, A64_SYS_ARG1_OFF); // dst_off
    asm.ldr_x_uoff(X21, X28_META, A64_SYS_ARG2_OFF); // len
    emit_a64_check_region_slice_x20_x21(asm, dst_slot_opt); // X19 = base

    let mut ebadf_patches: Vec<(usize, bool)> = Vec::new();
    let mut eperm_patches: Vec<(usize, bool)> = Vec::new();
    let mut einval_patches: Vec<(usize, bool)> = Vec::new();
    let mut done_patches: Vec<(usize, bool)> = Vec::new();
    let mut do_syscall_patch: Option<usize> = None;

    asm.ldr_x_uoff(X22, X28_META, A64_SYS_ARG0_OFF); // fd
    asm.cmp_imm(X22, 0);
    ebadf_patches.push((asm.b_cond_placeholder(CC_LT), true));
    asm.cmp_imm(X22, 1);
    ebadf_patches.push((asm.b_cond_placeholder(CC_EQ), true));
    asm.cmp_imm(X22, 2);
    ebadf_patches.push((asm.b_cond_placeholder(CC_EQ), true));

    let fd_ge3_p = asm.cbnz_placeholder(X22);
    if (cap & CAP_STDIO) == 0 {
        eperm_patches.push((asm.b_placeholder(), false));
    } else {
        asm.movz(X23, 0, 0); // os_fd = 0 (stdin)
        do_syscall_patch = Some(asm.b_placeholder());
    }

    let fd_ge3_pos = asm.pos();
    asm.patch_b_cond(fd_ge3_p, fd_ge3_pos)?;
    if (cap & (CAP_FS_READ | CAP_NET)) == 0 {
        eperm_patches.push((asm.b_placeholder(), false));
    } else if !has_vfd_table {
        ebadf_patches.push((asm.b_placeholder(), false));
    } else {
        asm.cmp_imm(X22, A64_VFD_MAX_FDS as u16);
        ebadf_patches.push((asm.b_cond_placeholder(CC_HS), true));

        asm.ldr_x_uoff(X10, X28_META, A64_VFD_BASE_OFF);
        asm.add_x_lsl(X10, X10, X22, 3);
        asm.add_imm(X11, X10, 4);
        asm.ldar_w(X9, X11);
        asm.cmp_w_imm(X9, 0);
        ebadf_patches.push((asm.b_cond_placeholder(CC_LE), true));

        asm.and_w_low_bits(X11, X9, 4);
        if (cap & CAP_FS_READ) == 0 {
            asm.cmp_w_imm(X11, A64_VFD_KIND_FILE as u16);
            eperm_patches.push((asm.b_cond_placeholder(CC_EQ), true));
        }
        if (cap & CAP_NET) == 0 {
            asm.cmp_w_imm(X11, A64_VFD_KIND_SOCKET as u16);
            eperm_patches.push((asm.b_cond_placeholder(CC_EQ), true));
            asm.cmp_w_imm(X11, A64_VFD_KIND_EVENTFD as u16);
            eperm_patches.push((asm.b_cond_placeholder(CC_EQ), true));
        }
        asm.cmp_w_imm(X11, A64_VFD_KIND_EPOLL as u16);
        let ep_p = asm.b_cond_placeholder(CC_EQ);
        if (cap & CAP_NET) == 0 {
            eperm_patches.push((ep_p, true));
        } else {
            einval_patches.push((ep_p, true));
        }

        asm.tst_bit(X9, 4); // A64_VFD_CAN_READ = 0x10
        ebadf_patches.push((asm.b_cond_placeholder(CC_EQ), true));
        asm.ldrsw_uoff(X23, X10, 0); // os_fd

        if asm.is_macos && (cap & CAP_NET) != 0 {
            asm.cmp_w_imm(X11, A64_VFD_KIND_EVENTFD as u16);
            let efd_r_p = asm.b_cond_placeholder(CC_EQ);
            let norm_r_p = asm.b_placeholder();

            let efd_r_pos = asm.pos();
            asm.patch_b_cond(efd_r_p, efd_r_pos)?;
            // Darwin EventfdSlot read: requires len >= 8.
            asm.cmp_imm(X21, 8);
            einval_patches.push((asm.b_cond_placeholder(CC_LO), true));
            asm.mov_x(X24, X9); // save tag_flags (nonblock bit)

            asm.ldr_x_uoff(X25, X28_META, A64_VFD_BASE_OFF);
            asm.movz(X9, A64_MACOS_VFD_AUX_REL as u16, 0);
            asm.add_x(X25, X25, X9);
            asm.add_x_lsl(X25, X25, X22, 4); // &EventfdSlot[vfd]
            asm.add_imm(X26, X25, 12); // &slot.lock

            let efd_r_loop = asm.pos();
            emit_a64_chan_lock(asm, X26)?;
            asm.ldr_x_uoff(X9, X25, 0); // counter
            let efd_empty_p = asm.cbz_placeholder(X9);
            asm.str_x_uoff(XZR, X25, 0); // counter = 0
            asm.str_x_uoff(X9, X28_META, SC_SCRATCH_IO_OFF as u32); // save counter across pipe drain

            // Drain self-pipe read_fd (`X23`) until EAGAIN/EOF, retrying -EINTR.
            let drain_loop = asm.pos();
            asm.mov_x(X0, X23);
            asm.addr_uoff(X1, X28_META, A64_NET_SCRATCH_OFF);
            asm.movz(X2, 64, 0);
            asm.darwin_call(DarwinSym::Read);
            asm.cmp_imm(X0, 0);
            asm.b_cond_to(CC_GT, drain_loop)?;
            let drain_eof_p = asm.b_cond_placeholder(CC_EQ);
            asm.darwin_call_errno_neg();
            asm.cmn_imm(X0, 4); // -EINTR
            asm.b_cond_to(CC_EQ, drain_loop)?;
            let drain_done = asm.pos();
            asm.patch_b_cond(drain_eof_p, drain_done)?;

            emit_a64_chan_unlock(asm, X26);
            asm.ldr_x_uoff(X9, X28_META, SC_SCRATCH_IO_OFF as u32);
            asm.add_x(X10, X19, X20);
            asm.str_x_uoff(X9, X10, 0);
            asm.movz(X0, 8, 0);
            done_patches.push((asm.b_placeholder(), false));

            let efd_empty_pos = asm.pos();
            asm.patch_b_cond(efd_empty_p, efd_empty_pos)?;
            asm.ldrsw_uoff(X9, X25, 8); // write_fd (< 0 if closed concurrently)
            emit_a64_chan_unlock(asm, X26);
            asm.cmp_imm(X9, 0);
            ebadf_patches.push((asm.b_cond_placeholder(CC_LT), true));
            asm.tst_bit(X24, A64_VFD_EVENTFD_NONBLOCK_BIT);
            let efd_block_p = asm.b_cond_placeholder(CC_EQ);
            asm.mov_imm64(X0, (-11_i64).cast_unsigned()); // -EAGAIN
            done_patches.push((asm.b_placeholder(), false));

            let efd_block_pos = asm.pos();
            asm.patch_b_cond(efd_block_p, efd_block_pos)?;
            asm.addr_uoff(X9, X28_META, A64_NET_SCRATCH_OFF);
            asm.str_w_uoff(X23, X9, 0); // pollfd.fd = read_fd
            asm.movz(X10, 1, 0); // POLLIN = 1, revents = 0
            asm.str_w_uoff(X10, X9, 4);
            let efd_poll_retry = asm.pos();
            asm.addr_uoff(X0, X28_META, A64_NET_SCRATCH_OFF);
            asm.movz(X1, 1, 0);
            asm.movn(X2, 0, 0); // timeout = -1
            asm.darwin_call(DarwinSym::Poll);
            asm.sxtw(X0, X0);
            asm.cmp_imm(X0, 0);
            let efd_poll_ok_p = asm.b_cond_placeholder(CC_GE);
            asm.darwin_call_errno_neg();
            asm.cmn_imm(X0, 4); // -EINTR
            asm.b_cond_to(CC_EQ, efd_poll_retry)?;
            done_patches.push((asm.b_placeholder(), false));

            let efd_poll_ok_pos = asm.pos();
            asm.patch_b_cond(efd_poll_ok_p, efd_poll_ok_pos)?;
            asm.ldrh_uoff(X9, X28_META, A64_NET_SCRATCH_OFF + 6); // pollfd.revents
            asm.movz(X10, 0x0028, 0); // POLLNVAL (0x0020) | POLLERR (0x0008)
            asm.tst_x(X9, X10);
            ebadf_patches.push((asm.b_cond_placeholder(CC_NE), true));
            asm.b_to(efd_r_loop)?;

            let norm_r_pos = asm.pos();
            asm.patch_b(norm_r_p, norm_r_pos)?;
        } else if !asm.is_macos && has_epoll_create && (cap & CAP_NET) != 0 {
            asm.mov_x(X0, X22); // guest vfd
            asm.add_x(X1, X19, X20); // dst_ptr
            asm.mov_x(X2, X21); // len
            asm.mov_x(X3, X9); // tag_flags
            let bl_pos = asm.bl_placeholder();
            patches
                .stub_patches
                .push((bl_pos, A64StubKind::IoUringRead, false));
            asm.mov_imm64(X10, crate::aot_io_uring::IOURING_FALLTHROUGH);
            asm.cmp_x(X0, X10);
            done_patches.push((asm.b_cond_placeholder(CC_NE), true));
        }
    }

    if let Some(p) = do_syscall_patch {
        let pos = asm.pos();
        asm.patch_b(p, pos)?;
    }

    let retry_pos = asm.pos();
    asm.mov_x(X0, X23);
    asm.add_x(X1, X19, X20);
    asm.mov_x(X2, X21);
    if asm.is_macos {
        asm.darwin_call(DarwinSym::Read);
        asm.cmp_imm(X0, 0);
        let ok_p = asm.b_cond_placeholder(CC_GE);
        asm.darwin_call_errno_neg();
        asm.cmn_imm(X0, 4); // -EINTR
        asm.b_cond_to(CC_EQ, retry_pos)?;
        let ok_pos = asm.pos();
        asm.patch_b_cond(ok_p, ok_pos)?;
    } else {
        asm.movz(X8, SYS_READ as u16, 0);
        asm.svc0();
        asm.cmn_imm(X0, 4); // -EINTR
        asm.b_cond_to(CC_EQ, retry_pos)?;
    }
    done_patches.push((asm.b_placeholder(), false));

    emit_a64_error_stubs(
        asm,
        &[
            (&ebadf_patches, -9),
            (&einval_patches, -22),
            (&eperm_patches, -1),
        ],
        &mut done_patches,
    )?;

    let done_pos = asm.pos();
    a64_patch_branch_list(asm, &done_patches, done_pos)?;
    emit_a64_restore_callee_from_x28(asm);
    Ok(())
}

/// Shared body for `SysWrite(fd, src_slot, src_off, len)`.
/// Routes socket VFDs to `SYS_sendto(..., MSG_NOSIGNAL, NULL, 0)` to return `-EPIPE` instead of `SIGPIPE`.
fn emit_a64_sys_write_body(
    asm: &mut Arm64Asm,
    cap: u64,
    has_vfd_table: bool,
    has_epoll_create: bool,
    src_slot_opt: Option<usize>,
    patches: &mut A64PatchLists,
) -> Result<(), AotError> {
    emit_a64_save_callee_to_x28(asm);
    if asm.is_macos && (cap & CAP_NET) != 0 {
        asm.movz(X24, 0, 0);
    }

    asm.ldr_x_uoff(X20, X28_META, A64_SYS_ARG1_OFF); // src_off
    asm.ldr_x_uoff(X21, X28_META, A64_SYS_ARG2_OFF); // len
    emit_a64_check_region_slice_x20_x21(asm, src_slot_opt); // X19 = base

    let mut ebadf_patches: Vec<(usize, bool)> = Vec::new();
    let mut eperm_patches: Vec<(usize, bool)> = Vec::new();
    let mut einval_patches: Vec<(usize, bool)> = Vec::new();
    let mut done_patches: Vec<(usize, bool)> = Vec::new();
    let mut do_syscall_patch: Option<usize> = None;

    asm.ldr_x_uoff(X22, X28_META, A64_SYS_ARG0_OFF); // fd
    asm.cmp_imm(X22, 0);
    ebadf_patches.push((asm.b_cond_placeholder(CC_LE), true));

    asm.cmp_imm(X22, 2);
    let fd_ge3_p = asm.b_cond_placeholder(CC_GT);
    if (cap & CAP_STDIO) == 0 {
        eperm_patches.push((asm.b_placeholder(), false));
    } else {
        asm.mov_x(X23, X22); // os_fd = 1 or 2
        do_syscall_patch = Some(asm.b_placeholder());
    }

    let fd_ge3_pos = asm.pos();
    asm.patch_b_cond(fd_ge3_p, fd_ge3_pos)?;
    let mut socket_sendto_patch: Option<usize> = None;
    if (cap & (CAP_FS_WRITE | CAP_NET)) == 0 {
        eperm_patches.push((asm.b_placeholder(), false));
    } else if !has_vfd_table {
        ebadf_patches.push((asm.b_placeholder(), false));
    } else {
        asm.cmp_imm(X22, A64_VFD_MAX_FDS as u16);
        ebadf_patches.push((asm.b_cond_placeholder(CC_HS), true));

        asm.ldr_x_uoff(X10, X28_META, A64_VFD_BASE_OFF);
        asm.add_x_lsl(X10, X10, X22, 3);
        asm.add_imm(X11, X10, 4);
        asm.ldar_w(X9, X11);
        asm.cmp_w_imm(X9, 0);
        ebadf_patches.push((asm.b_cond_placeholder(CC_LE), true));

        asm.and_w_low_bits(X11, X9, 4);
        if (cap & CAP_FS_WRITE) == 0 {
            asm.cmp_w_imm(X11, A64_VFD_KIND_FILE as u16);
            eperm_patches.push((asm.b_cond_placeholder(CC_EQ), true));
        }
        if (cap & CAP_NET) == 0 {
            asm.cmp_w_imm(X11, A64_VFD_KIND_SOCKET as u16);
            eperm_patches.push((asm.b_cond_placeholder(CC_EQ), true));
            asm.cmp_w_imm(X11, A64_VFD_KIND_EVENTFD as u16);
            eperm_patches.push((asm.b_cond_placeholder(CC_EQ), true));
        }
        asm.cmp_w_imm(X11, A64_VFD_KIND_EPOLL as u16);
        let ep_p = asm.b_cond_placeholder(CC_EQ);
        if (cap & CAP_NET) == 0 {
            eperm_patches.push((ep_p, true));
        } else {
            einval_patches.push((ep_p, true));
        }

        asm.tst_bit(X9, 5); // A64_VFD_CAN_WRITE = 0x20
        ebadf_patches.push((asm.b_cond_placeholder(CC_EQ), true));
        asm.ldrsw_uoff(X23, X10, 0); // os_fd

        if asm.is_macos && (cap & CAP_NET) != 0 {
            asm.cmp_w_imm(X11, A64_VFD_KIND_SOCKET as u16);
            let not_tcp_sock_1 = asm.b_cond_placeholder(CC_NE);
            asm.tst_bit(X9, 7); // A64_VFD_SOCK_DGRAM = 0x80
            let not_tcp_sock_2 = asm.b_cond_placeholder(CC_NE);
            asm.movz(X24, 1, 0);
            let after_tcp_chk = asm.pos();
            asm.patch_b_cond(not_tcp_sock_1, after_tcp_chk)?;
            asm.patch_b_cond(not_tcp_sock_2, after_tcp_chk)?;

            asm.cmp_w_imm(X11, A64_VFD_KIND_EVENTFD as u16);
            let efd_w_p = asm.b_cond_placeholder(CC_EQ);
            let norm_w_p = asm.b_placeholder();

            let efd_w_pos = asm.pos();
            asm.patch_b_cond(efd_w_p, efd_w_pos)?;
            // Darwin EventfdSlot write: requires len == 8 and add_val != u64::MAX.
            asm.cmp_imm(X21, 8);
            einval_patches.push((asm.b_cond_placeholder(CC_NE), true));
            asm.add_x(X9, X19, X20);
            asm.ldr_x_uoff(X23, X9, 0); // add_val
            asm.cmn_imm(X23, 1);
            einval_patches.push((asm.b_cond_placeholder(CC_EQ), true));

            asm.ldr_x_uoff(X25, X28_META, A64_VFD_BASE_OFF);
            asm.movz(X9, A64_MACOS_VFD_AUX_REL as u16, 0);
            asm.add_x(X25, X25, X9);
            asm.add_x_lsl(X25, X25, X22, 4); // &EventfdSlot[vfd]
            asm.add_imm(X26, X25, 12); // &slot.lock
            emit_a64_chan_lock(asm, X26)?;
            asm.ldr_x_uoff(X9, X25, 0); // old counter
            asm.adds_x(X10, X9, X23); // new counter
            let ovf1_p = asm.b_cond_placeholder(CC_HS); // carry
            asm.cmn_imm(X10, 1); // == u64::MAX
            let ovf2_p = asm.b_cond_placeholder(CC_EQ);
            asm.str_x_uoff(X10, X25, 0);
            let skip_wake_1 = asm.cbnz_placeholder(X9);
            let skip_wake_2 = asm.cbz_placeholder(X23);
            asm.ldrsw_uoff(X9, X25, 8); // write_fd
            asm.cmp_imm(X9, 0);
            let skip_wake_3 = asm.b_cond_placeholder(CC_LT);
            let wake_retry = asm.pos();
            asm.movz(X9, 1, 0);
            asm.strb_uoff(X9, X28_META, SC_SCRATCH_IO_OFF as u32);
            asm.ldrsw_uoff(X0, X25, 8); // write_fd
            asm.addr_uoff(X1, X28_META, SC_SCRATCH_IO_OFF as u32);
            asm.movz(X2, 1, 0);
            asm.darwin_call(DarwinSym::Write);
            asm.cmp_imm(X0, 0);
            let wake_ok = asm.b_cond_placeholder(CC_GE);
            asm.darwin_call_errno_neg();
            asm.cmn_imm(X0, 4); // -EINTR
            asm.b_cond_to(CC_EQ, wake_retry)?;
            let after_wake = asm.pos();
            asm.patch_b_cond(skip_wake_1, after_wake)?;
            asm.patch_b_cond(skip_wake_2, after_wake)?;
            asm.patch_b_cond(skip_wake_3, after_wake)?;
            asm.patch_b_cond(wake_ok, after_wake)?;
            emit_a64_chan_unlock(asm, X26);
            asm.movz(X0, 8, 0);
            let efd_w_done = asm.b_placeholder();

            let ovf_pos = asm.pos();
            asm.patch_b_cond(ovf1_p, ovf_pos)?;
            asm.patch_b_cond(ovf2_p, ovf_pos)?;
            emit_a64_chan_unlock(asm, X26);
            asm.mov_imm64(X0, (-11_i64).cast_unsigned()); // -EAGAIN

            let efd_w_exit = asm.pos();
            asm.patch_b(efd_w_done, efd_w_exit)?;
            done_patches.push((asm.b_placeholder(), false));

            let norm_w_pos = asm.pos();
            asm.patch_b(norm_w_p, norm_w_pos)?;
        } else if !asm.is_macos && (cap & CAP_NET) != 0 {
            if has_epoll_create {
                asm.mov_x(X25, X11); // preserve kind across IoUringWrite
                asm.mov_x(X0, X22); // guest vfd
                asm.add_x(X1, X19, X20); // src_ptr
                asm.mov_x(X2, X21); // len
                asm.mov_x(X3, X9); // tag_flags
                let bl_pos = asm.bl_placeholder();
                patches
                    .stub_patches
                    .push((bl_pos, A64StubKind::IoUringWrite, false));
                asm.mov_imm64(X10, crate::aot_io_uring::IOURING_FALLTHROUGH);
                asm.cmp_x(X0, X10);
                done_patches.push((asm.b_cond_placeholder(CC_NE), true));
                asm.mov_x(X11, X25);
            }
            asm.cmp_w_imm(X11, A64_VFD_KIND_SOCKET as u16);
            socket_sendto_patch = Some(asm.b_cond_placeholder(CC_EQ));
        }
    }

    if let Some(p) = do_syscall_patch {
        let pos = asm.pos();
        asm.patch_b(p, pos)?;
    }
    let retry_pos = asm.pos();
    asm.mov_x(X0, X23);
    asm.add_x(X1, X19, X20);
    asm.mov_x(X2, X21);
    if asm.is_macos {
        // Sockets on macOS already have SO_NOSIGPIPE=1 set on creation/accept.
        // Translate Darwin -ENOTCONN (-107) on unconnected/listening TCP sockets to -EPIPE (-32)
        // to match Linux `SYS_sendto(..., MSG_NOSIGNAL)` and Rul Tier 0.
        asm.darwin_call(DarwinSym::Write);
        asm.cmp_imm(X0, 0);
        let ok_p = asm.b_cond_placeholder(CC_GE);
        asm.darwin_call_errno_neg();
        asm.cmn_imm(X0, 4); // -EINTR
        asm.b_cond_to(CC_EQ, retry_pos)?;
        if (cap & CAP_NET) != 0 {
            let not_tcp_p = asm.cbz_placeholder(X24);
            asm.cmn_imm(X0, 107); // -ENOTCONN
            let not_enotconn_p = asm.b_cond_placeholder(CC_NE);
            asm.mov_imm64(X0, (-32_i64).cast_unsigned()); // -EPIPE
            let ok_pos = asm.pos();
            asm.patch_b_cond(ok_p, ok_pos)?;
            asm.patch_b_cond(not_tcp_p, ok_pos)?;
            asm.patch_b_cond(not_enotconn_p, ok_pos)?;
        } else {
            let ok_pos = asm.pos();
            asm.patch_b_cond(ok_p, ok_pos)?;
        }
    } else {
        asm.movz(X8, SYS_WRITE as u16, 0);
        asm.svc0();
        asm.cmn_imm(X0, 4);
        asm.b_cond_to(CC_EQ, retry_pos)?;
    }
    done_patches.push((asm.b_placeholder(), false));

    if let Some(p) = socket_sendto_patch {
        let sendto_pos = asm.pos();
        asm.patch_b_cond(p, sendto_pos)?;
        let sendto_retry = asm.pos();
        asm.mov_x(X0, X23);
        asm.add_x(X1, X19, X20);
        asm.mov_x(X2, X21);
        asm.movz(X3, 0x4000, 0); // MSG_NOSIGNAL
        asm.movz(X4, 0, 0);
        asm.movz(X5, 0, 0);
        asm.movz(X8, SYS_SENDTO as u16, 0);
        asm.svc0();
        asm.cmn_imm(X0, 4);
        asm.b_cond_to(CC_EQ, sendto_retry)?;
        done_patches.push((asm.b_placeholder(), false));
    }

    emit_a64_error_stubs(
        asm,
        &[
            (&ebadf_patches, -9),
            (&einval_patches, -22),
            (&eperm_patches, -1),
        ],
        &mut done_patches,
    )?;

    let done_pos = asm.pos();
    a64_patch_branch_list(asm, &done_patches, done_pos)?;
    emit_a64_restore_callee_from_x28(asm);
    Ok(())
}

/// Shared body for `SysClose(fd)` (expects guest `fd` in `X0`, returns status in `X0`).
/// Atomically claims and clears `[os_fd, tag_flags]` via 64-bit `ldaxr`/`stlxr` so concurrent
/// worker threads cannot double-close. Clears any matching channel `WAKEUP_FD` under each channel
/// spinlock BEFORE `SYS_close` when closing an `EVENTFD`.
fn emit_a64_sys_close_body(
    asm: &mut Arm64Asm,
    has_vfd_table: bool,
    has_epoll_create: bool,
    has_chan_bind_eventfd: bool,
    chans: &[Option<AotChanDecl>; MAX_CHAN_SLOTS],
    patches: &mut A64PatchLists,
) -> Result<(), AotError> {
    emit_a64_save_callee_to_x28(asm);
    asm.mov_x(X19, X0); // guest fd

    let mut ebadf_patches: Vec<(usize, bool)> = Vec::new();
    let mut eperm_patches: Vec<(usize, bool)> = Vec::new();
    let mut done_patches: Vec<(usize, bool)> = Vec::new();

    asm.cmp_imm(X19, 0);
    ebadf_patches.push((asm.b_cond_placeholder(CC_LT), true));
    asm.cmp_imm(X19, 2);
    eperm_patches.push((asm.b_cond_placeholder(CC_LS), true));

    if !has_vfd_table {
        ebadf_patches.push((asm.b_placeholder(), false));
    } else {
        asm.cmp_imm(X19, A64_VFD_MAX_FDS as u16);
        ebadf_patches.push((asm.b_cond_placeholder(CC_HS), true));

        asm.ldr_x_uoff(X20, X28_META, A64_VFD_BASE_OFF);
        asm.add_x_lsl(X20, X20, X19, 3); // X20 = &vfd_table[vfd]

        // 64-bit atomic claim: hold `A64_VFD_TAG_CLAIMING` during macOS or Linux io_uring teardown
        // so a concurrent allocator cannot reuse slot `X19` before DMA/CQE cleanup finishes.
        let hold_claiming = asm.is_macos || has_epoll_create;
        if hold_claiming {
            asm.mov_imm64(X12, u64::from(A64_VFD_TAG_CLAIMING) << 32);
        }
        let cas_retry = asm.pos();
        asm.ldaxr_x(X9, X20);
        asm.asr_imm(X10, X9, 32); // signed tag_flags
        asm.cmp_imm(X10, 0);
        let ebadf_clrex = asm.b_cond_placeholder(CC_LE);
        asm.stlxr_x(X11, if hold_claiming { X12 } else { XZR }, X20);
        let retry_p = asm.cbnz_w_placeholder(X11);
        asm.patch_b_cond(retry_p, cas_retry)?;
        let claimed_p = asm.b_placeholder();

        let ebadf_clrex_pos = asm.pos();
        asm.patch_b_cond(ebadf_clrex, ebadf_clrex_pos)?;
        asm.clrex();
        ebadf_patches.push((asm.b_placeholder(), false));

        let claimed_pos = asm.pos();
        asm.patch_b(claimed_p, claimed_pos)?;
        asm.sxtw(X21, X9); // X21 = os_fd (sign-extended i32)

        if asm.is_macos {
            asm.and_w_low_bits(X22, X10, 4); // X22 = kind (callee-saved across Darwin calls)
            if has_chan_bind_eventfd && chans.iter().any(Option::is_some) {
                asm.cmp_w_imm(X22, A64_VFD_KIND_EVENTFD as u16);
                let skip_unbind_p = asm.b_cond_placeholder(CC_NE);
                for decl in chans.iter().flatten() {
                    emit_a64_chan_load_base(asm, X23, *decl);
                    emit_a64_chan_lock(asm, X23)?;
                    asm.ldrsw_uoff(X9, X23, A64_CHAN_OFF_WAKEUP_FD);
                    // On macOS, A64_CHAN_OFF_WAKEUP_FD stores the guest VFD index (X19).
                    asm.cmp_x(X9, X19);
                    asm.b_cond_insns(CC_NE, 3);
                    asm.movn(X10, 0, 0); // -1
                    asm.str_w_uoff(X10, X23, A64_CHAN_OFF_WAKEUP_FD);
                    emit_a64_chan_unlock(asm, X23);
                }
                let skip_unbind_pos = asm.pos();
                asm.patch_b_cond(skip_unbind_p, skip_unbind_pos)?;
            }

            // If EVENTFD: close self-pipe write_fd and clear aux slot under `slot.lock`.
            asm.cmp_w_imm(X22, A64_VFD_KIND_EVENTFD as u16);
            let not_efd_p = asm.b_cond_placeholder(CC_NE);
            asm.ldr_x_uoff(X23, X28_META, A64_VFD_BASE_OFF);
            asm.movz(X9, A64_MACOS_VFD_AUX_REL as u16, 0);
            asm.add_x(X23, X23, X9);
            asm.add_x_lsl(X23, X23, X19, 4);
            asm.add_imm(X24, X23, 12); // &slot.lock
            emit_a64_chan_lock(asm, X24)?;
            asm.ldrsw_uoff(X25, X23, 8); // write_fd
            asm.str_x_uoff(XZR, X23, 0); // counter = 0
            asm.movn(X9, 0, 0); // -1
            asm.str_w_uoff(X9, X23, 8); // write_fd = -1
            emit_a64_chan_unlock(asm, X24);
            asm.mov_x(X0, X25);
            asm.cmp_imm(X0, 0);
            let skip_wfd_close = asm.b_cond_placeholder(CC_LT);
            asm.darwin_call(DarwinSym::Close);
            let after_efd = asm.pos();
            asm.patch_b_cond(not_efd_p, after_efd)?;
            asm.patch_b_cond(skip_wfd_close, after_efd)?;

            // If EPOLL: unmap 16 KiB ep_state_ptr table and clear aux slot.
            asm.cmp_w_imm(X22, A64_VFD_KIND_EPOLL as u16);
            let not_ep_p = asm.b_cond_placeholder(CC_NE);
            asm.ldr_x_uoff(X23, X28_META, A64_VFD_BASE_OFF);
            asm.movz(X9, A64_MACOS_VFD_AUX_REL as u16, 0);
            asm.add_x(X23, X23, X9);
            asm.add_x_lsl(X23, X23, X19, 4);
            asm.ldr_x_uoff(X0, X23, 0); // ep_state_ptr
            asm.str_x_uoff(XZR, X23, 0);
            asm.str_x_uoff(XZR, X23, 8);
            let skip_ep_unmap = asm.cbz_placeholder(X0);
            asm.movz(X1, MACOS_VM_PAGE_SIZE as u16, 0);
            asm.sys_munmap_x0_x1();
            let after_ep = asm.pos();
            asm.patch_b_cond(not_ep_p, after_ep)?;
            asm.patch_b_cond(skip_ep_unmap, after_ep)?;

            // If SOCKET or EVENTFD: clear stale registrations for guest VFD `X19` in all live EPOLL tables.
            asm.cmp_w_imm(X22, A64_VFD_KIND_SOCKET as u16);
            let do_clear_ep = asm.b_cond_placeholder(CC_EQ);
            asm.cmp_w_imm(X22, A64_VFD_KIND_EVENTFD as u16);
            let skip_clear_ep = asm.b_cond_placeholder(CC_NE);
            let clear_ep_pos = asm.pos();
            asm.patch_b_cond(do_clear_ep, clear_ep_pos)?;
            asm.ldr_x_uoff(X23, X28_META, A64_VFD_BASE_OFF);
            asm.movz(X24, 3, 0); // scan vfd = 3..1024
            let ep_scan = asm.pos();
            asm.add_x_lsl(X9, X23, X24, 3);
            asm.add_imm(X10, X9, 4);
            asm.ldar_w(X11, X10);
            asm.cmp_w_imm(X11, 0);
            let ep_scan_next1 = asm.b_cond_placeholder(CC_LE);
            asm.and_w_low_bits(X11, X11, 4);
            asm.cmp_w_imm(X11, A64_VFD_KIND_EPOLL as u16);
            let ep_scan_next2 = asm.b_cond_placeholder(CC_NE);
            asm.movz(X9, A64_MACOS_VFD_AUX_REL as u16, 0);
            asm.add_x(X9, X23, X9);
            asm.add_x_lsl(X9, X9, X24, 4);
            asm.ldr_x_uoff(X10, X9, 0); // ep_state_ptr
            let ep_scan_next3 = asm.cbz_placeholder(X10);
            asm.add_x_lsl(X10, X10, X19, 4);
            asm.str_x_uoff(XZR, X10, 0);
            asm.str_x_uoff(XZR, X10, 8);
            let ep_scan_next_pos = asm.pos();
            asm.patch_b_cond(ep_scan_next1, ep_scan_next_pos)?;
            asm.patch_b_cond(ep_scan_next2, ep_scan_next_pos)?;
            asm.patch_b_cond(ep_scan_next3, ep_scan_next_pos)?;
            asm.add_imm(X24, X24, 1);
            asm.cmp_imm(X24, A64_VFD_MAX_FDS as u16);
            asm.b_cond_to(CC_LO, ep_scan)?;
            let after_clear_ep = asm.pos();
            asm.patch_b_cond(skip_clear_ep, after_clear_ep)?;

            asm.mov_x(X0, X21);
            asm.darwin_call(DarwinSym::Close);
            asm.sxtw(X0, X0);
            asm.cmp_imm(X0, 0);
            let close_ok = asm.b_cond_placeholder(CC_GE);
            asm.darwin_call_errno_neg();
            asm.cmn_imm(X0, 4);
            asm.csel_x(X0, XZR, X0, CC_EQ);
            let close_ok_pos = asm.pos();
            asm.patch_b_cond(close_ok, close_ok_pos)?;
            // Release VFD slot `X19` (`tag_flags = 0`) now that aux/epoll/os_fd teardown is complete.
            asm.add_imm(X9, X20, 4);
            asm.stlr_w(XZR, X9);
            done_patches.push((asm.b_placeholder(), false));
        } else {
            let mut skip_os_close_p: Option<usize> = None;
            if has_epoll_create {
                asm.mov_x(X23, X10); // preserve old tag_flags
                asm.mov_x(X0, X19); // guest vfd
                asm.mov_x(X1, X10); // old tag_flags
                let bl_pos = asm.bl_placeholder();
                patches
                    .stub_patches
                    .push((bl_pos, A64StubKind::IoUringClose, false));
                asm.mov_x(X10, X23);
                // x23 = -EIO when acknowledged bytes could not be sent (result bit 1), else 0.
                asm.movn(X9, 4, 0);
                asm.tst_bit(X0, 1);
                asm.csel_x(X23, X9, XZR, CC_NE);
                asm.tst_bit(X0, 0); // bit 0: ring fd already closed
                skip_os_close_p = Some(asm.b_cond_placeholder(CC_NE));
            }
            if has_chan_bind_eventfd && chans.iter().any(Option::is_some) {
                asm.and_w_low_bits(X11, X10, 4);
                asm.cmp_w_imm(X11, A64_VFD_KIND_EVENTFD as u16);
                let skip_unbind_p = asm.b_cond_placeholder(CC_NE);
                for decl in chans.iter().flatten() {
                    emit_a64_chan_load_base(asm, X22, *decl);
                    emit_a64_chan_lock(asm, X22)?;
                    asm.ldrsw_uoff(X9, X22, A64_CHAN_OFF_WAKEUP_FD);
                    asm.cmp_x(X9, X21);
                    asm.b_cond_insns(CC_NE, 3);
                    asm.movn(X10, 0, 0); // -1
                    asm.str_w_uoff(X10, X22, A64_CHAN_OFF_WAKEUP_FD);
                    emit_a64_chan_unlock(asm, X22);
                }
                let skip_unbind_pos = asm.pos();
                asm.patch_b_cond(skip_unbind_p, skip_unbind_pos)?;
            }

            asm.mov_x(X0, X21);
            asm.movz(X8, SYS_CLOSE as u16, 0);
            asm.svc0();
            // Treat -EINTR (-4) as 0 per Linux close(2) semantics.
            asm.cmn_imm(X0, 4);
            asm.csel_x(X0, XZR, X0, CC_EQ);
            if let Some(p) = skip_os_close_p {
                let release_slot_b = asm.b_placeholder();
                let already_closed_pos = asm.pos();
                asm.patch_b_cond(p, already_closed_pos)?;
                asm.movz(X0, 0, 0);
                let release_slot_pos = asm.pos();
                asm.patch_b(release_slot_b, release_slot_pos)?;
                asm.cmp_imm(X23, 0);
                asm.csel_x(X0, X23, X0, CC_NE);
                asm.add_imm(X9, X20, 4);
                asm.stlr_w(XZR, X9);
            }
            done_patches.push((asm.b_placeholder(), false));
        }
    }

    emit_a64_error_stubs(
        asm,
        &[(&ebadf_patches, -9), (&eperm_patches, -1)],
        &mut done_patches,
    )?;

    let done_pos = asm.pos();
    a64_patch_branch_list(asm, &done_patches, done_pos)?;
    emit_a64_restore_callee_from_x28(asm);
    Ok(())
}

/// Emits `SysStat` (fd-mode `SYS_fstat = 80` and path-mode `SYS_newfstatat = 79`), unpacking
/// Linux `AArch64` `asm-generic/stat.h` 128-byte `struct stat` into 8 canonical `I64` fields.
#[expect(
    clippy::too_many_arguments,
    reason = "complete self-contained AArch64 SysStat emitter for fd and path modes"
)]
fn emit_a64_sys_stat(
    asm: &mut Arm64Asm,
    has_vfd_table: bool,
    fd_or_dirfd_home: ScHome,
    path_slot_opt: Option<usize>,
    path_off_home: Option<ScHome>,
    path_len_home: Option<ScHome>,
    flags_home: Option<ScHome>,
    out_slot: usize,
    out_off_home: ScHome,
    spill_base: u32,
) -> Result<(), AotError> {
    a64_load_home_gpr(asm, X16, fd_or_dirfd_home, spill_base);
    asm.str_x_uoff(X16, X28_META, A64_SYS_ARG0_OFF);
    a64_load_home_gpr(asm, X16, out_off_home, spill_base);
    asm.str_x_uoff(X16, X28_META, A64_SYS_ARG1_OFF);
    if let Some(h) = path_off_home {
        a64_load_home_gpr(asm, X16, h, spill_base);
        asm.str_x_uoff(X16, X28_META, A64_SYS_ARG2_OFF);
    }
    if let Some(h) = path_len_home {
        a64_load_home_gpr(asm, X16, h, spill_base);
        asm.str_x_uoff(X16, X28_META, A64_SYS_ARG3_OFF);
    }
    if let Some(h) = flags_home {
        a64_load_home_gpr(asm, X16, h, spill_base);
        asm.str_x_uoff(X16, X28_META, A64_SYS_ARG4_OFF);
    }

    emit_a64_save_callee_to_x28(asm);

    let mut einval_patches: Vec<(usize, bool)> = Vec::new();
    let mut enoent_patches: Vec<(usize, bool)> = Vec::new();
    let mut enametoolong_patches: Vec<(usize, bool)> = Vec::new();
    let mut enotdir_patches: Vec<(usize, bool)> = Vec::new();
    let mut ebadf_patches: Vec<(usize, bool)> = Vec::new();

    // 1. Validate path slice bounds (if path-mode) BEFORE host syscall.
    if let Some(path_slot) = path_slot_opt {
        asm.ldr_x_uoff(X20, X28_META, A64_SYS_ARG2_OFF);
        asm.ldr_x_uoff(X21, X28_META, A64_SYS_ARG3_OFF);
        emit_a64_check_region_slice_x20_x21(asm, Some(path_slot));
    }

    // 2. Validate output I64 region slice bounds (`out_off >= 0 && out_off + 8 <= out.len`).
    asm.ldr_x_uoff(X20, X28_META, A64_SYS_ARG1_OFF);
    asm.movz(X21, 8, 0);
    emit_a64_check_region_slice_x20_x21(asm, Some(out_slot));

    // 3. Execute `SYS_newfstatat (79)` or `SYS_fstat (80)` into `[X28_META + A64_SYS_STRUCT_OFF]`.
    if let Some(path_slot) = path_slot_opt {
        asm.ldr_x_uoff(X19, X28_META, sc_region_off(path_slot, 0) as u32);
        asm.ldr_x_uoff(X20, X28_META, A64_SYS_ARG2_OFF);
        asm.ldr_x_uoff(X21, X28_META, A64_SYS_ARG3_OFF);
        asm.ldr_x_uoff(X22, X28_META, A64_SYS_ARG4_OFF); // flags

        asm.mov_imm64(X9, (!ALLOWED_STAT_FLAGS).cast_unsigned());
        asm.tst_x(X22, X9);
        einval_patches.push((asm.b_cond_placeholder(CC_NE), true));

        emit_a64_copy_validate_path(
            asm,
            &mut enoent_patches,
            &mut enametoolong_patches,
            &mut einval_patches,
        )?;

        asm.ldr_x_uoff(X0, X28_META, A64_SYS_ARG0_OFF);
        asm.addr_uoff(X1, X28_META, A64_PATH_SCRATCH_OFF);
        emit_a64_resolve_relative_dirfd(
            asm,
            has_vfd_table,
            &mut ebadf_patches,
            &mut enotdir_patches,
        )?;
        asm.mov_x(X23, X0); // os_dirfd

        let retry_pos = asm.pos();
        asm.mov_x(X0, X23);
        asm.addr_uoff(X1, X28_META, A64_PATH_SCRATCH_OFF);
        asm.addr_uoff(X2, X28_META, A64_SYS_STRUCT_OFF);
        if asm.is_macos {
            asm.movz(X3, 0, 0);
            asm.tst_bit(X22, 8); // SYS_AT_SYMLINK_NOFOLLOW = 0x100
            asm.b_cond_insns(CC_EQ, 2);
            asm.movz(X3, DARWIN_AT_SYMLINK_NOFOLLOW as u16, 0);
            asm.darwin_call(DarwinSym::Fstatat);
            asm.sxtw(X0, X0);
            asm.cmp_imm(X0, 0);
            let ok_p = asm.b_cond_placeholder(CC_GE);
            asm.darwin_call_errno_neg();
            asm.cmn_imm(X0, 4);
            asm.b_cond_to(CC_EQ, retry_pos)?;
            let ok_pos = asm.pos();
            asm.patch_b_cond(ok_p, ok_pos)?;
        } else {
            asm.mov_x(X3, X22);
            asm.movz(X8, SYS_NEWFSTATAT as u16, 0);
            asm.svc0();
            asm.cmn_imm(X0, 4);
            asm.b_cond_to(CC_EQ, retry_pos)?;
        }
    } else {
        if flags_home.is_some() {
            asm.ldr_x_uoff(X9, X28_META, A64_SYS_ARG4_OFF);
            einval_patches.push((asm.cbnz_placeholder(X9), true));
        }
        asm.ldr_x_uoff(X22, X28_META, A64_SYS_ARG0_OFF); // fd
        asm.cmp_imm(X22, 3);
        ebadf_patches.push((asm.b_cond_placeholder(CC_LT), true));

        if !has_vfd_table {
            ebadf_patches.push((asm.b_placeholder(), false));
        } else {
            asm.cmp_imm(X22, A64_VFD_MAX_FDS as u16);
            ebadf_patches.push((asm.b_cond_placeholder(CC_HS), true));

            asm.ldr_x_uoff(X10, X28_META, A64_VFD_BASE_OFF);
            asm.add_x_lsl(X10, X10, X22, 3);
            asm.add_imm(X11, X10, 4);
            asm.ldar_w(X9, X11);
            asm.cmp_w_imm(X9, 0);
            ebadf_patches.push((asm.b_cond_placeholder(CC_LE), true));
            asm.and_w_low_bits(X11, X9, 4);
            asm.cmp_w_imm(X11, A64_VFD_KIND_FILE as u16);
            ebadf_patches.push((asm.b_cond_placeholder(CC_NE), true));
            asm.ldrsw_uoff(X23, X10, 0);

            let retry_pos = asm.pos();
            asm.mov_x(X0, X23);
            asm.addr_uoff(X1, X28_META, A64_SYS_STRUCT_OFF);
            if asm.is_macos {
                asm.darwin_call(DarwinSym::Fstat);
                asm.sxtw(X0, X0);
                asm.cmp_imm(X0, 0);
                let ok_p = asm.b_cond_placeholder(CC_GE);
                asm.darwin_call_errno_neg();
                asm.cmn_imm(X0, 4);
                asm.b_cond_to(CC_EQ, retry_pos)?;
                let ok_pos = asm.pos();
                asm.patch_b_cond(ok_p, ok_pos)?;
            } else {
                asm.movz(X8, SYS_FSTAT as u16, 0);
                asm.svc0();
                asm.cmn_imm(X0, 4);
                asm.b_cond_to(CC_EQ, retry_pos)?;
            }
        }
    }

    let mut done_patches: Vec<(usize, bool)> = Vec::new();
    // On kernel error (`x0 < 0`), return `-errno` without mutating `out_region`.
    asm.cmp_imm(X0, 0);
    done_patches.push((asm.b_cond_placeholder(CC_LT), true));

    asm.ldr_x_uoff(X9, X28_META, sc_region_off(out_slot, 0) as u32);
    asm.ldr_x_uoff(X10, X28_META, A64_SYS_ARG1_OFF);
    asm.add_x_lsl(X11, X9, X10, 3); // dst = &out[out_off]
    asm.addr_uoff(X12, X28_META, A64_SYS_STRUCT_OFF); // &statbuf

    if asm.is_macos {
        // Unpack Darwin ARM64 144-byte `struct stat` into `out_slot[out_off..+8]`:
        //   +0: i32 st_dev, +4: u16 st_mode, +6: u16 st_nlink, +8: u64 st_ino,
        //   +16: u32 st_uid, +20: u32 st_gid, +48: i64 st_mtime, +56: i64 st_mtime_nsec, +96: i64 st_size
        asm.ldr_x_uoff(X9, X12, DARWIN_STAT_ST_SIZE_OFF); // [0] = st_size
        asm.str_x_uoff(X9, X11, 0);
        asm.ldrh_uoff(X9, X12, DARWIN_STAT_ST_MODE_OFF); // [1] = st_mode (u16 zero-extended)
        asm.str_x_uoff(X9, X11, 8);
        asm.ldr_x_uoff(X9, X12, DARWIN_STAT_ST_MTIME_SEC_OFF); // [2] = st_mtime
        asm.str_x_uoff(X9, X11, 16);
        asm.ldr_x_uoff(X9, X12, DARWIN_STAT_ST_MTIME_NSEC_OFF); // [3] = st_mtime_nsec
        asm.str_x_uoff(X9, X11, 24);
        asm.ldr_x_uoff(X9, X12, DARWIN_STAT_ST_INO_OFF); // [4] = st_ino
        asm.str_x_uoff(X9, X11, 32);
        asm.ldrsw_uoff(X9, X12, DARWIN_STAT_ST_DEV_OFF); // [5] = st_dev (i32 sign-extended)
        asm.str_x_uoff(X9, X11, 40);
        asm.ldrh_uoff(X9, X12, DARWIN_STAT_ST_NLINK_OFF); // [6] = st_nlink (u16 zero-extended)
        asm.str_x_uoff(X9, X11, 48);
        asm.ldr_w_uoff(X9, X12, DARWIN_STAT_ST_UID_OFF); // st_uid
        asm.ldr_w_uoff(X10, X12, DARWIN_STAT_ST_GID_OFF); // st_gid
        asm.orr_x_lsl(X9, X10, X9, 32); // [7] = (st_uid << 32) | st_gid
        asm.str_x_uoff(X9, X11, 56);
    } else {
        // Unpack Linux AArch64 `asm-generic/stat.h` 128-byte `struct stat` into `out_slot[out_off..+8]`:
        //   +0: st_dev (u64), +8: st_ino (u64), +16: st_mode (u32), +20: st_nlink (u32),
        //   +24: st_uid (u32), +28: st_gid (u32), +48: st_size (i64), +88: st_mtime (i64), +96: st_mtime_nsec (u64)
        asm.ldr_x_uoff(X9, X12, 48); // [0] = st_size
        asm.str_x_uoff(X9, X11, 0);
        asm.ldr_w_uoff(X9, X12, 16); // [1] = st_mode (u32 zero-extended)
        asm.str_x_uoff(X9, X11, 8);
        asm.ldr_x_uoff(X9, X12, 88); // [2] = st_mtime
        asm.str_x_uoff(X9, X11, 16);
        asm.ldr_x_uoff(X9, X12, 96); // [3] = st_mtime_nsec
        asm.str_x_uoff(X9, X11, 24);
        asm.ldr_x_uoff(X9, X12, 8); // [4] = st_ino
        asm.str_x_uoff(X9, X11, 32);
        asm.ldr_x_uoff(X9, X12, 0); // [5] = st_dev
        asm.str_x_uoff(X9, X11, 40);
        asm.ldr_w_uoff(X9, X12, 20); // [6] = st_nlink (u32 zero-extended on AArch64!)
        asm.str_x_uoff(X9, X11, 48);
        asm.ldr_w_uoff(X9, X12, 24); // st_uid
        asm.ldr_w_uoff(X10, X12, 28); // st_gid
        asm.orr_x_lsl(X9, X10, X9, 32); // [7] = (st_uid << 32) | st_gid
        asm.str_x_uoff(X9, X11, 56);
    }
    asm.movz(X0, 0, 0);
    done_patches.push((asm.b_placeholder(), false));

    emit_a64_error_stubs(
        asm,
        &[
            (&einval_patches, -22),
            (&enoent_patches, -2),
            (&enametoolong_patches, -36),
            (&enotdir_patches, -20),
            (&ebadf_patches, -9),
        ],
        &mut done_patches,
    )?;

    let done_pos = asm.pos();
    a64_patch_branch_list(asm, &done_patches, done_pos)?;
    emit_a64_restore_callee_from_x28(asm);
    Ok(())
}

/// Emits an inline check/normalization of a `vDSO` address in `reg` given:
/// - `X4` = `ehdr` (base of mapped vDSO ELF64 image)
/// - `X5` = `load_bias` (`ehdr + pt_load.p_offset - pt_load.p_vaddr`)
/// - `X6` = `ehdr_end` (`ehdr + img_len`)
///
/// Accepts both already-relocated absolute pointers inside `[ehdr, ehdr_end)` and
/// relative/link-time virtual addresses (`reg + load_bias` inside `[ehdr, ehdr_end)`).
/// Branches to `bail_patches` if the resulting address lies outside `[ehdr, ehdr_end)`.
fn emit_a64_vdso_normalize_ptr(
    asm: &mut Arm64Asm,
    reg: u8,
    bail_patches: &mut Vec<(usize, bool)>,
) -> Result<(), AotError> {
    asm.cmp_x(reg, X4);
    let add_bias_p = asm.b_cond_placeholder(CC_LO);
    asm.cmp_x(reg, X6);
    let ok_p = asm.b_cond_placeholder(CC_LO);

    let add_bias_pos = asm.pos();
    asm.patch_b_cond(add_bias_p, add_bias_pos)?;
    asm.add_x(reg, reg, X5);
    asm.cmp_x(reg, X4);
    bail_patches.push((asm.b_cond_placeholder(CC_LO), true));
    asm.cmp_x(reg, X6);
    bail_patches.push((asm.b_cond_placeholder(CC_HS), true));

    let ok_pos = asm.pos();
    asm.patch_b_cond(ok_p, ok_pos)
}

/// Emits a fail-safe Linux `AArch64` startup `auxv` walk (and optional `vDSO` symbol resolver).
///
/// Walks `init_sp` (`[X28_META + SC_INIT_RSP_OFF]`): `argc -> argv[NULL] -> envp[NULL] -> auxv`.
/// - When `need_cpu_features` is true, captures `AT_HWCAP (16)` bit 6 (`HWCAP_SHA2 = 1 << 6`) and
///   caches `SC_CPU_FEAT_PROBED | (SC_CPU_FEAT_SHA256 if set)` in `[X28_META + SC_CPU_FEATURES_OFF]`.
/// - When `need_vdso` is true, captures `AT_SYSINFO_EHDR (33)`, validates the mapped `ELF64` header,
///   program headers (`PT_LOAD`, `PT_DYNAMIC`), `DT_STRTAB`/`DT_SYMTAB`, and `DT_HASH`/`DT_GNU_HASH`
///   symbol bounds, then caches `"__kernel_clock_gettime"` in `[X28_META + SC_VDSO_CLOCK_GETTIME_OFF]`.
///
/// On any missing, disabled, malformed, or out-of-bounds structure, leaves the corresponding cache
/// slot as `0` so callers transparently fall back to the kernel syscall / compact scalar loop.
/// Uses only caller-saved registers `X0..X17`; preserves `X19..X30` and `SP`.
#[expect(
    clippy::too_many_lines,
    reason = "self-contained fail-safe ELF64 auxv/HWCAP/vDSO parser emitted once at Linux AArch64 ELF startup"
)]
fn emit_a64_resolve_startup_auxv(
    asm: &mut Arm64Asm,
    need_vdso: bool,
    need_cpu_features: bool,
) -> Result<(), AotError> {
    if !need_vdso && !need_cpu_features {
        return Ok(());
    }
    let mut bail_patches: Vec<(usize, bool)> = Vec::new();

    // 1. Load & validate `init_sp` (`!= 0` and `!= &X28_META[SC_SHARED_ZERO_ARGC_OFF]`).
    asm.ldr_x_uoff(X3, X28_META, SC_INIT_RSP_OFF as u32);
    bail_patches.push((asm.cbz_placeholder(X3), true));
    asm.addr_uoff(X16, X28_META, SC_SHARED_ZERO_ARGC_OFF as u32);
    asm.cmp_x(X3, X16);
    bail_patches.push((asm.b_cond_placeholder(CC_EQ), true));

    // 2. Validate `argc <= 0x10_0000` and `argv[argc] == NULL`, then advance `X3 = &envp[0]`.
    asm.ldr_x_uoff(X0, X3, 0);
    asm.mov_imm64(X16, 0x10_0000);
    asm.cmp_x(X0, X16);
    bail_patches.push((asm.b_cond_placeholder(CC_HI), true));
    asm.add_imm(X3, X3, 8);
    asm.add_x_lsl(X3, X3, X0, 3); // X3 = &argv[argc]
    asm.ldr_x_uoff(X0, X3, 0);
    bail_patches.push((asm.cbnz_placeholder(X0), true));
    asm.add_imm(X3, X3, 8); // X3 = &envp[0]

    // 3. Skip `envp` until NULL terminator (hard cap: 65,536 entries).
    asm.mov_imm64(X2, 65_536);
    let env_loop = asm.pos();
    bail_patches.push((asm.cbz_placeholder(X2), true));
    asm.sub_imm(X2, X2, 1);
    asm.ldr_x_uoff(X0, X3, 0);
    asm.add_imm(X3, X3, 8);
    asm.cmp_imm(X0, 0);
    asm.b_cond_to(CC_NE, env_loop)?;

    // 4. Walk `auxv` `(a_type, a_val)` pairs (hard cap: 512) for `AT_HWCAP (16)` and/or `AT_SYSINFO_EHDR (33)`.
    asm.movz(X4, 0, 0); // ehdr
    asm.movz(X5, 0, 0); // cpu_features
    asm.movz(X2, 512, 0);
    let mut aux_done_patches: Vec<(usize, bool)> = Vec::new();
    let aux_loop = asm.pos();
    aux_done_patches.push((asm.cbz_placeholder(X2), true));
    asm.sub_imm(X2, X2, 1);
    asm.ldr_x_uoff(X0, X3, 0); // a_type
    asm.ldr_x_uoff(X1, X3, 8); // a_val
    asm.add_imm(X3, X3, 16);
    aux_done_patches.push((asm.cbz_placeholder(X0), true)); // AT_NULL
    if need_cpu_features {
        asm.cmp_imm(X0, 16); // AT_HWCAP
        let not_hwcap_p = asm.b_cond_placeholder(CC_NE);
        asm.movz(X5, SC_CPU_FEAT_PROBED as u16, 0);
        asm.movz(X16, (SC_CPU_FEAT_PROBED | SC_CPU_FEAT_SHA256) as u16, 0);
        asm.tst_bit(X1, 6); // HWCAP_SHA2 = 1 << 6
        asm.csel_x(X5, X16, X5, CC_NE);
        let after_hwcap = asm.pos();
        asm.patch_b_cond(not_hwcap_p, after_hwcap)?;
    }
    if need_vdso {
        asm.cmp_imm(X0, 33); // AT_SYSINFO_EHDR
        asm.csel_x(X4, X1, X4, CC_EQ);
    }
    asm.b_to(aux_loop)?;

    let aux_done_pos = asm.pos();
    a64_patch_branch_list(asm, &aux_done_patches, aux_done_pos)?;
    if need_cpu_features {
        if test_force_sha256_scalar_fallback() {
            asm.and_low_bits(X5, X5, 1);
        }
        asm.str_x_uoff(X5, X28_META, SC_CPU_FEATURES_OFF as u32);
    }
    if !need_vdso {
        let done_pos = asm.pos();
        return a64_patch_branch_list(asm, &bail_patches, done_pos);
    }
    bail_patches.push((asm.cbz_placeholder(X4), true));

    // 5. Validate `Elf64_Ehdr` at `X4`: magic `\x7fELF`, ELFCLASS64 (2), ELFDATA2LSB (1),
    //    `e_phentsize == 56`, `1 <= e_phnum <= 64`, `64 <= e_phoff`, `e_phoff + e_phnum*56 <= 4096`.
    asm.ldr_w_uoff(X0, X4, 0);
    asm.mov_imm64(X16, 0x464C_457F);
    asm.cmp_x(X0, X16);
    bail_patches.push((asm.b_cond_placeholder(CC_NE), true));
    asm.ldrh_uoff(X0, X4, 4);
    asm.movz(X16, 0x0102, 0);
    asm.cmp_x(X0, X16);
    bail_patches.push((asm.b_cond_placeholder(CC_NE), true));
    asm.ldr_x_uoff(X3, X4, 32); // e_phoff
    asm.cmp_imm(X3, 64);
    bail_patches.push((asm.b_cond_placeholder(CC_LO), true));
    asm.ldrh_uoff(X0, X4, 54); // e_phentsize
    asm.cmp_imm(X0, 56);
    bail_patches.push((asm.b_cond_placeholder(CC_NE), true));
    asm.ldrh_uoff(X2, X4, 56); // e_phnum
    bail_patches.push((asm.cbz_placeholder(X2), true));
    asm.cmp_imm(X2, 64);
    bail_patches.push((asm.b_cond_placeholder(CC_HI), true));
    asm.movz(X16, 56, 0);
    asm.mul_x(X0, X2, X16);
    asm.adds_x(X0, X0, X3);
    bail_patches.push((asm.b_cond_placeholder(CC_HS), true)); // overflow
    asm.movz(X16, 4096, 0);
    asm.cmp_x(X0, X16);
    bail_patches.push((asm.b_cond_placeholder(CC_HI), true));

    // 6. Scan `Elf64_Phdr` entries (`X3 = ehdr + e_phoff`) for `PT_LOAD (1)` and `PT_DYNAMIC (2)`.
    //    `X5 = load_bias`, `X6 = img_len`, `X8 = pt_dyn_off`, `X9 = flags (bit0=load, bit1=dyn)`.
    asm.add_x(X3, X3, X4);
    asm.movz(X5, 0, 0);
    asm.movz(X6, 0, 0);
    asm.movz(X8, 0, 0);
    asm.movz(X9, 0, 0);
    let phdr_loop = asm.pos();
    asm.ldr_w_uoff(X0, X3, 0); // p_type
    asm.cmp_imm(X0, 1); // PT_LOAD
    let check_dyn_p = asm.b_cond_placeholder(CC_NE);
    // PT_LOAD:
    asm.ldr_x_uoff(X0, X3, 8); // p_offset
    asm.ldr_x_uoff(X1, X3, 40); // p_memsz
    asm.adds_x(X1, X1, X0); // seg_end = p_offset + p_memsz
    bail_patches.push((asm.b_cond_placeholder(CC_HS), true));
    asm.mov_imm64(X16, 0x10_0000);
    asm.cmp_x(X1, X16);
    bail_patches.push((asm.b_cond_placeholder(CC_HI), true));
    asm.cmp_x(X1, X6);
    asm.csel_x(X6, X1, X6, CC_HI);
    asm.tst_bit(X9, 0);
    let load_already_p = asm.b_cond_placeholder(CC_NE);
    asm.orr_x_imm_bit(X9, X9, 0);
    asm.add_x(X5, X4, X0); // ehdr + p_offset
    asm.ldr_x_uoff(X1, X3, 16); // p_vaddr
    asm.sub_x(X5, X5, X1); // load_bias = ehdr + p_offset - p_vaddr
    let after_load_p = asm.b_placeholder();

    let check_dyn_pos = asm.pos();
    asm.patch_b_cond(check_dyn_p, check_dyn_pos)?;
    asm.cmp_imm(X0, 2); // PT_DYNAMIC
    let not_dyn_p = asm.b_cond_placeholder(CC_NE);
    asm.orr_x_imm_bit(X9, X9, 1);
    asm.ldr_x_uoff(X8, X3, 8); // p_offset

    let phdr_next_pos = asm.pos();
    asm.patch_b_cond(load_already_p, phdr_next_pos)?;
    asm.patch_b(after_load_p, phdr_next_pos)?;
    asm.patch_b_cond(not_dyn_p, phdr_next_pos)?;
    asm.add_imm(X3, X3, 56);
    asm.sub_imm(X2, X2, 1);
    asm.cmp_imm(X2, 0);
    asm.b_cond_to(CC_NE, phdr_loop)?;

    // Require both PT_LOAD and PT_DYNAMIC, `img_len >= 64`, and compute `X6 = ehdr_end`.
    asm.cmp_imm(X9, 3);
    bail_patches.push((asm.b_cond_placeholder(CC_NE), true));
    asm.cmp_imm(X6, 64);
    bail_patches.push((asm.b_cond_placeholder(CC_LO), true));
    asm.adds_x(X6, X6, X4); // X6 = ehdr + img_len (ehdr_end)
    bail_patches.push((asm.b_cond_placeholder(CC_HS), true));
    asm.mov_imm64(X16, 0x10_0000);
    asm.cmp_x(X8, X16);
    bail_patches.push((asm.b_cond_placeholder(CC_HS), true));
    asm.add_x(X8, X8, X4); // dyn_ptr = ehdr + pt_dyn_off
    asm.cmp_x(X8, X6);
    bail_patches.push((asm.b_cond_placeholder(CC_HS), true));

    // 7. Scan `PT_DYNAMIC` entries (hard cap: 128) for `DT_STRTAB (5)`, `DT_SYMTAB (6)`,
    //    `DT_HASH (4)`, `DT_GNU_HASH (0x6ffffef5)`, and verify `DT_SYMENT (11) == 24` if present.
    //    `X9 = strtab`, `X10 = symtab`, `X11 = dt_hash`, `X12 = dt_gnu_hash`.
    asm.movz(X9, 0, 0);
    asm.movz(X10, 0, 0);
    asm.movz(X11, 0, 0);
    asm.movz(X12, 0, 0);
    asm.movz(X2, 128, 0);
    asm.mov_imm64(X17, 0x6FFF_FEF5); // DT_GNU_HASH
    let dyn_loop = asm.pos();
    asm.add_imm(X0, X8, 16);
    asm.cmp_x(X0, X8);
    bail_patches.push((asm.b_cond_placeholder(CC_LO), true));
    asm.cmp_x(X0, X6);
    bail_patches.push((asm.b_cond_placeholder(CC_HI), true));
    asm.ldr_x_uoff(X0, X8, 0); // d_tag
    asm.ldr_x_uoff(X1, X8, 8); // d_val
    asm.add_imm(X8, X8, 16);
    let dyn_done_p = asm.cbz_placeholder(X0); // DT_NULL

    asm.cmp_imm(X0, 5); // DT_STRTAB
    asm.csel_x(X9, X1, X9, CC_EQ);
    asm.cmp_imm(X0, 6); // DT_SYMTAB
    asm.csel_x(X10, X1, X10, CC_EQ);
    asm.cmp_imm(X0, 4); // DT_HASH
    asm.csel_x(X11, X1, X11, CC_EQ);
    asm.cmp_x(X0, X17); // DT_GNU_HASH
    asm.csel_x(X12, X1, X12, CC_EQ);
    asm.cmp_imm(X0, 11); // DT_SYMENT
    let not_syment_p = asm.b_cond_placeholder(CC_NE);
    asm.cmp_imm(X1, 24);
    bail_patches.push((asm.b_cond_placeholder(CC_NE), true));
    let not_syment_pos = asm.pos();
    asm.patch_b_cond(not_syment_p, not_syment_pos)?;

    asm.sub_imm(X2, X2, 1);
    asm.cmp_imm(X2, 0);
    asm.b_cond_to(CC_NE, dyn_loop)?;

    let dyn_done_pos = asm.pos();
    asm.patch_b_cond(dyn_done_p, dyn_done_pos)?;

    // Require non-zero DT_STRTAB and DT_SYMTAB and normalize both into `[ehdr, ehdr_end)`.
    bail_patches.push((asm.cbz_placeholder(X9), true));
    bail_patches.push((asm.cbz_placeholder(X10), true));
    emit_a64_vdso_normalize_ptr(asm, X9, &mut bail_patches)?;
    emit_a64_vdso_normalize_ptr(asm, X10, &mut bail_patches)?;

    // 8. Derive `nsyms` (`X13`) from `DT_HASH` (`X11`) or fallback `DT_GNU_HASH` (`X12`).
    let try_gnu_hash_p = asm.cbz_placeholder(X11);
    emit_a64_vdso_normalize_ptr(asm, X11, &mut bail_patches)?;
    asm.add_imm(X0, X11, 8);
    asm.cmp_x(X0, X11);
    bail_patches.push((asm.b_cond_placeholder(CC_LO), true));
    asm.cmp_x(X0, X6);
    bail_patches.push((asm.b_cond_placeholder(CC_HI), true));
    asm.ldr_w_uoff(X13, X11, 4); // nchain
    let have_nsyms_from_sysv_p = asm.b_placeholder();

    let try_gnu_hash_pos = asm.pos();
    asm.patch_b_cond(try_gnu_hash_p, try_gnu_hash_pos)?;
    bail_patches.push((asm.cbz_placeholder(X12), true));
    emit_a64_vdso_normalize_ptr(asm, X12, &mut bail_patches)?;
    asm.add_imm(X0, X12, 16);
    asm.cmp_x(X0, X12);
    bail_patches.push((asm.b_cond_placeholder(CC_LO), true));
    asm.cmp_x(X0, X6);
    bail_patches.push((asm.b_cond_placeholder(CC_HI), true));
    asm.ldr_w_uoff(X0, X12, 0); // nbuckets
    asm.ldr_w_uoff(X1, X12, 4); // symoffset
    asm.ldr_w_uoff(X14, X12, 8); // bloom_size
    bail_patches.push((asm.cbz_w_placeholder(X0), true));
    asm.movz(X16, 4096, 0);
    asm.cmp_x(X0, X16);
    bail_patches.push((asm.b_cond_placeholder(CC_HI), true));
    asm.cmp_x(X1, X16);
    bail_patches.push((asm.b_cond_placeholder(CC_HI), true));
    asm.cmp_x(X14, X16);
    bail_patches.push((asm.b_cond_placeholder(CC_HI), true));
    // `X3 = buckets_ptr = X12 + 16 + bloom_size * 8`; `X8 = chains_ptr = X3 + nbuckets * 4`.
    asm.add_imm(X3, X12, 16);
    asm.add_x_lsl(X3, X3, X14, 3);
    asm.cmp_x(X3, X12);
    bail_patches.push((asm.b_cond_placeholder(CC_LO), true));
    asm.add_x_lsl(X8, X3, X0, 2);
    asm.cmp_x(X8, X3);
    bail_patches.push((asm.b_cond_placeholder(CC_LO), true));
    asm.cmp_x(X8, X6);
    bail_patches.push((asm.b_cond_placeholder(CC_HI), true));
    // Find `max_sym` (`X13`) across `buckets[0..nbuckets]`.
    asm.movz(X13, 0, 0);
    asm.mov_x(X2, X0);
    let gh_bucket_loop = asm.pos();
    asm.ldr_w_uoff(X15, X3, 0);
    asm.add_imm(X3, X3, 4);
    asm.cmp_x(X15, X13);
    asm.csel_x(X13, X15, X13, CC_HI);
    asm.sub_imm(X2, X2, 1);
    asm.cmp_imm(X2, 0);
    asm.b_cond_to(CC_NE, gh_bucket_loop)?;
    // Require `symoffset <= max_sym < 4096`.
    asm.cmp_x(X13, X1);
    bail_patches.push((asm.b_cond_placeholder(CC_LO), true));
    asm.movz(X16, 4096, 0);
    asm.cmp_x(X13, X16);
    bail_patches.push((asm.b_cond_placeholder(CC_HS), true));
    // Walk GNU hash chain from `max_sym` until stop bit `(chain_word & 1) != 0`.
    asm.sub_x(X15, X13, X1);
    asm.add_x_lsl(X8, X8, X15, 2);
    let gh_chain_loop = asm.pos();
    asm.add_imm(X0, X8, 4);
    asm.cmp_x(X0, X8);
    bail_patches.push((asm.b_cond_placeholder(CC_LO), true));
    asm.cmp_x(X0, X6);
    bail_patches.push((asm.b_cond_placeholder(CC_HI), true));
    asm.ldr_w_uoff(X0, X8, 0);
    asm.add_imm(X8, X8, 4);
    asm.add_imm(X13, X13, 1);
    asm.tst_bit(X0, 0);
    let have_nsyms_from_gnu_p = asm.b_cond_placeholder(CC_NE);
    asm.movz(X16, 4096, 0);
    asm.cmp_x(X13, X16);
    asm.b_cond_to(CC_LO, gh_chain_loop)?;

    let have_nsyms_pos = asm.pos();
    asm.patch_b(have_nsyms_from_sysv_p, have_nsyms_pos)?;
    asm.patch_b_cond(have_nsyms_from_gnu_p, have_nsyms_pos)?;
    // Validate `1 <= nsyms` and clamp `nsyms <= 4096`.
    bail_patches.push((asm.cbz_placeholder(X13), true));
    asm.movz(X16, 4096, 0);
    asm.cmp_x(X13, X16);
    asm.csel_x(X13, X16, X13, CC_HI);

    // 9. Scan `.dynsym` (`X3 = X10`, `X2 = nsyms`, 24 bytes each) for `"__kernel_clock_gettime\0"`.
    asm.mov_x(X3, X10);
    asm.mov_x(X2, X13);
    let sym_loop = asm.pos();
    asm.add_imm(X0, X3, 24);
    asm.cmp_x(X0, X3);
    bail_patches.push((asm.b_cond_placeholder(CC_LO), true));
    asm.cmp_x(X0, X6);
    bail_patches.push((asm.b_cond_placeholder(CC_HI), true));

    let mut next_patches: Vec<(usize, bool)> = Vec::new();
    // Require `st_shndx != 0`, `ELF64_ST_TYPE(st_info) == STT_FUNC (2)`, and `st_value != 0`.
    asm.ldrh_uoff(X0, X3, 6); // st_shndx
    next_patches.push((asm.cbz_placeholder(X0), true));
    asm.ldrb_uoff(X0, X3, 4); // st_info
    asm.and_low_bits(X0, X0, 4); // st_info & 0x0F
    asm.cmp_imm(X0, 2); // STT_FUNC
    next_patches.push((asm.b_cond_placeholder(CC_NE), true));
    asm.ldr_x_uoff(X15, X3, 8); // st_value
    next_patches.push((asm.cbz_placeholder(X15), true));

    // `X14 = strtab + st_name`; require `[X14 .. X14 + 23)` within `[X9, ehdr_end)`.
    asm.ldr_w_uoff(X0, X3, 0); // st_name (zero-extended)
    asm.add_x(X14, X9, X0);
    asm.cmp_x(X14, X9);
    next_patches.push((asm.b_cond_placeholder(CC_LO), true));
    asm.add_imm(X0, X14, 23);
    asm.cmp_x(X0, X14);
    next_patches.push((asm.b_cond_placeholder(CC_LO), true));
    asm.cmp_x(X0, X6);
    next_patches.push((asm.b_cond_placeholder(CC_HI), true));

    // Exact 23-byte comparison against `"__kernel_clock_gettime\0"`.
    asm.ldr_x_uoff(X0, X14, 0);
    asm.mov_imm64(X16, u64::from_le_bytes(*b"__kernel"));
    asm.cmp_x(X0, X16);
    next_patches.push((asm.b_cond_placeholder(CC_NE), true));
    asm.ldr_x_uoff(X0, X14, 8);
    asm.mov_imm64(X16, u64::from_le_bytes(*b"_clock_g"));
    asm.cmp_x(X0, X16);
    next_patches.push((asm.b_cond_placeholder(CC_NE), true));
    asm.ldr_w_uoff(X0, X14, 16);
    asm.mov_imm64(X16, u64::from(u32::from_le_bytes(*b"etti")));
    asm.cmp_x(X0, X16);
    next_patches.push((asm.b_cond_placeholder(CC_NE), true));
    asm.ldrh_uoff(X0, X14, 20);
    asm.movz(X16, u16::from_le_bytes(*b"me"), 0);
    asm.cmp_x(X0, X16);
    next_patches.push((asm.b_cond_placeholder(CC_NE), true));
    asm.ldrb_uoff(X0, X14, 22);
    next_patches.push((asm.cbnz_placeholder(X0), true));

    // Matched! Normalize symbol address into `[ehdr, ehdr_end)` and cache in `X28_META`.
    emit_a64_vdso_normalize_ptr(asm, X15, &mut bail_patches)?;
    asm.str_x_uoff(X15, X28_META, SC_VDSO_CLOCK_GETTIME_OFF as u32);
    bail_patches.push((asm.b_placeholder(), false));

    let sym_next_pos = asm.pos();
    a64_patch_branch_list(asm, &next_patches, sym_next_pos)?;
    asm.add_imm(X3, X3, 24);
    asm.sub_imm(X2, X2, 1);
    asm.cmp_imm(X2, 0);
    asm.b_cond_to(CC_NE, sym_loop)?;

    let done_pos = asm.pos();
    a64_patch_branch_list(asm, &bail_patches, done_pos)
}

fn emit_a64_resolve_vdso_clock_gettime(asm: &mut Arm64Asm) -> Result<(), AotError> {
    emit_a64_resolve_startup_auxv(asm, true, false)
}

/// Test-only helper emitting an AAPCS64 C-ABI probe function:
/// `uint64_t resolve_vdso_probe(void *meta_page_4k, void *init_sp)`
/// wrapping the exact production [`emit_a64_resolve_vdso_clock_gettime`] machine code.
#[cfg(test)]
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn test_build_aarch64_vdso_resolver_probe() -> Result<Vec<u8>, AotError> {
    let mut asm = Arm64Asm::with_capacity(1024);
    asm.stp_pre(X28_META, X30_LR, SP, -16);
    asm.mov_x(X28_META, X0);
    asm.str_x_uoff(X1, X28_META, SC_INIT_RSP_OFF as u32);
    asm.str_x_uoff(XZR, X28_META, SC_VDSO_CLOCK_GETTIME_OFF as u32);
    emit_a64_resolve_vdso_clock_gettime(&mut asm)?;
    asm.ldr_x_uoff(X0, X28_META, SC_VDSO_CLOCK_GETTIME_OFF as u32);
    asm.ldp_post(X28_META, X30_LR, SP, 16);
    asm.ret();
    Ok(asm.code)
}

/// Test-only helper emitting an AAPCS64 C-ABI probe function:
/// `uint64_t resolve_cpu_features_probe(void *meta_page_4k, void *init_sp)`
/// wrapping the exact production [`emit_a64_resolve_startup_auxv`] `AT_HWCAP` code.
#[cfg(test)]
#[cfg_attr(
    not(all(target_os = "linux", target_arch = "aarch64")),
    allow(dead_code)
)]
pub(crate) fn test_build_aarch64_cpu_features_probe() -> Result<Vec<u8>, AotError> {
    let mut asm = Arm64Asm::with_capacity(512);
    asm.stp_pre(X28_META, X30_LR, SP, -16);
    asm.mov_x(X28_META, X0);
    asm.str_x_uoff(X1, X28_META, SC_INIT_RSP_OFF as u32);
    asm.str_x_uoff(XZR, X28_META, SC_CPU_FEATURES_OFF as u32);
    emit_a64_resolve_startup_auxv(&mut asm, false, true)?;
    asm.ldr_x_uoff(X0, X28_META, SC_CPU_FEATURES_OFF as u32);
    asm.ldp_post(X28_META, X30_LR, SP, 16);
    asm.ret();
    Ok(asm.code)
}

/// Appends the 16-byte-aligned 256-byte `SHA256_K` constant table to `rodata` and returns its
/// relative byte offset inside `rodata`.
fn append_sha256_k_table(rodata: &mut Vec<u8>) -> usize {
    while (rodata.len() & 15) != 0 {
        rodata.push(0);
    }
    let rel = rodata.len();
    for &k in &SHA256_K {
        rodata.extend_from_slice(&k.to_le_bytes());
    }
    rel
}

/// Emits a lowered `AArch64` SHA-256 block compression function with:
/// - Exact Rul `x27` depth + stack-unit budget accounting (`func_frame_units`),
/// - Exact upfront `OOB (71)` bounds checks on `r_h` and `r_w`,
/// - Runtime feature dispatch (`AT_HWCAP` `HWCAP_SHA2` on Linux ELF64; baseline ARMv8.2+ SHA2
///   on Apple Silicon macOS Darwin),
/// - Hardware `ARMv8 Crypto` fast path (`sha256h`, `sha256h2`, `sha256su0`, `sha256su1`) using
///   strictly caller-saved vector registers `v0..v7` and `v16..v18` (zero `v8..v15` clobbers), and
/// - Compact 64-round scalar loop fallback sharing the 256-byte `SHA256_K` rodata table.
#[expect(
    clippy::too_many_lines,
    reason = "self-contained AArch64 ARMv8 Crypto fast path and compact scalar loop fallback"
)]
fn emit_a64_sha256_compress_func(
    asm: &mut Arm64Asm,
    unit_nodes: &[NodeFrame],
    plan: Sha256CompressPlan,
    patches: &mut A64PatchLists,
    static_arm_sha2: bool,
) -> Result<(), AotError> {
    let fn_frame_units = func_frame_units(unit_nodes.len());
    let budget_delta_u32: u32 = (1u32 << 22) | fn_frame_units;

    // 1. Exact Rul packed depth + stack-unit budget check.
    emit_a64_budget_sub_check(asm, budget_delta_u32, patches);

    // 2. Upfront bounds checks matching Tier 0 OOB trap (`exit(71)`).
    let h_req = plan
        .h_base
        .checked_add(8)
        .ok_or(AotError::UnsupportedGraph("SHA-256 H offset overflow"))?;
    let w_req = plan
        .w_base
        .checked_add(16)
        .ok_or(AotError::UnsupportedGraph("SHA-256 W offset overflow"))?;

    let emit_len_check =
        |asm: &mut Arm64Asm, slot: usize, req: u64, patches: &mut A64PatchLists| {
            asm.ldr_x_uoff(X9, X28_META, sc_region_off(slot, 8) as u32);
            if req <= 4095 {
                asm.cmp_imm(X9, req as u16);
            } else {
                asm.mov_imm64(X16, req);
                asm.cmp_x(X9, X16);
            }
            let oob_p = asm.b_cond_placeholder(CC_LO);
            patches
                .stub_patches
                .push((oob_p, A64StubKind::ExitOob71, true));
        };

    if plan.h_slot == plan.w_slot {
        emit_len_check(asm, plan.h_slot, h_req.max(w_req), patches);
    } else {
        emit_len_check(asm, plan.h_slot, h_req, patches);
        emit_len_check(asm, plan.w_slot, w_req, patches);
    }

    // Compute `X0 = &H[0]`, `X1 = &W[0]`, `X2 = &SHA256_K[0]`.
    asm.ldr_x_uoff(X0, X28_META, sc_region_off(plan.h_slot, 0) as u32);
    if plan.h_base > 0 {
        let h_bytes = plan
            .h_base
            .checked_mul(8)
            .ok_or(AotError::UnsupportedGraph("SHA-256 H byte offset overflow"))?;
        if h_bytes <= 4095 {
            asm.add_imm(X0, X0, h_bytes as u16);
        } else {
            asm.mov_imm64(X16, h_bytes);
            asm.add_x(X0, X0, X16);
        }
    }
    asm.ldr_x_uoff(X1, X28_META, sc_region_off(plan.w_slot, 0) as u32);
    if plan.w_base > 0 {
        let w_bytes = plan
            .w_base
            .checked_mul(8)
            .ok_or(AotError::UnsupportedGraph("SHA-256 W byte offset overflow"))?;
        if w_bytes <= 4095 {
            asm.add_imm(X1, X1, w_bytes as u16);
        } else {
            asm.mov_imm64(X16, w_bytes);
            asm.add_x(X1, X1, X16);
        }
    }
    let adrp_k = asm.adrp_add_placeholder(X2);
    patches.sha256_k_adrp_patches.push(adrp_k);

    let direct_hw = static_arm_sha2 && !test_force_sha256_scalar_fallback();
    // 3. Runtime hardware SHA2 feature dispatch (omitted when `arm_sha2` is guaranteed statically).
    let fallback_p = if direct_hw {
        None
    } else {
        if asm.is_macos {
            // Apple Silicon (`arm64` Darwin) guarantees ARMv8.2+ SHA2 Crypto extensions.
            let feat = if test_force_sha256_scalar_fallback() {
                SC_CPU_FEAT_PROBED as u16
            } else {
                (SC_CPU_FEAT_PROBED | SC_CPU_FEAT_SHA256) as u16
            };
            asm.movz(X9, feat, 0);
        } else {
            asm.ldr_x_uoff(X9, X28_META, SC_CPU_FEATURES_OFF as u32);
            if test_force_sha256_scalar_fallback() {
                asm.and_low_bits(X9, X9, 1);
            }
        }
        asm.tst_bit(X9, 1); // SC_CPU_FEAT_SHA256
        Some(asm.b_cond_placeholder(CC_EQ))
    };

    // 4. Hardware `ARMv8 Crypto` fast path.
    //    Uses ONLY caller-saved vector registers `v0..v7` and `v16..v18` (zero `v8..v15` touches):
    //      v0 = ABCD, v1 = EFGH, v2 = ABCD_SAVE, v3 = EFGH_SAVE,
    //      v4..v7 = W0..W3, v16 = WK, v17 = TMP_ABCD, v18 = K_VEC.
    for i in 0..4u32 {
        asm.ldr_w_uoff(X9, X0, i * 8);
        asm.ins_vs_w(0, i as u8, X9);
    }
    for i in 0..4u32 {
        asm.ldr_w_uoff(X9, X0, (4 + i) * 8);
        asm.ins_vs_w(1, i as u8, X9);
    }
    asm.mov_v16b(2, 0);
    asm.mov_v16b(3, 1);

    // Load all 16 message words `W[0..16]` BEFORE any write to `H[0..8]` (exact aliasing parity).
    for g in 0..4u32 {
        let vreg = (4 + g) as u8;
        for j in 0..4u32 {
            asm.ldr_w_uoff(X9, X1, (g * 4 + j) * 8);
            asm.ins_vs_w(vreg, j as u8, X9);
        }
    }

    // 16 groups x 4 rounds = 64 rounds of FIPS 180-4 SHA-256 (`v4..v7` = `W0..W3`).
    for k in 0..16usize {
        let ma = 4u8 + (k & 3) as u8;
        let mb = 4u8 + ((k + 1) & 3) as u8;
        let mc = 4u8 + ((k + 2) & 3) as u8;
        let md = 4u8 + ((k + 3) & 3) as u8;

        asm.ldr_q_uoff(18, X2, (k * 16) as u32); // v18 = K[4k..4k+3]
        asm.add_v4s(16, ma, 18); // v16 = W[4k..4k+3] + K[4k..4k+3]
        asm.mov_v16b(17, 0); // v17 = old ABCD
        asm.sha256h(0, 1, 16); // v0 = new ABCD
        asm.sha256h2(1, 17, 16); // v1 = new EFGH
        if k < 12 {
            asm.sha256su0(ma, mb);
            asm.sha256su1(ma, mc, md);
        }
    }

    // Add initial state modulo 2^32 and store 8 zero-extended `u32 -> i64` words to `H[0..8]`.
    asm.add_v4s(0, 0, 2);
    asm.add_v4s(1, 1, 3);
    for i in 0..4u32 {
        asm.umov_w_vs(X9, 0, i as u8);
        asm.str_x_uoff(X9, X0, i * 8);
    }
    for i in 0..4u32 {
        asm.umov_w_vs(X9, 1, i as u8);
        asm.str_x_uoff(X9, X0, (4 + i) * 8);
    }

    // Shared function epilogue: return 0 in `X0`, restore `X27_BUDGET`, `ret`.
    let epilogue_pos = asm.pos();
    asm.movz(X0, 0, 0);
    asm.mov_imm64(X16, u64::from(budget_delta_u32));
    asm.add_x(X27_BUDGET, X27_BUDGET, X16);
    asm.ret();

    // When `arm_sha2` is statically guaranteed, omit the unreachable scalar fallback loop.
    let Some(fallback_p) = fallback_p else {
        return Ok(());
    };

    // 5. Compact 64-round scalar loop fallback (for Linux AArch64 CPUs without `HWCAP_SHA2`
    //    or `rlfx` shared libraries where `auxv` is unavailable).
    //    Stack frame (304B, 16B-aligned): `[SP+0..256) = u32 W[64]`, `[SP+256..288) = u32 H_init[8]`.
    let fallback_pos = asm.pos();
    asm.patch_b_cond(fallback_p, fallback_pos)?;

    asm.stp_pre(X19, X20, SP, -16);
    asm.stp_pre(X21, X22, SP, -16);
    asm.stp_pre(X23, X24, SP, -16);
    asm.stp_pre(X25, X26, SP, -16);
    asm.sub_sp(304);

    // Copy `W[0..16]` (low 32 bits of `[X1 + i*8]`) into `[SP + i*4]`.
    asm.movz(X10, 0, 0);
    let load_w_loop = asm.pos();
    asm.ldr_w_post8(X9, X1);
    asm.str_w_reg_lsl2(X9, SP, X10);
    asm.add_imm(X10, X10, 1);
    asm.cmp_imm(X10, 16);
    asm.b_cond_to(CC_LO, load_w_loop)?;

    // Expand `W[16..64]` (`X10` is already `16`).
    let expand_w_loop = asm.pos();
    // s0(W[t - 15]) -> W13
    asm.sub_imm(X11, X10, 15);
    asm.ldr_w_reg_lsl2(X12, SP, X11);
    asm.ror_w_imm(X13, X12, 7);
    asm.ror_w_imm(X14, X12, 18);
    asm.eor_w(X13, X13, X14);
    asm.lsr_w_imm(X14, X12, 3);
    asm.eor_w(X13, X13, X14);
    // s1(W[t - 2]) -> W14
    asm.sub_imm(X11, X10, 2);
    asm.ldr_w_reg_lsl2(X12, SP, X11);
    asm.ror_w_imm(X14, X12, 17);
    asm.ror_w_imm(X15, X12, 19);
    asm.eor_w(X14, X14, X15);
    asm.lsr_w_imm(X15, X12, 10);
    asm.eor_w(X14, X14, X15);
    // W[t] = s0 + s1 + W[t - 16] + W[t - 7]
    asm.add_w(X13, X13, X14);
    asm.sub_imm(X11, X10, 16);
    asm.ldr_w_reg_lsl2(X12, SP, X11);
    asm.add_w(X13, X13, X12);
    asm.sub_imm(X11, X10, 7);
    asm.ldr_w_reg_lsl2(X12, SP, X11);
    asm.add_w(X13, X13, X12);
    asm.str_w_reg_lsl2(X13, SP, X10);
    asm.add_imm(X10, X10, 1);
    asm.cmp_imm(X10, 64);
    asm.b_cond_to(CC_LO, expand_w_loop)?;

    // Load `a..h` into `W19..W26` and save `H_init[0..8]` to `[SP + 256..288)`.
    let state_regs: [u8; 8] = [X19, X20, X21, X22, X23, X24, X25, X26];
    for (i, &sreg) in state_regs.iter().enumerate() {
        asm.ldr_w_uoff(sreg, X0, (i * 8) as u32);
        asm.str_w_uoff(sreg, SP, 256 + (i * 4) as u32);
    }

    // 64-round compression loop (`X10 = 0..64`, `X2 = &K[0]`).
    asm.movz(X10, 0, 0);
    let round_loop = asm.pos();
    // BigSigma1(e = W23) -> W11
    asm.ror_w_imm(X11, X23, 6);
    asm.ror_w_imm(X12, X23, 11);
    asm.eor_w(X11, X11, X12);
    asm.ror_w_imm(X12, X23, 25);
    asm.eor_w(X11, X11, X12);
    // Ch(e=W23, f=W24, g=W25) = g ^ (e & (f ^ g)) -> W12
    asm.eor_w(X12, X24, X25);
    asm.and_w(X12, X12, X23);
    asm.eor_w(X12, X12, X25);
    // T1 = BigSigma1 + Ch + h(W26) + K[t] + W[t] -> W11
    asm.add_w(X11, X11, X12);
    asm.add_w(X11, X11, X26);
    asm.ldr_w_reg_lsl2(X12, X2, X10);
    asm.add_w(X11, X11, X12);
    asm.ldr_w_reg_lsl2(X12, SP, X10);
    asm.add_w(X11, X11, X12);
    // BigSigma0(a = W19) -> W12
    asm.ror_w_imm(X12, X19, 2);
    asm.ror_w_imm(X13, X19, 13);
    asm.eor_w(X12, X12, X13);
    asm.ror_w_imm(X13, X19, 22);
    asm.eor_w(X12, X12, X13);
    // Maj(a=W19, b=W20, c=W21) = (a & b) ^ (c & (a ^ b)) -> W13
    asm.and_w(X13, X19, X20);
    asm.eor_w(X14, X19, X20);
    asm.and_w(X14, X14, X21);
    asm.eor_w(X13, X13, X14);
    // T2 = BigSigma0 + Maj -> W12
    asm.add_w(X12, X12, X13);
    // Shift working state `[a,b,c,d,e,f,g,h] = [T1+T2, a, b, c, d+T1, e, f, g]`
    asm.mov_w(X26, X25); // h = g
    asm.mov_w(X25, X24); // g = f
    asm.mov_w(X24, X23); // f = e
    asm.add_w(X23, X22, X11); // e = d + T1
    asm.mov_w(X22, X21); // d = c
    asm.mov_w(X21, X20); // c = b
    asm.mov_w(X20, X19); // b = a
    asm.add_w(X19, X11, X12); // a = T1 + T2
    asm.add_imm(X10, X10, 1);
    asm.cmp_imm(X10, 64);
    asm.b_cond_to(CC_LO, round_loop)?;

    // Add `H_init[0..8]` (32-bit `ADD W` zero-extends into `X`) and store to `[X0 + i*8]`.
    for (i, &sreg) in state_regs.iter().enumerate() {
        asm.ldr_w_uoff(X9, SP, 256 + (i * 4) as u32);
        asm.add_w(sreg, sreg, X9);
        asm.str_x_uoff(sreg, X0, (i * 8) as u32);
    }

    asm.add_sp(304);
    asm.ldp_post(X25, X26, SP, 16);
    asm.ldp_post(X23, X24, SP, 16);
    asm.ldp_post(X21, X22, SP, 16);
    asm.ldp_post(X19, X20, SP, 16);
    asm.b_to(epilogue_pos)
}

/// Emits `SysClockGettime(clock_id)` returning nanoseconds in `X0`.
///
/// On Linux ELF standalone binaries where `AT_SYSINFO_EHDR` resolved `__kernel_clock_gettime`,
/// invokes the vDSO user-space fast path preserving `(x29, x30)` on a 16-byte aligned stack;
/// otherwise falls back to `SYS_clock_gettime (113)` (or Darwin `clock_gettime` on macOS).
fn emit_a64_sys_clock_gettime(
    asm: &mut Arm64Asm,
    clock_id_home: ScHome,
    spill_base: u32,
) -> Result<(), AotError> {
    a64_load_home_gpr(asm, X0, clock_id_home, spill_base);
    asm.cmp_imm(X0, 1);
    let einval_p = asm.b_cond_placeholder(CC_HI);

    asm.addr_uoff(X1, X28_META, A64_SYS_STRUCT_OFF);
    if asm.is_macos {
        asm.stp_pre(X29_FP, X30_LR, SP, -16);
        asm.movz(X9, DARWIN_CLOCK_MONOTONIC, 0);
        asm.cmp_imm(X0, 1);
        asm.csel_x(X0, X9, X0, CC_EQ);
        asm.darwin_call(DarwinSym::ClockGettime);
        asm.sxtw(X0, X0);
        asm.cmp_imm(X0, 0);
        let clk_ok = asm.b_cond_placeholder(CC_GE);
        asm.darwin_call_errno_neg();
        let clk_after = asm.pos();
        asm.patch_b_cond(clk_ok, clk_after)?;
        asm.ldp_post(X29_FP, X30_LR, SP, 16);
    } else {
        asm.ldr_x_uoff(X16, X28_META, SC_VDSO_CLOCK_GETTIME_OFF as u32);
        let fallback_p = asm.cbz_placeholder(X16);
        asm.stp_pre(X29_FP, X30_LR, SP, -16);
        asm.blr(X16);
        asm.sxtw(X0, X0);
        asm.ldp_post(X29_FP, X30_LR, SP, 16);
        let vdso_done_p = asm.b_placeholder();

        let fallback_pos = asm.pos();
        asm.patch_b_cond(fallback_p, fallback_pos)?;
        asm.movz(X8, SYS_CLOCK_GETTIME as u16, 0);
        asm.svc0();

        let check_ret_pos = asm.pos();
        asm.patch_b(vdso_done_p, check_ret_pos)?;
    }
    asm.cmp_imm(X0, 0);
    let err_done_p = asm.b_cond_placeholder(CC_LT);

    asm.ldr_x_uoff(X0, X28_META, A64_SYS_STRUCT_OFF);
    asm.mov_imm64(X9, 1_000_000_000);
    asm.mul_x(X0, X0, X9);
    asm.ldr_x_uoff(X9, X28_META, A64_SYS_STRUCT_OFF + 8);
    asm.add_x(X0, X0, X9);
    let ok_done_p = asm.b_placeholder();

    let einval_pos = asm.pos();
    asm.patch_b_cond(einval_p, einval_pos)?;
    asm.mov_imm64(X0, (-22_i64).cast_unsigned());

    let done_pos = asm.pos();
    asm.patch_b_cond(err_done_p, done_pos)?;
    asm.patch_b(ok_done_p, done_pos)
}

/// Emits `SysExit(code)` clamping `code` to `0..=63` and invoking `SYS_exit_group (94)`.
fn emit_a64_sys_exit_clamped(
    asm: &mut Arm64Asm,
    code_home: ScHome,
    spill_base: u32,
    has_epoll_create: bool,
    patches: &mut A64PatchLists,
) {
    a64_load_home_gpr(asm, X0, code_home, spill_base);
    asm.cmp_imm(X0, 0);
    asm.csel_x(X0, XZR, X0, CC_LT);
    asm.movz(X9, 63, 0);
    asm.cmp_x(X0, X9);
    asm.csel_x(X0, X9, X0, CC_GT);
    if asm.is_macos {
        let bl = asm.bl_placeholder();
        asm.darwin_exit_calls.push(bl);
    } else {
        if has_epoll_create {
            asm.mov_x(X19, X0); // preserve clamped exit code across IoUringFlushAll
            let bl_pos = asm.bl_placeholder();
            patches
                .stub_patches
                .push((bl_pos, A64StubKind::IoUringFlushAll, false));
            asm.mov_x(X0, X19);
        }
        asm.movz(X8, SYS_EXIT_GROUP as u16, 0);
        asm.svc0();
    }
}

/// Emits `SysSocket(domain, sock_type, flags)` via `SYS_socket (198)` with VFD allocation.
fn emit_a64_sys_socket(
    asm: &mut Arm64Asm,
    domain_home: ScHome,
    type_home: ScHome,
    flags_home: ScHome,
    spill_base: u32,
) -> Result<(), AotError> {
    a64_load_home_gpr(asm, X16, domain_home, spill_base);
    asm.str_x_uoff(X16, X28_META, A64_SYS_ARG0_OFF);
    a64_load_home_gpr(asm, X16, type_home, spill_base);
    asm.str_x_uoff(X16, X28_META, A64_SYS_ARG1_OFF);
    a64_load_home_gpr(asm, X16, flags_home, spill_base);
    asm.str_x_uoff(X16, X28_META, A64_SYS_ARG2_OFF);

    emit_a64_save_callee_to_x28(asm);

    let mut eafnosupport_patches: Vec<(usize, bool)> = Vec::new();
    let mut einval_patches: Vec<(usize, bool)> = Vec::new();
    let mut emfile_patches: Vec<(usize, bool)> = Vec::new();

    // 1. domain in {2 (AF_INET), 10 (AF_INET6)} -> else -97 (-EAFNOSUPPORT).
    asm.ldr_x_uoff(X20, X28_META, A64_SYS_ARG0_OFF);
    asm.cmp_imm(X20, 2);
    let dom_ok_p = asm.b_cond_placeholder(CC_EQ);
    asm.cmp_imm(X20, 10);
    eafnosupport_patches.push((asm.b_cond_placeholder(CC_NE), true));
    let dom_ok_pos = asm.pos();
    asm.patch_b_cond(dom_ok_p, dom_ok_pos)?;

    // 2. flags subset of ALLOWED_SOCK_FLAGS.
    asm.ldr_x_uoff(X22, X28_META, A64_SYS_ARG2_OFF);
    asm.mov_imm64(X9, (!ALLOWED_SOCK_FLAGS).cast_unsigned());
    asm.tst_x(X22, X9);
    einval_patches.push((asm.b_cond_placeholder(CC_NE), true));

    // 3. base_type = sock_type & !ALLOWED_SOCK_FLAGS in {1, 2}.
    asm.ldr_x_uoff(X21, X28_META, A64_SYS_ARG1_OFF);
    asm.and_x(X19, X21, X9);
    asm.cmp_imm(X19, 1);
    let type_ok_p = asm.b_cond_placeholder(CC_EQ);
    asm.cmp_imm(X19, 2);
    einval_patches.push((asm.b_cond_placeholder(CC_NE), true));
    let type_ok_pos = asm.pos();
    asm.patch_b_cond(type_ok_p, type_ok_pos)?;

    // 4. Claim VFD slot in X24.
    emit_a64_vfd_alloc_slot_x24(asm, &mut emfile_patches)?;

    // 5. Create OS socket (`_socket` + `_fcntl` + `SO_NOSIGPIPE` on macOS, `SYS_socket` on Linux).
    let mut release_fail_patches: Vec<(usize, bool)> = Vec::new();
    if asm.is_macos {
        asm.movz(X9, DARWIN_AF_INET6, 0);
        asm.cmp_imm(X20, 10);
        asm.csel_x(X0, X9, X20, CC_EQ);
        asm.mov_x(X1, X19); // base_type = 1 (STREAM) or 2 (DGRAM)
        asm.movz(X2, 0, 0);
        asm.darwin_call(DarwinSym::Socket);
        asm.sxtw(X0, X0);
        asm.cmp_imm(X0, 0);
        let sock_ok = asm.b_cond_placeholder(CC_GE);
        asm.darwin_call_errno_neg();
        release_fail_patches.push((asm.b_placeholder(), false));
        let sock_ok_pos = asm.pos();
        asm.patch_b_cond(sock_ok, sock_ok_pos)?;

        emit_a64_relocate_os_fd_ge3(asm, &mut release_fail_patches)?;
        asm.mov_x(X25, X0); // save os_fd

        // Apply FD_CLOEXEC.
        asm.movz(X9, DARWIN_FD_CLOEXEC, 0);
        asm.darwin_fcntl_variadic(X25, DARWIN_F_SETFD, X9);

        // Apply O_NONBLOCK when requested in `sock_type | flags` (bit 11 = 0x800).
        asm.orr_x(X9, X21, X22);
        asm.tst_bit(X9, 11);
        let skip_nb = asm.b_cond_placeholder(CC_EQ);
        asm.movz(X9, DARWIN_O_NONBLOCK as u16, 0);
        asm.darwin_fcntl_variadic(X25, DARWIN_F_SETFL, X9);
        let skip_nb_pos = asm.pos();
        asm.patch_b_cond(skip_nb, skip_nb_pos)?;

        // Apply SO_NOSIGPIPE = 1 so writes to broken peers return -EPIPE instead of SIGPIPE.
        asm.movz(X9, 1, 0);
        asm.addr_uoff(X3, X28_META, A64_NET_SCRATCH_OFF);
        asm.str_w_uoff(X9, X3, 0);
        asm.mov_x(X0, X25);
        asm.movz(X1, DARWIN_SOL_SOCKET, 0);
        asm.movz(X2, DARWIN_SO_NOSIGPIPE, 0);
        asm.movz(X4, 4, 0);
        asm.darwin_call(DarwinSym::Setsockopt);

        asm.mov_x(X0, X25);
    } else {
        asm.mov_x(X0, X20);
        asm.orr_x(X1, X21, X22);
        asm.mov_imm64(X9, SYS_SOCK_CLOEXEC.cast_unsigned());
        asm.orr_x(X1, X1, X9);
        asm.movz(X2, 0, 0);
        asm.movz(X8, SYS_SOCKET as u16, 0);
        asm.svc0();

        asm.cmp_imm(X0, 0);
        release_fail_patches.push((asm.b_cond_placeholder(CC_LT), true));
        emit_a64_relocate_os_fd_ge3(asm, &mut release_fail_patches)?;
    }

    // tag_flags = SOCKET | CAN_READ | CAN_WRITE | (IPV6 if domain == 10) | (DGRAM if base_type == 2)
    asm.movz(
        X9,
        (A64_VFD_KIND_SOCKET | A64_VFD_CAN_READ | A64_VFD_CAN_WRITE) as u16,
        0,
    );
    asm.cmp_imm(X20, 10);
    asm.b_cond_insns(CC_NE, 2);
    asm.orr_x_imm_bit(X9, X9, 6); // IPV6 = 0x40
    asm.cmp_imm(X19, 2);
    asm.b_cond_insns(CC_NE, 2);
    asm.orr_x_imm_bit(X9, X9, 7); // DGRAM = 0x80

    emit_a64_vfd_publish_x24(asm, X0, X9);
    asm.mov_x(X0, X24);
    let mut done_patches = vec![(asm.b_placeholder(), false)];

    let release_fail_pos = asm.pos();
    a64_patch_branch_list(asm, &release_fail_patches, release_fail_pos)?;
    emit_a64_vfd_release_x24(asm);
    done_patches.push((asm.b_placeholder(), false));

    emit_a64_error_stubs(
        asm,
        &[
            (&eafnosupport_patches, -97),
            (&einval_patches, -22),
            (&emfile_patches, -24),
        ],
        &mut done_patches,
    )?;

    let done_pos = asm.pos();
    a64_patch_branch_list(asm, &done_patches, done_pos)?;
    emit_a64_restore_callee_from_x28(asm);
    Ok(())
}

/// Shared body for `SysSetsockopt(fd, opt_kind, val)` via `SYS_setsockopt (208)`.
fn emit_a64_sys_setsockopt_body(asm: &mut Arm64Asm, has_vfd_table: bool) -> Result<(), AotError> {
    emit_a64_save_callee_to_x28(asm);

    let mut ebadf_patches: Vec<(usize, bool)> = Vec::new();
    let mut enotsock_patches: Vec<(usize, bool)> = Vec::new();
    let mut enoprotoopt_patches: Vec<(usize, bool)> = Vec::new();
    let mut eopnotsupp_patches: Vec<(usize, bool)> = Vec::new();
    let mut done_patches: Vec<(usize, bool)> = Vec::new();

    asm.ldr_x_uoff(X22, X28_META, A64_SYS_ARG0_OFF);
    emit_a64_resolve_socket_vfd(
        asm,
        has_vfd_table,
        &mut ebadf_patches,
        &mut enotsock_patches,
    );
    if has_vfd_table {
        asm.mov_x(X21, X9); // save tag_flags
        asm.ldr_x_uoff(X10, X28_META, A64_SYS_ARG1_OFF); // opt_kind

        asm.cmp_imm(X10, 1);
        let check_nodelay_p = asm.b_cond_placeholder(CC_NE);
        if asm.is_macos {
            asm.movz(X1, DARWIN_SOL_SOCKET, 0);
            asm.movz(X2, DARWIN_SO_REUSEADDR, 0);
        } else {
            asm.movz(X1, 1, 0); // SOL_SOCKET
            asm.movz(X2, 2, 0); // SO_REUSEADDR
        }
        let do_opt_p1 = asm.b_placeholder();

        let check_nodelay_pos = asm.pos();
        asm.patch_b_cond(check_nodelay_p, check_nodelay_pos)?;
        asm.cmp_imm(X10, 2);
        let check_reuseport_p = asm.b_cond_placeholder(CC_NE);
        // Reject TCP_NODELAY on UDP sockets with -95 (-EOPNOTSUPP).
        asm.tst_bit(X21, 7); // A64_VFD_SOCK_DGRAM = 0x80
        eopnotsupp_patches.push((asm.b_cond_placeholder(CC_NE), true));
        asm.movz(X1, if asm.is_macos { DARWIN_IPPROTO_TCP } else { 6 }, 0); // IPPROTO_TCP
        asm.movz(X2, if asm.is_macos { DARWIN_TCP_NODELAY } else { 1 }, 0); // TCP_NODELAY
        let do_opt_p2 = asm.b_placeholder();

        let check_reuseport_pos = asm.pos();
        asm.patch_b_cond(check_reuseport_p, check_reuseport_pos)?;
        asm.cmp_imm(X10, 3);
        enoprotoopt_patches.push((asm.b_cond_placeholder(CC_NE), true));
        if asm.is_macos {
            asm.movz(X1, DARWIN_SOL_SOCKET, 0);
            asm.movz(X2, DARWIN_SO_REUSEPORT, 0);
        } else {
            asm.movz(X1, 1, 0); // SOL_SOCKET
            asm.movz(X2, 15, 0); // SO_REUSEPORT
        }

        let do_opt_pos = asm.pos();
        asm.patch_b(do_opt_p1, do_opt_pos)?;
        asm.patch_b(do_opt_p2, do_opt_pos)?;
        asm.ldr_x_uoff(X11, X28_META, A64_SYS_ARG2_OFF);
        asm.cmp_imm(X11, 0);
        asm.cset_x(X11, CC_NE);
        asm.addr_uoff(X3, X28_META, A64_NET_SCRATCH_OFF);
        asm.str_w_uoff(X11, X3, 0);
        asm.movz(X4, 4, 0);
        if asm.is_macos {
            asm.darwin_call(DarwinSym::Setsockopt);
            asm.sxtw(X0, X0);
            asm.cmp_imm(X0, 0);
            done_patches.push((asm.b_cond_placeholder(CC_GE), true));
            asm.darwin_call_errno_neg();
        } else {
            asm.movz(X8, SYS_SETSOCKOPT as u16, 0);
            asm.svc0();
        }
        done_patches.push((asm.b_placeholder(), false));
    }

    emit_a64_error_stubs(
        asm,
        &[
            (&ebadf_patches, -9),
            (&enotsock_patches, -88),
            (&enoprotoopt_patches, -92),
            (&eopnotsupp_patches, -95),
        ],
        &mut done_patches,
    )?;

    let done_pos = asm.pos();
    a64_patch_branch_list(asm, &done_patches, done_pos)?;
    emit_a64_restore_callee_from_x28(asm);
    Ok(())
}

/// Emits `SysBind` (`SYS_bind = 200`) or `SysConnect` (`SYS_connect = 203`; `-EINPROGRESS` on
/// `SOCK_NONBLOCK` sockets is returned to the caller) with region bounds check and sockaddr validation.
#[expect(
    clippy::too_many_arguments,
    reason = "complete self-contained AArch64 SysBind/SysConnect emitter"
)]
fn emit_a64_sys_bind_or_connect(
    asm: &mut Arm64Asm,
    is_connect: bool,
    has_vfd_table: bool,
    addr_slot: usize,
    fd_home: ScHome,
    addr_off_home: ScHome,
    addr_len_home: ScHome,
    spill_base: u32,
) -> Result<(), AotError> {
    a64_load_home_gpr(asm, X16, fd_home, spill_base);
    asm.str_x_uoff(X16, X28_META, A64_SYS_ARG0_OFF);
    a64_load_home_gpr(asm, X16, addr_off_home, spill_base);
    asm.str_x_uoff(X16, X28_META, A64_SYS_ARG1_OFF);
    a64_load_home_gpr(asm, X16, addr_len_home, spill_base);
    asm.str_x_uoff(X16, X28_META, A64_SYS_ARG2_OFF);

    emit_a64_save_callee_to_x28(asm);

    asm.ldr_x_uoff(X20, X28_META, A64_SYS_ARG1_OFF);
    asm.ldr_x_uoff(X21, X28_META, A64_SYS_ARG2_OFF);
    emit_a64_check_region_slice_x20_x21(asm, Some(addr_slot)); // X19 = base

    let mut ebadf_patches: Vec<(usize, bool)> = Vec::new();
    let mut enotsock_patches: Vec<(usize, bool)> = Vec::new();
    let mut einval_patches: Vec<(usize, bool)> = Vec::new();
    let mut done_patches: Vec<(usize, bool)> = Vec::new();

    asm.ldr_x_uoff(X22, X28_META, A64_SYS_ARG0_OFF);
    emit_a64_resolve_socket_vfd(
        asm,
        has_vfd_table,
        &mut ebadf_patches,
        &mut enotsock_patches,
    );
    if has_vfd_table {
        asm.mov_x(X23, X0); // os_fd
        if asm.is_macos && is_connect {
            asm.mov_x(X24, X9); // preserve self_tag_flags across sockaddr validation/copy
        }
        asm.add_x(X1, X19, X20); // addr_ptr
        asm.mov_x(X2, X21); // addr_len
        emit_a64_validate_sockaddr_x1_x2(asm, X9, &mut einval_patches)?;
        if asm.is_macos {
            emit_a64_darwin_copy_sockaddr_to_scratch(asm, X1, X21, A64_NET_SCRATCH_OFF + 16)?;
            if is_connect {
                emit_a64_darwin_check_non_listening_tcp_bound(asm, &mut done_patches)?;
            }
        }

        let retry_pos = asm.pos();
        asm.mov_x(X0, X23);
        if asm.is_macos {
            asm.addr_uoff(X1, X28_META, A64_NET_SCRATCH_OFF + 16);
        } else {
            asm.add_x(X1, X19, X20);
        }
        asm.mov_x(X2, X21);
        if asm.is_macos {
            asm.darwin_call(if is_connect {
                DarwinSym::Connect
            } else {
                DarwinSym::Bind
            });
            asm.sxtw(X0, X0);
            asm.cmp_imm(X0, 0);
            let ok_p = asm.b_cond_placeholder(CC_GE);
            asm.darwin_call_errno_neg();
            if is_connect {
                asm.cmn_imm(X0, 4); // -EINTR
                asm.b_cond_to(CC_EQ, retry_pos)?;

                // `SOCK_NONBLOCK` TCP sockets surface -EINPROGRESS (-115) to the caller
                // (docs/rul_spec_v1.md `SysConnect`); it waits via `SysEpollWait` and re-issues
                // `SysConnect`. The connect is under way, so the socket leaves `TCP_CLOSE`.
                asm.cmn_imm(X0, 115);
                done_patches.push((asm.b_cond_placeholder(CC_NE), true));
                emit_a64_darwin_mark_tcp_active(asm, X22, false)?;
                done_patches.push((asm.b_placeholder(), false));
            } else {
                done_patches.push((asm.b_placeholder(), false));
            }
            let ok_pos = asm.pos();
            asm.patch_b_cond(ok_p, ok_pos)?;
            if is_connect {
                emit_a64_darwin_mark_tcp_active(asm, X22, false)?;
            }
        } else {
            asm.movz(
                X8,
                if is_connect { SYS_CONNECT } else { SYS_BIND } as u16,
                0,
            );
            asm.svc0();
            if is_connect {
                asm.cmn_imm(X0, 4); // -EINTR
                asm.b_cond_to(CC_EQ, retry_pos)?;

                // `SOCK_NONBLOCK` TCP sockets return -EINPROGRESS (-115) straight from the kernel
                // (docs/rul_spec_v1.md `SysConnect`); blocking sockets block in-kernel.
            }
        }
        done_patches.push((asm.b_placeholder(), false));
    }

    emit_a64_error_stubs(
        asm,
        &[
            (&ebadf_patches, -9),
            (&enotsock_patches, -88),
            (&einval_patches, -22),
        ],
        &mut done_patches,
    )?;

    let done_pos = asm.pos();
    a64_patch_branch_list(asm, &done_patches, done_pos)?;
    emit_a64_restore_callee_from_x28(asm);
    Ok(())
}

/// Emits `SysListen(fd, backlog)` via `SYS_listen (201)`.
fn emit_a64_sys_listen(
    asm: &mut Arm64Asm,
    has_vfd_table: bool,
    fd_home: ScHome,
    backlog_home: ScHome,
    spill_base: u32,
) -> Result<(), AotError> {
    a64_load_home_gpr(asm, X16, fd_home, spill_base);
    asm.str_x_uoff(X16, X28_META, A64_SYS_ARG0_OFF);
    a64_load_home_gpr(asm, X16, backlog_home, spill_base);
    asm.str_x_uoff(X16, X28_META, A64_SYS_ARG1_OFF);

    emit_a64_save_callee_to_x28(asm);

    let mut ebadf_patches: Vec<(usize, bool)> = Vec::new();
    let mut enotsock_patches: Vec<(usize, bool)> = Vec::new();
    let mut done_patches: Vec<(usize, bool)> = Vec::new();

    asm.ldr_x_uoff(X22, X28_META, A64_SYS_ARG0_OFF);
    emit_a64_resolve_socket_vfd(
        asm,
        has_vfd_table,
        &mut ebadf_patches,
        &mut enotsock_patches,
    );
    if has_vfd_table {
        asm.ldr_x_uoff(X1, X28_META, A64_SYS_ARG1_OFF);
        if asm.is_macos {
            asm.darwin_call(DarwinSym::Listen);
            asm.sxtw(X0, X0);
            asm.cmp_imm(X0, 0);
            let ok_p = asm.b_cond_placeholder(CC_GE);
            asm.darwin_call_errno_neg();
            done_patches.push((asm.b_placeholder(), false));
            let ok_pos = asm.pos();
            asm.patch_b_cond(ok_p, ok_pos)?;
            emit_a64_darwin_mark_tcp_active(asm, X22, true)?;
        } else {
            asm.movz(X8, SYS_LISTEN as u16, 0);
            asm.svc0();
        }
        done_patches.push((asm.b_placeholder(), false));
    }

    emit_a64_error_stubs(
        asm,
        &[(&ebadf_patches, -9), (&enotsock_patches, -88)],
        &mut done_patches,
    )?;

    let done_pos = asm.pos();
    a64_patch_branch_list(asm, &done_patches, done_pos)?;
    emit_a64_restore_callee_from_x28(asm);
    Ok(())
}

/// Emits `SysAccept(fd, addr_slot_opt, addr_off_opt, flags)` via `SYS_accept4 (242)`.
fn emit_a64_sys_accept(
    asm: &mut Arm64Asm,
    fd_home: ScHome,
    addr_slot_opt: Option<usize>,
    addr_off_home: Option<ScHome>,
    flags_home: ScHome,
    spill_base: u32,
) -> Result<(), AotError> {
    a64_load_home_gpr(asm, X16, fd_home, spill_base);
    asm.str_x_uoff(X16, X28_META, A64_SYS_ARG0_OFF);
    if let Some(h) = addr_off_home {
        a64_load_home_gpr(asm, X16, h, spill_base);
        asm.str_x_uoff(X16, X28_META, A64_SYS_ARG1_OFF);
    }
    a64_load_home_gpr(asm, X16, flags_home, spill_base);
    asm.str_x_uoff(X16, X28_META, A64_SYS_ARG2_OFF);

    emit_a64_save_callee_to_x28(asm);

    if let Some(addr_slot) = addr_slot_opt {
        asm.ldr_x_uoff(X20, X28_META, A64_SYS_ARG1_OFF);
        asm.movz(X21, 28, 0);
        emit_a64_check_region_slice_x20_x21(asm, Some(addr_slot));
        asm.add_x(X19, X19, X20); // X19 = addr_ptr
    }

    let mut ebadf_patches: Vec<(usize, bool)> = Vec::new();
    let mut enotsock_patches: Vec<(usize, bool)> = Vec::new();
    let mut einval_patches: Vec<(usize, bool)> = Vec::new();
    let mut emfile_patches: Vec<(usize, bool)> = Vec::new();

    // 1. Validate flags subset of ALLOWED_SOCK_FLAGS.
    asm.ldr_x_uoff(X20, X28_META, A64_SYS_ARG2_OFF);
    asm.mov_imm64(X9, (!ALLOWED_SOCK_FLAGS).cast_unsigned());
    asm.tst_x(X20, X9);
    einval_patches.push((asm.b_cond_placeholder(CC_NE), true));

    // 2. Resolve listening socket VFD.
    asm.ldr_x_uoff(X22, X28_META, A64_SYS_ARG0_OFF);
    emit_a64_resolve_socket_vfd(asm, true, &mut ebadf_patches, &mut enotsock_patches);
    asm.mov_x(X23, X0); // listener os_fd
    asm.mov_x(X21, X9); // listener tag_flags

    // 3. Allocate lowest free VFD in X24.
    emit_a64_vfd_alloc_slot_x24(asm, &mut emfile_patches)?;

    // 4. `accept` (`_accept` + `_fcntl` + `SO_NOSIGPIPE` on macOS, `SYS_accept4` on Linux).
    let mut release_fail_patches: Vec<(usize, bool)> = Vec::new();
    if asm.is_macos {
        let retry_pos = asm.pos();
        asm.mov_x(X0, X23);
        if addr_slot_opt.is_some() {
            asm.mov_x(X1, X19);
            asm.addr_uoff(X2, X28_META, A64_NET_SCRATCH_OFF);
            asm.movz(X9, 28, 0);
            asm.str_w_uoff(X9, X2, 0);
        } else {
            asm.movz(X1, 0, 0);
            asm.movz(X2, 0, 0);
        }
        asm.darwin_call(DarwinSym::Accept);
        asm.sxtw(X0, X0);
        asm.cmp_imm(X0, 0);
        let ok_p = asm.b_cond_placeholder(CC_GE);
        asm.darwin_call_errno_neg();
        asm.cmn_imm(X0, 4); // -EINTR
        asm.b_cond_to(CC_EQ, retry_pos)?;
        release_fail_patches.push((asm.b_placeholder(), false));
        let ok_pos = asm.pos();
        asm.patch_b_cond(ok_p, ok_pos)?;

        if addr_slot_opt.is_some() {
            asm.ldr_w_uoff(X9, X28_META, A64_NET_SCRATCH_OFF);
            asm.cmp_w_imm(X9, 28);
            asm.b_cond_insns(CC_HS, 3);
            asm.str_x_uoff(XZR, X19, 16);
            asm.str_w_uoff(XZR, X19, 24);
            emit_a64_darwin_sockaddr_to_portable(asm, X19);
        }

        emit_a64_relocate_os_fd_ge3(asm, &mut release_fail_patches)?;
        asm.mov_x(X25, X0); // save accepted os_fd

        // Apply FD_CLOEXEC and unconditionally set or clear O_NONBLOCK (Darwin inherits O_NONBLOCK from listener!).
        asm.movz(X9, DARWIN_FD_CLOEXEC, 0);
        asm.darwin_fcntl_variadic(X25, DARWIN_F_SETFD, X9);

        asm.movz(X9, 0, 0);
        asm.movz(X10, DARWIN_O_NONBLOCK as u16, 0);
        asm.tst_bit(X20, 11); // SYS_SOCK_NONBLOCK = 0x800
        asm.csel_x(X9, X10, X9, CC_NE);
        asm.darwin_fcntl_variadic(X25, DARWIN_F_SETFL, X9);

        // Apply SO_NOSIGPIPE = 1.
        asm.movz(X9, 1, 0);
        asm.addr_uoff(X3, X28_META, A64_NET_SCRATCH_OFF);
        asm.str_w_uoff(X9, X3, 0);
        asm.mov_x(X0, X25);
        asm.movz(X1, DARWIN_SOL_SOCKET, 0);
        asm.movz(X2, DARWIN_SO_NOSIGPIPE, 0);
        asm.movz(X4, 4, 0);
        asm.darwin_call(DarwinSym::Setsockopt);

        asm.mov_x(X0, X25);
    } else {
        asm.mov_imm64(X9, SYS_SOCK_CLOEXEC.cast_unsigned());
        asm.orr_x(X25, X20, X9); // flags | SOCK_CLOEXEC
        let retry_pos = asm.pos();
        asm.mov_x(X0, X23);
        if addr_slot_opt.is_some() {
            asm.mov_x(X1, X19);
            asm.addr_uoff(X2, X28_META, A64_NET_SCRATCH_OFF);
            asm.movz(X9, 28, 0);
            asm.str_w_uoff(X9, X2, 0);
        } else {
            asm.movz(X1, 0, 0);
            asm.movz(X2, 0, 0);
        }
        asm.mov_x(X3, X25);
        asm.movz(X8, SYS_ACCEPT4 as u16, 0);
        asm.svc0();
        asm.cmn_imm(X0, 4);
        asm.b_cond_to(CC_EQ, retry_pos)?;

        asm.cmp_imm(X0, 0);
        release_fail_patches.push((asm.b_cond_placeholder(CC_LT), true));

        if addr_slot_opt.is_some() {
            // Zero trailing 12 bytes [16..28) when kernel wrote < 28 bytes (AF_INET).
            asm.ldr_w_uoff(X9, X28_META, A64_NET_SCRATCH_OFF);
            asm.cmp_w_imm(X9, 28);
            asm.b_cond_insns(CC_HS, 3);
            asm.str_x_uoff(XZR, X19, 16);
            asm.str_w_uoff(XZR, X19, 24);
        }

        emit_a64_relocate_os_fd_ge3(asm, &mut release_fail_patches)?;
    }

    // Child tag_flags inherits parent's IPv6 bit (and marks TCP_ACTIVE on macOS).
    asm.movz(X9, A64_VFD_SOCK_IPV6 as u16, 0);
    asm.and_x(X9, X21, X9);
    asm.movz(
        X10,
        (A64_VFD_KIND_SOCKET | A64_VFD_CAN_READ | A64_VFD_CAN_WRITE) as u16,
        0,
    );
    asm.orr_x(X9, X9, X10);
    if asm.is_macos {
        asm.orr_x_imm_bit(X9, X9, A64_VFD_SOCK_TCP_ACTIVE_BIT);
    } else {
        asm.orr_x_imm_bit(X9, X9, crate::aot_io_uring::VFD_SOCK_ACCEPTED_BIT);
        asm.tst_bit(X20, 11); // SOCK_NONBLOCK = 0x800
        asm.b_cond_insns(CC_EQ, 2);
        asm.orr_x_imm_bit(X9, X9, crate::aot_io_uring::VFD_SOCK_NONBLOCK_BIT);
    }
    emit_a64_vfd_publish_x24(asm, X0, X9);
    asm.mov_x(X0, X24);
    let mut done_patches = vec![(asm.b_placeholder(), false)];

    let release_fail_pos = asm.pos();
    a64_patch_branch_list(asm, &release_fail_patches, release_fail_pos)?;
    emit_a64_vfd_release_x24(asm);
    done_patches.push((asm.b_placeholder(), false));

    emit_a64_error_stubs(
        asm,
        &[
            (&ebadf_patches, -9),
            (&enotsock_patches, -88),
            (&einval_patches, -22),
            (&emfile_patches, -24),
        ],
        &mut done_patches,
    )?;

    let done_pos = asm.pos();
    a64_patch_branch_list(asm, &done_patches, done_pos)?;
    emit_a64_restore_callee_from_x28(asm);
    Ok(())
}

/// Emits `SysGetsockname(fd, addr_slot, addr_off, max_len)` via `SYS_getsockname (204)`.
fn emit_a64_sys_getsockname(
    asm: &mut Arm64Asm,
    has_vfd_table: bool,
    addr_slot: usize,
    fd_home: ScHome,
    addr_off_home: ScHome,
    max_len_home: ScHome,
    spill_base: u32,
) -> Result<(), AotError> {
    a64_load_home_gpr(asm, X16, fd_home, spill_base);
    asm.str_x_uoff(X16, X28_META, A64_SYS_ARG0_OFF);
    a64_load_home_gpr(asm, X16, addr_off_home, spill_base);
    asm.str_x_uoff(X16, X28_META, A64_SYS_ARG1_OFF);
    a64_load_home_gpr(asm, X16, max_len_home, spill_base);
    asm.str_x_uoff(X16, X28_META, A64_SYS_ARG2_OFF);

    emit_a64_save_callee_to_x28(asm);

    asm.ldr_x_uoff(X20, X28_META, A64_SYS_ARG1_OFF);
    asm.ldr_x_uoff(X21, X28_META, A64_SYS_ARG2_OFF);
    emit_a64_check_region_slice_x20_x21(asm, Some(addr_slot)); // X19 = base

    let mut ebadf_patches: Vec<(usize, bool)> = Vec::new();
    let mut enotsock_patches: Vec<(usize, bool)> = Vec::new();
    let mut einval_patches: Vec<(usize, bool)> = Vec::new();
    let mut done_patches: Vec<(usize, bool)> = Vec::new();

    asm.ldr_x_uoff(X22, X28_META, A64_SYS_ARG0_OFF);
    emit_a64_resolve_socket_vfd(
        asm,
        has_vfd_table,
        &mut ebadf_patches,
        &mut enotsock_patches,
    );
    if has_vfd_table {
        asm.movz(X10, 16, 0);
        asm.movz(X11, 28, 0);
        asm.tst_bit(X9, 6); // IPV6
        asm.csel_x(X10, X11, X10, CC_NE);
        asm.cmp_x(X21, X10);
        einval_patches.push((asm.b_cond_placeholder(CC_LO), true));

        asm.add_x(X1, X19, X20);
        asm.addr_uoff(X2, X28_META, A64_NET_SCRATCH_OFF);
        asm.str_w_uoff(X10, X2, 0);
        if asm.is_macos {
            asm.darwin_call(DarwinSym::Getsockname);
            asm.sxtw(X0, X0);
            asm.cmp_imm(X0, 0);
            let ok_p = asm.b_cond_placeholder(CC_GE);
            asm.darwin_call_errno_neg();
            done_patches.push((asm.b_placeholder(), false));
            let ok_pos = asm.pos();
            asm.patch_b_cond(ok_p, ok_pos)?;
            asm.add_x(X11, X19, X20);
            emit_a64_darwin_sockaddr_to_portable(asm, X11);
            asm.ldr_w_uoff(X0, X28_META, A64_NET_SCRATCH_OFF);
        } else {
            asm.movz(X8, SYS_GETSOCKNAME as u16, 0);
            asm.svc0();
            asm.cmp_imm(X0, 0);
            done_patches.push((asm.b_cond_placeholder(CC_LT), true));
            asm.ldr_w_uoff(X0, X28_META, A64_NET_SCRATCH_OFF);
        }
        done_patches.push((asm.b_placeholder(), false));
    }

    emit_a64_error_stubs(
        asm,
        &[
            (&ebadf_patches, -9),
            (&enotsock_patches, -88),
            (&einval_patches, -22),
        ],
        &mut done_patches,
    )?;

    let done_pos = asm.pos();
    a64_patch_branch_list(asm, &done_patches, done_pos)?;
    emit_a64_restore_callee_from_x28(asm);
    Ok(())
}

/// Emits `SysSendTo` (`SYS_sendto = 206`) or `SysRecvFrom` (`SYS_recvfrom = 207`).
#[expect(
    clippy::too_many_arguments,
    reason = "complete self-contained AArch64 SysSendTo/SysRecvFrom emitter"
)]
fn emit_a64_sys_sendto_or_recvfrom(
    asm: &mut Arm64Asm,
    is_send: bool,
    has_vfd_table: bool,
    has_epoll_create: bool,
    buf_slot: usize,
    fd_home: ScHome,
    buf_off_home: ScHome,
    buf_len_home: ScHome,
    addr_slot_opt: Option<usize>,
    addr_off_home: Option<ScHome>,
    addr_len_home: Option<ScHome>,
    spill_base: u32,
    patches: &mut A64PatchLists,
) -> Result<(), AotError> {
    a64_load_home_gpr(asm, X16, fd_home, spill_base);
    asm.str_x_uoff(X16, X28_META, A64_SYS_ARG0_OFF);
    a64_load_home_gpr(asm, X16, buf_off_home, spill_base);
    asm.str_x_uoff(X16, X28_META, A64_SYS_ARG1_OFF);
    a64_load_home_gpr(asm, X16, buf_len_home, spill_base);
    asm.str_x_uoff(X16, X28_META, A64_SYS_ARG2_OFF);
    if let Some(h) = addr_off_home {
        a64_load_home_gpr(asm, X16, h, spill_base);
        asm.str_x_uoff(X16, X28_META, A64_SYS_ARG3_OFF);
    }
    if let Some(h) = addr_len_home {
        a64_load_home_gpr(asm, X16, h, spill_base);
        asm.str_x_uoff(X16, X28_META, A64_SYS_ARG4_OFF);
    }

    emit_a64_save_callee_to_x28(asm);

    // 1. Payload slice bounds check.
    asm.ldr_x_uoff(X20, X28_META, A64_SYS_ARG1_OFF);
    asm.ldr_x_uoff(X21, X28_META, A64_SYS_ARG2_OFF);
    emit_a64_check_region_slice_x20_x21(asm, Some(buf_slot));

    // 2. Optional sockaddr slice bounds check.
    if let Some(addr_slot) = addr_slot_opt {
        asm.ldr_x_uoff(X20, X28_META, A64_SYS_ARG3_OFF);
        asm.ldr_x_uoff(X21, X28_META, A64_SYS_ARG4_OFF);
        emit_a64_check_region_slice_x20_x21(asm, Some(addr_slot));
    }

    let mut ebadf_patches: Vec<(usize, bool)> = Vec::new();
    let mut enotsock_patches: Vec<(usize, bool)> = Vec::new();
    let mut einval_patches: Vec<(usize, bool)> = Vec::new();
    let mut done_patches: Vec<(usize, bool)> = Vec::new();

    asm.ldr_x_uoff(X22, X28_META, A64_SYS_ARG0_OFF);
    emit_a64_resolve_socket_vfd(
        asm,
        has_vfd_table,
        &mut ebadf_patches,
        &mut enotsock_patches,
    );
    if has_vfd_table {
        asm.mov_x(X23, X0); // os_fd
        if let Some(addr_slot) = addr_slot_opt {
            asm.ldr_x_uoff(X1, X28_META, sc_region_off(addr_slot, 0) as u32);
            asm.ldr_x_uoff(X10, X28_META, A64_SYS_ARG3_OFF);
            asm.add_x(X1, X1, X10); // addr_ptr
            asm.ldr_x_uoff(X2, X28_META, A64_SYS_ARG4_OFF); // addr_len or addr_max_len
            if is_send {
                emit_a64_validate_sockaddr_x1_x2(asm, X9, &mut einval_patches)?;
                if asm.is_macos {
                    emit_a64_darwin_copy_sockaddr_to_scratch(
                        asm,
                        X1,
                        X2,
                        A64_NET_SCRATCH_OFF + 16,
                    )?;
                    asm.addr_uoff(X24, X28_META, A64_NET_SCRATCH_OFF + 16);
                } else {
                    asm.mov_x(X24, X1);
                }
                asm.mov_x(X25, X2);
            } else {
                asm.movz(X10, 16, 0);
                asm.movz(X11, 28, 0);
                asm.tst_bit(X9, 6);
                asm.csel_x(X10, X11, X10, CC_NE);
                asm.cmp_x(X2, X10);
                einval_patches.push((asm.b_cond_placeholder(CC_LO), true));
                asm.mov_x(X24, X1);
                asm.addr_uoff(X25, X28_META, A64_NET_SCRATCH_OFF);
                asm.str_w_uoff(X10, X25, 0);
            }
        } else {
            asm.movz(X24, 0, 0);
            asm.movz(X25, 0, 0);
        }

        asm.ldr_x_uoff(X19, X28_META, sc_region_off(buf_slot, 0) as u32);
        asm.ldr_x_uoff(X20, X28_META, A64_SYS_ARG1_OFF);
        asm.add_x(X19, X19, X20); // buf_ptr
        asm.ldr_x_uoff(X21, X28_META, A64_SYS_ARG2_OFF); // buf_len
                                                         // A send with an address also enters `IoUringWrite`, with `len = -1`: the stub drains any
                                                         // staged bytes first, forgets the socket's send credit and falls through.
        if !asm.is_macos && has_epoll_create && (is_send || addr_slot_opt.is_none()) {
            asm.mov_x(X0, X22); // guest vfd
            asm.mov_x(X1, X19); // buf_ptr
            if addr_slot_opt.is_some() {
                asm.movn(X2, 0, 0); // -1
            } else {
                asm.mov_x(X2, X21); // buf_len
            }
            asm.mov_x(X3, X9); // tag_flags
            let bl_pos = asm.bl_placeholder();
            patches.stub_patches.push((
                bl_pos,
                if is_send {
                    A64StubKind::IoUringWrite
                } else {
                    A64StubKind::IoUringRead
                },
                false,
            ));
            asm.mov_imm64(X10, crate::aot_io_uring::IOURING_FALLTHROUGH);
            asm.cmp_x(X0, X10);
            done_patches.push((asm.b_cond_placeholder(CC_NE), true));
        }

        let retry_pos = asm.pos();
        asm.mov_x(X0, X23);
        asm.mov_x(X1, X19);
        asm.mov_x(X2, X21);
        if is_send && !asm.is_macos {
            asm.movz(X3, 0x4000, 0); // MSG_NOSIGNAL
        } else {
            asm.movz(X3, 0, 0);
        }
        asm.mov_x(X4, X24);
        asm.mov_x(X5, X25);
        if asm.is_macos {
            asm.darwin_call(if is_send {
                DarwinSym::Sendto
            } else {
                DarwinSym::Recvfrom
            });
            asm.cmp_imm(X0, 0);
            let ok_p = asm.b_cond_placeholder(CC_GE);
            asm.darwin_call_errno_neg();
            asm.cmn_imm(X0, 4); // -EINTR
            asm.b_cond_to(CC_EQ, retry_pos)?;
            done_patches.push((asm.b_placeholder(), false));
            let ok_pos = asm.pos();
            asm.patch_b_cond(ok_p, ok_pos)?;
            if !is_send && addr_slot_opt.is_some() {
                asm.ldr_w_uoff(X9, X28_META, A64_NET_SCRATCH_OFF);
                asm.cmp_w_imm(X9, 2);
                let skip_sa_p = asm.b_cond_placeholder(CC_LO);
                emit_a64_darwin_sockaddr_to_portable(asm, X24);
                let after_sa_pos = asm.pos();
                asm.patch_b_cond(skip_sa_p, after_sa_pos)?;
            }
        } else {
            asm.movz(
                X8,
                if is_send { SYS_SENDTO } else { SYS_RECVFROM } as u16,
                0,
            );
            asm.svc0();
            asm.cmn_imm(X0, 4);
            asm.b_cond_to(CC_EQ, retry_pos)?;
        }
        done_patches.push((asm.b_placeholder(), false));
    }

    emit_a64_error_stubs(
        asm,
        &[
            (&ebadf_patches, -9),
            (&enotsock_patches, -88),
            (&einval_patches, -22),
        ],
        &mut done_patches,
    )?;

    let done_pos = asm.pos();
    a64_patch_branch_list(asm, &done_patches, done_pos)?;
    emit_a64_restore_callee_from_x28(asm);
    Ok(())
}

/// Emits `SysEpollCreate(flags)` probing Linux `io_uring` first (with automatic fallback to
/// `SYS_epoll_create1 (20)`).
fn emit_a64_sys_epoll_create(
    asm: &mut Arm64Asm,
    flags_home: ScHome,
    spill_base: u32,
    patches: &mut A64PatchLists,
) -> Result<(), AotError> {
    a64_load_home_gpr(asm, X16, flags_home, spill_base);
    asm.str_x_uoff(X16, X28_META, A64_SYS_ARG0_OFF);

    emit_a64_save_callee_to_x28(asm);

    let mut einval_patches: Vec<(usize, bool)> = Vec::new();
    let mut emfile_patches: Vec<(usize, bool)> = Vec::new();

    asm.ldr_x_uoff(X22, X28_META, A64_SYS_ARG0_OFF);
    asm.mov_imm64(X9, (!ALLOWED_EPOLL_CREATE_FLAGS).cast_unsigned());
    asm.tst_x(X22, X9);
    einval_patches.push((asm.b_cond_placeholder(CC_NE), true));

    emit_a64_vfd_alloc_slot_x24(asm, &mut emfile_patches)?;

    let mut release_fail_patches: Vec<(usize, bool)> = Vec::new();
    if asm.is_macos {
        asm.darwin_call(DarwinSym::Kqueue);
        asm.sxtw(X0, X0);
        asm.cmp_imm(X0, 0);
        let kq_ok = asm.b_cond_placeholder(CC_GE);
        asm.darwin_call_errno_neg();
        release_fail_patches.push((asm.b_placeholder(), false));
        let kq_ok_pos = asm.pos();
        asm.patch_b_cond(kq_ok, kq_ok_pos)?;

        emit_a64_relocate_os_fd_ge3(asm, &mut release_fail_patches)?;
        asm.mov_x(X25, X0); // save os_kq_fd

        asm.movz(X9, DARWIN_FD_CLOEXEC, 0);
        asm.darwin_fcntl_variadic(X25, DARWIN_F_SETFD, X9);

        // Map 16 KiB `ep_state` table (`1024 * 16B`: `{ os_fd: i32, reg_events: u32, token: i64 }`).
        asm.movz(X1, MACOS_VM_PAGE_SIZE as u16, 0);
        asm.sys_mmap_anon_x1();
        asm.ldr_x_uoff(X9, X28_META, A64_VFD_BASE_OFF);
        asm.movz(X10, A64_MACOS_VFD_AUX_REL as u16, 0);
        asm.add_x(X9, X9, X10);
        asm.add_x_lsl(X9, X9, X24, 4);
        asm.str_x_uoff(X0, X9, 0); // ep_state_ptr
        asm.str_x_uoff(XZR, X9, 8);

        asm.movz(X9, A64_VFD_KIND_EPOLL as u16, 0);
        emit_a64_vfd_publish_x24(asm, X25, X9);
    } else {
        // Probe Linux io_uring first; fall back cleanly to SYS_epoll_create1 on any error or RUL_IO_URING=0.
        asm.mov_x(X0, X24);
        let bl_pos = asm.bl_placeholder();
        patches
            .stub_patches
            .push((bl_pos, A64StubKind::IoUringCreate, false));
        asm.cmp_imm(X0, 0);
        let io_uring_ok = asm.b_cond_placeholder(CC_GE);

        asm.mov_imm64(X9, SYS_EPOLL_CLOEXEC.cast_unsigned());
        asm.orr_x(X0, X22, X9);
        asm.movz(X8, SYS_EPOLL_CREATE1 as u16, 0);
        asm.svc0();

        asm.cmp_imm(X0, 0);
        release_fail_patches.push((asm.b_cond_placeholder(CC_LT), true));
        emit_a64_relocate_os_fd_ge3(asm, &mut release_fail_patches)?;

        let pub_pos = asm.pos();
        asm.patch_b_cond(io_uring_ok, pub_pos)?;
        asm.movz(X9, A64_VFD_KIND_EPOLL as u16, 0);
        emit_a64_vfd_publish_x24(asm, X0, X9);
    }
    asm.mov_x(X0, X24);
    let mut done_patches = vec![(asm.b_placeholder(), false)];

    let release_fail_pos = asm.pos();
    a64_patch_branch_list(asm, &release_fail_patches, release_fail_pos)?;
    emit_a64_vfd_release_x24(asm);
    done_patches.push((asm.b_placeholder(), false));

    emit_a64_error_stubs(
        asm,
        &[(&einval_patches, -22), (&emfile_patches, -24)],
        &mut done_patches,
    )?;

    let done_pos = asm.pos();
    a64_patch_branch_list(asm, &done_patches, done_pos)?;
    emit_a64_restore_callee_from_x28(asm);
    Ok(())
}

/// Shared body for `SysEpollCtl(epfd, op, fd, events, token)` via `SYS_epoll_ctl (21)` on Linux
/// or `_kevent64` + per-VFD `ep_state` table on macOS.
#[expect(
    clippy::too_many_lines,
    reason = "handles both Linux SYS_epoll_ctl and macOS kqueue/kevent64 ADD/MOD/DEL semantics"
)]
fn emit_a64_sys_epoll_ctl_body(
    asm: &mut Arm64Asm,
    has_vfd_table: bool,
    has_epoll_create: bool,
    patches: &mut A64PatchLists,
) -> Result<(), AotError> {
    emit_a64_save_callee_to_x28(asm);

    let mut ebadf_patches: Vec<(usize, bool)> = Vec::new();
    let mut einval_patches: Vec<(usize, bool)> = Vec::new();
    let mut eexist_patches: Vec<(usize, bool)> = Vec::new();
    let mut enoent_patches: Vec<(usize, bool)> = Vec::new();
    let mut done_patches: Vec<(usize, bool)> = Vec::new();

    // 1. Resolve epfd (EPOLL).
    asm.ldr_x_uoff(X22, X28_META, A64_SYS_ARG0_OFF);
    emit_a64_resolve_epoll_vfd(asm, has_vfd_table, &mut ebadf_patches, &mut einval_patches);
    if has_vfd_table {
        asm.mov_x(X23, X0); // os_epfd
        asm.mov_x(X20, X22); // guest epfd

        // 2. Validate target fd: <0 -> EBADF; 0..=2 or ==epfd -> EINVAL; >=1024/empty -> EBADF; kind in {SOCKET, EVENTFD}.
        asm.ldr_x_uoff(X22, X28_META, A64_SYS_ARG2_OFF);
        asm.cmp_imm(X22, 0);
        ebadf_patches.push((asm.b_cond_placeholder(CC_LT), true));
        asm.cmp_imm(X22, 2);
        einval_patches.push((asm.b_cond_placeholder(CC_LS), true));
        asm.cmp_x(X22, X20);
        einval_patches.push((asm.b_cond_placeholder(CC_EQ), true));
        asm.cmp_imm(X22, A64_VFD_MAX_FDS as u16);
        ebadf_patches.push((asm.b_cond_placeholder(CC_HS), true));

        asm.ldr_x_uoff(X10, X28_META, A64_VFD_BASE_OFF);
        asm.add_x_lsl(X10, X10, X22, 3);
        asm.add_imm(X11, X10, 4);
        asm.ldar_w(X9, X11);
        asm.cmp_w_imm(X9, 0);
        ebadf_patches.push((asm.b_cond_placeholder(CC_LE), true));

        asm.and_w_low_bits(X11, X9, 4);
        asm.cmp_w_imm(X11, A64_VFD_KIND_SOCKET as u16);
        let kind_ok_p = asm.b_cond_placeholder(CC_EQ);
        asm.cmp_w_imm(X11, A64_VFD_KIND_EVENTFD as u16);
        einval_patches.push((asm.b_cond_placeholder(CC_NE), true));
        let kind_ok_pos = asm.pos();
        asm.patch_b_cond(kind_ok_p, kind_ok_pos)?;
        asm.ldrsw_uoff(X2, X10, 0); // os_target_fd

        // 3. Validate op in {1, 2, 3}.
        asm.ldr_x_uoff(X1, X28_META, A64_SYS_ARG1_OFF);
        asm.cmp_imm(X1, 1);
        einval_patches.push((asm.b_cond_placeholder(CC_LT), true));
        asm.cmp_imm(X1, 3);
        einval_patches.push((asm.b_cond_placeholder(CC_GT), true));

        if asm.is_macos {
            // X21 = ident_read (os_target_fd); X25 = ident_write (write_fd for EVENTFD, else os_target_fd).
            asm.mov_x(X21, X2);
            asm.mov_x(X25, X2);
            asm.cmp_w_imm(X11, A64_VFD_KIND_EVENTFD as u16);
            let not_efd_id = asm.b_cond_placeholder(CC_NE);
            asm.ldr_x_uoff(X10, X28_META, A64_VFD_BASE_OFF);
            asm.movz(X9, A64_MACOS_VFD_AUX_REL as u16, 0);
            asm.add_x(X10, X10, X9);
            asm.add_x_lsl(X10, X10, X22, 4);
            asm.ldrsw_uoff(X25, X10, 8); // write_fd
            let not_efd_id_pos = asm.pos();
            asm.patch_b_cond(not_efd_id, not_efd_id_pos)?;

            asm.mov_x(X19, X1); // op (1=ADD, 2=DEL, 3=MOD)

            // X24 = &ep_state_ptr[target_vfd]; X26 = old_reg (bit 31 = registered, bits 0/2 = IN/OUT).
            asm.ldr_x_uoff(X24, X28_META, A64_VFD_BASE_OFF);
            asm.movz(X9, A64_MACOS_VFD_AUX_REL as u16, 0);
            asm.add_x(X24, X24, X9);
            asm.add_x_lsl(X24, X24, X20, 4);
            asm.ldr_x_uoff(X24, X24, 0); // ep_state_ptr
            ebadf_patches.push((asm.cbz_placeholder(X24), true));
            asm.add_x_lsl(X24, X24, X22, 4);
            asm.ldr_w_uoff(X26, X24, 4); // old_reg

            // Helper closure emitting a 48-byte `kevent64_s` at `[X11]` and advancing `X11 += 48, X12 += 1`.
            let emit_kev = |a: &mut Arm64Asm, ident_reg: u8, filter: u16, flags: u16| {
                a.str_x_uoff(ident_reg, X11, 0); // ident
                a.movz(X9, filter, 0);
                a.strh_uoff(X9, X11, 8); // filter
                a.movz(X9, flags, 0);
                a.strh_uoff(X9, X11, 10); // flags
                a.str_w_uoff(XZR, X11, 12); // fflags = 0
                a.str_x_uoff(XZR, X11, 16); // data = 0
                a.str_x_uoff(X22, X11, 24); // udata = target_vfd
                a.str_x_uoff(XZR, X11, 32); // ext[0] = 0
                a.str_x_uoff(XZR, X11, 40); // ext[1] = 0
                a.add_imm(X11, X11, DARWIN_KEVENT64_SIZE as u16);
                a.add_imm(X12, X12, 1);
            };

            asm.addr_uoff(X11, X28_META, A64_EPOLL_EVENTS_OFF);
            asm.movz(X12, 0, 0); // nchanges = 0

            // Branch on op == 2 (DEL) vs ADD(1) / MOD(3).
            asm.cmp_imm(X19, 2);
            let is_del_p = asm.b_cond_placeholder(CC_EQ);

            // Validate `events` for ADD/MOD.
            asm.ldr_x_uoff(X13, X28_META, A64_SYS_ARG3_OFF); // new_events
            asm.mov_imm64(X10, (!ALLOWED_EPOLL_EVENTS).cast_unsigned());
            asm.tst_x(X13, X10);
            einval_patches.push((asm.b_cond_placeholder(CC_NE), true));

            asm.cmp_imm(X19, 1);
            let is_mod_p = asm.b_cond_placeholder(CC_NE);

            // --- ADD (op == 1) ---
            asm.tst_bit(X26, 31);
            eexist_patches.push((asm.b_cond_placeholder(CC_NE), true));
            asm.tst_bit(X13, 0); // EPOLLIN
            let add_no_r = asm.b_cond_placeholder(CC_EQ);
            emit_kev(asm, X21, DARWIN_EVFILT_READ_U16, DARWIN_EV_ADD_ENABLE);
            let add_no_r_pos = asm.pos();
            asm.patch_b_cond(add_no_r, add_no_r_pos)?;
            asm.tst_bit(X13, 2); // EPOLLOUT
            let add_no_w = asm.b_cond_placeholder(CC_EQ);
            emit_kev(asm, X25, DARWIN_EVFILT_WRITE_U16, DARWIN_EV_ADD_ENABLE);
            let add_no_w_pos = asm.pos();
            asm.patch_b_cond(add_no_w, add_no_w_pos)?;
            let apply_add_mod_p1 = asm.b_placeholder();

            // --- MOD (op == 3) ---
            let is_mod_pos = asm.pos();
            asm.patch_b_cond(is_mod_p, is_mod_pos)?;
            asm.tst_bit(X26, 31);
            enoent_patches.push((asm.b_cond_placeholder(CC_EQ), true));
            // READ filter
            asm.tst_bit(X13, 0);
            let mod_del_r = asm.b_cond_placeholder(CC_EQ);
            emit_kev(asm, X21, DARWIN_EVFILT_READ_U16, DARWIN_EV_ADD_ENABLE);
            let mod_after_r1 = asm.b_placeholder();
            let mod_del_r_pos = asm.pos();
            asm.patch_b_cond(mod_del_r, mod_del_r_pos)?;
            asm.tst_bit(X26, 0);
            let mod_after_r2 = asm.b_cond_placeholder(CC_EQ);
            emit_kev(asm, X21, DARWIN_EVFILT_READ_U16, DARWIN_EV_DELETE);
            let mod_after_r_pos = asm.pos();
            asm.patch_b(mod_after_r1, mod_after_r_pos)?;
            asm.patch_b_cond(mod_after_r2, mod_after_r_pos)?;
            // WRITE filter
            asm.tst_bit(X13, 2);
            let mod_del_w = asm.b_cond_placeholder(CC_EQ);
            emit_kev(asm, X25, DARWIN_EVFILT_WRITE_U16, DARWIN_EV_ADD_ENABLE);
            let mod_after_w1 = asm.b_placeholder();
            let mod_del_w_pos = asm.pos();
            asm.patch_b_cond(mod_del_w, mod_del_w_pos)?;
            asm.tst_bit(X26, 2);
            let mod_after_w2 = asm.b_cond_placeholder(CC_EQ);
            emit_kev(asm, X25, DARWIN_EVFILT_WRITE_U16, DARWIN_EV_DELETE);
            let mod_after_w_pos = asm.pos();
            asm.patch_b(mod_after_w1, mod_after_w_pos)?;
            asm.patch_b_cond(mod_after_w2, mod_after_w_pos)?;

            // Apply ADD/MOD kevent64 changes if nchanges > 0, then update `ep_state`.
            let apply_add_mod_pos = asm.pos();
            asm.patch_b(apply_add_mod_p1, apply_add_mod_pos)?;
            let skip_kev_am = asm.cbz_placeholder(X12);
            asm.mov_x(X0, X23);
            asm.addr_uoff(X1, X28_META, A64_EPOLL_EVENTS_OFF);
            asm.mov_x(X2, X12);
            asm.movz(X3, 0, 0);
            asm.movz(X4, 0, 0);
            asm.movz(X5, 0, 0);
            asm.movz(X6, 0, 0);
            asm.darwin_call(DarwinSym::Kevent64);
            asm.sxtw(X0, X0);
            asm.cmp_imm(X0, 0);
            let kev_am_ok = asm.b_cond_placeholder(CC_GE);
            asm.darwin_call_errno_neg();
            done_patches.push((asm.b_placeholder(), false));
            let kev_am_ok_pos = asm.pos();
            asm.patch_b_cond(skip_kev_am, kev_am_ok_pos)?;
            asm.patch_b_cond(kev_am_ok, kev_am_ok_pos)?;

            asm.str_w_uoff(X21, X24, 0); // os_target_fd
            asm.ldr_x_uoff(X9, X28_META, A64_SYS_ARG3_OFF);
            asm.orr_x_imm_bit(X9, X9, 31); // bit 31 = registered
            asm.str_w_uoff(X9, X24, 4);
            asm.ldr_x_uoff(X10, X28_META, A64_SYS_ARG4_OFF); // token
            asm.str_x_uoff(X10, X24, 8);
            asm.movz(X0, 0, 0);
            done_patches.push((asm.b_placeholder(), false));

            // --- DEL (op == 2) ---
            let is_del_pos = asm.pos();
            asm.patch_b_cond(is_del_p, is_del_pos)?;
            asm.tst_bit(X26, 31);
            enoent_patches.push((asm.b_cond_placeholder(CC_EQ), true));
            asm.tst_bit(X26, 0);
            let del_no_r = asm.b_cond_placeholder(CC_EQ);
            emit_kev(asm, X21, DARWIN_EVFILT_READ_U16, DARWIN_EV_DELETE);
            let del_no_r_pos = asm.pos();
            asm.patch_b_cond(del_no_r, del_no_r_pos)?;
            asm.tst_bit(X26, 2);
            let del_no_w = asm.b_cond_placeholder(CC_EQ);
            emit_kev(asm, X25, DARWIN_EVFILT_WRITE_U16, DARWIN_EV_DELETE);
            let del_no_w_pos = asm.pos();
            asm.patch_b_cond(del_no_w, del_no_w_pos)?;
            let skip_kev_del = asm.cbz_placeholder(X12);
            asm.mov_x(X0, X23);
            asm.addr_uoff(X1, X28_META, A64_EPOLL_EVENTS_OFF);
            asm.mov_x(X2, X12);
            asm.movz(X3, 0, 0);
            asm.movz(X4, 0, 0);
            asm.movz(X5, 0, 0);
            asm.movz(X6, 0, 0);
            asm.darwin_call(DarwinSym::Kevent64);
            let after_kev_del = asm.pos();
            asm.patch_b_cond(skip_kev_del, after_kev_del)?;
            asm.str_x_uoff(XZR, X24, 0);
            asm.str_x_uoff(XZR, X24, 8);
            asm.movz(X0, 0, 0);
            done_patches.push((asm.b_placeholder(), false));
        } else {
            // 4. For DEL (2): X3 = NULL; for ADD/MOD: stage 16-byte AArch64 struct epoll_event.
            asm.cmp_imm(X1, 2);
            let is_del_p = asm.b_cond_placeholder(CC_EQ);
            asm.ldr_x_uoff(X9, X28_META, A64_SYS_ARG3_OFF); // events
            asm.mov_imm64(X10, (!ALLOWED_EPOLL_EVENTS).cast_unsigned());
            asm.tst_x(X9, X10);
            einval_patches.push((asm.b_cond_placeholder(CC_NE), true));
            asm.addr_uoff(X3, X28_META, A64_NET_SCRATCH_OFF);
            asm.str_w_uoff(X9, X3, 0); // events: u32 at +0
            asm.str_w_uoff(XZR, X3, 4); // _pad: u32 at +4
            asm.ldr_x_uoff(X10, X28_META, A64_SYS_ARG4_OFF); // token
            asm.str_x_uoff(X10, X3, 8); // data: u64 at +8
            let do_ctl_p = asm.b_placeholder();

            let is_del_pos = asm.pos();
            asm.patch_b_cond(is_del_p, is_del_pos)?;
            asm.movz(X3, 0, 0);

            let do_ctl_pos = asm.pos();
            asm.patch_b(do_ctl_p, do_ctl_pos)?;
            if has_epoll_create {
                asm.mov_x(X24, X1); // preserve op
                asm.mov_x(X25, X2); // preserve os_target_fd
                asm.mov_x(X26, X3); // preserve epoll_event ptr / NULL
                asm.mov_x(X0, X20); // guest epfd
                asm.mov_x(X1, X24); // op
                asm.mov_x(X2, X22); // target_vfd
                asm.mov_x(X3, X25); // os_target_fd
                asm.ldr_x_uoff(X4, X28_META, A64_SYS_ARG3_OFF); // events
                asm.ldr_x_uoff(X5, X28_META, A64_SYS_ARG4_OFF); // token
                asm.ldr_x_uoff(X10, X28_META, A64_VFD_BASE_OFF);
                asm.add_x_lsl(X10, X10, X22, 3);
                asm.ldr_w_uoff(X6, X10, 4); // target tag_flags
                let bl_pos = asm.bl_placeholder();
                patches
                    .stub_patches
                    .push((bl_pos, A64StubKind::IoUringCtl, false));
                asm.mov_imm64(X10, crate::aot_io_uring::IOURING_FALLTHROUGH);
                asm.cmp_x(X0, X10);
                done_patches.push((asm.b_cond_placeholder(CC_NE), true));
                asm.mov_x(X1, X24);
                asm.mov_x(X2, X25);
                asm.mov_x(X3, X26);
            }
            asm.mov_x(X0, X23);
            asm.movz(X8, SYS_EPOLL_CTL as u16, 0);
            asm.svc0();
            done_patches.push((asm.b_placeholder(), false));
        }
    }

    emit_a64_error_stubs(
        asm,
        &[
            (&ebadf_patches, -9),
            (&einval_patches, -22),
            (&eexist_patches, -17),
            (&enoent_patches, -2),
        ],
        &mut done_patches,
    )?;

    let done_pos = asm.pos();
    a64_patch_branch_list(asm, &done_patches, done_pos)?;
    emit_a64_restore_callee_from_x28(asm);
    Ok(())
}

/// Emits `SysEpollWait(epfd, out_slot, out_off, max_events, timeout_ms)` via `SYS_epoll_pwait (22)`,
/// staging up to 64 16-byte `AArch64` `struct epoll_event` records at `[X28_META + 2432..3456)` and
/// unpacking `[events_mask: i64, user_token: i64]` pairs into `out_slot[out_off..]`.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "complete self-contained AArch64 SysEpollWait emitter for Linux epoll_pwait and macOS kevent64"
)]
fn emit_a64_sys_epoll_wait(
    asm: &mut Arm64Asm,
    has_vfd_table: bool,
    has_epoll_create: bool,
    out_slot: usize,
    epfd_home: ScHome,
    out_off_home: ScHome,
    max_events_home: ScHome,
    timeout_ms_home: ScHome,
    spill_base: u32,
    patches: &mut A64PatchLists,
) -> Result<(), AotError> {
    a64_load_home_gpr(asm, X16, epfd_home, spill_base);
    asm.str_x_uoff(X16, X28_META, A64_SYS_ARG0_OFF);
    a64_load_home_gpr(asm, X16, out_off_home, spill_base);
    asm.str_x_uoff(X16, X28_META, A64_SYS_ARG1_OFF);
    a64_load_home_gpr(asm, X16, max_events_home, spill_base);
    asm.str_x_uoff(X16, X28_META, A64_SYS_ARG2_OFF);
    a64_load_home_gpr(asm, X16, timeout_ms_home, spill_base);
    asm.str_x_uoff(X16, X28_META, A64_SYS_ARG3_OFF);

    emit_a64_save_callee_to_x28(asm);

    let mut ebadf_patches: Vec<(usize, bool)> = Vec::new();
    let mut einval_patches: Vec<(usize, bool)> = Vec::new();
    let mut done_patches: Vec<(usize, bool)> = Vec::new();

    // 1. Validate 1 <= max_events <= 1024 -> else -EINVAL.
    asm.ldr_x_uoff(X21, X28_META, A64_SYS_ARG2_OFF);
    asm.cmp_imm(X21, 1);
    einval_patches.push((asm.b_cond_placeholder(CC_LT), true));
    asm.cmp_imm(X21, SYS_EPOLL_MAX_EVENTS as u16);
    einval_patches.push((asm.b_cond_placeholder(CC_GT), true));

    // 2. Fail-closed bounds check on `out_slot[out_off .. out_off + 2 * max_events]` (`exit(71)`).
    asm.ldr_x_uoff(X20, X28_META, A64_SYS_ARG1_OFF);
    asm.lsl_imm(X21, X21, 1);
    emit_a64_check_region_slice_x20_x21(asm, Some(out_slot)); // X19 = out.base

    // 3. Resolve epfd.
    asm.ldr_x_uoff(X22, X28_META, A64_SYS_ARG0_OFF);
    emit_a64_resolve_epoll_vfd(asm, has_vfd_table, &mut ebadf_patches, &mut einval_patches);
    if has_vfd_table {
        asm.mov_x(X23, X0); // os_epfd
                            // X24 = min(max_events, batch_max): on macOS cap output pairs to 8 while polling 16 kevent64_s
                            // so both EVFILT_READ and EVFILT_WRITE for every ready VFD coalesce in one call.
        asm.ldr_x_uoff(X24, X28_META, A64_SYS_ARG2_OFF);
        let batch_max = if asm.is_macos {
            A64_MACOS_EPOLL_PAIR_BATCH_MAX
        } else {
            A64_EPOLL_BATCH_MAX
        };
        asm.movz(X9, batch_max as u16, 0);
        asm.cmp_x(X24, X9);
        asm.csel_x(X24, X9, X24, CC_GT);

        // X25 = clamp(timeout_ms, -1, i32::MAX)
        asm.ldr_x_uoff(X25, X28_META, A64_SYS_ARG3_OFF);
        asm.movn(X9, 0, 0); // -1
        asm.cmp_x(X25, X9);
        asm.csel_x(X25, X9, X25, CC_LT);
        asm.mov_imm64(X9, i32::MAX as u64);
        asm.cmp_x(X25, X9);
        asm.csel_x(X25, X9, X25, CC_GT);

        if asm.is_macos {
            // 1. Pre-scan registered `TCP_CLOSE` sockets (non-DGRAM TCP sockets lacking `TCP_ACTIVE`)
            //    to synthesize `EPOLLHUP (16)` even when registered with `events = 0`, matching Linux `tcp_poll`.
            asm.movz(X21, 0, 0); // syn_count (callee-saved across `_kevent64`)
            asm.add_x_lsl(X10, X19, X20, 3); // dst = &out[out_off]
            asm.addr_uoff(X14, X28_META, A64_MACOS_OUT_VFDS_OFF); // u16 out_vfds[16]
            asm.ldr_x_uoff(X15, X28_META, A64_VFD_BASE_OFF);
            asm.movz(X9, A64_MACOS_VFD_AUX_REL as u16, 0);
            asm.add_x(X11, X15, X9);
            asm.add_x_lsl(X11, X11, X22, 4);
            asm.ldr_x_uoff(X11, X11, 0); // ep_state_ptr
            let skip_prescan_p = asm.cbz_placeholder(X11);

            asm.movz(X12, 3, 0); // vfd = 3..1024
            let prescan_loop = asm.pos();
            asm.cmp_imm(X12, A64_VFD_MAX_FDS as u16);
            let prescan_done_p = asm.b_cond_placeholder(CC_HS);
            asm.cmp_x(X21, X24);
            let prescan_full_p = asm.b_cond_placeholder(CC_HS);
            asm.add_x_lsl(X16, X11, X12, 4); // &ep_state_ptr[vfd]
            asm.ldr_w_uoff(X17, X16, 4); // reg_events
            asm.tst_bit(X17, 31);
            let ps_next_1 = asm.b_cond_placeholder(CC_EQ);
            asm.add_x_lsl(X9, X15, X12, 3);
            asm.add_imm(X9, X9, 4);
            asm.ldar_w(X17, X9); // vfd_table[vfd].tag_flags
            asm.cmp_w_imm(X17, 0);
            let ps_next_2 = asm.b_cond_placeholder(CC_LE);
            asm.and_w_low_bits(X9, X17, 4);
            asm.cmp_w_imm(X9, A64_VFD_KIND_SOCKET as u16);
            let ps_next_3 = asm.b_cond_placeholder(CC_NE);
            asm.tst_bit(X17, 7); // DGRAM
            let ps_next_4 = asm.b_cond_placeholder(CC_NE);
            asm.tst_bit(X17, A64_VFD_SOCK_TCP_ACTIVE_BIT);
            let ps_next_5 = asm.b_cond_placeholder(CC_NE);

            // Synthesize pure EPOLLHUP (16) pair for TCP_CLOSE socket.
            asm.add_x_lsl(X9, X14, X21, 1);
            asm.strh_uoff(X12, X9, 0); // out_vfds[syn_count] = vfd
            asm.add_x_lsl(X9, X10, X21, 4); // &dst[syn_count * 2]
            asm.movz(X17, 16, 0); // EPOLLHUP
            asm.str_x_uoff(X17, X9, 0);
            asm.ldr_x_uoff(X17, X16, 8); // token
            asm.str_x_uoff(X17, X9, 8);
            asm.add_imm(X21, X21, 1);

            let ps_next_pos = asm.pos();
            asm.patch_b_cond(ps_next_1, ps_next_pos)?;
            asm.patch_b_cond(ps_next_2, ps_next_pos)?;
            asm.patch_b_cond(ps_next_3, ps_next_pos)?;
            asm.patch_b_cond(ps_next_4, ps_next_pos)?;
            asm.patch_b_cond(ps_next_5, ps_next_pos)?;
            asm.add_imm(X12, X12, 1);
            asm.b_to(prescan_loop)?;

            let prescan_done_pos = asm.pos();
            asm.patch_b_cond(skip_prescan_p, prescan_done_pos)?;
            asm.patch_b_cond(prescan_done_p, prescan_done_pos)?;
            asm.patch_b_cond(prescan_full_p, prescan_done_pos)?;

            // 2. Stage `timespec` at `[X28_META + A64_SYS_STRUCT_OFF]` and poll `_kevent64` with 16 slots.
            asm.addr_uoff(X26, X28_META, A64_SYS_STRUCT_OFF); // timeout_ptr
            let has_syn_p = asm.cbnz_placeholder(X21);
            asm.cmp_imm(X25, 0);
            let inf_to_p = asm.b_cond_placeholder(CC_LT);
            // timeout_ms >= 0: tv_sec = X25 / 1000, tv_nsec = (X25 % 1000) * 1_000_000.
            asm.movz(X9, 1000, 0);
            asm.udiv_x(X10, X25, X9);
            asm.msub_x(X11, X10, X9, X25);
            asm.mov_imm64(X12, 1_000_000);
            asm.mul_x(X11, X11, X12);
            asm.str_x_uoff(X10, X26, 0);
            asm.str_x_uoff(X11, X26, 8);
            let to_ready_p1 = asm.b_placeholder();

            let inf_to_pos = asm.pos();
            asm.patch_b_cond(inf_to_p, inf_to_pos)?;
            asm.movz(X26, 0, 0); // NULL = infinite wait
            let to_ready_p2 = asm.b_placeholder();

            let has_syn_pos = asm.pos();
            asm.patch_b_cond(has_syn_p, has_syn_pos)?;
            asm.str_x_uoff(XZR, X26, 0);
            asm.str_x_uoff(XZR, X26, 8); // 0ms non-blocking poll when syn_count > 0

            let to_ready_pos = asm.pos();
            asm.patch_b(to_ready_p1, to_ready_pos)?;
            asm.patch_b(to_ready_p2, to_ready_pos)?;

            let retry_pos = asm.pos();
            asm.mov_x(X0, X23);
            asm.movz(X1, 0, 0);
            asm.movz(X2, 0, 0);
            asm.addr_uoff(X3, X28_META, A64_EPOLL_EVENTS_OFF);
            asm.movz(X4, A64_MACOS_KEVENT_BATCH_MAX as u16, 0);
            asm.movz(X5, 0, 0);
            asm.mov_x(X6, X26);
            asm.darwin_call(DarwinSym::Kevent64);
            asm.sxtw(X0, X0);
            asm.cmp_imm(X0, 0);
            let kev_ge0 = asm.b_cond_placeholder(CC_GE);
            asm.darwin_call_errno_neg();
            asm.cmn_imm(X0, 4); // -EINTR
            asm.b_cond_to(CC_EQ, retry_pos)?;
            done_patches.push((asm.b_placeholder(), false));
            let kev_ge0_pos = asm.pos();
            asm.patch_b_cond(kev_ge0, kev_ge0_pos)?;
            let kev_nz_p = asm.cbnz_placeholder(X0);
            asm.mov_x(X0, X21);
            done_patches.push((asm.b_placeholder(), false));
            let kev_nz_pos = asm.pos();
            asm.patch_b_cond(kev_nz_p, kev_nz_pos)?;

            // 3. Coalesce `X0` (`n_kev`) 48-byte `kevent64_s` entries by guest VFD into `out_slot[out_off..]`.
            asm.ldr_x_uoff(X26, X28_META, A64_VFD_BASE_OFF);
            asm.movz(X9, A64_MACOS_VFD_AUX_REL as u16, 0);
            asm.add_x(X26, X26, X9);
            asm.add_x_lsl(X26, X26, X22, 4);
            asm.ldr_x_uoff(X26, X26, 0); // ep_state_ptr
            asm.mov_x(X13, X21); // out_count = syn_count
            let ep_null_p = asm.cbz_placeholder(X26);

            asm.add_x_lsl(X10, X19, X20, 3); // dst = &out[out_off]
            asm.addr_uoff(X11, X28_META, A64_EPOLL_EVENTS_OFF); // cur kevent64_s
            asm.movz(X12, 0, 0); // k_idx
            asm.addr_uoff(X14, X28_META, A64_MACOS_OUT_VFDS_OFF); // u16 out_vfds[16]

            let kev_loop = asm.pos();
            asm.cmp_x(X12, X0);
            let kev_done_p = asm.b_cond_placeholder(CC_HS);
            asm.ldr_x_uoff(X15, X11, 24); // udata = target_vfd
            asm.cmp_imm(X15, A64_VFD_MAX_FDS as u16);
            let kev_skip_p = asm.b_cond_placeholder(CC_HS);

            // Skip `TCP_CLOSE` sockets (already reported as pure `EPOLLHUP (16)` by pre-scan).
            asm.ldr_x_uoff(X16, X28_META, A64_VFD_BASE_OFF);
            asm.add_x_lsl(X16, X16, X15, 3);
            asm.add_imm(X16, X16, 4);
            asm.ldar_w(X17, X16);
            asm.and_w_low_bits(X9, X17, 4);
            asm.cmp_w_imm(X9, A64_VFD_KIND_SOCKET as u16);
            let not_tcp_close_1 = asm.b_cond_placeholder(CC_NE);
            asm.tst_bit(X17, 7); // DGRAM
            let not_tcp_close_2 = asm.b_cond_placeholder(CC_NE);
            asm.tst_bit(X17, A64_VFD_SOCK_TCP_ACTIVE_BIT);
            let kev_skip_tcp_close_p = asm.b_cond_placeholder(CC_EQ);
            let not_tcp_close_pos = asm.pos();
            asm.patch_b_cond(not_tcp_close_1, not_tcp_close_pos)?;
            asm.patch_b_cond(not_tcp_close_2, not_tcp_close_pos)?;

            // Translate (filter, flags, fflags) -> Rul events mask in X9:
            // - Clean `EVFILT_READ | EV_EOF` with `fflags == 0` (peer TCP FIN) maps to `EPOLLIN (1)` only.
            // - `EVFILT_READ | EV_EOF` with `fflags != 0` (RST/error) maps to `EPOLLIN | EPOLLERR | EPOLLHUP`.
            // - `EVFILT_WRITE | EV_EOF` maps to `EPOLLOUT | EPOLLHUP` (plus `EPOLLERR` when `fflags != 0`).
            asm.movz(X9, 0, 0);
            asm.ldrh_uoff(X16, X11, 10); // flags
            asm.tst_bit(X16, 14); // EV_ERROR = 0x4000
            let no_ev_err = asm.b_cond_placeholder(CC_EQ);
            asm.orr_x_imm_bit(X9, X9, 3); // EPOLLERR = 8
            let no_ev_err_pos = asm.pos();
            asm.patch_b_cond(no_ev_err, no_ev_err_pos)?;

            asm.ldrh_uoff(X17, X11, 8); // filter
            asm.movz(X16, DARWIN_EVFILT_READ_U16, 0);
            asm.cmp_w(X17, X16);
            let not_ev_read = asm.b_cond_placeholder(CC_NE);
            asm.orr_x_imm_bit(X9, X9, 0); // EPOLLIN = 1
            asm.ldrh_uoff(X16, X11, 10); // flags
            asm.tst_bit(X16, 15); // EV_EOF = 0x8000
            let read_eof_done_1 = asm.b_cond_placeholder(CC_EQ);
            asm.ldr_w_uoff(X16, X11, 12); // fflags (0 on clean peer FIN)
            let read_eof_done_2 = asm.cbz_w_placeholder(X16);
            asm.orr_x_imm_bit(X9, X9, 3); // EPOLLERR = 8
            asm.orr_x_imm_bit(X9, X9, 4); // EPOLLHUP = 16
            let after_filter_read = asm.b_placeholder();

            let not_ev_read_pos = asm.pos();
            asm.patch_b_cond(not_ev_read, not_ev_read_pos)?;
            asm.movz(X16, DARWIN_EVFILT_WRITE_U16, 0);
            asm.cmp_w(X17, X16);
            let after_filter_write = asm.b_cond_placeholder(CC_NE);
            asm.orr_x_imm_bit(X9, X9, 2); // EPOLLOUT = 4
            asm.ldrh_uoff(X16, X11, 10); // flags
            asm.tst_bit(X16, 15); // EV_EOF = 0x8000
            let write_eof_done = asm.b_cond_placeholder(CC_EQ);
            asm.orr_x_imm_bit(X9, X9, 4); // EPOLLHUP = 16
            asm.ldr_w_uoff(X16, X11, 12); // fflags
            let write_err_done = asm.cbz_w_placeholder(X16);
            asm.orr_x_imm_bit(X9, X9, 3); // EPOLLERR = 8

            let filter_done_pos = asm.pos();
            asm.patch_b_cond(read_eof_done_1, filter_done_pos)?;
            asm.patch_b_cond(read_eof_done_2, filter_done_pos)?;
            asm.patch_b(after_filter_read, filter_done_pos)?;
            asm.patch_b_cond(after_filter_write, filter_done_pos)?;
            asm.patch_b_cond(write_eof_done, filter_done_pos)?;
            asm.patch_b_cond(write_err_done, filter_done_pos)?;

            // Coalesce if `X15` (`target_vfd`) is already present in `out_vfds[0..out_count]`.
            asm.movz(X16, 0, 0); // j = 0
            let coal_loop = asm.pos();
            asm.cmp_x(X16, X13);
            let coal_append_p = asm.b_cond_placeholder(CC_HS);
            asm.add_x_lsl(X17, X14, X16, 1);
            asm.ldrh_uoff(X17, X17, 0);
            asm.cmp_x(X17, X15);
            let coal_next_p = asm.b_cond_placeholder(CC_NE);
            // Match at j: OR X9 into dst[j * 16 + 0]
            asm.add_x_lsl(X17, X10, X16, 4);
            asm.ldr_x_uoff(X16, X17, 0);
            asm.orr_x(X16, X16, X9);
            asm.str_x_uoff(X16, X17, 0);
            let coal_merged_p = asm.b_placeholder();

            let coal_next_pos = asm.pos();
            asm.patch_b_cond(coal_next_p, coal_next_pos)?;
            asm.add_imm(X16, X16, 1);
            asm.b_to(coal_loop)?;

            let coal_append_pos = asm.pos();
            asm.patch_b_cond(coal_append_p, coal_append_pos)?;
            asm.cmp_x(X13, X24);
            let kev_full_p = asm.b_cond_placeholder(CC_HS);
            asm.add_x_lsl(X17, X14, X13, 1);
            asm.strh_uoff(X15, X17, 0); // out_vfds[out_count] = target_vfd
            asm.add_x_lsl(X17, X10, X13, 4); // &dst[out_count * 2]
            asm.str_x_uoff(X9, X17, 0); // events
            asm.add_x_lsl(X16, X26, X15, 4);
            asm.ldr_x_uoff(X16, X16, 8); // token = ep_state_ptr[target_vfd].token
            asm.str_x_uoff(X16, X17, 8);
            asm.add_imm(X13, X13, 1);

            let kev_next_pos = asm.pos();
            asm.patch_b_cond(kev_skip_p, kev_next_pos)?;
            asm.patch_b_cond(kev_skip_tcp_close_p, kev_next_pos)?;
            asm.patch_b_cond(kev_full_p, kev_next_pos)?;
            asm.patch_b(coal_merged_p, kev_next_pos)?;
            asm.add_imm(X11, X11, DARWIN_KEVENT64_SIZE as u16);
            asm.add_imm(X12, X12, 1);
            asm.b_to(kev_loop)?;

            let kev_done_pos = asm.pos();
            asm.patch_b_cond(ep_null_p, kev_done_pos)?;
            asm.patch_b_cond(kev_done_p, kev_done_pos)?;
            asm.mov_x(X0, X13);
            done_patches.push((asm.b_placeholder(), false));
        } else {
            if has_epoll_create {
                asm.mov_x(X0, X22); // guest epfd
                asm.add_x_lsl(X1, X19, X20, 3); // out_ptr = out.base + out_off*8
                asm.ldr_x_uoff(X2, X28_META, A64_SYS_ARG2_OFF); // full max_events
                asm.mov_x(X3, X25); // clamped timeout_ms
                let bl_pos = asm.bl_placeholder();
                patches
                    .stub_patches
                    .push((bl_pos, A64StubKind::IoUringWait, false));
                asm.mov_imm64(X10, crate::aot_io_uring::IOURING_FALLTHROUGH);
                asm.cmp_x(X0, X10);
                done_patches.push((asm.b_cond_placeholder(CC_NE), true));
            }
            let retry_pos = asm.pos();
            asm.mov_x(X0, X23);
            asm.addr_uoff(X1, X28_META, A64_EPOLL_EVENTS_OFF);
            asm.mov_x(X2, X24);
            asm.mov_x(X3, X25);
            asm.movz(X4, 0, 0); // sigmask = NULL
            asm.movz(X5, 8, 0); // sigsetsize = 8
            asm.movz(X8, SYS_EPOLL_PWAIT as u16, 0);
            asm.svc0();
            asm.cmn_imm(X0, 4);
            asm.b_cond_to(CC_EQ, retry_pos)?;

            // If X0 <= 0 (0 ready or negative -errno), jump straight to done.
            asm.cmp_imm(X0, 0);
            done_patches.push((asm.b_cond_placeholder(CC_LE), true));

            // Unpack `X0` (`n_ready`) 16-byte AArch64 `epoll_event` records into `out_slot[out_off..]`.
            asm.add_x_lsl(X10, X19, X20, 3); // dst = &out[out_off]
            asm.addr_uoff(X11, X28_META, A64_EPOLL_EVENTS_OFF); // src
            asm.movz(X12, 0, 0); // idx

            let unpack_loop = asm.pos();
            asm.cmp_x(X12, X0);
            let unpack_done_p = asm.b_cond_placeholder(CC_HS);
            asm.ldr_w_uoff(X9, X11, 0); // zero-extended u32 events
            asm.str_x_uoff(X9, X10, 0);
            asm.ldr_x_uoff(X9, X11, 8); // u64 token at +8 on AArch64!
            asm.str_x_uoff(X9, X10, 8);
            asm.add_imm(X11, X11, 16);
            asm.add_imm(X10, X10, 16);
            asm.add_imm(X12, X12, 1);
            asm.b_to(unpack_loop)?;

            let unpack_done_pos = asm.pos();
            asm.patch_b_cond(unpack_done_p, unpack_done_pos)?;
            done_patches.push((asm.b_placeholder(), false));
        }
    }

    emit_a64_error_stubs(
        asm,
        &[(&ebadf_patches, -9), (&einval_patches, -22)],
        &mut done_patches,
    )?;

    let done_pos = asm.pos();
    a64_patch_branch_list(asm, &done_patches, done_pos)?;
    emit_a64_restore_callee_from_x28(asm);
    Ok(())
}

// =========================================================================
// v0.8 Weak-Memory MPMC Channels, Eventfd, 1:1 Worker Tasks & SysCpuCount
// =========================================================================

/// Maps the process-shared concurrency arena (`total_chan_bytes` page-aligned, containing
/// declared bounded channels followed by an optional 64-slot `TaskSlot` table), initializes
/// channel headers and `TaskSlot.gen = 1`, and executes `dmb ish`.
fn emit_a64_chan_startup(
    asm: &mut Arm64Asm,
    chans: &[Option<AotChanDecl>; MAX_CHAN_SLOTS],
    task_table_offset: u64,
    has_task_table: bool,
    total_chan_bytes: u64,
    macos_chan_sync_offset: u64,
) -> Result<(), AotError> {
    if total_chan_bytes == 0 {
        return Ok(());
    }
    asm.mov_imm64(X1, total_chan_bytes);
    asm.sys_mmap_anon_x1();
    asm.str_x_uoff(X0, X28_META, A64_SHARED_CONC_OFF);
    asm.mov_x(X19, X0); // base

    for decl in chans.iter().flatten() {
        if decl.byte_offset > 0 {
            asm.mov_imm64(X9, decl.byte_offset);
            asm.add_x(X10, X19, X9);
        } else {
            asm.mov_x(X10, X19);
        }
        asm.mov_imm64(X9, u64::from(decl.capacity));
        asm.str_w_uoff(X9, X10, A64_CHAN_OFF_CAP);
        asm.movn(X9, 0, 0); // -1
        asm.str_w_uoff(X9, X10, A64_CHAN_OFF_WAKEUP_FD);
        let eb = u32::try_from(decl.elem.region_elem_bytes()).unwrap_or(8);
        asm.movz(X9, eb as u16, 0);
        asm.str_w_uoff(X9, X10, A64_CHAN_OFF_ELEM_BYTES);
    }

    if has_task_table {
        if task_table_offset > 0 {
            asm.mov_imm64(X9, task_table_offset);
            asm.add_x(X10, X19, X9);
        } else {
            asm.mov_x(X10, X19);
        }
        asm.movz(X11, MAX_LIVE_TASKS as u16, 0);
        asm.movz(X9, 1, 0);
        let init_loop = asm.pos();
        asm.str_w_uoff(X9, X10, A64_TASK_OFF_GEN);
        asm.add_imm(X10, X10, A64_TASK_SLOT_BYTES as u16);
        asm.sub_imm(X11, X11, 1);
        let loop_p = asm.cbnz_placeholder(X11);
        asm.patch_b_cond(loop_p, init_loop)?;
    }

    if asm.is_macos && chans.iter().any(Option::is_some) {
        if macos_chan_sync_offset > 0 {
            asm.mov_imm64(X9, macos_chan_sync_offset);
            asm.add_x(X20, X19, X9);
        } else {
            asm.mov_x(X20, X19);
        }
        asm.str_x_uoff(X20, X28_META, A64_MACOS_CHAN_SYNC_OFF);
        asm.mov_x(X0, X20);
        asm.movz(X1, 0, 0);
        asm.darwin_call(DarwinSym::PthreadMutexInit);
        asm.add_imm(X0, X20, 64);
        asm.movz(X1, 0, 0);
        asm.darwin_call(DarwinSym::PthreadCondInit);
    }

    asm.dmb_ish();
    Ok(())
}

/// Loads the 64-byte-aligned channel header address for `chan` into `dst_reg`.
fn emit_a64_chan_load_base(asm: &mut Arm64Asm, dst_reg: u8, chan: AotChanDecl) {
    asm.ldr_x_uoff(dst_reg, X28_META, A64_SHARED_CONC_OFF);
    if chan.byte_offset > 0 {
        asm.mov_imm64(X9, chan.byte_offset);
        asm.add_x(dst_reg, dst_reg, X9);
    }
}

/// Acquires the per-channel atomic spinlock at `[base_reg + 0]` using ARMv8-A `ldar` +
/// `ldaxr`/`stlxr` + `yield` (safe on weak-memory multi-core ARM64). Clobbers `X9, X10, X11`.
fn emit_a64_chan_lock(asm: &mut Arm64Asm, base_reg: u8) -> Result<(), AotError> {
    let spin_pos = asm.pos();
    asm.ldar_w(X9, base_reg);
    let busy_p1 = asm.cbnz_w_placeholder(X9);
    asm.ldaxr_w(X9, base_reg);
    let busy_clrex_p = asm.cbnz_w_placeholder(X9);
    asm.movz(X10, 1, 0);
    asm.stlxr_w(X11, X10, base_reg);
    let retry_p = asm.cbnz_w_placeholder(X11);
    asm.patch_b_cond(retry_p, spin_pos)?;
    let locked_p = asm.b_placeholder();

    let busy_clrex_pos = asm.pos();
    asm.patch_b_cond(busy_clrex_p, busy_clrex_pos)?;
    asm.clrex();

    let yield_pos = asm.pos();
    asm.patch_b_cond(busy_p1, yield_pos)?;
    asm.yield_insn();
    asm.b_to(spin_pos)?;

    let locked_pos = asm.pos();
    asm.patch_b(locked_p, locked_pos)
}

/// Releases the per-channel lock at `[base_reg + 0]` with `stlr wzr` + `dmb ish`.
fn emit_a64_chan_unlock(asm: &mut Arm64Asm, base_reg: u8) {
    asm.stlr_w(XZR, base_reg);
    asm.dmb_ish();
}

/// Waits until `[base_reg + seq_off] != expected_seq_reg` using Linux `SYS_futex` or macOS
/// `pthread_mutex_lock` + re-check + `pthread_cond_wait` + `pthread_mutex_unlock`.
fn emit_a64_chan_futex_wait(asm: &mut Arm64Asm, base_reg: u8, seq_off: u32, expected_seq_reg: u8) {
    if asm.is_macos {
        asm.stp_pre(X22, X23, SP, -16);
        asm.stp_pre(X29_FP, X30_LR, SP, -16);
        asm.ldr_x_uoff(X22, X28_META, A64_MACOS_CHAN_SYNC_OFF);
        asm.mov_x(X0, X22);
        asm.darwin_call(DarwinSym::PthreadMutexLock);
        asm.add_imm(X9, base_reg, seq_off as u16);
        asm.ldar_w(X9, X9);
        asm.cmp_w(X9, expected_seq_reg);
        let skip_wait = asm.b_cond_placeholder(CC_NE);
        asm.add_imm(X0, X22, 64); // &cond
        asm.mov_x(X1, X22); // &mtx
        asm.darwin_call(DarwinSym::PthreadCondWait);
        let skip_wait_pos = asm.pos();
        let _ = asm.patch_b_cond(skip_wait, skip_wait_pos);
        asm.mov_x(X0, X22);
        asm.darwin_call(DarwinSym::PthreadMutexUnlock);
        asm.ldp_post(X29_FP, X30_LR, SP, 16);
        asm.ldp_post(X22, X23, SP, 16);
    } else {
        asm.add_imm(X0, base_reg, seq_off as u16);
        asm.movz(X1, 128, 0); // FUTEX_WAIT_PRIVATE
        asm.mov_w(X2, expected_seq_reg);
        asm.movz(X3, 0, 0);
        asm.movz(X4, 0, 0);
        asm.movz(X5, 0, 0);
        asm.movz(X8, SYS_FUTEX as u16, 0);
        asm.svc0();
    }
}

/// Wakes blocked channel waiters using Linux `SYS_futex(FUTEX_WAKE_PRIVATE)` or macOS
/// `pthread_mutex_lock` + `pthread_cond_broadcast` + `pthread_mutex_unlock`.
fn emit_a64_chan_futex_wake(asm: &mut Arm64Asm, base_reg: u8, seq_off: u32, wake_count: u32) {
    if asm.is_macos {
        asm.stp_pre(X22, X23, SP, -16);
        asm.stp_pre(X29_FP, X30_LR, SP, -16);
        asm.ldr_x_uoff(X22, X28_META, A64_MACOS_CHAN_SYNC_OFF);
        asm.mov_x(X0, X22);
        asm.darwin_call(DarwinSym::PthreadMutexLock);
        asm.add_imm(X0, X22, 64); // &cond
        asm.darwin_call(DarwinSym::PthreadCondBroadcast);
        asm.mov_x(X0, X22);
        asm.darwin_call(DarwinSym::PthreadMutexUnlock);
        asm.ldp_post(X29_FP, X30_LR, SP, 16);
        asm.ldp_post(X22, X23, SP, 16);
    } else {
        asm.add_imm(X0, base_reg, seq_off as u16);
        asm.movz(X1, 129, 0); // FUTEX_WAKE_PRIVATE
        asm.mov_imm64(X2, u64::from(wake_count));
        asm.movz(X3, 0, 0);
        asm.movz(X4, 0, 0);
        asm.movz(X5, 0, 0);
        asm.movz(X8, SYS_FUTEX as u16, 0);
        asm.svc0();
    }
}

/// If `fd_reg >= 0`, signals the bound `eventfd` (Linux `SYS_write(os_fd, &1u64, 8)`, or Darwin
/// atomic `EventfdSlot` increment + non-blocking self-pipe wakeup byte).
fn emit_a64_chan_wakeup_eventfd(asm: &mut Arm64Asm, fd_reg: u8) -> Result<(), AotError> {
    asm.cmp_imm(fd_reg, 0);
    let skip_p = asm.b_cond_placeholder(CC_LT);
    if asm.is_macos {
        asm.stp_pre(X22, X23, SP, -16);
        asm.stp_pre(X29_FP, X30_LR, SP, -16);
        asm.ldr_x_uoff(X22, X28_META, A64_VFD_BASE_OFF);
        asm.movz(X9, A64_MACOS_VFD_AUX_REL as u16, 0);
        asm.add_x(X22, X22, X9);
        asm.add_x_lsl(X22, X22, fd_reg, 4); // &EventfdSlot[guest_vfd]
        asm.add_imm(X23, X22, 12); // &slot.lock
        emit_a64_chan_lock(asm, X23)?;
        asm.ldr_x_uoff(X9, X22, 0); // old counter
        asm.add_imm(X10, X9, 1);
        asm.cmn_imm(X10, 1); // saturate below u64::MAX
        let skip_store = asm.b_cond_placeholder(CC_EQ);
        asm.str_x_uoff(X10, X22, 0);
        let skip_pipe_w = asm.cbnz_placeholder(X9);
        asm.ldrsw_uoff(X9, X22, 8); // write_fd
        asm.cmp_imm(X9, 0);
        let skip_pipe_w2 = asm.b_cond_placeholder(CC_LT);
        let pipe_w_retry = asm.pos();
        asm.movz(X9, 1, 0);
        asm.strb_uoff(X9, X28_META, SC_SCRATCH_IO_OFF as u32);
        asm.ldrsw_uoff(X0, X22, 8); // write_fd
        asm.addr_uoff(X1, X28_META, SC_SCRATCH_IO_OFF as u32);
        asm.movz(X2, 1, 0);
        asm.darwin_call(DarwinSym::Write);
        asm.cmp_imm(X0, 0);
        let pipe_w_ok = asm.b_cond_placeholder(CC_GE);
        asm.darwin_call_errno_neg();
        asm.cmn_imm(X0, 4); // -EINTR
        asm.b_cond_to(CC_EQ, pipe_w_retry)?;
        let after_inc = asm.pos();
        asm.patch_b_cond(skip_store, after_inc)?;
        asm.patch_b_cond(skip_pipe_w, after_inc)?;
        asm.patch_b_cond(skip_pipe_w2, after_inc)?;
        asm.patch_b_cond(pipe_w_ok, after_inc)?;
        emit_a64_chan_unlock(asm, X23);
        asm.ldp_post(X29_FP, X30_LR, SP, 16);
        asm.ldp_post(X22, X23, SP, 16);
    } else {
        asm.movz(X9, 1, 0);
        asm.str_x_uoff(X9, X28_META, SC_SCRATCH_IO_OFF as u32);
        asm.mov_x(X0, fd_reg);
        asm.addr_uoff(X1, X28_META, SC_SCRATCH_IO_OFF as u32);
        asm.movz(X2, 8, 0);
        asm.movz(X8, SYS_WRITE as u16, 0);
        asm.svc0();
    }
    let skip_pos = asm.pos();
    asm.patch_b_cond(skip_p, skip_pos)
}

/// Emits `ChanSend` (`is_blocking = true`) or `ChanTrySend` (`is_blocking = false`) inline,
/// leaving status in `X0`.
fn emit_a64_chan_send_or_trysend(
    asm: &mut Arm64Asm,
    chan: AotChanDecl,
    is_blocking: bool,
    val_home: ScHome,
    src_region_slot: usize,
    spill_base: u32,
) -> Result<(), AotError> {
    if chan.kind == ChanKind::Scalar {
        a64_load_home_gpr(asm, X16, val_home, spill_base);
        asm.str_x_uoff(X16, X28_META, A64_SYS_ARG0_OFF);
    }
    emit_a64_save_callee_to_x28(asm);
    if chan.kind == ChanKind::Scalar {
        asm.ldr_x_uoff(X20, X28_META, A64_SYS_ARG0_OFF);
    }
    emit_a64_chan_load_base(asm, X19, chan);

    let retry_pos = asm.pos();
    emit_a64_chan_lock(asm, X19)?;

    asm.ldr_w_uoff(X9, X19, A64_CHAN_OFF_CLOSED);
    let closed_p = asm.cbnz_w_placeholder(X9);

    asm.ldr_w_uoff(X9, X19, A64_CHAN_OFF_COUNT);
    asm.ldr_w_uoff(X10, X19, A64_CHAN_OFF_CAP);
    asm.cmp_w(X9, X10);
    let has_space_p = asm.b_cond_placeholder(CC_LO);

    // Full path
    let mut done_patches: Vec<(usize, bool)> = Vec::new();
    if is_blocking {
        asm.ldr_w_uoff(X21, X19, A64_CHAN_OFF_NOT_FULL_SEQ);
        emit_a64_chan_unlock(asm, X19);
        emit_a64_chan_futex_wait(asm, X19, A64_CHAN_OFF_NOT_FULL_SEQ, X21);
        asm.b_to(retry_pos)?;
    } else {
        emit_a64_chan_unlock(asm, X19);
        asm.mov_imm64(X0, (-11_i64).cast_unsigned());
        done_patches.push((asm.b_placeholder(), false));
    }

    let has_space_pos = asm.pos();
    asm.patch_b_cond(has_space_p, has_space_pos)?;

    // X9 = tail; X11 = chan_base + 64 + tail * 32
    asm.ldr_w_uoff(X9, X19, A64_CHAN_OFF_TAIL);
    asm.add_imm(X11, X19, 64);
    asm.add_x_lsl(X11, X11, X9, 5);
    match chan.kind {
        ChanKind::Scalar => {
            asm.str_x_uoff(X20, X11, 0);
            asm.str_x_uoff(XZR, X11, 8);
            asm.str_x_uoff(XZR, X11, 16);
        }
        ChanKind::Region => {
            let off_base = sc_region_off(src_region_slot, 0) as u32;
            let off_len = sc_region_off(src_region_slot, 8) as u32;
            let off_cap = sc_region_off(src_region_slot, 16) as u32;
            asm.ldr_x_uoff(X10, X28_META, off_base);
            asm.ldr_x_uoff(X12, X28_META, off_len);
            asm.ldr_x_uoff(X13, X28_META, off_cap);
            asm.str_x_uoff(X10, X11, 0);
            asm.str_x_uoff(X12, X11, 8);
            asm.str_x_uoff(X13, X11, 16);
            asm.str_x_uoff(XZR, X28_META, off_base);
            asm.str_x_uoff(XZR, X28_META, off_len);
            asm.str_x_uoff(XZR, X28_META, off_cap);
        }
    }

    // tail = (tail + 1 == cap) ? 0 : tail + 1; count += 1; not_empty_seq += 1
    asm.add_w_imm(X9, X9, 1);
    asm.ldr_w_uoff(X10, X19, A64_CHAN_OFF_CAP);
    asm.cmp_w(X9, X10);
    asm.csel_w(X9, XZR, X9, CC_EQ);
    asm.str_w_uoff(X9, X19, A64_CHAN_OFF_TAIL);

    asm.ldr_w_uoff(X9, X19, A64_CHAN_OFF_COUNT);
    asm.add_w_imm(X9, X9, 1);
    asm.str_w_uoff(X9, X19, A64_CHAN_OFF_COUNT);

    asm.ldr_w_uoff(X9, X19, A64_CHAN_OFF_NOT_EMPTY_SEQ);
    asm.add_w_imm(X9, X9, 1);
    asm.str_w_uoff(X9, X19, A64_CHAN_OFF_NOT_EMPTY_SEQ);

    // Signal bound eventfd while still holding the channel lock.
    asm.ldrsw_uoff(X21, X19, A64_CHAN_OFF_WAKEUP_FD);
    emit_a64_chan_wakeup_eventfd(asm, X21)?;
    emit_a64_chan_unlock(asm, X19);
    emit_a64_chan_futex_wake(asm, X19, A64_CHAN_OFF_NOT_EMPTY_SEQ, 1);
    asm.movz(X0, 0, 0);
    done_patches.push((asm.b_placeholder(), false));

    let closed_pos = asm.pos();
    asm.patch_b_cond(closed_p, closed_pos)?;
    emit_a64_chan_unlock(asm, X19);
    if is_blocking && chan.kind == ChanKind::Region {
        let off_base = sc_region_off(src_region_slot, 0) as u32;
        let off_len = sc_region_off(src_region_slot, 8) as u32;
        let off_cap = sc_region_off(src_region_slot, 16) as u32;
        asm.ldr_x_uoff(X1, X28_META, off_cap);
        let skip_unmap_p = asm.cbz_placeholder(X1);
        asm.ldr_x_uoff(X0, X28_META, off_base);
        asm.sys_munmap_x0_x1();
        let skip_unmap_pos = asm.pos();
        asm.patch_b_cond(skip_unmap_p, skip_unmap_pos)?;
        asm.str_x_uoff(XZR, X28_META, off_base);
        asm.str_x_uoff(XZR, X28_META, off_len);
        asm.str_x_uoff(XZR, X28_META, off_cap);
    }
    asm.mov_imm64(X0, (-32_i64).cast_unsigned());

    let done_pos = asm.pos();
    a64_patch_branch_list(asm, &done_patches, done_pos)?;
    emit_a64_restore_callee_from_x28(asm);
    Ok(())
}

/// Shared out-of-line stub for `ChanSend` / `ChanTrySend` on `ChanKind::Region` channels.
/// Calling convention: `X0 = chan.byte_offset`, `X1 = slot_off`, returns `X0`.
fn emit_a64_chan_send_region_stub(
    asm: &mut Arm64Asm,
    is_blocking: bool,
    shared_lib: bool,
) -> Result<(), AotError> {
    emit_a64_save_callee_to_x28(asm);
    if shared_lib {
        emit_a64_check_not_pinned(asm, X1);
    }
    asm.ldr_x_uoff(X19, X28_META, A64_SHARED_CONC_OFF);
    asm.add_x(X19, X19, X0); // chan_base
    asm.add_x(X20, X28_META, X1); // &region_desc

    let retry_pos = asm.pos();
    emit_a64_chan_lock(asm, X19)?;

    asm.ldr_w_uoff(X9, X19, A64_CHAN_OFF_CLOSED);
    let closed_p = asm.cbnz_w_placeholder(X9);

    asm.ldr_w_uoff(X9, X19, A64_CHAN_OFF_COUNT);
    asm.ldr_w_uoff(X10, X19, A64_CHAN_OFF_CAP);
    asm.cmp_w(X9, X10);
    let has_space_p = asm.b_cond_placeholder(CC_LO);

    let mut done_patches: Vec<(usize, bool)> = Vec::new();
    if is_blocking {
        asm.ldr_w_uoff(X21, X19, A64_CHAN_OFF_NOT_FULL_SEQ);
        emit_a64_chan_unlock(asm, X19);
        emit_a64_chan_futex_wait(asm, X19, A64_CHAN_OFF_NOT_FULL_SEQ, X21);
        asm.b_to(retry_pos)?;
    } else {
        emit_a64_chan_unlock(asm, X19);
        asm.mov_imm64(X0, (-11_i64).cast_unsigned());
        done_patches.push((asm.b_placeholder(), false));
    }

    let has_space_pos = asm.pos();
    asm.patch_b_cond(has_space_p, has_space_pos)?;

    asm.ldr_w_uoff(X9, X19, A64_CHAN_OFF_TAIL);
    asm.add_imm(X11, X19, 64);
    asm.add_x_lsl(X11, X11, X9, 5);
    asm.ldr_x_uoff(X10, X20, 0);
    asm.ldr_x_uoff(X12, X20, 8);
    asm.ldr_x_uoff(X13, X20, 16);
    asm.str_x_uoff(X10, X11, 0);
    asm.str_x_uoff(X12, X11, 8);
    asm.str_x_uoff(X13, X11, 16);
    asm.str_x_uoff(XZR, X20, 0);
    asm.str_x_uoff(XZR, X20, 8);
    asm.str_x_uoff(XZR, X20, 16);

    asm.add_w_imm(X9, X9, 1);
    asm.ldr_w_uoff(X10, X19, A64_CHAN_OFF_CAP);
    asm.cmp_w(X9, X10);
    asm.csel_w(X9, XZR, X9, CC_EQ);
    asm.str_w_uoff(X9, X19, A64_CHAN_OFF_TAIL);

    asm.ldr_w_uoff(X9, X19, A64_CHAN_OFF_COUNT);
    asm.add_w_imm(X9, X9, 1);
    asm.str_w_uoff(X9, X19, A64_CHAN_OFF_COUNT);

    asm.ldr_w_uoff(X9, X19, A64_CHAN_OFF_NOT_EMPTY_SEQ);
    asm.add_w_imm(X9, X9, 1);
    asm.str_w_uoff(X9, X19, A64_CHAN_OFF_NOT_EMPTY_SEQ);

    asm.ldrsw_uoff(X21, X19, A64_CHAN_OFF_WAKEUP_FD);
    emit_a64_chan_wakeup_eventfd(asm, X21)?;
    emit_a64_chan_unlock(asm, X19);
    emit_a64_chan_futex_wake(asm, X19, A64_CHAN_OFF_NOT_EMPTY_SEQ, 1);
    asm.movz(X0, 0, 0);
    done_patches.push((asm.b_placeholder(), false));

    let closed_pos = asm.pos();
    asm.patch_b_cond(closed_p, closed_pos)?;
    emit_a64_chan_unlock(asm, X19);
    if is_blocking {
        asm.ldr_x_uoff(X1, X20, 16);
        let skip_unmap_p = asm.cbz_placeholder(X1);
        asm.ldr_x_uoff(X0, X20, 0);
        asm.sys_munmap_x0_x1();
        let skip_unmap_pos = asm.pos();
        asm.patch_b_cond(skip_unmap_p, skip_unmap_pos)?;
        asm.str_x_uoff(XZR, X20, 0);
        asm.str_x_uoff(XZR, X20, 8);
        asm.str_x_uoff(XZR, X20, 16);
    }
    asm.mov_imm64(X0, (-32_i64).cast_unsigned());

    let done_pos = asm.pos();
    a64_patch_branch_list(asm, &done_patches, done_pos)?;
    emit_a64_restore_callee_from_x28(asm);
    asm.ret();
    Ok(())
}

/// Emits `ChanRecv` (`is_blocking = true`) or `ChanTryRecv` (`is_blocking = false`) inline,
/// leaving status in `X0`.
fn emit_a64_chan_recv_or_tryrecv(
    asm: &mut Arm64Asm,
    chan: AotChanDecl,
    is_blocking: bool,
    dst_region_slot: usize,
) -> Result<(), AotError> {
    emit_a64_save_callee_to_x28(asm);
    emit_a64_chan_load_base(asm, X19, chan);

    let retry_pos = asm.pos();
    emit_a64_chan_lock(asm, X19)?;

    asm.ldr_w_uoff(X9, X19, A64_CHAN_OFF_COUNT);
    let has_item_p = asm.cbnz_w_placeholder(X9);

    asm.ldr_w_uoff(X9, X19, A64_CHAN_OFF_CLOSED);
    let closed_empty_p = asm.cbnz_w_placeholder(X9);

    let mut done_patches: Vec<(usize, bool)> = Vec::new();
    if is_blocking {
        asm.ldr_w_uoff(X21, X19, A64_CHAN_OFF_NOT_EMPTY_SEQ);
        emit_a64_chan_unlock(asm, X19);
        emit_a64_chan_futex_wait(asm, X19, A64_CHAN_OFF_NOT_EMPTY_SEQ, X21);
        asm.b_to(retry_pos)?;
    } else {
        emit_a64_chan_unlock(asm, X19);
        match chan.kind {
            ChanKind::Scalar => asm.str_x_uoff(XZR, X28_META, A64_LAST_CHAN_VAL_OFF),
            ChanKind::Region => {
                asm.str_x_uoff(XZR, X28_META, sc_region_off(dst_region_slot, 0) as u32);
                asm.str_x_uoff(XZR, X28_META, sc_region_off(dst_region_slot, 8) as u32);
                asm.str_x_uoff(XZR, X28_META, sc_region_off(dst_region_slot, 16) as u32);
            }
        }
        asm.mov_imm64(X0, (-11_i64).cast_unsigned());
        done_patches.push((asm.b_placeholder(), false));
    }

    let closed_empty_pos = asm.pos();
    asm.patch_b_cond(closed_empty_p, closed_empty_pos)?;
    emit_a64_chan_unlock(asm, X19);
    match chan.kind {
        ChanKind::Scalar => asm.str_x_uoff(XZR, X28_META, A64_LAST_CHAN_VAL_OFF),
        ChanKind::Region => {
            asm.str_x_uoff(XZR, X28_META, sc_region_off(dst_region_slot, 0) as u32);
            asm.str_x_uoff(XZR, X28_META, sc_region_off(dst_region_slot, 8) as u32);
            asm.str_x_uoff(XZR, X28_META, sc_region_off(dst_region_slot, 16) as u32);
        }
    }
    asm.movz(X0, 0, 0);
    done_patches.push((asm.b_placeholder(), false));

    let has_item_pos = asm.pos();
    asm.patch_b_cond(has_item_p, has_item_pos)?;

    asm.ldr_w_uoff(X9, X19, A64_CHAN_OFF_HEAD);
    asm.add_imm(X11, X19, 64);
    asm.add_x_lsl(X11, X11, X9, 5);
    match chan.kind {
        ChanKind::Scalar => {
            asm.ldr_x_uoff(X10, X11, 0);
            asm.str_x_uoff(X10, X28_META, A64_LAST_CHAN_VAL_OFF);
        }
        ChanKind::Region => {
            asm.ldr_x_uoff(X10, X11, 0);
            asm.ldr_x_uoff(X12, X11, 8);
            asm.ldr_x_uoff(X13, X11, 16);
            asm.str_x_uoff(X10, X28_META, sc_region_off(dst_region_slot, 0) as u32);
            asm.str_x_uoff(X12, X28_META, sc_region_off(dst_region_slot, 8) as u32);
            asm.str_x_uoff(X13, X28_META, sc_region_off(dst_region_slot, 16) as u32);
        }
    }

    asm.add_w_imm(X9, X9, 1);
    asm.ldr_w_uoff(X10, X19, A64_CHAN_OFF_CAP);
    asm.cmp_w(X9, X10);
    asm.csel_w(X9, XZR, X9, CC_EQ);
    asm.str_w_uoff(X9, X19, A64_CHAN_OFF_HEAD);

    asm.ldr_w_uoff(X9, X19, A64_CHAN_OFF_COUNT);
    asm.sub_w_imm(X9, X9, 1);
    asm.str_w_uoff(X9, X19, A64_CHAN_OFF_COUNT);

    asm.ldr_w_uoff(X9, X19, A64_CHAN_OFF_NOT_FULL_SEQ);
    asm.add_w_imm(X9, X9, 1);
    asm.str_w_uoff(X9, X19, A64_CHAN_OFF_NOT_FULL_SEQ);

    emit_a64_chan_unlock(asm, X19);
    emit_a64_chan_futex_wake(asm, X19, A64_CHAN_OFF_NOT_FULL_SEQ, 1);
    asm.movz(X0, 1, 0);

    let done_pos = asm.pos();
    a64_patch_branch_list(asm, &done_patches, done_pos)?;
    emit_a64_restore_callee_from_x28(asm);
    Ok(())
}

/// Shared out-of-line stub for `ChanRecv` / `ChanTryRecv` on `ChanKind::Region` channels.
/// Calling convention: `X0 = chan.byte_offset`, `X1 = slot_off`, returns `X0`.
fn emit_a64_chan_recv_region_stub(
    asm: &mut Arm64Asm,
    is_blocking: bool,
    shared_lib: bool,
) -> Result<(), AotError> {
    emit_a64_save_callee_to_x28(asm);
    if shared_lib {
        emit_a64_check_not_pinned(asm, X1);
    }
    asm.ldr_x_uoff(X19, X28_META, A64_SHARED_CONC_OFF);
    asm.add_x(X19, X19, X0); // chan_base
    asm.add_x(X20, X28_META, X1); // &dst_desc

    let retry_pos = asm.pos();
    emit_a64_chan_lock(asm, X19)?;

    asm.ldr_w_uoff(X9, X19, A64_CHAN_OFF_COUNT);
    let has_item_p = asm.cbnz_w_placeholder(X9);

    asm.ldr_w_uoff(X9, X19, A64_CHAN_OFF_CLOSED);
    let closed_empty_p = asm.cbnz_w_placeholder(X9);

    let mut done_patches: Vec<(usize, bool)> = Vec::new();
    if is_blocking {
        asm.ldr_w_uoff(X21, X19, A64_CHAN_OFF_NOT_EMPTY_SEQ);
        emit_a64_chan_unlock(asm, X19);
        emit_a64_chan_futex_wait(asm, X19, A64_CHAN_OFF_NOT_EMPTY_SEQ, X21);
        asm.b_to(retry_pos)?;
    } else {
        emit_a64_chan_unlock(asm, X19);
        asm.str_x_uoff(XZR, X20, 0);
        asm.str_x_uoff(XZR, X20, 8);
        asm.str_x_uoff(XZR, X20, 16);
        asm.mov_imm64(X0, (-11_i64).cast_unsigned());
        done_patches.push((asm.b_placeholder(), false));
    }

    let closed_empty_pos = asm.pos();
    asm.patch_b_cond(closed_empty_p, closed_empty_pos)?;
    emit_a64_chan_unlock(asm, X19);
    asm.str_x_uoff(XZR, X20, 0);
    asm.str_x_uoff(XZR, X20, 8);
    asm.str_x_uoff(XZR, X20, 16);
    asm.movz(X0, 0, 0);
    done_patches.push((asm.b_placeholder(), false));

    let has_item_pos = asm.pos();
    asm.patch_b_cond(has_item_p, has_item_pos)?;

    asm.ldr_w_uoff(X9, X19, A64_CHAN_OFF_HEAD);
    asm.add_imm(X11, X19, 64);
    asm.add_x_lsl(X11, X11, X9, 5);
    asm.ldr_x_uoff(X10, X11, 0);
    asm.ldr_x_uoff(X12, X11, 8);
    asm.ldr_x_uoff(X13, X11, 16);
    asm.str_x_uoff(X10, X20, 0);
    asm.str_x_uoff(X12, X20, 8);
    asm.str_x_uoff(X13, X20, 16);

    asm.add_w_imm(X9, X9, 1);
    asm.ldr_w_uoff(X10, X19, A64_CHAN_OFF_CAP);
    asm.cmp_w(X9, X10);
    asm.csel_w(X9, XZR, X9, CC_EQ);
    asm.str_w_uoff(X9, X19, A64_CHAN_OFF_HEAD);

    asm.ldr_w_uoff(X9, X19, A64_CHAN_OFF_COUNT);
    asm.sub_w_imm(X9, X9, 1);
    asm.str_w_uoff(X9, X19, A64_CHAN_OFF_COUNT);

    asm.ldr_w_uoff(X9, X19, A64_CHAN_OFF_NOT_FULL_SEQ);
    asm.add_w_imm(X9, X9, 1);
    asm.str_w_uoff(X9, X19, A64_CHAN_OFF_NOT_FULL_SEQ);

    emit_a64_chan_unlock(asm, X19);
    emit_a64_chan_futex_wake(asm, X19, A64_CHAN_OFF_NOT_FULL_SEQ, 1);
    asm.movz(X0, 1, 0);

    let done_pos = asm.pos();
    a64_patch_branch_list(asm, &done_patches, done_pos)?;
    emit_a64_restore_callee_from_x28(asm);
    asm.ret();
    Ok(())
}

/// Shared body for `ChanClose` (`X0 = chan.byte_offset`, returns `X0 = 0`).
fn emit_a64_chan_close_body(asm: &mut Arm64Asm) -> Result<(), AotError> {
    emit_a64_save_callee_to_x28(asm);
    asm.ldr_x_uoff(X19, X28_META, A64_SHARED_CONC_OFF);
    asm.add_x(X19, X19, X0);
    emit_a64_chan_lock(asm, X19)?;
    asm.movz(X9, 1, 0);
    asm.str_w_uoff(X9, X19, A64_CHAN_OFF_CLOSED);
    asm.ldr_w_uoff(X9, X19, A64_CHAN_OFF_NOT_EMPTY_SEQ);
    asm.add_w_imm(X9, X9, 1);
    asm.str_w_uoff(X9, X19, A64_CHAN_OFF_NOT_EMPTY_SEQ);
    asm.ldr_w_uoff(X9, X19, A64_CHAN_OFF_NOT_FULL_SEQ);
    asm.add_w_imm(X9, X9, 1);
    asm.str_w_uoff(X9, X19, A64_CHAN_OFF_NOT_FULL_SEQ);
    asm.ldrsw_uoff(X21, X19, A64_CHAN_OFF_WAKEUP_FD);
    emit_a64_chan_wakeup_eventfd(asm, X21)?;
    emit_a64_chan_unlock(asm, X19);
    emit_a64_chan_futex_wake(asm, X19, A64_CHAN_OFF_NOT_EMPTY_SEQ, i32::MAX as u32);
    emit_a64_chan_futex_wake(asm, X19, A64_CHAN_OFF_NOT_FULL_SEQ, i32::MAX as u32);
    asm.movz(X0, 0, 0);
    emit_a64_restore_callee_from_x28(asm);
    Ok(())
}

/// Emits `SysEventfd(initval, flags)` via `SYS_eventfd2 (19)` with VFD allocation.
fn emit_a64_sys_eventfd(
    asm: &mut Arm64Asm,
    initval_home: ScHome,
    flags_home: ScHome,
    spill_base: u32,
) -> Result<(), AotError> {
    a64_load_home_gpr(asm, X16, initval_home, spill_base);
    asm.str_x_uoff(X16, X28_META, A64_SYS_ARG0_OFF);
    a64_load_home_gpr(asm, X16, flags_home, spill_base);
    asm.str_x_uoff(X16, X28_META, A64_SYS_ARG1_OFF);

    emit_a64_save_callee_to_x28(asm);

    let mut einval_patches: Vec<(usize, bool)> = Vec::new();
    let mut emfile_patches: Vec<(usize, bool)> = Vec::new();

    // 1. Validate 0 <= initval <= u32::MAX.
    asm.ldr_x_uoff(X20, X28_META, A64_SYS_ARG0_OFF);
    asm.lsr_imm(X9, X20, 32);
    einval_patches.push((asm.cbnz_placeholder(X9), true));

    // 2. Validate flags subset of ALLOWED_EVENTFD_FLAGS.
    asm.ldr_x_uoff(X22, X28_META, A64_SYS_ARG1_OFF);
    asm.mov_imm64(X9, (!ALLOWED_EVENTFD_FLAGS).cast_unsigned());
    asm.tst_x(X22, X9);
    einval_patches.push((asm.b_cond_placeholder(CC_NE), true));

    // 3. Claim VFD slot in X24.
    emit_a64_vfd_alloc_slot_x24(asm, &mut emfile_patches)?;

    let mut release_fail_patches: Vec<(usize, bool)> = Vec::new();
    if asm.is_macos {
        // 4. Create Darwin self-pipe pair via `_pipe`, relocate both ends >= 3, apply FD_CLOEXEC | O_NONBLOCK.
        asm.addr_uoff(X0, X28_META, A64_NET_SCRATCH_OFF);
        asm.darwin_call(DarwinSym::Pipe);
        asm.sxtw(X0, X0);
        asm.cmp_imm(X0, 0);
        let pipe_ok = asm.b_cond_placeholder(CC_GE);
        asm.darwin_call_errno_neg();
        release_fail_patches.push((asm.b_placeholder(), false));
        let pipe_ok_pos = asm.pos();
        asm.patch_b_cond(pipe_ok, pipe_ok_pos)?;

        asm.ldrsw_uoff(X25, X28_META, A64_NET_SCRATCH_OFF); // read_fd
        asm.ldrsw_uoff(X26, X28_META, A64_NET_SCRATCH_OFF + 4); // write_fd

        let mut close_w_fail: Vec<(usize, bool)> = Vec::new();
        asm.mov_x(X0, X25);
        emit_a64_relocate_os_fd_ge3(asm, &mut close_w_fail)?;
        asm.mov_x(X25, X0);

        let mut close_r_fail: Vec<(usize, bool)> = Vec::new();
        asm.mov_x(X0, X26);
        emit_a64_relocate_os_fd_ge3(asm, &mut close_r_fail)?;
        asm.mov_x(X26, X0);
        let reloc_ok_p = asm.b_placeholder();

        let close_w_pos = asm.pos();
        a64_patch_branch_list(asm, &close_w_fail, close_w_pos)?;
        asm.mov_x(X23, X0); // save -errno
        asm.mov_x(X0, X26);
        asm.darwin_call(DarwinSym::Close);
        asm.mov_x(X0, X23);
        release_fail_patches.push((asm.b_placeholder(), false));

        let close_r_pos = asm.pos();
        a64_patch_branch_list(asm, &close_r_fail, close_r_pos)?;
        asm.mov_x(X23, X0); // save -errno
        asm.mov_x(X0, X25);
        asm.darwin_call(DarwinSym::Close);
        asm.mov_x(X0, X23);
        release_fail_patches.push((asm.b_placeholder(), false));

        let reloc_ok_pos = asm.pos();
        asm.patch_b(reloc_ok_p, reloc_ok_pos)?;

        for fd_r in [X25, X26] {
            asm.movz(X9, DARWIN_FD_CLOEXEC, 0);
            asm.darwin_fcntl_variadic(fd_r, DARWIN_F_SETFD, X9);
            asm.movz(X9, DARWIN_O_NONBLOCK as u16, 0);
            asm.darwin_fcntl_variadic(fd_r, DARWIN_F_SETFL, X9);
        }

        // Populate VFD_AUX[vfd] = { counter: X20, write_fd: X26, lock: 0 }.
        asm.ldr_x_uoff(X9, X28_META, A64_VFD_BASE_OFF);
        asm.movz(X10, A64_MACOS_VFD_AUX_REL as u16, 0);
        asm.add_x(X9, X9, X10);
        asm.add_x_lsl(X9, X9, X24, 4);
        asm.str_x_uoff(X20, X9, 0); // counter = initval
        asm.str_w_uoff(X26, X9, 8); // write_fd
        asm.str_w_uoff(XZR, X9, 12); // lock = 0

        // If initval > 0, prime self-pipe with 1 byte so kqueue EVFILT_READ fires immediately.
        let skip_prime = asm.cbz_placeholder(X20);
        let prime_retry = asm.pos();
        asm.movz(X9, 1, 0);
        asm.strb_uoff(X9, X28_META, SC_SCRATCH_IO_OFF as u32);
        asm.mov_x(X0, X26);
        asm.addr_uoff(X1, X28_META, SC_SCRATCH_IO_OFF as u32);
        asm.movz(X2, 1, 0);
        asm.darwin_call(DarwinSym::Write);
        asm.cmp_imm(X0, 0);
        let prime_ok = asm.b_cond_placeholder(CC_GE);
        asm.darwin_call_errno_neg();
        asm.cmn_imm(X0, 4); // -EINTR
        asm.b_cond_to(CC_EQ, prime_retry)?;
        let skip_prime_pos = asm.pos();
        asm.patch_b_cond(skip_prime, skip_prime_pos)?;
        asm.patch_b_cond(prime_ok, skip_prime_pos)?;

        asm.movz(
            X9,
            (A64_VFD_KIND_EVENTFD | A64_VFD_CAN_READ | A64_VFD_CAN_WRITE) as u16,
            0,
        );
        asm.tst_bit(X22, 11); // SYS_EFD_NONBLOCK = 0x800 (bit 11)
        asm.b_cond_insns(CC_EQ, 2);
        asm.orr_x_imm_bit(X9, X9, A64_VFD_EVENTFD_NONBLOCK_BIT);
        emit_a64_vfd_publish_x24(asm, X25, X9);
    } else {
        // 4. SYS_eventfd2(initval, flags | EFD_CLOEXEC).
        asm.mov_x(X0, X20);
        asm.mov_imm64(X9, SYS_EFD_CLOEXEC.cast_unsigned());
        asm.orr_x(X1, X22, X9);
        asm.movz(X8, SYS_EVENTFD2 as u16, 0);
        asm.svc0();

        asm.cmp_imm(X0, 0);
        release_fail_patches.push((asm.b_cond_placeholder(CC_LT), true));
        emit_a64_relocate_os_fd_ge3(asm, &mut release_fail_patches)?;

        asm.movz(
            X9,
            (A64_VFD_KIND_EVENTFD | A64_VFD_CAN_READ | A64_VFD_CAN_WRITE) as u16,
            0,
        );
        emit_a64_vfd_publish_x24(asm, X0, X9);
    }
    asm.mov_x(X0, X24);
    let mut done_patches = vec![(asm.b_placeholder(), false)];

    let release_fail_pos = asm.pos();
    a64_patch_branch_list(asm, &release_fail_patches, release_fail_pos)?;
    emit_a64_vfd_release_x24(asm);
    done_patches.push((asm.b_placeholder(), false));

    emit_a64_error_stubs(
        asm,
        &[(&einval_patches, -22), (&emfile_patches, -24)],
        &mut done_patches,
    )?;

    let done_pos = asm.pos();
    a64_patch_branch_list(asm, &done_patches, done_pos)?;
    emit_a64_restore_callee_from_x28(asm);
    Ok(())
}

/// Shared body for `ChanBindEventfd(chan, evfd)`.
/// Expects `[X28_META + A64_SYS_ARG0_OFF] = evfd`, `[X28_META + A64_SYS_ARG1_OFF] = chan.byte_offset`.
fn emit_a64_chan_bind_eventfd_body(
    asm: &mut Arm64Asm,
    has_vfd_table: bool,
) -> Result<(), AotError> {
    emit_a64_save_callee_to_x28(asm);

    let mut ebadf_patches: Vec<(usize, bool)> = Vec::new();
    let mut einval_patches: Vec<(usize, bool)> = Vec::new();
    let mut done_patches: Vec<(usize, bool)> = Vec::new();

    asm.ldr_x_uoff(X22, X28_META, A64_SYS_ARG0_OFF); // evfd
    asm.cmn_imm(X22, 1); // evfd == -1 (unbind)
    let check_vfd_p = asm.b_cond_placeholder(CC_NE);

    asm.ldr_x_uoff(X19, X28_META, A64_SHARED_CONC_OFF);
    asm.ldr_x_uoff(X9, X28_META, A64_SYS_ARG1_OFF);
    asm.add_x(X19, X19, X9);
    emit_a64_chan_lock(asm, X19)?;
    asm.movn(X9, 0, 0); // -1
    asm.str_w_uoff(X9, X19, A64_CHAN_OFF_WAKEUP_FD);
    emit_a64_chan_unlock(asm, X19);
    asm.movz(X0, 0, 0);
    done_patches.push((asm.b_placeholder(), false));

    let check_vfd_pos = asm.pos();
    asm.patch_b_cond(check_vfd_p, check_vfd_pos)?;
    asm.cmp_imm(X22, 0);
    ebadf_patches.push((asm.b_cond_placeholder(CC_LT), true));
    asm.cmp_imm(X22, 2);
    einval_patches.push((asm.b_cond_placeholder(CC_LS), true));

    if !has_vfd_table {
        ebadf_patches.push((asm.b_placeholder(), false));
    } else {
        asm.cmp_imm(X22, A64_VFD_MAX_FDS as u16);
        ebadf_patches.push((asm.b_cond_placeholder(CC_HS), true));

        // Lock channel BEFORE acquiring VFD slot with 64-bit `ldar` so concurrent SysClose(evfd)
        // cannot leave a stale closed OS fd stored in CHAN_OFF_WAKEUP_FD.
        asm.ldr_x_uoff(X19, X28_META, A64_SHARED_CONC_OFF);
        asm.ldr_x_uoff(X9, X28_META, A64_SYS_ARG1_OFF);
        asm.add_x(X19, X19, X9);
        emit_a64_chan_lock(asm, X19)?;

        asm.ldr_x_uoff(X10, X28_META, A64_VFD_BASE_OFF);
        asm.add_x_lsl(X10, X10, X22, 3);
        asm.ldar_x(X9, X10); // atomic 64-bit acquire load: w9 = os_fd, high32 = tag_flags
        asm.asr_imm(X11, X9, 32); // signed tag_flags
        asm.cmp_imm(X11, 0);
        let unlock_ebadf_p = asm.b_cond_placeholder(CC_LE);
        asm.and_w_low_bits(X12, X11, 4);
        asm.cmp_w_imm(X12, A64_VFD_KIND_EVENTFD as u16);
        let unlock_einval_p = asm.b_cond_placeholder(CC_NE);

        if asm.is_macos {
            // Store guest VFD index (`X22`) so `emit_a64_chan_wakeup_eventfd` indexes `VFD_AUX[vfd]`.
            asm.str_w_uoff(X22, X19, A64_CHAN_OFF_WAKEUP_FD);
        } else {
            asm.str_w_uoff(X9, X19, A64_CHAN_OFF_WAKEUP_FD);
        }
        emit_a64_chan_unlock(asm, X19);
        asm.movz(X0, 0, 0);
        done_patches.push((asm.b_placeholder(), false));

        let unlock_ebadf_pos = asm.pos();
        asm.patch_b_cond(unlock_ebadf_p, unlock_ebadf_pos)?;
        emit_a64_chan_unlock(asm, X19);
        ebadf_patches.push((asm.b_placeholder(), false));

        let unlock_einval_pos = asm.pos();
        asm.patch_b_cond(unlock_einval_p, unlock_einval_pos)?;
        emit_a64_chan_unlock(asm, X19);
        einval_patches.push((asm.b_placeholder(), false));
    }

    emit_a64_error_stubs(
        asm,
        &[(&ebadf_patches, -9), (&einval_patches, -22)],
        &mut done_patches,
    )?;

    let done_pos = asm.pos();
    a64_patch_branch_list(asm, &done_patches, done_pos)?;
    emit_a64_restore_callee_from_x28(asm);
    Ok(())
}

/// Emits `SysCpuCount` via `SYS_sched_getaffinity (123)` into `[X28_META + A64_SYS_STRUCT_OFF..+128)`,
/// counting set CPU bits and clamping the result to `>= 1`.
fn emit_a64_sys_cpu_count(asm: &mut Arm64Asm) -> Result<(), AotError> {
    emit_a64_save_callee_to_x28(asm);

    if asm.is_macos {
        asm.movz(X0, DARWIN_SC_NPROCESSORS_ONLN, 0);
        asm.darwin_call(DarwinSym::Sysconf);
        asm.movz(X9, 1, 0);
        asm.cmp_imm(X0, 1);
        asm.csel_x(X0, X9, X0, CC_LT);
        emit_a64_restore_callee_from_x28(asm);
        return Ok(());
    }

    // Zero 128 bytes (16 qwords).
    asm.addr_uoff(X9, X28_META, A64_SYS_STRUCT_OFF);
    asm.movz(X10, 16, 0);
    let zloop = asm.pos();
    asm.str_xzr_post8(X9);
    asm.sub_imm(X10, X10, 1);
    let zp = asm.cbnz_placeholder(X10);
    asm.patch_b_cond(zp, zloop)?;

    // SYS_sched_getaffinity(0, 128, &buf)
    asm.movz(X0, 0, 0);
    asm.movz(X1, 128, 0);
    asm.addr_uoff(X2, X28_META, A64_SYS_STRUCT_OFF);
    asm.movz(X8, SYS_SCHED_GETAFFINITY as u16, 0);
    asm.svc0();

    asm.cmp_imm(X0, 0);
    let fallback_p = asm.b_cond_placeholder(CC_LE);

    asm.addr_uoff(X9, X28_META, A64_SYS_STRUCT_OFF);
    asm.movz(X0, 0, 0); // total count
    asm.movz(X10, 16, 0); // qword counter
    let qloop = asm.pos();
    asm.ldr_x_uoff(X11, X9, 0);
    let bloop = asm.pos();
    let next_q_p = asm.cbz_placeholder(X11);
    asm.sub_imm(X12, X11, 1);
    asm.and_x(X11, X11, X12);
    asm.add_imm(X0, X0, 1);
    asm.b_to(bloop)?;

    let next_q_pos = asm.pos();
    asm.patch_b_cond(next_q_p, next_q_pos)?;
    asm.add_imm(X9, X9, 8);
    asm.sub_imm(X10, X10, 1);
    let qp = asm.cbnz_placeholder(X10);
    asm.patch_b_cond(qp, qloop)?;

    // Clamp >= 1
    asm.movz(X9, 1, 0);
    asm.cmp_imm(X0, 1);
    asm.csel_x(X0, X9, X0, CC_LT);
    let done_p = asm.b_placeholder();

    let fallback_pos = asm.pos();
    asm.patch_b_cond(fallback_p, fallback_pos)?;
    asm.movz(X0, 1, 0);

    let done_pos = asm.pos();
    asm.patch_b(done_p, done_pos)?;
    emit_a64_restore_callee_from_x28(asm);
    Ok(())
}

/// Closes and wakes all declared MPMC channels in `shared_conc` on AArch64 (preserving `X19..=X22`).
fn emit_a64_close_all_chans(
    asm: &mut Arm64Asm,
    chans: &[Option<AotChanDecl>; MAX_CHAN_SLOTS],
) -> Result<(), AotError> {
    if !chans.iter().any(Option::is_some) {
        return Ok(());
    }
    asm.stp_pre(X19, X20, SP, -16);
    asm.stp_pre(X21, X22, SP, -16);
    for chan_opt in chans {
        let Some(chan) = *chan_opt else {
            continue;
        };
        asm.ldr_x_uoff(X19, X28_META, A64_SHARED_CONC_OFF);
        if chan.byte_offset > 0 {
            asm.mov_imm64(X9, chan.byte_offset);
            asm.add_x(X19, X19, X9);
        }
        emit_a64_chan_lock(asm, X19)?;
        asm.movz(X9, 1, 0);
        asm.str_w_uoff(X9, X19, A64_CHAN_OFF_CLOSED);
        asm.ldr_w_uoff(X9, X19, A64_CHAN_OFF_NOT_EMPTY_SEQ);
        asm.add_w_imm(X9, X9, 1);
        asm.str_w_uoff(X9, X19, A64_CHAN_OFF_NOT_EMPTY_SEQ);
        asm.ldr_w_uoff(X9, X19, A64_CHAN_OFF_NOT_FULL_SEQ);
        asm.add_w_imm(X9, X9, 1);
        asm.str_w_uoff(X9, X19, A64_CHAN_OFF_NOT_FULL_SEQ);
        asm.ldrsw_uoff(X21, X19, A64_CHAN_OFF_WAKEUP_FD);
        emit_a64_chan_wakeup_eventfd(asm, X21)?;
        emit_a64_chan_unlock(asm, X19);
        emit_a64_chan_futex_wake(asm, X19, A64_CHAN_OFF_NOT_EMPTY_SEQ, i32::MAX as u32);
        emit_a64_chan_futex_wake(asm, X19, A64_CHAN_OFF_NOT_FULL_SEQ, i32::MAX as u32);
    }
    asm.ldp_post(X21, X22, SP, 16);
    asm.ldp_post(X19, X20, SP, 16);
    Ok(())
}

/// Emits the shared POSIX `pthread_create` worker entry trampoline (`void *fn(void *startup_ptr)`)
/// on `AArch64`. Preserves `tpidr_el0` (`libc` TLS) and AAPCS64 callee-saved registers on the
/// `pthread` stack, switches to Rul's `PROT_NONE`-guarded `8 MiB + 4 KiB` stack, catches traps in
/// `ET_DYN` shared-library mode, unmaps worker-local regions, restores `pthread` stack/registers,
/// and returns `NULL` (`0`).
///
/// Returns `Ok(Some((adrp_pos, worker_trap_landing_off)))` when `shared_lib == true`.
#[expect(
    clippy::too_many_lines,
    reason = "complete AAPCS64 pthread worker trampoline with ET_DYN trap landing pad and region cleanup"
)]
fn emit_a64_pthread_worker_trampoline(
    asm: &mut Arm64Asm,
    shared_lib: bool,
    chans: &[Option<AotChanDecl>; MAX_CHAN_SLOTS],
    shared_trap_code_offset: u64,
) -> Result<Option<(usize, usize)>, AotError> {
    // 1. Save AAPCS64 callee-saved registers (`x19..=x30`, `q8..=q15`) on pthread's stack.
    asm.stp_pre(X19, X20, SP, -16);
    asm.stp_pre(X21, X22, SP, -16);
    asm.stp_pre(X23, X24, SP, -16);
    asm.stp_pre(X25, X26, SP, -16);
    asm.stp_pre(X27_BUDGET, X28_META, SP, -16);
    asm.stp_pre(X29_FP, X30_LR, SP, -16);
    asm.stp_q_pre(8, 9, SP, -32);
    asm.stp_q_pre(10, 11, SP, -32);
    asm.stp_q_pre(12, 13, SP, -32);
    asm.stp_q_pre(14, 15, SP, -32);

    // 2. Load worker metadata and slot pointer from `[X0]` (`startup_ptr`).
    asm.ldr_x_uoff(X28_META, X0, 16);
    asm.ldr_x_uoff(X19, X0, 8); // task_slot_ptr
    asm.ldr_x_uoff(X20, X0, 24); // is_void_flag

    // Save pthread's `sp` in `[X28_META + SC_LANDING_SP_OFF]`.
    asm.mov_from_sp(X9);
    asm.str_x_uoff(X9, X28_META, SC_LANDING_SP_OFF as u32);

    let worker_trap_adrp = if shared_lib {
        let p = asm.adrp_add_placeholder(X9);
        asm.str_x_uoff(X9, X28_META, SC_LANDING_IP_OFF as u32);
        Some(p)
    } else {
        None
    };

    // 3. Atomically publish `(Spawning | gen) -> (Running | gen)` via 64-bit `ldaxr`/`stlxr`.
    asm.ldr_x_uoff(X9, X28_META, A64_TASK_SELF_OFF);
    asm.lsr_imm(X9, X9, 16);
    asm.lsl_imm(X9, X9, 32);
    asm.orr_x_imm_bit(X10, X9, 0); // Running | gen
    asm.movz(X11, A64_TASK_STATE_SPAWNING as u16, 0);
    asm.orr_x(X9, X9, X11); // Spawning | gen

    let cas_loop = asm.pos();
    asm.ldaxr_x(X12, X19);
    asm.cmp_x(X12, X9);
    let cas_skip_p = asm.b_cond_placeholder(CC_NE);
    asm.stlxr_x(X13, X10, X19);
    let cas_retry_p = asm.cbnz_w_placeholder(X13);
    asm.patch_b_cond(cas_retry_p, cas_loop)?;
    let cas_done_p = asm.b_placeholder();

    let cas_skip_pos = asm.pos();
    asm.patch_b_cond(cas_skip_p, cas_skip_pos)?;
    asm.clrex();

    let cas_done_pos = asm.pos();
    asm.patch_b(cas_done_p, cas_done_pos)?;

    // 4. Switch `sp` to Rul's guarded stack (`X0 = startup_ptr`), load target + args, call.
    asm.mov_to_sp(X0);
    asm.ldr_x_uoff(X16, SP, 0);
    asm.ldr_x_uoff(X0, SP, 32);
    asm.ldr_x_uoff(X1, SP, 40);
    asm.ldr_x_uoff(X2, SP, 48);
    asm.ldr_x_uoff(X3, SP, 56);
    asm.add_sp(64);
    asm.movz(X29_FP, 0, 0);
    let init_budget = (u64::from(MAX_CALL_DEPTH) << 22) | u64::from(MAX_STACK_UNITS);
    asm.mov_imm64(X27_BUDGET, init_budget);
    asm.blr(X16);

    // 5. Normal return: normalize void return, store `ret_val`, restore pthread's `sp`.
    asm.cmp_imm(X20, 0);
    asm.csel_x(X0, XZR, X0, CC_NE);
    asm.str_x_uoff(X0, X19, A64_TASK_OFF_RET_VAL);
    asm.ldr_x_uoff(X9, X28_META, SC_LANDING_SP_OFF as u32);
    asm.mov_to_sp(X9);

    let (normal_to_cleanup, trap_patch_pair) = if let Some(adrp_pos) = worker_trap_adrp {
        let j = asm.b_placeholder();
        let trap_pos = asm.pos();
        // ET_DYN worker trap landing pad (`X0 = trap_code`, `X28_META = worker_x28`).
        asm.ldr_x_uoff(X9, X28_META, SC_LANDING_SP_OFF as u32);
        asm.mov_to_sp(X9);
        asm.mov_w(X19, X0); // zero-extended trap_code
        asm.ldr_x_uoff(X20, X28_META, SC_WORKER_SLOT_PTR_OFF as u32);
        asm.str_x_uoff(X19, X20, A64_TASK_OFF_TRAP_CODE);

        // Atomically record first non-zero trap_code in `[shared_conc + shared_trap_code_offset]`.
        asm.ldr_x_uoff(X20, X28_META, A64_SHARED_CONC_OFF);
        if shared_trap_code_offset > 0 {
            asm.mov_imm64(X9, shared_trap_code_offset);
            asm.add_x(X20, X20, X9);
        }
        let tcas_loop = asm.pos();
        asm.ldaxr_x(X10, X20);
        let tcas_skip = asm.cbnz_placeholder(X10);
        asm.stlxr_x(X11, X19, X20);
        let tcas_retry = asm.cbnz_w_placeholder(X11);
        asm.patch_b_cond(tcas_retry, tcas_loop)?;
        let tcas_done = asm.b_placeholder();
        let tcas_skip_pos = asm.pos();
        asm.patch_b_cond(tcas_skip, tcas_skip_pos)?;
        asm.clrex();
        let tcas_done_pos = asm.pos();
        asm.patch_b(tcas_done, tcas_done_pos)?;

        emit_a64_close_all_chans(asm, chans)?;
        (Some(j), Some((adrp_pos, trap_pos)))
    } else {
        (None, None)
    };

    // 6. Common worker cleanup: unmap un-dropped worker-local regions `[X28_META + 0..2048)` and return NULL.
    let cleanup_pos = asm.pos();
    if let Some(j) = normal_to_cleanup {
        asm.patch_b(j, cleanup_pos)?;
    }
    asm.mov_x(X21, X28_META);
    asm.addr_uoff(X22, X28_META, 2048);
    let uloop = asm.pos();
    asm.cmp_x(X21, X22);
    let udone_p = asm.b_cond_placeholder(CC_HS);
    asm.ldr_x_uoff(X1, X21, 16);
    let skip1_p = asm.cbz_placeholder(X1);
    asm.ldr_x_uoff(X0, X21, 0);
    let skip2_p = asm.cbz_placeholder(X0);
    asm.sys_munmap_x0_x1();
    let unext_pos = asm.pos();
    asm.patch_b_cond(skip1_p, unext_pos)?;
    asm.patch_b_cond(skip2_p, unext_pos)?;
    asm.add_imm(X21, X21, 32);
    asm.b_to(uloop)?;

    let udone_pos = asm.pos();
    asm.patch_b_cond(udone_p, udone_pos)?;
    asm.dmb_ish();

    asm.ldp_q_post(14, 15, SP, 32);
    asm.ldp_q_post(12, 13, SP, 32);
    asm.ldp_q_post(10, 11, SP, 32);
    asm.ldp_q_post(8, 9, SP, 32);
    asm.ldp_post(X29_FP, X30_LR, SP, 16);
    asm.ldp_post(X27_BUDGET, X28_META, SP, 16);
    asm.ldp_post(X25, X26, SP, 16);
    asm.ldp_post(X23, X24, SP, 16);
    asm.ldp_post(X21, X22, SP, 16);
    asm.ldp_post(X19, X20, SP, 16);
    asm.movz(X0, 0, 0); // return NULL to libc
    asm.ret();
    Ok(trap_patch_pair)
}

/// Emits the shared child-thread entry trampoline jumped to by `SYS_clone (220)` when `X0 == 0`.
/// Expects a 64-byte startup frame at `[sp..sp+64)`:
/// `[0] func_entry_addr`, `[8] task_slot_ptr`, `[16] worker_x28_base`, `[24] is_void_flag`,
/// `[32..64) arg0..arg3`.
fn emit_a64_worker_trampoline(asm: &mut Arm64Asm) -> Result<(), AotError> {
    asm.ldr_x_uoff(X28_META, SP, 16);
    asm.ldr_x_uoff(X19, SP, 8); // task_slot_ptr
    asm.ldr_x_uoff(X20, SP, 24); // is_void_flag

    // Atomically publish `(Spawning | gen) -> (Running | gen)` via 64-bit `ldaxr`/`stlxr` CAS.
    asm.ldr_x_uoff(X9, X28_META, A64_TASK_SELF_OFF);
    asm.lsr_imm(X9, X9, 16); // gen
    asm.lsl_imm(X9, X9, 32); // gen << 32
    asm.orr_x_imm_bit(X10, X9, 0); // gen<<32 | 1 (Running)
    asm.movz(X11, A64_TASK_STATE_SPAWNING as u16, 0);
    asm.orr_x(X9, X9, X11); // expected: gen<<32 | 3 (Spawning)

    let cas_loop = asm.pos();
    asm.ldaxr_x(X12, X19);
    asm.cmp_x(X12, X9);
    let cas_skip_p = asm.b_cond_placeholder(CC_NE);
    asm.stlxr_x(X13, X10, X19);
    let cas_retry_p = asm.cbnz_w_placeholder(X13);
    asm.patch_b_cond(cas_retry_p, cas_loop)?;
    let cas_done_p = asm.b_placeholder();

    let cas_skip_pos = asm.pos();
    asm.patch_b_cond(cas_skip_p, cas_skip_pos)?;
    asm.clrex();

    let cas_done_pos = asm.pos();
    asm.patch_b(cas_done_p, cas_done_pos)?;

    // Load target function pointer + arg0..arg3, pop 64-byte frame, initialize `X27_BUDGET`, and call.
    asm.ldr_x_uoff(X16, SP, 0);
    asm.ldr_x_uoff(X0, SP, 32);
    asm.ldr_x_uoff(X1, SP, 40);
    asm.ldr_x_uoff(X2, SP, 48);
    asm.ldr_x_uoff(X3, SP, 56);
    asm.add_sp(64); // 16-byte aligned stack_top
    asm.movz(X29_FP, 0, 0);
    let init_budget = (u64::from(MAX_CALL_DEPTH) << 22) | u64::from(MAX_STACK_UNITS);
    asm.mov_imm64(X27_BUDGET, init_budget);
    asm.blr(X16);

    // Normalize void worker return value to 0 and store `ret_val` at `[X19 + A64_TASK_OFF_RET_VAL]`.
    asm.cmp_imm(X20, 0);
    asm.csel_x(X0, XZR, X0, CC_NE);
    asm.str_x_uoff(X0, X19, A64_TASK_OFF_RET_VAL);

    // Unmap any un-dropped worker-local Owned regions in `[X28_META + 0..2048)` before exit.
    asm.mov_x(X21, X28_META);
    asm.addr_uoff(X22, X28_META, 2048);
    let uloop = asm.pos();
    asm.cmp_x(X21, X22);
    let udone_p = asm.b_cond_placeholder(CC_HS);
    asm.ldr_x_uoff(X1, X21, 16); // cap_bytes
    let skip1_p = asm.cbz_placeholder(X1);
    asm.ldr_x_uoff(X0, X21, 0); // base_ptr
    let skip2_p = asm.cbz_placeholder(X0);
    asm.sys_munmap_x0_x1();
    let unext_pos = asm.pos();
    asm.patch_b_cond(skip1_p, unext_pos)?;
    asm.patch_b_cond(skip2_p, unext_pos)?;
    asm.add_imm(X21, X21, 32);
    asm.b_to(uloop)?;

    let udone_pos = asm.pos();
    asm.patch_b_cond(udone_p, udone_pos)?;
    // Publish `ret_val` before single-thread `SYS_exit(0)` triggers `CLONE_CHILD_CLEARTID` + `FUTEX_WAKE`.
    asm.dmb_ish();
    asm.sys_exit_thread(0);
    Ok(())
}

/// Emits `TaskSpawn(target_func_id, arg0..arg3)` using either Linux `AArch64` `SYS_clone (220)`
/// (`pthread_create_got_id == None`) or POSIX `pthread_create` via `.got`
/// (`pthread_create_got_id == Some(id)`), with weak-memory-safe `TaskSlot` CAS.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "handles both static zero-libc SYS_clone and dynamic pthread_create worker lifecycle on AArch64"
)]
fn emit_a64_task_spawn(
    asm: &mut Arm64Asm,
    target_func_id: usize,
    is_void_return: bool,
    arg_homes: &[Option<ScHome>; 4],
    task_table_offset: u64,
    pthread_create_got_id: Option<u16>,
    spill_base: u32,
    patches: &mut A64PatchLists,
) -> Result<(), AotError> {
    for (i, opt_home) in arg_homes.iter().enumerate() {
        if let Some(h) = *opt_home {
            a64_load_home_gpr(asm, X16, h, spill_base);
        } else {
            asm.movz(X16, 0, 0);
        }
        asm.str_x_uoff(X16, X28_META, A64_SYS_ARG0_OFF + (i as u32) * 8);
    }

    emit_a64_save_callee_to_x28(asm);

    let mut eagain_patches: Vec<(usize, bool)> = Vec::new();
    let mut done_patches: Vec<(usize, bool)> = Vec::new();

    // 1. Scan 64 TaskSlots and atomically claim a free slot (`state: 0 -> 3` Spawning) via `ldaxr`/`stlxr`.
    asm.ldr_x_uoff(X19, X28_META, A64_SHARED_CONC_OFF);
    if task_table_offset > 0 {
        asm.mov_imm64(X9, task_table_offset);
        asm.add_x(X19, X19, X9);
    }
    asm.movz(X20, 0, 0); // slot_idx
    asm.movz(X11, A64_TASK_STATE_SPAWNING as u16, 0);

    let claim_loop = asm.pos();
    asm.ldar_w(X9, X19);
    let next_p1 = asm.cbnz_w_placeholder(X9);
    asm.ldaxr_w(X9, X19);
    let next_clrex_p = asm.cbnz_w_placeholder(X9);
    asm.stlxr_w(X12, X11, X19);
    let retry_p = asm.cbnz_w_placeholder(X12);
    asm.patch_b_cond(retry_p, claim_loop)?;
    let claimed_p = asm.b_placeholder();

    let next_clrex_pos = asm.pos();
    asm.patch_b_cond(next_clrex_p, next_clrex_pos)?;
    asm.clrex();

    let next_pos = asm.pos();
    asm.patch_b_cond(next_p1, next_pos)?;
    asm.add_imm(X19, X19, A64_TASK_SLOT_BYTES as u16);
    asm.add_imm(X20, X20, 1);
    asm.cmp_imm(X20, MAX_LIVE_TASKS as u16);
    asm.b_cond_to(CC_LO, claim_loop)?;
    eagain_patches.push((asm.b_placeholder(), false));

    let claimed_pos = asm.pos();
    asm.patch_b(claimed_p, claimed_pos)?;

    // 2. Compute generation-tagged handle `(gen << 16) | (slot_idx + 1)` in `X21`.
    asm.ldr_w_uoff(X21, X19, A64_TASK_OFF_GEN);
    asm.lsl_imm(X21, X21, 16);
    asm.add_imm(X9, X20, 1);
    asm.orr_x(X21, X21, X9);

    let guard_bytes = if asm.is_macos {
        MACOS_VM_PAGE_SIZE
    } else {
        4096
    };
    let stack_total_bytes = u64::from(MAX_STACK_UNITS)
        .saturating_mul(8)
        .saturating_add(guard_bytes);

    if asm.is_macos || pthread_create_got_id.is_some() {
        // Zero 64-bit `pthread_id`, `stack_base`, `x28_base`, `trap_code` while in Spawning (3).
        asm.str_x_uoff(XZR, X19, A64_TASK_OFF_PTHREAD_ID);
        asm.str_x_uoff(XZR, X19, A64_TASK_OFF_STACK_BASE);
        asm.str_x_uoff(XZR, X19, A64_TASK_OFF_X28_BASE);
        asm.str_x_uoff(XZR, X19, A64_TASK_OFF_TRAP_CODE);

        let mut oom_patches: Vec<(usize, bool)> = Vec::new();

        // 3. Map private guarded worker stack (`8 * MAX_STACK_UNITS + guard_bytes`) + `PROT_NONE` page.
        asm.mov_imm64(X1, stack_total_bytes);
        asm.sys_mmap_anon_x1_or_branch(&mut oom_patches);
        asm.mov_x(X22, X0);
        asm.str_x_uoff(X22, X19, A64_TASK_OFF_STACK_BASE);
        asm.mov_imm64(X9, stack_total_bytes);
        asm.str_x_uoff(X9, X19, A64_TASK_OFF_STACK_LEN);
        asm.mov_x(X0, X22);
        asm.movz(X1, guard_bytes as u16, 0);
        asm.movz(X2, 0, 0);
        if asm.is_macos {
            asm.darwin_call(DarwinSym::Mprotect);
            oom_patches.push((asm.cbnz_w_placeholder(X0), true));
        } else {
            asm.movz(X8, SYS_MPROTECT as u16, 0);
            asm.svc0();
            asm.cmn_imm(X0, 4095);
            oom_patches.push((asm.b_cond_placeholder(CC_HS), true));
        }

        // 4. Map private `worker_x28` (`16384` bytes on macOS, `8192` on Linux).
        let worker_x28_len: u16 = if asm.is_macos { 16384 } else { 8192 };
        asm.movz(X1, worker_x28_len, 0);
        asm.sys_mmap_anon_x1_or_branch(&mut oom_patches);
        asm.mov_x(X23, X0);
        asm.str_x_uoff(X23, X19, A64_TASK_OFF_X28_BASE);
        asm.movz(X9, worker_x28_len, 0);
        asm.str_x_uoff(X9, X19, A64_TASK_OFF_X28_LEN);

        // Populate shared pointers, `TaskSelf`, and `SC_WORKER_SLOT_PTR_OFF` in `worker_x28`.
        asm.ldr_x_uoff(X9, X28_META, A64_SHARED_CONC_OFF);
        asm.str_x_uoff(X9, X23, A64_SHARED_CONC_OFF);
        if asm.is_macos {
            asm.ldr_x_uoff(X9, X28_META, A64_MACOS_CHAN_SYNC_OFF);
            asm.str_x_uoff(X9, X23, A64_MACOS_CHAN_SYNC_OFF);
        }
        asm.ldr_x_uoff(X9, X28_META, A64_VFD_BASE_OFF);
        asm.str_x_uoff(X9, X23, A64_VFD_BASE_OFF);
        asm.ldr_x_uoff(X9, X28_META, SC_INIT_RSP_OFF as u32);
        asm.str_x_uoff(X9, X23, SC_INIT_RSP_OFF as u32);
        if !asm.is_macos {
            asm.ldr_x_uoff(X9, X28_META, SC_VDSO_CLOCK_GETTIME_OFF as u32);
            asm.str_x_uoff(X9, X23, SC_VDSO_CLOCK_GETTIME_OFF as u32);
        }
        asm.ldr_x_uoff(X9, X28_META, SC_CPU_FEATURES_OFF as u32);
        asm.str_x_uoff(X9, X23, SC_CPU_FEATURES_OFF as u32);
        asm.str_x_uoff(X21, X23, A64_TASK_SELF_OFF);
        asm.str_x_uoff(X19, X23, SC_WORKER_SLOT_PTR_OFF as u32);

        // 5. Build 64-byte startup frame at `X24 = stack_mmap_base + stack_total_bytes - 64`.
        asm.mov_imm64(X9, stack_total_bytes - 64);
        asm.add_x(X24, X22, X9);
        let adrp_fn = asm.adrp_add_placeholder(X9);
        patches.func_addr_patches.push((adrp_fn, target_func_id));
        asm.str_x_uoff(X9, X24, 0);
        asm.str_x_uoff(X19, X24, 8);
        asm.str_x_uoff(X23, X24, 16);
        asm.movz(X9, u16::from(is_void_return), 0);
        asm.str_x_uoff(X9, X24, 24);
        for i in 0..4u32 {
            asm.ldr_x_uoff(X9, X28_META, A64_SYS_ARG0_OFF + i * 8);
            asm.str_x_uoff(X9, X24, 32 + i * 8);
        }

        // 6. Publish frame and call `pthread_create(&slot.pthread_id, NULL, trampoline, startup_ptr)`.
        asm.dmb_ish();
        asm.add_imm(X0, X19, A64_TASK_OFF_PTHREAD_ID as u16);
        asm.movz(X1, 0, 0);
        let adrp_tramp = asm.adrp_add_placeholder(X2);
        patches.pthread_trampoline_adrp_patches.push(adrp_tramp);
        asm.mov_x(X3, X24);
        if let Some(pt_create_id) = pthread_create_got_id {
            let adrp_got = asm.adrp_add_placeholder(X16);
            patches.got_patches.push((adrp_got, pt_create_id));
            asm.ldr_x_uoff(X16, X16, 0);
            asm.blr(X16);
        } else {
            asm.darwin_call(DarwinSym::PthreadCreate);
        }

        let pt_fail_p = asm.cbnz_w_placeholder(X0);

        // Parent success: publish `pthread_id` and CAS `(Spawning | gen) -> (Running | gen)`.
        asm.dmb_ish();
        asm.lsr_imm(X9, X21, 16);
        asm.lsl_imm(X9, X9, 32);
        asm.orr_x_imm_bit(X10, X9, 0); // Running | gen
        asm.movz(X11, A64_TASK_STATE_SPAWNING as u16, 0);
        asm.orr_x(X9, X9, X11); // Spawning | gen

        let pcas_loop = asm.pos();
        asm.ldaxr_x(X12, X19);
        asm.cmp_x(X12, X9);
        let pcas_skip_p = asm.b_cond_placeholder(CC_NE);
        asm.stlxr_x(X13, X10, X19);
        let pcas_retry_p = asm.cbnz_w_placeholder(X13);
        asm.patch_b_cond(pcas_retry_p, pcas_loop)?;
        let pcas_done_p = asm.b_placeholder();

        let pcas_skip_pos = asm.pos();
        asm.patch_b_cond(pcas_skip_p, pcas_skip_pos)?;
        asm.clrex();

        let pcas_done_pos = asm.pos();
        asm.patch_b(pcas_done_p, pcas_done_pos)?;
        asm.mov_x(X0, X21);
        done_patches.push((asm.b_placeholder(), false));

        // OOM cleanup: unmap partial stack, release slot to Free, trap 74.
        let oom_pos = asm.pos();
        a64_patch_branch_list(asm, &oom_patches, oom_pos)?;
        asm.ldr_x_uoff(X0, X19, A64_TASK_OFF_STACK_BASE);
        let skip_oom_unmap = asm.cbz_placeholder(X0);
        asm.ldr_x_uoff(X1, X19, A64_TASK_OFF_STACK_LEN);
        asm.sys_munmap_x0_x1();
        let skip_oom_pos = asm.pos();
        asm.patch_b_cond(skip_oom_unmap, skip_oom_pos)?;
        asm.movz(X9, A64_TASK_STATE_FREE as u16, 0);
        asm.stlr_w(X9, X19);
        asm.dmb_ish();
        asm.sys_exit_group(AOT_EXIT_REGION_OOM as u32);

        // `pthread_create` failed: unmap worker_x28 + stack, release slot to Free, return -EAGAIN.
        let pt_fail_pos = asm.pos();
        asm.patch_b_cond(pt_fail_p, pt_fail_pos)?;
        asm.ldr_x_uoff(X0, X19, A64_TASK_OFF_X28_BASE);
        asm.ldr_x_uoff(X1, X19, A64_TASK_OFF_X28_LEN);
        asm.sys_munmap_x0_x1();
        asm.ldr_x_uoff(X0, X19, A64_TASK_OFF_STACK_BASE);
        asm.ldr_x_uoff(X1, X19, A64_TASK_OFF_STACK_LEN);
        asm.sys_munmap_x0_x1();
        asm.movz(X9, A64_TASK_STATE_FREE as u16, 0);
        asm.stlr_w(X9, X19);
        asm.dmb_ish();
    } else {
        // Pure static zero-libc `SYS_clone` path (unchanged from v1.0).
        asm.str_w_uoff(XZR, X19, A64_TASK_OFF_KERNEL_TID);

        // 3. Map private guarded worker stack (`8 * MAX_STACK_UNITS + 4096`) with bottom `PROT_NONE` page.
        asm.mov_imm64(X1, stack_total_bytes);
        asm.sys_mmap_anon_x1();
        asm.mov_x(X22, X0); // stack_mmap_base
        asm.str_x_uoff(X22, X19, A64_TASK_OFF_STACK_BASE);
        asm.mov_imm64(X9, stack_total_bytes);
        asm.str_x_uoff(X9, X19, A64_TASK_OFF_STACK_LEN);
        asm.mov_x(X0, X22);
        asm.movz(X1, 4096, 0);
        asm.movz(X2, 0, 0); // PROT_NONE
        asm.movz(X8, SYS_MPROTECT as u16, 0);
        asm.svc0();
        asm.cmn_imm(X0, 4095);
        asm.b_cond_insns(CC_LO, 4);
        asm.sys_exit_group(AOT_EXIT_REGION_OOM as u32);

        // 4. Map private 8192-byte `worker_x28` (zeroed `[0..2048)` regions + private scratch + path scratch).
        asm.movz(X1, 8192, 0);
        asm.sys_mmap_anon_x1();
        asm.mov_x(X23, X0); // worker_x28_base
        asm.str_x_uoff(X23, X19, A64_TASK_OFF_X28_BASE);
        asm.movz(X9, 8192, 0);
        asm.str_x_uoff(X9, X19, A64_TASK_OFF_X28_LEN);

        // Populate shared pointers and `TaskSelf` handle in `worker_x28`.
        asm.ldr_x_uoff(X9, X28_META, A64_SHARED_CONC_OFF);
        asm.str_x_uoff(X9, X23, A64_SHARED_CONC_OFF);
        asm.ldr_x_uoff(X9, X28_META, A64_VFD_BASE_OFF);
        asm.str_x_uoff(X9, X23, A64_VFD_BASE_OFF);
        asm.ldr_x_uoff(X9, X28_META, SC_INIT_RSP_OFF as u32);
        asm.str_x_uoff(X9, X23, SC_INIT_RSP_OFF as u32);
        asm.ldr_x_uoff(X9, X28_META, SC_VDSO_CLOCK_GETTIME_OFF as u32);
        asm.str_x_uoff(X9, X23, SC_VDSO_CLOCK_GETTIME_OFF as u32);
        asm.ldr_x_uoff(X9, X28_META, SC_CPU_FEATURES_OFF as u32);
        asm.str_x_uoff(X9, X23, SC_CPU_FEATURES_OFF as u32);
        asm.str_x_uoff(X21, X23, A64_TASK_SELF_OFF);

        // 5. Build 64-byte startup frame at `X1 = stack_mmap_base + stack_total_bytes - 64` (16-byte aligned).
        asm.mov_imm64(X9, stack_total_bytes - 64);
        asm.add_x(X24, X22, X9); // child_sp
        let adrp_fn = asm.adrp_add_placeholder(X9);
        patches.func_addr_patches.push((adrp_fn, target_func_id));
        asm.str_x_uoff(X9, X24, 0); // func_entry_addr
        asm.str_x_uoff(X19, X24, 8); // task_slot_ptr
        asm.str_x_uoff(X23, X24, 16); // worker_x28_base
        asm.movz(X9, u16::from(is_void_return), 0);
        asm.str_x_uoff(X9, X24, 24); // is_void_flag
        for i in 0..4u32 {
            asm.ldr_x_uoff(X9, X28_META, A64_SYS_ARG0_OFF + i * 8);
            asm.str_x_uoff(X9, X24, 32 + i * 8);
        }

        // Ensure startup frame and worker_x28 are visible to the child before `SYS_clone`.
        asm.dmb_ish();

        // 6. Linux AArch64 `SYS_clone(flags, child_sp, ptid, tls = 0, ctid)` (`w8 = 220`).
        asm.mov_imm64(X0, 0x0035_0F00);
        asm.mov_x(X1, X24);
        asm.add_imm(X2, X19, A64_TASK_OFF_KERNEL_TID as u16); // ptid
        asm.movz(X3, 0, 0); // tls = 0
        asm.mov_x(X4, X2); // ctid = &slot.kernel_tid
        asm.movz(X8, SYS_CLONE as u16, 0);
        asm.svc0();

        let child_p = asm.cbz_placeholder(X0);
        patches.worker_trampoline_patches.push(child_p);

        asm.cmp_imm(X0, 0);
        let clone_fail_p = asm.b_cond_placeholder(CC_LT);

        asm.lsr_imm(X9, X21, 16);
        asm.lsl_imm(X9, X9, 32);
        asm.orr_x_imm_bit(X10, X9, 0); // desired: Running | gen
        asm.movz(X11, A64_TASK_STATE_SPAWNING as u16, 0);
        asm.orr_x(X9, X9, X11); // expected: Spawning | gen

        let pcas_loop = asm.pos();
        asm.ldaxr_x(X12, X19);
        asm.cmp_x(X12, X9);
        let pcas_skip_p = asm.b_cond_placeholder(CC_NE);
        asm.stlxr_x(X13, X10, X19);
        let pcas_retry_p = asm.cbnz_w_placeholder(X13);
        asm.patch_b_cond(pcas_retry_p, pcas_loop)?;
        let pcas_done_p = asm.b_placeholder();

        let pcas_skip_pos = asm.pos();
        asm.patch_b_cond(pcas_skip_p, pcas_skip_pos)?;
        asm.clrex();

        let pcas_done_pos = asm.pos();
        asm.patch_b(pcas_done_p, pcas_done_pos)?;
        asm.mov_x(X0, X21);
        done_patches.push((asm.b_placeholder(), false));

        let clone_fail_pos = asm.pos();
        asm.patch_b_cond(clone_fail_p, clone_fail_pos)?;
        asm.ldr_x_uoff(X0, X19, A64_TASK_OFF_X28_BASE);
        asm.ldr_x_uoff(X1, X19, A64_TASK_OFF_X28_LEN);
        asm.sys_munmap_x0_x1();
        asm.ldr_x_uoff(X0, X19, A64_TASK_OFF_STACK_BASE);
        asm.ldr_x_uoff(X1, X19, A64_TASK_OFF_STACK_LEN);
        asm.sys_munmap_x0_x1();
        asm.movz(X9, A64_TASK_STATE_FREE as u16, 0);
        asm.stlr_w(X9, X19);
        asm.dmb_ish();
    }

    let eagain_pos = asm.pos();
    a64_patch_branch_list(asm, &eagain_patches, eagain_pos)?;
    asm.mov_imm64(X0, (-11_i64).cast_unsigned());

    let done_pos = asm.pos();
    a64_patch_branch_list(asm, &done_patches, done_pos)?;
    emit_a64_restore_callee_from_x28(asm);
    Ok(())
}

/// Emits `TaskJoin(handle)` validating `(gen << 16) | slot`, checking self-join (`-35`),
/// atomically transitioning `(Running, gen) -> (Joining, gen)` via 64-bit `ldaxr`/`stlxr`,
/// waiting via `SYS_futex` (`pthread_join_got_id == None`) or `pthread_join` via `.got`
/// (`pthread_join_got_id == Some(id)`), unmapping stack + `worker_x28`, incrementing `gen`,
/// freeing slot via `stlr`, propagating worker traps in `ET_DYN` mode, and returning `ret_val`.
#[expect(
    clippy::too_many_lines,
    reason = "handles both static SYS_futex join and dynamic pthread_join with ET_DYN trap propagation on AArch64"
)]
fn emit_a64_task_join(
    asm: &mut Arm64Asm,
    handle_home: ScHome,
    task_table_offset: u64,
    pthread_join_got_id: Option<u16>,
    shared_lib: bool,
    spill_base: u32,
    patches: &mut A64PatchLists,
) -> Result<(), AotError> {
    a64_load_home_gpr(asm, X16, handle_home, spill_base);
    asm.str_x_uoff(X16, X28_META, A64_SYS_ARG0_OFF);

    emit_a64_save_callee_to_x28(asm);

    let mut einval_patches: Vec<(usize, bool)> = Vec::new();
    let mut edeadlk_patches: Vec<(usize, bool)> = Vec::new();
    let mut esrch_patches: Vec<(usize, bool)> = Vec::new();
    let mut done_patches: Vec<(usize, bool)> = Vec::new();

    asm.ldr_x_uoff(X20, X28_META, A64_SYS_ARG0_OFF); // handle
    asm.cmp_imm(X20, 0);
    einval_patches.push((asm.b_cond_placeholder(CC_LE), true));

    asm.lsr_imm(X9, X20, 48);
    einval_patches.push((asm.cbnz_placeholder(X9), true));

    asm.and_low_bits(X10, X20, 16); // slot = handle & 0xFFFF
    asm.cmp_imm(X10, 1);
    einval_patches.push((asm.b_cond_placeholder(CC_LO), true));
    asm.cmp_imm(X10, MAX_LIVE_TASKS as u16);
    einval_patches.push((asm.b_cond_placeholder(CC_HI), true));

    asm.lsr_imm(X21, X20, 16); // expected_gen
    einval_patches.push((asm.cbz_w_placeholder(X21), true));

    // Self-join check -> -EDEADLK (-35).
    asm.ldr_x_uoff(X9, X28_META, A64_TASK_SELF_OFF);
    asm.cmp_x(X20, X9);
    edeadlk_patches.push((asm.b_cond_placeholder(CC_EQ), true));

    // X19 = shared_conc + task_table_offset + (slot - 1) * 64.
    asm.sub_imm(X10, X10, 1);
    asm.ldr_x_uoff(X19, X28_META, A64_SHARED_CONC_OFF);
    if task_table_offset > 0 {
        asm.mov_imm64(X9, task_table_offset);
        asm.add_x(X19, X19, X9);
    }
    asm.add_x_lsl(X19, X19, X10, 6);

    // Atomically verify `(Running | gen)` and transition to `(Joining | gen)` via 64-bit `ldaxr`/`stlxr`.
    asm.lsl_imm(X9, X21, 32);
    asm.orr_x_imm_bit(X10, X9, 1); // desired: (gen << 32) | 2 (Joining)
    asm.orr_x_imm_bit(X9, X9, 0); // expected: (gen << 32) | 1 (Running)
    let jcas_loop = asm.pos();
    asm.ldaxr_x(X11, X19);
    asm.cmp_x(X11, X9);
    let esrch_clrex_p = asm.b_cond_placeholder(CC_NE);
    asm.stlxr_x(X12, X10, X19);
    let jcas_retry_p = asm.cbnz_w_placeholder(X12);
    asm.patch_b_cond(jcas_retry_p, jcas_loop)?;
    let joined_p = asm.b_placeholder();

    let esrch_clrex_pos = asm.pos();
    asm.patch_b_cond(esrch_clrex_p, esrch_clrex_pos)?;
    asm.clrex();
    esrch_patches.push((asm.b_placeholder(), false));

    let joined_pos = asm.pos();
    asm.patch_b(joined_p, joined_pos)?;

    if asm.is_macos || pthread_join_got_id.is_some() {
        // Spin with acquire load until parent's `pthread_create` publishes non-zero `pthread_t`.
        asm.add_imm(X22, X19, A64_TASK_OFF_PTHREAD_ID as u16);
        let wait_pt_pos = asm.pos();
        asm.ldar_x(X0, X22);
        let got_pt_p = asm.cbnz_placeholder(X0);
        asm.yield_insn();
        asm.b_to(wait_pt_pos)?;
        let got_pt_pos = asm.pos();
        asm.patch_b_cond(got_pt_p, got_pt_pos)?;

        // Call `pthread_join(X0 = pthread_id, X1 = NULL)`.
        asm.movz(X1, 0, 0);
        if let Some(pt_join_id) = pthread_join_got_id {
            let adrp_got = asm.adrp_add_placeholder(X16);
            patches.got_patches.push((adrp_got, pt_join_id));
            asm.ldr_x_uoff(X16, X16, 0);
            asm.blr(X16);
        } else {
            asm.darwin_call(DarwinSym::PthreadJoin);
        }
        asm.dmb_ish();

        // Read `ret_val` (`X20`) and `trap_code` (`X22`), unmap stack + `worker_x28`, clear fields, advance gen, free slot.
        asm.ldr_x_uoff(X20, X19, A64_TASK_OFF_RET_VAL);
        asm.ldr_x_uoff(X22, X19, A64_TASK_OFF_TRAP_CODE);
        asm.ldr_x_uoff(X0, X19, A64_TASK_OFF_STACK_BASE);
        asm.ldr_x_uoff(X1, X19, A64_TASK_OFF_STACK_LEN);
        asm.sys_munmap_x0_x1();
        asm.ldr_x_uoff(X0, X19, A64_TASK_OFF_X28_BASE);
        asm.ldr_x_uoff(X1, X19, A64_TASK_OFF_X28_LEN);
        asm.sys_munmap_x0_x1();

        asm.str_x_uoff(XZR, X19, A64_TASK_OFF_PTHREAD_ID);
        asm.str_x_uoff(XZR, X19, A64_TASK_OFF_TRAP_CODE);
        asm.add_w_imm(X21, X21, 1);
        asm.movz(X9, 1, 0);
        asm.cmp_w_imm(X21, 0);
        asm.csel_w(X21, X9, X21, CC_EQ);
        asm.lsl_imm(X9, X21, 32);
        asm.stlr_x(X9, X19);
        asm.dmb_ish();

        if shared_lib {
            let no_trap_p = asm.cbz_placeholder(X22);
            asm.mov_w(X0, X22);
            asm.ldr_x_uoff(X16, X28_META, SC_LANDING_IP_OFF as u32);
            asm.br(X16);
            let no_trap_pos = asm.pos();
            asm.patch_b_cond(no_trap_p, no_trap_pos)?;
        }

        asm.mov_x(X0, X20);
        done_patches.push((asm.b_placeholder(), false));
    } else {
        // Pure static zero-libc `SYS_futex` wait path (unchanged from v1.0).
        asm.add_imm(X22, X19, A64_TASK_OFF_KERNEL_TID as u16);
        let wait_tid_pos = asm.pos();
        asm.ldar_w(X2, X22);
        let tid_exited_p = asm.cbz_w_placeholder(X2);
        asm.mov_x(X0, X22);
        asm.movz(X1, 0, 0); // FUTEX_WAIT = 0
        asm.movz(X3, 0, 0);
        asm.movz(X4, 0, 0);
        asm.movz(X5, 0, 0);
        asm.movz(X8, SYS_FUTEX as u16, 0);
        asm.svc0();
        asm.b_to(wait_tid_pos)?;

        let tid_exited_pos = asm.pos();
        asm.patch_b_cond(tid_exited_p, tid_exited_pos)?;
        asm.dmb_ish();

        asm.ldr_x_uoff(X20, X19, A64_TASK_OFF_RET_VAL);
        asm.ldr_x_uoff(X0, X19, A64_TASK_OFF_STACK_BASE);
        asm.ldr_x_uoff(X1, X19, A64_TASK_OFF_STACK_LEN);
        asm.sys_munmap_x0_x1();
        asm.ldr_x_uoff(X0, X19, A64_TASK_OFF_X28_BASE);
        asm.ldr_x_uoff(X1, X19, A64_TASK_OFF_X28_LEN);
        asm.sys_munmap_x0_x1();

        asm.add_w_imm(X21, X21, 1);
        asm.movz(X9, 1, 0);
        asm.cmp_w_imm(X21, 0);
        asm.csel_w(X21, X9, X21, CC_EQ);
        asm.lsl_imm(X9, X21, 32);
        asm.stlr_x(X9, X19);
        asm.dmb_ish();

        asm.mov_x(X0, X20);
        done_patches.push((asm.b_placeholder(), false));
    }

    emit_a64_error_stubs(
        asm,
        &[
            (&einval_patches, -22),
            (&edeadlk_patches, -35),
            (&esrch_patches, -3),
        ],
        &mut done_patches,
    )?;

    let done_pos = asm.pos();
    a64_patch_branch_list(asm, &done_patches, done_pos)?;
    emit_a64_restore_callee_from_x28(asm);
    Ok(())
}

// =========================================================================
// v0.9 Dynamic `ELF64` `CAP_FFI` (`FfiBuf`, `FfiCall`) & FFI Bridge Worker
// =========================================================================

struct A64ElfPhdrSpec {
    p_type: u32,
    p_flags: u32,
    p_offset: u64,
    p_vaddr: u64,
    p_filesz: u64,
    p_memsz: u64,
    p_align: u64,
}

fn push_a64_elf64_phdr(buf: &mut Vec<u8>, spec: A64ElfPhdrSpec) {
    buf.extend_from_slice(&spec.p_type.to_le_bytes());
    buf.extend_from_slice(&spec.p_flags.to_le_bytes());
    buf.extend_from_slice(&spec.p_offset.to_le_bytes());
    buf.extend_from_slice(&spec.p_vaddr.to_le_bytes());
    buf.extend_from_slice(&spec.p_vaddr.to_le_bytes());
    buf.extend_from_slice(&spec.p_filesz.to_le_bytes());
    buf.extend_from_slice(&spec.p_memsz.to_le_bytes());
    buf.extend_from_slice(&spec.p_align.to_le_bytes());
}

fn push_a64_elf64_dyn(buf: &mut Vec<u8>, tag: u64, val: u64) {
    buf.extend_from_slice(&tag.to_le_bytes());
    buf.extend_from_slice(&val.to_le_bytes());
}

struct A64DynamicElfPrep {
    phnum: u16,
    interp_off: usize,
    hash_off: usize,
    hash_sz: usize,
    dynsym_off: usize,
    dynsym_count: usize,
    dynstr_off: usize,
    dynstr_sz: usize,
    rela_off: usize,
    rela_count: usize,
    prefix_filesz: usize,
    text_file_offset: usize,
    text_vaddr: u64,
    lib_str_offs: Vec<u64>,
    prefix_bytes: Vec<u8>,
}

/// Builds the read-only `PT_LOAD(R)` dynamic ELF64 prefix (`Ehdr` + `Phdrs` placeholder +
/// `.interp = "/lib/ld-linux-aarch64.so.1\0"` + SysV `.hash` + `.dynsym` + `.dynstr` +
/// `.rela.dyn` with `R_AARCH64_GLOB_DAT = 1025`) and computes the 4 KiB-aligned file offset
/// and 64 KiB-congruent virtual address of the pure-code `PT_LOAD(RX)` `.text` segment.
fn prepare_aarch64_dynamic_elf64_prefix(
    ffi_meta: &FfiMetadata,
    has_rodata: bool,
) -> Result<A64DynamicElfPrep, AotError> {
    // Phdrs: PT_PHDR, PT_INTERP, PT_LOAD(R hdr+dyn), PT_LOAD(RX text), [PT_LOAD(R rodata)],
    //        PT_LOAD(RW .dynamic+.got), PT_DYNAMIC, PT_GNU_STACK
    let phnum: u16 = if has_rodata { 8 } else { 7 };
    let hdr_bytes = ELF_EHDR_SIZE.saturating_add(usize::from(phnum).saturating_mul(ELF_PHDR_SIZE));
    let mut prefix = vec![0u8; hdr_bytes];

    // 1. `.interp`
    let interp_off = prefix.len();
    prefix.extend_from_slice(A64_ELF_INTERP_PATH);

    // 2. SysV `.hash` (4-byte aligned): nbucket=1, nchain=M+1, bucket[0]=0, chain[0..M+1]=0.
    while (prefix.len() & 3) != 0 {
        prefix.push(0);
    }
    let hash_off = prefix.len();
    let import_count = ffi_meta.imports.len();
    let nchain = u32::try_from(import_count.saturating_add(1))
        .map_err(|_e| AotError::UnsupportedGraph("FFI import count exceeds u32"))?;
    prefix.extend_from_slice(&1u32.to_le_bytes());
    prefix.extend_from_slice(&nchain.to_le_bytes());
    prefix.extend_from_slice(&0u32.to_le_bytes());
    for _ in 0..nchain {
        prefix.extend_from_slice(&0u32.to_le_bytes());
    }

    // 3. `.dynstr`
    let mut dynstr: Vec<u8> = Vec::with_capacity(256);
    dynstr.push(0);
    let mut lib_str_offs = Vec::with_capacity(ffi_meta.libs.len());
    for lib in &ffi_meta.libs {
        let off = u64::try_from(dynstr.len())
            .map_err(|_e| AotError::UnsupportedGraph(".dynstr overflow"))?;
        lib_str_offs.push(off);
        dynstr.extend_from_slice(lib.as_bytes());
        dynstr.push(0);
    }
    let mut sym_str_offs = Vec::with_capacity(import_count);
    for imp in &ffi_meta.imports {
        let off = u32::try_from(dynstr.len())
            .map_err(|_e| AotError::UnsupportedGraph(".dynstr overflow"))?;
        sym_str_offs.push(off);
        dynstr.extend_from_slice(imp.sym.as_bytes());
        dynstr.push(0);
    }

    // 4. `.dynsym` (8-byte aligned)
    while (prefix.len() & 7) != 0 {
        prefix.push(0);
    }
    let dynsym_off = prefix.len();
    prefix.extend_from_slice(&[0u8; 24]); // STN_UNDEF
    for &st_name in &sym_str_offs {
        prefix.extend_from_slice(&st_name.to_le_bytes());
        prefix.push(0x12); // STB_GLOBAL | STT_FUNC
        prefix.push(0x00); // STV_DEFAULT
        prefix.extend_from_slice(&0u16.to_le_bytes()); // SHN_UNDEF
        prefix.extend_from_slice(&0u64.to_le_bytes());
        prefix.extend_from_slice(&0u64.to_le_bytes());
    }

    // 5. `.dynstr`
    let dynstr_off = prefix.len();
    let dynstr_sz = dynstr.len();
    prefix.extend_from_slice(&dynstr);

    // 6. `.rela.dyn` (8-byte aligned): M x Elf64_Rela with `R_AARCH64_GLOB_DAT = 1025`.
    while (prefix.len() & 7) != 0 {
        prefix.push(0);
    }
    let rela_off = prefix.len();
    for k in 0..import_count {
        let sym_idx = u64::try_from(k.saturating_add(1))
            .map_err(|_e| AotError::UnsupportedGraph("FFI symbol index overflow"))?;
        let r_info = (sym_idx << 32) | R_AARCH64_GLOB_DAT;
        prefix.extend_from_slice(&0u64.to_le_bytes()); // r_offset (patched on finalize)
        prefix.extend_from_slice(&r_info.to_le_bytes());
        prefix.extend_from_slice(&0i64.to_le_bytes()); // r_addend = 0
    }

    let prefix_filesz = prefix.len();
    let text_file_offset = usize::try_from(align_up_4096(prefix_filesz as u64))
        .map_err(|_e| AotError::UnsupportedGraph("AArch64 dynamic text offset overflow"))?;
    prefix.resize(text_file_offset, 0);
    let text_vaddr = a64_next_seg_vaddr(
        ELF_BASE_VADDR.saturating_add(prefix_filesz as u64),
        text_file_offset as u64,
    );

    Ok(A64DynamicElfPrep {
        phnum,
        interp_off,
        hash_off,
        hash_sz: (3usize.saturating_add(import_count.saturating_add(1))).saturating_mul(4),
        dynsym_off,
        dynsym_count: import_count.saturating_add(1),
        dynstr_off,
        dynstr_sz,
        rela_off,
        rela_count: import_count,
        prefix_filesz,
        text_file_offset,
        text_vaddr,
        lib_str_offs,
        prefix_bytes: prefix,
    })
}

/// Builds the read-only `PT_LOAD(R)` `ET_DYN` shared-library prefix on `AArch64` (`base_vaddr = 0`,
/// no `PT_INTERP`, populated SysV `.hash`, `.dynsym`, `.dynstr`, `.rela.dyn`) with 64 KiB `PT_LOAD`
/// `p_vaddr == p_offset (mod 0x10000)` congruence.
fn prepare_aarch64_shared_lib_elf64_prefix(
    ffi_meta: &FfiMetadata,
    export_meta: &ExportMetadata,
    has_rodata: bool,
) -> Result<A64DynamicElfPrep, AotError> {
    // Phdrs: PT_PHDR, PT_LOAD(R hdr+dyn), PT_LOAD(RX text), [PT_LOAD(R rodata)],
    //        PT_LOAD(RW .dynamic+.got), PT_DYNAMIC, PT_GNU_STACK
    let phnum: u16 = if has_rodata { 7 } else { 6 };
    let hdr_bytes = ELF_EHDR_SIZE.saturating_add(usize::from(phnum).saturating_mul(ELF_PHDR_SIZE));
    let mut prefix = vec![0u8; hdr_bytes];

    let import_count = ffi_meta.imports.len();
    let export_count = export_meta.exports.len();

    // 1. Populated SysV `.hash` (4-byte aligned)
    while (prefix.len() & 3) != 0 {
        prefix.push(0);
    }
    let hash_off = prefix.len();
    let hash_bytes = build_sysv_dt_hash(export_meta, import_count)?;
    let hash_sz = hash_bytes.len();
    prefix.extend_from_slice(&hash_bytes);

    // 2. `.dynstr`
    let mut dynstr: Vec<u8> = Vec::with_capacity(256);
    dynstr.push(0);
    let mut lib_str_offs = Vec::with_capacity(ffi_meta.libs.len());
    for lib in &ffi_meta.libs {
        let off = u64::try_from(dynstr.len())
            .map_err(|_e| AotError::UnsupportedGraph(".dynstr overflow"))?;
        lib_str_offs.push(off);
        dynstr.extend_from_slice(lib.as_bytes());
        dynstr.push(0);
    }
    let mut imp_sym_offs = Vec::with_capacity(import_count);
    for imp in &ffi_meta.imports {
        let off = u32::try_from(dynstr.len())
            .map_err(|_e| AotError::UnsupportedGraph(".dynstr overflow"))?;
        imp_sym_offs.push(off);
        dynstr.extend_from_slice(imp.sym.as_bytes());
        dynstr.push(0);
    }
    let mut exp_sym_offs = Vec::with_capacity(export_count);
    for exp in &export_meta.exports {
        let off = u32::try_from(dynstr.len())
            .map_err(|_e| AotError::UnsupportedGraph(".dynstr overflow"))?;
        exp_sym_offs.push(off);
        dynstr.extend_from_slice(exp.sym.as_bytes());
        dynstr.push(0);
    }

    // 3. `.dynsym` (8-byte aligned)
    while (prefix.len() & 7) != 0 {
        prefix.push(0);
    }
    let dynsym_off = prefix.len();
    prefix.extend_from_slice(&[0u8; 24]); // STN_UNDEF
    for &st_name in &imp_sym_offs {
        prefix.extend_from_slice(&st_name.to_le_bytes());
        prefix.push(0x12); // STB_GLOBAL | STT_FUNC
        prefix.push(0x00); // STV_DEFAULT
        prefix.extend_from_slice(&0u16.to_le_bytes()); // SHN_UNDEF
        prefix.extend_from_slice(&0u64.to_le_bytes());
        prefix.extend_from_slice(&0u64.to_le_bytes());
    }
    for &st_name in &exp_sym_offs {
        prefix.extend_from_slice(&st_name.to_le_bytes());
        prefix.push(0x12); // STB_GLOBAL | STT_FUNC
        prefix.push(0x00); // STV_DEFAULT
        prefix.extend_from_slice(&1u16.to_le_bytes()); // st_shndx = 1 (.text)
        prefix.extend_from_slice(&0u64.to_le_bytes()); // st_value (patched on finalize)
        prefix.extend_from_slice(&0u64.to_le_bytes()); // st_size (patched on finalize)
    }

    // 4. `.dynstr`
    let dynstr_off = prefix.len();
    let dynstr_sz = dynstr.len();
    prefix.extend_from_slice(&dynstr);

    // 5. `.rela.dyn` (8-byte aligned): M x R_AARCH64_GLOB_DAT = 1025
    while (prefix.len() & 7) != 0 {
        prefix.push(0);
    }
    let rela_off = prefix.len();
    for k in 0..import_count {
        let sym_idx = u64::try_from(k.saturating_add(1))
            .map_err(|_e| AotError::UnsupportedGraph("FFI symbol index overflow"))?;
        let r_info = (sym_idx << 32) | R_AARCH64_GLOB_DAT;
        prefix.extend_from_slice(&0u64.to_le_bytes());
        prefix.extend_from_slice(&r_info.to_le_bytes());
        prefix.extend_from_slice(&0i64.to_le_bytes());
    }

    let prefix_filesz = prefix.len();
    let text_file_offset = usize::try_from(align_up_4096(prefix_filesz as u64))
        .map_err(|_e| AotError::UnsupportedGraph("AArch64 shared text offset overflow"))?;
    prefix.resize(text_file_offset, 0);
    let text_vaddr = a64_next_seg_vaddr(prefix_filesz as u64, text_file_offset as u64);

    Ok(A64DynamicElfPrep {
        phnum,
        interp_off: 0,
        hash_off,
        hash_sz,
        dynsym_off,
        dynsym_count: 1usize
            .saturating_add(import_count)
            .saturating_add(export_count),
        dynstr_off,
        dynstr_sz,
        rela_off,
        rela_count: import_count,
        prefix_filesz,
        text_file_offset,
        text_vaddr,
        lib_str_offs,
        prefix_bytes: prefix,
    })
}

/// Finalizes a position-independent `ET_DYN` `ELF64` shared library on `AArch64` (`base_vaddr = 0`,
/// 64 KiB `PT_LOAD` congruence, populated `.dynsym` + `DT_HASH`, `DT_FINI`, `.bss` context pool,
/// and section headers).
#[expect(
    clippy::too_many_arguments,
    reason = "AArch64 ET_DYN finalization wires dynamic tables, GOT patches, shared context pool .bss, DT_FINI, and exports"
)]
fn finalize_aarch64_shared_lib_elf64(
    elf: &mut Vec<u8>,
    prep: &A64DynamicElfPrep,
    text_len: usize,
    rodata_segment: Option<(u64, u64, u64)>,
    got_patches: &[(usize, u16)],
    shared_pool_adrp_patches: &[usize],
    fini_code_off: Option<usize>,
    export_stub_spans: &[(usize, usize)],
) -> Result<(), AotError> {
    // 1. Patch `.dynsym` export entries M+1..=M+E with `st_value = text_vaddr + stub_start` and `st_size`.
    let first_export_sym = 1usize.saturating_add(prep.rela_count);
    for (e_idx, &(stub_start, stub_len)) in export_stub_spans.iter().enumerate() {
        let sym_off = prep
            .dynsym_off
            .saturating_add(first_export_sym.saturating_add(e_idx).saturating_mul(24));
        let st_val = prep.text_vaddr.saturating_add(stub_start as u64);
        let val_dst = elf
            .get_mut(sym_off.saturating_add(8)..sym_off.saturating_add(16))
            .ok_or(AotError::UnsupportedGraph(".dynsym export st_value OOB"))?;
        val_dst.copy_from_slice(&st_val.to_le_bytes());
        let sz_dst = elf
            .get_mut(sym_off.saturating_add(16)..sym_off.saturating_add(24))
            .ok_or(AotError::UnsupportedGraph(".dynsym export st_size OOB"))?;
        sz_dst.copy_from_slice(&(stub_len as u64).to_le_bytes());
    }

    // 2. Append 64 KiB-congruent RW `.dynamic` + `.got` segment (`base_vaddr = 0`) with zero-file-bloat
    //    64-byte-aligned 4096-byte `.bss` tail for the lock-free `(meta, guarded_stack)` context pool.
    let prev_vaddr_end = if let Some((_, ro_vaddr, ro_len)) = rodata_segment {
        ro_vaddr.saturating_add(ro_len)
    } else {
        prep.text_vaddr.saturating_add(text_len as u64)
    };
    let rw_file_offset = usize::try_from(align_up_4096(elf.len() as u64))
        .map_err(|_e| AotError::UnsupportedGraph("AArch64 shared RW segment offset overflow"))?;
    elf.resize(rw_file_offset, 0);
    let rw_vaddr = a64_next_seg_vaddr(prev_vaddr_end, rw_file_offset as u64);

    let dyn_start = elf.len();
    for &lib_off in &prep.lib_str_offs {
        push_a64_elf64_dyn(elf, 1, lib_off); // DT_NEEDED
    }
    push_a64_elf64_dyn(elf, 4, prep.hash_off as u64); // DT_HASH
    push_a64_elf64_dyn(elf, 5, prep.dynstr_off as u64); // DT_STRTAB
    push_a64_elf64_dyn(elf, 6, prep.dynsym_off as u64); // DT_SYMTAB
    push_a64_elf64_dyn(elf, 10, prep.dynstr_sz as u64); // DT_STRSZ
    push_a64_elf64_dyn(elf, 11, 24); // DT_SYMENT
    if let Some(fini_off) = fini_code_off {
        push_a64_elf64_dyn(elf, 13, prep.text_vaddr.saturating_add(fini_off as u64));
        // DT_FINI
    }
    if prep.rela_count > 0 {
        push_a64_elf64_dyn(elf, 7, prep.rela_off as u64); // DT_RELA
        push_a64_elf64_dyn(elf, 8, (prep.rela_count.saturating_mul(24)) as u64); // DT_RELASZ
        push_a64_elf64_dyn(elf, 9, 24); // DT_RELAENT
    }
    push_a64_elf64_dyn(elf, 0, 0); // DT_NULL
    let dyn_bytes = elf.len().saturating_sub(dyn_start);

    let got_file_offset = elf.len();
    let got_vaddr =
        rw_vaddr.saturating_add((got_file_offset.saturating_sub(rw_file_offset)) as u64);
    elf.resize(
        got_file_offset.saturating_add(prep.rela_count.saturating_mul(8)),
        0,
    );
    let rw_filesz = elf.len().saturating_sub(rw_file_offset);
    let pool_rel_off = (rw_filesz.saturating_add(crate::aot_windows::SHARED_CTX_POOL_STRIDE - 1))
        & !(crate::aot_windows::SHARED_CTX_POOL_STRIDE - 1);
    let pool_vaddr = rw_vaddr.saturating_add(pool_rel_off as u64);
    let rw_memsz = pool_rel_off.saturating_add(crate::aot_windows::SHARED_CTX_POOL_BYTES);

    // 3. Patch `.rela.dyn` `r_offset` entries (0-based vaddr).
    for k in 0..prep.rela_count {
        let entry_off = prep.rela_off.saturating_add(k.saturating_mul(24));
        let slot_vaddr = got_vaddr.saturating_add((k.saturating_mul(8)) as u64);
        let dst = elf
            .get_mut(entry_off..entry_off.saturating_add(8))
            .ok_or(AotError::UnsupportedGraph(".rela.dyn patch out of bounds"))?;
        dst.copy_from_slice(&slot_vaddr.to_le_bytes());
    }

    // 4. Patch all `ADRP+ADD` GOT address loads and shared context pool address loads in `.text`.
    for &(adrp_code_off, ffi_id) in got_patches {
        let idx = usize::from(ffi_id);
        if idx >= prep.rela_count {
            return Err(AotError::UnsupportedGraph("GOT patch ffi_id out of range"));
        }
        let adrp_file_pos = prep.text_file_offset.saturating_add(adrp_code_off);
        let pc_vaddr = prep.text_vaddr.saturating_add(adrp_code_off as u64);
        let slot_vaddr = got_vaddr.saturating_add((idx.saturating_mul(8)) as u64);
        patch_adrp_add_vaddr(elf, adrp_file_pos, pc_vaddr, slot_vaddr)?;
    }
    for &adrp_code_off in shared_pool_adrp_patches {
        let adrp_file_pos = prep.text_file_offset.saturating_add(adrp_code_off);
        let pc_vaddr = prep.text_vaddr.saturating_add(adrp_code_off as u64);
        patch_adrp_add_vaddr(elf, adrp_file_pos, pc_vaddr, pool_vaddr)?;
    }

    // 5. Append `.shstrtab` + 7-entry ELF64 Section Header Table for `-l` linking & `readelf`/`llvm-objdump`.
    let (shoff, shnum, shstrndx) = append_shared_lib_section_headers(
        elf,
        prep.text_file_offset as u64,
        prep.text_vaddr,
        text_len as u64,
        prep.dynstr_off as u64,
        prep.dynstr_off as u64,
        prep.dynstr_sz as u64,
        prep.dynsym_off as u64,
        prep.dynsym_off as u64,
        (prep.dynsym_count.saturating_mul(24)) as u64,
        prep.hash_off as u64,
        prep.hash_off as u64,
        prep.hash_sz as u64,
        rw_file_offset as u64,
        rw_vaddr,
        dyn_bytes as u64,
    );

    // 6. Write `Elf64_Ehdr` (`ET_DYN = 3`, `EM_AARCH64 = 183`, `e_entry = 0`) + `Phdr`s.
    let hdr_len =
        ELF_EHDR_SIZE.saturating_add(usize::from(prep.phnum).saturating_mul(ELF_PHDR_SIZE));
    let mut hdr = Vec::with_capacity(hdr_len);
    hdr.extend_from_slice(&[0x7F, b'E', b'L', b'F', 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    hdr.extend_from_slice(&3u16.to_le_bytes()); // ET_DYN
    hdr.extend_from_slice(&183u16.to_le_bytes()); // EM_AARCH64 (183)
    hdr.extend_from_slice(&1u32.to_le_bytes()); // EV_CURRENT
    hdr.extend_from_slice(&0u64.to_le_bytes()); // e_entry = 0
    hdr.extend_from_slice(&(ELF_EHDR_SIZE as u64).to_le_bytes()); // e_phoff = 64
    hdr.extend_from_slice(&shoff.to_le_bytes()); // e_shoff
    hdr.extend_from_slice(&0u32.to_le_bytes()); // e_flags
    hdr.extend_from_slice(&(ELF_EHDR_SIZE as u16).to_le_bytes());
    hdr.extend_from_slice(&(ELF_PHDR_SIZE as u16).to_le_bytes());
    hdr.extend_from_slice(&prep.phnum.to_le_bytes());
    hdr.extend_from_slice(&64u16.to_le_bytes()); // e_shentsize
    hdr.extend_from_slice(&shnum.to_le_bytes()); // e_shnum = 7
    hdr.extend_from_slice(&shstrndx.to_le_bytes()); // e_shstrndx = 6

    let phdr_table_bytes = (usize::from(prep.phnum).saturating_mul(ELF_PHDR_SIZE)) as u64;
    // Phdr 0: PT_PHDR (6)
    push_a64_elf64_phdr(
        &mut hdr,
        A64ElfPhdrSpec {
            p_type: 6,
            p_flags: 4,
            p_offset: ELF_EHDR_SIZE as u64,
            p_vaddr: ELF_EHDR_SIZE as u64,
            p_filesz: phdr_table_bytes,
            p_memsz: phdr_table_bytes,
            p_align: 8,
        },
    );
    // Phdr 1: PT_LOAD R (headers + .hash + .dynsym + .dynstr + .rela.dyn)
    push_a64_elf64_phdr(
        &mut hdr,
        A64ElfPhdrSpec {
            p_type: 1,
            p_flags: 4,
            p_offset: 0,
            p_vaddr: 0,
            p_filesz: prep.prefix_filesz as u64,
            p_memsz: prep.prefix_filesz as u64,
            p_align: A64_ELF_PAGE_ALIGN,
        },
    );
    // Phdr 2: PT_LOAD RX (pure 4-byte ARM64 `.text`, 64 KiB congruent)
    push_a64_elf64_phdr(
        &mut hdr,
        A64ElfPhdrSpec {
            p_type: 1,
            p_flags: 5,
            p_offset: prep.text_file_offset as u64,
            p_vaddr: prep.text_vaddr,
            p_filesz: text_len as u64,
            p_memsz: text_len as u64,
            p_align: A64_ELF_PAGE_ALIGN,
        },
    );
    // Optional Phdr 3: PT_LOAD R (rodata)
    if let Some((ro_off, ro_vaddr, ro_len)) = rodata_segment {
        push_a64_elf64_phdr(
            &mut hdr,
            A64ElfPhdrSpec {
                p_type: 1,
                p_flags: 4,
                p_offset: ro_off,
                p_vaddr: ro_vaddr,
                p_filesz: ro_len,
                p_memsz: ro_len,
                p_align: A64_ELF_PAGE_ALIGN,
            },
        );
    }
    // PT_LOAD RW (.dynamic + .got + .bss shared context pool)
    push_a64_elf64_phdr(
        &mut hdr,
        A64ElfPhdrSpec {
            p_type: 1,
            p_flags: 6,
            p_offset: rw_file_offset as u64,
            p_vaddr: rw_vaddr,
            p_filesz: rw_filesz as u64,
            p_memsz: rw_memsz as u64,
            p_align: A64_ELF_PAGE_ALIGN,
        },
    );
    // PT_DYNAMIC (2)
    push_a64_elf64_phdr(
        &mut hdr,
        A64ElfPhdrSpec {
            p_type: 2,
            p_flags: 6,
            p_offset: rw_file_offset as u64,
            p_vaddr: rw_vaddr,
            p_filesz: dyn_bytes as u64,
            p_memsz: dyn_bytes as u64,
            p_align: 8,
        },
    );
    // PT_GNU_STACK (0x6474_E551), non-executable RW stack
    push_a64_elf64_phdr(
        &mut hdr,
        A64ElfPhdrSpec {
            p_type: 0x6474_E551,
            p_flags: 6,
            p_offset: 0,
            p_vaddr: 0,
            p_filesz: 0,
            p_memsz: 0,
            p_align: 16,
        },
    );

    let dst = elf
        .get_mut(..hdr_len)
        .ok_or(AotError::UnsupportedGraph("AArch64 shared ELF header OOB"))?;
    dst.copy_from_slice(&hdr);
    Ok(())
}

/// Emits the ARMv8.0-A (`ldaxr`/`stlxr`/`clrex`) lock-free `(meta, guarded_stack)` context pool
/// acquire helper shared by `AArch64Linux` `.so` and `AArch64Macos` `.dylib`.
///
/// Probes up to 64 cache-line-padded slots starting at `((sp >> 12) ^ (sp >> 21)) & 63` using
/// load-before-RMW. On hit, zeroes `[meta .. meta + meta_bytes)` in 16-byte chunks while
/// preserving `[meta + SC_STACK_BASE_OFF]` and `[meta + SC_META_BYTES_OFF]` and returns `x0 = meta`.
/// On miss, returns `x0 = 0`. Never touches `x18` or emits ARMv8.1 LSE instructions.
fn emit_a64_shared_ctx_pool_acquire(
    asm: &mut Arm64Asm,
    patches: &mut A64PatchLists,
) -> Result<(), AotError> {
    let pool_adrp = asm.adrp_add_placeholder(X9);
    patches.shared_pool_adrp_patches.push(pool_adrp);
    // x10 = ((sp >> 12) ^ (sp >> 21)) & 63
    asm.mov_from_sp(X10);
    asm.lsr_imm(X11, X10, 12);
    asm.lsr_imm(X10, X10, 21);
    asm.eor_x(X10, X11, X10);
    asm.movz(X11, 63, 0);
    asm.and_x(X10, X10, X11);
    asm.movz(X12, crate::aot_windows::SHARED_CTX_POOL_SLOTS as u16, 0);

    let probe_loop = asm.pos();
    asm.add_x_lsl(X13, X9, X10, 6); // slot_addr = pool_base + slot * 64
    asm.ldr_x_uoff(X0, X13, 0); // load-before-RMW
    let empty_slot = asm.cbz_placeholder(X0);
    let llsc_retry = asm.pos();
    asm.ldaxr_x(X0, X13);
    let try_claim = asm.cbnz_placeholder(X0);
    asm.clrex();
    let lost_race = asm.b_placeholder();
    let try_claim_pos = asm.pos();
    asm.patch_b_cond(try_claim, try_claim_pos)?;
    asm.stlxr_x(X14, XZR, X13); // w14 status != XZR && != X13
    let retry_p = asm.cbnz_w_placeholder(X14);
    asm.patch_b_cond(retry_p, llsc_retry)?;

    // Pool hit: `x0` owns `meta_base`. Preserve `SC_STACK_BASE_OFF` & `SC_META_BYTES_OFF`,
    // zero `[x0 .. x0 + meta_bytes)` in 16-byte chunks, and restore both fields.
    asm.ldr_x_uoff(X10, X0, SC_STACK_BASE_OFF as u32);
    asm.ldr_x_uoff(X11, X0, SC_META_BYTES_OFF as u32);
    asm.mov_x(X12, X0);
    asm.add_x(X13, X0, X11);
    let zero_loop = asm.pos();
    asm.stp_post(XZR, XZR, X12, 16);
    asm.cmp_x(X12, X13);
    let zero_back = asm.b_cond_placeholder(CC_LO);
    asm.patch_b_cond(zero_back, zero_loop)?;
    asm.str_x_uoff(X10, X0, SC_STACK_BASE_OFF as u32);
    asm.str_x_uoff(X11, X0, SC_META_BYTES_OFF as u32);
    asm.ret();

    let next_slot = asm.pos();
    asm.patch_b_cond(empty_slot, next_slot)?;
    asm.patch_b(lost_race, next_slot)?;
    asm.add_imm(X10, X10, 1);
    asm.movz(X11, 63, 0);
    asm.and_x(X10, X10, X11);
    asm.sub_imm(X12, X12, 1);
    let probe_back = asm.cbnz_placeholder(X12);
    asm.patch_b_cond(probe_back, probe_loop)?;
    asm.movz(X0, 0, 0);
    asm.ret();
    Ok(())
}

/// Emits the ARMv8.0-A library-unload teardown routine invoked via `DT_FINI` (`13`) on
/// `AArch64Linux` `ET_DYN` `.so` and via `___cxa_atexit` on `AArch64Macos` `MH_DYLIB`.
///
/// Atomically swaps all 64 cache-line slots to `0` (`ldaxr`/`stlxr`/`clrex`) and unmaps every
/// cached `(stack_base, meta_base)` mapping via `SYS_munmap` (Linux) or `_munmap` (macOS).
fn emit_a64_shared_ctx_pool_fini(
    asm: &mut Arm64Asm,
    stack_total_bytes: u64,
    patches: &mut A64PatchLists,
) -> Result<(), AotError> {
    asm.stp_pre(X29_FP, X30_LR, SP, -16);
    asm.stp_pre(X19, X20, SP, -16);
    asm.stp_pre(X21, X22, SP, -16);
    asm.mov_from_sp(X29_FP);

    let pool_adrp = asm.adrp_add_placeholder(X19);
    patches.shared_pool_adrp_patches.push(pool_adrp);
    asm.movz(X20, crate::aot_windows::SHARED_CTX_POOL_SLOTS as u16, 0);

    let slot_loop = asm.pos();
    asm.ldr_x_uoff(X21, X19, 0); // load-before-RMW
    let empty_slot = asm.cbz_placeholder(X21);
    let llsc_retry = asm.pos();
    asm.ldaxr_x(X21, X19);
    let try_claim = asm.cbnz_placeholder(X21);
    asm.clrex();
    let lost_race = asm.b_placeholder();
    let try_claim_pos = asm.pos();
    asm.patch_b_cond(try_claim, try_claim_pos)?;
    asm.stlxr_x(X22, XZR, X19); // w22 status != XZR && != X19
    let retry_p = asm.cbnz_w_placeholder(X22);
    asm.patch_b_cond(retry_p, llsc_retry)?;

    // Unmap guarded stack if non-zero.
    asm.ldr_x_uoff(X0, X21, SC_STACK_BASE_OFF as u32);
    let skip_stack = asm.cbz_placeholder(X0);
    asm.mov_imm64(X1, stack_total_bytes);
    asm.sys_munmap_x0_x1();
    let skip_stack_pos = asm.pos();
    asm.patch_b_cond(skip_stack, skip_stack_pos)?;

    // Unmap `x21` metadata buffer.
    asm.mov_x(X0, X21);
    asm.ldr_x_uoff(X1, X21, SC_META_BYTES_OFF as u32);
    asm.sys_munmap_x0_x1();

    let next_slot = asm.pos();
    asm.patch_b_cond(empty_slot, next_slot)?;
    asm.patch_b(lost_race, next_slot)?;
    asm.add_imm(X19, X19, crate::aot_windows::SHARED_CTX_POOL_STRIDE as u16);
    asm.sub_imm(X20, X20, 1);
    let loop_back = asm.cbnz_placeholder(X20);
    asm.patch_b_cond(loop_back, slot_loop)?;

    asm.ldp_post(X21, X22, SP, 16);
    asm.ldp_post(X19, X20, SP, 16);
    asm.ldp_post(X29_FP, X30_LR, SP, 16);
    asm.ret();
    Ok(())
}

/// Emits AAPCS64 host callee-saved register restore (`add sp, #208`, pop `q8..=q15`, pop `x19..=x30`, `ret`).
fn emit_a64_shared_host_epilogue_ret(asm: &mut Arm64Asm) {
    asm.add_sp(208);
    asm.ldp_q_post(14, 15, SP, 32);
    asm.ldp_q_post(12, 13, SP, 32);
    asm.ldp_q_post(10, 11, SP, 32);
    asm.ldp_q_post(8, 9, SP, 32);
    asm.ldp_post(X29_FP, X30_LR, SP, 16);
    asm.ldp_post(X27_BUDGET, X28_META, SP, 16);
    asm.ldp_post(X25, X26, SP, 16);
    asm.ldp_post(X23, X24, SP, 16);
    asm.ldp_post(X21, X22, SP, 16);
    asm.ldp_post(X19, X20, SP, 16);
    asm.ret();
}

/// Emits the shared AArch64 trap landing pad (`x0 = trap_code`, clears `x1 = 0`) followed by the
/// shared epilogue & cleanup routine (`x0 = status`, `x1 = bits`, `x28 = meta_base`).
#[expect(
    clippy::too_many_lines,
    reason = "complete AArch64 ET_DYN trap/epilogue cleanup including unjoined pthread workers, VFDs, regions, and channels"
)]
fn emit_a64_shared_trap_and_epilogue(
    asm: &mut Arm64Asm,
    needs_vfd_table: bool,
    has_epoll_create: bool,
    tables: &AotDispatchTables,
    stack_total_bytes: u64,
    patches: &mut A64PatchLists,
) -> Result<usize, AotError> {
    let chans = &tables.chans;
    let total_chan_bytes = tables.total_chan_bytes;
    // Trap landing pad entry: `x0 = trap_code`, clear `x1 = 0`, fall through to epilogue.
    asm.movz(X1, 0, 0);

    let epilogue_off = asm.pos();
    // Restore host `sp` and preserve `(status, bits)` in `(x19, x20)`.
    asm.ldr_x_uoff(X9, X28_META, SC_LANDING_SP_OFF as u32);
    asm.mov_to_sp(X9);
    asm.mov_x(X19, X0);
    asm.mov_x(X20, X1);

    // 0. Join and reclaim all remaining live `pthread` workers BEFORE closing VFDs or unmapping `shared_conc`.
    if tables.has_task_table && (asm.is_macos || tables.pthread_join_got_id.is_some()) {
        asm.ldr_x_uoff(X21, X28_META, A64_SHARED_CONC_OFF);
        let skip_workers_p = asm.cbz_placeholder(X21);

        emit_a64_close_all_chans(asm, chans)?;

        let sweep_start = asm.pos();
        asm.movz(X24, 0, 0); // any_active = 0
        asm.ldr_x_uoff(X21, X28_META, A64_SHARED_CONC_OFF);
        if tables.task_table_offset > 0 {
            asm.mov_imm64(X9, tables.task_table_offset);
            asm.add_x(X21, X21, X9);
        }
        asm.movz(X22, 0, 0); // slot_idx = 0

        let slot_loop = asm.pos();
        asm.ldar_x(X9, X21); // state (low 32) | gen (high 32)
        asm.mov_w(X10, X9); // state
        let free_next_p = asm.cbz_w_placeholder(X10);
        asm.cmp_w_imm(X10, A64_TASK_STATE_RUNNING as u16);
        let busy_p1 = asm.b_cond_placeholder(CC_NE);

        // Attempt 64-bit CAS `(Running | gen) -> (Joining | gen)` (`X11 = X9 + 1`).
        asm.add_imm(X11, X9, 1);
        let scas_loop = asm.pos();
        asm.ldaxr_x(X12, X21);
        asm.cmp_x(X12, X9);
        let busy_clrex_p = asm.b_cond_placeholder(CC_NE);
        asm.stlxr_x(X13, X11, X21);
        let scas_retry = asm.cbnz_w_placeholder(X13);
        asm.patch_b_cond(scas_retry, scas_loop)?;
        let won_p = asm.b_placeholder();

        let busy_clrex_pos = asm.pos();
        asm.patch_b_cond(busy_clrex_p, busy_clrex_pos)?;
        asm.clrex();
        let busy_p2 = asm.b_placeholder();

        let won_pos = asm.pos();
        asm.patch_b(won_p, won_pos)?;
        asm.movz(X24, 1, 0); // any_active = 1
        asm.add_imm(X23, X21, A64_TASK_OFF_PTHREAD_ID as u16);
        let wait_pt = asm.pos();
        asm.ldar_x(X0, X23);
        let got_pt_p = asm.cbnz_placeholder(X0);
        asm.yield_insn();
        asm.b_to(wait_pt)?;
        let got_pt_pos = asm.pos();
        asm.patch_b_cond(got_pt_p, got_pt_pos)?;

        // Call `pthread_join(X0 = pthread_id, X1 = NULL)`.
        asm.movz(X1, 0, 0);
        if let Some(pt_join_id) = tables.pthread_join_got_id {
            let adrp_got = asm.adrp_add_placeholder(X16);
            patches.got_patches.push((adrp_got, pt_join_id));
            asm.ldr_x_uoff(X16, X16, 0);
            asm.blr(X16);
        } else {
            asm.darwin_call(DarwinSym::PthreadJoin);
        }
        asm.dmb_ish();

        // Unmap worker stack + worker_x28.
        asm.ldr_x_uoff(X0, X21, A64_TASK_OFF_STACK_BASE);
        asm.ldr_x_uoff(X1, X21, A64_TASK_OFF_STACK_LEN);
        asm.sys_munmap_x0_x1();
        asm.ldr_x_uoff(X0, X21, A64_TASK_OFF_X28_BASE);
        asm.ldr_x_uoff(X1, X21, A64_TASK_OFF_X28_LEN);
        asm.sys_munmap_x0_x1();

        // Clear fields, advance non-zero generation (`u32::MAX -> 1`), and publish `((new_gen << 32) | Free)`.
        asm.str_x_uoff(XZR, X21, A64_TASK_OFF_PTHREAD_ID);
        asm.str_x_uoff(XZR, X21, A64_TASK_OFF_TRAP_CODE);
        asm.ldr_w_uoff(X10, X21, A64_TASK_OFF_GEN);
        asm.add_w_imm(X10, X10, 1);
        asm.movz(X9, 1, 0);
        asm.cmp_w_imm(X10, 0);
        asm.csel_w(X10, X9, X10, CC_EQ);
        asm.lsl_imm(X9, X10, 32);
        asm.stlr_x(X9, X21);
        asm.dmb_ish();
        let joined_next_p = asm.b_placeholder();

        let busy_pos = asm.pos();
        asm.patch_b_cond(busy_p1, busy_pos)?;
        asm.patch_b(busy_p2, busy_pos)?;
        asm.movz(X24, 1, 0);
        asm.yield_insn();

        let slot_next_pos = asm.pos();
        asm.patch_b_cond(free_next_p, slot_next_pos)?;
        asm.patch_b(joined_next_p, slot_next_pos)?;
        asm.add_imm(X21, X21, A64_TASK_SLOT_BYTES as u16);
        asm.add_imm(X22, X22, 1);
        asm.cmp_imm(X22, MAX_LIVE_TASKS as u16);
        let slot_back = asm.b_cond_placeholder(CC_LO);
        asm.patch_b_cond(slot_back, slot_loop)?;

        let sweep_back = asm.cbnz_placeholder(X24);
        asm.patch_b_cond(sweep_back, sweep_start)?;

        // Propagate recorded worker trap_code if parent status is currently 0.
        asm.ldr_x_uoff(X21, X28_META, A64_SHARED_CONC_OFF);
        if tables.shared_trap_code_offset > 0 {
            asm.mov_imm64(X9, tables.shared_trap_code_offset);
            asm.add_x(X21, X21, X9);
        }
        asm.ldr_x_uoff(X9, X21, 0);
        let keep1 = asm.cbnz_w_placeholder(X19);
        let keep2 = asm.cbz_w_placeholder(X9);
        asm.mov_w(X19, X9);
        asm.movz(X20, 0, 0);
        let keep_pos = asm.pos();
        asm.patch_b_cond(keep1, keep_pos)?;
        asm.patch_b_cond(keep2, keep_pos)?;

        let skip_workers_pos = asm.pos();
        asm.patch_b_cond(skip_workers_p, skip_workers_pos)?;
    }

    // 1. Close open guest VFDs (`fd = 3..1024`) when `needs_vfd_table`.
    // Each VFD slot has canonical layout `[os_fd: i32 (+0), tag_flags: u32 (+4)]`.
    if needs_vfd_table {
        if asm.is_macos {
            asm.movz(X22, 3, 0); // vfd = 3..1024
            let vfd_loop = asm.pos();
            asm.ldr_x_uoff(X21, X28_META, A64_VFD_BASE_OFF);
            asm.add_x_lsl(X21, X21, X22, 3);
            asm.ldr_w_uoff(X23, X21, 4); // tag_flags
            asm.tst_bit(X23, 31); // skip CLAIMING
            let skip_vfd_0 = asm.b_cond_placeholder(CC_NE);
            asm.and_w_low_bits(X23, X23, 4); // kind
            let skip_vfd_1 = asm.cbz_w_placeholder(X23);
            asm.ldrsw_uoff(X0, X21, 0); // os_fd
            asm.cmp_imm(X0, 0);
            let skip_vfd_2 = asm.b_cond_placeholder(CC_LT);
            asm.darwin_call(DarwinSym::Close);

            // If EVENTFD: close self-pipe write_fd.
            asm.cmp_w_imm(X23, A64_VFD_KIND_EVENTFD as u16);
            let not_efd = asm.b_cond_placeholder(CC_NE);
            asm.ldr_x_uoff(X9, X28_META, A64_VFD_BASE_OFF);
            asm.movz(X10, A64_MACOS_VFD_AUX_REL as u16, 0);
            asm.add_x(X9, X9, X10);
            asm.add_x_lsl(X9, X9, X22, 4);
            asm.ldrsw_uoff(X0, X9, 8);
            asm.cmp_imm(X0, 0);
            let skip_wfd = asm.b_cond_placeholder(CC_LT);
            asm.darwin_call(DarwinSym::Close);
            let after_efd = asm.pos();
            asm.patch_b_cond(not_efd, after_efd)?;
            asm.patch_b_cond(skip_wfd, after_efd)?;

            // If EPOLL: unmap 16 KiB ep_state_ptr.
            asm.cmp_w_imm(X23, A64_VFD_KIND_EPOLL as u16);
            let not_ep = asm.b_cond_placeholder(CC_NE);
            asm.ldr_x_uoff(X9, X28_META, A64_VFD_BASE_OFF);
            asm.movz(X10, A64_MACOS_VFD_AUX_REL as u16, 0);
            asm.add_x(X9, X9, X10);
            asm.add_x_lsl(X9, X9, X22, 4);
            asm.ldr_x_uoff(X0, X9, 0);
            let skip_ep = asm.cbz_placeholder(X0);
            asm.movz(X1, MACOS_VM_PAGE_SIZE as u16, 0);
            asm.sys_munmap_x0_x1();
            let after_ep = asm.pos();
            asm.patch_b_cond(not_ep, after_ep)?;
            asm.patch_b_cond(skip_ep, after_ep)?;

            let vfd_next = asm.pos();
            asm.patch_b_cond(skip_vfd_0, vfd_next)?;
            asm.patch_b_cond(skip_vfd_1, vfd_next)?;
            asm.patch_b_cond(skip_vfd_2, vfd_next)?;
            asm.add_imm(X22, X22, 1);
            asm.cmp_imm(X22, A64_VFD_MAX_FDS as u16);
            asm.b_cond_to(CC_LO, vfd_loop)?;
        } else {
            asm.addr_uoff(X21, X28_META, A64_VFD_TABLE_OFF + 24);
            asm.movz(X22, 3, 0); // guest vfd index 3..1024
            let vfd_loop = asm.pos();
            asm.ldr_w_uoff(X9, X21, 4); // tag_flags
            asm.tst_bit(X9, 31); // skip CLAIMING (0x8000_0000)
            let skip_vfd_0 = asm.b_cond_placeholder(CC_NE);
            asm.movz(X10, 0x0F, 0);
            asm.tst_x(X9, X10);
            let skip_vfd_1 = asm.b_cond_placeholder(CC_EQ);
            let mut skip_vfd_io_uring: Option<usize> = None;
            if has_epoll_create {
                asm.mov_x(X0, X22);
                asm.mov_x(X1, X9);
                let bl_pos = asm.bl_placeholder();
                patches
                    .stub_patches
                    .push((bl_pos, A64StubKind::IoUringClose, false));
                asm.tst_bit(X0, 0); // bit 0: ring fd already closed
                skip_vfd_io_uring = Some(asm.b_cond_placeholder(CC_NE));
            }
            asm.ldrsw_uoff(X0, X21, 0); // os_fd (sign-extended)
            asm.tst_bit(X0, 31);
            let skip_vfd_2 = asm.b_cond_placeholder(CC_NE);
            asm.movz(X8, SYS_CLOSE as u16, 0);
            asm.svc0();
            let vfd_next = asm.pos();
            asm.patch_b_cond(skip_vfd_0, vfd_next)?;
            asm.patch_b_cond(skip_vfd_1, vfd_next)?;
            if let Some(p) = skip_vfd_io_uring {
                asm.patch_b_cond(p, vfd_next)?;
            }
            asm.patch_b_cond(skip_vfd_2, vfd_next)?;
            asm.add_imm(X21, X21, 8);
            asm.add_imm(X22, X22, 1);
            asm.cmp_imm(X22, A64_VFD_MAX_FDS as u16);
            asm.b_cond_to(CC_LO, vfd_loop)?;
            // N5: Unmap the 16 KiB `IoUringGlobal` table if lazily allocated during this `ET_DYN` call.
            if has_epoll_create {
                asm.ldr_x_uoff(X9, X28_META, A64_VFD_BASE_OFF);
                let skip_iou_g1 = asm.cbz_placeholder(X9);
                asm.ldr_x_uoff(X0, X9, crate::aot_io_uring::VFD_HDR_GLOBAL_PTR_OFF as u32);
                let skip_iou_g2 = asm.cbz_placeholder(X0);
                asm.str_x_uoff(XZR, X9, crate::aot_io_uring::VFD_HDR_GLOBAL_PTR_OFF as u32);
                asm.mov_imm64(X1, u64::from(crate::aot_io_uring::GLOBAL_MMAP_BYTES));
                asm.sys_munmap_x0_x1();
                let skip_iou_g_pos = asm.pos();
                asm.patch_b_cond(skip_iou_g1, skip_iou_g_pos)?;
                asm.patch_b_cond(skip_iou_g2, skip_iou_g_pos)?;
            }
        }
    }

    // 2. Unmap all unpinned regions (`slot = 0..64`).
    asm.ldr_x_uoff(X21, X28_META, SC_CALLER_PINNED_MASK_OFF as u32);
    asm.movz(X22, 0, 0);
    let reg_loop = asm.pos();
    asm.lsrv_x(X9, X21, X22);
    asm.tst_bit(X9, 0);
    let skip_reg_1 = asm.b_cond_placeholder(CC_NE); // pinned caller buffer!
    asm.lsl_imm(X9, X22, 5);
    asm.add_x(X9, X28_META, X9);
    asm.ldr_x_uoff(X1, X9, 16); // cap
    let skip_reg_2 = asm.cbz_placeholder(X1);
    asm.ldr_x_uoff(X0, X9, 0); // ptr
    asm.sys_munmap_x0_x1();
    let reg_next = asm.pos();
    asm.patch_b_cond(skip_reg_1, reg_next)?;
    asm.patch_b_cond(skip_reg_2, reg_next)?;
    asm.add_imm(X22, X22, 1);
    asm.cmp_imm(X22, MAX_REGION_SLOTS as u16);
    let reg_back = asm.b_cond_placeholder(CC_LO);
    asm.patch_b_cond(reg_back, reg_loop)?;

    // 3. Drain queued `ChanKind::Region` buffers and unmap optional channel arena.
    if total_chan_bytes > 0 {
        asm.ldr_x_uoff(X21, X28_META, A64_SHARED_CONC_OFF);
        let skip_chan = asm.cbz_placeholder(X21);
        for chan_opt in chans {
            let Some(chan) = *chan_opt else {
                continue;
            };
            if chan.kind != ChanKind::Region {
                continue;
            }
            if chan.byte_offset == 0 {
                asm.mov_x(X22, X21);
            } else {
                asm.mov_imm64(X9, chan.byte_offset);
                asm.add_x(X22, X21, X9);
            }
            asm.ldr_w_uoff(X23, X22, A64_CHAN_OFF_COUNT);
            let chan_done_p = asm.cbz_w_placeholder(X23);
            asm.ldr_w_uoff(X24, X22, A64_CHAN_OFF_HEAD);
            let drain_loop = asm.pos();
            asm.add_imm(X9, X22, 64);
            asm.add_x_lsl(X9, X9, X24, 5);
            asm.ldr_x_uoff(X1, X9, 16); // cap
            let skip_unmap_p = asm.cbz_placeholder(X1);
            asm.ldr_x_uoff(X0, X9, 0); // base
            asm.sys_munmap_x0_x1();
            let drain_next = asm.pos();
            asm.patch_b_cond(skip_unmap_p, drain_next)?;
            asm.add_w_imm(X24, X24, 1);
            asm.ldr_w_uoff(X10, X22, A64_CHAN_OFF_CAP);
            asm.cmp_w(X24, X10);
            asm.csel_w(X24, XZR, X24, CC_EQ);
            asm.sub_w_imm(X23, X23, 1);
            let back = asm.cbnz_w_placeholder(X23);
            asm.patch_b_cond(back, drain_loop)?;
            let chan_done_pos = asm.pos();
            asm.patch_b_cond(chan_done_p, chan_done_pos)?;
        }
        if asm.is_macos && chans.iter().any(Option::is_some) {
            asm.ldr_x_uoff(X22, X28_META, A64_MACOS_CHAN_SYNC_OFF);
            let skip_sync_d = asm.cbz_placeholder(X22);
            asm.add_imm(X0, X22, 64);
            asm.darwin_call(DarwinSym::PthreadCondDestroy);
            asm.mov_x(X0, X22);
            asm.darwin_call(DarwinSym::PthreadMutexDestroy);
            let skip_sync_d_pos = asm.pos();
            asm.patch_b_cond(skip_sync_d, skip_sync_d_pos)?;
        }
        asm.mov_x(X0, X21);
        asm.mov_imm64(X1, total_chan_bytes);
        asm.sys_munmap_x0_x1();
        let skip_chan_pos = asm.pos();
        asm.patch_b_cond(skip_chan, skip_chan_pos)?;
    }

    // 4. Return `(x28, guarded_stack)` to the lock-free context pool whenever `status != 74` and
    //    `[x28 + SC_STACK_BASE_OFF] != 0`; fall back to `munmap` when full or OOM.
    asm.cmp_w_imm(X19, AOT_EXIT_REGION_OOM as u16);
    let fallback_oom = asm.b_cond_placeholder(CC_EQ);
    asm.ldr_x_uoff(X9, X28_META, SC_STACK_BASE_OFF as u32);
    let fallback_no_stack = asm.cbz_placeholder(X9);

    let pool_adrp = asm.adrp_add_placeholder(X9);
    patches.shared_pool_adrp_patches.push(pool_adrp);
    // x10 = ((sp >> 12) ^ (sp >> 21)) & 63
    asm.mov_from_sp(X10);
    asm.lsr_imm(X11, X10, 12);
    asm.lsr_imm(X10, X10, 21);
    asm.eor_x(X10, X11, X10);
    asm.movz(X11, 63, 0);
    asm.and_x(X10, X10, X11);
    asm.movz(X12, crate::aot_windows::SHARED_CTX_POOL_SLOTS as u16, 0);

    let mut pooled_done_patches: Vec<usize> = Vec::new();
    let mut pooled_done_cond_patches: Vec<usize> = Vec::new();
    let rel_loop = asm.pos();
    asm.add_x_lsl(X13, X9, X10, 6); // slot_addr = pool_base + slot * 64
    asm.ldr_x_uoff(X14, X13, 0); // load-before-RMW
    let occupied_slot = asm.cbnz_placeholder(X14);
    let rel_llsc = asm.pos();
    asm.ldaxr_x(X14, X13);
    let try_store = asm.cbz_placeholder(X14);
    asm.clrex();
    let lost_store_race = asm.b_placeholder();
    let try_store_pos = asm.pos();
    asm.patch_b_cond(try_store, try_store_pos)?;
    asm.stlxr_x(X15, X28_META, X13); // w15 != X28_META && != X13
    let retry_store = asm.cbnz_w_placeholder(X15);
    asm.patch_b_cond(retry_store, rel_llsc)?;

    // Inserted into pool! On Apple Silicon macOS `MH_DYLIB`, lazily register `fini_fn` once via
    // `___cxa_atexit(fini_fn, pool_base, pool_base)` guarded by `[pool_base + 4096]` (`0 -> 1`).
    if asm.is_macos {
        asm.add_imm_lsl12(X13, X9, 1); // x13 = pool_base + 4096
        asm.ldr_w_uoff(X14, X13, 0);
        pooled_done_cond_patches.push(asm.cbnz_w_placeholder(X14));
        let atexit_llsc = asm.pos();
        asm.ldaxr_w(X14, X13);
        let claim_atexit = asm.cbz_w_placeholder(X14);
        asm.clrex();
        pooled_done_patches.push(asm.b_placeholder());
        let claim_atexit_pos = asm.pos();
        asm.patch_b_cond(claim_atexit, claim_atexit_pos)?;
        asm.movz(X15, 1, 0);
        asm.stlxr_w(X14, X15, X13); // w14 != w15 && != X13
        let atexit_retry = asm.cbnz_w_placeholder(X14);
        asm.patch_b_cond(atexit_retry, atexit_llsc)?;
        let fini_adrp = asm.adrp_add_placeholder(X0);
        patches.shared_fini_adrp_patches.push(fini_adrp);
        asm.mov_x(X1, X9);
        // `___cxa_atexit` `dso_handle` (`X2`) MUST point into the executable `__TEXT` segment
        // (`&__mh_dylib_header` at `base_vmaddr`), because Darwin `dyld` passes only executable
        // segment ranges (`segExecutable`) to `__cxa_finalize_ranges` during `dlclose`!
        let dso_hdr_adrp = asm.adrp_add_placeholder(X2);
        patches.shared_dso_hdr_adrp_patches.push(dso_hdr_adrp);
        asm.darwin_call(DarwinSym::CxaAtexit);
    }
    pooled_done_patches.push(asm.b_placeholder());

    let rel_next = asm.pos();
    asm.patch_b_cond(occupied_slot, rel_next)?;
    asm.patch_b(lost_store_race, rel_next)?;
    asm.add_imm(X10, X10, 1);
    asm.movz(X11, 63, 0);
    asm.and_x(X10, X10, X11);
    asm.sub_imm(X12, X12, 1);
    let rel_back = asm.cbnz_placeholder(X12);
    asm.patch_b_cond(rel_back, rel_loop)?;

    // Fallback unmap path: unmap private guarded stack if mapped, then unmap `x28` metadata page(s).
    let fallback_pos = asm.pos();
    asm.patch_b_cond(fallback_oom, fallback_pos)?;
    asm.patch_b_cond(fallback_no_stack, fallback_pos)?;
    asm.ldr_x_uoff(X0, X28_META, SC_STACK_BASE_OFF as u32);
    let skip_stack = asm.cbz_placeholder(X0);
    asm.mov_imm64(X1, stack_total_bytes);
    asm.sys_munmap_x0_x1();
    let skip_stack_pos = asm.pos();
    asm.patch_b_cond(skip_stack, skip_stack_pos)?;

    // 5. Unmap `x28` metadata page(s).
    asm.mov_x(X0, X28_META);
    asm.ldr_x_uoff(X1, X28_META, SC_META_BYTES_OFF as u32);
    asm.sys_munmap_x0_x1();

    let pooled_done_pos = asm.pos();
    for p in pooled_done_patches {
        asm.patch_b(p, pooled_done_pos)?;
    }
    for p in pooled_done_cond_patches {
        asm.patch_b_cond(p, pooled_done_pos)?;
    }

    // 6. Populate `rul_abi_result_t` (`x0 = zero_ext(w19)`, `x1 = x20`) and restore host state.
    asm.mov_w(X0, X19);
    asm.mov_x(X1, X20);
    emit_a64_shared_host_epilogue_ret(asm);
    Ok(epilogue_off)
}

/// Emits one position-independent AAPCS64 C-ABI export stub for `exp`.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "complete AAPCS64 C-ABI prologue, argument validation, isolated context setup, call, and return stub"
)]
fn emit_a64_shared_export_stub(
    asm: &mut Arm64Asm,
    program: &RulProgram,
    exp: &ExportSymbol,
    regions: &[Option<AotRegionDecl>; MAX_REGION_SLOTS],
    tables: &AotDispatchTables,
    needs_path_scratch: bool,
    needs_vfd_table: bool,
    stack_total_bytes: u64,
    pool_acquire_off: usize,
    epilogue_off: usize,
    landing_adrp_patches: &mut Vec<usize>,
    patches: &mut A64PatchLists,
) -> Result<(), AotError> {
    // 1. Save host callee-saved registers (`x19..=x30`, `q8..=q15`) and allocate 208-byte host frame.
    asm.stp_pre(X19, X20, SP, -16);
    asm.stp_pre(X21, X22, SP, -16);
    asm.stp_pre(X23, X24, SP, -16);
    asm.stp_pre(X25, X26, SP, -16);
    asm.stp_pre(X27_BUDGET, X28_META, SP, -16);
    asm.stp_pre(X29_FP, X30_LR, SP, -16);
    asm.stp_q_pre(8, 9, SP, -32);
    asm.stp_q_pre(10, 11, SP, -32);
    asm.stp_q_pre(12, 13, SP, -32);
    asm.stp_q_pre(14, 15, SP, -32);
    asm.sub_sp(208);

    // 2. Spill all incoming AAPCS64 C-ABI arguments onto the host stack frame.
    let c_arity = usize::from(exp.c_arity);
    let mut int_idx: usize = 0;
    let mut fp_idx: usize = 0;
    let mut scalar_count: usize = 0;
    let mut buf_specs: Vec<(usize, AotRegionDecl)> = Vec::with_capacity(MAX_C_EXPORT_ARITY);
    let mut pinned_mask: u64 = 0;

    for (&p, &slot_u8) in exp.params.iter().zip(exp.bound_slots.iter()).take(c_arity) {
        match p {
            ExportParamKind::I64 => {
                let gpr = A64_FFI_INT_ARG_GPRS.get(int_idx).copied().ok_or(
                    AotError::UnsupportedGraph("AArch64 C export int arg overflow"),
                )?;
                int_idx += 1;
                let off = u32::try_from(scalar_count.saturating_mul(8)).unwrap_or(0);
                asm.str_x_uoff(gpr, SP, off);
                scalar_count += 1;
            }
            ExportParamKind::F64 => {
                let dreg = u8::try_from(fp_idx)
                    .map_err(|_e| AotError::UnsupportedGraph("AArch64 C export fp arg overflow"))?;
                fp_idx += 1;
                let off = u32::try_from(scalar_count.saturating_mul(8)).unwrap_or(0);
                asm.fmov_x_d(X9, dreg);
                asm.str_x_uoff(X9, SP, off);
                scalar_count += 1;
            }
            ExportParamKind::CallerBufRo | ExportParamKind::CallerBufMut => {
                let gpr = A64_FFI_INT_ARG_GPRS.get(int_idx).copied().ok_or(
                    AotError::UnsupportedGraph("AArch64 C export buf arg overflow"),
                )?;
                int_idx += 1;
                let slot = usize::from(slot_u8);
                let decl = regions
                    .get(slot)
                    .and_then(|r| *r)
                    .ok_or(AotError::UnsupportedGraph(
                        "C export references undeclared region",
                    ))?;
                let buf_idx = buf_specs.len();
                let off =
                    u32::try_from(32usize.saturating_add(buf_idx.saturating_mul(8))).unwrap_or(32);
                asm.str_x_uoff(gpr, SP, off);
                buf_specs.push((slot, decl));
                pinned_mask |= 1u64 << slot;
            }
        }
    }

    // 3. Validate all CallerBuf* descriptors BEFORE any `mmap` syscall.
    let mut fail_null_patches: Vec<usize> = Vec::new();
    let mut fail_bad_ptr_patches: Vec<usize> = Vec::new();
    let mut fail_bounds_patches: Vec<usize> = Vec::new();
    let mut fail_overlap_patches: Vec<usize> = Vec::new();

    for (b_idx, &(_slot, decl)) in buf_specs.iter().enumerate() {
        let desc_off = u32::try_from(32 + b_idx * 8).unwrap_or(32);
        let ptr_off = u32::try_from(80 + b_idx * 8).unwrap_or(80);
        let len_off = u32::try_from(128 + b_idx * 8).unwrap_or(128);
        let elem_bytes = decl.elem.region_elem_bytes();

        asm.ldr_x_uoff(X9, SP, desc_off);
        fail_null_patches.push(asm.cbz_placeholder(X9));

        asm.ldr_x_uoff(X10, X9, 0); // ptr
        asm.ldr_x_uoff(X11, X9, 8); // byte_len
        asm.str_x_uoff(X10, SP, ptr_off);
        asm.str_x_uoff(X11, SP, len_off);

        let skip_ptr_patch = asm.cbz_placeholder(X11);
        fail_bad_ptr_patches.push(asm.cbz_placeholder(X10));
        if elem_bytes == 8 {
            asm.movz(X12, 7, 0);
            asm.tst_x(X10, X12);
            fail_bad_ptr_patches.push(asm.b_cond_placeholder(CC_NE));
        }
        asm.adds_x(X12, X10, X11);
        fail_bad_ptr_patches.push(asm.b_cond_placeholder(CC_HS)); // carry set -> u64 overflow

        let skip_ptr_pos = asm.pos();
        asm.patch_b_cond(skip_ptr_patch, skip_ptr_pos)?;

        if elem_bytes == 8 {
            asm.movz(X12, 7, 0);
            asm.tst_x(X11, X12);
            fail_bounds_patches.push(asm.b_cond_placeholder(CC_NE));
            asm.lsr_imm(X11, X11, 3);
        }
        if decl.min_len > 0 {
            asm.mov_imm64(X12, decl.min_len);
            asm.cmp_x(X11, X12);
            fail_bounds_patches.push(asm.b_cond_placeholder(CC_LO));
        }
        asm.mov_imm64(X12, decl.max_len);
        asm.cmp_x(X11, X12);
        fail_bounds_patches.push(asm.b_cond_placeholder(CC_HI));
    }

    // Pairwise non-overlap across all active buffer params.
    for i in 0..buf_specs.len() {
        for j in (i + 1)..buf_specs.len() {
            let len_i_off = u32::try_from(128 + i * 8).unwrap_or(128);
            let len_j_off = u32::try_from(128 + j * 8).unwrap_or(128);
            let ptr_i_off = u32::try_from(80 + i * 8).unwrap_or(80);
            let ptr_j_off = u32::try_from(80 + j * 8).unwrap_or(80);

            asm.ldr_x_uoff(X12, SP, len_i_off);
            let ok_1 = asm.cbz_placeholder(X12);
            asm.ldr_x_uoff(X13, SP, len_j_off);
            let ok_2 = asm.cbz_placeholder(X13);
            asm.ldr_x_uoff(X9, SP, ptr_i_off);
            asm.ldr_x_uoff(X10, SP, ptr_j_off);
            asm.add_x(X14, X9, X12); // end_i
            asm.add_x(X15, X10, X13); // end_j
            asm.cmp_x(X9, X15);
            let ok_3 = asm.b_cond_placeholder(CC_HS);
            asm.cmp_x(X10, X14);
            let ok_4 = asm.b_cond_placeholder(CC_HS);
            fail_overlap_patches.push(asm.b_placeholder());

            let ok_pos = asm.pos();
            asm.patch_b_cond(ok_1, ok_pos)?;
            asm.patch_b_cond(ok_2, ok_pos)?;
            asm.patch_b_cond(ok_3, ok_pos)?;
            asm.patch_b_cond(ok_4, ok_pos)?;
        }
    }

    // 4. Acquire a cached `(x28, guarded_stack)` context from the lock-free pool, or on miss
    //    map isolated `x28` metadata page(s) (OOM before `x28` is set returns 74 on host stack).
    let bl_acq = asm.bl_placeholder();
    asm.patch_b(bl_acq, pool_acquire_off)?;
    let pool_hit_patch = asm.cbnz_placeholder(X0);

    let x28_len: u64 = if asm.is_macos {
        if needs_vfd_table {
            32768
        } else {
            16384
        }
    } else if needs_vfd_table {
        16384
    } else if needs_path_scratch {
        8192
    } else {
        4096
    };
    let fail_x28_oom_patch = if asm.is_macos {
        asm.movz(X0, 0, 0);
        asm.mov_imm64(X1, x28_len);
        asm.movz(X2, 3, 0);
        asm.movz(X3, DARWIN_MAP_PRIVATE_ANON, 0);
        asm.movn(X4, 0, 0);
        asm.movz(X5, 0, 0);
        asm.darwin_call(DarwinSym::Mmap);
        asm.cmn_imm(X0, 1); // MAP_FAILED == -1
        asm.b_cond_placeholder(CC_EQ)
    } else {
        asm.movz(X0, 0, 0);
        asm.mov_imm64(X1, x28_len);
        asm.movz(X2, 3, 0);
        asm.movz(X3, 0x22, 0);
        asm.movn(X4, 0, 0);
        asm.movz(X5, 0, 0);
        asm.movz(X8, SYS_MMAP as u16, 0);
        asm.svc0();
        asm.cmn_imm(X0, 4095);
        asm.b_cond_placeholder(CC_HS)
    };

    asm.mov_x(X28_META, X0);
    asm.mov_imm64(X9, x28_len);
    asm.str_x_uoff(X9, X28_META, SC_META_BYTES_OFF as u32);
    let miss_done_patch = asm.b_placeholder();

    let pool_hit_pos = asm.pos();
    asm.patch_b_cond(pool_hit_patch, pool_hit_pos)?;
    asm.mov_x(X28_META, X0);
    let have_meta_pos = asm.pos();
    asm.patch_b(miss_done_patch, have_meta_pos)?;

    asm.mov_from_sp(X9);
    asm.str_x_uoff(X9, X28_META, SC_LANDING_SP_OFF as u32);
    asm.addr_uoff(X9, X28_META, SC_SHARED_ZERO_ARGC_OFF as u32);
    asm.str_x_uoff(X9, X28_META, SC_INIT_RSP_OFF as u32);
    let adrp_pos = asm.adrp_add_placeholder(X9);
    landing_adrp_patches.push(adrp_pos);
    asm.str_x_uoff(X9, X28_META, SC_LANDING_IP_OFF as u32);
    asm.mov_imm64(X9, pinned_mask);
    asm.str_x_uoff(X9, X28_META, SC_CALLER_PINNED_MASK_OFF as u32);
    if needs_vfd_table {
        asm.addr_uoff(X9, X28_META, A64_VFD_TABLE_OFF);
        asm.str_x_uoff(X9, X28_META, A64_VFD_BASE_OFF);
    }

    // 5. Map private guarded execution stack + `PROT_NONE` bottom guard page
    //    (skipped completely on pool hit when `[x28 + SC_STACK_BASE_OFF] != 0`).
    asm.ldr_x_uoff(X9, X28_META, SC_STACK_BASE_OFF as u32);
    let have_stack_patch = asm.cbnz_placeholder(X9);
    let guard_bytes: u16 = if asm.is_macos {
        MACOS_VM_PAGE_SIZE as u16
    } else {
        4096
    };
    asm.mov_imm64(X1, stack_total_bytes);
    asm.sys_mmap_anon_x1();
    asm.str_x_uoff(X0, X28_META, SC_STACK_BASE_OFF as u32);
    asm.movz(X1, guard_bytes, 0);
    asm.movz(X2, 0, 0);
    if asm.is_macos {
        asm.darwin_call(DarwinSym::Mprotect);
        asm.cmp_w_imm(X0, 0);
        asm.b_cond_insns(CC_EQ, 4);
        asm.sys_exit_group(AOT_EXIT_REGION_OOM as u32);
    } else {
        asm.movz(X8, SYS_MPROTECT as u16, 0);
        asm.svc0();
        asm.cmn_imm(X0, 4095);
        asm.b_cond_insns(CC_LO, 4);
        asm.sys_exit_group(AOT_EXIT_REGION_OOM as u32);
    }
    let have_stack_pos = asm.pos();
    asm.patch_b_cond(have_stack_patch, have_stack_pos)?;

    // 6. Pre-map unbound `Plain` regions (`min_len > 0`) that are in `exp.func_id`'s verified
    //    `pre_owned` footprint (avoiding unnecessary `mmap`/`munmap` on exports that do not touch
    //    sibling stdlib buffers) and optional channel arena.
    let exp_pre_owned_mask = crate::aot::compute_export_pre_owned_mask(program, exp.func_id);
    for (slot, decl_opt) in regions.iter().enumerate() {
        let Some(decl) = *decl_opt else {
            continue;
        };
        if ((pinned_mask >> slot) & 1) != 0 || ((exp_pre_owned_mask >> slot) & 1) == 0 {
            continue;
        }
        if decl.role == RegionRole::Plain && decl.min_len > 0 {
            let elem_bytes = decl.elem.region_elem_bytes() as u64;
            let cap_bytes = page_align_u64(asm.is_macos, decl.min_len.saturating_mul(elem_bytes));
            asm.mov_imm64(X1, cap_bytes);
            asm.sys_mmap_anon_x1();
            asm.str_x_uoff(X0, X28_META, sc_region_off(slot, 0) as u32);
            asm.mov_imm64(X9, decl.min_len);
            asm.str_x_uoff(X9, X28_META, sc_region_off(slot, 8) as u32);
            asm.mov_imm64(X9, cap_bytes);
            asm.str_x_uoff(X9, X28_META, sc_region_off(slot, 16) as u32);
        }
    }
    if tables.total_chan_bytes > 0 {
        emit_a64_chan_startup(
            asm,
            &tables.chans,
            tables.task_table_offset,
            tables.has_task_table,
            tables.total_chan_bytes,
            a64_macos_chan_sync_offset(tables),
        )?;
    }

    // 7. Install validated CallerBuf* slices into `[x28 + slot * 32]`.
    for (b_idx, &(slot, decl)) in buf_specs.iter().enumerate() {
        let ptr_off = u32::try_from(80 + b_idx * 8).unwrap_or(80);
        let len_off = u32::try_from(128 + b_idx * 8).unwrap_or(128);
        asm.ldr_x_uoff(X9, SP, ptr_off);
        asm.str_x_uoff(X9, X28_META, sc_region_off(slot, 0) as u32);
        asm.ldr_x_uoff(X10, SP, len_off);
        asm.str_x_uoff(X10, X28_META, sc_region_off(slot, 16) as u32);
        if decl.elem.region_elem_bytes() == 8 {
            asm.lsr_imm(X10, X10, 3);
        }
        asm.str_x_uoff(X10, X28_META, sc_region_off(slot, 8) as u32);
    }

    // 8. Load Rul scalar parameters into `x0..=x3` BEFORE switching `sp`!
    for s_idx in 0..scalar_count {
        if let Some(&dst_reg) = A64_FFI_INT_ARG_GPRS.get(s_idx) {
            let off = u32::try_from(s_idx * 8).unwrap_or(0);
            asm.ldr_x_uoff(dst_reg, SP, off);
        }
    }

    // 9. Switch to private guarded stack, initialize `x27` budget, and `bl exp.func_id`.
    asm.ldr_x_uoff(X9, X28_META, SC_STACK_BASE_OFF as u32);
    asm.mov_imm64(X10, stack_total_bytes);
    asm.add_x(X9, X9, X10);
    asm.mov_to_sp(X9);
    asm.mov_x(X29_FP, X9);
    let init_budget = (u64::from(MAX_CALL_DEPTH) << 22) | u64::from(MAX_STACK_UNITS);
    asm.mov_imm64(X27_BUDGET, init_budget);

    let bl_pos = asm.bl_placeholder();
    patches
        .call_patches
        .push((bl_pos, usize::from(exp.func_id)));

    // 10. Normal return: pack return bits into `x1`, `x0 = 0`, branch to `epilogue_off`.
    match exp.ret {
        ExportRetKind::Void => asm.movz(X1, 0, 0),
        ExportRetKind::I64 | ExportRetKind::F64 => asm.mov_x(X1, X0),
    }
    asm.movz(X0, 0, 0);
    let ok_epilogue_b = asm.b_placeholder();
    asm.patch_b(ok_epilogue_b, epilogue_off)?;

    // 11. Cold host-stack early-exit blocks (`-1..-4` and `74` before `x28` is mapped).
    let emit_early_err = |asm: &mut Arm64Asm,
                          cond_patches: &[usize],
                          uncond_patches: &[usize],
                          status: i32|
     -> Result<(), AotError> {
        if cond_patches.is_empty() && uncond_patches.is_empty() {
            return Ok(());
        }
        let target = asm.pos();
        for &p in cond_patches {
            asm.patch_b_cond(p, target)?;
        }
        for &p in uncond_patches {
            asm.patch_b(p, target)?;
        }
        #[expect(
            clippy::cast_sign_loss,
            reason = "32-bit two's-complement status zero-extended into 64-bit x0 clears reserved=0"
        )]
        let status_u32 = status as u32;
        asm.mov_imm64(X0, u64::from(status_u32));
        asm.movz(X1, 0, 0);
        emit_a64_shared_host_epilogue_ret(asm);
        Ok(())
    };
    emit_early_err(asm, &fail_null_patches, &[], RUL_ABI_ERR_NULL_DESC)?;
    emit_early_err(asm, &fail_bad_ptr_patches, &[], RUL_ABI_ERR_BAD_PTR)?;
    emit_early_err(asm, &fail_bounds_patches, &[], RUL_ABI_ERR_BOUNDS)?;
    emit_early_err(asm, &[], &fail_overlap_patches, RUL_ABI_ERR_OVERLAP)?;
    emit_early_err(asm, &[fail_x28_oom_patch], &[], AOT_EXIT_REGION_OOM)?;

    Ok(())
}

/// Appends the 64 KiB-congruent RW `.dynamic` + `.got` segment, patches `.rela.dyn` GOT offsets
/// and `.text` `ADRP+ADD` GOT loads, and writes `Elf64_Ehdr` (`EM_AARCH64 = 183`) + dynamic `Phdr`s.
fn finalize_aarch64_dynamic_elf64(
    elf: &mut Vec<u8>,
    prep: &A64DynamicElfPrep,
    text_len: usize,
    rodata_segment: Option<(u64, u64, u64)>,
    got_patches: &[(usize, u16)],
) -> Result<(), AotError> {
    let prev_vaddr_end = if let Some((_, ro_vaddr, ro_len)) = rodata_segment {
        ro_vaddr.saturating_add(ro_len)
    } else {
        prep.text_vaddr.saturating_add(text_len as u64)
    };
    let rw_file_offset = usize::try_from(align_up_4096(elf.len() as u64))
        .map_err(|_e| AotError::UnsupportedGraph("AArch64 dynamic RW segment offset overflow"))?;
    elf.resize(rw_file_offset, 0);
    let rw_vaddr = a64_next_seg_vaddr(prev_vaddr_end, rw_file_offset as u64);

    // 1. `.dynamic` table
    let dyn_start = elf.len();
    for &lib_off in &prep.lib_str_offs {
        push_a64_elf64_dyn(elf, 1, lib_off); // DT_NEEDED
    }
    push_a64_elf64_dyn(elf, 4, ELF_BASE_VADDR.saturating_add(prep.hash_off as u64)); // DT_HASH
    push_a64_elf64_dyn(
        elf,
        5,
        ELF_BASE_VADDR.saturating_add(prep.dynstr_off as u64),
    ); // DT_STRTAB
    push_a64_elf64_dyn(
        elf,
        6,
        ELF_BASE_VADDR.saturating_add(prep.dynsym_off as u64),
    ); // DT_SYMTAB
    push_a64_elf64_dyn(elf, 10, prep.dynstr_sz as u64); // DT_STRSZ
    push_a64_elf64_dyn(elf, 11, 24); // DT_SYMENT
    if prep.rela_count > 0 {
        push_a64_elf64_dyn(elf, 7, ELF_BASE_VADDR.saturating_add(prep.rela_off as u64)); // DT_RELA
        push_a64_elf64_dyn(elf, 8, (prep.rela_count.saturating_mul(24)) as u64); // DT_RELASZ
        push_a64_elf64_dyn(elf, 9, 24); // DT_RELAENT
    }
    push_a64_elf64_dyn(elf, 0, 0); // DT_NULL
    let dyn_bytes = elf.len().saturating_sub(dyn_start);

    // 2. `.got` (`M * 8` zeroed bytes; populated by `ld-linux-aarch64.so.1` via `R_AARCH64_GLOB_DAT`)
    let got_file_offset = elf.len();
    let got_vaddr =
        rw_vaddr.saturating_add((got_file_offset.saturating_sub(rw_file_offset)) as u64);
    elf.resize(
        got_file_offset.saturating_add(prep.rela_count.saturating_mul(8)),
        0,
    );
    let rw_total_bytes = elf.len().saturating_sub(rw_file_offset);

    // 3. Patch `.rela.dyn` `r_offset` entries with each `.got` slot's virtual address.
    for k in 0..prep.rela_count {
        let entry_off = prep.rela_off.saturating_add(k.saturating_mul(24));
        let slot_vaddr = got_vaddr.saturating_add((k.saturating_mul(8)) as u64);
        let dst = elf
            .get_mut(entry_off..entry_off.saturating_add(8))
            .ok_or(AotError::UnsupportedGraph(".rela.dyn patch out of bounds"))?;
        dst.copy_from_slice(&slot_vaddr.to_le_bytes());
    }

    // 4. Patch all `ADRP+ADD` GOT address loads in `.text` against true virtual addresses.
    for &(adrp_code_off, ffi_id) in got_patches {
        let idx = usize::from(ffi_id);
        if idx >= prep.rela_count {
            return Err(AotError::UnsupportedGraph("GOT patch ffi_id out of range"));
        }
        let adrp_file_pos = prep.text_file_offset.saturating_add(adrp_code_off);
        let pc_vaddr = prep.text_vaddr.saturating_add(adrp_code_off as u64);
        let slot_vaddr = got_vaddr.saturating_add((idx.saturating_mul(8)) as u64);
        patch_adrp_add_vaddr(elf, adrp_file_pos, pc_vaddr, slot_vaddr)?;
    }

    // 5. Write `Elf64_Ehdr` + dynamic `Elf64_Phdr`s into `elf[..hdr_len]`.
    let hdr_len =
        ELF_EHDR_SIZE.saturating_add(usize::from(prep.phnum).saturating_mul(ELF_PHDR_SIZE));
    let mut hdr = Vec::with_capacity(hdr_len);
    hdr.extend_from_slice(&[0x7F, b'E', b'L', b'F', 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    hdr.extend_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    hdr.extend_from_slice(&183u16.to_le_bytes()); // EM_AARCH64 (183)
    hdr.extend_from_slice(&1u32.to_le_bytes()); // EV_CURRENT
    hdr.extend_from_slice(&prep.text_vaddr.to_le_bytes()); // e_entry
    hdr.extend_from_slice(&(ELF_EHDR_SIZE as u64).to_le_bytes()); // e_phoff = 64
    hdr.extend_from_slice(&0u64.to_le_bytes()); // e_shoff = 0
    hdr.extend_from_slice(&0u32.to_le_bytes()); // e_flags = 0
    hdr.extend_from_slice(&(ELF_EHDR_SIZE as u16).to_le_bytes());
    hdr.extend_from_slice(&(ELF_PHDR_SIZE as u16).to_le_bytes());
    hdr.extend_from_slice(&prep.phnum.to_le_bytes());
    hdr.extend_from_slice(&0u16.to_le_bytes());
    hdr.extend_from_slice(&0u16.to_le_bytes());
    hdr.extend_from_slice(&0u16.to_le_bytes());

    let phdr_table_bytes = (usize::from(prep.phnum).saturating_mul(ELF_PHDR_SIZE)) as u64;
    // Phdr 0: PT_PHDR (6)
    push_a64_elf64_phdr(
        &mut hdr,
        A64ElfPhdrSpec {
            p_type: 6,
            p_flags: 4,
            p_offset: ELF_EHDR_SIZE as u64,
            p_vaddr: ELF_BASE_VADDR.saturating_add(ELF_EHDR_SIZE as u64),
            p_filesz: phdr_table_bytes,
            p_memsz: phdr_table_bytes,
            p_align: 8,
        },
    );
    // Phdr 1: PT_INTERP (3)
    push_a64_elf64_phdr(
        &mut hdr,
        A64ElfPhdrSpec {
            p_type: 3,
            p_flags: 4,
            p_offset: prep.interp_off as u64,
            p_vaddr: ELF_BASE_VADDR.saturating_add(prep.interp_off as u64),
            p_filesz: A64_ELF_INTERP_PATH.len() as u64,
            p_memsz: A64_ELF_INTERP_PATH.len() as u64,
            p_align: 1,
        },
    );
    // Phdr 2: PT_LOAD R (headers + .interp + .hash + .dynsym + .dynstr + .rela.dyn)
    push_a64_elf64_phdr(
        &mut hdr,
        A64ElfPhdrSpec {
            p_type: 1,
            p_flags: 4,
            p_offset: 0,
            p_vaddr: ELF_BASE_VADDR,
            p_filesz: prep.prefix_filesz as u64,
            p_memsz: prep.prefix_filesz as u64,
            p_align: A64_ELF_PAGE_ALIGN,
        },
    );
    // Phdr 3: PT_LOAD RX (pure 4-byte ARM64 `.text`)
    push_a64_elf64_phdr(
        &mut hdr,
        A64ElfPhdrSpec {
            p_type: 1,
            p_flags: 5,
            p_offset: prep.text_file_offset as u64,
            p_vaddr: prep.text_vaddr,
            p_filesz: text_len as u64,
            p_memsz: text_len as u64,
            p_align: A64_ELF_PAGE_ALIGN,
        },
    );
    // Optional Phdr 4: PT_LOAD R (rodata: const_data + CallTable + BrTable + math constants)
    if let Some((ro_off, ro_vaddr, ro_len)) = rodata_segment {
        push_a64_elf64_phdr(
            &mut hdr,
            A64ElfPhdrSpec {
                p_type: 1,
                p_flags: 4,
                p_offset: ro_off,
                p_vaddr: ro_vaddr,
                p_filesz: ro_len,
                p_memsz: ro_len,
                p_align: A64_ELF_PAGE_ALIGN,
            },
        );
    }
    // PT_LOAD RW (.dynamic + .got)
    push_a64_elf64_phdr(
        &mut hdr,
        A64ElfPhdrSpec {
            p_type: 1,
            p_flags: 6,
            p_offset: rw_file_offset as u64,
            p_vaddr: rw_vaddr,
            p_filesz: rw_total_bytes as u64,
            p_memsz: rw_total_bytes as u64,
            p_align: A64_ELF_PAGE_ALIGN,
        },
    );
    // PT_DYNAMIC (2)
    push_a64_elf64_phdr(
        &mut hdr,
        A64ElfPhdrSpec {
            p_type: 2,
            p_flags: 6,
            p_offset: rw_file_offset as u64,
            p_vaddr: rw_vaddr,
            p_filesz: dyn_bytes as u64,
            p_memsz: dyn_bytes as u64,
            p_align: 8,
        },
    );
    // PT_GNU_STACK (0x6474_E551), non-executable RW stack
    push_a64_elf64_phdr(
        &mut hdr,
        A64ElfPhdrSpec {
            p_type: 0x6474_E551,
            p_flags: 6,
            p_offset: 0,
            p_vaddr: 0,
            p_filesz: 0,
            p_memsz: 0,
            p_align: 16,
        },
    );

    let dst = elf
        .get_mut(..hdr_len)
        .ok_or(AotError::UnsupportedGraph("AArch64 dynamic header OOB"))?;
    dst.copy_from_slice(&hdr);
    Ok(())
}

/// Emits bounds- and NUL-checked `FfiBuf` lowering into `X0` (raw C pointer or `0` for the
/// explicit `off == -1 && len == 0` `NULL` sentinel on `PtrRo`/`PtrMut`).
/// Only clobbers caller-saved registers (`X0, X9..=X16`).
fn emit_a64_ffi_buf(
    asm: &mut Arm64Asm,
    slot: usize,
    elem: ElemType,
    mode: FfiBufMode,
    off_home: ScHome,
    len_home: ScHome,
    spill_base: u32,
) -> Result<(), AotError> {
    a64_load_home_gpr(asm, X16, off_home, spill_base);
    asm.str_x_uoff(X16, X28_META, A64_SYS_ARG0_OFF);
    a64_load_home_gpr(asm, X10, len_home, spill_base);
    asm.ldr_x_uoff(X9, X28_META, A64_SYS_ARG0_OFF); // X9 = off, X10 = len

    let mut trap_patches: Vec<(usize, bool)> = Vec::new();
    let mut done_patches: Vec<(usize, bool)> = Vec::new();

    if mode != FfiBufMode::PtrNul {
        // Explicit C NULL sentinel: `off == -1 && len == 0` -> `X0 = 0`.
        asm.cmn_imm(X9, 1);
        let not_null_p = asm.b_cond_placeholder(CC_NE);
        trap_patches.push((asm.cbnz_placeholder(X10), true));
        asm.movz(X0, 0, 0);
        done_patches.push((asm.b_placeholder(), false));
        let not_null_pos = asm.pos();
        asm.patch_b_cond(not_null_p, not_null_pos)?;
    }

    // Require `off >= 0` and `len >= 0`.
    asm.cmp_imm(X9, 0);
    trap_patches.push((asm.b_cond_placeholder(CC_LT), true));
    asm.cmp_imm(X10, 0);
    trap_patches.push((asm.b_cond_placeholder(CC_LT), true));

    // Load `X11 = region.base`, `X12 = region.len`.
    asm.ldr_x_uoff(X11, X28_META, sc_region_off(slot, 0) as u32);
    asm.ldr_x_uoff(X12, X28_META, sc_region_off(slot, 8) as u32);

    // Check `off + len` does not overflow u64 and `off + len <= region.len`.
    asm.adds_x(X13, X9, X10);
    trap_patches.push((asm.b_cond_placeholder(CC_HS), true)); // carry set -> overflow
    asm.cmp_x(X13, X12);
    trap_patches.push((asm.b_cond_placeholder(CC_HI), true));

    if mode == FfiBufMode::PtrNul {
        // PtrNul requires `len >= 1`, trailing NUL at `off + len - 1`, and no interior NUL.
        trap_patches.push((asm.cbz_placeholder(X10), true));
        asm.add_x(X12, X11, X9); // X12 = base + off
        asm.sub_imm(X13, X10, 1); // X13 = len - 1
        asm.ldrb_reg(X14, X12, X13);
        trap_patches.push((asm.cbnz_w_placeholder(X14), true));

        asm.movz(X15, 0, 0);
        let loop_pos = asm.pos();
        asm.cmp_x(X15, X13);
        let ok_p = asm.b_cond_placeholder(CC_HS);
        asm.ldrb_reg(X14, X12, X15);
        trap_patches.push((asm.cbz_w_placeholder(X14), true));
        asm.add_imm(X15, X15, 1);
        asm.b_to(loop_pos)?;

        let ok_pos = asm.pos();
        asm.patch_b_cond(ok_p, ok_pos)?;
        asm.mov_x(X0, X12);
        done_patches.push((asm.b_placeholder(), false));
    } else {
        let has_base_p = asm.cbnz_placeholder(X11);
        asm.addr_uoff(X0, X28_META, SC_SCRATCH_IO_OFF as u32);
        done_patches.push((asm.b_placeholder(), false));

        let has_base_pos = asm.pos();
        asm.patch_b_cond(has_base_p, has_base_pos)?;
        if elem.region_elem_bytes() == 8 {
            asm.add_x_lsl(X0, X11, X9, 3);
        } else {
            asm.add_x(X0, X11, X9);
        }
        done_patches.push((asm.b_placeholder(), false));
    }

    let trap_pos = asm.pos();
    a64_patch_branch_list(asm, &trap_patches, trap_pos)?;
    asm.sys_exit_group(AOT_EXIT_GATHER_OOB as u32);

    let done_pos = asm.pos();
    a64_patch_branch_list(asm, &done_patches, done_pos)
}

/// Emits an AAPCS64 Linux C ABI indirect `.got` call (`adrp+add+ldr x16; blr x16`) for `FfiCall`.
/// Integer/pointer args marshal into `x0..=x5`, `F64` args into `d0..=d5` independently.
/// Callee-saved registers `x19..=x28`, `x29` are preserved automatically by AAPCS64, and `sp`
/// is guaranteed 16-byte aligned by `sc_emit_unit_aarch64`.
fn emit_a64_ffi_call(
    asm: &mut Arm64Asm,
    ffi_id: u16,
    imp: &FfiImport,
    arg_homes: &[Option<ScHome>; 6],
    spill_base: u32,
    patches: &mut A64PatchLists,
) -> Result<(), AotError> {
    let arity = usize::from(imp.arity);
    for i in 0..arity {
        let h = arg_homes
            .get(i)
            .copied()
            .flatten()
            .ok_or(AotError::UnsupportedGraph("FfiCall missing argument home"))?;
        let slot_off = A64_FFI_ARG_SLOTS
            .get(i)
            .copied()
            .ok_or(AotError::UnsupportedGraph("FfiCall argument slot OOB"))?;
        a64_load_home_gpr(asm, X16, h, spill_base);
        asm.str_x_uoff(X16, X28_META, slot_off);
    }

    let mut int_idx = 0usize;
    let mut fp_idx = 0u8;
    for i in 0..arity {
        let param = imp
            .params
            .get(i)
            .copied()
            .ok_or(AotError::UnsupportedGraph("FfiCall param index OOB"))?;
        let slot_off = A64_FFI_ARG_SLOTS
            .get(i)
            .copied()
            .ok_or(AotError::UnsupportedGraph("FfiCall argument slot OOB"))?;
        if param == FfiParamKind::F64 {
            asm.ldr_d_uoff(fp_idx, X28_META, slot_off);
            fp_idx = fp_idx.saturating_add(1);
        } else {
            let dst_reg = A64_FFI_INT_ARG_GPRS
                .get(int_idx)
                .copied()
                .ok_or(AotError::UnsupportedGraph("FfiCall integer arg overflow"))?;
            asm.ldr_x_uoff(dst_reg, X28_META, slot_off);
            int_idx = int_idx.saturating_add(1);
        }
    }

    let adrp_pos = asm.adrp_add_placeholder(X16);
    patches.got_patches.push((adrp_pos, ffi_id));
    asm.ldr_x_uoff(X16, X16, 0);
    asm.blr(X16);
    Ok(())
}

/// Compiles a standalone dynamically linked Linux `AArch64` `ELF64` FFI bridge worker executable
/// for `Tier 0` from `ffi_meta`, matching the exact framed `stdin`/`stdout` binary protocol of
/// `Tier0FfiBridge` in `src/engine.rs`.
///
/// The `M x i32` dispatch table is placed in a separate non-executable `PF_R` `rodata` segment so
/// `PT_LOAD(RX)` contains strictly valid 4-byte ARM64 instructions with zero `<unknown>` words.
///
/// # Errors
/// Returns [`AotError`] if `ffi_meta` exceeds ELF64 encoding limits.
#[expect(
    clippy::too_many_lines,
    reason = "self-contained AArch64 ELF64 FFI bridge worker with framed pipe I/O and GOT dispatch"
)]
pub(crate) fn compile_aarch64_ffi_bridge_worker_elf64(
    ffi_meta: &FfiMetadata,
    target: AotTarget,
) -> Result<Vec<u8>, AotError> {
    let is_macos = target.is_macho();
    let import_count = ffi_meta.imports.len();
    let has_rodata = import_count > 0;
    let (prep_opt, pt_create_id_opt, pt_detach_id_opt) = if is_macos {
        (None, None, None)
    } else {
        let (effective_ffi_meta, pt_create_id, pt_detach_id) =
            build_pthread_augmented_ffi_meta(ffi_meta, true)?;
        let prep = prepare_aarch64_dynamic_elf64_prefix(&effective_ffi_meta, has_rodata)?;
        (Some(prep), Some(pt_create_id), Some(pt_detach_id))
    };

    let state_page_bytes: u16 = if is_macos {
        MACOS_VM_PAGE_SIZE as u16
    } else {
        4096
    };
    let mut asm = Arm64Asm::with_capacity(1536 + import_count.saturating_mul(96));
    asm.is_macos = is_macos;
    let mut read_exact_calls: Vec<usize> = Vec::new();
    let mut write_all_calls: Vec<usize> = Vec::new();
    let mut err_exit_patches: Vec<(usize, bool)> = Vec::new();
    let mut conn_cleanup_patches: Vec<(usize, bool)> = Vec::new();
    let mut got_patches: Vec<(usize, u16)> = Vec::new();

    // _start / _main: capture `[argc, argv[0], argv[1], ...]` in `X19`, align `sp` to 16 bytes,
    // map server state page into `X28_META`, bind/listen on AF_UNIX `argv[1]`,
    // signal `'R'` on stdout, and spawn one detached `pthread` per accepted client connection.
    if is_macos {
        asm.emit_darwin_lc_main_init_sp(X19)?;
    } else {
        asm.mov_from_sp(X19);
        asm.and_neg16(X16, X19);
        asm.mov_to_sp(X16);
    }
    asm.movz(X1, state_page_bytes, 0);
    asm.sys_mmap_anon_x1();
    asm.mov_x(X28_META, X0);

    // Require argc >= 2 (`argv[1]` = AF_UNIX socket path).
    asm.ldr_x_uoff(X9, X19, 0);
    asm.cmp_imm(X9, 2);
    err_exit_patches.push((asm.b_cond_placeholder(CC_LO), true));

    // Populate `struct sockaddr_un` at `[X28_META + 0..]`.
    asm.ldr_x_uoff(X20, X19, 16); // argv[1]
    asm.add_imm(X21, X28_META, 2); // dst = sun_path
    asm.movz(X22, 0, 0); // len = 0
    let max_sun_path: u16 = if is_macos { 103 } else { 107 };
    let copy_path_loop = asm.pos();
    asm.ldrb_reg(X9, X20, X22);
    asm.strb_reg(X9, X21, X22);
    let copy_done_p = asm.cbz_w_placeholder(X9);
    asm.add_imm(X22, X22, 1);
    asm.cmp_imm(X22, max_sun_path);
    err_exit_patches.push((asm.b_cond_placeholder(CC_HS), true));
    asm.b_to(copy_path_loop)?;

    let copy_done_pos = asm.pos();
    asm.patch_b_cond(copy_done_p, copy_done_pos)?;
    err_exit_patches.push((asm.cbz_placeholder(X22), true));
    asm.add_imm(X22, X22, 3); // addrlen = 2 + len + 1
    if is_macos {
        // Darwin `sockaddr_un`: byte[0] = sun_len, byte[1] = AF_UNIX (1).
        asm.strb_uoff(X22, X28_META, 0);
        asm.movz(X9, 1, 0);
        asm.strb_uoff(X9, X28_META, 1);
    } else {
        asm.movz(X9, 1, 0);
        asm.strh_uoff(X9, X28_META, 0);
    }

    // socket(AF_UNIX=1, SOCK_STREAM=1, 0) -> X23 = listen_fd.
    asm.movz(X0, 1, 0);
    asm.movz(X1, 1, 0);
    asm.movz(X2, 0, 0);
    if is_macos {
        asm.darwin_call(DarwinSym::Socket);
        asm.sxtw(X0, X0);
    } else {
        asm.movz(X8, SYS_SOCKET as u16, 0);
        asm.svc0();
    }
    asm.cmp_imm(X0, 0);
    err_exit_patches.push((asm.b_cond_placeholder(CC_LT), true));
    asm.mov_x(X23, X0);

    // bind(X23, X28_META, X22).
    asm.mov_x(X0, X23);
    asm.mov_x(X1, X28_META);
    asm.mov_x(X2, X22);
    if is_macos {
        asm.darwin_call(DarwinSym::Bind);
        asm.sxtw(X0, X0);
    } else {
        asm.movz(X8, SYS_BIND as u16, 0);
        asm.svc0();
    }
    asm.cmp_imm(X0, 0);
    err_exit_patches.push((asm.b_cond_placeholder(CC_LT), true));

    // listen(X23, 128).
    asm.mov_x(X0, X23);
    asm.movz(X1, 128, 0);
    if is_macos {
        asm.darwin_call(DarwinSym::Listen);
        asm.sxtw(X0, X0);
    } else {
        asm.movz(X8, SYS_LISTEN as u16, 0);
        asm.svc0();
    }
    asm.cmp_imm(X0, 0);
    err_exit_patches.push((asm.b_cond_placeholder(CC_LT), true));

    // Signal readiness to parent Rust host by writing `'R'` (`0x52`) to stdout (fd 1).
    asm.movz(X9, u16::from(b'R'), 0);
    asm.strb_uoff(X9, X28_META, 144);
    let ready_loop = asm.pos();
    asm.movz(X0, 1, 0);
    asm.add_imm(X1, X28_META, 144);
    asm.movz(X2, 1, 0);
    if is_macos {
        asm.darwin_call(DarwinSym::Write);
        asm.cmp_imm(X0, 0);
        let rdy_ge0 = asm.b_cond_placeholder(CC_GE);
        asm.darwin_call_errno_neg();
        asm.cmn_imm(X0, 4);
        asm.b_cond_to(CC_EQ, ready_loop)?;
        let rdy_ge0_pos = asm.pos();
        asm.patch_b_cond(rdy_ge0, rdy_ge0_pos)?;
    } else {
        asm.movz(X8, SYS_WRITE as u16, 0);
        asm.svc0();
        asm.cmn_imm(X0, 4);
        asm.b_cond_to(CC_EQ, ready_loop)?;
    }
    asm.cmp_imm(X0, 1);
    err_exit_patches.push((asm.b_cond_placeholder(CC_NE), true));

    // Accept loop: spawn one persistent detached pthread per connected Tier 0 thread.
    let accept_loop = asm.pos();
    asm.mov_x(X0, X23);
    asm.movz(X1, 0, 0);
    asm.movz(X2, 0, 0);
    if is_macos {
        asm.darwin_call(DarwinSym::Accept);
        asm.sxtw(X0, X0);
        asm.cmp_imm(X0, 0);
        let acc_ge0 = asm.b_cond_placeholder(CC_GE);
        asm.darwin_call_errno_neg();
        asm.cmn_imm(X0, 4); // -EINTR
        asm.b_cond_to(CC_EQ, accept_loop)?;
        err_exit_patches.push((asm.b_placeholder(), false));
        let acc_ge0_pos = asm.pos();
        asm.patch_b_cond(acc_ge0, acc_ge0_pos)?;
        asm.mov_x(X24, X0); // conn_fd

        // Apply SO_NOSIGPIPE = 1 on accepted Unix socket so writes never raise SIGPIPE.
        asm.movz(X9, 1, 0);
        asm.add_imm(X3, X28_META, 160);
        asm.str_w_uoff(X9, X3, 0);
        asm.mov_x(X0, X24);
        asm.movz(X1, DARWIN_SOL_SOCKET, 0);
        asm.movz(X2, DARWIN_SO_NOSIGPIPE, 0);
        asm.movz(X4, 4, 0);
        asm.darwin_call(DarwinSym::Setsockopt);
    } else {
        asm.movz(X3, 0, 0);
        asm.movz(X8, SYS_ACCEPT4 as u16, 0);
        asm.svc0();
        asm.cmn_imm(X0, 4); // -EINTR
        asm.b_cond_to(CC_EQ, accept_loop)?;
        asm.cmp_imm(X0, 0);
        err_exit_patches.push((asm.b_cond_placeholder(CC_LT), true));
        asm.mov_x(X24, X0); // conn_fd
    }

    // pthread_create(&[X28_META + 136], NULL, conn_thread_fn, (void*)conn_fd).
    asm.add_imm(X0, X28_META, 136);
    asm.movz(X1, 0, 0);
    let conn_fn_adrp_pos = asm.adrp_add_placeholder(X2);
    asm.mov_x(X3, X24);
    if let Some(pt_create_id) = pt_create_id_opt {
        let adrp_pt_c = asm.adrp_add_placeholder(X16);
        got_patches.push((adrp_pt_c, pt_create_id));
        asm.ldr_x_uoff(X16, X16, 0);
        asm.blr(X16);
    } else {
        asm.darwin_call(DarwinSym::PthreadCreate);
    }
    let pt_spawn_fail_p = asm.cbnz_w_placeholder(X0);

    // pthread_detach([X28_META + 136]).
    asm.ldr_x_uoff(X0, X28_META, 136);
    if let Some(pt_detach_id) = pt_detach_id_opt {
        let adrp_pt_d = asm.adrp_add_placeholder(X16);
        got_patches.push((adrp_pt_d, pt_detach_id));
        asm.ldr_x_uoff(X16, X16, 0);
        asm.blr(X16);
    } else {
        asm.darwin_call(DarwinSym::PthreadDetach);
    }
    asm.b_to(accept_loop)?;

    let pt_spawn_fail_pos = asm.pos();
    asm.patch_b_cond(pt_spawn_fail_p, pt_spawn_fail_pos)?;
    asm.mov_x(X0, X24);
    if is_macos {
        asm.darwin_call(DarwinSym::Close);
    } else {
        asm.movz(X8, SYS_CLOSE as u16, 0);
        asm.svc0();
    }
    asm.b_to(accept_loop)?;

    // Per-connection worker thread: `void *conn_thread_fn(void *conn_fd_arg)`.
    while (asm.pos() & 15) != 0 {
        asm.nop();
    }
    let conn_fn_pos = asm.pos();
    asm.stp_pre(X19, X20, SP, -16);
    asm.stp_pre(X21, X22, SP, -16);
    asm.stp_pre(X23, X24, SP, -16);
    asm.stp_pre(X25, X26, SP, -16);
    asm.stp_pre(X27_BUDGET, X28_META, SP, -16);
    asm.stp_pre(X29_FP, X30_LR, SP, -16);
    asm.mov_x(X19, X0); // conn_fd
    asm.movz(X1, state_page_bytes, 0);
    asm.sys_mmap_anon_x1();
    asm.mov_x(X28_META, X0);
    asm.str_x_uoff(X19, X28_META, 224); // [X28_META + 224] = conn_fd

    // main_loop:
    let main_loop_pos = asm.pos();
    // 1. Read 64-byte request header into [X28_META + 0..64].
    asm.mov_x(X0, X28_META);
    asm.movz(X1, 64, 0);
    read_exact_calls.push(asm.bl_placeholder());
    asm.cmp_imm(X0, 1);
    conn_cleanup_patches.push((asm.b_cond_placeholder(CC_NE), true));

    // 2. Decode X19 = u16 [X28_META + 0] (ffi_id).
    asm.ldrh_uoff(X19, X28_META, 0);
    asm.movz(X9, 0xFFFF, 0);
    asm.cmp_x(X19, X9);
    let not_shutdown_p = asm.b_cond_placeholder(CC_NE);
    asm.sys_exit_group(0);
    let not_shutdown_pos = asm.pos();
    asm.patch_b_cond(not_shutdown_p, not_shutdown_pos)?;

    asm.mov_imm64(X9, import_count as u64);
    asm.cmp_x(X19, X9);
    err_exit_patches.push((asm.b_cond_placeholder(CC_HS), true));

    // 3. Prepare 6 arguments (`X20 = 0..6`).
    asm.movz(X20, 0, 0);
    let arg_loop_pos = asm.pos();
    asm.cmp_imm(X20, 6);
    let arg_loop_done_p = asm.b_cond_placeholder(CC_HS);

    asm.add_imm(X10, X28_META, 2);
    asm.ldrb_reg(X9, X10, X20);
    asm.add_imm(X10, X28_META, 8);
    asm.ldr_x_reg_lsl3(X21, X10, X20);

    // Case 0: scalar or NULL
    let not_kind0_p = asm.cbnz_w_placeholder(X9);
    asm.add_imm(X10, X28_META, 64);
    asm.str_x_reg_lsl3(X21, X10, X20);
    let next_arg_p0 = asm.b_placeholder();

    // Case 1: non-NULL empty slice
    let not_kind0_pos = asm.pos();
    asm.patch_b_cond(not_kind0_p, not_kind0_pos)?;
    asm.cmp_w_imm(X9, 1);
    let kind_buf_p = asm.b_cond_placeholder(CC_NE);
    asm.add_imm(X11, X28_META, 216);
    asm.add_imm(X10, X28_META, 64);
    asm.str_x_reg_lsl3(X11, X10, X20);
    let next_arg_p1 = asm.b_placeholder();

    // Case 2 or 3: buffer payload of `X21` bytes
    let kind_buf_pos = asm.pos();
    asm.patch_b_cond(kind_buf_p, kind_buf_pos)?;
    asm.add_imm(X22, X28_META, 112);
    asm.add_x_lsl(X22, X22, X20, 4);
    asm.ldr_x_uoff(X23, X22, 0);
    asm.ldr_x_uoff(X1, X22, 8);
    asm.cmp_x(X21, X1);
    let reuse_buf_p = asm.b_cond_placeholder(CC_LS);

    let skip_unmap_p = asm.cbz_placeholder(X1);
    asm.mov_x(X0, X23);
    asm.sys_munmap_x0_x1();
    asm.str_x_uoff(XZR, X22, 0);
    asm.str_x_uoff(XZR, X22, 8);
    let skip_unmap_pos = asm.pos();
    asm.patch_b_cond(skip_unmap_p, skip_unmap_pos)?;

    let page_mask_m1: u16 = if is_macos {
        (MACOS_VM_PAGE_SIZE - 1) as u16
    } else {
        4095
    };
    asm.movz(X9, page_mask_m1, 0);
    asm.adds_x(X1, X21, X9);
    conn_cleanup_patches.push((asm.b_cond_placeholder(CC_HS), true));
    if is_macos {
        asm.and_neg16384(X1, X1);
    } else {
        asm.and_neg4096(X1, X1);
    }
    conn_cleanup_patches.push((asm.cbz_placeholder(X1), true));
    asm.str_x_uoff(X1, X22, 8);
    asm.sys_mmap_anon_x1();
    asm.mov_x(X23, X0);
    asm.str_x_uoff(X23, X22, 0);

    let reuse_buf_pos = asm.pos();
    asm.patch_b_cond(reuse_buf_p, reuse_buf_pos)?;
    asm.add_imm(X10, X28_META, 64);
    asm.str_x_reg_lsl3(X23, X10, X20);
    asm.mov_x(X0, X23);
    asm.mov_x(X1, X21);
    read_exact_calls.push(asm.bl_placeholder());
    asm.cmp_imm(X0, 1);
    conn_cleanup_patches.push((asm.b_cond_placeholder(CC_NE), true));

    let next_arg_pos = asm.pos();
    asm.patch_b(next_arg_p0, next_arg_pos)?;
    asm.patch_b(next_arg_p1, next_arg_pos)?;
    asm.add_imm(X20, X20, 1);
    asm.b_to(arg_loop_pos)?;

    let arg_loop_done_pos = asm.pos();
    asm.patch_b_cond(arg_loop_done_p, arg_loop_done_pos)?;

    // 4. Dispatch C call via `PF_R` rodata `i32` displacement table (`X19 = ffi_id`).
    let table_adrp_pos = if has_rodata {
        let p = asm.adrp_add_placeholder(X15);
        asm.ldrsw_reg_lsl2(X16, X15, X19);
        asm.add_x(X15, X15, X16);
        asm.blr(X15);
        Some(p)
    } else {
        asm.movz(X0, 0, 0);
        None
    };

    // 5. Write 8-byte response return value at [X28_META + 208].
    asm.str_x_uoff(X0, X28_META, 208);
    asm.add_imm(X0, X28_META, 208);
    asm.movz(X1, 8, 0);
    write_all_calls.push(asm.bl_placeholder());
    conn_cleanup_patches.push((asm.cbz_placeholder(X0), true));

    // 6. Write back updated bytes for every arg with `arg_kinds[X20] == 3` (non-empty PtrMut).
    asm.movz(X20, 0, 0);
    let wb_loop_pos = asm.pos();
    asm.cmp_imm(X20, 6);
    let wb_done_p = asm.b_cond_placeholder(CC_HS);
    asm.add_imm(X10, X28_META, 2);
    asm.ldrb_reg(X9, X10, X20);
    asm.cmp_w_imm(X9, 3);
    let wb_next_p = asm.b_cond_placeholder(CC_NE);
    asm.add_imm(X10, X28_META, 64);
    asm.ldr_x_reg_lsl3(X0, X10, X20);
    asm.add_imm(X10, X28_META, 8);
    asm.ldr_x_reg_lsl3(X1, X10, X20);
    write_all_calls.push(asm.bl_placeholder());
    conn_cleanup_patches.push((asm.cbz_placeholder(X0), true));
    let wb_next_pos = asm.pos();
    asm.patch_b_cond(wb_next_p, wb_next_pos)?;
    asm.add_imm(X20, X20, 1);
    asm.b_to(wb_loop_pos)?;

    let wb_done_pos = asm.pos();
    asm.patch_b_cond(wb_done_p, wb_done_pos)?;
    asm.b_to(main_loop_pos)?;

    // Per-connection clean exit: unmap cached arg buffers, close conn_fd, unmap state page, return NULL.
    let conn_cleanup_pos = asm.pos();
    a64_patch_branch_list(&mut asm, &conn_cleanup_patches, conn_cleanup_pos)?;
    asm.movz(X20, 0, 0);
    let cl_loop = asm.pos();
    asm.cmp_imm(X20, 6);
    let cl_done = asm.b_cond_placeholder(CC_HS);
    asm.add_imm(X22, X28_META, 112);
    asm.add_x_lsl(X22, X22, X20, 4);
    asm.ldr_x_uoff(X1, X22, 8);
    let cl_skip = asm.cbz_placeholder(X1);
    asm.ldr_x_uoff(X0, X22, 0);
    asm.sys_munmap_x0_x1();
    let cl_skip_pos = asm.pos();
    asm.patch_b_cond(cl_skip, cl_skip_pos)?;
    asm.add_imm(X20, X20, 1);
    asm.b_to(cl_loop)?;

    let cl_done_pos = asm.pos();
    asm.patch_b_cond(cl_done, cl_done_pos)?;
    asm.ldr_x_uoff(X0, X28_META, 224);
    if is_macos {
        asm.darwin_call(DarwinSym::Close);
    } else {
        asm.movz(X8, SYS_CLOSE as u16, 0);
        asm.svc0();
    }
    asm.mov_x(X0, X28_META);
    asm.movz(X1, state_page_bytes, 0);
    asm.sys_munmap_x0_x1();
    asm.ldp_post(X29_FP, X30_LR, SP, 16);
    asm.ldp_post(X27_BUDGET, X28_META, SP, 16);
    asm.ldp_post(X25, X26, SP, 16);
    asm.ldp_post(X23, X24, SP, 16);
    asm.ldp_post(X21, X22, SP, 16);
    asm.ldp_post(X19, X20, SP, 16);
    asm.movz(X0, 0, 0);
    asm.ret();

    // Shared fatal error exit (79).
    let err_exit_pos = asm.pos();
    a64_patch_branch_list(&mut asm, &err_exit_patches, err_exit_pos)?;
    asm.sys_exit_group(79);

    // Helper: read_exact(x0=buf, x1=len) -> x0 (0 = clean EOF at byte 0, 1 = full read, -1 = error).
    while (asm.pos() & 15) != 0 {
        asm.nop();
    }
    let read_exact_pos = asm.pos();
    if is_macos {
        asm.stp_pre(X19, X20, SP, -16);
        asm.stp_pre(X21, X22, SP, -16);
        asm.stp_pre(X29_FP, X30_LR, SP, -16);
        asm.mov_x(X19, X0); // buf
        asm.mov_x(X20, X1); // rem
        asm.movz(X21, 0, 0); // total_read
        let re_loop = asm.pos();
        let re_done_p = asm.cbz_placeholder(X20);
        asm.ldr_x_uoff(X0, X28_META, 224); // conn_fd
        asm.mov_x(X1, X19);
        asm.mov_x(X2, X20);
        asm.darwin_call(DarwinSym::Read);
        asm.cmp_imm(X0, 0);
        let re_got_p = asm.b_cond_placeholder(CC_GT);
        let re_eof_p = asm.b_cond_placeholder(CC_EQ);
        asm.darwin_call_errno_neg();
        asm.cmn_imm(X0, 4); // -EINTR
        asm.b_cond_to(CC_EQ, re_loop)?;
        let re_err_p = asm.b_placeholder();
        let re_eof_pos = asm.pos();
        asm.patch_b_cond(re_eof_p, re_eof_pos)?;
        let re_mid_eof = asm.cbnz_placeholder(X21);
        asm.movz(X0, 0, 0);
        let re_ret_p1 = asm.b_placeholder();
        let re_err_pos = asm.pos();
        asm.patch_b(re_err_p, re_err_pos)?;
        asm.patch_b_cond(re_mid_eof, re_err_pos)?;
        asm.movn(X0, 0, 0); // -1
        let re_ret_p2 = asm.b_placeholder();
        let re_got_pos = asm.pos();
        asm.patch_b_cond(re_got_p, re_got_pos)?;
        asm.add_x(X19, X19, X0);
        asm.add_x(X21, X21, X0);
        asm.sub_x(X20, X20, X0);
        asm.b_to(re_loop)?;
        let re_done_pos = asm.pos();
        asm.patch_b_cond(re_done_p, re_done_pos)?;
        asm.movz(X0, 1, 0);
        let re_ret_pos = asm.pos();
        asm.patch_b(re_ret_p1, re_ret_pos)?;
        asm.patch_b(re_ret_p2, re_ret_pos)?;
        asm.ldp_post(X29_FP, X30_LR, SP, 16);
        asm.ldp_post(X21, X22, SP, 16);
        asm.ldp_post(X19, X20, SP, 16);
        asm.ret();
    } else {
        asm.mov_x(X9, X0);
        asm.mov_x(X10, X1);
        asm.movz(X11, 0, 0);
        let re_loop = asm.pos();
        let re_done_p = asm.cbz_placeholder(X10);
        asm.ldr_x_uoff(X0, X28_META, 224); // conn_fd
        asm.mov_x(X1, X9);
        asm.mov_x(X2, X10);
        asm.movz(X8, SYS_READ as u16, 0);
        asm.svc0();
        asm.cmn_imm(X0, 4); // -EINTR
        asm.b_cond_to(CC_EQ, re_loop)?;
        asm.cmp_imm(X0, 0);
        let re_got_p = asm.b_cond_placeholder(CC_GT);
        let re_err1 = asm.b_cond_placeholder(CC_LT);
        let re_mid_eof = asm.cbnz_placeholder(X11);
        asm.movz(X0, 0, 0);
        asm.ret();
        let re_err_pos = asm.pos();
        asm.patch_b_cond(re_err1, re_err_pos)?;
        asm.patch_b_cond(re_mid_eof, re_err_pos)?;
        asm.movn(X0, 0, 0); // -1
        asm.ret();
        let re_got_pos = asm.pos();
        asm.patch_b_cond(re_got_p, re_got_pos)?;
        asm.add_x(X9, X9, X0);
        asm.add_x(X11, X11, X0);
        asm.sub_x(X10, X10, X0);
        asm.b_to(re_loop)?;
        let re_done_pos = asm.pos();
        asm.patch_b_cond(re_done_p, re_done_pos)?;
        asm.movz(X0, 1, 0);
        asm.ret();
    }

    // Helper: write_all(x0=buf, x1=len) -> x0 (1 = ok, 0 = error/EPIPE).
    // Linux uses `SYS_sendto(..., MSG_NOSIGNAL = 0x4000, NULL, 0)`; macOS uses `_write` with `SO_NOSIGPIPE = 1`.
    while (asm.pos() & 15) != 0 {
        asm.nop();
    }
    let write_all_pos = asm.pos();
    if is_macos {
        asm.stp_pre(X19, X20, SP, -16);
        asm.stp_pre(X29_FP, X30_LR, SP, -16);
        asm.mov_x(X19, X0); // buf
        asm.mov_x(X20, X1); // rem
        let wa_loop = asm.pos();
        let wa_done_p = asm.cbz_placeholder(X20);
        asm.ldr_x_uoff(X0, X28_META, 224); // conn_fd
        asm.mov_x(X1, X19);
        asm.mov_x(X2, X20);
        asm.darwin_call(DarwinSym::Write);
        asm.cmp_imm(X0, 0);
        let wa_got_p = asm.b_cond_placeholder(CC_GT);
        let wa_zero_p = asm.b_cond_placeholder(CC_EQ);
        asm.darwin_call_errno_neg();
        asm.cmn_imm(X0, 4); // -EINTR
        asm.b_cond_to(CC_EQ, wa_loop)?;
        let wa_err_pos = asm.pos();
        asm.patch_b_cond(wa_zero_p, wa_err_pos)?;
        asm.movz(X0, 0, 0);
        let wa_ret_p = asm.b_placeholder();
        let wa_got_pos = asm.pos();
        asm.patch_b_cond(wa_got_p, wa_got_pos)?;
        asm.add_x(X19, X19, X0);
        asm.sub_x(X20, X20, X0);
        asm.b_to(wa_loop)?;
        let wa_done_pos = asm.pos();
        asm.patch_b_cond(wa_done_p, wa_done_pos)?;
        asm.movz(X0, 1, 0);
        let wa_ret_pos = asm.pos();
        asm.patch_b(wa_ret_p, wa_ret_pos)?;
        asm.ldp_post(X29_FP, X30_LR, SP, 16);
        asm.ldp_post(X19, X20, SP, 16);
        asm.ret();
    } else {
        asm.mov_x(X9, X0);
        asm.mov_x(X10, X1);
        let wa_loop = asm.pos();
        let wa_done_p = asm.cbz_placeholder(X10);
        asm.ldr_x_uoff(X0, X28_META, 224); // conn_fd
        asm.mov_x(X1, X9);
        asm.mov_x(X2, X10);
        asm.movz(X3, 0x4000, 0); // MSG_NOSIGNAL
        asm.movz(X4, 0, 0);
        asm.movz(X5, 0, 0);
        asm.movz(X8, SYS_SENDTO as u16, 0);
        asm.svc0();
        asm.cmn_imm(X0, 4);
        asm.b_cond_to(CC_EQ, wa_loop)?;
        asm.cmp_imm(X0, 0);
        let wa_err = asm.b_cond_placeholder(CC_LE);
        asm.add_x(X9, X9, X0);
        asm.sub_x(X10, X10, X0);
        asm.b_to(wa_loop)?;
        let wa_err_pos = asm.pos();
        asm.patch_b_cond(wa_err, wa_err_pos)?;
        asm.movz(X0, 0, 0);
        asm.ret();
        let wa_done_pos = asm.pos();
        asm.patch_b_cond(wa_done_p, wa_done_pos)?;
        asm.movz(X0, 1, 0);
        asm.ret();
    }

    for p in read_exact_calls {
        asm.patch_b(p, read_exact_pos)?;
    }
    for p in write_all_calls {
        asm.patch_b(p, write_all_pos)?;
    }

    // Per-import AAPCS64 call stubs (`0..M`).
    let mut stub_offsets: Vec<usize> = Vec::with_capacity(import_count);
    for (k, imp) in ffi_meta.imports.iter().enumerate() {
        while (asm.pos() & 15) != 0 {
            asm.nop();
        }
        stub_offsets.push(asm.pos());
        asm.stp_pre(X29_FP, X30_LR, SP, -16);
        asm.mov_from_sp(X29_FP);
        let arity = usize::from(imp.arity);
        let mut int_idx = 0usize;
        let mut fp_idx = 0u8;
        for i in 0..arity {
            let param = imp
                .params
                .get(i)
                .copied()
                .ok_or(AotError::UnsupportedGraph("worker FFI param OOB"))?;
            let slot_off = 64u32.saturating_add((i as u32).saturating_mul(8));
            if param == FfiParamKind::F64 {
                asm.ldr_d_uoff(fp_idx, X28_META, slot_off);
                fp_idx = fp_idx.saturating_add(1);
            } else {
                let dst_reg = A64_FFI_INT_ARG_GPRS
                    .get(int_idx)
                    .copied()
                    .ok_or(AotError::UnsupportedGraph("worker FFI int arg overflow"))?;
                asm.ldr_x_uoff(dst_reg, X28_META, slot_off);
                int_idx = int_idx.saturating_add(1);
            }
        }
        let adrp_pos = asm.adrp_add_placeholder(X16);
        let ffi_id = u16::try_from(k)
            .map_err(|_e| AotError::UnsupportedGraph("worker FFI import id exceeds u16"))?;
        got_patches.push((adrp_pos, ffi_id));
        asm.ldr_x_uoff(X16, X16, 0);
        asm.blr(X16);
        match imp.ret {
            FfiRetKind::Void => asm.movz(X0, 0, 0),
            FfiRetKind::I64 => {}
            FfiRetKind::F64 => asm.fmov_x_d(X0, 0),
        }
        asm.ldp_post(X29_FP, X30_LR, SP, 16);
        asm.ret();
    }

    if is_macos {
        let errno_adrp = asm.emit_darwin_runtime_stubs()?;
        let mut rodata: Vec<u8> = Vec::new();
        let mut const_relocs: Vec<(usize, u64)> = Vec::new();
        let mut rodata_rel_patches: Vec<(usize, usize, usize)> = Vec::new();
        if let Some(adrp_code_off) = table_adrp_pos {
            let table_ro_off = rodata.len();
            const_relocs.push((adrp_code_off, table_ro_off as u64));
            for target_code_off in stub_offsets {
                let entry_off = rodata.len();
                rodata.extend_from_slice(&0i32.to_le_bytes());
                rodata_rel_patches.push((entry_off, table_ro_off, target_code_off));
            }
        }
        if let Some(adrp_pos) = errno_adrp {
            let err_off = rodata.len() as u64;
            rodata.extend_from_slice(&DARWIN_ERRNO_TABLE);
            const_relocs.push((adrp_pos, err_off));
        }
        let exports = [("_main".to_owned(), 0usize)];
        let text_self_relocs = [(conn_fn_adrp_pos, conn_fn_pos)];
        return build_macho64_image(&Macho64BuildInput {
            is_dylib: false,
            dylib_id: None,
            uuid_seed: (import_count as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ (ffi_meta.libs.len() as u64),
            text_code: &asm.code,
            rodata: &rodata,
            const_relocs: &const_relocs,
            text_self_relocs: &text_self_relocs,
            rodata_rel_patches: &rodata_rel_patches,
            user_ffi_meta: ffi_meta,
            user_got_patches: &got_patches,
            darwin_got_patches: &asm.darwin_got_patches,
            shared_pool_relocs: &[],
            dso_header_relocs: &[],
            exports: &exports,
        });
    }

    let prep = prep_opt.ok_or(AotError::UnsupportedGraph(
        "missing ELF64 dynamic prefix for Linux worker",
    ))?;
    let text_len = asm.code.len();
    let mut elf = Vec::with_capacity(prep.text_file_offset + text_len + 8192);
    elf.extend_from_slice(&prep.prefix_bytes);
    elf.extend_from_slice(&asm.code);

    patch_adrp_add_vaddr(
        &mut elf,
        prep.text_file_offset.saturating_add(conn_fn_adrp_pos),
        prep.text_vaddr.saturating_add(conn_fn_adrp_pos as u64),
        prep.text_vaddr.saturating_add(conn_fn_pos as u64),
    )?;

    let rodata_segment = if let Some(adrp_code_off) = table_adrp_pos {
        let ro_off = usize::try_from(align_up_4096(elf.len() as u64))
            .map_err(|_e| AotError::UnsupportedGraph("worker rodata offset overflow"))?;
        elf.resize(ro_off, 0);
        let ro_vaddr = a64_next_seg_vaddr(
            prep.text_vaddr.saturating_add(text_len as u64),
            ro_off as u64,
        );
        patch_adrp_add_vaddr(
            &mut elf,
            prep.text_file_offset.saturating_add(adrp_code_off),
            prep.text_vaddr.saturating_add(adrp_code_off as u64),
            ro_vaddr,
        )?;
        let mut rodata = Vec::with_capacity(stub_offsets.len().saturating_mul(4));
        for target_code_off in stub_offsets {
            let target_vaddr = prep.text_vaddr.saturating_add(target_code_off as u64);
            let rel = i32::try_from(
                i64::try_from(target_vaddr).unwrap_or(0) - i64::try_from(ro_vaddr).unwrap_or(0),
            )
            .map_err(|_e| AotError::UnsupportedGraph("worker dispatch displacement overflow"))?;
            rodata.extend_from_slice(&rel.to_le_bytes());
        }
        let ro_len = rodata.len() as u64;
        elf.extend_from_slice(&rodata);
        Some((ro_off as u64, ro_vaddr, ro_len))
    } else {
        None
    };

    finalize_aarch64_dynamic_elf64(&mut elf, &prep, text_len, rodata_segment, &got_patches)?;
    Ok(elf)
}

// =========================================================================
// Structured Unit Emitter (`sc_emit_unit_aarch64`)
// =========================================================================

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "single-pass AArch64 linear-scan structured unit codegen covering all v0.5–v0.6 opcodes"
)]
fn sc_emit_unit_aarch64(
    asm: &mut Arm64Asm,
    program: &RulProgram,
    unit_nodes: &[NodeFrame],
    regions: &[Option<AotRegionDecl>; MAX_REGION_SLOTS],
    func_sigs: &[Option<FuncSigInfo>],
    tables: &AotDispatchTables,
    flags: ScProgramFlags,
    cur_sig: Option<FuncSigInfo>,
    output_region_slot: Option<usize>,
    patches: &mut A64PatchLists,
    scratch: &mut ScUnitScratch,
) -> Result<(), AotError> {
    let func_mode = cur_sig.is_some();
    let len = unit_nodes.len();
    let output_node_opt = if func_mode {
        None
    } else {
        Some(program.output_node as usize)
    };

    let ScUnitMeta {
        local_elem,
        local_used,
        local_score,
        has_x87,
        has_ssa_barrier_span,
    } = sc_analyze_unit(
        unit_nodes,
        regions,
        func_sigs,
        tables,
        cur_sig,
        output_node_opt,
        scratch,
    )?;

    let has_any_barrier = !scratch.barrier_positions.is_empty();

    // Assign hot locals to registers (callee-saved if unit has any barrier, else caller-saved first).
    let mut gpr_cands = [(0u64, 0usize); 64];
    let mut gpr_cand_len = 0usize;
    let mut fp_cands = [(0u64, 0usize); 64];
    let mut fp_cand_len = 0usize;
    for slot in 0..64usize {
        if !local_used.get(slot).copied().unwrap_or(false) {
            continue;
        }
        let score = local_score.get(slot).copied().unwrap_or(0);
        if local_elem.get(slot).copied() == Some(ElemType::F64) {
            if let Some(dst) = fp_cands.get_mut(fp_cand_len) {
                *dst = (score, slot);
                fp_cand_len += 1;
            }
        } else if let Some(dst) = gpr_cands.get_mut(gpr_cand_len) {
            *dst = (score, slot);
            gpr_cand_len += 1;
        }
    }
    let gpr_slice = gpr_cands.get_mut(..gpr_cand_len).unwrap_or(&mut []);
    let fp_slice = fp_cands.get_mut(..fp_cand_len).unwrap_or(&mut []);
    gpr_slice.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    fp_slice.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let mut local_home: [ScLocalHome; 64] = [ScLocalHome::Unused; 64];
    let mut local_cache_end: [u32; 64] = [u32::MAX; 64];
    let mut free_gpr_mask = A64_ALLOC_GPR_MASK;
    let mut free_fp_mask = A64_ALLOC_FP_MASK;
    let mut used_callee_saved_mask: u32 = 0;

    let max_pinned_gpr = if has_any_barrier {
        if has_ssa_barrier_span {
            6usize
        } else {
            8usize
        }
    } else {
        10usize
    };
    let winner_count = gpr_slice.len().min(max_pinned_gpr);
    let gpr_winners = gpr_slice.get(..winner_count).unwrap_or(&[]);

    if !has_any_barrier {
        if let Some(sig) = cur_sig {
            let arity = usize::from(sig.arity);
            for &(_score, slot) in gpr_winners {
                if slot < arity {
                    if let Some(&arg_reg) = A64_ARG_GPRS.get(slot) {
                        if (free_gpr_mask & (1u32 << arg_reg)) != 0 {
                            free_gpr_mask &= !(1u32 << arg_reg);
                            if let Some(lh) = local_home.get_mut(slot) {
                                *lh = ScLocalHome::Gpr(arg_reg);
                            }
                        }
                    }
                }
            }
        }
    }

    let gpr_pool: &[u8] = if has_any_barrier {
        &A64_CALLEE_SAVED_GPRS
    } else {
        &A64_ALL_GPRS_ORDER
    };
    for &(_score, slot) in gpr_winners {
        if local_home.get(slot).copied() != Some(ScLocalHome::Unused) {
            continue;
        }
        if let Some(reg) = gpr_pool
            .iter()
            .copied()
            .find(|&r| (free_gpr_mask & (1u32 << r)) != 0)
        {
            free_gpr_mask &= !(1u32 << reg);
            if (A64_CALLEE_SAVED_MASK & (1u32 << reg)) != 0 {
                used_callee_saved_mask |= 1u32 << reg;
            }
            if let Some(lh) = local_home.get_mut(slot) {
                *lh = ScLocalHome::Gpr(reg);
            }
        }
    }

    if !has_any_barrier {
        for (pinned_fp_count, &(_score, slot)) in fp_slice.iter().enumerate() {
            if pinned_fp_count >= 16 || free_fp_mask == 0 {
                break;
            }
            let d = free_fp_mask.trailing_zeros() as u8;
            free_fp_mask &= !(1u32 << d);
            if let Some(lh) = local_home.get_mut(slot) {
                *lh = ScLocalHome::Xmm(d);
            }
        }
    }

    // Assign positive SP-relative offsets (multiples of 8) to unpinned locals and optional stdout slot.
    let mut fixed_slots: u32 = 0;
    for slot in 0..64usize {
        if local_used.get(slot).copied().unwrap_or(false)
            && local_home.get(slot).copied() == Some(ScLocalHome::Unused)
        {
            let off = fixed_slots.saturating_mul(8);
            if let Some(lh) = local_home.get_mut(slot) {
                *lh = ScLocalHome::Slot(off as i32);
            }
            fixed_slots = fixed_slots.saturating_add(1);
        }
    }
    let stdout_off: u32 = if !func_mode && output_region_slot.is_none() {
        let off = fixed_slots.saturating_mul(8);
        fixed_slots = fixed_slots.saturating_add(1);
        off
    } else {
        0
    };
    let spill_base_slot = fixed_slots;

    let mut alloc = A64RegAllocState::new(free_gpr_mask, free_fp_mask, used_callee_saved_mask);
    thread_local! {
        static A64_BODY_TLS: std::cell::RefCell<Vec<u8>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }
    let mut body_buf = A64_BODY_TLS
        .try_with(|cell| {
            cell.try_borrow_mut()
                .ok()
                .map(|mut v| std::mem::take(&mut *v))
        })
        .ok()
        .flatten()
        .unwrap_or_default();
    body_buf.clear();
    let desired_body_cap = len.saturating_mul(8);
    if body_buf.capacity() < desired_body_cap {
        body_buf.reserve(desired_body_cap.saturating_sub(body_buf.capacity()));
    }
    let mut body = Arm64Asm {
        code: body_buf,
        shared_lib_trap: asm.shared_lib_trap,
        is_macos: asm.is_macos,
        darwin_got_patches: Vec::new(),
        darwin_exit_calls: Vec::new(),
        darwin_errno_calls: Vec::new(),
    };
    let mut ctrl_stack: Vec<A64CtrlFrame> = Vec::new();
    let mut epilogue_patches: Vec<usize> = Vec::new();
    let mut pending_call_args: Option<(u32, u32)> = None;

    let body_call_start = patches.call_patches.len();
    let body_func_addr_start = patches.func_addr_patches.len();
    let body_call_table_start = patches.call_table_patches.len();
    let body_const_data_start = patches.const_data_patches.len();
    let body_stub_start = patches.stub_patches.len();
    let body_worker_tramp_start = patches.worker_trampoline_patches.len();
    let body_pthread_tramp_start = patches.pthread_trampoline_adrp_patches.len();
    let body_got_start = patches.got_patches.len();
    let body_br_table_start = patches.br_tables.len();

    let fn_frame_units = func_frame_units(len);
    let budget_delta_u32: u32 = (1u32 << 22) | fn_frame_units;
    let mut next_barrier_cursor = 0usize;
    let mut loop_info_cursor = 0usize;

    for (idx, frame) in unit_nodes.iter().enumerate() {
        let a_idx = frame.in_a as usize;
        let b_idx = frame.in_b as usize;
        let home_a = if a_idx < idx {
            scratch.get_home(a_idx, unit_nodes)
        } else {
            ScHome::None
        };
        let home_b = if b_idx < idx {
            scratch.get_home(b_idx, unit_nodes)
        } else {
            ScHome::None
        };
        let (uc, eff_lu) = if let Some(info) = scratch.nodes.get(idx) {
            let lu = info.last_use as usize;
            let elu = if !scratch.has_any_loop || info.outer_loop_header == u32::MAX {
                lu
            } else {
                let lend = scratch
                    .nodes
                    .get(info.outer_loop_header as usize)
                    .map_or(0, |h| h.aux as usize);
                lu.max(lend)
            };
            (info.use_count(), elu)
        } else {
            (0, 0)
        };
        while scratch
            .barrier_positions
            .get(next_barrier_cursor)
            .is_some_and(|&b| (b as usize) <= idx)
        {
            next_barrier_cursor += 1;
        }
        let spans_bar = scratch
            .barrier_positions
            .get(next_barrier_cursor)
            .is_some_and(|&b| (b as usize) < eff_lu);

        match frame.opcode {
            Opcode::Func => {}
            Opcode::ConstF64 => {
                scratch.set_home(idx, ScHome::ConstF64(0))?;
            }
            Opcode::ConstI64 => {
                scratch.set_home(idx, ScHome::ConstI64(0))?;
            }
            Opcode::LocalGet => {
                if uc > 0 {
                    let slot = frame.in_a as usize;
                    let nls = scratch.nodes.get(idx).map_or(u32::MAX, |n| n.aux) as usize;
                    let cache_end = local_cache_end.get(slot).copied().unwrap_or(u32::MAX) as usize;
                    let can_alias = eff_lu < nls && eff_lu < cache_end;
                    let lh = local_home.get(slot).copied().unwrap_or(ScLocalHome::Unused);
                    let dst = match lh {
                        ScLocalHome::Gpr(r) if can_alias => ScHome::AliasGpr(r),
                        ScLocalHome::Xmm(d) if can_alias => ScHome::AliasXmm(d),
                        ScLocalHome::Gpr(r) => {
                            let h = alloc.alloc_home(
                                scratch.node_elem(idx),
                                eff_lu,
                                spans_bar,
                                scratch,
                            );
                            a64_store_gpr_home(&mut body, h, r, spill_base_slot);
                            h
                        }
                        ScLocalHome::Xmm(d) => {
                            let h = alloc.alloc_home(ElemType::F64, eff_lu, spans_bar, scratch);
                            a64_store_fp_home(&mut body, h, d, spill_base_slot);
                            h
                        }
                        ScLocalHome::Slot(off) => {
                            let el = scratch.node_elem(idx);
                            let h = alloc.alloc_home(el, eff_lu, spans_bar, scratch);
                            let uoff = off as u32;
                            match h {
                                ScHome::Gpr(r) | ScHome::AliasGpr(r) => {
                                    body.ldr_x_uoff(r, SP, uoff);
                                }
                                ScHome::Xmm(d) | ScHome::AliasXmm(d) => {
                                    body.ldr_d_uoff(d, SP, uoff);
                                }
                                ScHome::Spill(s) => {
                                    body.ldr_x_uoff(X16, SP, uoff);
                                    body.str_x_uoff(X16, SP, a64_spill_off(spill_base_slot, s));
                                }
                                _ => {}
                            }
                            h
                        }
                        ScLocalHome::Unused => ScHome::None,
                    };
                    scratch.set_home(idx, dst)?;
                }
            }
            Opcode::LocalSet => {
                let slot = frame.in_a as usize;
                let lh = local_home.get(slot).copied().unwrap_or(ScLocalHome::Unused);
                match lh {
                    ScLocalHome::Gpr(r) => {
                        if home_b.gpr_reg() != Some(r) {
                            a64_load_home_gpr(&mut body, r, home_b, spill_base_slot);
                        }
                    }
                    ScLocalHome::Xmm(d) => {
                        if home_b.xmm_reg() != Some(d) {
                            a64_load_home_fp(&mut body, d, home_b, spill_base_slot);
                        }
                    }
                    ScLocalHome::Slot(off) => {
                        let uoff = off as u32;
                        match home_b {
                            ScHome::Gpr(r) | ScHome::AliasGpr(r) => {
                                body.str_x_uoff(r, SP, uoff);
                            }
                            ScHome::Xmm(d) | ScHome::AliasXmm(d) => {
                                body.str_d_uoff(d, SP, uoff);
                            }
                            _ => {
                                a64_load_home_gpr(&mut body, X16, home_b, spill_base_slot);
                                body.str_x_uoff(X16, SP, uoff);
                            }
                        }
                    }
                    ScLocalHome::Unused => {}
                }
                if uc > 0 {
                    let el = scratch.node_elem(idx);
                    let dst = alloc.alloc_home(el, eff_lu, spans_bar, scratch);
                    a64_move_home_to_home(&mut body, dst, home_b, spill_base_slot);
                    scratch.set_home(idx, dst)?;
                }
            }
            Opcode::Add | Opcode::Sub | Opcode::Mul => {
                if uc > 0 {
                    let elem_a = scratch.node_elem(a_idx);
                    if elem_a == ElemType::F64 {
                        let dst = alloc
                            .try_reuse_fp(a_idx, idx, eff_lu, spans_bar, scratch, unit_nodes)
                            .unwrap_or_else(|| {
                                alloc.alloc_home(ElemType::F64, eff_lu, spans_bar, scratch)
                            });
                        let da = if let Some(d) = home_a.xmm_reg() {
                            d
                        } else {
                            a64_load_home_fp(&mut body, 0, home_a, spill_base_slot);
                            0
                        };
                        let db = if let Some(d) = home_b.xmm_reg() {
                            d
                        } else {
                            a64_load_home_fp(&mut body, 1, home_b, spill_base_slot);
                            1
                        };
                        let dd = dst.xmm_reg().unwrap_or(0);
                        match frame.opcode {
                            Opcode::Add => body.fadd_d(dd, da, db),
                            Opcode::Sub => body.fsub_d(dd, da, db),
                            _ => body.fmul_d(dd, da, db),
                        }
                        a64_store_fp_home(&mut body, dst, dd, spill_base_slot);
                        scratch.set_home(idx, dst)?;
                    } else {
                        let dst = alloc
                            .try_reuse_gpr(a_idx, idx, eff_lu, spans_bar, scratch, unit_nodes)
                            .or_else(|| {
                                if frame.opcode != Opcode::Sub {
                                    alloc.try_reuse_gpr(
                                        b_idx, idx, eff_lu, spans_bar, scratch, unit_nodes,
                                    )
                                } else {
                                    None
                                }
                            })
                            .unwrap_or_else(|| {
                                alloc.alloc_home(elem_a, eff_lu, spans_bar, scratch)
                            });
                        emit_a64_int_binary(
                            &mut body,
                            frame.opcode,
                            elem_a,
                            home_a,
                            home_b,
                            dst,
                            spill_base_slot,
                        );
                        scratch.set_home(idx, dst)?;
                    }
                }
            }
            Opcode::Div => {
                let elem_a = scratch.node_elem(a_idx);
                if matches!(elem_a, ElemType::I64 | ElemType::U8) {
                    let dst = if uc > 0 {
                        alloc.alloc_home(elem_a, eff_lu, spans_bar, scratch)
                    } else {
                        ScHome::None
                    };
                    emit_a64_int_div_rem(
                        &mut body,
                        elem_a == ElemType::U8,
                        false,
                        home_a,
                        home_b,
                        dst,
                        spill_base_slot,
                    )?;
                    scratch.set_home(idx, dst)?;
                } else if uc > 0 {
                    let dst = alloc
                        .try_reuse_fp(a_idx, idx, eff_lu, spans_bar, scratch, unit_nodes)
                        .unwrap_or_else(|| {
                            alloc.alloc_home(ElemType::F64, eff_lu, spans_bar, scratch)
                        });
                    let da = if let Some(d) = home_a.xmm_reg() {
                        d
                    } else {
                        a64_load_home_fp(&mut body, 0, home_a, spill_base_slot);
                        0
                    };
                    let db = if let Some(d) = home_b.xmm_reg() {
                        d
                    } else {
                        a64_load_home_fp(&mut body, 1, home_b, spill_base_slot);
                        1
                    };
                    let dd = dst.xmm_reg().unwrap_or(0);
                    body.fdiv_d(dd, da, db);
                    a64_store_fp_home(&mut body, dst, dd, spill_base_slot);
                    scratch.set_home(idx, dst)?;
                }
            }
            Opcode::Rem => {
                let elem_a = scratch.node_elem(a_idx);
                let dst = if uc > 0 {
                    alloc.alloc_home(elem_a, eff_lu, spans_bar, scratch)
                } else {
                    ScHome::None
                };
                emit_a64_int_div_rem(
                    &mut body,
                    elem_a == ElemType::U8,
                    true,
                    home_a,
                    home_b,
                    dst,
                    spill_base_slot,
                )?;
                scratch.set_home(idx, dst)?;
            }
            Opcode::BitOr if scratch.rot.get(idx) == Some(&SC_ROT_JOIN) => {
                if uc > 0 {
                    // The paired `ShrU` already holds the rotated value.
                    let (src, src_idx) = if scratch.rot.get(a_idx) == Some(&SC_ROT_DEAD) {
                        (home_b, b_idx)
                    } else {
                        (home_a, a_idx)
                    };
                    let dst = alloc
                        .try_reuse_gpr(src_idx, idx, eff_lu, spans_bar, scratch, unit_nodes)
                        .unwrap_or_else(|| {
                            alloc.alloc_home(ElemType::I64, eff_lu, spans_bar, scratch)
                        });
                    let dr = dst.gpr_reg().unwrap_or(X16);
                    a64_load_home_gpr(&mut body, dr, src, spill_base_slot);
                    a64_store_gpr_home(&mut body, dst, dr, spill_base_slot);
                    scratch.set_home(idx, dst)?;
                }
            }
            Opcode::BitAnd | Opcode::BitOr | Opcode::BitXor | Opcode::MaskAnd | Opcode::MaskOr => {
                if uc > 0 {
                    let elem = scratch.node_elem(idx);
                    let dst = alloc
                        .try_reuse_gpr(a_idx, idx, eff_lu, spans_bar, scratch, unit_nodes)
                        .or_else(|| {
                            alloc.try_reuse_gpr(b_idx, idx, eff_lu, spans_bar, scratch, unit_nodes)
                        })
                        .unwrap_or_else(|| alloc.alloc_home(elem, eff_lu, spans_bar, scratch));
                    emit_a64_int_binary(
                        &mut body,
                        frame.opcode,
                        elem,
                        home_a,
                        home_b,
                        dst,
                        spill_base_slot,
                    );
                    scratch.set_home(idx, dst)?;
                }
            }
            Opcode::Shl | Opcode::ShrU | Opcode::ShrS => {
                let rot = scratch.rot.get(idx).copied().unwrap_or(0);
                if uc > 0 && rot != SC_ROT_DEAD {
                    let elem_a = scratch.node_elem(a_idx);
                    let dst = alloc
                        .try_reuse_gpr(a_idx, idx, eff_lu, spans_bar, scratch, unit_nodes)
                        .unwrap_or_else(|| alloc.alloc_home(elem_a, eff_lu, spans_bar, scratch));
                    if rot == 0 {
                        emit_a64_shift(
                            &mut body,
                            frame.opcode,
                            elem_a,
                            home_a,
                            home_b,
                            dst,
                            spill_base_slot,
                        );
                    } else {
                        let dr = dst.gpr_reg().unwrap_or(X16);
                        if let Some(ra) = home_a.gpr_reg() {
                            body.ror_w_imm(dr, ra, rot);
                        } else {
                            a64_load_home_gpr(&mut body, dr, home_a, spill_base_slot);
                            body.ror_w_imm(dr, dr, rot);
                        }
                        a64_store_gpr_home(&mut body, dst, dr, spill_base_slot);
                    }
                    scratch.set_home(idx, dst)?;
                }
            }
            Opcode::MaskNot => {
                if uc > 0 && !scratch.is_node_fused_out(idx) {
                    let dst = alloc
                        .try_reuse_gpr(a_idx, idx, eff_lu, spans_bar, scratch, unit_nodes)
                        .unwrap_or_else(|| {
                            alloc.alloc_home(ElemType::BoolMask, eff_lu, spans_bar, scratch)
                        });
                    let dr = dst.gpr_reg().unwrap_or(X16);
                    let ra = if let Some(r) = home_a.gpr_reg() {
                        r
                    } else {
                        a64_load_home_gpr(&mut body, X16, home_a, spill_base_slot);
                        X16
                    };
                    body.eor_imm1(dr, ra);
                    a64_store_gpr_home(&mut body, dst, dr, spill_base_slot);
                    scratch.set_home(idx, dst)?;
                }
            }
            Opcode::Cast => {
                let src_elem = scratch.node_elem(a_idx);
                let dst_elem = frame.type_lane.elem;
                if src_elem == ElemType::I64 && dst_elem == ElemType::U8 {
                    if let ScHome::ConstI64(v) = home_a {
                        scratch
                            .set_home(idx, ScHome::ConstU8(u8::try_from(v & 0xFF).unwrap_or(0)))?;
                        alloc.expire_at(idx, scratch);
                        continue;
                    }
                }
                let can_trap =
                    src_elem == ElemType::F64 && matches!(dst_elem, ElemType::I64 | ElemType::U8);
                if uc > 0 || can_trap {
                    let dst = if uc > 0 {
                        alloc.alloc_home(dst_elem, eff_lu, spans_bar, scratch)
                    } else {
                        ScHome::None
                    };
                    emit_a64_cast(&mut body, src_elem, dst_elem, home_a, dst, spill_base_slot)?;
                    scratch.set_home(idx, dst)?;
                }
            }
            Opcode::Min | Opcode::Max => {
                if uc > 0 {
                    let dst = alloc
                        .try_reuse_fp(a_idx, idx, eff_lu, spans_bar, scratch, unit_nodes)
                        .unwrap_or_else(|| {
                            alloc.alloc_home(ElemType::F64, eff_lu, spans_bar, scratch)
                        });
                    let da = if let Some(d) = home_a.xmm_reg() {
                        d
                    } else {
                        a64_load_home_fp(&mut body, 0, home_a, spill_base_slot);
                        0
                    };
                    let db = if let Some(d) = home_b.xmm_reg() {
                        d
                    } else {
                        a64_load_home_fp(&mut body, 1, home_b, spill_base_slot);
                        1
                    };
                    let dd = dst.xmm_reg().unwrap_or(0);
                    if frame.opcode == Opcode::Min {
                        body.fmin_tier0_d(dd, da, db);
                    } else {
                        body.fmax_tier0_d(dd, da, db);
                    }
                    a64_store_fp_home(&mut body, dst, dd, spill_base_slot);
                    scratch.set_home(idx, dst)?;
                }
            }
            Opcode::Fma => {
                if uc > 0 {
                    let (in_b, in_c) = frame.decode_fma_bc();
                    let hb_fma = scratch.get_home(in_b as usize, unit_nodes);
                    let hc_fma = scratch.get_home(in_c as usize, unit_nodes);
                    let dst = alloc
                        .try_reuse_fp(a_idx, idx, eff_lu, spans_bar, scratch, unit_nodes)
                        .unwrap_or_else(|| {
                            alloc.alloc_home(ElemType::F64, eff_lu, spans_bar, scratch)
                        });
                    let da = if let Some(d) = home_a.xmm_reg() {
                        d
                    } else {
                        a64_load_home_fp(&mut body, 0, home_a, spill_base_slot);
                        0
                    };
                    let db = if let Some(d) = hb_fma.xmm_reg() {
                        d
                    } else {
                        a64_load_home_fp(&mut body, 1, hb_fma, spill_base_slot);
                        1
                    };
                    let dc = if let Some(d) = hc_fma.xmm_reg() {
                        d
                    } else {
                        a64_load_home_fp(&mut body, 2, hc_fma, spill_base_slot);
                        2
                    };
                    let dd = dst.xmm_reg().unwrap_or(0);
                    body.fmadd_d(dd, da, db, dc);
                    a64_store_fp_home(&mut body, dst, dd, spill_base_slot);
                    scratch.set_home(idx, dst)?;
                }
            }
            Opcode::Abs | Opcode::Sqrt | Opcode::Floor | Opcode::Ceil => {
                if uc > 0 {
                    let dst = alloc
                        .try_reuse_fp(a_idx, idx, eff_lu, spans_bar, scratch, unit_nodes)
                        .unwrap_or_else(|| {
                            alloc.alloc_home(ElemType::F64, eff_lu, spans_bar, scratch)
                        });
                    let da = if let Some(d) = home_a.xmm_reg() {
                        d
                    } else {
                        a64_load_home_fp(&mut body, 0, home_a, spill_base_slot);
                        0
                    };
                    let dd = dst.xmm_reg().unwrap_or(0);
                    match frame.opcode {
                        Opcode::Abs => body.fabs_d(dd, da),
                        Opcode::Sqrt => body.fsqrt_d(dd, da),
                        Opcode::Floor => body.frintm_d(dd, da),
                        _ => body.frintp_d(dd, da),
                    }
                    a64_store_fp_home(&mut body, dst, dd, spill_base_slot);
                    scratch.set_home(idx, dst)?;
                }
            }
            Opcode::Ln | Opcode::Exp => {
                if uc > 0 {
                    let dst = alloc
                        .try_reuse_fp(a_idx, idx, eff_lu, spans_bar, scratch, unit_nodes)
                        .unwrap_or_else(|| {
                            alloc.alloc_home(ElemType::F64, eff_lu, spans_bar, scratch)
                        });
                    a64_load_home_fp(&mut body, 0, home_a, spill_base_slot);
                    body.dup_v2d_lane0(0, 0);
                    let bl_pos = body.bl_placeholder();
                    patches.stub_patches.push((
                        bl_pos,
                        if frame.opcode == Opcode::Ln {
                            A64StubKind::NeonLn
                        } else {
                            A64StubKind::NeonExp
                        },
                        false,
                    ));
                    a64_store_fp_home(&mut body, dst, 0, spill_base_slot);
                    scratch.set_home(idx, dst)?;
                }
            }
            Opcode::CmpGt | Opcode::CmpLt | Opcode::CmpEq | Opcode::CmpLtU => {
                if uc > 0 && !scratch.is_node_fused_out(idx) {
                    let elem_a = scratch.node_elem(a_idx);
                    let dst = alloc.alloc_home(ElemType::BoolMask, eff_lu, spans_bar, scratch);
                    let dr = dst.gpr_reg().unwrap_or(X16);
                    if elem_a == ElemType::I64 || elem_a == ElemType::U8 {
                        let cc = emit_a64_int_cmp(
                            &mut body,
                            frame.opcode,
                            elem_a,
                            home_a,
                            home_b,
                            spill_base_slot,
                        );
                        body.cset_x(dr, cc);
                    } else {
                        let da = if let Some(d) = home_a.xmm_reg() {
                            d
                        } else {
                            a64_load_home_fp(&mut body, 0, home_a, spill_base_slot);
                            0
                        };
                        let db = if let Some(d) = home_b.xmm_reg() {
                            d
                        } else {
                            a64_load_home_fp(&mut body, 1, home_b, spill_base_slot);
                            1
                        };
                        body.fcmp_d(da, db);
                        let cc = match frame.opcode {
                            Opcode::CmpGt => CC_GT,
                            Opcode::CmpLt => CC_MI,
                            _ => CC_EQ,
                        };
                        body.cset_x(dr, cc);
                    }
                    a64_store_gpr_home(&mut body, dst, dr, spill_base_slot);
                    scratch.set_home(idx, dst)?;
                }
            }
            Opcode::SelectZero => {
                if uc > 0 {
                    let el_b = scratch.node_elem(b_idx);
                    let dst = alloc.alloc_home(el_b, eff_lu, spans_bar, scratch);
                    a64_load_home_gpr(&mut body, X16, home_a, spill_base_slot);
                    body.neg_x(X16, X16); // 0 -> 0, 1 -> !0
                    let rb = if let Some(r) = home_b.gpr_reg() {
                        r
                    } else {
                        a64_load_home_gpr(&mut body, X17, home_b, spill_base_slot);
                        X17
                    };
                    body.and_x(X16, X16, rb);
                    a64_store_gpr_home(&mut body, dst, X16, spill_base_slot);
                    scratch.set_home(idx, dst)?;
                }
            }
            Opcode::RingEnqueue => {
                if uc > 0 {
                    let el_a = scratch.node_elem(a_idx);
                    let dst = alloc.alloc_home(el_a, eff_lu, spans_bar, scratch);
                    a64_move_home_to_home(&mut body, dst, home_a, spill_base_slot);
                    scratch.set_home(idx, dst)?;
                }
            }
            Opcode::AssertContract => {
                let el_a = scratch.node_elem(a_idx);
                let dst = if uc > 0 {
                    alloc.alloc_home(el_a, eff_lu, spans_bar, scratch)
                } else {
                    ScHome::None
                };
                if el_a == ElemType::F64 {
                    a64_load_home_gpr(&mut body, X16, home_a, spill_base_slot);
                    a64_store_gpr_home(&mut body, dst, X16, spill_base_slot);
                    body.movz(X17, 0x7FF0, 3);
                    body.and_x(X16, X16, X17);
                    body.cmp_x(X16, X17);
                    body.b_cond_insns(CC_NE, 4);
                    body.sys_exit_group(AOT_EXIT_CONTRACT_FAILED as u32);
                } else {
                    a64_move_home_to_home(&mut body, dst, home_a, spill_base_slot);
                }
                scratch.set_home(idx, dst)?;
            }
            Opcode::Block => {
                let hdr_info = scratch.nodes.get(idx).copied();
                let end_idx = hdr_info.map_or(0, |n| n.aux as usize);
                if hdr_info.is_some_and(|n| (n.elem_flags & FLAG_SCOPE_HAS_RESULT) != 0) {
                    let end_uc = scratch.nodes.get(end_idx).map_or(0, |n| n.use_count());
                    if end_uc > 0 {
                        let end_el = scratch.node_elem(end_idx);
                        let end_lu = scratch.eff_last_use(end_idx);
                        let end_spans = scratch.spans_barrier(end_idx, end_lu);
                        let res_home = alloc.alloc_home(end_el, end_lu, end_spans, scratch);
                        scratch.set_home(end_idx, res_home)?;
                    }
                }
                ctrl_stack.push(A64CtrlFrame {
                    kind: A64CtrlKind::Block {
                        end_node_idx: end_idx,
                    },
                    end_patches: Vec::new(),
                    table_patches: Vec::new(),
                });
            }
            Opcode::Loop => {
                let end_idx = scratch.nodes.get(idx).map_or(0, |n| n.aux as usize);
                let enclosing_block_no_result = ctrl_stack.last().is_some_and(|f| {
                    matches!(
                        f.kind,
                        A64CtrlKind::Block { end_node_idx }
                            if unit_nodes.get(end_node_idx).is_some_and(|ef| ef.in_b == 0)
                    )
                });
                let mut had_bulk_fast_path = false;
                if enclosing_block_no_result {
                    if let Some(bulk_info) = detect_bulk_u8_loop(
                        unit_nodes, scratch, regions, program, tables, cur_sig, idx, end_idx,
                    ) {
                        had_bulk_fast_path = true;
                        let block_exit_patches = emit_a64_bulk_u8_loop(
                            &mut body,
                            unit_nodes,
                            scratch,
                            &local_home,
                            tables,
                            spill_base_slot,
                            patches,
                            bulk_info,
                        )?;
                        if let Some(enclosing) = ctrl_stack.last_mut() {
                            enclosing.end_patches.extend_from_slice(&block_exit_patches);
                        }
                    }
                }
                let bounded = if frame.proof_idx > 0 {
                    let proof_count = u32::try_from(program.proofs.len()).unwrap_or(u32::MAX);
                    let (proof_base, window_len) = cur_sig
                        .and_then(|s| {
                            tables
                                .func_proof_windows
                                .get(usize::from(s.func_id))
                                .copied()
                        })
                        .unwrap_or((0, proof_count.min(255)));
                    let proof_table_idx = resolve_func_proof_table_index(
                        proof_base,
                        window_len,
                        proof_count,
                        frame.proof_idx,
                    )
                    .ok_or(AotError::UnsupportedGraph("missing LoopBound proof"))?;
                    let proof = program
                        .proofs
                        .get(proof_table_idx)
                        .ok_or(AotError::UnsupportedGraph("missing LoopBound proof"))?;
                    let fuel_spans = scratch.spans_barrier(idx, end_idx);
                    let fuel_home = alloc.alloc_home(ElemType::I64, end_idx, fuel_spans, scratch);
                    match fuel_home {
                        ScHome::Gpr(r) | ScHome::AliasGpr(r) => {
                            body.mov_imm64(r, u64::from(proof.bound_hi));
                        }
                        ScHome::Spill(s) => {
                            body.mov_imm64(X16, u64::from(proof.bound_hi));
                            body.str_x_uoff(X16, SP, a64_spill_off(spill_base_slot, s));
                        }
                        _ => {}
                    }
                    scratch.set_home(idx, fuel_home)?;
                    true
                } else {
                    false
                };
                let mut cache = LoopCacheSet::EMPTY;
                while scratch
                    .loop_infos
                    .get(loop_info_cursor)
                    .is_some_and(|l| (l.loop_node_idx as usize) < idx)
                {
                    loop_info_cursor += 1;
                }
                if let Some(&loop_info) = scratch
                    .loop_infos
                    .get(loop_info_cursor)
                    .filter(|l| l.loop_node_idx as usize == idx)
                {
                    loop_info_cursor += 1;
                    if !had_bulk_fast_path {
                        let mut cands = [(0u16, false, 0usize, 0i32); 64];
                        let mut cand_len = 0usize;
                        let mut um = loop_info.used_mask;
                        while um != 0 {
                            let slot = um.trailing_zeros() as usize;
                            um &= um - 1;
                            if local_elem.get(slot).copied() == Some(ElemType::F64) {
                                continue;
                            }
                            if let Some(ScLocalHome::Slot(slot_off)) = local_home.get(slot).copied()
                            {
                                let weight =
                                    loop_info.access_weight.get(slot).copied().unwrap_or(0);
                                let dirty = (loop_info.dirty_mask & (1u64 << slot)) != 0;
                                if (!dirty && weight >= 2) || (dirty && weight >= 3) {
                                    if let Some(dst) = cands.get_mut(cand_len) {
                                        *dst = (weight, dirty, slot, slot_off);
                                        cand_len += 1;
                                    }
                                }
                            }
                        }
                        if cand_len > 0 {
                            let cand_slice = cands.get_mut(..cand_len).unwrap_or(&mut []);
                            cand_slice.sort_by(|a, b| {
                                b.0.cmp(&a.0)
                                    .then_with(|| a.1.cmp(&b.1))
                                    .then_with(|| a.2.cmp(&b.2))
                            });
                            let min_scratch =
                                MIN_LOOP_SCRATCH_GPRS_A64.max(u32::from(loop_info.peak_ssa_gprs));
                            let (pool, max_from_pool): (&[u8], usize) = if !loop_info.has_barrier {
                                (
                                    &A64_ALL_GPRS_ORDER,
                                    alloc.free_gpr_mask.count_ones().saturating_sub(min_scratch)
                                        as usize,
                                )
                            } else {
                                let avail_cs =
                                    (alloc.free_gpr_mask & A64_CALLEE_SAVED_MASK).count_ones();
                                let reserve_cs = u32::from(loop_info.has_ssa_barrier_span);
                                let avail_total =
                                    alloc.free_gpr_mask.count_ones().saturating_sub(min_scratch);
                                (
                                    &A64_CALLEE_SAVED_GPRS,
                                    avail_cs.saturating_sub(reserve_cs).min(avail_total) as usize,
                                )
                            };
                            let budget = max_from_pool.min(MAX_LOOP_CACHE_REGS);
                            let end_u32 = u32::try_from(end_idx).unwrap_or(u32::MAX);
                            for &(_weight, dirty, slot, slot_off) in cand_slice.iter().take(budget)
                            {
                                if let Some(reg) = pool
                                    .iter()
                                    .copied()
                                    .find(|&r| (alloc.free_gpr_mask & (1u32 << r)) != 0)
                                {
                                    alloc.free_gpr_mask &= !(1u32 << reg);
                                    if (A64_CALLEE_SAVED_MASK & (1u32 << reg)) != 0 {
                                        alloc.used_callee_saved_mask |= 1u32 << reg;
                                    }
                                    body.ldr_x_uoff(reg, SP, slot_off.cast_unsigned());
                                    if let Some(lh) = local_home.get_mut(slot) {
                                        *lh = ScLocalHome::Gpr(reg);
                                    }
                                    if let Some(ce) = local_cache_end.get_mut(slot) {
                                        *ce = end_u32;
                                    }
                                    cache.push(LoopCachedLocal {
                                        slot: u8::try_from(slot).unwrap_or(0),
                                        reg,
                                        slot_disp: slot_off,
                                        dirty,
                                    });
                                }
                            }
                        }
                    }
                }
                let body_start_offset = body.pos();
                if cache.has_dirty {
                    scratch.dirty_loop_indices.push(ctrl_stack.len());
                }
                ctrl_stack.push(A64CtrlFrame {
                    kind: A64CtrlKind::Loop {
                        body_start_offset,
                        loop_node_idx: idx,
                        bounded,
                        cache,
                        exit_wb_patches: Vec::new(),
                    },
                    end_patches: Vec::new(),
                    table_patches: Vec::new(),
                });
            }
            Opcode::If => {
                let hdr_info = scratch.nodes.get(idx).copied();
                let end_idx = hdr_info.map_or(0, |n| n.aux as usize);
                if hdr_info.is_some_and(|n| (n.elem_flags & FLAG_SCOPE_HAS_RESULT) != 0) {
                    let end_uc = scratch.nodes.get(end_idx).map_or(0, |n| n.use_count());
                    if end_uc > 0 {
                        let end_el = scratch.node_elem(end_idx);
                        let end_lu = scratch.eff_last_use(end_idx);
                        let end_spans = scratch.spans_barrier(end_idx, end_lu);
                        let res_home = alloc.alloc_home(end_el, end_lu, end_spans, scratch);
                        scratch.set_home(end_idx, res_home)?;
                    }
                }
                let false_jump_patch =
                    if let Some((cmp_idx, inverted)) = scratch.is_branch_fused(idx) {
                        let cf = unit_nodes
                            .get(cmp_idx)
                            .ok_or(AotError::UnsupportedGraph("missing fused cmp node"))?;
                        let ca_home = scratch.get_home(cf.in_a as usize, unit_nodes);
                        let cb_home = scratch.get_home(cf.in_b as usize, unit_nodes);
                        let cel = scratch.node_elem(cf.in_a as usize);
                        let true_cc = emit_a64_int_cmp(
                            &mut body,
                            cf.opcode,
                            cel,
                            ca_home,
                            cb_home,
                            spill_base_slot,
                        );
                        let false_cc = if inverted { true_cc } else { true_cc ^ 1 };
                        body.b_cond_placeholder(false_cc)
                    } else if let Some(r) = home_a.gpr_reg() {
                        body.cbz_placeholder(r)
                    } else {
                        a64_load_home_gpr(&mut body, X16, home_a, spill_base_slot);
                        body.cbz_placeholder(X16)
                    };
                ctrl_stack.push(A64CtrlFrame {
                    kind: A64CtrlKind::If {
                        end_node_idx: end_idx,
                        false_jump_patch,
                        else_end_patch: None,
                    },
                    end_patches: Vec::new(),
                    table_patches: Vec::new(),
                });
            }
            Opcode::Else => {
                let (end_node_idx, false_jump_patch) = {
                    let top = ctrl_stack
                        .last()
                        .ok_or(AotError::UnsupportedGraph("Else without open If"))?;
                    let A64CtrlKind::If {
                        end_node_idx,
                        false_jump_patch,
                        ..
                    } = top.kind
                    else {
                        return Err(AotError::UnsupportedGraph("Else without matching If"));
                    };
                    (end_node_idx, false_jump_patch)
                };
                if frame.in_b != 0 {
                    let res_home = scratch.get_home(end_node_idx, unit_nodes);
                    a64_move_home_to_home(&mut body, res_home, home_a, spill_base_slot);
                }
                let end_patch = body.b_placeholder();
                let else_body_pos = body.pos();
                body.patch_b_cond(false_jump_patch, else_body_pos)?;
                if let Some(top) = ctrl_stack.last_mut() {
                    if let A64CtrlKind::If {
                        ref mut else_end_patch,
                        ..
                    } = top.kind
                    {
                        *else_end_patch = Some(end_patch);
                    }
                }
            }
            Opcode::End => {
                if let Some(popped) = ctrl_stack.pop() {
                    let patch_ctrl_end = |body: &mut Arm64Asm,
                                          patches: &mut A64PatchLists,
                                          end_patches: Vec<(usize, bool)>,
                                          table_patches: Vec<(usize, usize)>,
                                          end_pos: usize|
                     -> Result<(), AotError> {
                        for (p, is_cond) in end_patches {
                            if is_cond {
                                body.patch_b_cond(p, end_pos)?;
                            } else {
                                body.patch_b(p, end_pos)?;
                            }
                        }
                        for (bt_idx, ent_idx) in table_patches {
                            if let Some(bt) = patches.br_tables.get_mut(bt_idx) {
                                if let Some(slot) = bt.entries.get_mut(ent_idx) {
                                    *slot = A64BrTableEntry::Resolved(end_pos);
                                }
                            }
                        }
                        Ok(())
                    };

                    match popped.kind {
                        A64CtrlKind::Block { end_node_idx } => {
                            if frame.in_b != 0 {
                                let res_home = scratch.get_home(end_node_idx, unit_nodes);
                                a64_move_home_to_home(&mut body, res_home, home_a, spill_base_slot);
                            }
                            let end_pos = body.pos();
                            patch_ctrl_end(
                                &mut body,
                                patches,
                                popped.end_patches,
                                popped.table_patches,
                                end_pos,
                            )?;
                        }
                        A64CtrlKind::Loop {
                            cache,
                            exit_wb_patches,
                            ..
                        } => {
                            if cache.has_dirty {
                                let _ = scratch.dirty_loop_indices.pop();
                            }
                            let prev_terminates = idx > 0
                                && unit_nodes.get(idx - 1).is_some_and(|pf| {
                                    matches!(
                                        pf.opcode,
                                        Opcode::Br
                                            | Opcode::BrTable
                                            | Opcode::Return
                                            | Opcode::SysExit
                                    )
                                });
                            let falls_to_parent_block_end =
                                ctrl_stack.last().is_some_and(|parent| {
                                    matches!(
                                        parent.kind,
                                        A64CtrlKind::Block { end_node_idx }
                                            if end_node_idx == idx.saturating_add(1)
                                                && unit_nodes
                                                    .get(end_node_idx)
                                                    .is_some_and(|ef| ef.in_b == 0)
                                    )
                                });
                            if exit_wb_patches.is_empty() {
                                if cache.has_dirty && !prev_terminates {
                                    for e in cache.as_slice() {
                                        if e.dirty {
                                            body.str_x_uoff(e.reg, SP, e.slot_disp.cast_unsigned());
                                        }
                                    }
                                }
                            } else if falls_to_parent_block_end {
                                let wb_pad_pos = body.pos();
                                for (p, is_cond) in exit_wb_patches {
                                    if is_cond {
                                        body.patch_b_cond(p, wb_pad_pos)?;
                                    } else {
                                        body.patch_b(p, wb_pad_pos)?;
                                    }
                                }
                                for e in cache.as_slice() {
                                    if e.dirty {
                                        body.str_x_uoff(e.reg, SP, e.slot_disp.cast_unsigned());
                                    }
                                }
                            } else {
                                let mut skip_pad_patch = None;
                                if !prev_terminates {
                                    if cache.has_dirty {
                                        for e in cache.as_slice() {
                                            if e.dirty {
                                                body.str_x_uoff(
                                                    e.reg,
                                                    SP,
                                                    e.slot_disp.cast_unsigned(),
                                                );
                                            }
                                        }
                                    }
                                    skip_pad_patch = Some(body.b_placeholder());
                                }
                                let wb_pad_pos = body.pos();
                                for (p, is_cond) in exit_wb_patches {
                                    if is_cond {
                                        body.patch_b_cond(p, wb_pad_pos)?;
                                    } else {
                                        body.patch_b(p, wb_pad_pos)?;
                                    }
                                }
                                for e in cache.as_slice() {
                                    if e.dirty {
                                        body.str_x_uoff(e.reg, SP, e.slot_disp.cast_unsigned());
                                    }
                                }
                                if let Some(parent) = ctrl_stack.last_mut() {
                                    let p = body.b_placeholder();
                                    parent.end_patches.push((p, false));
                                }
                                if let Some(sp) = skip_pad_patch {
                                    let after_pad = body.pos();
                                    body.patch_b(sp, after_pad)?;
                                }
                            }
                            for e in cache.as_slice() {
                                let slot = usize::from(e.slot);
                                if let Some(lh) = local_home.get_mut(slot) {
                                    *lh = ScLocalHome::Slot(e.slot_disp);
                                }
                                if let Some(ce) = local_cache_end.get_mut(slot) {
                                    *ce = u32::MAX;
                                }
                                alloc.free_gpr_mask |= 1u32 << e.reg;
                            }
                            let end_pos = body.pos();
                            patch_ctrl_end(
                                &mut body,
                                patches,
                                popped.end_patches,
                                popped.table_patches,
                                end_pos,
                            )?;
                        }
                        A64CtrlKind::If {
                            end_node_idx,
                            false_jump_patch,
                            else_end_patch,
                        } => {
                            if let Some(ep) = else_end_patch {
                                if frame.in_b != 0 {
                                    let res_home = scratch.get_home(end_node_idx, unit_nodes);
                                    a64_move_home_to_home(
                                        &mut body,
                                        res_home,
                                        home_a,
                                        spill_base_slot,
                                    );
                                }
                                let join_pos = body.pos();
                                body.patch_b(ep, join_pos)?;
                                patch_ctrl_end(
                                    &mut body,
                                    patches,
                                    popped.end_patches,
                                    popped.table_patches,
                                    join_pos,
                                )?;
                            } else {
                                let end_pos = body.pos();
                                body.patch_b_cond(false_jump_patch, end_pos)?;
                                patch_ctrl_end(
                                    &mut body,
                                    patches,
                                    popped.end_patches,
                                    popped.table_patches,
                                    end_pos,
                                )?;
                            }
                        }
                    }
                } else if func_mode {
                    // End of `Func`: emit return value move and epilogue into `body`.
                    if frame.in_b != 0 {
                        a64_load_home_gpr(&mut body, X0, home_a, spill_base_slot);
                    }
                    let epilogue_pos = body.pos();
                    for p in epilogue_patches.drain(..) {
                        body.patch_b(p, epilogue_pos)?;
                    }
                    let total_slots = spill_base_slot.saturating_add(alloc.next_spill_slot);
                    let frame_bytes = total_slots
                        .saturating_mul(8)
                        .div_ceil(16)
                        .saturating_mul(16);
                    let saved_regs: Vec<u8> = A64_CALLEE_SAVED_GPRS
                        .iter()
                        .copied()
                        .filter(|&r| (alloc.used_callee_saved_mask & (1u32 << r)) != 0)
                        .collect();
                    let needs_fp_lr = has_any_barrier || has_x87 || frame_bytes > 0;

                    body.add_sp(frame_bytes);
                    // Restore callee-saved GPRs in reverse pair order.
                    for chunk in saved_regs.chunks(2).rev() {
                        let r1 = chunk.first().copied().unwrap_or(XZR);
                        let r2 = chunk.get(1).copied().unwrap_or(XZR);
                        body.ldp_post(r1, r2, SP, 16);
                    }
                    if needs_fp_lr {
                        body.ldp_post(X29_FP, X30_LR, SP, 16);
                    }
                    body.mov_imm64(X16, u64::from(budget_delta_u32));
                    body.add_x(X27_BUDGET, X27_BUDGET, X16);
                    body.ret();
                } else {
                    return Err(AotError::UnsupportedGraph("End without open block"));
                }
            }
            Opcode::Br => {
                let depth = frame.in_a as usize;
                let pos = ctrl_stack
                    .len()
                    .checked_sub(1 + depth)
                    .ok_or(AotError::UnsupportedGraph("Br depth overflow"))?;
                let target_is_non_loop = ctrl_stack
                    .get(pos)
                    .is_some_and(|f| !matches!(f.kind, A64CtrlKind::Loop { .. }));
                let use_shared_wb = target_is_non_loop
                    && !a64_has_dirty_cache(&scratch.dirty_loop_indices, pos + 2)
                    && ctrl_stack.get(pos + 1).is_some_and(
                        |f| matches!(&f.kind, A64CtrlKind::Loop { cache, .. } if cache.has_dirty),
                    );
                if use_shared_wb {
                    let p = body.b_placeholder();
                    if let Some(A64CtrlFrame {
                        kind:
                            A64CtrlKind::Loop {
                                exit_wb_patches, ..
                            },
                        ..
                    }) = ctrl_stack.get_mut(pos + 1)
                    {
                        exit_wb_patches.push((p, false));
                    }
                } else {
                    emit_a64_loop_cache_writebacks(
                        &mut body,
                        &ctrl_stack,
                        &scratch.dirty_loop_indices,
                        pos + 1,
                    );
                    let target = ctrl_stack
                        .get_mut(pos)
                        .ok_or(AotError::UnsupportedGraph("Br target missing"))?;
                    match target.kind {
                        A64CtrlKind::Loop {
                            body_start_offset,
                            loop_node_idx,
                            bounded,
                            ..
                        } => {
                            let fuel_home = scratch.get_home(loop_node_idx, unit_nodes);
                            emit_a64_loop_backedge_jump(
                                &mut body,
                                body_start_offset,
                                fuel_home,
                                spill_base_slot,
                                bounded,
                            )?;
                        }
                        A64CtrlKind::Block { .. } | A64CtrlKind::If { .. } => {
                            let p = body.b_placeholder();
                            target.end_patches.push((p, false));
                        }
                    }
                }
            }
            Opcode::BrIf => {
                let depth = frame.in_b as usize;
                let pos = ctrl_stack
                    .len()
                    .checked_sub(1 + depth)
                    .ok_or(AotError::UnsupportedGraph("BrIf depth overflow"))?;

                let needs_wb = a64_has_dirty_cache(&scratch.dirty_loop_indices, pos + 1);
                let target_loop = match ctrl_stack.get(pos).map(|f| &f.kind) {
                    Some(A64CtrlKind::Loop {
                        body_start_offset,
                        loop_node_idx,
                        bounded,
                        ..
                    }) => Some((*body_start_offset, *loop_node_idx, *bounded)),
                    Some(A64CtrlKind::Block { .. } | A64CtrlKind::If { .. }) => None,
                    None => return Err(AotError::UnsupportedGraph("BrIf target missing")),
                };

                if let Some((cmp_idx, inverted)) = scratch.is_branch_fused(idx) {
                    let cf = unit_nodes
                        .get(cmp_idx)
                        .ok_or(AotError::UnsupportedGraph("missing fused cmp node"))?;
                    let ca_home = scratch.get_home(cf.in_a as usize, unit_nodes);
                    let cb_home = scratch.get_home(cf.in_b as usize, unit_nodes);
                    let cel = scratch.node_elem(cf.in_a as usize);
                    let cc = emit_a64_int_cmp(
                        &mut body,
                        cf.opcode,
                        cel,
                        ca_home,
                        cb_home,
                        spill_base_slot,
                    );
                    let true_cc = if inverted { cc ^ 1 } else { cc };
                    if let Some((body_start_offset, loop_node_idx, bounded)) = target_loop {
                        if bounded || needs_wb {
                            let skip_patch = body.b_cond_placeholder(true_cc ^ 1);
                            if needs_wb {
                                emit_a64_loop_cache_writebacks(
                                    &mut body,
                                    &ctrl_stack,
                                    &scratch.dirty_loop_indices,
                                    pos + 1,
                                );
                            }
                            let fuel_home = scratch.get_home(loop_node_idx, unit_nodes);
                            emit_a64_loop_backedge_jump(
                                &mut body,
                                body_start_offset,
                                fuel_home,
                                spill_base_slot,
                                bounded,
                            )?;
                            let after = body.pos();
                            body.patch_b_cond(skip_patch, after)?;
                        } else {
                            body.b_cond_to(true_cc, body_start_offset)?;
                        }
                    } else if needs_wb {
                        let use_shared_wb = !a64_has_dirty_cache(&scratch.dirty_loop_indices, pos + 2)
                            && ctrl_stack.get(pos + 1).is_some_and(
                                |f| matches!(&f.kind, A64CtrlKind::Loop { cache, .. } if cache.has_dirty),
                            );
                        if use_shared_wb {
                            let p = body.b_cond_placeholder(true_cc);
                            if let Some(A64CtrlFrame {
                                kind:
                                    A64CtrlKind::Loop {
                                        exit_wb_patches, ..
                                    },
                                ..
                            }) = ctrl_stack.get_mut(pos + 1)
                            {
                                exit_wb_patches.push((p, true));
                            }
                        } else {
                            let skip_patch = body.b_cond_placeholder(true_cc ^ 1);
                            emit_a64_loop_cache_writebacks(
                                &mut body,
                                &ctrl_stack,
                                &scratch.dirty_loop_indices,
                                pos + 1,
                            );
                            if let Some(target) = ctrl_stack.get_mut(pos) {
                                let p = body.b_placeholder();
                                target.end_patches.push((p, false));
                            }
                            let after = body.pos();
                            body.patch_b_cond(skip_patch, after)?;
                        }
                    } else if let Some(target) = ctrl_stack.get_mut(pos) {
                        let p = body.b_cond_placeholder(true_cc);
                        target.end_patches.push((p, true));
                    }
                } else {
                    let rc = if let Some(r) = home_a.gpr_reg() {
                        r
                    } else {
                        a64_load_home_gpr(&mut body, X16, home_a, spill_base_slot);
                        X16
                    };
                    if let Some((body_start_offset, loop_node_idx, bounded)) = target_loop {
                        if bounded || needs_wb {
                            let skip_patch = body.cbz_placeholder(rc);
                            if needs_wb {
                                emit_a64_loop_cache_writebacks(
                                    &mut body,
                                    &ctrl_stack,
                                    &scratch.dirty_loop_indices,
                                    pos + 1,
                                );
                            }
                            let fuel_home = scratch.get_home(loop_node_idx, unit_nodes);
                            emit_a64_loop_backedge_jump(
                                &mut body,
                                body_start_offset,
                                fuel_home,
                                spill_base_slot,
                                bounded,
                            )?;
                            let after = body.pos();
                            body.patch_b_cond(skip_patch, after)?;
                        } else {
                            let p = body.cbnz_placeholder(rc);
                            body.patch_b_cond(p, body_start_offset)?;
                        }
                    } else if needs_wb {
                        let use_shared_wb = !a64_has_dirty_cache(&scratch.dirty_loop_indices, pos + 2)
                            && ctrl_stack.get(pos + 1).is_some_and(
                                |f| matches!(&f.kind, A64CtrlKind::Loop { cache, .. } if cache.has_dirty),
                            );
                        if use_shared_wb {
                            let p = body.cbnz_placeholder(rc);
                            if let Some(A64CtrlFrame {
                                kind:
                                    A64CtrlKind::Loop {
                                        exit_wb_patches, ..
                                    },
                                ..
                            }) = ctrl_stack.get_mut(pos + 1)
                            {
                                exit_wb_patches.push((p, true));
                            }
                        } else {
                            let skip_patch = body.cbz_placeholder(rc);
                            emit_a64_loop_cache_writebacks(
                                &mut body,
                                &ctrl_stack,
                                &scratch.dirty_loop_indices,
                                pos + 1,
                            );
                            if let Some(target) = ctrl_stack.get_mut(pos) {
                                let p = body.b_placeholder();
                                target.end_patches.push((p, false));
                            }
                            let after = body.pos();
                            body.patch_b_cond(skip_patch, after)?;
                        }
                    } else if let Some(target) = ctrl_stack.get_mut(pos) {
                        let p = body.cbnz_placeholder(rc);
                        target.end_patches.push((p, true));
                    }
                }
            }
            Opcode::BrTable => {
                let br_table_id = frame.in_b as usize;
                let spec = tables
                    .br_tables
                    .get(br_table_id)
                    .ok_or(AotError::UnsupportedGraph("unknown BrTable id"))?;
                let sel_elem = scratch.node_elem(a_idx);
                a64_load_home_gpr(&mut body, X16, home_a, spill_base_slot);
                if sel_elem == ElemType::U8 {
                    body.and_low_bits(X16, X16, 8);
                }

                let case_count = spec.case_depths.len();
                if let Ok(c12) = u16::try_from(case_count) {
                    if c12 <= 4095 {
                        body.cmp_imm(X16, c12);
                    } else {
                        body.mov_imm64(X17, case_count as u64);
                        body.cmp_x(X16, X17);
                    }
                } else {
                    body.mov_imm64(X17, case_count as u64);
                    body.cmp_x(X16, X17);
                }

                // Out-of-range (unsigned >= case_count) -> default target.
                let def_pos = ctrl_stack
                    .len()
                    .checked_sub(1 + spec.default_depth)
                    .ok_or(AotError::UnsupportedGraph("BrTable default depth overflow"))?;
                let def_needs_wb = a64_has_dirty_cache(&scratch.dirty_loop_indices, def_pos + 1);
                let def_patch = body.b_cond_placeholder(CC_HS);
                let mut wb_trampolines: Vec<(usize, Option<usize>, Vec<usize>)> = Vec::new();
                if def_needs_wb {
                    wb_trampolines.push((def_pos, Some(def_patch), Vec::new()));
                } else {
                    let def_target = ctrl_stack
                        .get_mut(def_pos)
                        .ok_or(AotError::UnsupportedGraph("BrTable default target missing"))?;
                    match def_target.kind {
                        A64CtrlKind::Loop {
                            body_start_offset, ..
                        } => {
                            body.patch_b_cond(def_patch, body_start_offset)?;
                        }
                        A64CtrlKind::Block { .. } | A64CtrlKind::If { .. } => {
                            def_target.end_patches.push((def_patch, true));
                        }
                    }
                }

                // O(1) dispatch via `PF_R` rodata `i32` offset table (`target_vaddr - table_vaddr`):
                let adrp_pos = body.adrp_add_placeholder(X17);
                body.ldrsw_reg_lsl2(X16, X17, X16);
                body.add_x(X17, X17, X16);
                body.br(X17);

                let bt_idx = patches.br_tables.len();
                let mut entries = Vec::with_capacity(case_count);
                for (ent_idx, &depth) in spec.case_depths.iter().enumerate() {
                    let pos = ctrl_stack
                        .len()
                        .checked_sub(1 + depth)
                        .ok_or(AotError::UnsupportedGraph("BrTable case depth overflow"))?;
                    if a64_has_dirty_cache(&scratch.dirty_loop_indices, pos + 1) {
                        entries.push(A64BrTableEntry::Pending);
                        if wb_trampolines.len() <= 32 {
                            if let Some((_, _, ent_list)) =
                                wb_trampolines.iter_mut().find(|(p, _, _)| *p == pos)
                            {
                                ent_list.push(ent_idx);
                            } else {
                                wb_trampolines.push((pos, None, vec![ent_idx]));
                            }
                        } else {
                            wb_trampolines.push((pos, None, vec![ent_idx]));
                        }
                    } else {
                        let target = ctrl_stack
                            .get_mut(pos)
                            .ok_or(AotError::UnsupportedGraph("BrTable case target missing"))?;
                        match target.kind {
                            A64CtrlKind::Loop {
                                body_start_offset, ..
                            } => {
                                entries.push(A64BrTableEntry::Resolved(body_start_offset));
                            }
                            A64CtrlKind::Block { .. } | A64CtrlKind::If { .. } => {
                                entries.push(A64BrTableEntry::Pending);
                                target.table_patches.push((bt_idx, ent_idx));
                            }
                        }
                    }
                }
                patches
                    .br_tables
                    .push(A64PendingBrTable { adrp_pos, entries });

                // Emit deduplicated write-back trampolines after the unreachable `br x17`.
                for (pos, opt_def_patch, ent_indices) in wb_trampolines {
                    let tramp_pos = body.pos();
                    if let Some(dp) = opt_def_patch {
                        body.patch_b_cond(dp, tramp_pos)?;
                    }
                    if let Some(bt) = patches.br_tables.get_mut(bt_idx) {
                        for ent_idx in ent_indices {
                            if let Some(slot) = bt.entries.get_mut(ent_idx) {
                                *slot = A64BrTableEntry::Resolved(tramp_pos);
                            }
                        }
                    }
                    emit_a64_loop_cache_writebacks(
                        &mut body,
                        &ctrl_stack,
                        &scratch.dirty_loop_indices,
                        pos + 1,
                    );
                    let target = ctrl_stack.get_mut(pos).ok_or(AotError::UnsupportedGraph(
                        "BrTable trampoline target missing",
                    ))?;
                    match target.kind {
                        A64CtrlKind::Loop {
                            body_start_offset, ..
                        } => {
                            let bp = body.b_placeholder();
                            body.patch_b(bp, body_start_offset)?;
                        }
                        A64CtrlKind::Block { .. } | A64CtrlKind::If { .. } => {
                            let bp = body.b_placeholder();
                            target.end_patches.push((bp, false));
                        }
                    }
                }
            }
            Opcode::ConstDataLen => {
                if uc > 0 {
                    let seg = tables
                        .const_segs
                        .get(frame.in_a as usize)
                        .copied()
                        .ok_or(AotError::UnsupportedGraph("unknown ConstDataLen segment"))?;
                    let dst = alloc.alloc_home(ElemType::I64, eff_lu, spans_bar, scratch);
                    let dr = dst.gpr_reg().unwrap_or(X16);
                    body.mov_imm64(dr, u64::from(seg.len));
                    a64_store_gpr_home(&mut body, dst, dr, spill_base_slot);
                    scratch.set_home(idx, dst)?;
                }
            }
            Opcode::ConstDataLoad => {
                let seg = tables
                    .const_segs
                    .get(frame.in_a as usize)
                    .copied()
                    .ok_or(AotError::UnsupportedGraph("unknown ConstDataLoad segment"))?;
                let elem = frame.type_lane.elem;
                let elem_bytes: u64 = if elem == ElemType::I64 { 8 } else { 1 };
                let dst = if uc > 0 {
                    alloc.alloc_home(elem, eff_lu, spans_bar, scratch)
                } else {
                    ScHome::None
                };

                if u64::from(seg.len) < elem_bytes {
                    body.sys_exit_group(AOT_EXIT_GATHER_OOB as u32);
                } else {
                    let r_idx = if let Some(r) = home_b.gpr_reg() {
                        r
                    } else {
                        a64_load_home_gpr(&mut body, X16, home_b, spill_base_slot);
                        X16
                    };
                    if frame.proof_idx == 0 {
                        let max_valid = u64::from(seg.len) - elem_bytes;
                        if max_valid <= 4095 {
                            body.cmp_imm(r_idx, max_valid as u16);
                        } else {
                            body.mov_imm64(X17, max_valid);
                            body.cmp_x(r_idx, X17);
                        }
                        let oob_patch = body.b_cond_placeholder(CC_HI);
                        patches
                            .stub_patches
                            .push((oob_patch, A64StubKind::ExitOob71, true));
                    }
                    if uc > 0 {
                        let adrp_pos = body.adrp_add_placeholder(X17);
                        patches.const_data_patches.push((adrp_pos, seg.offset));
                        let dr = dst.gpr_reg().unwrap_or(X16);
                        if elem == ElemType::U8 {
                            body.ldrb_reg(dr, X17, r_idx);
                        } else {
                            body.ldr_x_reg(dr, X17, r_idx);
                        }
                        a64_store_gpr_home(&mut body, dst, dr, spill_base_slot);
                    }
                }
                scratch.set_home(idx, dst)?;
            }
            Opcode::RegionNew => {
                let slot = frame.in_a as usize;
                let decl = regions
                    .get(slot)
                    .and_then(|d| *d)
                    .ok_or(AotError::UnsupportedGraph("undeclared RegionNew slot"))?;
                a64_load_home_gpr(&mut body, X0, home_b, spill_base_slot);
                body.mov_imm64(X1, sc_region_off(slot, 0) as u64);
                body.movz(
                    X2,
                    if decl.elem.region_elem_bytes() == 8 {
                        3
                    } else {
                        0
                    },
                    0,
                );
                body.mov_imm64(X3, decl.min_len);
                body.mov_imm64(X4, decl.max_len);
                let bl_pos = body.bl_placeholder();
                patches
                    .stub_patches
                    .push((bl_pos, A64StubKind::RegionNew, false));
            }
            Opcode::RegionGrow => {
                let slot = frame.in_a as usize;
                let decl = regions
                    .get(slot)
                    .and_then(|d| *d)
                    .ok_or(AotError::UnsupportedGraph("undeclared RegionGrow slot"))?;
                a64_load_home_gpr(&mut body, X0, home_b, spill_base_slot);
                body.mov_imm64(X1, sc_region_off(slot, 0) as u64);
                body.movz(
                    X2,
                    if decl.elem.region_elem_bytes() == 8 {
                        3
                    } else {
                        0
                    },
                    0,
                );
                body.mov_imm64(X3, decl.max_len);
                alloc.expire_at(idx, scratch);
                let bl_pos = body.bl_placeholder();
                patches
                    .stub_patches
                    .push((bl_pos, A64StubKind::RegionGrow, false));
                if uc > 0 {
                    let dst = alloc.alloc_home(ElemType::I64, eff_lu, spans_bar, scratch);
                    a64_store_gpr_home(&mut body, dst, X0, spill_base_slot);
                    scratch.set_home(idx, dst)?;
                }
                continue;
            }
            Opcode::RegionLen => {
                if uc > 0 {
                    let slot = frame.in_a as usize;
                    let off_len = sc_region_off(slot, 8) as u32;
                    let dst = alloc.alloc_home(ElemType::I64, eff_lu, spans_bar, scratch);
                    let dr = dst.gpr_reg().unwrap_or(X16);
                    body.ldr_x_uoff(dr, X28_META, off_len);
                    a64_store_gpr_home(&mut body, dst, dr, spill_base_slot);
                    scratch.set_home(idx, dst)?;
                }
            }
            Opcode::RegionLoad => {
                let slot = frame.in_a as usize;
                let decl = regions
                    .get(slot)
                    .and_then(|d| *d)
                    .ok_or(AotError::UnsupportedGraph("undeclared RegionLoad slot"))?;
                let off_base = sc_region_off(slot, 0) as u32;
                let off_len = sc_region_off(slot, 8) as u32;
                let dst = if uc > 0 {
                    alloc.alloc_home(decl.elem, eff_lu, spans_bar, scratch)
                } else {
                    ScHome::None
                };

                let r_idx = if let Some(r) = home_b.gpr_reg() {
                    r
                } else {
                    a64_load_home_gpr(&mut body, X16, home_b, spill_base_slot);
                    X16
                };
                if frame.proof_idx == 0 {
                    body.ldr_x_uoff(X17, X28_META, off_len);
                    body.cmp_x(r_idx, X17);
                    let oob_patch = body.b_cond_placeholder(CC_HS);
                    patches
                        .stub_patches
                        .push((oob_patch, A64StubKind::ExitOob71, true));
                }
                if uc > 0 {
                    body.ldr_x_uoff(X17, X28_META, off_base);
                    if decl.elem == ElemType::F64 {
                        let dd = dst.xmm_reg().unwrap_or(0);
                        body.ldr_d_reg_lsl3(dd, X17, r_idx);
                        a64_store_fp_home(&mut body, dst, dd, spill_base_slot);
                    } else {
                        let dr = dst.gpr_reg().unwrap_or(X16);
                        if matches!(decl.elem, ElemType::U8 | ElemType::BoolMask) {
                            body.ldrb_reg(dr, X17, r_idx);
                        } else {
                            body.ldr_x_reg_lsl3(dr, X17, r_idx);
                        }
                        a64_store_gpr_home(&mut body, dst, dr, spill_base_slot);
                    }
                }
                scratch.set_home(idx, dst)?;
            }
            Opcode::RegionStore => {
                let slot = frame.in_a as usize;
                let decl = regions
                    .get(slot)
                    .and_then(|d| *d)
                    .ok_or(AotError::UnsupportedGraph("undeclared RegionStore slot"))?;
                let (idx_node, val_node) = frame.decode_u16_pair();
                let idx_home = scratch.get_home(idx_node as usize, unit_nodes);
                let val_home = scratch.get_home(val_node as usize, unit_nodes);
                let off_base = sc_region_off(slot, 0) as u32;
                let off_len = sc_region_off(slot, 8) as u32;

                let r_idx = if let Some(r) = idx_home.gpr_reg() {
                    r
                } else {
                    a64_load_home_gpr(&mut body, X15, idx_home, spill_base_slot);
                    X15
                };
                if frame.proof_idx == 0 {
                    body.ldr_x_uoff(X17, X28_META, off_len);
                    body.cmp_x(r_idx, X17);
                    let oob_patch = body.b_cond_placeholder(CC_HS);
                    patches
                        .stub_patches
                        .push((oob_patch, A64StubKind::ExitOob71, true));
                }
                body.ldr_x_uoff(X17, X28_META, off_base);
                if decl.elem == ElemType::F64 {
                    let dv = if let Some(d) = val_home.xmm_reg() {
                        d
                    } else {
                        a64_load_home_fp(&mut body, 0, val_home, spill_base_slot);
                        0
                    };
                    body.str_d_reg_lsl3(dv, X17, r_idx);
                } else {
                    let rv = if let Some(r) = val_home.gpr_reg() {
                        r
                    } else {
                        a64_load_home_gpr(&mut body, X16, val_home, spill_base_slot);
                        X16
                    };
                    if matches!(decl.elem, ElemType::U8 | ElemType::BoolMask) {
                        body.strb_reg(rv, X17, r_idx);
                    } else {
                        body.str_x_reg_lsl3(rv, X17, r_idx);
                    }
                }
            }
            Opcode::RegionFree | Opcode::RegionDrop => {
                let slot = frame.in_a as usize;
                body.mov_imm64(X0, sc_region_off(slot, 0) as u64);
                let bl_pos = body.bl_placeholder();
                patches
                    .stub_patches
                    .push((bl_pos, A64StubKind::RegionFree, false));
            }
            Opcode::RegionLease | Opcode::RegionEndLease => {}
            Opcode::RegionMove => {
                emit_a64_region_move(&mut body, frame.in_a as usize, frame.in_b as usize);
            }
            Opcode::Return => {
                if frame.in_a != 0 {
                    a64_load_home_gpr(&mut body, X0, home_a, spill_base_slot);
                }
                epilogue_patches.push(body.b_placeholder());
            }
            Opcode::CallArg => {
                pending_call_args = Some((frame.in_a, frame.in_b));
            }
            Opcode::Call => {
                let target_id = frame.in_a as usize;
                let callee_sig = func_sigs
                    .get(target_id)
                    .copied()
                    .flatten()
                    .ok_or(AotError::UnsupportedGraph("unknown callee FuncSig"))?;
                let (arg0_raw, arg1_raw) = frame.decode_u16_pair();
                let sentinel = u32::from(CALL_ARG_SENTINEL);
                let mut arg_homes: [Option<ScHome>; 4] = [None; 4];
                if arg0_raw != sentinel {
                    arg_homes[0] = Some(scratch.get_home(arg0_raw as usize, unit_nodes));
                }
                if arg1_raw != sentinel {
                    arg_homes[1] = Some(scratch.get_home(arg1_raw as usize, unit_nodes));
                }
                if let Some((raw_a, raw_b)) = pending_call_args.take() {
                    arg_homes[2] = Some(scratch.get_home(raw_a as usize, unit_nodes));
                    if raw_b != sentinel {
                        arg_homes[3] = Some(scratch.get_home(raw_b as usize, unit_nodes));
                    }
                }
                let mut gpr_moves: [(u8, u8); 4] = [(0, 0); 4];
                let mut gm_len = 0usize;
                for (i, opt_h) in arg_homes.iter().enumerate() {
                    if let (Some(&dst_arg), Some(h)) = (A64_ARG_GPRS.get(i), *opt_h) {
                        if let Some(src_r) = h.gpr_reg() {
                            if let Some(slot) = gpr_moves.get_mut(gm_len) {
                                *slot = (dst_arg, src_r);
                                gm_len += 1;
                            }
                        }
                    }
                }
                if let Some(slice) = gpr_moves.get(..gm_len) {
                    emit_parallel_gpr_moves_a64(&mut body, slice);
                }
                for (i, opt_h) in arg_homes.iter().enumerate() {
                    if let (Some(&dst_arg), Some(h)) = (A64_ARG_GPRS.get(i), *opt_h) {
                        if h.gpr_reg().is_none() {
                            a64_load_home_gpr(&mut body, dst_arg, h, spill_base_slot);
                        }
                    }
                }

                alloc.expire_at(idx, scratch);
                let bl_pos = body.bl_placeholder();
                patches.call_patches.push((bl_pos, target_id));

                if let Some(ret_elem) = callee_sig.ret_elem {
                    if uc > 0 {
                        let dst = alloc.alloc_home(ret_elem, eff_lu, spans_bar, scratch);
                        a64_store_gpr_home(&mut body, dst, X0, spill_base_slot);
                        scratch.set_home(idx, dst)?;
                    }
                }
                continue;
            }
            Opcode::CallIndirect => {
                let (table_id, index_node) = frame.decode_in_a_u16_pair();
                let table = tables
                    .call_tables
                    .get(table_id as usize)
                    .ok_or(AotError::UnsupportedGraph("unknown CallIndirect table"))?;
                let idx_home = scratch.get_home(index_node as usize, unit_nodes);
                let (arg0_raw, arg1_raw) = frame.decode_u16_pair();
                let sentinel = u32::from(CALL_ARG_SENTINEL);
                let mut arg_homes: [Option<ScHome>; 4] = [None; 4];
                if arg0_raw != sentinel {
                    arg_homes[0] = Some(scratch.get_home(arg0_raw as usize, unit_nodes));
                }
                if arg1_raw != sentinel {
                    arg_homes[1] = Some(scratch.get_home(arg1_raw as usize, unit_nodes));
                }
                if let Some((raw_a, raw_b)) = pending_call_args.take() {
                    arg_homes[2] = Some(scratch.get_home(raw_a as usize, unit_nodes));
                    if raw_b != sentinel {
                        arg_homes[3] = Some(scratch.get_home(raw_b as usize, unit_nodes));
                    }
                }

                // Bounds check index BEFORE touching `x0..x3`, compute target function address into `x15`.
                a64_load_home_gpr(&mut body, X16, idx_home, spill_base_slot);
                let entry_count = table.func_ids.len() as u64;
                if entry_count <= 4095 {
                    body.cmp_imm(X16, entry_count as u16);
                } else {
                    body.mov_imm64(X17, entry_count);
                    body.cmp_x(X16, X17);
                }
                body.b_cond_insns(CC_LO, 4);
                body.sys_exit_group(AOT_EXIT_INDIRECT_CALL_OOB as u32);

                let adrp_pos = body.adrp_add_placeholder(X15);
                patches
                    .call_table_patches
                    .push((adrp_pos, table_id as usize));
                body.ldrsw_reg_lsl2(X16, X15, X16);
                body.add_x(X15, X15, X16);

                // Materialize args into `x0..x3` (never touches `x15`).
                let mut gpr_moves: [(u8, u8); 4] = [(0, 0); 4];
                let mut gm_len = 0usize;
                for (i, opt_h) in arg_homes.iter().enumerate() {
                    if let (Some(&dst_arg), Some(h)) = (A64_ARG_GPRS.get(i), *opt_h) {
                        if let Some(src_r) = h.gpr_reg() {
                            if let Some(slot) = gpr_moves.get_mut(gm_len) {
                                *slot = (dst_arg, src_r);
                                gm_len += 1;
                            }
                        }
                    }
                }
                if let Some(slice) = gpr_moves.get(..gm_len) {
                    emit_parallel_gpr_moves_a64(&mut body, slice);
                }
                for (i, opt_h) in arg_homes.iter().enumerate() {
                    if let (Some(&dst_arg), Some(h)) = (A64_ARG_GPRS.get(i), *opt_h) {
                        if h.gpr_reg().is_none() {
                            a64_load_home_gpr(&mut body, dst_arg, h, spill_base_slot);
                        }
                    }
                }

                alloc.expire_at(idx, scratch);
                body.blr(X15);

                if let Some(ret_elem) = table.sig.ret_elem {
                    if uc > 0 {
                        let dst = alloc.alloc_home(ret_elem, eff_lu, spans_bar, scratch);
                        a64_store_gpr_home(&mut body, dst, X0, spill_base_slot);
                        scratch.set_home(idx, dst)?;
                    }
                }
                continue;
            }
            Opcode::SysArgc => {
                emit_a64_sys_argc(&mut body);
                alloc.expire_at(idx, scratch);
                if uc > 0 {
                    let dst = alloc.alloc_home(ElemType::I64, eff_lu, spans_bar, scratch);
                    a64_store_gpr_home(&mut body, dst, X0, spill_base_slot);
                    scratch.set_home(idx, dst)?;
                }
                continue;
            }
            Opcode::SysArgv => {
                let (arg_idx_node, dst_slot) = frame.decode_in_a_u16_pair();
                let (dst_off_node, max_len_node) = frame.decode_u16_pair();
                let arg_idx_home = scratch.get_home(arg_idx_node as usize, unit_nodes);
                let dst_off_home = scratch.get_home(dst_off_node as usize, unit_nodes);
                let max_len_home = scratch.get_home(max_len_node as usize, unit_nodes);
                emit_a64_sys_argv(
                    &mut body,
                    dst_slot as usize,
                    arg_idx_home,
                    dst_off_home,
                    max_len_home,
                    spill_base_slot,
                )?;
                alloc.expire_at(idx, scratch);
                if uc > 0 {
                    let dst = alloc.alloc_home(ElemType::I64, eff_lu, spans_bar, scratch);
                    a64_store_gpr_home(&mut body, dst, X0, spill_base_slot);
                    scratch.set_home(idx, dst)?;
                }
                continue;
            }
            Opcode::SysOpenAt => {
                let Some((raw_a, raw_b)) = pending_call_args.take() else {
                    return Err(AotError::UnsupportedGraph(
                        "SysOpenAt missing preceding CallArg",
                    ));
                };
                let path_off_home = scratch.get_home((raw_a & 0xFFFF) as usize, unit_nodes);
                let path_len_home = scratch.get_home((raw_a >> 16) as usize, unit_nodes);
                let flags_home = scratch.get_home((raw_b & 0xFFFF) as usize, unit_nodes);
                let mode_home = scratch.get_home((raw_b >> 16) as usize, unit_nodes);
                emit_a64_sys_openat(
                    &mut body,
                    program.capability_mask,
                    frame.in_b as usize,
                    home_a,
                    path_off_home,
                    path_len_home,
                    flags_home,
                    mode_home,
                    spill_base_slot,
                )?;
                alloc.expire_at(idx, scratch);
                if uc > 0 {
                    let dst = alloc.alloc_home(ElemType::I64, eff_lu, spans_bar, scratch);
                    a64_store_gpr_home(&mut body, dst, X0, spill_base_slot);
                    scratch.set_home(idx, dst)?;
                }
                continue;
            }
            Opcode::SysRead => {
                let (fd_node, dst_slot) = frame.decode_in_a_u16_pair();
                let (dst_off_node, len_node) = frame.decode_u16_pair();
                let fd_home = scratch.get_home(fd_node as usize, unit_nodes);
                let dst_off_home = scratch.get_home(dst_off_node as usize, unit_nodes);
                let len_home = scratch.get_home(len_node as usize, unit_nodes);
                a64_load_home_gpr(&mut body, X16, fd_home, spill_base_slot);
                body.str_x_uoff(X16, X28_META, A64_SYS_ARG0_OFF);
                a64_load_home_gpr(&mut body, X16, dst_off_home, spill_base_slot);
                body.str_x_uoff(X16, X28_META, A64_SYS_ARG1_OFF);
                a64_load_home_gpr(&mut body, X16, len_home, spill_base_slot);
                body.str_x_uoff(X16, X28_META, A64_SYS_ARG2_OFF);
                if func_mode {
                    body.mov_imm64(X16, sc_region_off(dst_slot as usize, 0) as u64);
                    body.str_x_uoff(X16, X28_META, A64_SYS_ARG3_OFF);
                    let bl_pos = body.bl_placeholder();
                    patches
                        .stub_patches
                        .push((bl_pos, A64StubKind::SysRead, false));
                } else {
                    emit_a64_sys_read_body(
                        &mut body,
                        program.capability_mask,
                        flags.needs_vfd_table,
                        flags.has_epoll_create,
                        Some(dst_slot as usize),
                        patches,
                    )?;
                }
                alloc.expire_at(idx, scratch);
                if uc > 0 {
                    let dst = alloc.alloc_home(ElemType::I64, eff_lu, spans_bar, scratch);
                    a64_store_gpr_home(&mut body, dst, X0, spill_base_slot);
                    scratch.set_home(idx, dst)?;
                }
                continue;
            }
            Opcode::SysWrite => {
                let (fd_node, src_slot) = frame.decode_in_a_u16_pair();
                let (src_off_node, len_node) = frame.decode_u16_pair();
                let fd_home = scratch.get_home(fd_node as usize, unit_nodes);
                let src_off_home = scratch.get_home(src_off_node as usize, unit_nodes);
                let len_home = scratch.get_home(len_node as usize, unit_nodes);
                a64_load_home_gpr(&mut body, X16, fd_home, spill_base_slot);
                body.str_x_uoff(X16, X28_META, A64_SYS_ARG0_OFF);
                a64_load_home_gpr(&mut body, X16, src_off_home, spill_base_slot);
                body.str_x_uoff(X16, X28_META, A64_SYS_ARG1_OFF);
                a64_load_home_gpr(&mut body, X16, len_home, spill_base_slot);
                body.str_x_uoff(X16, X28_META, A64_SYS_ARG2_OFF);
                if func_mode {
                    body.mov_imm64(X16, sc_region_off(src_slot as usize, 0) as u64);
                    body.str_x_uoff(X16, X28_META, A64_SYS_ARG3_OFF);
                    let bl_pos = body.bl_placeholder();
                    patches
                        .stub_patches
                        .push((bl_pos, A64StubKind::SysWrite, false));
                } else {
                    emit_a64_sys_write_body(
                        &mut body,
                        program.capability_mask,
                        flags.needs_vfd_table,
                        flags.has_epoll_create,
                        Some(src_slot as usize),
                        patches,
                    )?;
                }
                alloc.expire_at(idx, scratch);
                if uc > 0 {
                    let dst = alloc.alloc_home(ElemType::I64, eff_lu, spans_bar, scratch);
                    a64_store_gpr_home(&mut body, dst, X0, spill_base_slot);
                    scratch.set_home(idx, dst)?;
                }
                continue;
            }
            Opcode::SysClose => {
                a64_load_home_gpr(&mut body, X0, home_a, spill_base_slot);
                if func_mode {
                    let bl_pos = body.bl_placeholder();
                    patches
                        .stub_patches
                        .push((bl_pos, A64StubKind::SysClose, false));
                } else {
                    emit_a64_sys_close_body(
                        &mut body,
                        flags.needs_vfd_table,
                        flags.has_epoll_create,
                        flags.has_chan_bind_eventfd,
                        &tables.chans,
                        patches,
                    )?;
                }
                alloc.expire_at(idx, scratch);
                if uc > 0 {
                    let dst = alloc.alloc_home(ElemType::I64, eff_lu, spans_bar, scratch);
                    a64_store_gpr_home(&mut body, dst, X0, spill_base_slot);
                    scratch.set_home(idx, dst)?;
                }
                continue;
            }
            Opcode::SysStat => {
                let sentinel = u32::from(CALL_ARG_SENTINEL);
                let (fd_or_dirfd_node, path_slot_raw) = frame.decode_in_a_u16_pair();
                let (out_slot, out_off_node) = frame.decode_u16_pair();
                let fd_or_dirfd_home = scratch.get_home(fd_or_dirfd_node as usize, unit_nodes);
                let out_off_home = scratch.get_home(out_off_node as usize, unit_nodes);
                let path_slot_opt = if path_slot_raw == sentinel {
                    None
                } else {
                    Some(path_slot_raw as usize)
                };
                let (path_off_home, path_len_home, flags_home) =
                    if let Some((raw_a, raw_b)) = pending_call_args.take() {
                        let p_off = raw_a & 0xFFFF;
                        let p_len = raw_a >> 16;
                        (
                            if p_off == sentinel {
                                None
                            } else {
                                Some(scratch.get_home(p_off as usize, unit_nodes))
                            },
                            if p_len == sentinel {
                                None
                            } else {
                                Some(scratch.get_home(p_len as usize, unit_nodes))
                            },
                            if raw_b == sentinel {
                                None
                            } else {
                                Some(scratch.get_home(raw_b as usize, unit_nodes))
                            },
                        )
                    } else {
                        (None, None, None)
                    };
                emit_a64_sys_stat(
                    &mut body,
                    flags.needs_vfd_table,
                    fd_or_dirfd_home,
                    path_slot_opt,
                    path_off_home,
                    path_len_home,
                    flags_home,
                    out_slot as usize,
                    out_off_home,
                    spill_base_slot,
                )?;
                alloc.expire_at(idx, scratch);
                if uc > 0 {
                    let dst = alloc.alloc_home(ElemType::I64, eff_lu, spans_bar, scratch);
                    a64_store_gpr_home(&mut body, dst, X0, spill_base_slot);
                    scratch.set_home(idx, dst)?;
                }
                continue;
            }
            Opcode::SysClockGettime => {
                emit_a64_sys_clock_gettime(&mut body, home_a, spill_base_slot)?;
                alloc.expire_at(idx, scratch);
                if uc > 0 {
                    let dst = alloc.alloc_home(ElemType::I64, eff_lu, spans_bar, scratch);
                    a64_store_gpr_home(&mut body, dst, X0, spill_base_slot);
                    scratch.set_home(idx, dst)?;
                }
                continue;
            }
            Opcode::SysExit => {
                emit_a64_sys_exit_clamped(
                    &mut body,
                    home_a,
                    spill_base_slot,
                    flags.has_epoll_create,
                    patches,
                );
                alloc.expire_at(idx, scratch);
                continue;
            }
            Opcode::SysSocket => {
                let (domain_node, type_node) = frame.decode_in_a_u16_pair();
                let domain_home = scratch.get_home(domain_node as usize, unit_nodes);
                let type_home = scratch.get_home(type_node as usize, unit_nodes);
                emit_a64_sys_socket(&mut body, domain_home, type_home, home_b, spill_base_slot)?;
                alloc.expire_at(idx, scratch);
                if uc > 0 {
                    let dst = alloc.alloc_home(ElemType::I64, eff_lu, spans_bar, scratch);
                    a64_store_gpr_home(&mut body, dst, X0, spill_base_slot);
                    scratch.set_home(idx, dst)?;
                }
                continue;
            }
            Opcode::SysSetsockopt => {
                let (fd_node, opt_kind_node) = frame.decode_in_a_u16_pair();
                let fd_home = scratch.get_home(fd_node as usize, unit_nodes);
                let opt_kind_home = scratch.get_home(opt_kind_node as usize, unit_nodes);
                a64_load_home_gpr(&mut body, X16, fd_home, spill_base_slot);
                body.str_x_uoff(X16, X28_META, A64_SYS_ARG0_OFF);
                a64_load_home_gpr(&mut body, X16, opt_kind_home, spill_base_slot);
                body.str_x_uoff(X16, X28_META, A64_SYS_ARG1_OFF);
                a64_load_home_gpr(&mut body, X16, home_b, spill_base_slot);
                body.str_x_uoff(X16, X28_META, A64_SYS_ARG2_OFF);
                if func_mode {
                    let bl_pos = body.bl_placeholder();
                    patches
                        .stub_patches
                        .push((bl_pos, A64StubKind::SysSetsockopt, false));
                } else {
                    emit_a64_sys_setsockopt_body(&mut body, flags.needs_vfd_table)?;
                }
                alloc.expire_at(idx, scratch);
                if uc > 0 {
                    let dst = alloc.alloc_home(ElemType::I64, eff_lu, spans_bar, scratch);
                    a64_store_gpr_home(&mut body, dst, X0, spill_base_slot);
                    scratch.set_home(idx, dst)?;
                }
                continue;
            }
            Opcode::SysBind | Opcode::SysConnect => {
                let (fd_node, addr_slot) = frame.decode_in_a_u16_pair();
                let (addr_off_node, addr_len_node) = frame.decode_u16_pair();
                let fd_home = scratch.get_home(fd_node as usize, unit_nodes);
                let addr_off_home = scratch.get_home(addr_off_node as usize, unit_nodes);
                let addr_len_home = scratch.get_home(addr_len_node as usize, unit_nodes);
                emit_a64_sys_bind_or_connect(
                    &mut body,
                    frame.opcode == Opcode::SysConnect,
                    flags.needs_vfd_table,
                    addr_slot as usize,
                    fd_home,
                    addr_off_home,
                    addr_len_home,
                    spill_base_slot,
                )?;
                alloc.expire_at(idx, scratch);
                if uc > 0 {
                    let dst = alloc.alloc_home(ElemType::I64, eff_lu, spans_bar, scratch);
                    a64_store_gpr_home(&mut body, dst, X0, spill_base_slot);
                    scratch.set_home(idx, dst)?;
                }
                continue;
            }
            Opcode::SysListen => {
                emit_a64_sys_listen(
                    &mut body,
                    flags.needs_vfd_table,
                    home_a,
                    home_b,
                    spill_base_slot,
                )?;
                alloc.expire_at(idx, scratch);
                if uc > 0 {
                    let dst = alloc.alloc_home(ElemType::I64, eff_lu, spans_bar, scratch);
                    a64_store_gpr_home(&mut body, dst, X0, spill_base_slot);
                    scratch.set_home(idx, dst)?;
                }
                continue;
            }
            Opcode::SysAccept => {
                let sentinel = u32::from(CALL_ARG_SENTINEL);
                let (fd_node, addr_slot_raw) = frame.decode_in_a_u16_pair();
                let (addr_off_node, flags_node) = frame.decode_u16_pair();
                let fd_home = scratch.get_home(fd_node as usize, unit_nodes);
                let flags_home = scratch.get_home(flags_node as usize, unit_nodes);
                let (addr_slot_opt, addr_off_home) = if addr_slot_raw == sentinel {
                    (None, None)
                } else {
                    (
                        Some(addr_slot_raw as usize),
                        Some(scratch.get_home(addr_off_node as usize, unit_nodes)),
                    )
                };
                emit_a64_sys_accept(
                    &mut body,
                    fd_home,
                    addr_slot_opt,
                    addr_off_home,
                    flags_home,
                    spill_base_slot,
                )?;
                alloc.expire_at(idx, scratch);
                if uc > 0 {
                    let dst = alloc.alloc_home(ElemType::I64, eff_lu, spans_bar, scratch);
                    a64_store_gpr_home(&mut body, dst, X0, spill_base_slot);
                    scratch.set_home(idx, dst)?;
                }
                continue;
            }
            Opcode::SysGetsockname => {
                let (fd_node, addr_slot) = frame.decode_in_a_u16_pair();
                let (addr_off_node, max_len_node) = frame.decode_u16_pair();
                let fd_home = scratch.get_home(fd_node as usize, unit_nodes);
                let addr_off_home = scratch.get_home(addr_off_node as usize, unit_nodes);
                let max_len_home = scratch.get_home(max_len_node as usize, unit_nodes);
                emit_a64_sys_getsockname(
                    &mut body,
                    flags.needs_vfd_table,
                    addr_slot as usize,
                    fd_home,
                    addr_off_home,
                    max_len_home,
                    spill_base_slot,
                )?;
                alloc.expire_at(idx, scratch);
                if uc > 0 {
                    let dst = alloc.alloc_home(ElemType::I64, eff_lu, spans_bar, scratch);
                    a64_store_gpr_home(&mut body, dst, X0, spill_base_slot);
                    scratch.set_home(idx, dst)?;
                }
                continue;
            }
            Opcode::SysSendTo | Opcode::SysRecvFrom => {
                let sentinel = u32::from(CALL_ARG_SENTINEL);
                let Some((raw_a, raw_b)) = pending_call_args.take() else {
                    return Err(AotError::UnsupportedGraph(
                        "SysSendTo/SysRecvFrom missing preceding CallArg",
                    ));
                };
                let addr_slot_raw = raw_a & 0xFFFF;
                let addr_off_node = raw_a >> 16;
                let addr_len_node = raw_b;
                let (fd_node, buf_slot) = frame.decode_in_a_u16_pair();
                let (buf_off_node, buf_len_node) = frame.decode_u16_pair();
                let fd_home = scratch.get_home(fd_node as usize, unit_nodes);
                let buf_off_home = scratch.get_home(buf_off_node as usize, unit_nodes);
                let buf_len_home = scratch.get_home(buf_len_node as usize, unit_nodes);
                let (addr_slot_opt, addr_off_home, addr_len_home) = if addr_slot_raw == sentinel {
                    (None, None, None)
                } else {
                    (
                        Some(addr_slot_raw as usize),
                        Some(scratch.get_home(addr_off_node as usize, unit_nodes)),
                        Some(scratch.get_home(addr_len_node as usize, unit_nodes)),
                    )
                };
                emit_a64_sys_sendto_or_recvfrom(
                    &mut body,
                    frame.opcode == Opcode::SysSendTo,
                    flags.needs_vfd_table,
                    flags.has_epoll_create,
                    buf_slot as usize,
                    fd_home,
                    buf_off_home,
                    buf_len_home,
                    addr_slot_opt,
                    addr_off_home,
                    addr_len_home,
                    spill_base_slot,
                    patches,
                )?;
                alloc.expire_at(idx, scratch);
                if uc > 0 {
                    let dst = alloc.alloc_home(ElemType::I64, eff_lu, spans_bar, scratch);
                    a64_store_gpr_home(&mut body, dst, X0, spill_base_slot);
                    scratch.set_home(idx, dst)?;
                }
                continue;
            }
            Opcode::SysEpollCreate => {
                emit_a64_sys_epoll_create(&mut body, home_a, spill_base_slot, patches)?;
                alloc.expire_at(idx, scratch);
                if uc > 0 {
                    let dst = alloc.alloc_home(ElemType::I64, eff_lu, spans_bar, scratch);
                    a64_store_gpr_home(&mut body, dst, X0, spill_base_slot);
                    scratch.set_home(idx, dst)?;
                }
                continue;
            }
            Opcode::SysEpollCtl => {
                let Some((events_node, token_node)) = pending_call_args.take() else {
                    return Err(AotError::UnsupportedGraph(
                        "SysEpollCtl missing preceding CallArg",
                    ));
                };
                let (epfd_node, op_node) = frame.decode_in_a_u16_pair();
                let epfd_home = scratch.get_home(epfd_node as usize, unit_nodes);
                let op_home = scratch.get_home(op_node as usize, unit_nodes);
                let events_home = scratch.get_home(events_node as usize, unit_nodes);
                let token_home = scratch.get_home(token_node as usize, unit_nodes);
                a64_load_home_gpr(&mut body, X16, epfd_home, spill_base_slot);
                body.str_x_uoff(X16, X28_META, A64_SYS_ARG0_OFF);
                a64_load_home_gpr(&mut body, X16, op_home, spill_base_slot);
                body.str_x_uoff(X16, X28_META, A64_SYS_ARG1_OFF);
                a64_load_home_gpr(&mut body, X16, home_b, spill_base_slot);
                body.str_x_uoff(X16, X28_META, A64_SYS_ARG2_OFF);
                a64_load_home_gpr(&mut body, X16, events_home, spill_base_slot);
                body.str_x_uoff(X16, X28_META, A64_SYS_ARG3_OFF);
                a64_load_home_gpr(&mut body, X16, token_home, spill_base_slot);
                body.str_x_uoff(X16, X28_META, A64_SYS_ARG4_OFF);
                if func_mode {
                    let bl_pos = body.bl_placeholder();
                    patches
                        .stub_patches
                        .push((bl_pos, A64StubKind::SysEpollCtl, false));
                } else {
                    emit_a64_sys_epoll_ctl_body(
                        &mut body,
                        flags.needs_vfd_table,
                        flags.has_epoll_create,
                        patches,
                    )?;
                }
                alloc.expire_at(idx, scratch);
                if uc > 0 {
                    let dst = alloc.alloc_home(ElemType::I64, eff_lu, spans_bar, scratch);
                    a64_store_gpr_home(&mut body, dst, X0, spill_base_slot);
                    scratch.set_home(idx, dst)?;
                }
                continue;
            }
            Opcode::SysEpollWait => {
                let Some((max_events_node, timeout_ms_node)) = pending_call_args.take() else {
                    return Err(AotError::UnsupportedGraph(
                        "SysEpollWait missing preceding CallArg",
                    ));
                };
                let (epfd_node, out_slot) = frame.decode_in_a_u16_pair();
                let epfd_home = scratch.get_home(epfd_node as usize, unit_nodes);
                let max_events_home = scratch.get_home(max_events_node as usize, unit_nodes);
                let timeout_ms_home = scratch.get_home(timeout_ms_node as usize, unit_nodes);
                emit_a64_sys_epoll_wait(
                    &mut body,
                    flags.needs_vfd_table,
                    flags.has_epoll_create,
                    out_slot as usize,
                    epfd_home,
                    home_b,
                    max_events_home,
                    timeout_ms_home,
                    spill_base_slot,
                    patches,
                )?;
                alloc.expire_at(idx, scratch);
                if uc > 0 {
                    let dst = alloc.alloc_home(ElemType::I64, eff_lu, spans_bar, scratch);
                    a64_store_gpr_home(&mut body, dst, X0, spill_base_slot);
                    scratch.set_home(idx, dst)?;
                }
                continue;
            }
            Opcode::ChanSend | Opcode::ChanTrySend => {
                let chan = tables.chans.get(a_idx).copied().flatten().ok_or(
                    AotError::UnsupportedGraph("ChanSend/ChanTrySend unknown channel"),
                )?;
                let is_blocking = frame.opcode == Opcode::ChanSend;
                if func_mode && chan.kind == ChanKind::Region {
                    body.mov_imm64(X0, chan.byte_offset);
                    body.mov_imm64(X1, sc_region_off(b_idx, 0) as u64);
                    let bl_pos = body.bl_placeholder();
                    patches.stub_patches.push((
                        bl_pos,
                        if is_blocking {
                            A64StubKind::ChanSendRegion
                        } else {
                            A64StubKind::ChanTrySendRegion
                        },
                        false,
                    ));
                } else {
                    emit_a64_chan_send_or_trysend(
                        &mut body,
                        chan,
                        is_blocking,
                        home_b,
                        b_idx,
                        spill_base_slot,
                    )?;
                }
                alloc.expire_at(idx, scratch);
                if uc > 0 {
                    let dst = alloc.alloc_home(ElemType::I64, eff_lu, spans_bar, scratch);
                    a64_store_gpr_home(&mut body, dst, X0, spill_base_slot);
                    scratch.set_home(idx, dst)?;
                }
                continue;
            }
            Opcode::ChanRecv | Opcode::ChanTryRecv => {
                let chan = tables.chans.get(a_idx).copied().flatten().ok_or(
                    AotError::UnsupportedGraph("ChanRecv/ChanTryRecv unknown channel"),
                )?;
                let is_blocking = frame.opcode == Opcode::ChanRecv;
                if func_mode && chan.kind == ChanKind::Region {
                    body.mov_imm64(X0, chan.byte_offset);
                    body.mov_imm64(X1, sc_region_off(b_idx, 0) as u64);
                    let bl_pos = body.bl_placeholder();
                    patches.stub_patches.push((
                        bl_pos,
                        if is_blocking {
                            A64StubKind::ChanRecvRegion
                        } else {
                            A64StubKind::ChanTryRecvRegion
                        },
                        false,
                    ));
                } else {
                    emit_a64_chan_recv_or_tryrecv(&mut body, chan, is_blocking, b_idx)?;
                }
                alloc.expire_at(idx, scratch);
                if uc > 0 {
                    let dst = alloc.alloc_home(ElemType::I64, eff_lu, spans_bar, scratch);
                    a64_store_gpr_home(&mut body, dst, X0, spill_base_slot);
                    scratch.set_home(idx, dst)?;
                }
                continue;
            }
            Opcode::ChanRecvVal => {
                alloc.expire_at(idx, scratch);
                if uc > 0 {
                    let dst = alloc.alloc_home(ElemType::I64, eff_lu, spans_bar, scratch);
                    let dr = dst.gpr_reg().unwrap_or(X16);
                    body.ldr_x_uoff(dr, X28_META, A64_LAST_CHAN_VAL_OFF);
                    a64_store_gpr_home(&mut body, dst, dr, spill_base_slot);
                    scratch.set_home(idx, dst)?;
                }
                continue;
            }
            Opcode::ChanClose => {
                let chan = tables
                    .chans
                    .get(a_idx)
                    .copied()
                    .flatten()
                    .ok_or(AotError::UnsupportedGraph("ChanClose unknown channel"))?;
                body.mov_imm64(X0, chan.byte_offset);
                if func_mode {
                    let bl_pos = body.bl_placeholder();
                    patches
                        .stub_patches
                        .push((bl_pos, A64StubKind::ChanClose, false));
                } else {
                    emit_a64_chan_close_body(&mut body)?;
                }
                alloc.expire_at(idx, scratch);
                if uc > 0 {
                    let dst = alloc.alloc_home(ElemType::I64, eff_lu, spans_bar, scratch);
                    a64_store_gpr_home(&mut body, dst, X0, spill_base_slot);
                    scratch.set_home(idx, dst)?;
                }
                continue;
            }
            Opcode::SysEventfd => {
                emit_a64_sys_eventfd(&mut body, home_a, home_b, spill_base_slot)?;
                alloc.expire_at(idx, scratch);
                if uc > 0 {
                    let dst = alloc.alloc_home(ElemType::I64, eff_lu, spans_bar, scratch);
                    a64_store_gpr_home(&mut body, dst, X0, spill_base_slot);
                    scratch.set_home(idx, dst)?;
                }
                continue;
            }
            Opcode::ChanBindEventfd => {
                let chan = tables.chans.get(a_idx).copied().flatten().ok_or(
                    AotError::UnsupportedGraph("ChanBindEventfd unknown channel"),
                )?;
                a64_load_home_gpr(&mut body, X16, home_b, spill_base_slot);
                body.str_x_uoff(X16, X28_META, A64_SYS_ARG0_OFF);
                body.mov_imm64(X16, chan.byte_offset);
                body.str_x_uoff(X16, X28_META, A64_SYS_ARG1_OFF);
                if func_mode {
                    let bl_pos = body.bl_placeholder();
                    patches
                        .stub_patches
                        .push((bl_pos, A64StubKind::ChanBindEventfd, false));
                } else {
                    emit_a64_chan_bind_eventfd_body(&mut body, flags.needs_vfd_table)?;
                }
                alloc.expire_at(idx, scratch);
                if uc > 0 {
                    let dst = alloc.alloc_home(ElemType::I64, eff_lu, spans_bar, scratch);
                    a64_store_gpr_home(&mut body, dst, X0, spill_base_slot);
                    scratch.set_home(idx, dst)?;
                }
                continue;
            }
            Opcode::TaskSpawn => {
                let target_id = frame.in_a as usize;
                let callee_sig = func_sigs.get(target_id).copied().flatten().ok_or(
                    AotError::UnsupportedGraph("TaskSpawn unknown worker FuncSig"),
                )?;
                let (arg0_raw, arg1_raw) = frame.decode_u16_pair();
                let sentinel = u32::from(CALL_ARG_SENTINEL);
                let mut raw_args = [sentinel; 4];
                raw_args[0] = arg0_raw;
                raw_args[1] = arg1_raw;
                if let Some((a2, a3)) = pending_call_args.take() {
                    raw_args[2] = a2;
                    raw_args[3] = a3;
                }
                let mut arg_homes: [Option<ScHome>; 4] = [None; 4];
                for (i, &r) in raw_args.iter().enumerate() {
                    if r != sentinel {
                        if let Some(slot) = arg_homes.get_mut(i) {
                            *slot = Some(scratch.get_home(r as usize, unit_nodes));
                        }
                    }
                }
                emit_a64_task_spawn(
                    &mut body,
                    target_id,
                    callee_sig.ret_elem.is_none(),
                    &arg_homes,
                    tables.task_table_offset,
                    tables.pthread_create_got_id,
                    spill_base_slot,
                    patches,
                )?;
                alloc.expire_at(idx, scratch);
                if uc > 0 {
                    let dst = alloc.alloc_home(ElemType::I64, eff_lu, spans_bar, scratch);
                    a64_store_gpr_home(&mut body, dst, X0, spill_base_slot);
                    scratch.set_home(idx, dst)?;
                }
                continue;
            }
            Opcode::TaskJoin => {
                emit_a64_task_join(
                    &mut body,
                    home_a,
                    tables.task_table_offset,
                    tables.pthread_join_got_id,
                    tables.shared_lib,
                    spill_base_slot,
                    patches,
                )?;
                alloc.expire_at(idx, scratch);
                if uc > 0 {
                    let dst = alloc.alloc_home(ElemType::I64, eff_lu, spans_bar, scratch);
                    a64_store_gpr_home(&mut body, dst, X0, spill_base_slot);
                    scratch.set_home(idx, dst)?;
                }
                continue;
            }
            Opcode::TaskSelf => {
                alloc.expire_at(idx, scratch);
                if uc > 0 {
                    let dst = alloc.alloc_home(ElemType::I64, eff_lu, spans_bar, scratch);
                    let dr = dst.gpr_reg().unwrap_or(X16);
                    body.ldr_x_uoff(dr, X28_META, A64_TASK_SELF_OFF);
                    a64_store_gpr_home(&mut body, dst, dr, spill_base_slot);
                    scratch.set_home(idx, dst)?;
                }
                continue;
            }
            Opcode::SysCpuCount => {
                emit_a64_sys_cpu_count(&mut body)?;
                alloc.expire_at(idx, scratch);
                if uc > 0 {
                    let dst = alloc.alloc_home(ElemType::I64, eff_lu, spans_bar, scratch);
                    a64_store_gpr_home(&mut body, dst, X0, spill_base_slot);
                    scratch.set_home(idx, dst)?;
                }
                continue;
            }
            Opcode::FfiBuf => {
                let (slot_raw, mode_raw) = frame.decode_in_a_u16_pair();
                let (off_node, len_node) = frame.decode_u16_pair();
                let mode = u16::try_from(mode_raw)
                    .ok()
                    .and_then(FfiBufMode::from_u16)
                    .ok_or(AotError::UnsupportedGraph("invalid FfiBuf mode in AOT"))?;
                let slot = slot_raw as usize;
                let decl = regions
                    .get(slot)
                    .and_then(|d| *d)
                    .ok_or(AotError::UnsupportedGraph("undeclared FfiBuf region slot"))?;
                let off_home = scratch.get_home(off_node as usize, unit_nodes);
                let len_home = scratch.get_home(len_node as usize, unit_nodes);
                emit_a64_ffi_buf(
                    &mut body,
                    slot,
                    decl.elem,
                    mode,
                    off_home,
                    len_home,
                    spill_base_slot,
                )?;
                alloc.expire_at(idx, scratch);
                if uc > 0 {
                    let dst = alloc.alloc_home(ElemType::I64, eff_lu, spans_bar, scratch);
                    a64_store_gpr_home(&mut body, dst, X0, spill_base_slot);
                    scratch.set_home(idx, dst)?;
                }
                continue;
            }
            Opcode::FfiCall => {
                let (ffi_id_raw, arg0_raw) = frame.decode_in_a_u16_pair();
                let (arg1_raw, arg2_raw) = frame.decode_u16_pair();
                let imp = tables
                    .ffi_meta
                    .imports
                    .get(ffi_id_raw as usize)
                    .ok_or(AotError::UnsupportedGraph("unknown FfiCall import id"))?;
                let sentinel = u32::from(CALL_ARG_SENTINEL);
                let mut arg_homes: [Option<ScHome>; 6] = [None; 6];
                if arg0_raw != sentinel {
                    arg_homes[0] = Some(scratch.get_home(arg0_raw as usize, unit_nodes));
                }
                if arg1_raw != sentinel {
                    arg_homes[1] = Some(scratch.get_home(arg1_raw as usize, unit_nodes));
                }
                if arg2_raw != sentinel {
                    arg_homes[2] = Some(scratch.get_home(arg2_raw as usize, unit_nodes));
                }
                if let Some((raw_a, raw_b)) = pending_call_args.take() {
                    let arg3_raw = raw_a & 0xFFFF;
                    let arg4_raw = raw_a >> 16;
                    let arg5_raw = raw_b & 0xFFFF;
                    if arg3_raw != sentinel {
                        arg_homes[3] = Some(scratch.get_home(arg3_raw as usize, unit_nodes));
                    }
                    if arg4_raw != sentinel {
                        arg_homes[4] = Some(scratch.get_home(arg4_raw as usize, unit_nodes));
                    }
                    if arg5_raw != sentinel {
                        arg_homes[5] = Some(scratch.get_home(arg5_raw as usize, unit_nodes));
                    }
                }
                let ffi_id_u16 = u16::try_from(ffi_id_raw)
                    .map_err(|_e| AotError::UnsupportedGraph("FfiCall id exceeds u16"))?;
                emit_a64_ffi_call(
                    &mut body,
                    ffi_id_u16,
                    imp,
                    &arg_homes,
                    spill_base_slot,
                    patches,
                )?;
                alloc.expire_at(idx, scratch);
                if uc > 0 {
                    let ret_elem = match imp.ret {
                        FfiRetKind::Void | FfiRetKind::I64 => ElemType::I64,
                        FfiRetKind::F64 => ElemType::F64,
                    };
                    let dst = alloc.alloc_home(ret_elem, eff_lu, spans_bar, scratch);
                    match imp.ret {
                        FfiRetKind::Void => {
                            body.movz(X0, 0, 0);
                            a64_store_gpr_home(&mut body, dst, X0, spill_base_slot);
                        }
                        FfiRetKind::I64 => {
                            a64_store_gpr_home(&mut body, dst, X0, spill_base_slot);
                        }
                        FfiRetKind::F64 => {
                            a64_store_fp_home(&mut body, dst, 0, spill_base_slot);
                        }
                    }
                    scratch.set_home(idx, dst)?;
                }
                continue;
            }
            _ => {
                return Err(AotError::UnsupportedGraph(
                    "columnar opcode in scalar structured control-flow AOT",
                ));
            }
        }

        alloc.expire_at(idx, scratch);
    }

    // Record end of body-relative stub patches BEFORE emitting the prologue into `asm`
    // (the prologue's `StackOverflow75` patches are already relative to `asm`, not `body`).
    let body_stub_end = patches.stub_patches.len();

    // Emit prologue into `asm` now that `frame_bytes` and `used_callee_saved_mask` are final.
    let total_slots = spill_base_slot.saturating_add(alloc.next_spill_slot);
    let frame_bytes = total_slots
        .saturating_mul(8)
        .div_ceil(16)
        .saturating_mul(16);

    if let Some(sig) = cur_sig {
        let saved_regs: Vec<u8> = A64_CALLEE_SAVED_GPRS
            .iter()
            .copied()
            .filter(|&r| (alloc.used_callee_saved_mask & (1u32 << r)) != 0)
            .collect();
        let needs_fp_lr = has_any_barrier || has_x87 || frame_bytes > 0;

        emit_a64_budget_sub_check(asm, budget_delta_u32, patches);
        if needs_fp_lr {
            asm.stp_pre(X29_FP, X30_LR, SP, -16);
            asm.mov_from_sp(X29_FP);
        }
        for chunk in saved_regs.chunks(2) {
            let r1 = chunk.first().copied().unwrap_or(XZR);
            let r2 = chunk.get(1).copied().unwrap_or(XZR);
            asm.stp_pre(r1, r2, SP, -16);
        }
        asm.sub_sp(frame_bytes);

        let arity = usize::from(sig.arity);
        for i in 0..arity {
            let Some(&arg_reg) = A64_ARG_GPRS.get(i) else {
                continue;
            };
            match local_home.get(i).copied().unwrap_or(ScLocalHome::Unused) {
                ScLocalHome::Slot(off) => asm.str_x_uoff(arg_reg, SP, off as u32),
                ScLocalHome::Xmm(d) => asm.fmov_d_x(d, arg_reg),
                ScLocalHome::Gpr(_) | ScLocalHome::Unused => {}
            }
        }
        let mut param_moves: [(u8, u8); 4] = [(0, 0); 4];
        let mut pm_len = 0usize;
        for i in 0..arity {
            if let (Some(&arg_reg), Some(ScLocalHome::Gpr(dst_r))) =
                (A64_ARG_GPRS.get(i), local_home.get(i).copied())
            {
                if let Some(slot) = param_moves.get_mut(pm_len) {
                    *slot = (dst_r, arg_reg);
                    pm_len += 1;
                }
            }
        }
        if let Some(slice) = param_moves.get(..pm_len) {
            emit_parallel_gpr_moves_a64(asm, slice);
        }
    } else {
        // Non-func top-level structured program `_start` prologue.
        let has_any_region = regions.iter().any(Option::is_some);
        let map_x28 = has_any_region
            || flags.has_any_sys_op
            || flags.has_any_chan_op
            || flags.has_any_task_op
            || flags.has_any_ffi_op
            || tables.total_chan_bytes > 0;
        if map_x28 {
            if asm.is_macos {
                asm.emit_darwin_lc_main_init_sp(X19)?;
            } else {
                asm.mov_from_sp(X19);
            }
        }
        asm.mov_from_sp(X16);
        asm.and_neg16(X16, X16);
        asm.mov_to_sp(X16);
        asm.sub_sp(frame_bytes);
        if map_x28 {
            emit_a64_map_x28(asm, flags.needs_path_scratch, flags.needs_vfd_table);
            asm.str_x_uoff(X19, X28_META, SC_INIT_RSP_OFF as u32);
            if !asm.is_macos
                && unit_nodes
                    .iter()
                    .any(|n| n.opcode == Opcode::SysClockGettime)
            {
                emit_a64_resolve_vdso_clock_gettime(asm)?;
            }
            if has_any_region {
                emit_a64_region_startup(asm, regions)?;
            }
            if tables.total_chan_bytes > 0 {
                emit_a64_chan_startup(
                    asm,
                    &tables.chans,
                    tables.task_table_offset,
                    tables.has_task_table,
                    tables.total_chan_bytes,
                    a64_macos_chan_sync_offset(tables),
                )?;
            }
        }
    }

    let body_base = asm.pos();
    asm.code.extend_from_slice(&body.code);
    for (p, sym) in body.darwin_got_patches {
        asm.darwin_got_patches
            .push((p.saturating_add(body_base), sym));
    }
    for p in body.darwin_exit_calls {
        asm.darwin_exit_calls.push(p.saturating_add(body_base));
    }
    for (p, fetch) in body.darwin_errno_calls {
        asm.darwin_errno_calls
            .push((p.saturating_add(body_base), fetch));
    }
    let mut recycled_body = body.code;
    recycled_body.clear();
    let _ = A64_BODY_TLS.try_with(|cell| {
        if let Ok(mut slot) = cell.try_borrow_mut() {
            if recycled_body.capacity() > slot.capacity() {
                *slot = recycled_body;
            }
        }
    });

    // Relocate all patch offsets recorded inside `body` by `body_base`.
    if let Some(slice) = patches.call_patches.get_mut(body_call_start..) {
        for (p, _) in slice {
            *p = p.saturating_add(body_base);
        }
    }
    if let Some(slice) = patches.func_addr_patches.get_mut(body_func_addr_start..) {
        for (p, _) in slice {
            *p = p.saturating_add(body_base);
        }
    }
    if let Some(slice) = patches.call_table_patches.get_mut(body_call_table_start..) {
        for (p, _) in slice {
            *p = p.saturating_add(body_base);
        }
    }
    if let Some(slice) = patches.const_data_patches.get_mut(body_const_data_start..) {
        for (p, _) in slice {
            *p = p.saturating_add(body_base);
        }
    }
    if let Some(slice) = patches.stub_patches.get_mut(body_stub_start..body_stub_end) {
        for (p, _, _) in slice {
            *p = p.saturating_add(body_base);
        }
    }
    if let Some(slice) = patches
        .worker_trampoline_patches
        .get_mut(body_worker_tramp_start..)
    {
        for p in slice {
            *p = p.saturating_add(body_base);
        }
    }
    if let Some(slice) = patches
        .pthread_trampoline_adrp_patches
        .get_mut(body_pthread_tramp_start..)
    {
        for p in slice {
            *p = p.saturating_add(body_base);
        }
    }
    if let Some(slice) = patches.got_patches.get_mut(body_got_start..) {
        for (p, _) in slice {
            *p = p.saturating_add(body_base);
        }
    }
    if let Some(slice) = patches.br_tables.get_mut(body_br_table_start..) {
        for bt in slice {
            bt.adrp_pos = bt.adrp_pos.saturating_add(body_base);
            for ent in &mut bt.entries {
                if let A64BrTableEntry::Resolved(ref mut off) = ent {
                    *off = off.saturating_add(body_base);
                }
            }
        }
    }

    if !func_mode {
        if let Some(out_slot) = output_region_slot {
            asm.ldr_x_uoff(X9, X28_META, sc_region_off(out_slot, 0) as u32);
            asm.ldr_x_uoff(X10, X28_META, sc_region_off(out_slot, 8) as u32);
            asm.emit_write_all_stdout(X9, X10)?;
            asm.sys_exit_group(0);
        } else {
            let out_home = scratch.get_home(program.output_node as usize, unit_nodes);
            a64_load_home_gpr(asm, X9, out_home, spill_base_slot);
            asm.str_x_uoff(X9, SP, stdout_off);
            asm.addr_uoff(X9, SP, stdout_off);
            asm.movz(X10, 8, 0);
            asm.emit_write_all_stdout(X9, X10)?;
            asm.sys_exit_group(0);
        }
    }

    Ok(())
}

// =========================================================================
// v0.7 Bridged Columnar Kernel `Func` (`RegionColumn` / `RegionColumnStore`)
// =========================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum A64ColFuncPhase {
    Control,
    PreLoopScalar,
    Column,
    Reduce,
    PostReduceScalar,
}

#[derive(Debug, Clone, Copy)]
struct A64ColFuncReduction {
    reduce_idx: usize,
    reduce_input_idx: usize,
    reduction: AotReduction,
    is_compacted: bool,
}

const A64_COL_BASE_GPRS: [u8; 5] = [X19, X20, X21, X22, X23];

#[inline]
fn col_fn_node_off(idx: usize) -> u32 {
    // [sp + 0 .. 32)               : 4 saved parameter slots (`arg0..arg3`)
    // [sp + 32 + idx * 16]         : 16-byte (`2 x f64` / scalar) node slot
    // [sp + 32 + node_count*16 + red_k*64 + lane*8] : 64-byte (`8 x f64`) reduction accumulators
    #[expect(
        clippy::cast_possible_truncation,
        reason = "verified columnar kernel functions fit well within 32-bit frame offsets"
    )]
    {
        32u32.saturating_add((idx as u32).saturating_mul(16))
    }
}

#[inline]
fn col_fn_red_acc_off(node_count: usize, red_k: usize, lane: u32) -> u32 {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "verified columnar kernel functions fit well within 32-bit frame offsets"
    )]
    {
        32u32
            .saturating_add((node_count as u32).saturating_mul(16))
            .saturating_add((red_k as u32).saturating_mul(64))
            .saturating_add(lane.saturating_mul(8))
    }
}

#[inline]
fn col_fn_spill_home(idx: usize) -> Result<ScHome, AotError> {
    // `a64_spill_off(4, idx * 2)` == `(4 + idx * 2) * 8` == `32 + idx * 16` == `col_fn_node_off(idx)`!
    let slot = u32::try_from(idx)
        .ok()
        .and_then(|i| i.checked_mul(2))
        .ok_or(AotError::UnsupportedGraph(
            "columnar kernel node index overflow",
        ))?;
    Ok(ScHome::Spill(slot))
}

#[expect(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "emits all scalar pre-loop and post-reduction opcodes inside an AArch64 Columnar Kernel Func"
)]
fn emit_a64_col_scalar_node(
    asm: &mut Arm64Asm,
    frame: &NodeFrame,
    idx: usize,
    elems: &[ElemType],
    used_as_col_scalar: &[bool],
    local_node_off: &mut [Option<(u32, bool)>; 64],
    is_post_reduce: bool,
    patches: &mut A64PatchLists,
) -> Result<(), AotError> {
    let off = col_fn_node_off(idx);
    let a = frame.in_a as usize;
    let b = frame.in_b as usize;
    let off_a = col_fn_node_off(a);
    let off_b = col_fn_node_off(b);
    let elem = elems.get(idx).copied().unwrap_or(ElemType::F64);
    let elem_a = elems.get(a).copied().unwrap_or(ElemType::F64);

    let load_bool_scalar_x9 = |out: &mut Arm64Asm, src_idx: usize, src_off: u32| {
        out.ldr_x_uoff(X9, SP, src_off);
        if is_post_reduce && used_as_col_scalar.get(src_idx).copied().unwrap_or(false) {
            out.cmp_imm(X9, 0);
            out.cset_x(X9, CC_NE);
        }
    };

    match frame.opcode {
        Opcode::ConstF64 => {
            asm.mov_imm64(X9, frame.decode_const_f64().to_bits());
            asm.str_x_uoff(X9, SP, off);
        }
        Opcode::ConstI64 => {
            asm.mov_imm64(X9, frame.decode_const_i64().cast_unsigned());
            asm.str_x_uoff(X9, SP, off);
        }
        Opcode::LocalGet => {
            let (src_off, needs_norm) =
                local_node_off
                    .get(a)
                    .copied()
                    .flatten()
                    .ok_or(AotError::UnsupportedGraph(
                        "uninitialized LocalGet in columnar kernel",
                    ))?;
            asm.ldr_x_uoff(X9, SP, src_off);
            if elem == ElemType::BoolMask && is_post_reduce && needs_norm {
                asm.cmp_imm(X9, 0);
                asm.cset_x(X9, CC_NE);
            }
            asm.str_x_uoff(X9, SP, off);
        }
        Opcode::LocalSet => {
            if elem == ElemType::BoolMask {
                load_bool_scalar_x9(asm, b, off_b);
            } else {
                asm.ldr_x_uoff(X9, SP, off_b);
            }
            asm.str_x_uoff(X9, SP, off);
            if let Some(slot) = local_node_off.get_mut(a) {
                *slot = Some((
                    off,
                    !is_post_reduce && used_as_col_scalar.get(idx).copied().unwrap_or(false),
                ));
            }
        }
        Opcode::RegionLen => {
            asm.ldr_x_uoff(X9, X28_META, sc_region_off(a, 8) as u32);
            asm.str_x_uoff(X9, SP, off);
        }
        Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::Div => {
            if elem == ElemType::F64 {
                asm.ldr_d_uoff(0, SP, off_a);
                asm.ldr_d_uoff(1, SP, off_b);
                match frame.opcode {
                    Opcode::Add => asm.fadd_d(0, 0, 1),
                    Opcode::Sub => asm.fsub_d(0, 0, 1),
                    Opcode::Mul => asm.fmul_d(0, 0, 1),
                    _ => asm.fdiv_d(0, 0, 1),
                }
                asm.str_d_uoff(0, SP, off);
            } else if frame.opcode == Opcode::Div {
                let ha = col_fn_spill_home(a)?;
                let hb = col_fn_spill_home(b)?;
                let hd = col_fn_spill_home(idx)?;
                emit_a64_int_div_rem(asm, elem == ElemType::U8, false, ha, hb, hd, 4)?;
            } else {
                asm.ldr_x_uoff(X9, SP, off_a);
                asm.ldr_x_uoff(X10, SP, off_b);
                match frame.opcode {
                    Opcode::Add => asm.add_x(X9, X9, X10),
                    Opcode::Sub => asm.sub_x(X9, X9, X10),
                    _ => asm.mul_x(X9, X9, X10),
                }
                if elem == ElemType::U8 {
                    asm.and_low_bits(X9, X9, 8);
                }
                asm.str_x_uoff(X9, SP, off);
            }
        }
        Opcode::Rem => {
            let ha = col_fn_spill_home(a)?;
            let hb = col_fn_spill_home(b)?;
            let hd = col_fn_spill_home(idx)?;
            emit_a64_int_div_rem(asm, elem == ElemType::U8, true, ha, hb, hd, 4)?;
        }
        Opcode::BitAnd | Opcode::BitOr | Opcode::BitXor => {
            asm.ldr_x_uoff(X9, SP, off_a);
            asm.ldr_x_uoff(X10, SP, off_b);
            match frame.opcode {
                Opcode::BitAnd => asm.and_x(X9, X9, X10),
                Opcode::BitOr => asm.orr_x(X9, X9, X10),
                _ => asm.eor_x(X9, X9, X10),
            }
            if elem == ElemType::U8 {
                asm.and_low_bits(X9, X9, 8);
            }
            asm.str_x_uoff(X9, SP, off);
        }
        Opcode::Shl | Opcode::ShrU | Opcode::ShrS => {
            let ha = col_fn_spill_home(a)?;
            let hb = col_fn_spill_home(b)?;
            let hd = col_fn_spill_home(idx)?;
            emit_a64_shift(asm, frame.opcode, elem, ha, hb, hd, 4);
        }
        Opcode::Min | Opcode::Max => {
            asm.ldr_d_uoff(0, SP, off_a);
            asm.ldr_d_uoff(1, SP, off_b);
            if frame.opcode == Opcode::Min {
                asm.fmin_tier0_d(0, 0, 1);
            } else {
                asm.fmax_tier0_d(0, 0, 1);
            }
            asm.str_d_uoff(0, SP, off);
        }
        Opcode::Fma => {
            let (in_b, in_c) = frame.decode_fma_bc();
            asm.ldr_d_uoff(0, SP, off_a);
            asm.ldr_d_uoff(1, SP, col_fn_node_off(in_b as usize));
            asm.ldr_d_uoff(2, SP, col_fn_node_off(in_c as usize));
            asm.fmadd_d(0, 0, 1, 2);
            asm.str_d_uoff(0, SP, off);
        }
        Opcode::Abs => {
            asm.ldr_d_uoff(0, SP, off_a);
            asm.fabs_d(0, 0);
            asm.str_d_uoff(0, SP, off);
        }
        Opcode::Sqrt => {
            asm.ldr_d_uoff(0, SP, off_a);
            asm.fsqrt_d(0, 0);
            asm.str_d_uoff(0, SP, off);
        }
        Opcode::Floor => {
            asm.ldr_d_uoff(0, SP, off_a);
            asm.frintm_d(0, 0);
            asm.str_d_uoff(0, SP, off);
        }
        Opcode::Ceil => {
            asm.ldr_d_uoff(0, SP, off_a);
            asm.frintp_d(0, 0);
            asm.str_d_uoff(0, SP, off);
        }
        Opcode::Ln | Opcode::Exp => {
            asm.ldr_d_uoff(0, SP, off_a);
            asm.dup_v2d_lane0(0, 0);
            let bl_pos = asm.bl_placeholder();
            patches.stub_patches.push((
                bl_pos,
                if frame.opcode == Opcode::Ln {
                    A64StubKind::NeonLn
                } else {
                    A64StubKind::NeonExp
                },
                false,
            ));
            asm.str_d_uoff(0, SP, off);
        }
        Opcode::CmpGt | Opcode::CmpLt | Opcode::CmpEq | Opcode::CmpLtU => {
            if elem_a == ElemType::F64 {
                asm.ldr_d_uoff(0, SP, off_a);
                asm.ldr_d_uoff(1, SP, off_b);
                asm.fcmp_d(0, 1);
                let cc = match frame.opcode {
                    Opcode::CmpGt => CC_GT,
                    Opcode::CmpLt => CC_MI,
                    _ => CC_EQ,
                };
                asm.cset_x(X9, cc);
                asm.str_x_uoff(X9, SP, off);
            } else {
                let ha = col_fn_spill_home(a)?;
                let hb = col_fn_spill_home(b)?;
                let cc = emit_a64_int_cmp(asm, frame.opcode, elem_a, ha, hb, 4);
                asm.cset_x(X9, cc);
                asm.str_x_uoff(X9, SP, off);
            }
        }
        Opcode::MaskAnd | Opcode::MaskOr => {
            load_bool_scalar_x9(asm, a, off_a);
            asm.mov_x(X10, X9);
            load_bool_scalar_x9(asm, b, off_b);
            if frame.opcode == Opcode::MaskAnd {
                asm.and_x(X9, X9, X10);
            } else {
                asm.orr_x(X9, X9, X10);
            }
            asm.str_x_uoff(X9, SP, off);
        }
        Opcode::MaskNot => {
            load_bool_scalar_x9(asm, a, off_a);
            asm.eor_imm1(X9, X9);
            asm.str_x_uoff(X9, SP, off);
        }
        Opcode::SelectZero => {
            load_bool_scalar_x9(asm, a, off_a);
            asm.neg_x(X10, X9);
            if elem == ElemType::BoolMask {
                load_bool_scalar_x9(asm, b, off_b);
                asm.and_x(X9, X9, X10);
            } else {
                asm.ldr_x_uoff(X9, SP, off_b);
                asm.and_x(X9, X9, X10);
            }
            asm.str_x_uoff(X9, SP, off);
        }
        Opcode::Cast => {
            let ha = if elem_a == ElemType::BoolMask
                && is_post_reduce
                && used_as_col_scalar.get(a).copied().unwrap_or(false)
            {
                load_bool_scalar_x9(asm, a, off_a);
                ScHome::AliasGpr(X9)
            } else {
                col_fn_spill_home(a)?
            };
            let hd = col_fn_spill_home(idx)?;
            emit_a64_cast(asm, elem_a, elem, ha, hd, 4)?;
        }
        Opcode::AssertContract => {
            if elem_a == ElemType::BoolMask {
                load_bool_scalar_x9(asm, a, off_a);
            } else {
                asm.ldr_x_uoff(X9, SP, off_a);
            }
            asm.str_x_uoff(X9, SP, off);
            if elem_a == ElemType::F64 {
                asm.movz(X10, 0x7FF0, 3);
                asm.and_x(X9, X9, X10);
                asm.cmp_x(X9, X10);
                asm.b_cond_insns(CC_NE, 4);
                asm.sys_exit_group(AOT_EXIT_CONTRACT_FAILED as u32);
            }
        }
        _ => {
            return Err(AotError::UnsupportedGraph(
                "unsupported scalar opcode in AArch64 Columnar Kernel Func",
            ));
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "single-pass AArch64 NEON + scalar-tail bridged Columnar Kernel Func emitter"
)]
fn emit_sc_columnar_func_aarch64(
    asm: &mut Arm64Asm,
    unit_nodes: &[NodeFrame],
    regions: &[Option<AotRegionDecl>; MAX_REGION_SLOTS],
    sig: FuncSigInfo,
    patches: &mut A64PatchLists,
) -> Result<bool, AotError> {
    let node_count = unit_nodes.len();
    if node_count < 2 {
        return Err(AotError::UnsupportedGraph("malformed Columnar Kernel Func"));
    }

    let mut phases = vec![A64ColFuncPhase::Control; node_count];
    let mut elems = vec![ElemType::F64; node_count];
    let mut is_compacted = vec![false; node_count];
    let mut local_elems: [Option<ElemType>; 64] = [None; 64];
    let mut local_post_reduce = [false; 64];
    for i in 0..usize::from(sig.arity) {
        if let (Some(slot), Some(&el)) = (local_elems.get_mut(i), sig.params.get(i)) {
            *slot = Some(el);
        }
    }

    let mut len_key: u16 = CALL_ARG_SENTINEL;
    let mut seen_slots_mask: u64 = 0;
    let mut region_slots: Vec<u16> = Vec::new();
    let mut reductions: Vec<A64ColFuncReduction> = Vec::new();
    let mut filter_mask_node: Option<usize> = None;
    let mut pre_loop_nodes: Vec<usize> = Vec::new();
    let mut post_reduce_nodes: Vec<usize> = Vec::new();
    let mut store_nodes: Vec<usize> = Vec::new();
    let mut return_node: Option<usize> = None;
    let mut total_red_count = 0usize;
    let mut has_any_ln_or_exp = false;
    let mut reached_return = false;

    for (idx, frame) in unit_nodes.iter().enumerate() {
        if matches!(
            frame.opcode,
            Opcode::ReduceSum | Opcode::ReduceMax | Opcode::ReduceMin
        ) {
            total_red_count = total_red_count.saturating_add(1);
        }
        if matches!(frame.opcode, Opcode::Ln | Opcode::Exp) {
            has_any_ln_or_exp = true;
        }
        if reached_return {
            continue;
        }
        let a = frame.in_a as usize;
        let b = frame.in_b as usize;
        let phase_a = phases.get(a).copied();
        let phase_b = phases.get(b).copied();
        let elem_a = elems.get(a).copied().unwrap_or(ElemType::F64);
        let elem_b = elems.get(b).copied().unwrap_or(ElemType::F64);
        let comp_a = is_compacted.get(a).copied().unwrap_or(false);
        let comp_b = is_compacted.get(b).copied().unwrap_or(false);
        let is_post_p = |p: Option<A64ColFuncPhase>| {
            matches!(
                p,
                Some(A64ColFuncPhase::Reduce | A64ColFuncPhase::PostReduceScalar)
            )
        };

        let (phase, elem, compacted) = match frame.opcode {
            Opcode::Func => (A64ColFuncPhase::Control, ElemType::I64, false),
            Opcode::Return => {
                if sig.ret_elem.is_some() {
                    return_node = Some(a);
                }
                reached_return = true;
                (A64ColFuncPhase::Control, ElemType::I64, false)
            }
            Opcode::End => {
                if sig.ret_elem.is_some() && frame.in_b != 0 {
                    return_node = Some(a);
                }
                reached_return = true;
                (A64ColFuncPhase::Control, ElemType::I64, false)
            }
            Opcode::ConstF64 => {
                pre_loop_nodes.push(idx);
                (A64ColFuncPhase::PreLoopScalar, ElemType::F64, false)
            }
            Opcode::ConstI64 => {
                pre_loop_nodes.push(idx);
                (A64ColFuncPhase::PreLoopScalar, ElemType::I64, false)
            }
            Opcode::LocalGet => {
                let el = local_elems
                    .get(a)
                    .copied()
                    .flatten()
                    .unwrap_or(ElemType::I64);
                if local_post_reduce.get(a).copied().unwrap_or(false) {
                    post_reduce_nodes.push(idx);
                    (A64ColFuncPhase::PostReduceScalar, el, false)
                } else {
                    pre_loop_nodes.push(idx);
                    (A64ColFuncPhase::PreLoopScalar, el, false)
                }
            }
            Opcode::LocalSet => {
                if let Some(slot) = local_elems.get_mut(a) {
                    *slot = Some(elem_b);
                }
                let is_post = is_post_p(phase_b);
                if let Some(flag) = local_post_reduce.get_mut(a) {
                    *flag = is_post;
                }
                if is_post {
                    post_reduce_nodes.push(idx);
                    (A64ColFuncPhase::PostReduceScalar, elem_b, false)
                } else {
                    pre_loop_nodes.push(idx);
                    (A64ColFuncPhase::PreLoopScalar, elem_b, false)
                }
            }
            Opcode::RegionLen => {
                pre_loop_nodes.push(idx);
                (A64ColFuncPhase::PreLoopScalar, ElemType::I64, false)
            }
            Opcode::RegionColumn => {
                let slot = u16::try_from(frame.in_a).unwrap_or(0);
                len_key = u16::try_from(frame.in_b).unwrap_or(CALL_ARG_SENTINEL);
                if usize::from(slot) < MAX_REGION_SLOTS && (seen_slots_mask & (1u64 << slot)) == 0 {
                    seen_slots_mask |= 1u64 << slot;
                    region_slots.push(slot);
                }
                let decl = regions
                    .get(usize::from(slot))
                    .and_then(|d| *d)
                    .ok_or(AotError::UnsupportedGraph("undeclared RegionColumn slot"))?;
                (A64ColFuncPhase::Column, decl.elem, false)
            }
            Opcode::RegionColumnStore => {
                let (slot_raw, len_raw) = frame.decode_in_a_u16_pair();
                let slot = u16::try_from(slot_raw).unwrap_or(0);
                len_key = u16::try_from(len_raw).unwrap_or(CALL_ARG_SENTINEL);
                if usize::from(slot) < MAX_REGION_SLOTS && (seen_slots_mask & (1u64 << slot)) == 0 {
                    seen_slots_mask |= 1u64 << slot;
                    region_slots.push(slot);
                }
                let decl = regions.get(usize::from(slot)).and_then(|d| *d).ok_or(
                    AotError::UnsupportedGraph("undeclared RegionColumnStore slot"),
                )?;
                store_nodes.push(idx);
                (A64ColFuncPhase::Column, decl.elem, false)
            }
            Opcode::FilterCompact => {
                if phase_a != Some(A64ColFuncPhase::Column)
                    && phase_b != Some(A64ColFuncPhase::Column)
                {
                    return Err(AotError::UnsupportedGraph(
                        "FilterCompact in Columnar Kernel Func requires Column operand",
                    ));
                }
                if is_post_p(phase_a) || is_post_p(phase_b) {
                    return Err(AotError::UnsupportedGraph(
                        "FilterCompact in Columnar Kernel Func depends on reduction output",
                    ));
                }
                if let Some(prev) = filter_mask_node {
                    if prev != a {
                        return Err(AotError::UnsupportedGraph(
                            "Columnar Kernel Func supports at most one distinct FilterCompact mask",
                        ));
                    }
                } else {
                    filter_mask_node = Some(a);
                }
                (A64ColFuncPhase::Column, elem_b, true)
            }
            Opcode::ReduceSum | Opcode::ReduceMax | Opcode::ReduceMin => {
                if phase_a != Some(A64ColFuncPhase::Column) {
                    return Err(AotError::UnsupportedGraph(
                        "Reduce* in Columnar Kernel Func requires Column operand",
                    ));
                }
                let reduction = match frame.opcode {
                    Opcode::ReduceSum => AotReduction::Sum,
                    Opcode::ReduceMax => AotReduction::Max,
                    _ => AotReduction::Min,
                };
                reductions.push(A64ColFuncReduction {
                    reduce_idx: idx,
                    reduce_input_idx: a,
                    reduction,
                    is_compacted: comp_a,
                });
                (A64ColFuncPhase::Reduce, ElemType::F64, false)
            }
            Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::Div | Opcode::Min | Opcode::Max => {
                if phase_a == Some(A64ColFuncPhase::Column)
                    || phase_b == Some(A64ColFuncPhase::Column)
                {
                    if is_post_p(phase_a) || is_post_p(phase_b) {
                        return Err(AotError::UnsupportedGraph(
                            "column arithmetic in Columnar Kernel Func depends on reduction output",
                        ));
                    }
                    (A64ColFuncPhase::Column, ElemType::F64, comp_a || comp_b)
                } else if is_post_p(phase_a) || is_post_p(phase_b) {
                    post_reduce_nodes.push(idx);
                    (A64ColFuncPhase::PostReduceScalar, elem_a, false)
                } else {
                    pre_loop_nodes.push(idx);
                    (A64ColFuncPhase::PreLoopScalar, elem_a, false)
                }
            }
            Opcode::Fma => {
                let (in_b, in_c) = frame.decode_fma_bc();
                let pb = phases.get(in_b as usize).copied();
                let pc = phases.get(in_c as usize).copied();
                let cb = is_compacted.get(in_b as usize).copied().unwrap_or(false);
                let cc = is_compacted.get(in_c as usize).copied().unwrap_or(false);
                if phase_a == Some(A64ColFuncPhase::Column)
                    || pb == Some(A64ColFuncPhase::Column)
                    || pc == Some(A64ColFuncPhase::Column)
                {
                    if is_post_p(phase_a) || is_post_p(pb) || is_post_p(pc) {
                        return Err(AotError::UnsupportedGraph(
                            "column Fma in Columnar Kernel Func depends on reduction output",
                        ));
                    }
                    (A64ColFuncPhase::Column, ElemType::F64, comp_a || cb || cc)
                } else if is_post_p(phase_a) || is_post_p(pb) || is_post_p(pc) {
                    post_reduce_nodes.push(idx);
                    (A64ColFuncPhase::PostReduceScalar, ElemType::F64, false)
                } else {
                    pre_loop_nodes.push(idx);
                    (A64ColFuncPhase::PreLoopScalar, ElemType::F64, false)
                }
            }
            Opcode::Abs
            | Opcode::Sqrt
            | Opcode::Floor
            | Opcode::Ceil
            | Opcode::Ln
            | Opcode::Exp => {
                if phase_a == Some(A64ColFuncPhase::Column) {
                    (A64ColFuncPhase::Column, ElemType::F64, comp_a)
                } else if is_post_p(phase_a) {
                    post_reduce_nodes.push(idx);
                    (A64ColFuncPhase::PostReduceScalar, ElemType::F64, false)
                } else {
                    pre_loop_nodes.push(idx);
                    (A64ColFuncPhase::PreLoopScalar, ElemType::F64, false)
                }
            }
            Opcode::CmpGt | Opcode::CmpLt | Opcode::CmpEq | Opcode::MaskAnd | Opcode::MaskOr => {
                if phase_a == Some(A64ColFuncPhase::Column)
                    || phase_b == Some(A64ColFuncPhase::Column)
                {
                    if is_post_p(phase_a) || is_post_p(phase_b) {
                        return Err(AotError::UnsupportedGraph(
                            "column mask/cmp op in Columnar Kernel Func depends on reduction output",
                        ));
                    }
                    (
                        A64ColFuncPhase::Column,
                        ElemType::BoolMask,
                        comp_a || comp_b,
                    )
                } else if is_post_p(phase_a) || is_post_p(phase_b) {
                    post_reduce_nodes.push(idx);
                    (A64ColFuncPhase::PostReduceScalar, ElemType::BoolMask, false)
                } else {
                    pre_loop_nodes.push(idx);
                    (A64ColFuncPhase::PreLoopScalar, ElemType::BoolMask, false)
                }
            }
            Opcode::SelectZero => {
                if phase_a == Some(A64ColFuncPhase::Column)
                    || phase_b == Some(A64ColFuncPhase::Column)
                {
                    if is_post_p(phase_a) || is_post_p(phase_b) {
                        return Err(AotError::UnsupportedGraph(
                            "column SelectZero in Columnar Kernel Func depends on reduction output",
                        ));
                    }
                    (A64ColFuncPhase::Column, elem_b, comp_a || comp_b)
                } else if is_post_p(phase_a) || is_post_p(phase_b) {
                    post_reduce_nodes.push(idx);
                    (A64ColFuncPhase::PostReduceScalar, elem_b, false)
                } else {
                    pre_loop_nodes.push(idx);
                    (A64ColFuncPhase::PreLoopScalar, elem_b, false)
                }
            }
            Opcode::CmpLtU => {
                if is_post_p(phase_a) || is_post_p(phase_b) {
                    post_reduce_nodes.push(idx);
                    (A64ColFuncPhase::PostReduceScalar, ElemType::BoolMask, false)
                } else {
                    pre_loop_nodes.push(idx);
                    (A64ColFuncPhase::PreLoopScalar, ElemType::BoolMask, false)
                }
            }
            Opcode::Rem
            | Opcode::BitAnd
            | Opcode::BitOr
            | Opcode::BitXor
            | Opcode::Shl
            | Opcode::ShrU
            | Opcode::ShrS => {
                if is_post_p(phase_a) || is_post_p(phase_b) {
                    post_reduce_nodes.push(idx);
                    (A64ColFuncPhase::PostReduceScalar, elem_a, false)
                } else {
                    pre_loop_nodes.push(idx);
                    (A64ColFuncPhase::PreLoopScalar, elem_a, false)
                }
            }
            Opcode::MaskNot => {
                if is_post_p(phase_a) {
                    post_reduce_nodes.push(idx);
                    (A64ColFuncPhase::PostReduceScalar, ElemType::BoolMask, false)
                } else {
                    pre_loop_nodes.push(idx);
                    (A64ColFuncPhase::PreLoopScalar, ElemType::BoolMask, false)
                }
            }
            Opcode::Cast => {
                let dst_el = frame.type_lane.elem;
                if is_post_p(phase_a) {
                    post_reduce_nodes.push(idx);
                    (A64ColFuncPhase::PostReduceScalar, dst_el, false)
                } else {
                    pre_loop_nodes.push(idx);
                    (A64ColFuncPhase::PreLoopScalar, dst_el, false)
                }
            }
            Opcode::AssertContract => {
                if phase_a == Some(A64ColFuncPhase::Column) {
                    return Err(AotError::UnsupportedGraph(
                        "AssertContract on a column in Columnar Kernel Func",
                    ));
                }
                if is_post_p(phase_a) {
                    post_reduce_nodes.push(idx);
                    (A64ColFuncPhase::PostReduceScalar, elem_a, false)
                } else {
                    pre_loop_nodes.push(idx);
                    (A64ColFuncPhase::PreLoopScalar, elem_a, false)
                }
            }
            _ => {
                return Err(AotError::UnsupportedGraph(
                    "unsupported opcode inside AArch64 Columnar Kernel Func",
                ));
            }
        };

        if let Some(p) = phases.get_mut(idx) {
            *p = phase;
        }
        if let Some(e) = elems.get_mut(idx) {
            *e = elem;
        }
        if let Some(c) = is_compacted.get_mut(idx) {
            *c = compacted;
        }
    }

    if region_slots.is_empty() {
        return Err(AotError::UnsupportedGraph(
            "Columnar Kernel Func has no RegionColumn or RegionColumnStore",
        ));
    }

    let mut eval_in_loop = vec![false; node_count];
    let mut used_as_col_scalar = vec![false; node_count];
    for spec in &reductions {
        if let Some(s) = eval_in_loop.get_mut(spec.reduce_input_idx) {
            *s = true;
        }
    }
    for &st in &store_nodes {
        if let Some(s) = eval_in_loop.get_mut(st) {
            *s = true;
        }
    }
    if let Some(m) = filter_mask_node {
        if let Some(s) = eval_in_loop.get_mut(m) {
            *s = true;
        }
    }
    let mark_in =
        |op_idx: usize,
         phases: &[A64ColFuncPhase],
         eval_in_loop: &mut [bool],
         used_as_col_scalar: &mut [bool]| match phases.get(op_idx).copied() {
            Some(A64ColFuncPhase::Column) => {
                if let Some(s) = eval_in_loop.get_mut(op_idx) {
                    *s = true;
                }
            }
            Some(A64ColFuncPhase::PreLoopScalar) => {
                if let Some(s) = used_as_col_scalar.get_mut(op_idx) {
                    *s = true;
                }
            }
            _ => {}
        };
    for idx in (0..node_count).rev() {
        if !eval_in_loop.get(idx).copied().unwrap_or(false)
            || phases.get(idx).copied() != Some(A64ColFuncPhase::Column)
        {
            continue;
        }
        let Some(frame) = unit_nodes.get(idx) else {
            continue;
        };
        match frame.opcode {
            Opcode::RegionColumn => {}
            Opcode::RegionColumnStore => {
                mark_in(
                    frame.in_b as usize,
                    &phases,
                    &mut eval_in_loop,
                    &mut used_as_col_scalar,
                );
            }
            Opcode::Abs
            | Opcode::Sqrt
            | Opcode::Floor
            | Opcode::Ceil
            | Opcode::Ln
            | Opcode::Exp => {
                mark_in(
                    frame.in_a as usize,
                    &phases,
                    &mut eval_in_loop,
                    &mut used_as_col_scalar,
                );
            }
            Opcode::Add
            | Opcode::Sub
            | Opcode::Mul
            | Opcode::Div
            | Opcode::Min
            | Opcode::Max
            | Opcode::CmpGt
            | Opcode::CmpLt
            | Opcode::CmpEq
            | Opcode::MaskAnd
            | Opcode::MaskOr
            | Opcode::SelectZero
            | Opcode::FilterCompact => {
                mark_in(
                    frame.in_a as usize,
                    &phases,
                    &mut eval_in_loop,
                    &mut used_as_col_scalar,
                );
                mark_in(
                    frame.in_b as usize,
                    &phases,
                    &mut eval_in_loop,
                    &mut used_as_col_scalar,
                );
            }
            Opcode::Fma => {
                let (in_b, in_c) = frame.decode_fma_bc();
                mark_in(
                    frame.in_a as usize,
                    &phases,
                    &mut eval_in_loop,
                    &mut used_as_col_scalar,
                );
                mark_in(
                    in_b as usize,
                    &phases,
                    &mut eval_in_loop,
                    &mut used_as_col_scalar,
                );
                mark_in(
                    in_c as usize,
                    &phases,
                    &mut eval_in_loop,
                    &mut used_as_col_scalar,
                );
            }
            _ => {}
        }
    }

    let simd_vectorized = filter_mask_node.is_none();
    let raw_frame = 32usize
        .saturating_add(node_count.saturating_mul(16))
        .saturating_add(reductions.len().saturating_mul(64));
    let frame_bytes = u32::try_from(raw_frame.div_ceil(16).saturating_mul(16))
        .map_err(|_e| AotError::UnsupportedGraph("AArch64 Columnar Kernel Func frame overflow"))?;
    let fn_frame_units = columnar_func_frame_units(node_count, total_red_count, has_any_ln_or_exp);
    let budget_delta_u32: u32 = (1u32 << 22) | fn_frame_units;

    // Prologue: budget check, save FP/LR + x19..x26 (5 pairs = 80B), allocate 16B-aligned frame, save args.
    emit_a64_budget_sub_check(asm, budget_delta_u32, patches);
    asm.stp_pre(X29_FP, X30_LR, SP, -16);
    asm.mov_from_sp(X29_FP);
    asm.stp_pre(X19, X20, SP, -16);
    asm.stp_pre(X21, X22, SP, -16);
    asm.stp_pre(X23, X24, SP, -16);
    asm.stp_pre(X25, X26, SP, -16);
    asm.sub_sp(frame_bytes);

    let mut local_node_off: [Option<(u32, bool)>; 64] = [None; 64];
    for i in 0..usize::from(sig.arity) {
        if let Some(&arg_gpr) = A64_ARG_GPRS.get(i) {
            let arg_off = (i as u32) * 8;
            asm.str_x_uoff(arg_gpr, SP, arg_off);
            if let Some(slot) = local_node_off.get_mut(i) {
                *slot = Some((arg_off, false));
            }
        }
    }

    // 4. Evaluate `PreLoopScalar` nodes.
    for &idx in &pre_loop_nodes {
        let Some(frame) = unit_nodes.get(idx) else {
            continue;
        };
        emit_a64_col_scalar_node(
            asm,
            frame,
            idx,
            &elems,
            &used_as_col_scalar,
            &mut local_node_off,
            false,
            patches,
        )?;
    }

    // 5. Upfront runtime bounds check -> `x25 = N` (validated element count), else exit(71).
    if len_key != CALL_ARG_SENTINEL {
        asm.ldr_x_uoff(X25, SP, col_fn_node_off(usize::from(len_key)));
        asm.cmp_imm(X25, 0);
        asm.b_cond_insns(CC_GE, 4);
        asm.sys_exit_group(AOT_EXIT_GATHER_OOB as u32);
        for &slot in &region_slots {
            asm.ldr_x_uoff(X9, X28_META, sc_region_off(usize::from(slot), 8) as u32);
            asm.cmp_x(X25, X9);
            asm.b_cond_insns(CC_LS, 4);
            asm.sys_exit_group(AOT_EXIT_GATHER_OOB as u32);
        }
    } else {
        let first_slot = region_slots.first().copied().unwrap_or(0);
        asm.ldr_x_uoff(
            X25,
            X28_META,
            sc_region_off(usize::from(first_slot), 8) as u32,
        );
        for &slot in region_slots.get(1..).unwrap_or(&[]) {
            asm.ldr_x_uoff(X9, X28_META, sc_region_off(usize::from(slot), 8) as u32);
            asm.cmp_x(X25, X9);
            asm.b_cond_insns(CC_EQ, 4);
            asm.sys_exit_group(AOT_EXIT_GATHER_OOB as u32);
        }
    }

    // 6. Broadcast `PreLoopScalar` nodes consumed by `Column` ops into both 64-bit lanes.
    for &idx in &pre_loop_nodes {
        if !used_as_col_scalar.get(idx).copied().unwrap_or(false) {
            continue;
        }
        let off = col_fn_node_off(idx);
        let el = elems.get(idx).copied().unwrap_or(ElemType::F64);
        asm.ldr_x_uoff(X9, SP, off);
        if el == ElemType::BoolMask {
            asm.cmp_imm(X9, 0);
            asm.csetm_x(X9, CC_NE);
        }
        asm.dup_v2d_x(0, X9);
        asm.str_q_uoff(0, SP, off);
    }

    // 7. Preload up to 5 region base pointers into `x19..=x23`.
    let mut slot_base_gpr: [Option<u8>; MAX_REGION_SLOTS] = [None; MAX_REGION_SLOTS];
    for (k, &slot) in region_slots.iter().enumerate() {
        if let (Some(&gpr), Some(entry)) = (
            A64_COL_BASE_GPRS.get(k),
            slot_base_gpr.get_mut(usize::from(slot)),
        ) {
            asm.ldr_x_uoff(gpr, X28_META, sc_region_off(usize::from(slot), 0) as u32);
            *entry = Some(gpr);
        }
    }

    // 8. Initialize loop index `x24 = 0`, active counter `x26 = 0`, and 8-lane reduction accumulators.
    asm.movz(X24, 0, 0);
    asm.movz(X26, 0, 0);
    for (red_k, spec) in reductions.iter().enumerate() {
        let init_bits = match spec.reduction {
            AotReduction::Sum => 0.0_f64.to_bits(),
            AotReduction::Max => f64::NEG_INFINITY.to_bits(),
            AotReduction::Min => f64::INFINITY.to_bits(),
        };
        asm.mov_imm64(X9, init_bits);
        asm.dup_v2d_x(0, X9);
        for pair in 0..4u32 {
            asm.str_q_uoff(0, SP, col_fn_red_acc_off(node_count, red_k, pair * 2));
        }
    }

    // 9a. Primary 128-Bit `NEON` `v*.2d` Vector Loop (`2` elements per step).
    if simd_vectorized {
        let mut last_use = vec![0usize; node_count];
        for (idx, frame) in unit_nodes.iter().enumerate() {
            if !eval_in_loop.get(idx).copied().unwrap_or(false)
                || phases.get(idx).copied() != Some(A64ColFuncPhase::Column)
            {
                continue;
            }
            match frame.opcode {
                Opcode::RegionColumn => {}
                Opcode::RegionColumnStore => {
                    if let Some(lu) = last_use.get_mut(frame.in_b as usize) {
                        *lu = idx;
                    }
                }
                Opcode::Abs
                | Opcode::Sqrt
                | Opcode::Floor
                | Opcode::Ceil
                | Opcode::Ln
                | Opcode::Exp => {
                    if let Some(lu) = last_use.get_mut(frame.in_a as usize) {
                        *lu = idx;
                    }
                }
                Opcode::Add
                | Opcode::Sub
                | Opcode::Mul
                | Opcode::Div
                | Opcode::Min
                | Opcode::Max
                | Opcode::CmpGt
                | Opcode::CmpLt
                | Opcode::CmpEq
                | Opcode::MaskAnd
                | Opcode::MaskOr
                | Opcode::SelectZero => {
                    if let Some(lu) = last_use.get_mut(frame.in_a as usize) {
                        *lu = idx;
                    }
                    if let Some(lu) = last_use.get_mut(frame.in_b as usize) {
                        *lu = idx;
                    }
                }
                Opcode::Fma => {
                    let (in_b, in_c) = frame.decode_fma_bc();
                    if let Some(lu) = last_use.get_mut(frame.in_a as usize) {
                        *lu = idx;
                    }
                    if let Some(lu) = last_use.get_mut(in_b as usize) {
                        *lu = idx;
                    }
                    if let Some(lu) = last_use.get_mut(in_c as usize) {
                        *lu = idx;
                    }
                }
                _ => {}
            }
        }
        for spec in &reductions {
            if let Some(lu) = last_use.get_mut(spec.reduce_input_idx) {
                *lu = node_count;
            }
        }

        if reductions.len() == 1 {
            asm.ldr_q_uoff(28, SP, col_fn_red_acc_off(node_count, 0, 0));
            asm.ldr_q_uoff(29, SP, col_fn_red_acc_off(node_count, 0, 2));
            asm.ldr_q_uoff(30, SP, col_fn_red_acc_off(node_count, 0, 4));
            asm.ldr_q_uoff(31, SP, col_fn_red_acc_off(node_count, 0, 6));
        }

        let mut free_v_mask: u32 = A64_ALLOC_FP_MASK;
        let mut node_v: Vec<Option<u8>> = vec![None; node_count];

        let vec_loop_top = asm.pos();
        asm.add_imm(X9, X24, 2);
        asm.cmp_x(X9, X25);
        let vec_exit_patch = asm.b_cond_placeholder(CC_HI);

        for (idx, frame) in unit_nodes.iter().enumerate() {
            if !eval_in_loop.get(idx).copied().unwrap_or(false)
                || phases.get(idx).copied() != Some(A64ColFuncPhase::Column)
            {
                continue;
            }
            let a = frame.in_a as usize;
            let b = frame.in_b as usize;
            let off = col_fn_node_off(idx);
            let off_a = col_fn_node_off(a);
            let off_b = col_fn_node_off(b);

            match frame.opcode {
                Opcode::RegionColumn => {
                    let slot = a;
                    let base_gpr = if let Some(g) = slot_base_gpr.get(slot).copied().flatten() {
                        g
                    } else {
                        asm.ldr_x_uoff(X9, X28_META, sc_region_off(slot, 0) as u32);
                        X9
                    };
                    let dst = neon_alloc_v_slot(idx, &mut free_v_mask, &mut node_v);
                    if elems.get(idx).copied() == Some(ElemType::BoolMask) {
                        // Load 2 `BoolMask` bytes and expand each to `0` or `0xFFFF_FFFF_FFFF_FFFF`.
                        asm.ldrh_reg(X10, base_gpr, X24);
                        asm.and_low_bits(X11, X10, 8);
                        asm.cmp_imm(X11, 0);
                        asm.csetm_x(X11, CC_NE);
                        asm.ins_vd_x(dst, 0, X11);
                        asm.lsr_imm(X10, X10, 8);
                        asm.cmp_imm(X10, 0);
                        asm.csetm_x(X10, CC_NE);
                        asm.ins_vd_x(dst, 1, X10);
                    } else {
                        asm.add_x_lsl(X10, base_gpr, X24, 3);
                        asm.ldr_q_uoff(dst, X10, 0);
                    }
                    if dst == 0 {
                        asm.str_q_uoff(0, SP, off);
                    }
                }
                Opcode::RegionColumnStore => {
                    let (slot_raw, _) = frame.decode_in_a_u16_pair();
                    let slot = slot_raw as usize;
                    let rv = if let Some(r) = node_v.get(b).copied().flatten() {
                        r
                    } else {
                        asm.ldr_q_uoff(0, SP, off_b);
                        0
                    };
                    neon_free_if_dying(b, idx, &last_use, &mut free_v_mask, &mut node_v);
                    let base_gpr = if let Some(g) = slot_base_gpr.get(slot).copied().flatten() {
                        g
                    } else {
                        asm.ldr_x_uoff(X9, X28_META, sc_region_off(slot, 0) as u32);
                        X9
                    };
                    if elems.get(idx).copied() == Some(ElemType::BoolMask) {
                        asm.umov_x_vd(X10, rv, 0);
                        asm.cmp_imm(X10, 0);
                        asm.cset_x(X10, CC_NE);
                        asm.umov_x_vd(X11, rv, 1);
                        asm.cmp_imm(X11, 0);
                        asm.cset_x(X11, CC_NE);
                        asm.orr_x_lsl(X10, X10, X11, 8);
                        asm.strh_reg(X10, base_gpr, X24);
                    } else {
                        asm.add_x_lsl(X10, base_gpr, X24, 3);
                        asm.str_q_uoff(rv, X10, 0);
                    }
                }
                Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::Div => {
                    let ra = if let Some(r) = node_v.get(a).copied().flatten() {
                        r
                    } else {
                        asm.ldr_q_uoff(0, SP, off_a);
                        0
                    };
                    let rb = if let Some(r) = node_v.get(b).copied().flatten() {
                        r
                    } else if b == a {
                        ra
                    } else {
                        asm.ldr_q_uoff(1, SP, off_b);
                        1
                    };
                    neon_free_if_dying(a, idx, &last_use, &mut free_v_mask, &mut node_v);
                    if b != a {
                        neon_free_if_dying(b, idx, &last_use, &mut free_v_mask, &mut node_v);
                    }
                    let dst = neon_alloc_v_slot(idx, &mut free_v_mask, &mut node_v);
                    match frame.opcode {
                        Opcode::Add => asm.fadd_v2d(dst, ra, rb),
                        Opcode::Sub => asm.fsub_v2d(dst, ra, rb),
                        Opcode::Mul => asm.fmul_v2d(dst, ra, rb),
                        _ => asm.fdiv_v2d(dst, ra, rb),
                    }
                    if dst == 0 {
                        asm.str_q_uoff(0, SP, off);
                    }
                }
                Opcode::Min | Opcode::Max => {
                    let ra = if let Some(r) = node_v.get(a).copied().flatten() {
                        r
                    } else {
                        asm.ldr_q_uoff(0, SP, off_a);
                        0
                    };
                    let rb = if let Some(r) = node_v.get(b).copied().flatten() {
                        r
                    } else if b == a {
                        ra
                    } else {
                        asm.ldr_q_uoff(1, SP, off_b);
                        1
                    };
                    neon_free_if_dying(a, idx, &last_use, &mut free_v_mask, &mut node_v);
                    if b != a {
                        neon_free_if_dying(b, idx, &last_use, &mut free_v_mask, &mut node_v);
                    }
                    let dst = neon_alloc_v_slot(idx, &mut free_v_mask, &mut node_v);
                    if frame.opcode == Opcode::Min {
                        asm.fcmgt_v2d(2, rb, ra);
                    } else {
                        asm.fcmgt_v2d(2, ra, rb);
                    }
                    asm.bsl_v16b(2, ra, rb);
                    if dst == 0 {
                        asm.str_q_uoff(2, SP, off);
                    } else {
                        asm.mov_v16b(dst, 2);
                    }
                }
                Opcode::Fma => {
                    let (in_b, in_c) = frame.decode_fma_bc();
                    let b_idx = in_b as usize;
                    let c_idx = in_c as usize;
                    let ra = if let Some(r) = node_v.get(a).copied().flatten() {
                        r
                    } else {
                        asm.ldr_q_uoff(0, SP, off_a);
                        0
                    };
                    let rb = if let Some(r) = node_v.get(b_idx).copied().flatten() {
                        r
                    } else if b_idx == a {
                        ra
                    } else {
                        asm.ldr_q_uoff(1, SP, col_fn_node_off(b_idx));
                        1
                    };
                    let rc = if let Some(r) = node_v.get(c_idx).copied().flatten() {
                        r
                    } else if c_idx == a {
                        ra
                    } else if c_idx == b_idx {
                        rb
                    } else {
                        asm.ldr_q_uoff(2, SP, col_fn_node_off(c_idx));
                        2
                    };
                    neon_free_if_dying(a, idx, &last_use, &mut free_v_mask, &mut node_v);
                    if b_idx != a {
                        neon_free_if_dying(b_idx, idx, &last_use, &mut free_v_mask, &mut node_v);
                    }
                    if c_idx != a && c_idx != b_idx {
                        neon_free_if_dying(c_idx, idx, &last_use, &mut free_v_mask, &mut node_v);
                    }
                    let dst = neon_alloc_v_slot(idx, &mut free_v_mask, &mut node_v);
                    if dst == rc && dst != 0 {
                        asm.fmla_v2d(dst, ra, rb);
                    } else if dst != 0 && dst != ra && dst != rb {
                        asm.mov_v16b(dst, rc);
                        asm.fmla_v2d(dst, ra, rb);
                    } else {
                        asm.mov_v16b(3, rc);
                        asm.fmla_v2d(3, ra, rb);
                        if dst == 0 {
                            asm.str_q_uoff(3, SP, off);
                        } else {
                            asm.mov_v16b(dst, 3);
                        }
                    }
                }
                Opcode::CmpGt | Opcode::CmpLt | Opcode::CmpEq => {
                    let ra = if let Some(r) = node_v.get(a).copied().flatten() {
                        r
                    } else {
                        asm.ldr_q_uoff(0, SP, off_a);
                        0
                    };
                    let rb = if let Some(r) = node_v.get(b).copied().flatten() {
                        r
                    } else if b == a {
                        ra
                    } else {
                        asm.ldr_q_uoff(1, SP, off_b);
                        1
                    };
                    neon_free_if_dying(a, idx, &last_use, &mut free_v_mask, &mut node_v);
                    if b != a {
                        neon_free_if_dying(b, idx, &last_use, &mut free_v_mask, &mut node_v);
                    }
                    let dst = neon_alloc_v_slot(idx, &mut free_v_mask, &mut node_v);
                    match frame.opcode {
                        Opcode::CmpGt => asm.fcmgt_v2d(dst, ra, rb),
                        Opcode::CmpLt => asm.fcmgt_v2d(dst, rb, ra),
                        _ => asm.fcmeq_v2d(dst, ra, rb),
                    }
                    if dst == 0 {
                        asm.str_q_uoff(0, SP, off);
                    }
                }
                Opcode::SelectZero | Opcode::MaskAnd | Opcode::MaskOr => {
                    let ra = if let Some(r) = node_v.get(a).copied().flatten() {
                        r
                    } else {
                        asm.ldr_q_uoff(0, SP, off_a);
                        0
                    };
                    let rb = if let Some(r) = node_v.get(b).copied().flatten() {
                        r
                    } else if b == a {
                        ra
                    } else {
                        asm.ldr_q_uoff(1, SP, off_b);
                        1
                    };
                    neon_free_if_dying(a, idx, &last_use, &mut free_v_mask, &mut node_v);
                    if b != a {
                        neon_free_if_dying(b, idx, &last_use, &mut free_v_mask, &mut node_v);
                    }
                    let dst = neon_alloc_v_slot(idx, &mut free_v_mask, &mut node_v);
                    if frame.opcode == Opcode::MaskOr {
                        asm.orr_v16b(dst, ra, rb);
                    } else {
                        asm.and_v16b(dst, ra, rb);
                    }
                    if dst == 0 {
                        asm.str_q_uoff(0, SP, off);
                    }
                }
                Opcode::Abs | Opcode::Sqrt | Opcode::Floor | Opcode::Ceil => {
                    let ra = if let Some(r) = node_v.get(a).copied().flatten() {
                        r
                    } else {
                        asm.ldr_q_uoff(0, SP, off_a);
                        0
                    };
                    neon_free_if_dying(a, idx, &last_use, &mut free_v_mask, &mut node_v);
                    let dst = neon_alloc_v_slot(idx, &mut free_v_mask, &mut node_v);
                    match frame.opcode {
                        Opcode::Abs => asm.fabs_v2d(dst, ra),
                        Opcode::Sqrt => asm.fsqrt_v2d(dst, ra),
                        Opcode::Floor => asm.frintm_v2d(dst, ra),
                        _ => asm.frintp_v2d(dst, ra),
                    }
                    if dst == 0 {
                        asm.str_q_uoff(0, SP, off);
                    }
                }
                Opcode::Ln | Opcode::Exp => {
                    if let Some(ra) = node_v.get(a).copied().flatten() {
                        asm.mov_v16b(0, ra);
                    } else {
                        asm.ldr_q_uoff(0, SP, off_a);
                    }
                    neon_free_if_dying(a, idx, &last_use, &mut free_v_mask, &mut node_v);
                    let bl_pos = asm.bl_placeholder();
                    patches.stub_patches.push((
                        bl_pos,
                        if frame.opcode == Opcode::Ln {
                            A64StubKind::NeonLn
                        } else {
                            A64StubKind::NeonExp
                        },
                        false,
                    ));
                    let dst = neon_alloc_v_slot(idx, &mut free_v_mask, &mut node_v);
                    if dst == 0 {
                        asm.str_q_uoff(0, SP, off);
                    } else {
                        asm.mov_v16b(dst, 0);
                    }
                }
                _ => {}
            }
        }

        if let [spec] = reductions.as_slice() {
            let r_in = if let Some(r) = node_v.get(spec.reduce_input_idx).copied().flatten() {
                r
            } else {
                asm.ldr_q_uoff(0, SP, col_fn_node_off(spec.reduce_input_idx));
                0
            };
            match spec.reduction {
                AotReduction::Sum => {
                    asm.and_low_bits(X9, X26, 2);
                    asm.cmp_imm(X9, 1);
                    let p_eq1 = asm.b_cond_placeholder(CC_EQ);
                    let p_hi1 = asm.b_cond_placeholder(CC_HI);
                    asm.fadd_v2d(28, 28, r_in);
                    let p_done0 = asm.b_placeholder();
                    let pos1 = asm.pos();
                    asm.patch_b_cond(p_eq1, pos1)?;
                    asm.fadd_v2d(29, 29, r_in);
                    let p_done1 = asm.b_placeholder();
                    let pos_hi = asm.pos();
                    asm.patch_b_cond(p_hi1, pos_hi)?;
                    asm.cmp_imm(X9, 2);
                    let p_eq3 = asm.b_cond_placeholder(CC_NE);
                    asm.fadd_v2d(30, 30, r_in);
                    let p_done2 = asm.b_placeholder();
                    let pos3 = asm.pos();
                    asm.patch_b_cond(p_eq3, pos3)?;
                    asm.fadd_v2d(31, 31, r_in);
                    let pos_done = asm.pos();
                    asm.patch_b(p_done0, pos_done)?;
                    asm.patch_b(p_done1, pos_done)?;
                    asm.patch_b(p_done2, pos_done)?;
                    asm.add_imm(X26, X26, 1);
                }
                AotReduction::Max => {
                    asm.fmaxnm_v2d(28, 28, r_in);
                    asm.add_imm(X26, X26, 1);
                }
                AotReduction::Min => {
                    asm.fminnm_v2d(28, 28, r_in);
                    asm.add_imm(X26, X26, 1);
                }
            }
        } else if !reductions.is_empty() {
            for spec in &reductions {
                if let Some(r) = node_v.get(spec.reduce_input_idx).copied().flatten() {
                    asm.str_q_uoff(r, SP, col_fn_node_off(spec.reduce_input_idx));
                }
            }
            asm.and_low_bits(X9, X26, 2);
            asm.lsl_imm(X9, X9, 4);
            asm.add_imm(X26, X26, 1);
            for (red_k, spec) in reductions.iter().enumerate() {
                let off_in = col_fn_node_off(spec.reduce_input_idx);
                let acc0 = col_fn_red_acc_off(node_count, red_k, 0);
                asm.ldr_q_uoff(0, SP, off_in);
                match spec.reduction {
                    AotReduction::Sum => {
                        asm.addr_uoff(X10, SP, acc0);
                        asm.add_x(X10, X10, X9);
                        asm.ldr_q_uoff(1, X10, 0);
                        asm.fadd_v2d(1, 1, 0);
                        asm.str_q_uoff(1, X10, 0);
                    }
                    AotReduction::Max => {
                        asm.ldr_q_uoff(1, SP, acc0);
                        asm.fmaxnm_v2d(1, 1, 0);
                        asm.str_q_uoff(1, SP, acc0);
                    }
                    AotReduction::Min => {
                        asm.ldr_q_uoff(1, SP, acc0);
                        asm.fminnm_v2d(1, 1, 0);
                        asm.str_q_uoff(1, SP, acc0);
                    }
                }
            }
        }

        asm.add_imm(X24, X24, 2);
        asm.b_to(vec_loop_top)?;

        let vec_exit_pos = asm.pos();
        asm.patch_b_cond(vec_exit_patch, vec_exit_pos)?;

        if reductions.len() == 1 {
            asm.str_q_uoff(28, SP, col_fn_red_acc_off(node_count, 0, 0));
            if reductions.first().map(|s| s.reduction) == Some(AotReduction::Sum) {
                asm.str_q_uoff(29, SP, col_fn_red_acc_off(node_count, 0, 2));
                asm.str_q_uoff(30, SP, col_fn_red_acc_off(node_count, 0, 4));
                asm.str_q_uoff(31, SP, col_fn_red_acc_off(node_count, 0, 6));
            }
        }
        if !reductions.is_empty() {
            asm.lsl_imm(X26, X26, 1);
        }
    }

    // 9b. Scalar Cleanup / `FilterCompact` Loop (`x24 .. x25`).
    let scalar_top = asm.pos();
    asm.cmp_x(X24, X25);
    let scalar_exit_patch = asm.b_cond_placeholder(CC_HS);

    for (idx, frame) in unit_nodes.iter().enumerate() {
        if !eval_in_loop.get(idx).copied().unwrap_or(false)
            || phases.get(idx).copied() != Some(A64ColFuncPhase::Column)
        {
            continue;
        }
        let off = col_fn_node_off(idx);
        let off_a = col_fn_node_off(frame.in_a as usize);
        let off_b = col_fn_node_off(frame.in_b as usize);
        match frame.opcode {
            Opcode::RegionColumn => {
                let slot = frame.in_a as usize;
                let base_gpr = if let Some(g) = slot_base_gpr.get(slot).copied().flatten() {
                    g
                } else {
                    asm.ldr_x_uoff(X9, X28_META, sc_region_off(slot, 0) as u32);
                    X9
                };
                if elems.get(idx).copied() == Some(ElemType::BoolMask) {
                    asm.ldrb_reg(X10, base_gpr, X24);
                    asm.cmp_imm(X10, 0);
                    asm.csetm_x(X10, CC_NE);
                    asm.str_x_uoff(X10, SP, off);
                } else {
                    asm.ldr_d_reg_lsl3(0, base_gpr, X24);
                    asm.str_d_uoff(0, SP, off);
                }
            }
            Opcode::RegionColumnStore => {
                let (slot_raw, _) = frame.decode_in_a_u16_pair();
                let slot = slot_raw as usize;
                let base_gpr = if let Some(g) = slot_base_gpr.get(slot).copied().flatten() {
                    g
                } else {
                    asm.ldr_x_uoff(X9, X28_META, sc_region_off(slot, 0) as u32);
                    X9
                };
                if elems.get(idx).copied() == Some(ElemType::BoolMask) {
                    asm.ldr_x_uoff(X10, SP, off_b);
                    asm.cmp_imm(X10, 0);
                    asm.cset_x(X10, CC_NE);
                    asm.strb_reg(X10, base_gpr, X24);
                } else {
                    asm.ldr_d_uoff(0, SP, off_b);
                    asm.str_d_reg_lsl3(0, base_gpr, X24);
                }
            }
            Opcode::FilterCompact => {
                asm.ldr_d_uoff(0, SP, off_b);
                asm.str_d_uoff(0, SP, off);
            }
            Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::Div | Opcode::Min | Opcode::Max => {
                asm.ldr_d_uoff(0, SP, off_a);
                asm.ldr_d_uoff(1, SP, off_b);
                match frame.opcode {
                    Opcode::Add => asm.fadd_d(0, 0, 1),
                    Opcode::Sub => asm.fsub_d(0, 0, 1),
                    Opcode::Mul => asm.fmul_d(0, 0, 1),
                    Opcode::Div => asm.fdiv_d(0, 0, 1),
                    Opcode::Min => asm.fmin_tier0_d(0, 0, 1),
                    _ => asm.fmax_tier0_d(0, 0, 1),
                }
                asm.str_d_uoff(0, SP, off);
            }
            Opcode::Fma => {
                let (in_b, in_c) = frame.decode_fma_bc();
                asm.ldr_d_uoff(0, SP, off_a);
                asm.ldr_d_uoff(1, SP, col_fn_node_off(in_b as usize));
                asm.ldr_d_uoff(2, SP, col_fn_node_off(in_c as usize));
                asm.fmadd_d(0, 0, 1, 2);
                asm.str_d_uoff(0, SP, off);
            }
            Opcode::CmpGt | Opcode::CmpLt | Opcode::CmpEq => {
                asm.ldr_d_uoff(0, SP, off_a);
                asm.ldr_d_uoff(1, SP, off_b);
                asm.fcmp_d(0, 1);
                let cc = match frame.opcode {
                    Opcode::CmpGt => CC_GT,
                    Opcode::CmpLt => CC_MI,
                    _ => CC_EQ,
                };
                asm.csetm_x(X9, cc);
                asm.str_x_uoff(X9, SP, off);
            }
            Opcode::SelectZero | Opcode::MaskAnd => {
                asm.ldr_x_uoff(X9, SP, off_a);
                asm.ldr_x_uoff(X10, SP, off_b);
                asm.and_x(X9, X9, X10);
                asm.str_x_uoff(X9, SP, off);
            }
            Opcode::MaskOr => {
                asm.ldr_x_uoff(X9, SP, off_a);
                asm.ldr_x_uoff(X10, SP, off_b);
                asm.orr_x(X9, X9, X10);
                asm.str_x_uoff(X9, SP, off);
            }
            Opcode::Abs => {
                asm.ldr_d_uoff(0, SP, off_a);
                asm.fabs_d(0, 0);
                asm.str_d_uoff(0, SP, off);
            }
            Opcode::Sqrt => {
                asm.ldr_d_uoff(0, SP, off_a);
                asm.fsqrt_d(0, 0);
                asm.str_d_uoff(0, SP, off);
            }
            Opcode::Floor => {
                asm.ldr_d_uoff(0, SP, off_a);
                asm.frintm_d(0, 0);
                asm.str_d_uoff(0, SP, off);
            }
            Opcode::Ceil => {
                asm.ldr_d_uoff(0, SP, off_a);
                asm.frintp_d(0, 0);
                asm.str_d_uoff(0, SP, off);
            }
            Opcode::Ln | Opcode::Exp => {
                asm.ldr_d_uoff(0, SP, off_a);
                asm.dup_v2d_lane0(0, 0);
                let bl_pos = asm.bl_placeholder();
                patches.stub_patches.push((
                    bl_pos,
                    if frame.opcode == Opcode::Ln {
                        A64StubKind::NeonLn
                    } else {
                        A64StubKind::NeonExp
                    },
                    false,
                ));
                asm.str_d_uoff(0, SP, off);
            }
            _ => {}
        }
    }

    if !reductions.is_empty() {
        let emit_scalar_accum = |out: &mut Arm64Asm, red_k: usize, spec: A64ColFuncReduction| {
            let off_in = col_fn_node_off(spec.reduce_input_idx);
            let acc0 = col_fn_red_acc_off(node_count, red_k, 0);
            let acc4 = col_fn_red_acc_off(node_count, red_k, 4);
            out.ldr_d_uoff(1, SP, off_in);
            match spec.reduction {
                AotReduction::Sum => {
                    out.addr_uoff(X10, SP, acc0);
                    out.ldr_d_reg_lsl3(0, X10, X9);
                    out.fadd_d(0, 0, 1);
                    out.str_d_reg_lsl3(0, X10, X9);
                }
                AotReduction::Max => {
                    out.ldr_d_uoff(0, SP, acc4);
                    out.fmaxnm_d(0, 0, 1);
                    out.str_d_uoff(0, SP, acc4);
                }
                AotReduction::Min => {
                    out.ldr_d_uoff(0, SP, acc4);
                    out.fminnm_d(0, 0, 1);
                    out.str_d_uoff(0, SP, acc4);
                }
            }
        };

        if let Some(mask_idx) = filter_mask_node {
            if reductions.iter().any(|r| !r.is_compacted) {
                asm.and_low_bits(X9, X24, 3);
                for (red_k, &spec) in reductions.iter().enumerate() {
                    if !spec.is_compacted {
                        emit_scalar_accum(asm, red_k, spec);
                    }
                }
            }
            if reductions.iter().any(|r| r.is_compacted) {
                asm.ldr_x_uoff(X9, SP, col_fn_node_off(mask_idx));
                let skip_patch = asm.cbz_placeholder(X9);
                asm.and_low_bits(X9, X26, 3);
                asm.add_imm(X26, X26, 1);
                for (red_k, &spec) in reductions.iter().enumerate() {
                    if spec.is_compacted {
                        emit_scalar_accum(asm, red_k, spec);
                    }
                }
                let after = asm.pos();
                asm.patch_b_cond(skip_patch, after)?;
            }
        } else {
            asm.and_low_bits(X9, X26, 3);
            asm.add_imm(X26, X26, 1);
            for (red_k, &spec) in reductions.iter().enumerate() {
                emit_scalar_accum(asm, red_k, spec);
            }
        }
    }

    asm.add_imm(X24, X24, 1);
    asm.b_to(scalar_top)?;

    let scalar_exit_pos = asm.pos();
    asm.patch_b_cond(scalar_exit_patch, scalar_exit_pos)?;

    // 10. Post-loop horizontal fold matching `stencil_reduce_sum_f64x8` BIT-FOR-BIT.
    for (red_k, spec) in reductions.iter().enumerate() {
        match spec.reduction {
            AotReduction::Sum => {
                asm.ldr_q_uoff(0, SP, col_fn_red_acc_off(node_count, red_k, 0));
                asm.ldr_q_uoff(1, SP, col_fn_red_acc_off(node_count, red_k, 2));
                asm.ldr_q_uoff(2, SP, col_fn_red_acc_off(node_count, red_k, 4));
                asm.ldr_q_uoff(3, SP, col_fn_red_acc_off(node_count, red_k, 6));
                asm.faddp_d_v2d(0, 0);
                asm.faddp_d_v2d(1, 1);
                asm.fadd_d(0, 0, 1);
                asm.faddp_d_v2d(1, 2);
                asm.fadd_d(0, 0, 1);
                asm.faddp_d_v2d(1, 3);
                asm.fadd_d(0, 0, 1);
            }
            AotReduction::Max => {
                asm.ldr_q_uoff(1, SP, col_fn_red_acc_off(node_count, red_k, 0));
                asm.fmaxnmp_d_v2d(1, 1);
                asm.ldr_d_uoff(0, SP, col_fn_red_acc_off(node_count, red_k, 4));
                asm.fmaxnm_d(0, 0, 1);
            }
            AotReduction::Min => {
                asm.ldr_q_uoff(1, SP, col_fn_red_acc_off(node_count, red_k, 0));
                asm.fminnmp_d_v2d(1, 1);
                asm.ldr_d_uoff(0, SP, col_fn_red_acc_off(node_count, red_k, 4));
                asm.fminnm_d(0, 0, 1);
            }
        }
        asm.str_d_uoff(0, SP, col_fn_node_off(spec.reduce_idx));
    }

    // 11. Post-reduction scalar epilogue nodes.
    for &idx in &post_reduce_nodes {
        let Some(frame) = unit_nodes.get(idx) else {
            continue;
        };
        emit_a64_col_scalar_node(
            asm,
            frame,
            idx,
            &elems,
            &used_as_col_scalar,
            &mut local_node_off,
            true,
            patches,
        )?;
    }

    // 12. Epilogue: load return value in `x0`, restore stack & callee-saved GPRs, restore `x27`, `ret`.
    if sig.ret_elem.is_some() {
        if let Some(ret_idx) = return_node {
            asm.ldr_x_uoff(X0, SP, col_fn_node_off(ret_idx));
            if elems.get(ret_idx).copied() == Some(ElemType::BoolMask)
                && used_as_col_scalar.get(ret_idx).copied().unwrap_or(false)
            {
                asm.cmp_imm(X0, 0);
                asm.cset_x(X0, CC_NE);
            }
        }
    }
    asm.add_sp(frame_bytes);
    asm.ldp_post(X25, X26, SP, 16);
    asm.ldp_post(X23, X24, SP, 16);
    asm.ldp_post(X21, X22, SP, 16);
    asm.ldp_post(X19, X20, SP, 16);
    asm.ldp_post(X29_FP, X30_LR, SP, 16);
    asm.mov_imm64(X16, u64::from(budget_delta_u32));
    asm.add_x(X27_BUDGET, X27_BUDGET, X16);
    asm.ret();

    Ok(simd_vectorized)
}

// =========================================================================
// Structured Program Compiler Entry (`compile_aarch64_structured`)
// =========================================================================

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "single-pass AArch64 structured/function/bridged ELF64 compiler with PF_R rodata"
)]
fn compile_aarch64_structured(
    program: &RulProgram,
    summary: &VerifiedSummary,
    verify_ns: u64,
    t_cg: Instant,
    export_meta: Option<&ExportMetadata>,
    target: AotTarget,
    dylib_id: Option<&str>,
    target_cpu: TargetCpu,
    cpu_features: AotCpuFeatures,
    rl_sha256: [u8; 32],
) -> Result<(Vec<u8>, AotCompileReport), AotError> {
    let is_macos = target.is_macho();
    let shared_lib = export_meta.is_some();
    if !program.arenas.is_empty() {
        return Err(AotError::UnsupportedGraph(
            "structured control-flow AOT requires scalar-only programs without columnar arenas",
        ));
    }
    let scan = ScProgramFlags::scan_program(program)?;
    let flags = scan.flags;
    if !flags.func_mode && program.nodes.len() > 65_536 {
        return Err(AotError::UnsupportedGraph(
            "structured control-flow AOT exceeds 65,536-node stack frame limit",
        ));
    }
    if program.nodes.get(program.output_node as usize).is_none() {
        return Err(AotError::UnsupportedGraph("invalid output node index"));
    }
    if summary.output_shape != ValueShape::Scalar {
        return Err(AotError::UnsupportedGraph(
            "structured control-flow AOT requires scalar output_node",
        ));
    }

    let ffi_meta = program
        .decode_ffi_meta()
        .map_err(|_e| AotError::UnsupportedGraph("invalid Section 5c ffi_meta"))?;

    let mut regions: [Option<AotRegionDecl>; MAX_REGION_SLOTS] = [None; MAX_REGION_SLOTS];
    let mut raw_chans: [Option<ChanDeclInfo>; MAX_CHAN_SLOTS] = [None; MAX_CHAN_SLOTS];
    let mut has_any_region = false;
    let mut output_region_slot: Option<usize> = None;
    let mut func_sigs_raw: Vec<FuncSigInfo> = Vec::new();
    let mut raw_func_proof_windows: Vec<(u16, (u32, u32))> = Vec::new();
    let mut raw_const_segs: Vec<(usize, AotConstSeg)> = Vec::new();
    let mut raw_br_tables: Vec<(usize, AotBrTable)> = Vec::new();
    let mut raw_call_tables: Vec<(usize, Vec<usize>)> = Vec::new();

    for proof in &program.proofs {
        match proof.rule_kind {
            ProofRuleKind::RegionDecl => {
                let Some((elem, role)) = ProofEntry::decode_region_decl_witness(proof.witness_node)
                else {
                    return Err(AotError::UnsupportedGraph("invalid RegionDecl witness"));
                };
                let slot = usize::from(proof.target_arena);
                if let Some(entry) = regions.get_mut(slot) {
                    *entry = Some(AotRegionDecl {
                        min_len: u64::from(proof.bound_lo),
                        max_len: u64::from(proof.bound_hi),
                        elem,
                        role,
                    });
                    has_any_region = true;
                    if role == RegionRole::Output {
                        output_region_slot = Some(slot);
                    }
                }
            }
            ProofRuleKind::FuncSig => {
                let sig = proof
                    .decode_func_sig()
                    .ok_or(AotError::UnsupportedGraph("invalid FuncSig proof"))?;
                func_sigs_raw.push(sig);
            }
            ProofRuleKind::FuncProofBase => {
                raw_func_proof_windows.push((proof.target_arena, (proof.bound_lo, proof.bound_hi)));
            }
            ProofRuleKind::ConstDataSeg => {
                raw_const_segs.push((
                    usize::from(proof.target_arena),
                    AotConstSeg {
                        offset: proof.bound_lo,
                        len: proof.bound_hi,
                    },
                ));
            }
            ProofRuleKind::BrTableSpec => {
                let lo = proof.bound_lo as usize;
                let count = proof.bound_hi as usize;
                let slice = program
                    .const_data
                    .get(lo..lo.saturating_add(count.saturating_mul(4)))
                    .ok_or(AotError::UnsupportedGraph("BrTableSpec payload OOB"))?;
                let mut case_depths = Vec::with_capacity(count);
                for chunk in slice.as_chunks::<4>().0 {
                    case_depths.push(u32::from_le_bytes(*chunk) as usize);
                }
                raw_br_tables.push((
                    proof.witness_node as usize,
                    AotBrTable {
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
                    .ok_or(AotError::UnsupportedGraph("CallTable payload OOB"))?;
                let mut func_ids = Vec::with_capacity(count);
                for chunk in slice.as_chunks::<4>().0 {
                    func_ids.push(u32::from_le_bytes(*chunk) as usize);
                }
                raw_call_tables.push((usize::from(proof.target_arena), func_ids));
            }
            ProofRuleKind::ChanDecl => {
                let info = proof
                    .decode_chan_decl()
                    .ok_or(AotError::UnsupportedGraph("invalid ChanDecl proof"))?;
                if let Some(entry) = raw_chans.get_mut(usize::from(info.slot)) {
                    *entry = Some(info);
                }
            }
            _ => {}
        }
    }

    let func_count = func_sigs_raw.len();
    let mut func_sigs: Vec<Option<FuncSigInfo>> = vec![None; func_count];
    for sig in func_sigs_raw {
        if let Some(slot) = func_sigs.get_mut(usize::from(sig.func_id)) {
            *slot = Some(sig);
        }
    }
    let mut const_segs = vec![AotConstSeg { offset: 0, len: 0 }; raw_const_segs.len()];
    for (id, seg) in raw_const_segs {
        if let Some(slot) = const_segs.get_mut(id) {
            *slot = seg;
        }
    }
    let mut br_tables = vec![
        AotBrTable {
            default_depth: 0,
            case_depths: Vec::new(),
        };
        raw_br_tables.len()
    ];
    for (id, bt) in raw_br_tables {
        if let Some(slot) = br_tables.get_mut(id) {
            *slot = bt;
        }
    }
    let dummy_sig = FuncSigInfo {
        func_id: 0,
        arity: 0,
        params: [ElemType::I64; 4],
        ret_elem: None,
    };
    let mut call_tables = vec![
        AotCallTable {
            sig: dummy_sig,
            func_ids: Vec::new(),
        };
        raw_call_tables.len()
    ];
    for (id, func_ids) in raw_call_tables {
        let rep_sig = func_ids
            .first()
            .and_then(|&fid| func_sigs.get(fid).copied().flatten())
            .ok_or(AotError::UnsupportedGraph("CallTable missing FuncSig"))?;
        if let Some(slot) = call_tables.get_mut(id) {
            *slot = AotCallTable {
                sig: rep_sig,
                func_ids,
            };
        }
    }

    let mut chans: [Option<AotChanDecl>; MAX_CHAN_SLOTS] = [None; MAX_CHAN_SLOTS];
    let mut chan_cursor: u64 = 0;
    for (slot, opt_info) in raw_chans.iter().enumerate() {
        let Some(info) = *opt_info else {
            continue;
        };
        if let Some(entry) = chans.get_mut(slot) {
            *entry = Some(AotChanDecl {
                capacity: info.capacity,
                kind: info.kind,
                elem: info.elem,
                byte_offset: chan_cursor,
            });
            chan_cursor = chan_cursor.saturating_add(chan_block_bytes(info.capacity));
        }
    }
    let task_table_offset = chan_cursor;
    let has_task_table = flags.has_task_spawn_or_join;
    let shared_trap_code_offset = task_table_offset
        .saturating_add((MAX_LIVE_TASKS as u64).saturating_mul(A64_TASK_SLOT_BYTES));
    let shared_conc_cursor = if has_task_table {
        if shared_lib {
            shared_trap_code_offset.saturating_add(8)
        } else {
            shared_trap_code_offset
        }
    } else {
        chan_cursor
    };
    let shared_conc_cursor = if is_macos && chans.iter().any(Option::is_some) {
        let sync_off = (shared_conc_cursor.saturating_add(15)) & !15;
        sync_off.saturating_add(128) // 64B pthread_mutex_t + 48B pthread_cond_t (+ 16B pad)
    } else {
        shared_conc_cursor
    };
    let total_chan_bytes = if shared_conc_cursor == 0 {
        0
    } else {
        page_align_u64(is_macos, shared_conc_cursor)
    };
    let use_pthread_workers =
        flags.has_task_spawn_or_join && (is_macos || shared_lib || !program.ffi_meta.is_empty());
    let (effective_ffi_meta, pthread_create_got_id, pthread_join_got_id) =
        if !is_macos && use_pthread_workers {
            let (eff, pt_c, pt_j) = build_pthread_augmented_ffi_meta(&ffi_meta, false)?;
            (eff, Some(pt_c), Some(pt_j))
        } else {
            (ffi_meta.clone(), None, None)
        };

    let proof_count = u32::try_from(program.proofs.len()).unwrap_or(u32::MAX);
    let default_proof_window = (0, proof_count.min(255));
    let mut func_proof_windows: Vec<(u32, u32)> = vec![default_proof_window; func_count];
    for (fid, window) in raw_func_proof_windows {
        if let Some(slot) = func_proof_windows.get_mut(usize::from(fid)) {
            *slot = window;
        }
    }
    let tables = AotDispatchTables {
        const_segs,
        br_tables,
        call_tables,
        chans,
        task_table_offset,
        shared_trap_code_offset,
        has_task_table,
        total_chan_bytes,
        ffi_meta,
        pthread_create_got_id,
        pthread_join_got_id,
        shared_lib,
        func_proof_windows,
    };

    let mut sha256_plans: Vec<Option<Sha256CompressPlan>> = vec![None; func_count];
    let mut has_any_sha256 = false;
    if flags.func_mode {
        for &(func_id, fn_start, fn_end, is_columnar_kernel) in &scan.func_spans {
            if is_columnar_kernel {
                continue;
            }
            if let (Some(sig), Some(unit_slice)) = (
                func_sigs.get(func_id).copied().flatten(),
                program.nodes.get(fn_start..=fn_end),
            ) {
                if let Some(plan) = detect_sha256_compress_func(unit_slice, &regions, sig) {
                    if let Some(slot) = sha256_plans.get_mut(func_id) {
                        *slot = Some(plan);
                        has_any_sha256 = true;
                    }
                }
            }
        }
    }

    let has_any_ln_or_exp = program
        .nodes
        .iter()
        .any(|n| matches!(n.opcode, Opcode::Ln | Opcode::Exp));
    let has_rodata = !program.const_data.is_empty()
        || !tables.br_tables.is_empty()
        || !tables.call_tables.is_empty()
        || has_any_ln_or_exp
        || has_any_sha256;

    let dyn_prep = if is_macos {
        None
    } else if let Some(exports) = export_meta {
        Some(prepare_aarch64_shared_lib_elf64_prefix(
            &effective_ffi_meta,
            exports,
            has_rodata,
        )?)
    } else if !use_pthread_workers && program.ffi_meta.is_empty() {
        None
    } else {
        Some(prepare_aarch64_dynamic_elf64_prefix(
            &effective_ffi_meta,
            has_rodata,
        )?)
    };
    let code_offset = if let Some(ref prep) = dyn_prep {
        prep.text_file_offset
    } else if has_rodata {
        ELF_EHDR_SIZE + 2 * ELF_PHDR_SIZE
    } else {
        ELF_CODE_OFFSET
    };
    let text_vaddr = if let Some(ref prep) = dyn_prep {
        prep.text_vaddr
    } else {
        ELF_BASE_VADDR.saturating_add(code_offset as u64)
    };

    let mut asm = Arm64Asm::with_capacity(512 + program.nodes.len().saturating_mul(6));
    asm.shared_lib_trap = shared_lib;
    asm.is_macos = is_macos;
    let mut patches = A64PatchLists {
        call_patches: Vec::new(),
        func_addr_patches: Vec::new(),
        call_table_patches: Vec::new(),
        const_data_patches: Vec::new(),
        stub_patches: Vec::new(),
        worker_trampoline_patches: Vec::new(),
        pthread_trampoline_adrp_patches: Vec::new(),
        got_patches: Vec::new(),
        shared_pool_adrp_patches: Vec::new(),
        shared_fini_adrp_patches: Vec::new(),
        shared_dso_hdr_adrp_patches: Vec::new(),
        br_tables: Vec::new(),
        sha256_k_adrp_patches: Vec::new(),
    };
    let mut func_offsets: Vec<Option<usize>> = vec![None; func_count];
    thread_local! {
        static A64_SCRATCH_TLS: std::cell::RefCell<Option<ScUnitScratch>> =
            const { std::cell::RefCell::new(None) };
    }
    struct A64ScratchGuard(Option<ScUnitScratch>);
    impl Drop for A64ScratchGuard {
        fn drop(&mut self) {
            if let Some(s) = self.0.take() {
                let _ = A64_SCRATCH_TLS.try_with(|cell| {
                    if let Ok(mut slot) = cell.try_borrow_mut() {
                        *slot = Some(s);
                    }
                });
            }
        }
    }
    let taken_scratch = A64_SCRATCH_TLS
        .try_with(|cell| cell.try_borrow_mut().ok().and_then(|mut s| s.take()))
        .ok()
        .flatten();
    let mut scratch_guard = A64ScratchGuard(Some(match taken_scratch {
        Some(mut s) => {
            s.configure(flags);
            s
        }
        None => ScUnitScratch::new(flags),
    }));
    let scratch = scratch_guard
        .0
        .as_mut()
        .ok_or(AotError::UnsupportedGraph("missing scratch pool"))?;
    let mut any_simd_vectorized = false;
    let mut export_stub_spans: Vec<(usize, usize)> = Vec::new();
    let mut landing_adrp_patches: Vec<usize> = Vec::new();
    let mut trap_landing_off: usize = 0;
    let mut shared_pool_fini_off: Option<usize> = None;

    if flags.func_mode {
        let guard_bytes = if is_macos { MACOS_VM_PAGE_SIZE } else { 4096 };
        let stack_total_bytes = u64::from(MAX_STACK_UNITS)
            .saturating_mul(8)
            .saturating_add(guard_bytes);
        if let Some(exports) = export_meta {
            while (asm.pos() & 15) != 0 {
                asm.nop();
            }
            let pool_acquire_off = asm.pos();
            emit_a64_shared_ctx_pool_acquire(&mut asm, &mut patches)?;
            while (asm.pos() & 15) != 0 {
                asm.nop();
            }
            let fini_off = asm.pos();
            emit_a64_shared_ctx_pool_fini(&mut asm, stack_total_bytes, &mut patches)?;
            shared_pool_fini_off = Some(fini_off);

            while (asm.pos() & 15) != 0 {
                asm.nop();
            }
            trap_landing_off = asm.pos();
            let epilogue_off = emit_a64_shared_trap_and_epilogue(
                &mut asm,
                flags.needs_vfd_table,
                flags.has_epoll_create,
                &tables,
                stack_total_bytes,
                &mut patches,
            )?;
            for exp in &exports.exports {
                while (asm.pos() & 15) != 0 {
                    asm.nop();
                }
                let stub_start = asm.pos();
                emit_a64_shared_export_stub(
                    &mut asm,
                    program,
                    exp,
                    &regions,
                    &tables,
                    flags.needs_path_scratch,
                    flags.needs_vfd_table,
                    stack_total_bytes,
                    pool_acquire_off,
                    epilogue_off,
                    &mut landing_adrp_patches,
                    &mut patches,
                )?;
                let stub_len = asm.pos().saturating_sub(stub_start);
                export_stub_spans.push((stub_start, stub_len));
            }
        } else {
            // 1. Entry stub `_start` / `_main`: capture `[argc, argv...]`, map global `x28` page(s).
            if is_macos {
                asm.emit_darwin_lc_main_init_sp(X19)?;
            } else {
                asm.mov_from_sp(X19);
            }
            emit_a64_map_x28(&mut asm, flags.needs_path_scratch, flags.needs_vfd_table);
            asm.str_x_uoff(X19, X28_META, SC_INIT_RSP_OFF as u32);
            let need_runtime_sha_probe =
                has_any_sha256 && !(cpu_features.arm_sha2 && !test_force_sha256_scalar_fallback());
            if is_macos {
                if need_runtime_sha_probe {
                    let feat = if test_force_sha256_scalar_fallback() {
                        SC_CPU_FEAT_PROBED as u16
                    } else {
                        (SC_CPU_FEAT_PROBED | SC_CPU_FEAT_SHA256) as u16
                    };
                    asm.movz(X9, feat, 0);
                    asm.str_x_uoff(X9, X28_META, SC_CPU_FEATURES_OFF as u32);
                }
            } else {
                let need_vdso = program
                    .nodes
                    .iter()
                    .any(|n| n.opcode == Opcode::SysClockGettime);
                if need_vdso || need_runtime_sha_probe {
                    emit_a64_resolve_startup_auxv(&mut asm, need_vdso, need_runtime_sha_probe)?;
                }
            }

            // 2. Map private stack (`8 * MAX_STACK_UNITS + guard_bytes`) with bottom `PROT_NONE` guard page.
            asm.mov_imm64(X1, stack_total_bytes);
            asm.sys_mmap_anon_x1();
            asm.mov_x(X19, X0); // stack base
            asm.movz(X1, guard_bytes as u16, 0);
            asm.movz(X2, 0, 0);
            if is_macos {
                asm.darwin_call(DarwinSym::Mprotect);
                asm.cmp_w_imm(X0, 0);
                asm.b_cond_insns(CC_EQ, 4);
                asm.sys_exit_group(AOT_EXIT_REGION_OOM as u32);
            } else {
                asm.movz(X8, SYS_MPROTECT as u16, 0);
                asm.svc0();
                asm.cmn_imm(X0, 4095);
                asm.b_cond_insns(CC_LO, 4);
                asm.sys_exit_group(AOT_EXIT_REGION_OOM as u32);
            }

            // Switch `sp` and `fp` to top of private guarded stack (page-aligned -> 16-byte aligned).
            asm.mov_imm64(X9, stack_total_bytes);
            asm.add_x(X19, X19, X9);
            asm.mov_to_sp(X19);
            asm.mov_x(X29_FP, X19);

            if has_any_region {
                emit_a64_region_startup(&mut asm, &regions)?;
            }
            if tables.total_chan_bytes > 0 {
                emit_a64_chan_startup(
                    &mut asm,
                    &tables.chans,
                    tables.task_table_offset,
                    tables.has_task_table,
                    tables.total_chan_bytes,
                    a64_macos_chan_sync_offset(&tables),
                )?;
            }

            // 3. Initialize packed remaining depth + stack-unit budget in `x27`.
            let init_budget = (u64::from(MAX_CALL_DEPTH) << 22) | u64::from(MAX_STACK_UNITS);
            asm.mov_imm64(X27_BUDGET, init_budget);

            // 4. Call entry function (`func_count - 1`).
            let entry_func_id = func_count
                .checked_sub(1)
                .ok_or(AotError::UnsupportedGraph("empty function table"))?;
            let bl_entry = asm.bl_placeholder();
            patches.call_patches.push((bl_entry, entry_func_id));
            if flags.has_epoll_create && !is_macos {
                asm.mov_x(X19, X0); // preserve return value across IoUringFlushAll
                let bl_fl = asm.bl_placeholder();
                patches
                    .stub_patches
                    .push((bl_fl, A64StubKind::IoUringFlushAll, false));
                asm.mov_x(X0, X19);
            }

            if let Some(out_slot) = output_region_slot {
                asm.ldr_x_uoff(X9, X28_META, sc_region_off(out_slot, 0) as u32);
                asm.ldr_x_uoff(X10, X28_META, sc_region_off(out_slot, 8) as u32);
                asm.emit_write_all_stdout(X9, X10)?;
                asm.sys_exit_group(0);
            } else {
                asm.str_x_uoff(X0, X28_META, SC_SCRATCH_IO_OFF as u32);
                asm.addr_uoff(X9, X28_META, SC_SCRATCH_IO_OFF as u32);
                asm.movz(X10, 8, 0);
                asm.emit_write_all_stdout(X9, X10)?;
                asm.sys_exit_group(0);
            }
        }

        // 5. Emit each `Func..End` unit.
        let mut covered_nodes = 0usize;
        for &(func_id, fn_start, fn_end, is_columnar_kernel) in &scan.func_spans {
            if fn_start != covered_nodes {
                return Err(AotError::UnsupportedGraph(
                    "expected Func header at top level of function program",
                ));
            }
            let sig = func_sigs
                .get(func_id)
                .copied()
                .flatten()
                .ok_or(AotError::UnsupportedGraph("missing FuncSig in AOT"))?;
            while (asm.pos() & 15) != 0 {
                asm.nop();
            }
            if let Some(slot) = func_offsets.get_mut(func_id) {
                *slot = Some(asm.pos());
            }
            let unit_slice = program
                .nodes
                .get(fn_start..=fn_end)
                .ok_or(AotError::UnsupportedGraph("Func slice out of bounds"))?;
            if is_columnar_kernel {
                let used_neon = emit_sc_columnar_func_aarch64(
                    &mut asm,
                    unit_slice,
                    &regions,
                    sig,
                    &mut patches,
                )?;
                if used_neon {
                    any_simd_vectorized = true;
                }
            } else if let Some(plan) = sha256_plans.get(func_id).copied().flatten() {
                emit_a64_sha256_compress_func(
                    &mut asm,
                    unit_slice,
                    plan,
                    &mut patches,
                    cpu_features.arm_sha2,
                )?;
            } else {
                sc_emit_unit_aarch64(
                    &mut asm,
                    program,
                    unit_slice,
                    &regions,
                    &func_sigs,
                    &tables,
                    flags,
                    Some(sig),
                    output_region_slot,
                    &mut patches,
                    scratch,
                )?;
            }
            covered_nodes = fn_end + 1;
        }
        if covered_nodes != program.nodes.len() {
            return Err(AotError::UnsupportedGraph(
                "expected Func header at top level of function program",
            ));
        }
    } else {
        sc_emit_unit_aarch64(
            &mut asm,
            program,
            &program.nodes,
            &regions,
            &func_sigs,
            &tables,
            flags,
            None,
            output_region_slot,
            &mut patches,
            scratch,
        )?;
    }

    // 6. Emit shared child-thread trampoline and only the referenced out-of-line runtime stubs.
    let mut pthread_trampoline_off: Option<usize> = None;
    let mut worker_trap_patch_pair: Option<(usize, usize)> = None;
    if flags.has_task_spawn_or_join
        && (!patches.worker_trampoline_patches.is_empty()
            || !patches.pthread_trampoline_adrp_patches.is_empty())
    {
        while (asm.pos() & 15) != 0 {
            asm.nop();
        }
        let tramp_off = asm.pos();
        if use_pthread_workers {
            worker_trap_patch_pair = emit_a64_pthread_worker_trampoline(
                &mut asm,
                shared_lib,
                &tables.chans,
                tables.shared_trap_code_offset,
            )?;
            pthread_trampoline_off = Some(tramp_off);
        } else {
            emit_a64_worker_trampoline(&mut asm)?;
            for &patch_pos in &patches.worker_trampoline_patches {
                asm.patch_b_cond(patch_pos, tramp_off)?;
            }
        }
    }

    let mut used_stubs = [false; A64_STUB_COUNT];
    for &(_, kind, _) in &patches.stub_patches {
        if let Some(u) = used_stubs.get_mut(kind as usize) {
            *u = true;
        }
    }
    let mut stub_offsets: [Option<usize>; A64_STUB_COUNT] = [None; A64_STUB_COUNT];
    if flags.has_epoll_create && !is_macos {
        let single_threaded = !flags.has_task_spawn_or_join && !shared_lib;
        let io_uring_offs =
            crate::aot_io_uring::emit_aarch64_io_uring_bundle(&mut asm.code, single_threaded)?;
        if let Some(s) = stub_offsets.get_mut(A64StubKind::IoUringCreate as usize) {
            *s = Some(io_uring_offs.create);
        }
        if let Some(s) = stub_offsets.get_mut(A64StubKind::IoUringCtl as usize) {
            *s = Some(io_uring_offs.ctl);
        }
        if let Some(s) = stub_offsets.get_mut(A64StubKind::IoUringWait as usize) {
            *s = Some(io_uring_offs.wait);
        }
        if let Some(s) = stub_offsets.get_mut(A64StubKind::IoUringRead as usize) {
            *s = Some(io_uring_offs.read);
        }
        if let Some(s) = stub_offsets.get_mut(A64StubKind::IoUringWrite as usize) {
            *s = Some(io_uring_offs.write);
        }
        if let Some(s) = stub_offsets.get_mut(A64StubKind::IoUringClose as usize) {
            *s = Some(io_uring_offs.close);
        }
        if let Some(s) = stub_offsets.get_mut(A64StubKind::IoUringFlushAll as usize) {
            *s = Some(io_uring_offs.flush_all);
        }
    }
    let mut math_adrp_patches: Vec<usize> = Vec::new();
    let all_stubs = [
        A64StubKind::RegionNew,
        A64StubKind::RegionGrow,
        A64StubKind::RegionFree,
        A64StubKind::ExitOob71,
        A64StubKind::NeonLn,
        A64StubKind::NeonExp,
        A64StubKind::StackOverflow75,
        A64StubKind::SysRead,
        A64StubKind::SysWrite,
        A64StubKind::SysClose,
        A64StubKind::SysSetsockopt,
        A64StubKind::SysEpollCtl,
        A64StubKind::ChanSendRegion,
        A64StubKind::ChanTrySendRegion,
        A64StubKind::ChanRecvRegion,
        A64StubKind::ChanTryRecvRegion,
        A64StubKind::ChanBindEventfd,
        A64StubKind::ChanClose,
        A64StubKind::BulkCopyU8,
        A64StubKind::BulkEqU8,
        A64StubKind::BulkScanU8x1,
        A64StubKind::BulkScanU8x2,
        A64StubKind::BulkScanU8x3,
        A64StubKind::BulkScanU8x4,
    ];
    for kind in all_stubs {
        if !used_stubs.get(kind as usize).copied().unwrap_or(false) {
            continue;
        }
        while (asm.pos() & 15) != 0 {
            asm.nop();
        }
        let off = asm.pos();
        if let Some(slot) = stub_offsets.get_mut(kind as usize) {
            *slot = Some(off);
        }
        match kind {
            A64StubKind::RegionNew => emit_a64_region_new_stub(&mut asm, shared_lib)?,
            A64StubKind::RegionGrow => emit_a64_region_grow_stub(&mut asm, shared_lib)?,
            A64StubKind::RegionFree => emit_a64_region_free_stub(&mut asm, shared_lib)?,
            A64StubKind::ExitOob71 => asm.sys_exit_group(AOT_EXIT_GATHER_OOB as u32),
            A64StubKind::NeonLn => math_adrp_patches.push(emit_neon_ln_subroutine(&mut asm)),
            A64StubKind::NeonExp => math_adrp_patches.push(emit_neon_exp_subroutine(&mut asm)),
            A64StubKind::StackOverflow75 => asm.sys_exit_group(AOT_EXIT_STACK_OVERFLOW as u32),
            A64StubKind::SysRead => {
                emit_a64_sys_read_body(
                    &mut asm,
                    program.capability_mask,
                    flags.needs_vfd_table,
                    flags.has_epoll_create,
                    None,
                    &mut patches,
                )?;
                asm.ret();
            }
            A64StubKind::SysWrite => {
                emit_a64_sys_write_body(
                    &mut asm,
                    program.capability_mask,
                    flags.needs_vfd_table,
                    flags.has_epoll_create,
                    None,
                    &mut patches,
                )?;
                asm.ret();
            }
            A64StubKind::SysClose => {
                emit_a64_sys_close_body(
                    &mut asm,
                    flags.needs_vfd_table,
                    flags.has_epoll_create,
                    flags.has_chan_bind_eventfd,
                    &tables.chans,
                    &mut patches,
                )?;
                asm.ret();
            }
            A64StubKind::SysSetsockopt => {
                emit_a64_sys_setsockopt_body(&mut asm, flags.needs_vfd_table)?;
                asm.ret();
            }
            A64StubKind::SysEpollCtl => {
                emit_a64_sys_epoll_ctl_body(
                    &mut asm,
                    flags.needs_vfd_table,
                    flags.has_epoll_create,
                    &mut patches,
                )?;
                asm.ret();
            }
            A64StubKind::ChanSendRegion => {
                emit_a64_chan_send_region_stub(&mut asm, true, shared_lib)?;
            }
            A64StubKind::ChanTrySendRegion => {
                emit_a64_chan_send_region_stub(&mut asm, false, shared_lib)?;
            }
            A64StubKind::ChanRecvRegion => {
                emit_a64_chan_recv_region_stub(&mut asm, true, shared_lib)?;
            }
            A64StubKind::ChanTryRecvRegion => {
                emit_a64_chan_recv_region_stub(&mut asm, false, shared_lib)?;
            }
            A64StubKind::ChanBindEventfd => {
                emit_a64_chan_bind_eventfd_body(&mut asm, flags.needs_vfd_table)?;
                asm.ret();
            }
            A64StubKind::ChanClose => {
                emit_a64_chan_close_body(&mut asm)?;
                asm.ret();
            }
            A64StubKind::BulkCopyU8 => {
                emit_a64_bulk_copy_u8_stub(&mut asm)?;
            }
            A64StubKind::BulkEqU8 => {
                emit_a64_bulk_eq_u8_stub(&mut asm)?;
            }
            A64StubKind::BulkScanU8x1 => {
                emit_a64_bulk_scan_u8_stub(&mut asm, 1)?;
            }
            A64StubKind::BulkScanU8x2 => {
                emit_a64_bulk_scan_u8_stub(&mut asm, 2)?;
            }
            A64StubKind::BulkScanU8x3 => {
                emit_a64_bulk_scan_u8_stub(&mut asm, 3)?;
            }
            A64StubKind::BulkScanU8x4 => {
                emit_a64_bulk_scan_u8_stub(&mut asm, 4)?;
            }
            A64StubKind::IoUringCreate
            | A64StubKind::IoUringCtl
            | A64StubKind::IoUringWait
            | A64StubKind::IoUringRead
            | A64StubKind::IoUringWrite
            | A64StubKind::IoUringClose
            | A64StubKind::IoUringFlushAll => {}
        }
    }

    // Patch direct function calls and stub calls/branches inside `.text`.
    for (patch_pos, target_id) in patches.call_patches {
        let target_off = func_offsets
            .get(target_id)
            .copied()
            .flatten()
            .ok_or(AotError::UnsupportedGraph("unresolved AArch64 Call target"))?;
        asm.patch_b(patch_pos, target_off)?;
    }
    for (patch_pos, kind, is_cond) in patches.stub_patches {
        let target_off = stub_offsets.get(kind as usize).copied().flatten().ok_or(
            AotError::UnsupportedGraph("unresolved AArch64 runtime stub"),
        )?;
        if is_cond {
            asm.patch_b_cond(patch_pos, target_off)?;
        } else {
            asm.patch_b(patch_pos, target_off)?;
        }
    }

    // 7. Assemble final Apple Silicon `Mach-O 64` or Linux `ELF64` image.
    if is_macos {
        let errno_adrp = asm.emit_darwin_runtime_stubs()?;
        let machine_code_bytes = asm.code.len();

        let mut text_self_relocs: Vec<(usize, usize)> = Vec::new();
        for adrp_pos in landing_adrp_patches {
            text_self_relocs.push((adrp_pos, trap_landing_off));
        }
        if let Some(fini_off) = shared_pool_fini_off {
            for adrp_pos in patches.shared_fini_adrp_patches {
                text_self_relocs.push((adrp_pos, fini_off));
            }
        }
        if let Some((adrp_pos, worker_trap_off)) = worker_trap_patch_pair {
            text_self_relocs.push((adrp_pos, worker_trap_off));
        }
        if let Some(tramp_off) = pthread_trampoline_off {
            for adrp_pos in patches.pthread_trampoline_adrp_patches {
                text_self_relocs.push((adrp_pos, tramp_off));
            }
        }
        for (adrp_pos, target_id) in patches.func_addr_patches {
            let target_code_off = func_offsets.get(target_id).copied().flatten().ok_or(
                AotError::UnsupportedGraph("unresolved AArch64 TaskSpawn target"),
            )?;
            text_self_relocs.push((adrp_pos, target_code_off));
        }

        let mut rodata: Vec<u8> = Vec::new();
        let mut const_relocs: Vec<(usize, u64)> = Vec::new();
        let mut rodata_rel_patches: Vec<(usize, usize, usize)> = Vec::new();

        // 7a. Program `const_data` at offset 0 of `(__const, __TEXT)`.
        rodata.extend_from_slice(&program.const_data);
        for (adrp_pos, seg_off) in patches.const_data_patches {
            const_relocs.push((adrp_pos, u64::from(seg_off)));
        }

        // 7b. `CallTable` i32 displacement tables.
        let mut call_table_ro_offs = Vec::with_capacity(tables.call_tables.len());
        for ct in &tables.call_tables {
            while (rodata.len() & 3) != 0 {
                rodata.push(0);
            }
            let table_ro_off = rodata.len();
            call_table_ro_offs.push(table_ro_off);
            for &fid in &ct.func_ids {
                let target_code_off =
                    func_offsets
                        .get(fid)
                        .copied()
                        .flatten()
                        .ok_or(AotError::UnsupportedGraph(
                            "unresolved AArch64 CallTable target",
                        ))?;
                let entry_off = rodata.len();
                rodata.extend_from_slice(&0i32.to_le_bytes());
                rodata_rel_patches.push((entry_off, table_ro_off, target_code_off));
            }
        }
        for (adrp_pos, table_id) in patches.call_table_patches {
            let table_ro_off =
                call_table_ro_offs
                    .get(table_id)
                    .copied()
                    .ok_or(AotError::UnsupportedGraph(
                        "unresolved AArch64 CallTable patch",
                    ))?;
            const_relocs.push((adrp_pos, table_ro_off as u64));
        }

        // 7c. `BrTable` i32 displacement tables.
        for bt in patches.br_tables {
            while (rodata.len() & 3) != 0 {
                rodata.push(0);
            }
            let table_ro_off = rodata.len();
            const_relocs.push((bt.adrp_pos, table_ro_off as u64));
            for ent in bt.entries {
                let A64BrTableEntry::Resolved(target_code_off) = ent else {
                    return Err(AotError::UnsupportedGraph(
                        "unresolved AArch64 BrTable target",
                    ));
                };
                let entry_off = rodata.len();
                rodata.extend_from_slice(&0i32.to_le_bytes());
                rodata_rel_patches.push((entry_off, table_ro_off, target_code_off));
            }
        }

        // 7d. Optional 16-byte-aligned NEON `Ln`/`Exp` math constant table.
        if !math_adrp_patches.is_empty() {
            let math_rel = append_math_const_table(&mut rodata);
            for adrp_pos in math_adrp_patches {
                const_relocs.push((adrp_pos, math_rel as u64));
            }
        }

        // 7d2. Optional 16-byte-aligned 256-byte `SHA256_K` constant table.
        if !patches.sha256_k_adrp_patches.is_empty() {
            let k_rel = append_sha256_k_table(&mut rodata);
            for adrp_pos in patches.sha256_k_adrp_patches {
                const_relocs.push((adrp_pos, k_rel as u64));
            }
        }

        // 7e. Optional 128-byte Darwin-to-portable errno translation table.
        if let Some(adrp_pos) = errno_adrp {
            let err_off = rodata.len() as u64;
            rodata.extend_from_slice(&DARWIN_ERRNO_TABLE);
            const_relocs.push((adrp_pos, err_off));
        }

        let exports_list: Vec<(String, usize)> = if let Some(exports) = export_meta {
            exports
                .exports
                .iter()
                .zip(export_stub_spans.iter())
                .map(|(exp, &(stub_start, _))| (format!("_{}", exp.sym), stub_start))
                .collect()
        } else {
            vec![("_main".to_owned(), 0usize)]
        };

        let macho = build_macho64_image(&Macho64BuildInput {
            is_dylib: shared_lib,
            dylib_id,
            uuid_seed: program.compute_graph_hash(),
            text_code: &asm.code,
            rodata: &rodata,
            const_relocs: &const_relocs,
            text_self_relocs: &text_self_relocs,
            rodata_rel_patches: &rodata_rel_patches,
            user_ffi_meta: &tables.ffi_meta,
            user_got_patches: &patches.got_patches,
            darwin_got_patches: &asm.darwin_got_patches,
            shared_pool_relocs: &patches.shared_pool_adrp_patches,
            dso_header_relocs: &patches.shared_dso_hdr_adrp_patches,
            exports: &exports_list,
        })?;
        let codegen_ns = u64::try_from(t_cg.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let report = AotCompileReport {
            target: AotTarget::AArch64Macos,
            elf_bytes: macho.len(),
            machine_code_bytes,
            simd_vectorized: any_simd_vectorized,
            avx2_vectorized: false,
            verify_ns,
            codegen_ns,
            total_compile_ns: verify_ns.saturating_add(codegen_ns),
            rl_sha256,
            target_cpu,
            cpu_features,
        };
        return Ok((macho, report));
    }

    let machine_code_bytes = asm.code.len();
    let mut elf = Vec::with_capacity(
        code_offset
            + machine_code_bytes
            + if has_rodata { 4096 } else { 0 }
            + if dyn_prep.is_some() { 4096 } else { 0 },
    );
    if let Some(ref prep) = dyn_prep {
        elf.extend_from_slice(&prep.prefix_bytes);
    } else {
        elf.resize(code_offset, 0);
    }
    elf.extend_from_slice(&asm.code);

    // Patch `ADRP+ADD` trap landing-pad addresses for shared-library export stubs & pthread workers.
    let trap_landing_vaddr = text_vaddr.saturating_add(trap_landing_off as u64);
    for adrp_pos in landing_adrp_patches {
        patch_adrp_add_vaddr(
            &mut elf,
            code_offset.saturating_add(adrp_pos),
            text_vaddr.saturating_add(adrp_pos as u64),
            trap_landing_vaddr,
        )?;
    }
    if let Some((adrp_pos, worker_trap_off)) = worker_trap_patch_pair {
        patch_adrp_add_vaddr(
            &mut elf,
            code_offset.saturating_add(adrp_pos),
            text_vaddr.saturating_add(adrp_pos as u64),
            text_vaddr.saturating_add(worker_trap_off as u64),
        )?;
    }
    if let Some(tramp_off) = pthread_trampoline_off {
        let tramp_vaddr = text_vaddr.saturating_add(tramp_off as u64);
        for adrp_pos in patches.pthread_trampoline_adrp_patches {
            patch_adrp_add_vaddr(
                &mut elf,
                code_offset.saturating_add(adrp_pos),
                text_vaddr.saturating_add(adrp_pos as u64),
                tramp_vaddr,
            )?;
        }
    }

    // Patch `TaskSpawn` `ADRP+ADD` function address materializations against true `text_vaddr`.
    for (adrp_pos, target_id) in patches.func_addr_patches {
        let target_code_off =
            func_offsets
                .get(target_id)
                .copied()
                .flatten()
                .ok_or(AotError::UnsupportedGraph(
                    "unresolved AArch64 TaskSpawn target",
                ))?;
        patch_adrp_add_vaddr(
            &mut elf,
            code_offset.saturating_add(adrp_pos),
            text_vaddr.saturating_add(adrp_pos as u64),
            text_vaddr.saturating_add(target_code_off as u64),
        )?;
    }

    let text_vaddr_end = text_vaddr.saturating_add(machine_code_bytes as u64);
    let rodata_segment =
        if has_rodata {
            let rodata_file_offset =
                usize::try_from(align_up_4096(elf.len() as u64)).map_err(|_e| {
                    AotError::UnsupportedGraph("AArch64 rodata offset exceeds address space")
                })?;
            let rodata_vaddr = a64_next_seg_vaddr(text_vaddr_end, rodata_file_offset as u64);
            elf.resize(rodata_file_offset, 0);
            let mut rodata: Vec<u8> = Vec::with_capacity(
                program.const_data.len()
                    + tables.call_tables.len().saturating_mul(32)
                    + patches.br_tables.len().saturating_mul(32)
                    + if math_adrp_patches.is_empty() { 0 } else { 600 },
            );

            // 7a. Program `const_data` at offset 0 of `rodata`.
            rodata.extend_from_slice(&program.const_data);
            for (adrp_pos, seg_off) in patches.const_data_patches {
                patch_adrp_add_vaddr(
                    &mut elf,
                    code_offset.saturating_add(adrp_pos),
                    text_vaddr.saturating_add(adrp_pos as u64),
                    rodata_vaddr.saturating_add(u64::from(seg_off)),
                )?;
            }

            // 7b. `CallTable` i32 displacement tables (relative to table's virtual address).
            let mut call_table_vaddrs = Vec::with_capacity(tables.call_tables.len());
            for ct in &tables.call_tables {
                while (rodata.len() & 3) != 0 {
                    rodata.push(0);
                }
                let table_vaddr = rodata_vaddr.saturating_add(rodata.len() as u64);
                call_table_vaddrs.push(table_vaddr);
                for &fid in &ct.func_ids {
                    let target_code_off = func_offsets.get(fid).copied().flatten().ok_or(
                        AotError::UnsupportedGraph("unresolved AArch64 CallTable target"),
                    )?;
                    let target_vaddr = text_vaddr.saturating_add(target_code_off as u64);
                    let rel = i32::try_from(
                        i64::try_from(target_vaddr).unwrap_or(0)
                            - i64::try_from(table_vaddr).unwrap_or(0),
                    )
                    .map_err(|_e| {
                        AotError::UnsupportedGraph("CallTable displacement exceeds i32")
                    })?;
                    rodata.extend_from_slice(&rel.to_le_bytes());
                }
            }
            for (adrp_pos, table_id) in patches.call_table_patches {
                let table_vaddr =
                    call_table_vaddrs
                        .get(table_id)
                        .copied()
                        .ok_or(AotError::UnsupportedGraph(
                            "unresolved AArch64 CallTable patch",
                        ))?;
                patch_adrp_add_vaddr(
                    &mut elf,
                    code_offset.saturating_add(adrp_pos),
                    text_vaddr.saturating_add(adrp_pos as u64),
                    table_vaddr,
                )?;
            }

            // 7c. `BrTable` i32 displacement tables (relative to table's virtual address).
            for bt in patches.br_tables {
                while (rodata.len() & 3) != 0 {
                    rodata.push(0);
                }
                let table_vaddr = rodata_vaddr.saturating_add(rodata.len() as u64);
                patch_adrp_add_vaddr(
                    &mut elf,
                    code_offset.saturating_add(bt.adrp_pos),
                    text_vaddr.saturating_add(bt.adrp_pos as u64),
                    table_vaddr,
                )?;
                for ent in bt.entries {
                    let A64BrTableEntry::Resolved(target_code_off) = ent else {
                        return Err(AotError::UnsupportedGraph(
                            "unresolved AArch64 BrTable target",
                        ));
                    };
                    let target_vaddr = text_vaddr.saturating_add(target_code_off as u64);
                    let rel = i32::try_from(
                        i64::try_from(target_vaddr).unwrap_or(0)
                            - i64::try_from(table_vaddr).unwrap_or(0),
                    )
                    .map_err(|_e| AotError::UnsupportedGraph("BrTable displacement exceeds i32"))?;
                    rodata.extend_from_slice(&rel.to_le_bytes());
                }
            }

            // 7d. Optional 16-byte-aligned NEON `Ln`/`Exp` math constant table.
            if !math_adrp_patches.is_empty() {
                let math_rel = append_math_const_table(&mut rodata);
                let math_vaddr = rodata_vaddr.saturating_add(math_rel as u64);
                for adrp_pos in math_adrp_patches {
                    patch_adrp_add_vaddr(
                        &mut elf,
                        code_offset.saturating_add(adrp_pos),
                        text_vaddr.saturating_add(adrp_pos as u64),
                        math_vaddr,
                    )?;
                }
            }

            // 7d2. Optional 16-byte-aligned 256-byte `SHA256_K` constant table.
            if !patches.sha256_k_adrp_patches.is_empty() {
                let k_rel = append_sha256_k_table(&mut rodata);
                let k_vaddr = rodata_vaddr.saturating_add(k_rel as u64);
                for adrp_pos in patches.sha256_k_adrp_patches {
                    patch_adrp_add_vaddr(
                        &mut elf,
                        code_offset.saturating_add(adrp_pos),
                        text_vaddr.saturating_add(adrp_pos as u64),
                        k_vaddr,
                    )?;
                }
            }

            if rodata.is_empty() {
                rodata.resize(16, 0);
            }
            let rodata_len = rodata.len() as u64;
            elf.extend_from_slice(&rodata);
            Some((rodata_file_offset as u64, rodata_vaddr, rodata_len))
        } else {
            None
        };

    if let Some(ref prep) = dyn_prep {
        if shared_lib {
            finalize_aarch64_shared_lib_elf64(
                &mut elf,
                prep,
                machine_code_bytes,
                rodata_segment,
                &patches.got_patches,
                &patches.shared_pool_adrp_patches,
                shared_pool_fini_off,
                &export_stub_spans,
            )?;
        } else {
            finalize_aarch64_dynamic_elf64(
                &mut elf,
                prep,
                machine_code_bytes,
                rodata_segment,
                &patches.got_patches,
            )?;
        }
    } else {
        let mut hdr = Vec::with_capacity(code_offset);
        write_aarch64_elf64_headers(&mut hdr, code_offset, machine_code_bytes, rodata_segment);
        if let Some(dst) = elf.get_mut(..code_offset) {
            dst.copy_from_slice(&hdr);
        }
    }

    let codegen_ns = u64::try_from(t_cg.elapsed().as_nanos()).unwrap_or(u64::MAX);
    let report = AotCompileReport {
        target: AotTarget::AArch64Linux,
        elf_bytes: elf.len(),
        machine_code_bytes,
        simd_vectorized: any_simd_vectorized,
        avx2_vectorized: false,
        verify_ns,
        codegen_ns,
        total_compile_ns: verify_ns.saturating_add(codegen_ns),
        rl_sha256,
        target_cpu,
        cpu_features,
    };
    Ok((elf, report))
}
