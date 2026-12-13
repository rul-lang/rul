//! Zero-Dependency Apple Silicon `Mach-O 64` (`CPU_TYPE_ARM64`) Container, Ad-Hoc SHA-256
//! `LC_CODE_SIGNATURE` Signer & Darwin `libSystem.B.dylib` ABI Support (`AotTarget::AArch64Macos`).
//!
//! Emits ready-to-run, 16 KiB-aligned (`0x4000`), `dyld4`-valid `MH_EXECUTE` executables and
//! `MH_DYLIB` (`.dylib`) shared libraries on any host OS without invoking `clang`, `ld`, or
//! `/usr/bin/codesign`, and with zero external crates.

use crate::aot::AotError;
use crate::bytecode::FfiMetadata;

/// Apple Silicon macOS VM & file segment alignment (16 KiB = `0x4000`).
pub(crate) const MACOS_VM_PAGE_SIZE: u64 = 0x4000;
/// `Mach-O 64` magic (`MH_MAGIC_64`, little-endian).
pub(crate) const MH_MAGIC_64: u32 = 0xFEED_FACF;
/// `CPU_TYPE_ARM64` (`CPU_ARCH_ABI64 | CPU_TYPE_ARM = 0x0100_000C`).
pub(crate) const CPU_TYPE_ARM64: u32 = 0x0100_000C;
/// `CPU_SUBTYPE_ARM64_ALL` (`0`).
pub(crate) const CPU_SUBTYPE_ARM64_ALL: u32 = 0;
/// `MH_EXECUTE` file type (`2`).
pub(crate) const MH_EXECUTE: u32 = 2;
/// `MH_DYLIB` file type (`6`).
pub(crate) const MH_DYLIB: u32 = 6;

/// `MH_NOUNDEFS | MH_DYLDLINK | MH_TWOLEVEL | MH_PIE` (`0x0020_0085`).
pub(crate) const MH_FLAGS_EXECUTE: u32 = 0x0020_0085;
/// `MH_NOUNDEFS | MH_DYLDLINK | MH_TWOLEVEL | MH_NO_REEXPORTED_DYLIBS` (`0x0010_0085`).
pub(crate) const MH_FLAGS_DYLIB: u32 = 0x0010_0085;

/// Default `__TEXT` base virtual address for `MH_EXECUTE` (4 GiB `__PAGEZERO`).
pub(crate) const MACOS_EXEC_BASE_VMADDR: u64 = 0x1_0000_0000;

/// Load command constants (`<mach-o/loader.h>`).
pub(crate) const LC_SYMTAB: u32 = 0x0000_0002;
pub(crate) const LC_DYSYMTAB: u32 = 0x0000_000B;
pub(crate) const LC_LOAD_DYLIB: u32 = 0x0000_000C;
pub(crate) const LC_ID_DYLIB: u32 = 0x0000_000D;
pub(crate) const LC_LOAD_DYLINKER: u32 = 0x0000_000E;
pub(crate) const LC_SEGMENT_64: u32 = 0x0000_0019;
pub(crate) const LC_UUID: u32 = 0x0000_001B;
pub(crate) const LC_RPATH: u32 = 0x8000_001C;
pub(crate) const LC_CODE_SIGNATURE: u32 = 0x0000_001D;
pub(crate) const LC_DYLD_INFO_ONLY: u32 = 0x8000_0022;
pub(crate) const LC_MAIN: u32 = 0x8000_0028;
pub(crate) const LC_BUILD_VERSION: u32 = 0x0000_0032;

/// Section flags (`S_REGULAR | S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS`).
const S_ATTR_TEXT_FLAGS: u32 = 0x8000_0400;

/// `dyld` bind opcodes (`<mach-o/loader.h>`).
const BIND_OPCODE_DONE: u8 = 0x00;
const BIND_OPCODE_SET_DYLIB_ORDINAL_IMM: u8 = 0x10;
const BIND_OPCODE_SET_DYLIB_ORDINAL_ULEB: u8 = 0x20;
const BIND_OPCODE_SET_SYMBOL_TRAILING_FLAGS_IMM: u8 = 0x40;
const BIND_OPCODE_SET_TYPE_IMM: u8 = 0x50;
const BIND_TYPE_POINTER: u8 = 1;
const BIND_OPCODE_SET_SEGMENT_AND_OFFSET_ULEB: u8 = 0x70;
const BIND_OPCODE_DO_BIND: u8 = 0x90;

/// Code-signature blob magics & flags (BIG-ENDIAN on disk).
pub(crate) const CSMAGIC_EMBEDDED_SIGNATURE: u32 = 0xFADE_0CC0;
pub(crate) const CSMAGIC_CODEDIRECTORY: u32 = 0xFADE_0C02;
pub(crate) const CSSLOT_CODEDIRECTORY: u32 = 0;
pub(crate) const CS_CODEDIRECTORY_VERSION: u32 = 0x0002_0400;
/// `CS_ADHOC (0x0002) | CS_LINKER_SIGNED (0x0002_0000)`.
pub(crate) const CS_FLAGS_ADHOC_LINKER_SIGNED: u32 = 0x0002_0002;
pub(crate) const CS_HASHTYPE_SHA256: u8 = 2;
pub(crate) const CS_PAGE_SIZE_SHIFT: u8 = 12; // 4096 bytes
pub(crate) const CS_PAGE_SIZE: usize = 4096;

/// Canonical `/usr/lib/libSystem.B.dylib` path (always dylib ordinal `1`).
pub(crate) const DARWIN_LIBSYSTEM_PATH: &str = "/usr/lib/libSystem.B.dylib";
/// Canonical `/usr/lib/dyld` dynamic linker path.
const DARWIN_DYLD_PATH: &str = "/usr/lib/dyld";
/// Default install name (`LC_ID_DYLIB`) for `MH_DYLIB` outputs.
const DARWIN_DEFAULT_DYLIB_ID: &str = "@rpath/librul_out.dylib";
/// Search paths emitted via `LC_RPATH` whenever an `@rpath/` dylib is imported.
const DARWIN_RPATHS: [&str; 4] = [
    "@loader_path",
    "/opt/homebrew/opt/openssl@3/lib",
    "/opt/homebrew/lib",
    "/usr/local/lib",
];

// =========================================================================
// Darwin ARM64 ABI Constants & Errno Translation Table
// =========================================================================

pub(crate) const DARWIN_AT_FDCWD_U64: u64 = (-2_i64).cast_unsigned();
pub(crate) const DARWIN_AT_SYMLINK_NOFOLLOW: u64 = 0x0020;

pub(crate) const DARWIN_O_NONBLOCK: u64 = 0x0004;
pub(crate) const DARWIN_O_APPEND: u64 = 0x0008;
pub(crate) const DARWIN_O_CREAT: u64 = 0x0200;
pub(crate) const DARWIN_O_TRUNC: u64 = 0x0400;
pub(crate) const DARWIN_O_EXCL: u64 = 0x0800;
pub(crate) const DARWIN_O_DIRECTORY: u64 = 0x0010_0000;
pub(crate) const DARWIN_O_CLOEXEC: u64 = 0x0100_0000;

pub(crate) const DARWIN_MAP_PRIVATE_ANON: u16 = 0x1002;
pub(crate) const DARWIN_F_SETFD: u16 = 2;
pub(crate) const DARWIN_FD_CLOEXEC: u16 = 1;
pub(crate) const DARWIN_F_SETFL: u16 = 4;
pub(crate) const DARWIN_F_DUPFD_CLOEXEC: u16 = 67;

pub(crate) const DARWIN_SOL_SOCKET: u16 = 0xFFFF;
pub(crate) const DARWIN_SO_REUSEADDR: u16 = 0x0004;
pub(crate) const DARWIN_SO_REUSEPORT: u16 = 0x0200;
pub(crate) const DARWIN_SO_ERROR: u16 = 0x1007;
pub(crate) const DARWIN_SO_NOSIGPIPE: u16 = 0x1022;
pub(crate) const DARWIN_IPPROTO_TCP: u16 = 6;
pub(crate) const DARWIN_TCP_NODELAY: u16 = 1;
pub(crate) const DARWIN_AF_INET6: u16 = 30;

pub(crate) const DARWIN_CLOCK_MONOTONIC: u16 = 6;
pub(crate) const DARWIN_SC_NPROCESSORS_ONLN: u16 = 58;

pub(crate) const DARWIN_STAT_ST_DEV_OFF: u32 = 0;
pub(crate) const DARWIN_STAT_ST_MODE_OFF: u32 = 4;
pub(crate) const DARWIN_STAT_ST_NLINK_OFF: u32 = 6;
pub(crate) const DARWIN_STAT_ST_INO_OFF: u32 = 8;
pub(crate) const DARWIN_STAT_ST_UID_OFF: u32 = 16;
pub(crate) const DARWIN_STAT_ST_GID_OFF: u32 = 20;
pub(crate) const DARWIN_STAT_ST_MTIME_SEC_OFF: u32 = 48;
pub(crate) const DARWIN_STAT_ST_MTIME_NSEC_OFF: u32 = 56;
pub(crate) const DARWIN_STAT_ST_SIZE_OFF: u32 = 96;

pub(crate) const DARWIN_EVFILT_READ_U16: u16 = (-1_i16).cast_unsigned();
pub(crate) const DARWIN_EVFILT_WRITE_U16: u16 = (-2_i16).cast_unsigned();
pub(crate) const DARWIN_EV_ADD_ENABLE: u16 = 0x0005; // EV_ADD (1) | EV_ENABLE (4)
pub(crate) const DARWIN_EV_DELETE: u16 = 0x0002;
pub(crate) const DARWIN_KEVENT64_SIZE: u32 = 48;

/// Aligns `n` up to a multiple of 16 KiB (`0x4000`, Apple Silicon VM page size).
#[inline]
#[must_use]
pub(crate) const fn align_up_16384(n: u64) -> u64 {
    (n.saturating_add(MACOS_VM_PAGE_SIZE - 1)) & !(MACOS_VM_PAGE_SIZE - 1)
}

#[inline]
const fn align_up_8(n: usize) -> usize {
    (n.saturating_add(7)) & !7
}

#[inline]
const fn align_up_16(n: usize) -> usize {
    (n.saturating_add(15)) & !15
}

/// Translates a positive Darwin (`bsd/sys/errno.h`) `errno` code into Rul's canonical positive
/// portable (Linux `asm-generic/errno.h`) `errno` code.
#[must_use]
pub(crate) const fn darwin_errno_to_portable(e: i32) -> i32 {
    match e {
        11 => 35,  // EDEADLK
        35 => 11,  // EAGAIN / EWOULDBLOCK
        36 => 115, // EINPROGRESS
        37 => 114, // EALREADY
        38 => 88,  // ENOTSOCK
        39 => 89,  // EDESTADDRREQ
        40 => 90,  // EMSGSIZE
        41 => 91,  // EPROTOTYPE
        42 => 92,  // ENOPROTOOPT
        43 => 93,  // EPROTONOSUPPORT
        44 => 94,  // ESOCKTNOSUPPORT
        45 => 95,  // ENOTSUP -> EOPNOTSUPP
        46 => 96,  // EPFNOSUPPORT
        47 => 97,  // EAFNOSUPPORT
        48 => 98,  // EADDRINUSE
        49 => 99,  // EADDRNOTAVAIL
        50 => 100, // ENETDOWN
        51 => 101, // ENETUNREACH
        52 => 102, // ENETRESET
        53 => 103, // ECONNABORTED
        54 => 104, // ECONNRESET
        55 => 105, // ENOBUFS
        56 => 106, // EISCONN
        57 => 107, // ENOTCONN
        58 => 108, // ESHUTDOWN
        59 => 109, // ETOOMANYREFS
        60 => 110, // ETIMEDOUT
        61 => 111, // ECONNREFUSED
        62 => 40,  // ELOOP
        63 => 36,  // ENAMETOOLONG
        64 => 112, // EHOSTDOWN
        65 => 113, // EHOSTUNREACH
        66 => 39,  // ENOTEMPTY
        78 => 38,  // ENOSYS
        84 => 75,  // EOVERFLOW
        92 => 84,  // EILSEQ
        102 => 95, // EOPNOTSUPP
        other => other,
    }
}

#[expect(
    clippy::cast_sign_loss,
    reason = "darwin_errno_to_portable maps 0..128 to non-negative u8 errno values"
)]
const fn errno_u8(e: i32) -> u8 {
    darwin_errno_to_portable(e) as u8
}

/// 128-byte Darwin-to-portable positive `errno` lookup table embedded into `(__const, __TEXT)`
/// whenever a `Mach-O 64` binary translates Darwin `errno` at runtime.
pub(crate) const DARWIN_ERRNO_TABLE: [u8; 128] = [
    errno_u8(0),
    errno_u8(1),
    errno_u8(2),
    errno_u8(3),
    errno_u8(4),
    errno_u8(5),
    errno_u8(6),
    errno_u8(7),
    errno_u8(8),
    errno_u8(9),
    errno_u8(10),
    errno_u8(11),
    errno_u8(12),
    errno_u8(13),
    errno_u8(14),
    errno_u8(15),
    errno_u8(16),
    errno_u8(17),
    errno_u8(18),
    errno_u8(19),
    errno_u8(20),
    errno_u8(21),
    errno_u8(22),
    errno_u8(23),
    errno_u8(24),
    errno_u8(25),
    errno_u8(26),
    errno_u8(27),
    errno_u8(28),
    errno_u8(29),
    errno_u8(30),
    errno_u8(31),
    errno_u8(32),
    errno_u8(33),
    errno_u8(34),
    errno_u8(35),
    errno_u8(36),
    errno_u8(37),
    errno_u8(38),
    errno_u8(39),
    errno_u8(40),
    errno_u8(41),
    errno_u8(42),
    errno_u8(43),
    errno_u8(44),
    errno_u8(45),
    errno_u8(46),
    errno_u8(47),
    errno_u8(48),
    errno_u8(49),
    errno_u8(50),
    errno_u8(51),
    errno_u8(52),
    errno_u8(53),
    errno_u8(54),
    errno_u8(55),
    errno_u8(56),
    errno_u8(57),
    errno_u8(58),
    errno_u8(59),
    errno_u8(60),
    errno_u8(61),
    errno_u8(62),
    errno_u8(63),
    errno_u8(64),
    errno_u8(65),
    errno_u8(66),
    errno_u8(67),
    errno_u8(68),
    errno_u8(69),
    errno_u8(70),
    errno_u8(71),
    errno_u8(72),
    errno_u8(73),
    errno_u8(74),
    errno_u8(75),
    errno_u8(76),
    errno_u8(77),
    errno_u8(78),
    errno_u8(79),
    errno_u8(80),
    errno_u8(81),
    errno_u8(82),
    errno_u8(83),
    errno_u8(84),
    errno_u8(85),
    errno_u8(86),
    errno_u8(87),
    errno_u8(88),
    errno_u8(89),
    errno_u8(90),
    errno_u8(91),
    errno_u8(92),
    errno_u8(93),
    errno_u8(94),
    errno_u8(95),
    errno_u8(96),
    errno_u8(97),
    errno_u8(98),
    errno_u8(99),
    errno_u8(100),
    errno_u8(101),
    errno_u8(102),
    errno_u8(103),
    errno_u8(104),
    errno_u8(105),
    errno_u8(106),
    errno_u8(107),
    errno_u8(108),
    errno_u8(109),
    errno_u8(110),
    errno_u8(111),
    errno_u8(112),
    errno_u8(113),
    errno_u8(114),
    errno_u8(115),
    errno_u8(116),
    errno_u8(117),
    errno_u8(118),
    errno_u8(119),
    errno_u8(120),
    errno_u8(121),
    errno_u8(122),
    errno_u8(123),
    errno_u8(124),
    errno_u8(125),
    errno_u8(126),
    errno_u8(127),
];

// =========================================================================
// Darwin `libSystem.B.dylib` Runtime Symbols & SONAME Mapping
// =========================================================================

/// Every `/usr/lib/libSystem.B.dylib` symbol that `AArch64Macos` runtime codegen can call via
/// `(__got, __DATA)`. Only symbols actually referenced by the compiled program are emitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DarwinSym {
    Exit,
    Error,
    Mmap,
    Munmap,
    Mprotect,
    Memcpy,
    Openat,
    Read,
    Write,
    Close,
    Fstat,
    Fstatat,
    Fcntl,
    Pipe,
    ClockGettime,
    Sysconf,
    Socket,
    Setsockopt,
    Getsockopt,
    Bind,
    Listen,
    Accept,
    Connect,
    Getsockname,
    Sendto,
    Recvfrom,
    Poll,
    Kqueue,
    Kevent64,
    PthreadCreate,
    PthreadJoin,
    PthreadDetach,
    PthreadMutexInit,
    PthreadMutexDestroy,
    PthreadMutexLock,
    PthreadMutexUnlock,
    PthreadCondInit,
    PthreadCondDestroy,
    PthreadCondWait,
    PthreadCondBroadcast,
    CxaAtexit,
}

impl DarwinSym {
    /// Returns the Mach-O symbol name (including the ABI-required leading `_`).
    #[must_use]
    pub(crate) const fn macho_name(self) -> &'static str {
        match self {
            Self::Exit => "__exit",
            Self::Error => "___error",
            Self::Mmap => "_mmap",
            Self::Munmap => "_munmap",
            Self::Mprotect => "_mprotect",
            Self::Memcpy => "_memcpy",
            Self::Openat => "_openat",
            Self::Read => "_read",
            Self::Write => "_write",
            Self::Close => "_close",
            Self::Fstat => "_fstat",
            Self::Fstatat => "_fstatat",
            Self::Fcntl => "_fcntl",
            Self::Pipe => "_pipe",
            Self::ClockGettime => "_clock_gettime",
            Self::Sysconf => "_sysconf",
            Self::Socket => "_socket",
            Self::Setsockopt => "_setsockopt",
            Self::Getsockopt => "_getsockopt",
            Self::Bind => "_bind",
            Self::Listen => "_listen",
            Self::Accept => "_accept",
            Self::Connect => "_connect",
            Self::Getsockname => "_getsockname",
            Self::Sendto => "_sendto",
            Self::Recvfrom => "_recvfrom",
            Self::Poll => "_poll",
            Self::Kqueue => "_kqueue",
            Self::Kevent64 => "_kevent64",
            Self::PthreadCreate => "_pthread_create",
            Self::PthreadJoin => "_pthread_join",
            Self::PthreadDetach => "_pthread_detach",
            Self::PthreadMutexInit => "_pthread_mutex_init",
            Self::PthreadMutexDestroy => "_pthread_mutex_destroy",
            Self::PthreadMutexLock => "_pthread_mutex_lock",
            Self::PthreadMutexUnlock => "_pthread_mutex_unlock",
            Self::PthreadCondInit => "_pthread_cond_init",
            Self::PthreadCondDestroy => "_pthread_cond_destroy",
            Self::PthreadCondWait => "_pthread_cond_wait",
            Self::PthreadCondBroadcast => "_pthread_cond_broadcast",
            Self::CxaAtexit => "___cxa_atexit",
        }
    }
}

/// Deterministic Section 5c (`RLFF`) bare-SONAME to Darwin `LC_LOAD_DYLIB` path mapper.
///
/// `.rl` `RLFF` forbids `/` in library names (`docs/rul_spec_v1.md` §2.5), so OS-independent
/// `.rl` artifacts declare canonical bare names (`libc.so.6`, `libsqlite3.so.0`, etc.) and the
/// `AArch64Macos` backend maps them deterministically to Darwin system or `@rpath` dylibs.
#[must_use]
pub(crate) fn map_soname_to_darwin_dylib(soname: &str) -> String {
    match soname {
        "libc.so.6" | "libm.so.6" | "libpthread.so.0" | "libdl.so.2" | "librt.so.1"
        | "libSystem.B.dylib" | "libSystem.dylib" => DARWIN_LIBSYSTEM_PATH.to_owned(),
        "libsqlite3.so.0" | "libsqlite3.so" | "libsqlite3.dylib" | "libsqlite3.0.dylib" => {
            "/usr/lib/libsqlite3.dylib".to_owned()
        }
        "libz.so.1" | "libz.dylib" | "libz.1.dylib" => "/usr/lib/libz.1.dylib".to_owned(),
        "libcrypto.so.3" | "libcrypto.3.dylib" | "libcrypto.dylib" => {
            "@rpath/libcrypto.3.dylib".to_owned()
        }
        "libssl.so.3" | "libssl.3.dylib" | "libssl.dylib" => "@rpath/libssl.3.dylib".to_owned(),
        other => {
            if other.ends_with(".dylib") {
                format!("@rpath/{other}")
            } else if let Some((stem, _)) = other.split_once(".so") {
                format!("@rpath/{stem}.dylib")
            } else {
                format!("@rpath/{other}.dylib")
            }
        }
    }
}

// =========================================================================
// Pure-Rust FIPS 180-4 SHA-256 (Zero Unsafe, Zero External Dependencies)
// =========================================================================

const SHA256_K: [u32; 64] = [
    0x428A_2F98,
    0x7137_4491,
    0xB5C0_FBCF,
    0xE9B5_DBA5,
    0x3956_C25B,
    0x59F1_11F1,
    0x923F_82A4,
    0xAB1C_5ED5,
    0xD807_AA98,
    0x1283_5B01,
    0x2431_85BE,
    0x550C_7DC3,
    0x72BE_5D74,
    0x80DE_B1FE,
    0x9BDC_06A7,
    0xC19B_F174,
    0xE49B_69C1,
    0xEFBE_4786,
    0x0FC1_9DC6,
    0x240C_A1CC,
    0x2DE9_2C6F,
    0x4A74_84AA,
    0x5CB0_A9DC,
    0x76F9_88DA,
    0x983E_5152,
    0xA831_C66D,
    0xB003_27C8,
    0xBF59_7FC7,
    0xC6E0_0BF3,
    0xD5A7_9147,
    0x06CA_6351,
    0x1429_2967,
    0x27B7_0A85,
    0x2E1B_2138,
    0x4D2C_6DFC,
    0x5338_0D13,
    0x650A_7354,
    0x766A_0ABB,
    0x81C2_C92E,
    0x9272_2C85,
    0xA2BF_E8A1,
    0xA81A_664B,
    0xC24B_8B70,
    0xC76C_51A3,
    0xD192_E819,
    0xD699_0624,
    0xF40E_3585,
    0x106A_A070,
    0x19A4_C116,
    0x1E37_6C08,
    0x2748_774C,
    0x34B0_BCB5,
    0x391C_0CB3,
    0x4ED8_AA4A,
    0x5B9C_CA4F,
    0x682E_6FF3,
    0x748F_82EE,
    0x78A5_636F,
    0x84C8_7814,
    0x8CC7_0208,
    0x90BE_FFFA,
    0xA450_6CEB,
    0xBEF9_A3F7,
    0xC671_78F2,
];

const SHA256_H0: [u32; 8] = [
    0x6A09_E667,
    0xBB67_AE85,
    0x3C6E_F372,
    0xA54F_F53A,
    0x510E_527F,
    0x9B05_688C,
    0x1F83_D9AB,
    0x5BE0_CD19,
];

fn sha256_compress(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 64];
    for (i, chunk) in block.as_chunks::<4>().0.iter().enumerate() {
        if let Some(slot) = w.get_mut(i) {
            *slot = u32::from_be_bytes(*chunk);
        }
    }
    for i in 16..64 {
        let w15 = w.get(i - 15).copied().unwrap_or(0);
        let w2 = w.get(i - 2).copied().unwrap_or(0);
        let w16 = w.get(i - 16).copied().unwrap_or(0);
        let w7 = w.get(i - 7).copied().unwrap_or(0);
        let s0 = w15.rotate_right(7) ^ w15.rotate_right(18) ^ (w15 >> 3);
        let s1 = w2.rotate_right(17) ^ w2.rotate_right(19) ^ (w2 >> 10);
        if let Some(slot) = w.get_mut(i) {
            *slot = w16.wrapping_add(s0).wrapping_add(w7).wrapping_add(s1);
        }
    }

    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for (k, wi) in SHA256_K.iter().copied().zip(w.iter().copied()) {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(k)
            .wrapping_add(wi);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);

        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

/// Computes the FIPS 180-4 SHA-256 digest of `data` in pure safe Rust.
#[must_use]
pub(crate) fn sha256_digest(data: &[u8]) -> [u8; 32] {
    let mut state = SHA256_H0;
    let (full_blocks, rem) = data.as_chunks::<64>();
    for block in full_blocks {
        sha256_compress(&mut state, block);
    }

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut pad = [0u8; 64];
    let rem_len = rem.len();
    if let Some(dst) = pad.get_mut(..rem_len) {
        dst.copy_from_slice(rem);
    }
    if let Some(b) = pad.get_mut(rem_len) {
        *b = 0x80;
    }
    if rem_len >= 56 {
        sha256_compress(&mut state, &pad);
        pad = [0u8; 64];
    }
    if let Some(dst) = pad.get_mut(56..64) {
        dst.copy_from_slice(&bit_len.to_be_bytes());
    }
    sha256_compress(&mut state, &pad);

    let mut out = [0u8; 32];
    for (i, word) in state.iter().copied().enumerate() {
        if let Some(dst) = out.get_mut(i * 4..i * 4 + 4) {
            dst.copy_from_slice(&word.to_be_bytes());
        }
    }
    out
}

// =========================================================================
// ULEB128, Export Trie, Bind Info & Ad-Hoc Code Signature Builders
// =========================================================================

fn push_uleb128(out: &mut Vec<u8>, mut val: u64) {
    loop {
        let mut byte = (val & 0x7F) as u8;
        val >>= 7;
        if val != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if val == 0 {
            break;
        }
    }
}

fn read_uleb128(buf: &[u8], cursor: &mut usize) -> Result<u64, String> {
    let mut result: u64 = 0;
    let mut shift: u32 = 0;
    loop {
        let byte = buf
            .get(*cursor)
            .copied()
            .ok_or_else(|| format!("ULEB128 truncated at offset {}", *cursor))?;
        *cursor = cursor.saturating_add(1);
        if shift >= 64 {
            return Err("ULEB128 overflow".to_owned());
        }
        result |= u64::from(byte & 0x7F) << shift;
        if (byte & 0x80) == 0 {
            return Ok(result);
        }
        shift += 7;
    }
}

/// Encodes `LC_DYLD_INFO_ONLY` pointer bind opcodes binding each consecutive 8-byte slot in
/// `(__got, __DATA)` to `(dylib_ordinal, macho_sym_name)`.
fn build_bind_info(data_seg_index: u8, got_entries: &[(u32, String)]) -> Vec<u8> {
    let mut out = Vec::with_capacity(16 + got_entries.len().saturating_mul(24));
    if !got_entries.is_empty() {
        out.push(BIND_OPCODE_SET_TYPE_IMM | BIND_TYPE_POINTER);
        out.push(BIND_OPCODE_SET_SEGMENT_AND_OFFSET_ULEB | (data_seg_index & 0x0F));
        push_uleb128(&mut out, 0);

        let mut last_ordinal: Option<u32> = None;
        for (ordinal, sym_name) in got_entries {
            if last_ordinal != Some(*ordinal) {
                if *ordinal <= 15 {
                    out.push(BIND_OPCODE_SET_DYLIB_ORDINAL_IMM | (*ordinal as u8));
                } else {
                    out.push(BIND_OPCODE_SET_DYLIB_ORDINAL_ULEB);
                    push_uleb128(&mut out, u64::from(*ordinal));
                }
                last_ordinal = Some(*ordinal);
            }
            out.push(BIND_OPCODE_SET_SYMBOL_TRAILING_FLAGS_IMM);
            out.extend_from_slice(sym_name.as_bytes());
            out.push(0);
            out.push(BIND_OPCODE_DO_BIND);
        }
    }
    out.push(BIND_OPCODE_DONE);
    while (out.len() & 7) != 0 {
        out.push(BIND_OPCODE_DONE);
    }
    out
}

#[derive(Default)]
struct ExportTrieNode {
    terminal_offset: Option<u64>,
    children: Vec<(Vec<u8>, usize)>,
}

fn insert_export_symbol(
    nodes: &mut Vec<ExportTrieNode>,
    node_idx: usize,
    rem: &[u8],
    sym_offset: u64,
) {
    if rem.is_empty() {
        if let Some(node) = nodes.get_mut(node_idx) {
            node.terminal_offset = Some(sym_offset);
        }
        return;
    }

    let existing_child = nodes.get(node_idx).and_then(|node| {
        node.children
            .iter()
            .enumerate()
            .find_map(|(edge_i, (label, child_idx))| {
                let common = label
                    .iter()
                    .zip(rem.iter())
                    .take_while(|(a, b)| a == b)
                    .count();
                if common > 0 {
                    Some((edge_i, common, label.len(), *child_idx))
                } else {
                    None
                }
            })
    });

    if let Some((edge_i, common, label_len, child_idx)) = existing_child {
        if common == label_len {
            let tail = rem.get(common..).unwrap_or(&[]);
            insert_export_symbol(nodes, child_idx, tail, sym_offset);
        } else {
            // Split edge at `common` bytes.
            let suffix = nodes
                .get(node_idx)
                .and_then(|n| n.children.get(edge_i))
                .and_then(|(lbl, _)| lbl.get(common..))
                .unwrap_or(&[])
                .to_vec();
            let mid_idx = nodes.len();
            nodes.push(ExportTrieNode {
                terminal_offset: None,
                children: vec![(suffix, child_idx)],
            });
            if let Some(edge) = nodes
                .get_mut(node_idx)
                .and_then(|n| n.children.get_mut(edge_i))
            {
                edge.0.truncate(common);
                edge.1 = mid_idx;
            }
            let tail = rem.get(common..).unwrap_or(&[]);
            insert_export_symbol(nodes, mid_idx, tail, sym_offset);
        }
    } else {
        let leaf_idx = nodes.len();
        nodes.push(ExportTrieNode {
            terminal_offset: Some(sym_offset),
            children: Vec::new(),
        });
        if let Some(node) = nodes.get_mut(node_idx) {
            node.children.push((rem.to_vec(), leaf_idx));
            node.children.sort_by(|a, b| a.0.cmp(&b.0));
        }
    }
}

/// Encodes a `dyld4`-valid ULEB128 export prefix trie from `(macho_sym_name, offset_from_mh)` pairs.
fn build_export_trie(exports: &[(String, u64)]) -> Vec<u8> {
    let mut nodes = vec![ExportTrieNode::default()];
    for (name, offset) in exports {
        insert_export_symbol(&mut nodes, 0, name.as_bytes(), *offset);
    }
    for node in &mut nodes {
        node.children.sort_by(|a, b| a.0.cmp(&b.0));
    }

    // Fixed-point layout for ULEB128 child offsets (converges in <= 4 passes).
    let mut node_offsets = vec![0usize; nodes.len()];
    let mut out = Vec::new();
    for _pass in 0..8 {
        out.clear();
        let mut changed = false;
        for (idx, node) in nodes.iter().enumerate() {
            let cur_off = out.len();
            if node_offsets.get(idx).copied() != Some(cur_off) {
                if let Some(slot) = node_offsets.get_mut(idx) {
                    *slot = cur_off;
                }
                changed = true;
            }
            if let Some(sym_off) = node.terminal_offset {
                let mut term = Vec::with_capacity(12);
                push_uleb128(&mut term, 0); // EXPORT_SYMBOL_FLAGS_KIND_REGULAR
                push_uleb128(&mut term, sym_off);
                push_uleb128(&mut out, term.len() as u64);
                out.extend_from_slice(&term);
            } else {
                out.push(0);
            }
            let child_count = u8::try_from(node.children.len()).unwrap_or(u8::MAX);
            out.push(child_count);
            for (label, child_idx) in node.children.iter().take(usize::from(child_count)) {
                out.extend_from_slice(label);
                out.push(0);
                let child_off = node_offsets.get(*child_idx).copied().unwrap_or(0);
                push_uleb128(&mut out, child_off as u64);
            }
        }
        if !changed {
            break;
        }
    }
    while (out.len() & 7) != 0 {
        out.push(0);
    }
    out
}

/// Computes the exact byte length of the Big-Endian `CS_SuperBlob` + `CS_CodeDirectory` (`0x20400`)
/// for a Mach-O image whose code signature begins at `codesig_off`.
const fn compute_codesig_blob_size(codesig_off: usize, ident_with_nul_len: usize) -> usize {
    let n_code_slots = codesig_off.div_ceil(CS_PAGE_SIZE);
    // CS_SuperBlob header (12) + 1 CS_BlobIndex (8) = 20
    // CS_CodeDirectory v0x20400 header = 88 bytes + ident_with_nul_len + n_code_slots * 32
    20usize
        .saturating_add(88)
        .saturating_add(ident_with_nul_len)
        .saturating_add(n_code_slots.saturating_mul(32))
}

/// Builds the Big-Endian `CS_SuperBlob` containing an ad-hoc SHA-256 `CS_CodeDirectory`
/// (`version = 0x0002_0400`, `flags = CS_ADHOC | CS_LINKER_SIGNED`, `pageSize = 12`)
/// hashing every 4096-byte page of `image_prefix` (`macho[0..codesig_off]`).
fn build_adhoc_code_signature(
    image_prefix: &[u8],
    ident_with_nul: &[u8],
    text_seg_size: u64,
    is_dylib: bool,
) -> Result<Vec<u8>, AotError> {
    let code_limit = u32::try_from(image_prefix.len())
        .map_err(|_e| AotError::UnsupportedGraph("Mach-O image exceeds 32-bit codeLimit"))?;
    let n_code_slots_usize = image_prefix.len().div_ceil(CS_PAGE_SIZE);
    let n_code_slots = u32::try_from(n_code_slots_usize)
        .map_err(|_e| AotError::UnsupportedGraph("Mach-O code signature slot overflow"))?;
    let ident_offset: u32 = 88;
    let hash_offset = ident_offset
        .checked_add(
            u32::try_from(ident_with_nul.len())
                .map_err(|_e| AotError::UnsupportedGraph("Mach-O codesig ident too long"))?,
        )
        .ok_or(AotError::UnsupportedGraph("Mach-O codesig offset overflow"))?;
    let cd_len = hash_offset
        .checked_add(
            n_code_slots
                .checked_mul(32)
                .ok_or(AotError::UnsupportedGraph("Mach-O codesig length overflow"))?,
        )
        .ok_or(AotError::UnsupportedGraph("Mach-O codesig length overflow"))?;
    let super_len = 20u32
        .checked_add(cd_len)
        .ok_or(AotError::UnsupportedGraph("Mach-O superblob overflow"))?;

    let mut out = Vec::with_capacity(super_len as usize);
    // CS_SuperBlob (Big-Endian)
    out.extend_from_slice(&CSMAGIC_EMBEDDED_SIGNATURE.to_be_bytes());
    out.extend_from_slice(&super_len.to_be_bytes());
    out.extend_from_slice(&1u32.to_be_bytes()); // count = 1
    out.extend_from_slice(&CSSLOT_CODEDIRECTORY.to_be_bytes()); // type = 0
    out.extend_from_slice(&20u32.to_be_bytes()); // offset = 20

    // CS_CodeDirectory v0x0002_0400 (88-byte fixed header, Big-Endian)
    out.extend_from_slice(&CSMAGIC_CODEDIRECTORY.to_be_bytes()); // +0  magic
    out.extend_from_slice(&cd_len.to_be_bytes()); // +4  length
    out.extend_from_slice(&CS_CODEDIRECTORY_VERSION.to_be_bytes()); // +8  version
    out.extend_from_slice(&CS_FLAGS_ADHOC_LINKER_SIGNED.to_be_bytes()); // +12 flags
    out.extend_from_slice(&hash_offset.to_be_bytes()); // +16 hashOffset
    out.extend_from_slice(&ident_offset.to_be_bytes()); // +20 identOffset
    out.extend_from_slice(&0u32.to_be_bytes()); // +24 nSpecialSlots
    out.extend_from_slice(&n_code_slots.to_be_bytes()); // +28 nCodeSlots
    out.extend_from_slice(&code_limit.to_be_bytes()); // +32 codeLimit
    out.push(32); // +36 hashSize = 32 (SHA-256)
    out.push(CS_HASHTYPE_SHA256); // +37 hashType = 2
    out.push(0); // +38 platform = 0
    out.push(CS_PAGE_SIZE_SHIFT); // +39 pageSize = 12 (4096 B)
    out.extend_from_slice(&0u32.to_be_bytes()); // +40 spare2
    out.extend_from_slice(&0u32.to_be_bytes()); // +44 scatterOffset
    out.extend_from_slice(&0u32.to_be_bytes()); // +48 teamOffset
    out.extend_from_slice(&0u32.to_be_bytes()); // +52 spare3
    out.extend_from_slice(&0u64.to_be_bytes()); // +56 codeLimit64 (0 => use 32-bit codeLimit)
    out.extend_from_slice(&0u64.to_be_bytes()); // +64 execSegBase (__TEXT fileoff = 0)
    out.extend_from_slice(&text_seg_size.to_be_bytes()); // +72 execSegLimit (__TEXT filesize)
    let exec_seg_flags: u64 = if is_dylib { 0 } else { 1 }; // CS_EXECSEG_MAIN_BINARY = 1
    out.extend_from_slice(&exec_seg_flags.to_be_bytes()); // +80 execSegFlags

    // Identifier + per-4096-byte page SHA-256 hashes
    out.extend_from_slice(ident_with_nul);
    for slot in 0..n_code_slots_usize {
        let start = slot.saturating_mul(CS_PAGE_SIZE);
        let end = start.saturating_add(CS_PAGE_SIZE).min(image_prefix.len());
        let page = image_prefix.get(start..end).unwrap_or(&[]);
        let digest = sha256_digest(page);
        out.extend_from_slice(&digest);
    }

    Ok(out)
}

// =========================================================================
// Mach-O 64 Image Assembly (`MH_EXECUTE` + `MH_DYLIB`)
// =========================================================================

/// Inputs required to package compiled AArch64 machine code and read-only data into a complete,
/// 16 KiB-aligned, ad-hoc-signed Apple Silicon `Mach-O 64` image.
pub(crate) struct Macho64BuildInput<'a> {
    pub(crate) is_dylib: bool,
    /// Optional `LC_ID_DYLIB` install name for `MH_DYLIB` (defaults to `"@rpath/librul_out.dylib"`).
    pub(crate) dylib_id: Option<&'a str>,
    pub(crate) uuid_seed: u64,
    pub(crate) text_code: &'a [u8],
    pub(crate) rodata: &'a [u8],
    /// `(adrp_code_off, rodata_byte_off)` pairs to patch `ADRP+ADD` against `__const`.
    pub(crate) const_relocs: &'a [(usize, u64)],
    /// `(adrp_code_off, target_code_off)` pairs to patch `ADRP+ADD` against `__text`.
    pub(crate) text_self_relocs: &'a [(usize, usize)],
    /// `(rodata_i32_off, table_rodata_off, target_code_off)` for `CallTable`/`BrTable`/dispatch tables.
    pub(crate) rodata_rel_patches: &'a [(usize, usize, usize)],
    /// Section 5c (`RLFF`) user FFI imports occupying GOT slots `0..user_ffi_meta.imports.len()`.
    pub(crate) user_ffi_meta: &'a FfiMetadata,
    /// `(adrp_code_off, user_ffi_id)` patches referencing user `RLFF` imports.
    pub(crate) user_got_patches: &'a [(usize, u16)],
    /// `(adrp_code_off, DarwinSym)` patches referencing `/usr/lib/libSystem.B.dylib` symbols.
    pub(crate) darwin_got_patches: &'a [(usize, DarwinSym)],
    /// `adrp_code_off` patches referencing the 64-byte-aligned `__DATA` shared context pool (`is_dylib == true` only).
    pub(crate) shared_pool_relocs: &'a [usize],
    /// `adrp_code_off` patches referencing `&__mh_dylib_header` (`base_vmaddr` at offset `0` of executable `__TEXT`,
    /// required by Darwin `dyld` `__cxa_finalize_ranges` as `___dso_handle` for `___cxa_atexit` on `dlclose`).
    pub(crate) dso_header_relocs: &'a [usize],
    /// Exported `(macho_sym_name_with_underscore, code_off)` entries (`_main` or `RLFX` exports).
    pub(crate) exports: &'a [(String, usize)],
}

fn write_fixed_16(out: &mut Vec<u8>, name: &str) {
    let bytes = name.as_bytes();
    let n = bytes.len().min(16);
    if let Some(slice) = bytes.get(..n) {
        out.extend_from_slice(slice);
    }
    for _ in n..16 {
        out.push(0);
    }
}

fn write_lc_dylib(
    out: &mut Vec<u8>,
    cmd: u32,
    path: &str,
    timestamp: u32,
    current_version: u32,
    compat_version: u32,
) {
    let name_len = path.len().saturating_add(1);
    let cmdsize = align_up_8(24usize.saturating_add(name_len));
    out.extend_from_slice(&cmd.to_le_bytes());
    out.extend_from_slice(&(cmdsize as u32).to_le_bytes());
    out.extend_from_slice(&24u32.to_le_bytes());
    out.extend_from_slice(&timestamp.to_le_bytes());
    out.extend_from_slice(&current_version.to_le_bytes());
    out.extend_from_slice(&compat_version.to_le_bytes());
    out.extend_from_slice(path.as_bytes());
    out.push(0);
    for _ in (24 + name_len)..cmdsize {
        out.push(0);
    }
}

fn write_lc_path_cmd(out: &mut Vec<u8>, cmd: u32, path: &str) {
    let name_len = path.len().saturating_add(1);
    let cmdsize = align_up_8(12usize.saturating_add(name_len));
    out.extend_from_slice(&cmd.to_le_bytes());
    out.extend_from_slice(&(cmdsize as u32).to_le_bytes());
    out.extend_from_slice(&12u32.to_le_bytes());
    out.extend_from_slice(path.as_bytes());
    out.push(0);
    for _ in (12 + name_len)..cmdsize {
        out.push(0);
    }
}

fn derive_deterministic_uuid(seed: u64, is_dylib: bool, text_len: usize) -> [u8; 16] {
    let mut msg = [0u8; 24];
    msg[0..8].copy_from_slice(&seed.to_le_bytes());
    msg[8..16].copy_from_slice(&(text_len as u64).to_le_bytes());
    msg[16..24].copy_from_slice(
        &if is_dylib {
            0x4459_4C42u64
        } else {
            0x4558_4543u64
        }
        .to_le_bytes(),
    );
    let digest = sha256_digest(&msg);
    let mut uuid = [0u8; 16];
    uuid.copy_from_slice(&digest[0..16]);
    // Set RFC 4122 version 4 and variant 1 bits cleanly.
    uuid[6] = (uuid[6] & 0x0F) | 0x40;
    uuid[8] = (uuid[8] & 0x3F) | 0x80;
    uuid
}

/// Packages AArch64 machine code + read-only data + GOT imports into a complete, deterministic,
/// 16 KiB-aligned, ad-hoc SHA-256-signed Apple Silicon `Mach-O 64` image (`MH_EXECUTE` or `MH_DYLIB`).
#[expect(
    clippy::too_many_lines,
    reason = "complete single-pass Mach-O 64 segment/load-command/LINKEDIT/codesign builder"
)]
pub(crate) fn build_macho64_image(input: &Macho64BuildInput<'_>) -> Result<Vec<u8>, AotError> {
    let is_dylib = input.is_dylib;
    let dylib_id = input.dylib_id.unwrap_or(DARWIN_DEFAULT_DYLIB_ID);
    let base_vmaddr: u64 = if is_dylib { 0 } else { MACOS_EXEC_BASE_VMADDR };
    let data_seg_index: u8 = if is_dylib { 1 } else { 2 };

    // 1. Resolve dylib list (ordinal 1 is ALWAYS `/usr/lib/libSystem.B.dylib`) and unified GOT table:
    //    GOT slots `0..M` = user Section 5c `RLFF` imports;
    //    GOT slots `M..M+R` = deduplicated Darwin runtime `libSystem.B.dylib` imports.
    let mut dylibs: Vec<String> = vec![DARWIN_LIBSYSTEM_PATH.to_owned()];
    let mut intern_dylib = |path: String| -> u32 {
        if let Some(pos) = dylibs.iter().position(|d| d == &path) {
            (pos + 1) as u32
        } else {
            dylibs.push(path);
            dylibs.len() as u32
        }
    };

    let mut got_entries: Vec<(u32, String)> =
        Vec::with_capacity(input.user_ffi_meta.imports.len() + 16);
    for imp in &input.user_ffi_meta.imports {
        let soname = input
            .user_ffi_meta
            .libs
            .get(usize::from(imp.lib_idx))
            .map(String::as_str)
            .ok_or(AotError::UnsupportedGraph(
                "FFI import lib_id out of bounds",
            ))?;
        let dylib_path = map_soname_to_darwin_dylib(soname);
        let ordinal = intern_dylib(dylib_path);
        got_entries.push((ordinal, format!("_{}", imp.sym)));
    }

    let mut darwin_sym_slots: Vec<(DarwinSym, usize)> = Vec::new();
    for &(_, sym) in input.darwin_got_patches {
        if !darwin_sym_slots.iter().any(|&(s, _)| s == sym) {
            let slot_idx = got_entries.len();
            got_entries.push((1, sym.macho_name().to_owned()));
            darwin_sym_slots.push((sym, slot_idx));
        }
    }
    // Ensure at least 1 GOT entry so `__DATA,__got` is non-empty and `dyld4` always binds `__DATA`.
    if got_entries.is_empty() {
        got_entries.push((1, DarwinSym::Exit.macho_name().to_owned()));
    }

    let needs_rpath = dylibs.iter().any(|d| d.starts_with("@rpath/"));
    let has_const = !input.rodata.is_empty();

    // 2. Compute exact `sizeofcmds` and `ncmds` before laying out `__TEXT` so `text_fileoff` is exact.
    let text_cmd_size = 72usize + (if has_const { 2 } else { 1 }) * 80;
    let data_cmd_size = 72usize + 80;
    let linkedit_cmd_size = 72usize;
    let mut ncmds: u32 = 0;
    let mut sizeofcmds: usize = 0;

    if !is_dylib {
        ncmds += 1; // __PAGEZERO
        sizeofcmds += 72;
    }
    ncmds += 3; // __TEXT, __DATA, __LINKEDIT
    sizeofcmds += text_cmd_size + data_cmd_size + linkedit_cmd_size;

    if is_dylib {
        ncmds += 1; // LC_ID_DYLIB
        sizeofcmds += align_up_8(24 + dylib_id.len() + 1);
    }
    ncmds += 1; // LC_DYLD_INFO_ONLY
    sizeofcmds += 48;
    ncmds += 1; // LC_SYMTAB
    sizeofcmds += 24;
    ncmds += 1; // LC_DYSYMTAB
    sizeofcmds += 80;
    if !is_dylib {
        ncmds += 1; // LC_LOAD_DYLINKER
        sizeofcmds += align_up_8(12 + DARWIN_DYLD_PATH.len() + 1);
    }
    ncmds += 1; // LC_UUID
    sizeofcmds += 24;
    ncmds += 1; // LC_BUILD_VERSION
    sizeofcmds += 24;
    if !is_dylib {
        ncmds += 1; // LC_MAIN
        sizeofcmds += 24;
    }
    for dylib in &dylibs {
        ncmds += 1; // LC_LOAD_DYLIB
        sizeofcmds += align_up_8(24 + dylib.len() + 1);
    }
    if needs_rpath {
        for rpath in DARWIN_RPATHS {
            ncmds += 1; // LC_RPATH
            sizeofcmds += align_up_8(12 + rpath.len() + 1);
        }
    }
    ncmds += 1; // LC_CODE_SIGNATURE
    sizeofcmds += 16;

    let headers_end = 32usize.saturating_add(sizeofcmds);
    let text_fileoff = align_up_16(headers_end);
    let text_vaddr = base_vmaddr.saturating_add(text_fileoff as u64);
    let text_size = input.text_code.len();
    let const_fileoff = align_up_16(text_fileoff.saturating_add(text_size));
    let const_vaddr = base_vmaddr.saturating_add(const_fileoff as u64);
    let text_payload_end = if has_const {
        const_fileoff.saturating_add(input.rodata.len())
    } else {
        text_fileoff.saturating_add(text_size)
    };
    let text_seg_size_u64 = align_up_16384(text_payload_end as u64);
    let text_seg_size = usize::try_from(text_seg_size_u64)
        .map_err(|_e| AotError::UnsupportedGraph("Mach-O __TEXT segment size overflow"))?;

    let got_bytes = got_entries.len().saturating_mul(8);
    // For `MH_DYLIB`, reserve a 64-byte-aligned 4096-byte context pool + 64-byte `___cxa_atexit`
    // registration guard inside `__DATA` immediately after `__got` (zero pointer rebases needed).
    let pool_stride = crate::aot_windows::SHARED_CTX_POOL_STRIDE;
    let pool_data_off =
        (got_bytes.saturating_add(pool_stride.saturating_sub(1))) & !pool_stride.saturating_sub(1);
    let data_min_bytes = if is_dylib {
        pool_data_off
            .saturating_add(crate::aot_windows::SHARED_CTX_POOL_BYTES)
            .saturating_add(pool_stride)
    } else {
        got_bytes.max(8)
    };
    let data_seg_size_u64 = align_up_16384(data_min_bytes as u64);
    let data_seg_size = usize::try_from(data_seg_size_u64)
        .map_err(|_e| AotError::UnsupportedGraph("Mach-O __DATA segment size overflow"))?;
    let data_fileoff = text_seg_size;
    let data_vaddr = base_vmaddr.saturating_add(text_seg_size_u64);
    let pool_vaddr = data_vaddr.saturating_add(pool_data_off as u64);

    let linkedit_fileoff = data_fileoff.saturating_add(data_seg_size);
    let linkedit_vmaddr = data_vaddr.saturating_add(data_seg_size_u64);

    // 3. Build `__LINKEDIT` payloads in strict contiguous monotonic order:
    //    `bind_info` (8B) -> `export_trie` (8B) -> `symtab` (8B) -> `strtab` (16B) -> `CS_SuperBlob`.
    let bind_info = build_bind_info(data_seg_index, &got_entries);

    let mut export_pairs: Vec<(String, u64)> = Vec::with_capacity(input.exports.len().max(1));
    if input.exports.is_empty() && !is_dylib {
        export_pairs.push(("_main".to_owned(), text_fileoff as u64));
    } else {
        for (sym, code_off) in input.exports {
            export_pairs.push((sym.clone(), (text_fileoff.saturating_add(*code_off)) as u64));
        }
    }
    let export_trie = build_export_trie(&export_pairs);

    // Build `symtab` (`nlist_64`, 16 B each: defined externals first, then undefined imports) + `strtab`.
    let mut strtab: Vec<u8> = vec![0];
    let mut symtab: Vec<u8> =
        Vec::with_capacity((export_pairs.len() + got_entries.len()).saturating_mul(16));

    let nextdefsym = u32::try_from(export_pairs.len())
        .map_err(|_e| AotError::UnsupportedGraph("Mach-O defined symbol count overflow"))?;
    for (sym_name, mh_off) in &export_pairs {
        let strx = u32::try_from(strtab.len())
            .map_err(|_e| AotError::UnsupportedGraph("Mach-O strtab overflow"))?;
        strtab.extend_from_slice(sym_name.as_bytes());
        strtab.push(0);
        symtab.extend_from_slice(&strx.to_le_bytes());
        symtab.push(0x0F); // N_SECT | N_EXT
        symtab.push(1); // section 1 = (__text, __TEXT)
        symtab.extend_from_slice(&0u16.to_le_bytes()); // n_desc = 0
        let sym_vaddr = base_vmaddr.saturating_add(*mh_off);
        symtab.extend_from_slice(&sym_vaddr.to_le_bytes());
    }

    // Deduplicate undefined symbols in `symtab` (while preserving exact GOT slot order in `bind_info`).
    let mut seen_undef: Vec<(u32, &str)> = Vec::with_capacity(got_entries.len());
    for (ordinal, sym_name) in &got_entries {
        if !seen_undef
            .iter()
            .any(|&(o, s)| o == *ordinal && s == sym_name.as_str())
        {
            seen_undef.push((*ordinal, sym_name.as_str()));
        }
    }
    let nundefsym = u32::try_from(seen_undef.len())
        .map_err(|_e| AotError::UnsupportedGraph("Mach-O undefined symbol count overflow"))?;
    for (ordinal, sym_name) in seen_undef {
        let strx = u32::try_from(strtab.len())
            .map_err(|_e| AotError::UnsupportedGraph("Mach-O strtab overflow"))?;
        strtab.extend_from_slice(sym_name.as_bytes());
        strtab.push(0);
        symtab.extend_from_slice(&strx.to_le_bytes());
        symtab.push(0x01); // N_UNDF | N_EXT
        symtab.push(0); // NO_SECT
        let n_desc = u16::try_from(ordinal).unwrap_or(0).wrapping_shl(8);
        symtab.extend_from_slice(&n_desc.to_le_bytes());
        symtab.extend_from_slice(&0u64.to_le_bytes());
    }

    let bind_off = linkedit_fileoff;
    let export_off = bind_off.saturating_add(bind_info.len());
    let symoff = export_off.saturating_add(export_trie.len());
    let stroff = symoff.saturating_add(symtab.len());
    // Pad `strtab` with NUL bytes so `codesig_off` is 16-byte aligned and `stroff + strsize == codesig_off`.
    let raw_str_end = stroff.saturating_add(strtab.len());
    let codesig_off = align_up_16(raw_str_end);
    strtab.resize(codesig_off.saturating_sub(stroff), 0);

    let ident_with_nul: &[u8] = if is_dylib {
        b"librul_out.dylib\0"
    } else {
        b"rul_out\0"
    };
    let codesig_size = compute_codesig_blob_size(codesig_off, ident_with_nul.len());
    let total_file_size = codesig_off.saturating_add(codesig_size);
    let linkedit_filesize = (total_file_size.saturating_sub(linkedit_fileoff)) as u64;
    let linkedit_vmsize = align_up_16384(linkedit_filesize);

    // 4. Write `mach_header_64` + all Load Commands.
    let mut macho = Vec::with_capacity(total_file_size);
    macho.extend_from_slice(&MH_MAGIC_64.to_le_bytes());
    macho.extend_from_slice(&CPU_TYPE_ARM64.to_le_bytes());
    macho.extend_from_slice(&CPU_SUBTYPE_ARM64_ALL.to_le_bytes());
    macho.extend_from_slice(&(if is_dylib { MH_DYLIB } else { MH_EXECUTE }).to_le_bytes());
    macho.extend_from_slice(&ncmds.to_le_bytes());
    macho.extend_from_slice(&(sizeofcmds as u32).to_le_bytes());
    macho.extend_from_slice(
        &(if is_dylib {
            MH_FLAGS_DYLIB
        } else {
            MH_FLAGS_EXECUTE
        })
        .to_le_bytes(),
    );
    macho.extend_from_slice(&0u32.to_le_bytes()); // reserved

    // LC_SEGMENT_64("__PAGEZERO") for MH_EXECUTE
    if !is_dylib {
        macho.extend_from_slice(&LC_SEGMENT_64.to_le_bytes());
        macho.extend_from_slice(&72u32.to_le_bytes());
        write_fixed_16(&mut macho, "__PAGEZERO");
        macho.extend_from_slice(&0u64.to_le_bytes()); // vmaddr
        macho.extend_from_slice(&MACOS_EXEC_BASE_VMADDR.to_le_bytes()); // vmsize
        macho.extend_from_slice(&0u64.to_le_bytes()); // fileoff
        macho.extend_from_slice(&0u64.to_le_bytes()); // filesize
        macho.extend_from_slice(&0u32.to_le_bytes()); // maxprot
        macho.extend_from_slice(&0u32.to_le_bytes()); // initprot
        macho.extend_from_slice(&0u32.to_le_bytes()); // nsects
        macho.extend_from_slice(&0u32.to_le_bytes()); // flags
    }

    // LC_SEGMENT_64("__TEXT")
    macho.extend_from_slice(&LC_SEGMENT_64.to_le_bytes());
    macho.extend_from_slice(&(text_cmd_size as u32).to_le_bytes());
    write_fixed_16(&mut macho, "__TEXT");
    macho.extend_from_slice(&base_vmaddr.to_le_bytes());
    macho.extend_from_slice(&text_seg_size_u64.to_le_bytes());
    macho.extend_from_slice(&0u64.to_le_bytes()); // fileoff = 0
    macho.extend_from_slice(&text_seg_size_u64.to_le_bytes());
    macho.extend_from_slice(&5u32.to_le_bytes()); // maxprot = R|X
    macho.extend_from_slice(&5u32.to_le_bytes()); // initprot = R|X
    macho.extend_from_slice(&(if has_const { 2u32 } else { 1u32 }).to_le_bytes());
    macho.extend_from_slice(&0u32.to_le_bytes()); // flags
                                                  // Section ("__text", "__TEXT")
    write_fixed_16(&mut macho, "__text");
    write_fixed_16(&mut macho, "__TEXT");
    macho.extend_from_slice(&text_vaddr.to_le_bytes());
    macho.extend_from_slice(&(text_size as u64).to_le_bytes());
    macho.extend_from_slice(&(text_fileoff as u32).to_le_bytes());
    macho.extend_from_slice(&4u32.to_le_bytes()); // align = 2^4 = 16
    macho.extend_from_slice(&0u32.to_le_bytes()); // reloff
    macho.extend_from_slice(&0u32.to_le_bytes()); // nreloc
    macho.extend_from_slice(&S_ATTR_TEXT_FLAGS.to_le_bytes());
    macho.extend_from_slice(&0u32.to_le_bytes());
    macho.extend_from_slice(&0u32.to_le_bytes());
    macho.extend_from_slice(&0u32.to_le_bytes());
    // Optional Section ("__const", "__TEXT")
    if has_const {
        write_fixed_16(&mut macho, "__const");
        write_fixed_16(&mut macho, "__TEXT");
        macho.extend_from_slice(&const_vaddr.to_le_bytes());
        macho.extend_from_slice(&(input.rodata.len() as u64).to_le_bytes());
        macho.extend_from_slice(&(const_fileoff as u32).to_le_bytes());
        macho.extend_from_slice(&4u32.to_le_bytes()); // align = 2^4 = 16
        macho.extend_from_slice(&0u32.to_le_bytes());
        macho.extend_from_slice(&0u32.to_le_bytes());
        macho.extend_from_slice(&0u32.to_le_bytes()); // S_REGULAR
        macho.extend_from_slice(&0u32.to_le_bytes());
        macho.extend_from_slice(&0u32.to_le_bytes());
        macho.extend_from_slice(&0u32.to_le_bytes());
    }

    // LC_SEGMENT_64("__DATA")
    macho.extend_from_slice(&LC_SEGMENT_64.to_le_bytes());
    macho.extend_from_slice(&(data_cmd_size as u32).to_le_bytes());
    write_fixed_16(&mut macho, "__DATA");
    macho.extend_from_slice(&data_vaddr.to_le_bytes());
    macho.extend_from_slice(&data_seg_size_u64.to_le_bytes());
    macho.extend_from_slice(&(data_fileoff as u64).to_le_bytes());
    macho.extend_from_slice(&data_seg_size_u64.to_le_bytes());
    macho.extend_from_slice(&3u32.to_le_bytes()); // maxprot = R|W
    macho.extend_from_slice(&3u32.to_le_bytes()); // initprot = R|W
    macho.extend_from_slice(&1u32.to_le_bytes()); // nsects = 1
    macho.extend_from_slice(&0u32.to_le_bytes());
    // Section ("__got", "__DATA") — S_REGULAR (0), bound via LC_DYLD_INFO_ONLY
    write_fixed_16(&mut macho, "__got");
    write_fixed_16(&mut macho, "__DATA");
    macho.extend_from_slice(&data_vaddr.to_le_bytes());
    macho.extend_from_slice(&(got_bytes as u64).to_le_bytes());
    macho.extend_from_slice(&(data_fileoff as u32).to_le_bytes());
    macho.extend_from_slice(&3u32.to_le_bytes()); // align = 2^3 = 8
    macho.extend_from_slice(&0u32.to_le_bytes());
    macho.extend_from_slice(&0u32.to_le_bytes());
    macho.extend_from_slice(&0u32.to_le_bytes()); // S_REGULAR
    macho.extend_from_slice(&0u32.to_le_bytes());
    macho.extend_from_slice(&0u32.to_le_bytes());
    macho.extend_from_slice(&0u32.to_le_bytes());

    // LC_SEGMENT_64("__LINKEDIT")
    macho.extend_from_slice(&LC_SEGMENT_64.to_le_bytes());
    macho.extend_from_slice(&(linkedit_cmd_size as u32).to_le_bytes());
    write_fixed_16(&mut macho, "__LINKEDIT");
    macho.extend_from_slice(&linkedit_vmaddr.to_le_bytes());
    macho.extend_from_slice(&linkedit_vmsize.to_le_bytes());
    macho.extend_from_slice(&(linkedit_fileoff as u64).to_le_bytes());
    macho.extend_from_slice(&linkedit_filesize.to_le_bytes());
    macho.extend_from_slice(&1u32.to_le_bytes()); // maxprot = R
    macho.extend_from_slice(&1u32.to_le_bytes()); // initprot = R
    macho.extend_from_slice(&0u32.to_le_bytes());
    macho.extend_from_slice(&0u32.to_le_bytes());

    // LC_ID_DYLIB (MH_DYLIB only)
    if is_dylib {
        write_lc_dylib(
            &mut macho,
            LC_ID_DYLIB,
            dylib_id,
            1,
            0x0001_0200,
            0x0001_0000,
        );
    }

    // LC_DYLD_INFO_ONLY
    macho.extend_from_slice(&LC_DYLD_INFO_ONLY.to_le_bytes());
    macho.extend_from_slice(&48u32.to_le_bytes());
    macho.extend_from_slice(&0u32.to_le_bytes()); // rebase_off
    macho.extend_from_slice(&0u32.to_le_bytes()); // rebase_size
    macho.extend_from_slice(&(bind_off as u32).to_le_bytes());
    macho.extend_from_slice(&(bind_info.len() as u32).to_le_bytes());
    macho.extend_from_slice(&0u32.to_le_bytes()); // weak_bind_off
    macho.extend_from_slice(&0u32.to_le_bytes()); // weak_bind_size
    macho.extend_from_slice(&0u32.to_le_bytes()); // lazy_bind_off
    macho.extend_from_slice(&0u32.to_le_bytes()); // lazy_bind_size
    macho.extend_from_slice(&(export_off as u32).to_le_bytes());
    macho.extend_from_slice(&(export_trie.len() as u32).to_le_bytes());

    // LC_SYMTAB
    let total_syms = nextdefsym.saturating_add(nundefsym);
    macho.extend_from_slice(&LC_SYMTAB.to_le_bytes());
    macho.extend_from_slice(&24u32.to_le_bytes());
    macho.extend_from_slice(&(symoff as u32).to_le_bytes());
    macho.extend_from_slice(&total_syms.to_le_bytes());
    macho.extend_from_slice(&(stroff as u32).to_le_bytes());
    macho.extend_from_slice(&(strtab.len() as u32).to_le_bytes());

    // LC_DYSYMTAB
    macho.extend_from_slice(&LC_DYSYMTAB.to_le_bytes());
    macho.extend_from_slice(&80u32.to_le_bytes());
    macho.extend_from_slice(&0u32.to_le_bytes()); // ilocalsym
    macho.extend_from_slice(&0u32.to_le_bytes()); // nlocalsym
    macho.extend_from_slice(&0u32.to_le_bytes()); // iextdefsym
    macho.extend_from_slice(&nextdefsym.to_le_bytes());
    macho.extend_from_slice(&nextdefsym.to_le_bytes()); // iundefsym
    macho.extend_from_slice(&nundefsym.to_le_bytes());
    for _ in 0..12 {
        macho.extend_from_slice(&0u32.to_le_bytes());
    }

    // LC_LOAD_DYLINKER (MH_EXECUTE only)
    if !is_dylib {
        write_lc_path_cmd(&mut macho, LC_LOAD_DYLINKER, DARWIN_DYLD_PATH);
    }

    // LC_UUID
    let uuid = derive_deterministic_uuid(input.uuid_seed, is_dylib, text_size);
    macho.extend_from_slice(&LC_UUID.to_le_bytes());
    macho.extend_from_slice(&24u32.to_le_bytes());
    macho.extend_from_slice(&uuid);

    // LC_BUILD_VERSION (macOS 11.0 minos, macOS 14.0 sdk, ntools = 0)
    macho.extend_from_slice(&LC_BUILD_VERSION.to_le_bytes());
    macho.extend_from_slice(&24u32.to_le_bytes());
    macho.extend_from_slice(&1u32.to_le_bytes()); // PLATFORM_MACOS = 1
    macho.extend_from_slice(&0x000B_0000u32.to_le_bytes()); // minos = 11.0.0
    macho.extend_from_slice(&0x000E_0000u32.to_le_bytes()); // sdk = 14.0.0
    macho.extend_from_slice(&0u32.to_le_bytes()); // ntools = 0

    // LC_MAIN (MH_EXECUTE only)
    if !is_dylib {
        macho.extend_from_slice(&LC_MAIN.to_le_bytes());
        macho.extend_from_slice(&24u32.to_le_bytes());
        macho.extend_from_slice(&(text_fileoff as u64).to_le_bytes());
        macho.extend_from_slice(&0u64.to_le_bytes()); // stacksize = 0 (OS default)
    }

    // LC_LOAD_DYLIB list (ordinal 1 = libSystem.B.dylib)
    for (idx, dylib) in dylibs.iter().enumerate() {
        let compat = if idx == 0 { 0x0001_0000 } else { 0 };
        write_lc_dylib(&mut macho, LC_LOAD_DYLIB, dylib, 2, 0x0001_0000, compat);
    }

    // LC_RPATH entries when any @rpath/ dylib is referenced
    if needs_rpath {
        for rpath in DARWIN_RPATHS {
            write_lc_path_cmd(&mut macho, LC_RPATH, rpath);
        }
    }

    // LC_CODE_SIGNATURE
    macho.extend_from_slice(&LC_CODE_SIGNATURE.to_le_bytes());
    macho.extend_from_slice(&16u32.to_le_bytes());
    macho.extend_from_slice(&(codesig_off as u32).to_le_bytes());
    macho.extend_from_slice(&(codesig_size as u32).to_le_bytes());

    if macho.len() != headers_end {
        return Err(AotError::UnsupportedGraph(
            "Mach-O load command size mismatch",
        ));
    }

    // 5. Append `__text` and optional `__const`, then apply all `ADRP+ADD` and `rodata` patches.
    macho.resize(text_fileoff, 0);
    macho.extend_from_slice(input.text_code);
    if has_const {
        macho.resize(const_fileoff, 0);
        macho.extend_from_slice(input.rodata);
    }

    for &(adrp_code_off, target_code_off) in input.text_self_relocs {
        crate::aot_aarch64::patch_adrp_add_vaddr(
            &mut macho,
            text_fileoff.saturating_add(adrp_code_off),
            text_vaddr.saturating_add(adrp_code_off as u64),
            text_vaddr.saturating_add(target_code_off as u64),
        )?;
    }
    for &(adrp_code_off, rodata_off) in input.const_relocs {
        crate::aot_aarch64::patch_adrp_add_vaddr(
            &mut macho,
            text_fileoff.saturating_add(adrp_code_off),
            text_vaddr.saturating_add(adrp_code_off as u64),
            const_vaddr.saturating_add(rodata_off),
        )?;
    }
    for &(ro_i32_off, table_ro_off, target_code_off) in input.rodata_rel_patches {
        let target_vaddr = text_vaddr.saturating_add(target_code_off as u64);
        let table_vaddr = const_vaddr.saturating_add(table_ro_off as u64);
        let rel = i32::try_from(
            i64::try_from(target_vaddr).unwrap_or(0) - i64::try_from(table_vaddr).unwrap_or(0),
        )
        .map_err(|_e| AotError::UnsupportedGraph("Mach-O rodata i32 displacement overflow"))?;
        let file_pos = const_fileoff.saturating_add(ro_i32_off);
        let dst = macho
            .get_mut(file_pos..file_pos.saturating_add(4))
            .ok_or(AotError::UnsupportedGraph("Mach-O rodata patch OOB"))?;
        dst.copy_from_slice(&rel.to_le_bytes());
    }
    for &(adrp_code_off, user_ffi_id) in input.user_got_patches {
        let slot_vaddr = data_vaddr.saturating_add(u64::from(user_ffi_id).saturating_mul(8));
        crate::aot_aarch64::patch_adrp_add_vaddr(
            &mut macho,
            text_fileoff.saturating_add(adrp_code_off),
            text_vaddr.saturating_add(adrp_code_off as u64),
            slot_vaddr,
        )?;
    }
    for &(adrp_code_off, sym) in input.darwin_got_patches {
        let slot_idx = darwin_sym_slots
            .iter()
            .find_map(|&(s, idx)| if s == sym { Some(idx) } else { None })
            .ok_or(AotError::UnsupportedGraph(
                "unresolved Darwin runtime GOT symbol",
            ))?;
        let slot_vaddr = data_vaddr.saturating_add((slot_idx as u64).saturating_mul(8));
        crate::aot_aarch64::patch_adrp_add_vaddr(
            &mut macho,
            text_fileoff.saturating_add(adrp_code_off),
            text_vaddr.saturating_add(adrp_code_off as u64),
            slot_vaddr,
        )?;
    }
    if !input.shared_pool_relocs.is_empty() {
        if !is_dylib {
            return Err(AotError::UnsupportedGraph(
                "Mach-O shared context pool reloc referenced in non-dylib image",
            ));
        }
        for &adrp_code_off in input.shared_pool_relocs {
            crate::aot_aarch64::patch_adrp_add_vaddr(
                &mut macho,
                text_fileoff.saturating_add(adrp_code_off),
                text_vaddr.saturating_add(adrp_code_off as u64),
                pool_vaddr,
            )?;
        }
    }
    if !input.dso_header_relocs.is_empty() {
        if !is_dylib {
            return Err(AotError::UnsupportedGraph(
                "Mach-O dylib header reloc referenced in non-dylib image",
            ));
        }
        for &adrp_code_off in input.dso_header_relocs {
            crate::aot_aarch64::patch_adrp_add_vaddr(
                &mut macho,
                text_fileoff.saturating_add(adrp_code_off),
                text_vaddr.saturating_add(adrp_code_off as u64),
                base_vmaddr,
            )?;
        }
    }

    // 6. Pad `__TEXT` to 16 KiB boundary, append zero-initialized 16 KiB-aligned `__DATA`, and
    //    write contiguous `__LINKEDIT` (`bind_info` -> `export_trie` -> `symtab` -> `strtab`).
    macho.resize(linkedit_fileoff, 0);
    macho.extend_from_slice(&bind_info);
    macho.extend_from_slice(&export_trie);
    macho.extend_from_slice(&symtab);
    macho.extend_from_slice(&strtab);

    if macho.len() != codesig_off {
        return Err(AotError::UnsupportedGraph(
            "Mach-O __LINKEDIT codesig offset mismatch",
        ));
    }

    // 7. Compute ad-hoc SHA-256 `CS_SuperBlob` over finalized `macho[0..codesig_off]` and append.
    let codesig_blob =
        build_adhoc_code_signature(&macho, ident_with_nul, text_seg_size_u64, is_dylib)?;
    if codesig_blob.len() != codesig_size {
        return Err(AotError::UnsupportedGraph(
            "Mach-O code signature size mismatch",
        ));
    }
    macho.extend_from_slice(&codesig_blob);
    Ok(macho)
}

// =========================================================================
// Mach-O 64 Structural & Ad-Hoc SHA-256 Code Signature Validator
// =========================================================================

/// Parsed structural metadata returned by [`validate_macho64_image`].
#[derive(Debug, Clone)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct Macho64Info {
    pub(crate) filetype: u32,
    pub(crate) text_fileoff: usize,
    pub(crate) text_size: usize,
    pub(crate) text_seg_size: u64,
    pub(crate) data_seg_size: u64,
    pub(crate) got_slot_count: usize,
    pub(crate) entryoff: Option<u64>,
    pub(crate) dylib_id: Option<String>,
    pub(crate) loaded_dylibs: Vec<String>,
    pub(crate) rpaths: Vec<String>,
    pub(crate) bound_symbols: Vec<(u32, String)>,
    pub(crate) exported_symbols: Vec<(String, u64)>,
    pub(crate) code_slots_verified: usize,
}

fn read_u16_le(buf: &[u8], off: usize) -> Result<u16, String> {
    let arr: [u8; 2] = buf
        .get(off..off.saturating_add(2))
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| format!("Mach-O truncated u16le at {off}"))?;
    Ok(u16::from_le_bytes(arr))
}

fn read_u32_le(buf: &[u8], off: usize) -> Result<u32, String> {
    let arr: [u8; 4] = buf
        .get(off..off.saturating_add(4))
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| format!("Mach-O truncated u32le at {off}"))?;
    Ok(u32::from_le_bytes(arr))
}

fn read_u64_le(buf: &[u8], off: usize) -> Result<u64, String> {
    let arr: [u8; 8] = buf
        .get(off..off.saturating_add(8))
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| format!("Mach-O truncated u64le at {off}"))?;
    Ok(u64::from_le_bytes(arr))
}

fn read_u32_be(buf: &[u8], off: usize) -> Result<u32, String> {
    let arr: [u8; 4] = buf
        .get(off..off.saturating_add(4))
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| format!("Mach-O truncated u32be at {off}"))?;
    Ok(u32::from_be_bytes(arr))
}

fn read_u64_be(buf: &[u8], off: usize) -> Result<u64, String> {
    let arr: [u8; 8] = buf
        .get(off..off.saturating_add(8))
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| format!("Mach-O truncated u64be at {off}"))?;
    Ok(u64::from_be_bytes(arr))
}

fn read_cstr(buf: &[u8], off: usize, end: usize) -> Result<String, String> {
    let slice = buf
        .get(off..end)
        .ok_or_else(|| format!("Mach-O string range {off}..{end} OOB"))?;
    let nul = slice
        .iter()
        .position(|&b| b == 0)
        .ok_or_else(|| format!("Mach-O string at {off} missing NUL"))?;
    let bytes = slice.get(..nul).unwrap_or(&[]);
    std::str::from_utf8(bytes)
        .map(str::to_owned)
        .map_err(|e| format!("Mach-O invalid UTF-8 string at {off}: {e}"))
}

fn read_fixed_16_str(buf: &[u8], off: usize) -> Result<String, String> {
    let slice = buf
        .get(off..off.saturating_add(16))
        .ok_or_else(|| format!("Mach-O fixed16 OOB at {off}"))?;
    let end = slice.iter().position(|&b| b == 0).unwrap_or(16);
    std::str::from_utf8(slice.get(..end).unwrap_or(&[]))
        .map(str::to_owned)
        .map_err(|e| format!("Mach-O fixed16 UTF-8 error: {e}"))
}

fn parse_bind_opcodes(bind_bytes: &[u8], expected_seg: u8) -> Result<Vec<(u32, String)>, String> {
    let mut out = Vec::new();
    let mut cur = 0usize;
    let mut ordinal: u32 = 0;
    let mut cur_sym: Option<String> = None;
    let mut cur_seg: Option<u8> = None;
    let mut cur_type: u8 = 0;
    while cur < bind_bytes.len() {
        let b = bind_bytes.get(cur).copied().unwrap_or(0);
        cur += 1;
        let op = b & 0xF0;
        let imm = b & 0x0F;
        match op {
            BIND_OPCODE_DONE => break,
            BIND_OPCODE_SET_DYLIB_ORDINAL_IMM => ordinal = u32::from(imm),
            BIND_OPCODE_SET_DYLIB_ORDINAL_ULEB => {
                ordinal = u32::try_from(read_uleb128(bind_bytes, &mut cur)?)
                    .map_err(|_e| "bind ordinal overflow".to_owned())?;
            }
            BIND_OPCODE_SET_SYMBOL_TRAILING_FLAGS_IMM => {
                let start = cur;
                while cur < bind_bytes.len() && bind_bytes.get(cur).copied() != Some(0) {
                    cur += 1;
                }
                if cur >= bind_bytes.len() {
                    return Err("unterminated bind symbol name".to_owned());
                }
                let s = std::str::from_utf8(bind_bytes.get(start..cur).unwrap_or(&[]))
                    .map_err(|e| format!("invalid bind symbol UTF-8: {e}"))?;
                cur += 1; // skip NUL
                cur_sym = Some(s.to_owned());
            }
            BIND_OPCODE_SET_TYPE_IMM => cur_type = imm,
            BIND_OPCODE_SET_SEGMENT_AND_OFFSET_ULEB => {
                cur_seg = Some(imm);
                let _off = read_uleb128(bind_bytes, &mut cur)?;
            }
            BIND_OPCODE_DO_BIND => {
                if cur_type != BIND_TYPE_POINTER {
                    return Err(format!("unexpected bind type {cur_type}"));
                }
                if cur_seg != Some(expected_seg) {
                    return Err(format!(
                        "bind segment {:?} != expected {expected_seg}",
                        cur_seg
                    ));
                }
                let sym = cur_sym
                    .clone()
                    .ok_or_else(|| "DO_BIND before SET_SYMBOL".to_owned())?;
                out.push((ordinal, sym));
            }
            other => return Err(format!("unsupported bind opcode {other:#x}")),
        }
    }
    Ok(out)
}

fn walk_export_trie(
    trie: &[u8],
    node_off: usize,
    prefix: &mut String,
    depth: usize,
    out: &mut Vec<(String, u64)>,
) -> Result<(), String> {
    if depth > 64 {
        return Err("export trie recursion depth exceeded".to_owned());
    }
    let mut cur = node_off;
    let term_size = usize::try_from(read_uleb128(trie, &mut cur)?)
        .map_err(|_e| "export trie terminal_size overflow".to_owned())?;
    if term_size > 0 {
        let term_end = cur.saturating_add(term_size);
        let flags = read_uleb128(trie, &mut cur)?;
        if flags != 0 {
            return Err(format!("unexpected export flags {flags}"));
        }
        let sym_off = read_uleb128(trie, &mut cur)?;
        if cur != term_end {
            return Err("export trie terminal_size mismatch".to_owned());
        }
        out.push((prefix.clone(), sym_off));
    }
    let child_count = trie
        .get(cur)
        .copied()
        .ok_or_else(|| "export trie truncated at child_count".to_owned())?;
    cur += 1;
    let saved_len = prefix.len();
    for _ in 0..child_count {
        let start = cur;
        while cur < trie.len() && trie.get(cur).copied() != Some(0) {
            cur += 1;
        }
        if cur >= trie.len() {
            return Err("export trie unterminated edge label".to_owned());
        }
        let edge = std::str::from_utf8(trie.get(start..cur).unwrap_or(&[]))
            .map_err(|e| format!("export trie invalid UTF-8 edge: {e}"))?;
        cur += 1;
        let child_off = usize::try_from(read_uleb128(trie, &mut cur)?)
            .map_err(|_e| "export trie child offset overflow".to_owned())?;
        prefix.push_str(edge);
        walk_export_trie(trie, child_off, prefix, depth + 1, out)?;
        prefix.truncate(saved_len);
    }
    Ok(())
}

/// Independently parses and verifies a `Mach-O 64` `CPU_TYPE_ARM64` binary image, including
/// 16 KiB segment alignment, W^X protections, `LC_DYLD_INFO_ONLY` bind opcodes & export trie,
/// contiguous `__LINKEDIT` layout, and every 4096-byte page's SHA-256 digest in `CS_CodeDirectory`.
#[expect(
    clippy::too_many_lines,
    reason = "complete independent Mach-O 64 structural and SHA-256 code-signature verifier"
)]
pub(crate) fn validate_macho64_image(
    bytes: &[u8],
    expect_dylib: bool,
    tag: &str,
) -> Result<Macho64Info, String> {
    if bytes.len() < 32 {
        return Err(format!("{tag}: Mach-O too small ({} B)", bytes.len()));
    }
    let magic = read_u32_le(bytes, 0)?;
    if magic != MH_MAGIC_64 {
        return Err(format!("{tag}: expected MH_MAGIC_64, got {magic:#x}"));
    }
    let cputype = read_u32_le(bytes, 4)?;
    if cputype != CPU_TYPE_ARM64 {
        return Err(format!("{tag}: expected CPU_TYPE_ARM64, got {cputype:#x}"));
    }
    let filetype = read_u32_le(bytes, 12)?;
    let expected_ft = if expect_dylib { MH_DYLIB } else { MH_EXECUTE };
    if filetype != expected_ft {
        return Err(format!(
            "{tag}: expected filetype {expected_ft}, got {filetype}"
        ));
    }
    let ncmds = read_u32_le(bytes, 16)?;
    let sizeofcmds = read_u32_le(bytes, 20)? as usize;
    let flags = read_u32_le(bytes, 24)?;
    let expected_flags = if expect_dylib {
        MH_FLAGS_DYLIB
    } else {
        MH_FLAGS_EXECUTE
    };
    if flags != expected_flags {
        return Err(format!(
            "{tag}: expected flags {expected_flags:#x}, got {flags:#x}"
        ));
    }
    if 32usize.saturating_add(sizeofcmds) > bytes.len() {
        return Err(format!("{tag}: sizeofcmds exceeds file length"));
    }

    let mut has_pagezero = false;
    let mut text_info: Option<(usize, usize, u64)> = None;
    let mut data_info: Option<(u64, u64, usize)> = None;
    let mut linkedit_info: Option<(u64, u64, u64)> = None;
    let mut dyld_info: Option<(usize, usize, usize, usize)> = None;
    let mut symtab_info: Option<(usize, u32, usize, usize)> = None;
    let mut dysymtab_ok = false;
    let mut has_dylinker = false;
    let mut has_uuid = false;
    let mut has_build_ver = false;
    let mut entryoff: Option<u64> = None;
    let mut dylib_id: Option<String> = None;
    let mut loaded_dylibs: Vec<String> = Vec::new();
    let mut rpaths: Vec<String> = Vec::new();
    let mut codesig_info: Option<(usize, usize)> = None;

    let mut cur = 32usize;
    let cmds_end = 32usize.saturating_add(sizeofcmds);
    for _ in 0..ncmds {
        if cur + 8 > cmds_end {
            return Err(format!("{tag}: load command truncated at {cur}"));
        }
        let cmd = read_u32_le(bytes, cur)?;
        let cmdsize = read_u32_le(bytes, cur + 4)? as usize;
        if cmdsize < 8 || (cmdsize & 7) != 0 || cur + cmdsize > cmds_end {
            return Err(format!(
                "{tag}: invalid cmdsize {cmdsize} for cmd {cmd:#x} at {cur}"
            ));
        }
        match cmd {
            LC_SEGMENT_64 => {
                let segname = read_fixed_16_str(bytes, cur + 8)?;
                let vmaddr = read_u64_le(bytes, cur + 24)?;
                let vmsize = read_u64_le(bytes, cur + 32)?;
                let fileoff = read_u64_le(bytes, cur + 40)?;
                let filesize = read_u64_le(bytes, cur + 48)?;
                let maxprot = read_u32_le(bytes, cur + 56)?;
                let initprot = read_u32_le(bytes, cur + 60)?;
                let nsects = read_u32_le(bytes, cur + 64)? as usize;
                if cmdsize != 72 + nsects * 80 {
                    return Err(format!("{tag}: segment {segname} cmdsize mismatch"));
                }
                match segname.as_str() {
                    "__PAGEZERO" => {
                        if expect_dylib
                            || vmaddr != 0
                            || vmsize != MACOS_EXEC_BASE_VMADDR
                            || maxprot != 0
                            || initprot != 0
                        {
                            return Err(format!("{tag}: invalid __PAGEZERO segment"));
                        }
                        has_pagezero = true;
                    }
                    "__TEXT" => {
                        if fileoff != 0
                            || filesize == 0
                            || (filesize % MACOS_VM_PAGE_SIZE) != 0
                            || vmsize != filesize
                            || maxprot != 5
                            || initprot != 5
                        {
                            return Err(format!(
                                "{tag}: invalid __TEXT alignment/prot (fileoff={fileoff}, filesize={filesize:#x}, prot={initprot}/{maxprot})"
                            ));
                        }
                        if nsects == 0 {
                            return Err(format!("{tag}: __TEXT missing __text section"));
                        }
                        let s0_name = read_fixed_16_str(bytes, cur + 72)?;
                        let s0_size = read_u64_le(bytes, cur + 72 + 40)? as usize;
                        let s0_off = read_u32_le(bytes, cur + 72 + 48)? as usize;
                        if s0_name != "__text" || (s0_off & 15) != 0 || (s0_size & 3) != 0 {
                            return Err(format!("{tag}: invalid __text section"));
                        }
                        text_info = Some((s0_off, s0_size, filesize));
                    }
                    "__DATA" => {
                        if (fileoff % MACOS_VM_PAGE_SIZE) != 0
                            || (filesize % MACOS_VM_PAGE_SIZE) != 0
                            || vmsize != filesize
                            || maxprot != 3
                            || initprot != 3
                            || nsects != 1
                        {
                            return Err(format!("{tag}: invalid __DATA segment"));
                        }
                        let g_name = read_fixed_16_str(bytes, cur + 72)?;
                        let g_size = read_u64_le(bytes, cur + 72 + 40)? as usize;
                        if g_name != "__got" || (g_size & 7) != 0 || g_size == 0 {
                            return Err(format!("{tag}: invalid __DATA,__got section"));
                        }
                        data_info = Some((fileoff, filesize, g_size / 8));
                    }
                    "__LINKEDIT" => {
                        if (fileoff % MACOS_VM_PAGE_SIZE) != 0
                            || (vmsize % MACOS_VM_PAGE_SIZE) != 0
                            || vmsize != align_up_16384(filesize)
                            || maxprot != 1
                            || initprot != 1
                            || (fileoff as usize).saturating_add(filesize as usize) != bytes.len()
                        {
                            return Err(format!("{tag}: invalid __LINKEDIT segment"));
                        }
                        linkedit_info = Some((fileoff, filesize, vmsize));
                    }
                    other => return Err(format!("{tag}: unexpected segment {other}")),
                }
            }
            LC_ID_DYLIB => {
                let name_off = read_u32_le(bytes, cur + 8)? as usize;
                dylib_id = Some(read_cstr(bytes, cur + name_off, cur + cmdsize)?);
            }
            LC_DYLD_INFO_ONLY => {
                let bind_off = read_u32_le(bytes, cur + 16)? as usize;
                let bind_size = read_u32_le(bytes, cur + 20)? as usize;
                let export_off = read_u32_le(bytes, cur + 40)? as usize;
                let export_size = read_u32_le(bytes, cur + 44)? as usize;
                dyld_info = Some((bind_off, bind_size, export_off, export_size));
            }
            LC_SYMTAB => {
                let symoff = read_u32_le(bytes, cur + 8)? as usize;
                let nsyms = read_u32_le(bytes, cur + 12)?;
                let stroff = read_u32_le(bytes, cur + 16)? as usize;
                let strsize = read_u32_le(bytes, cur + 20)? as usize;
                symtab_info = Some((symoff, nsyms, stroff, strsize));
            }
            LC_DYSYMTAB => {
                dysymtab_ok = cmdsize == 80;
            }
            LC_LOAD_DYLINKER => {
                let name_off = read_u32_le(bytes, cur + 8)? as usize;
                let path = read_cstr(bytes, cur + name_off, cur + cmdsize)?;
                if path != DARWIN_DYLD_PATH {
                    return Err(format!("{tag}: unexpected dylinker {path}"));
                }
                has_dylinker = true;
            }
            LC_UUID => has_uuid = cmdsize == 24,
            LC_BUILD_VERSION => {
                let platform = read_u32_le(bytes, cur + 8)?;
                if platform != 1 {
                    return Err(format!("{tag}: expected PLATFORM_MACOS=1, got {platform}"));
                }
                has_build_ver = true;
            }
            LC_MAIN => {
                entryoff = Some(read_u64_le(bytes, cur + 8)?);
            }
            LC_LOAD_DYLIB => {
                let name_off = read_u32_le(bytes, cur + 8)? as usize;
                loaded_dylibs.push(read_cstr(bytes, cur + name_off, cur + cmdsize)?);
            }
            LC_RPATH => {
                let name_off = read_u32_le(bytes, cur + 8)? as usize;
                rpaths.push(read_cstr(bytes, cur + name_off, cur + cmdsize)?);
            }
            LC_CODE_SIGNATURE => {
                let dataoff = read_u32_le(bytes, cur + 8)? as usize;
                let datasize = read_u32_le(bytes, cur + 12)? as usize;
                codesig_info = Some((dataoff, datasize));
            }
            other => return Err(format!("{tag}: unexpected load command {other:#x}")),
        }
        cur += cmdsize;
    }

    if !expect_dylib && (!has_pagezero || !has_dylinker || entryoff.is_none()) {
        return Err(format!(
            "{tag}: MH_EXECUTE missing __PAGEZERO / LC_LOAD_DYLINKER / LC_MAIN"
        ));
    }
    if expect_dylib && dylib_id.is_none() {
        return Err(format!("{tag}: MH_DYLIB missing LC_ID_DYLIB"));
    }
    if !dysymtab_ok || !has_uuid || !has_build_ver {
        return Err(format!(
            "{tag}: missing LC_DYSYMTAB / LC_UUID / LC_BUILD_VERSION"
        ));
    }
    if loaded_dylibs.first().map(String::as_str) != Some(DARWIN_LIBSYSTEM_PATH) {
        return Err(format!(
            "{tag}: ordinal 1 dylib must be {DARWIN_LIBSYSTEM_PATH}"
        ));
    }

    let (text_fileoff, text_size, text_seg_size) =
        text_info.ok_or_else(|| format!("{tag}: missing __TEXT"))?;
    let (data_fileoff, data_seg_size, got_slot_count) =
        data_info.ok_or_else(|| format!("{tag}: missing __DATA"))?;
    let (linkedit_fileoff, _linkedit_fsz, _linkedit_vsz) =
        linkedit_info.ok_or_else(|| format!("{tag}: missing __LINKEDIT"))?;
    if data_fileoff != text_seg_size || linkedit_fileoff != text_seg_size + data_seg_size {
        return Err(format!("{tag}: non-contiguous segment file offsets"));
    }

    let (bind_off, bind_size, export_off, export_size) =
        dyld_info.ok_or_else(|| format!("{tag}: missing LC_DYLD_INFO_ONLY"))?;
    let (symoff, nsyms, stroff, strsize) =
        symtab_info.ok_or_else(|| format!("{tag}: missing LC_SYMTAB"))?;
    let (cs_off, cs_size) =
        codesig_info.ok_or_else(|| format!("{tag}: missing LC_CODE_SIGNATURE"))?;

    // Strict gapless monotonic `__LINKEDIT` ordering check (`dyld4` requirement).
    if bind_off != linkedit_fileoff as usize
        || export_off != bind_off + bind_size
        || symoff != export_off + export_size
        || stroff != symoff + (nsyms as usize) * 16
        || cs_off != stroff + strsize
        || cs_off + cs_size != bytes.len()
    {
        return Err(format!(
            "{tag}: __LINKEDIT layout not strictly contiguous (bind={bind_off}+{bind_size}, export={export_off}+{export_size}, sym={symoff}+{}, str={stroff}+{strsize}, cs={cs_off}+{cs_size}, file={})",
            (nsyms as usize) * 16,
            bytes.len()
        ));
    }

    // Validate `nlist_64` entries point into `strtab`.
    for i in 0..(nsyms as usize) {
        let strx = read_u32_le(bytes, symoff + i * 16)? as usize;
        if strx >= strsize {
            return Err(format!(
                "{tag}: nlist_64[{i}] n_strx={strx} >= strsize={strsize}"
            ));
        }
        let _ = read_u16_le(bytes, symoff + i * 16 + 6)?;
    }

    let expected_seg = if expect_dylib { 1u8 } else { 2u8 };
    let bind_slice = bytes
        .get(bind_off..bind_off + bind_size)
        .ok_or_else(|| format!("{tag}: bind_info OOB"))?;
    let bound_symbols = parse_bind_opcodes(bind_slice, expected_seg)?;
    if bound_symbols.len() != got_slot_count {
        return Err(format!(
            "{tag}: bind opcodes bound {} slots != __got slot count {got_slot_count}",
            bound_symbols.len()
        ));
    }

    let export_slice = bytes
        .get(export_off..export_off + export_size)
        .ok_or_else(|| format!("{tag}: export_trie OOB"))?;
    let mut exported_symbols = Vec::new();
    let mut prefix = String::new();
    walk_export_trie(export_slice, 0, &mut prefix, 0, &mut exported_symbols)?;

    // Independently verify Big-Endian `CS_SuperBlob` + `CS_CodeDirectory` SHA-256 page hashes!
    let cs = bytes
        .get(cs_off..cs_off + cs_size)
        .ok_or_else(|| format!("{tag}: codesig OOB"))?;
    if cs.len() < 20 {
        return Err(format!("{tag}: CS_SuperBlob truncated"));
    }
    if read_u32_be(cs, 0)? != CSMAGIC_EMBEDDED_SIGNATURE {
        return Err(format!("{tag}: invalid CS_SuperBlob magic"));
    }
    if read_u32_be(cs, 4)? as usize != cs_size {
        return Err(format!("{tag}: CS_SuperBlob length mismatch"));
    }
    if read_u32_be(cs, 8)? != 1 {
        return Err(format!("{tag}: expected 1 CS_BlobIndex"));
    }
    let cd_off = read_u32_be(cs, 16)? as usize;
    let cd = cs
        .get(cd_off..)
        .ok_or_else(|| format!("{tag}: CS_CodeDirectory offset OOB"))?;
    if cd.len() < 88 {
        return Err(format!("{tag}: CS_CodeDirectory header truncated"));
    }
    if read_u32_be(cd, 0)? != CSMAGIC_CODEDIRECTORY {
        return Err(format!("{tag}: invalid CS_CodeDirectory magic"));
    }
    let cd_ver = read_u32_be(cd, 8)?;
    if cd_ver != CS_CODEDIRECTORY_VERSION {
        return Err(format!(
            "{tag}: expected CD version 0x20400, got {cd_ver:#x}"
        ));
    }
    let cd_flags = read_u32_be(cd, 12)?;
    if cd_flags != CS_FLAGS_ADHOC_LINKER_SIGNED {
        return Err(format!(
            "{tag}: expected CS_ADHOC|CS_LINKER_SIGNED, got {cd_flags:#x}"
        ));
    }
    let hash_offset = read_u32_be(cd, 16)? as usize;
    let n_code_slots = read_u32_be(cd, 28)? as usize;
    let code_limit = read_u32_be(cd, 32)? as usize;
    if code_limit != cs_off {
        return Err(format!(
            "{tag}: codeLimit ({code_limit}) != codesig dataoff ({cs_off})"
        ));
    }
    if cd.get(36).copied() != Some(32)
        || cd.get(37).copied() != Some(CS_HASHTYPE_SHA256)
        || cd.get(39).copied() != Some(CS_PAGE_SIZE_SHIFT)
    {
        return Err(format!(
            "{tag}: expected SHA-256 (32 B, hashType=2) with pageSize=12"
        ));
    }
    if read_u64_be(cd, 64)? != 0
        || read_u64_be(cd, 72)? != text_seg_size
        || read_u64_be(cd, 80)? != if expect_dylib { 0 } else { 1 }
    {
        return Err(format!("{tag}: invalid CS_CodeDirectory execSeg metadata"));
    }
    let expected_slots = code_limit.div_ceil(CS_PAGE_SIZE);
    if n_code_slots != expected_slots {
        return Err(format!(
            "{tag}: nCodeSlots ({n_code_slots}) != expected ({expected_slots})"
        ));
    }
    for slot in 0..n_code_slots {
        let p_start = slot * CS_PAGE_SIZE;
        let p_end = (p_start + CS_PAGE_SIZE).min(code_limit);
        let actual = sha256_digest(bytes.get(p_start..p_end).unwrap_or(&[]));
        let h_start = hash_offset + slot * 32;
        let recorded = cd
            .get(h_start..h_start + 32)
            .ok_or_else(|| format!("{tag}: hash slot {slot} OOB"))?;
        if recorded != actual {
            return Err(format!(
                "{tag}: SHA-256 mismatch on code-signing page {slot} ({p_start:#x}..{p_end:#x})"
            ));
        }
    }

    Ok(Macho64Info {
        filetype,
        text_fileoff,
        text_size,
        text_seg_size,
        data_seg_size,
        got_slot_count,
        entryoff,
        dylib_id,
        loaded_dylibs,
        rpaths,
        bound_symbols,
        exported_symbols,
        code_slots_verified: n_code_slots,
    })
}
